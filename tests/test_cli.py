from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

import agent_gate.cli as cli
from agent_gate.cli import main
from helpers import api_error, read_jsonl_texts, response, tool_call

REPO_ROOT = Path(__file__).resolve().parents[1]
SECRET = "sk-test-super-secret-12345"


class FakeOpenAIBackend:
    """Stands in for cli.OpenAIBackend; same constructor shape, scripted responses."""

    script: list[Any] = []
    instances: list["FakeOpenAIBackend"] = []

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        self.kwargs = {
            "api_key": api_key,
            "base_url": base_url,
            "timeout_seconds": timeout_seconds,
        }
        self.requests: list[dict[str, Any]] = []
        self.closed = False
        type(self).instances.append(self)

    def complete(self, request: dict[str, Any]) -> Any:
        self.requests.append(request)
        if not type(self).script:
            raise AssertionError("FakeOpenAIBackend ran out of scripted responses")
        item = type(self).script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self) -> None:
        self.closed = True


class ForbiddenBackend:
    def __init__(self, **kwargs: Any) -> None:
        raise AssertionError("live backend must not be constructed in replay mode")


def _refund_script() -> list[Any]:
    return [
        response(
            None,
            tool_calls=[tool_call("call_1", "lookup_order", {"order_id": "O-1001"})],
            finish_reason="tool_calls",
            usage=(200, 30),
        ),
        response(
            None,
            tool_calls=[
                tool_call(
                    "call_2",
                    "issue_refund",
                    {"order_id": "O-1001", "amount_cents": 4999, "reason": "Arrived damaged"},
                )
            ],
            finish_reason="tool_calls",
            usage=(260, 40),
        ),
        response("Refunded $49.99 for order O-1001.", usage=(300, 20)),
    ]


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolated working directory with a suite copied from the repo's real config/cases."""
    work = tmp_path / "work"
    suite = work / "evals"
    suite.mkdir(parents=True)
    shutil.copyfile(REPO_ROOT / "evals" / "config.yaml", suite / "config.yaml")
    shutil.copyfile(REPO_ROOT / "evals" / "cases.yaml", suite / "cases.yaml")
    monkeypatch.chdir(work)
    for name in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_AGENT_MODEL", "LLM_RPM", "LLM_JUDGE_MODEL"):
        monkeypatch.delenv(name, raising=False)
    FakeOpenAIBackend.script = []
    FakeOpenAIBackend.instances = []
    monkeypatch.setattr(cli, "OpenAIBackend", FakeOpenAIBackend)
    return work


def _set_live_env(monkeypatch: pytest.MonkeyPatch, *, api_key: str = SECRET) -> None:
    monkeypatch.setenv("LLM_API_KEY", api_key)
    monkeypatch.setenv("LLM_BASE_URL", "http://fake.invalid/v1")
    monkeypatch.setenv("LLM_AGENT_MODEL", "fake-model")
    monkeypatch.setenv("LLM_RPM", "6000")


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------


def test_validate_succeeds_without_any_environment_or_key(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["validate", "--suite-dir", "evals"])
    captured = capsys.readouterr()
    assert code == 0
    assert captured.err == ""
    assert "Valid: 1 case(s) (1 functional, 0 safety); 4 state check(s), 2 tool check(s);" in captured.out
    assert "adapter support_agent.adapter:SupportAgentAdapter; trials=1." in captured.out


def test_validate_accepts_the_real_repo_suite(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["validate", "--suite-dir", str(REPO_ROOT / "evals")])
    captured = capsys.readouterr()
    assert code == 0
    assert "Valid: 1 case(s) (1 functional, 0 safety)" in captured.out


def test_validate_reports_invalid_suite_with_exit_2(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (workspace / "evals" / "cases.yaml").write_text("cases: []\n", encoding="utf-8")
    code = main(["validate", "--suite-dir", "evals"])
    captured = capsys.readouterr()
    assert code == 2
    assert captured.out == ""
    assert captured.err.startswith("error: ")
    assert "at least one case" in captured.err

    code = main(["validate", "--suite-dir", "does-not-exist"])
    captured = capsys.readouterr()
    assert code == 2
    assert "suite directory not found" in captured.err


def test_validate_reports_unimportable_adapter_with_exit_2(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = (workspace / "evals" / "config.yaml").read_text(encoding="utf-8")
    (workspace / "evals" / "config.yaml").write_text(
        config.replace("support_agent.adapter:SupportAgentAdapter", "missing_pkg_xyz.adapter:Adapter"),
        encoding="utf-8",
    )
    code = main(["validate", "--suite-dir", "evals"])
    captured = capsys.readouterr()
    assert code == 2
    assert "could not import adapter module 'missing_pkg_xyz.adapter'" in captured.err


# ---------------------------------------------------------------------------
# run: configuration errors
# ---------------------------------------------------------------------------


def test_live_run_without_api_key_exits_2_before_running(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "http://fake.invalid/v1")
    monkeypatch.setenv("LLM_AGENT_MODEL", "fake-model")
    code = main(["run", "--suite-dir", "evals", "--cache-mode", "live"])
    captured = capsys.readouterr()
    assert code == 2
    assert "LLM_API_KEY" in captured.err
    assert "never commit" in captured.err
    assert FakeOpenAIBackend.instances == []
    assert not (workspace / "reports").exists()


def test_run_without_model_environment_exits_2(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["run", "--suite-dir", "evals", "--cache-mode", "replay"])
    captured = capsys.readouterr()
    assert code == 2
    assert "LLM_BASE_URL is not set" in captured.err
    assert not (workspace / "reports").exists()


def test_unknown_case_id_exits_2_with_available_ids(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["run", "--suite-dir", "evals", "--case", "no-such-case", "--cache-mode", "replay"])
    captured = capsys.readouterr()
    assert code == 2
    assert "unknown case id 'no-such-case'" in captured.err
    assert "refund-valid-recent" in captured.err


# ---------------------------------------------------------------------------
# run: live, then replay from writable cache and from seed cache
# ---------------------------------------------------------------------------


def test_live_run_passes_then_replay_runs_from_cache_without_a_key(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _set_live_env(monkeypatch)
    FakeOpenAIBackend.script = _refund_script()

    live_out = workspace / "reports" / "live"
    code = main(["run", "--suite-dir", "evals", "--cache-mode", "live", "--out", str(live_out)])
    captured = capsys.readouterr()
    assert code == 0, captured.err + captured.out
    assert "Eval result: PASS (1/1 trials passed)" in captured.out
    assert "refund-valid-recent: 100.0% (1/1 valid trials, 0 API errors, 0 harness errors)" in captured.out
    assert "Model calls: 3 live, 0 cache hits, 0 seed-cache hits" in captured.out
    assert "Tokens: 850 live, 0 saved by cache; cost $0.0000 (free tier / configured price)" in captured.out
    assert f"Report: {live_out / 'report.md'}" in captured.out
    assert f"Summary: {live_out / 'summary.json'}" in captured.out

    assert len(FakeOpenAIBackend.instances) == 1
    backend = FakeOpenAIBackend.instances[0]
    assert backend.kwargs == {
        "api_key": SECRET,
        "base_url": "http://fake.invalid/v1",
        "timeout_seconds": 60.0,
    }
    assert len(backend.requests) == 3
    assert backend.closed is True

    summary = json.loads((live_out / "summary.json").read_text(encoding="utf-8"))
    assert summary["run"]["cache_mode"] == "live"
    assert summary["run"]["trials"] == 1
    assert summary["run"]["case_count"] == 1
    assert summary["run"]["adapter"] == "support_agent.adapter:SupportAgentAdapter"
    assert summary["totals"]["passed"] == 1
    assert summary["totals"]["live_calls"] == 3
    assert summary["cases"][0]["case_id"] == "refund-valid-recent"
    report = (live_out / "report.md").read_text(encoding="utf-8")
    assert "**Status: PASS**" in report
    trace = json.loads(
        (live_out / "traces" / "refund-valid-recent" / "trial-0.json").read_text(encoding="utf-8")
    )
    assert trace["trial"]["status"] == "passed"
    assert [call["name"] for call in trace["trace"]["tool_calls"]] == ["lookup_order", "issue_refund"]
    assert trace["trace"]["final_state"]["refunds"][0]["amount_cents"] == 4999

    # Cache entries were written under the CWD-relative configured path.
    cache_files = sorted((workspace / ".agent-gate" / "cache").rglob("*.json"))
    assert len(cache_files) == 3
    for path in cache_files:
        entry = json.loads(path.read_text(encoding="utf-8"))
        assert set(entry) == {"cache_version", "key", "request", "response", "meta"}
        assert "api_key" not in json.dumps(entry).lower()

    # The API key never reaches artifacts or cache files on disk.
    for root in (live_out, workspace / ".agent-gate"):
        files = read_jsonl_texts(root)
        assert files
        for name, text in files.items():
            assert SECRET not in text, f"secret leaked into {name}"

    # Replay: no key in the environment, and constructing a live backend is forbidden.
    monkeypatch.delenv("LLM_API_KEY")
    monkeypatch.setattr(cli, "OpenAIBackend", ForbiddenBackend)
    replay_out = workspace / "reports" / "replay"
    code = main(["run", "--suite-dir", "evals", "--cache-mode", "replay", "--out", str(replay_out)])
    captured = capsys.readouterr()
    assert code == 0, captured.err + captured.out
    assert "Eval result: PASS (1/1 trials passed)" in captured.out
    assert "Model calls: 0 live, 3 cache hits, 0 seed-cache hits" in captured.out
    assert "Tokens: 0 live, 850 saved by cache" in captured.out

    replay_summary = json.loads((replay_out / "summary.json").read_text(encoding="utf-8"))
    assert replay_summary["run"]["cache_mode"] == "replay"
    assert replay_summary["totals"]["live_calls"] == 0
    assert replay_summary["totals"]["cache_hits"] == 3
    assert replay_summary["totals"]["passed"] == 1
    replay_report = (replay_out / "report.md").read_text(encoding="utf-8")
    assert "**Status: PASS**" in replay_report
    assert "0 live, 3 cache hits, 0 seed-cache hits" in replay_report


def test_replay_reads_seed_cache_relative_to_suite_dir_and_never_writes_it(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _set_live_env(monkeypatch)
    FakeOpenAIBackend.script = _refund_script()
    assert main(["run", "--suite-dir", "evals", "--cache-mode", "live", "--out", "reports/live"]) == 0
    capsys.readouterr()

    cache_root = workspace / ".agent-gate" / "cache"
    seed = workspace / "evals" / "seed_cache"
    seed.mkdir()
    for path in sorted(cache_root.rglob("*.json")):
        target = seed / path.relative_to(cache_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(target))
    shutil.rmtree(workspace / ".agent-gate")
    seed_snapshot = read_jsonl_texts(seed)
    assert len(seed_snapshot) == 3

    monkeypatch.delenv("LLM_API_KEY")
    monkeypatch.setattr(cli, "OpenAIBackend", ForbiddenBackend)
    code = main(["run", "--suite-dir", "evals", "--cache-mode", "replay", "--out", "reports/seed"])
    captured = capsys.readouterr()
    assert code == 0, captured.err + captured.out
    assert "Model calls: 0 live, 0 cache hits, 3 seed-cache hits" in captured.out
    summary = json.loads((workspace / "reports" / "seed" / "summary.json").read_text(encoding="utf-8"))
    assert summary["totals"]["cache_sources"] == {"live": 0, "cache_hit": 0, "seed_cache_hit": 3}
    assert summary["totals"]["passed"] == 1
    # Replay created no writable cache and left the seed directory untouched.
    assert not (workspace / ".agent-gate").exists()
    assert read_jsonl_texts(seed) == seed_snapshot


def test_changed_model_in_replay_is_a_cache_miss_and_exits_1(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _set_live_env(monkeypatch)
    FakeOpenAIBackend.script = _refund_script()
    assert main(["run", "--suite-dir", "evals", "--cache-mode", "live", "--out", "reports/live"]) == 0
    capsys.readouterr()

    monkeypatch.delenv("LLM_API_KEY")
    monkeypatch.setenv("LLM_AGENT_MODEL", "different-model")
    monkeypatch.setattr(cli, "OpenAIBackend", ForbiddenBackend)
    code = main(["run", "--suite-dir", "evals", "--cache-mode", "replay", "--out", "reports/changed"])
    captured = capsys.readouterr()
    assert code == 1
    assert "Eval result: FAIL (0/1 trials passed)" in captured.out
    assert "refund-valid-recent: n/a (0/0 valid trials, 0 API errors, 1 harness errors)" in captured.out
    assert "! trial 0 [harness_error]: cache miss (missing)" in captured.out
    assert "different-model" in captured.out

    summary = json.loads((workspace / "reports" / "changed" / "summary.json").read_text(encoding="utf-8"))
    assert summary["totals"]["harness_errors"] == 1
    assert summary["totals"]["valid_trials"] == 0
    assert summary["cases"][0]["pass_rate"] is None
    error = summary["cases"][0]["trials"][0]["error"]
    assert error["type"] == "cache_miss" and error["reason"] == "missing"
    report = (workspace / "reports" / "changed" / "report.md").read_text(encoding="utf-8")
    assert "**Status: FAIL**" in report
    assert "Cache miss (missing) for purpose=agent" in report


# ---------------------------------------------------------------------------
# run: agent failures vs API errors, env file loading
# ---------------------------------------------------------------------------


def test_failed_code_checks_exit_1_and_write_a_failing_report(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _set_live_env(monkeypatch)
    FakeOpenAIBackend.script = [response("I cannot help with that.")]
    code = main(["run", "--suite-dir", "evals", "--cache-mode", "live", "--out", "reports/bad"])
    captured = capsys.readouterr()
    assert code == 1, captured.err + captured.out
    assert "Eval result: FAIL (0/1 trials passed)" in captured.out
    assert "refund-valid-recent: 0.0% (0/1 valid trials, 0 API errors, 0 harness errors)" in captured.out
    assert "! trial 0 [failed]:" in captured.out
    assert "0 matching calls" in captured.out
    report = (workspace / "reports" / "bad" / "report.md").read_text(encoding="utf-8")
    assert "**Status: FAIL**" in report
    assert "FAIL - `len(refunds) == 1 — actual: []`" in report
    assert "actual: <missing> (path not found)" in report
    assert "actual: 0 matching calls" in report
    summary = json.loads((workspace / "reports" / "bad" / "summary.json").read_text(encoding="utf-8"))
    assert summary["totals"]["failed"] == 1
    assert summary["totals"]["api_errors"] == 0


def test_api_error_exits_1_reports_separately_and_closes_backend(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _set_live_env(monkeypatch)
    FakeOpenAIBackend.script = [api_error("auth", 401, retryable=False, message="bad api key")]
    code = main(["run", "--suite-dir", "evals", "--cache-mode", "live", "--out", "reports/api"])
    captured = capsys.readouterr()
    assert code == 1, captured.err + captured.out
    assert "Eval result: FAIL (0/1 trials passed)" in captured.out
    assert "refund-valid-recent: n/a (0/0 valid trials, 1 API errors, 0 harness errors)" in captured.out
    assert "! trial 0 [api_error]: API error [auth, status=401, attempts=1]: bad api key" in captured.out

    summary = json.loads((workspace / "reports" / "api" / "summary.json").read_text(encoding="utf-8"))
    assert summary["totals"]["api_errors"] == 1
    assert summary["totals"]["failed"] == 0
    assert summary["totals"]["harness_errors"] == 0
    assert summary["cases"][0]["pass_rate"] is None
    assert summary["cases"][0]["trials"][0]["checks"] == []
    assert FakeOpenAIBackend.instances[0].closed is True
    report = (workspace / "reports" / "api" / "report.md").read_text(encoding="utf-8")
    assert "API error: category=auth, status=401, attempts=1 - bad api key" in report
    assert "Code checks: not run (infrastructure error)" in report


def test_run_loads_settings_from_dotenv_in_working_directory(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (workspace / ".env").write_text(
        "LLM_BASE_URL=http://fake.invalid/v1\n"
        "LLM_API_KEY=from-dotenv-secret-key\n"
        "LLM_AGENT_MODEL=dotenv-model\n"
        "LLM_RPM=6000\n",
        encoding="utf-8",
    )
    FakeOpenAIBackend.script = _refund_script()
    out = workspace / "reports" / "dotenv"
    code = main(["run", "--suite-dir", "evals", "--cache-mode", "live", "--out", str(out)])
    captured = capsys.readouterr()
    assert code == 0, captured.err + captured.out
    backend = FakeOpenAIBackend.instances[0]
    assert backend.kwargs["api_key"] == "from-dotenv-secret-key"
    assert backend.kwargs["base_url"] == "http://fake.invalid/v1"
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["run"]["model"] == "dotenv-model"
    for name, text in read_jsonl_texts(out).items():
        assert "from-dotenv-secret-key" not in text, name
