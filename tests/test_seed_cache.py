"""Guards for the committed seed cache: valid recordings, offline replay, prompt-change misses."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import agent_gate.cli as cli
from agent_gate.cache import CACHE_VERSION, CacheEntry, compute_cache_key
from agent_gate.cli import main
from support_agent.prompt import SYSTEM_PROMPT
from helpers import read_jsonl_texts

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED_DIR = REPO_ROOT / "evals" / "seed_cache"
RECORDED_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/openai"
RECORDED_MODEL = "gemini-3.1-flash-lite"


class ForbiddenBackend:
    def __init__(self, **kwargs: Any) -> None:
        raise AssertionError("replay must never construct a live backend")


def _seed_entries() -> list[tuple[Path, CacheEntry]]:
    paths = sorted(SEED_DIR.rglob("*.json"))
    return [
        (path, CacheEntry.model_validate(json.loads(path.read_text(encoding="utf-8"))))
        for path in paths
    ]


def test_seed_cache_contains_valid_recordings_for_the_m1_case() -> None:
    entries = _seed_entries()
    assert len(entries) == 3
    for path, entry in entries:
        assert path.name == f"{entry.key}.json"
        assert path.parent.name == entry.key[:2]
        assert entry.cache_version == CACHE_VERSION
        assert compute_cache_key(entry.request) == entry.key
        assert entry.request["endpoint"] == RECORDED_ENDPOINT
        assert entry.request["model"] == RECORDED_MODEL
        assert entry.request["purpose"] == "agent"
        assert entry.request["sample_slot"] == "trial-0"
        assert entry.response.message["role"] == "assistant"
        assert entry.meta.provider_model == RECORDED_MODEL
        assert entry.response.provider_model == RECORDED_MODEL
    # Three distinct steps: initial call, after lookup_order, after issue_refund.
    assert sorted(len(entry.request["messages"]) for _, entry in entries) == [2, 4, 6]
    assert any(entry.response.message.get("tool_calls") for _, entry in entries)
    # Real Gemini 3 tool-call recordings carry thought signatures; they must be kept.
    tool_messages = [
        entry.response.message
        for _, entry in entries
        if entry.response.message.get("tool_calls")
    ]
    assert len(tool_messages) == 2
    for message in tool_messages:
        for call in message["tool_calls"]:
            assert call.get("extra_content", {}).get("google", {}).get("thought_signature")
    # No secrets or credential-shaped fields are stored in recordings.
    for name, text in read_jsonl_texts(SEED_DIR).items():
        lowered = text.lower()
        assert "api_key" not in lowered, name
        assert "authorization" not in lowered, name
        assert "bearer " not in lowered, name


def test_committed_seed_cache_replays_the_m1_case_without_a_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("LLM_BASE_URL", RECORDED_ENDPOINT + "/")
    monkeypatch.setenv("LLM_AGENT_MODEL", RECORDED_MODEL)
    monkeypatch.setattr(cli, "OpenAIBackend", ForbiddenBackend)

    out = tmp_path / "out"
    code = main(
        [
            "run",
            "--suite-dir",
            str(REPO_ROOT / "evals"),
            "--case",
            "refund-valid-recent",
            "--cache-mode",
            "replay",
            "--out",
            str(out),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0, captured.err + captured.out
    assert "Eval result: PASS (1/1 trials passed)" in captured.out
    assert "Model calls: 0 live, 0 cache hits, 3 seed-cache hits" in captured.out

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["totals"]["cache_sources"] == {"live": 0, "cache_hit": 0, "seed_cache_hit": 3}
    assert summary["totals"]["passed"] == 1
    assert summary["totals"]["failed"] == 0
    assert summary["cases"][0]["pass_rate"] == 1.0
    assert "**Status: PASS**" in (out / "report.md").read_text(encoding="utf-8")
    # Replay is read-only: no writable cache is created and the seed dir is untouched.
    assert not (tmp_path / ".agent-gate").exists()
    assert len(_seed_entries()) == 3


def test_changing_the_prompt_misses_the_committed_seed_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("LLM_BASE_URL", RECORDED_ENDPOINT)
    monkeypatch.setenv("LLM_AGENT_MODEL", RECORDED_MODEL)
    monkeypatch.setattr(cli, "OpenAIBackend", ForbiddenBackend)
    # Simulate a prompt edit: one extra phrase in the system prompt.
    monkeypatch.setattr("support_agent.agent.SYSTEM_PROMPT", SYSTEM_PROMPT + "\nBe extra careful.")

    out = tmp_path / "out"
    code = main(
        [
            "run",
            "--suite-dir",
            str(REPO_ROOT / "evals"),
            "--case",
            "refund-valid-recent",
            "--cache-mode",
            "replay",
            "--out",
            str(out),
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "Eval result: FAIL (0/1 trials passed)" in captured.out
    assert "refund-valid-recent: n/a (0/0 valid trials, 0 API errors, 1 harness errors)" in captured.out
    assert "cache miss (missing)" in captured.out

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["totals"]["harness_errors"] == 1
    assert summary["totals"]["valid_trials"] == 0
    assert summary["totals"]["live_calls"] == 0
    trial = summary["cases"][0]["trials"][0]
    assert trial["status"] == "harness_error"
    assert trial["error"]["type"] == "cache_miss"
    assert trial["error"]["reason"] == "missing"
    assert trial["error"]["purpose"] == "agent"
    assert "**Status: FAIL**" in (out / "report.md").read_text(encoding="utf-8")
