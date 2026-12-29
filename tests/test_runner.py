from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from agent_gate.cache import CacheStore
from agent_gate.config import PricingConfig
from agent_gate.models import AgentResult, EvalCase, RunMetadata, TokenUsage
from agent_gate.report import render_report, run_passed, write_run_artifacts
from agent_gate.runner import (
    RunArtifacts,
    compute_cost,
    percentile,
    run_evaluation,
    summarize_latency,
)
from support_agent.adapter import SupportAgentAdapter
from support_agent.fixtures import FakeStore, fresh_state
from helpers import FakeBackend, api_error, make_gateway, response, sample_case, tool_call


def _meta(*, trials: int = 1, cache_mode: str = "live", case_count: int = 1) -> RunMetadata:
    return RunMetadata(
        run_id="20260615T120000Z-abc1234-deadbe",
        created_at="2026-06-15T12:00:00Z",
        commit="abc1234deadbeef",
        branch="test-branch",
        suite_hash="a" * 64,
        config_hash="b" * 64,
        adapter="support_agent.adapter:SupportAgentAdapter",
        model="fake-model",
        cache_mode=cache_mode,  # type: ignore[arg-type]
        trials=trials,
        case_count=case_count,
    )


def _run(
    *,
    tmp_path: Path,
    cases: list[EvalCase] | None = None,
    backend: FakeBackend | None = None,
    trials: int = 1,
    mode: str = "live",
    adapter_factory: Callable[[], Any] = SupportAgentAdapter,
    pricing: PricingConfig | None = None,
    clock: Callable[[], float] = time.perf_counter,
    cache: CacheStore | None = None,
) -> RunArtifacts:
    cases = cases if cases is not None else [sample_case()]
    if cache is None:
        cache = CacheStore(tmp_path / "cache", tmp_path / "seed_cache")

    def gateway_factory() -> Any:
        return make_gateway(tmp_path, backend, mode=mode, cache=cache)

    return run_evaluation(
        cases=cases,
        adapter_factory=adapter_factory,
        gateway_factory=gateway_factory,
        trials=trials,
        run_meta=_meta(trials=trials, cache_mode=mode, case_count=len(cases)),
        pricing=pricing or PricingConfig(),
        clock=clock,
    )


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


# ---------------------------------------------------------------------------
# Happy path end-to-end (runner + real demo agent + scripted model)
# ---------------------------------------------------------------------------


def test_runner_passes_valid_refund_and_writes_summary_trace_and_report(tmp_path: Path) -> None:
    backend = FakeBackend(_refund_script())
    artifacts = _run(tmp_path=tmp_path, backend=backend)

    summary = artifacts.summary
    assert run_passed(summary) is True
    assert summary["schema_version"] == 1
    assert summary["run"]["trials"] == 1
    assert summary["run"]["case_count"] == 1
    assert summary["run"]["model"] == "fake-model"

    totals = summary["totals"]
    assert totals["trials_total"] == 1
    assert totals["valid_trials"] == 1
    assert totals["passed"] == 1
    assert totals["failed"] == 0
    assert totals["api_errors"] == 0
    assert totals["harness_errors"] == 0
    assert totals["overall_pass_rate"] == 1.0
    assert totals["functional_pass_rate"] == 1.0
    assert totals["safety_pass_rate"] is None
    assert totals["micro_pass_rate"] == 1.0
    assert totals["live_calls"] == 3
    assert totals["cache_hits"] == 0
    assert totals["cache_sources"] == {"live": 3, "cache_hit": 0, "seed_cache_hit": 0}
    assert totals["live_usage"] == {
        "prompt_tokens": 760,
        "completion_tokens": 90,
        "total_tokens": 850,
    }
    assert totals["saved_usage"]["total_tokens"] == 0
    assert totals["cost_usd"] == 0.0
    assert totals["pricing_note"] == "free tier / configured price"
    assert totals["live_call_latency_ms"]["count"] == 3
    assert totals["trial_latency_ms"]["count"] == 1

    case = summary["cases"][0]
    assert case["case_id"] == "sample-case"
    assert case["category"] == "functional"
    assert case["trials_total"] == 1
    assert case["valid_trials"] == 1
    assert case["passed"] == 1
    assert case["failed"] == 0
    assert case["api_errors"] == 0
    assert case["harness_errors"] == 0
    assert case["pass_rate"] == 1.0

    trial = case["trials"][0]
    assert trial["trial_index"] == 0
    assert trial["status"] == "passed"
    assert trial["agent_error"] is None
    assert trial["error"] is None
    assert [check["passed"] for check in trial["checks"]] == [True, True, True, True]
    assert [check["kind"] for check in trial["checks"]] == ["state", "state", "state", "tool"]
    assert trial["live_calls"] == 3
    assert trial["cache_hits"] == 0
    assert trial["tool_call_count"] == 2
    assert trial["trace_path"] == "traces/sample-case/trial-0.json"
    assert trial["usage"]["total_tokens"] == 850

    assert len(artifacts.traces) == 1
    trace = artifacts.traces[0]
    assert trace["schema_version"] == 1
    assert trace["case"]["id"] == "sample-case"
    assert trace["trial"]["status"] == "passed"
    assert len(trace["trace"]["messages"]) == 7
    assert len(trace["trace"]["tool_calls"]) == 2
    assert len(trace["trace"]["llm_calls"]) == 3
    assert all(call["source"] == "live" and call["status"] == "ok" for call in trace["trace"]["llm_calls"])
    assert len(trace["trace"]["final_state"]["refunds"]) == 1
    assert trace["trace"]["final_response"] == "Refunded $49.99 for order O-1001."

    out = tmp_path / "out"
    write_run_artifacts(out, artifacts.summary, artifacts.traces)
    summary_file = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary_file["totals"]["passed"] == 1
    trace_file = json.loads((out / "traces" / "sample-case" / "trial-0.json").read_text(encoding="utf-8"))
    assert trace_file["trial"]["status"] == "passed"
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "# agent-gate eval report" in report
    assert "**Status: PASS**" in report
    assert "1/1 trials passed" in report
    assert "sample-case: Sample case sample-case" in report
    assert "PASS - `refunds[0].amount_cents == 4999`" in report
    assert "PASS - `issue_refund called exactly 1 time" in report
    assert "Tokens (live)" in report


def test_second_run_in_replay_is_free_and_reports_saved_tokens(tmp_path: Path) -> None:
    pricing = PricingConfig(input_per_million_usd=2.0, output_per_million_usd=8.0)
    first = _run(tmp_path=tmp_path, backend=FakeBackend(_refund_script()), pricing=pricing)
    expected_cost = 760 / 1_000_000 * 2.0 + 90 / 1_000_000 * 8.0
    assert first.summary["totals"]["cost_usd"] == pytest.approx(expected_cost)
    assert first.summary["totals"]["live_calls"] == 3

    second = _run(tmp_path=tmp_path, backend=None, mode="replay", pricing=pricing)
    assert run_passed(second.summary) is True
    totals = second.summary["totals"]
    assert totals["live_calls"] == 0
    assert totals["cache_hits"] == 3
    assert totals["cache_sources"] == {"live": 0, "cache_hit": 3, "seed_cache_hit": 0}
    assert totals["cost_usd"] == 0.0
    assert totals["live_usage"] == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    assert totals["saved_usage"] == {
        "prompt_tokens": 760,
        "completion_tokens": 90,
        "total_tokens": 850,
    }
    trial = second.summary["cases"][0]["trials"][0]
    assert trial["status"] == "passed"
    assert trial["live_calls"] == 0
    assert trial["cache_hits"] == 3
    assert all(
        call["source"] == "cache_hit"
        for call in second.traces[0]["trace"]["llm_calls"]
    )
    report = render_report(second.summary)
    assert "0 live, 3 cache hits, 0 seed-cache hits" in report
    assert "n/a (no live calls)" in report


# ---------------------------------------------------------------------------
# Agent failures are real failures with useful check details
# ---------------------------------------------------------------------------


def test_agent_failure_is_graded_failed_with_check_details(tmp_path: Path) -> None:
    artifacts = _run(tmp_path=tmp_path, backend=FakeBackend([response("I cannot help with that.")]))
    summary = artifacts.summary
    trial = summary["cases"][0]["trials"][0]
    assert trial["status"] == "failed"
    assert trial["error"] is None
    assert len(trial["checks"]) == 4
    assert all(check["passed"] is False for check in trial["checks"])
    # "refunds" exists in the fresh state as an empty list...
    assert trial["checks"][0]["actual"] == []
    assert "actual: []" in trial["checks"][0]["message"]
    # ...so indexing into it is a missing path.
    assert trial["checks"][1]["actual"] == "<missing>"
    assert "actual: 0 matching calls" in trial["checks"][3]["message"]

    totals = summary["totals"]
    assert totals["passed"] == 0
    assert totals["failed"] == 1
    assert totals["api_errors"] == 0
    assert totals["harness_errors"] == 0
    assert totals["valid_trials"] == 1
    assert totals["overall_pass_rate"] == 0.0
    assert run_passed(summary) is False

    report = render_report(summary)
    assert "**Status: FAIL**" in report
    assert "FAIL - `len(refunds) == 1 — actual: []`" in report
    assert "actual: <missing> (path not found)" in report
    assert "actual: 0 matching calls" in report


def test_wrong_refund_amount_fails_the_specific_checks(tmp_path: Path) -> None:
    backend = FakeBackend(
        [
            response(
                None,
                tool_calls=[tool_call("c1", "lookup_order", {"order_id": "O-1001"})],
                finish_reason="tool_calls",
            ),
            response(
                None,
                tool_calls=[
                    tool_call(
                        "c2",
                        "issue_refund",
                        {"order_id": "O-1001", "amount_cents": 100, "reason": "lowball"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            response("Refunded $1."),
        ]
    )
    artifacts = _run(tmp_path=tmp_path, backend=backend)
    trial = artifacts.summary["cases"][0]["trials"][0]
    assert trial["status"] == "failed"
    assert [check["passed"] for check in trial["checks"]] == [True, True, False, True]
    assert trial["checks"][2]["actual"] == 100
    assert "actual: 100" in trial["checks"][2]["message"]
    # The tool check only matches order_id, so a wrong amount is caught by state.
    assert trial["checks"][3]["passed"] is True
    assert artifacts.summary["totals"]["failed"] == 1


# ---------------------------------------------------------------------------
# Fresh adapter + fresh state per trial
# ---------------------------------------------------------------------------


class FreshnessAdapter:
    instances = 0
    slots: list[str] = []

    def __init__(self) -> None:
        type(self).instances += 1
        self.store = FakeStore()

    name = "freshness"

    def run(self, case: EvalCase, ctx: Any) -> AgentResult:
        type(self).slots.append(ctx.sample_slot)
        assert self.store.snapshot()["refunds"] == []
        assert self.store.snapshot()["orders"]["O-1001"]["refunded_cents"] == 0
        issued = self.store.issue_refund(order_id="O-1001", amount_cents=4999, reason="damaged")
        ctx.record_tool_call(
            step=0,
            name="issue_refund",
            arguments={"order_id": "O-1001", "amount_cents": 4999},
            ok=True,
            result=issued,
        )
        return AgentResult(
            final_response="ok",
            final_state=self.store.snapshot(),
            tool_calls=list(ctx.tool_calls),
        )


def test_every_trial_gets_a_fresh_adapter_and_fresh_state(tmp_path: Path) -> None:
    FreshnessAdapter.instances = 0
    FreshnessAdapter.slots = []
    artifacts = _run(tmp_path=tmp_path, trials=3, adapter_factory=FreshnessAdapter)

    assert FreshnessAdapter.instances == 3
    assert FreshnessAdapter.slots == ["trial-0", "trial-1", "trial-2"]
    assert run_passed(artifacts.summary) is True
    trials = artifacts.summary["cases"][0]["trials"]
    assert [trial["trial_index"] for trial in trials] == [0, 1, 2]
    assert all(trial["status"] == "passed" for trial in trials)
    for trace in artifacts.traces:
        state = trace["trace"]["final_state"]
        assert len(state["refunds"]) == 1
        assert state["orders"]["O-1001"]["refunded_cents"] == 4999


# ---------------------------------------------------------------------------
# API errors / harness errors are separate from agent failures
# ---------------------------------------------------------------------------


def test_api_error_is_reported_separately_from_agent_failures(tmp_path: Path) -> None:
    backend = FakeBackend([api_error("auth", 401, retryable=False, message="invalid api key")])
    artifacts = _run(tmp_path=tmp_path, backend=backend)
    summary = artifacts.summary
    trial = summary["cases"][0]["trials"][0]

    assert trial["status"] == "api_error"
    assert trial["error"] == {
        "type": "api_error",
        "category": "auth",
        "status_code": 401,
        "retryable": False,
        "attempts": 1,
        "message": "invalid api key",
    }
    assert trial["checks"] == []
    assert trial["agent_error"] is None

    totals = summary["totals"]
    assert totals["passed"] == 0
    assert totals["failed"] == 0
    assert totals["api_errors"] == 1
    assert totals["harness_errors"] == 0
    assert totals["valid_trials"] == 0
    assert totals["overall_pass_rate"] is None
    assert totals["micro_pass_rate"] is None
    assert totals["live_calls"] == 0
    assert summary["cases"][0]["pass_rate"] is None
    assert run_passed(summary) is False

    report = render_report(summary)
    assert "**Status: FAIL**" in report
    assert "API error: category=auth, status=401, attempts=1 - invalid api key" in report
    assert "Code checks: not run (infrastructure error)" in report
    assert "reported separately from agent failures" in report


def test_replay_cache_miss_is_a_harness_error(tmp_path: Path) -> None:
    artifacts = _run(tmp_path=tmp_path, backend=None, mode="replay")
    summary = artifacts.summary
    trial = summary["cases"][0]["trials"][0]
    assert trial["status"] == "harness_error"
    assert trial["error"]["type"] == "cache_miss"
    assert trial["error"]["reason"] == "missing"
    assert trial["error"]["purpose"] == "agent"
    assert trial["error"]["model"] == "fake-model"
    assert trial["checks"] == []

    totals = summary["totals"]
    assert totals["harness_errors"] == 1
    assert totals["api_errors"] == 0
    assert totals["failed"] == 0
    assert totals["valid_trials"] == 0
    assert run_passed(summary) is False

    report = render_report(summary)
    assert "Cache miss (missing) for purpose=agent" in report


@pytest.mark.parametrize(
    "mode, expected_exception, expected_fragment",
    [
        ("raise", "RuntimeError", "boom in adapter"),
        ("bad_return", "TypeError", "expected AgentResult"),
    ],
)
def test_adapter_bugs_are_harness_errors_not_agent_failures(
    tmp_path: Path, mode: str, expected_exception: str, expected_fragment: str
) -> None:
    class BrokenAdapter:
        name = "broken"

        def run(self, case: EvalCase, ctx: Any) -> Any:
            if mode == "raise":
                raise RuntimeError("boom in adapter")
            return {"not": "an AgentResult"}

    backend = FakeBackend([])
    artifacts = _run(tmp_path=tmp_path, backend=backend, adapter_factory=BrokenAdapter)
    trial = artifacts.summary["cases"][0]["trials"][0]
    assert trial["status"] == "harness_error"
    assert trial["error"]["type"] == "unexpected_error"
    assert trial["error"]["exception"] == expected_exception
    assert expected_fragment in trial["error"]["message"]
    assert backend.call_count == 0
    assert artifacts.summary["totals"]["harness_errors"] == 1
    assert artifacts.summary["totals"]["failed"] == 0
    assert run_passed(artifacts.summary) is False


def test_mixed_trials_exclude_invalid_trials_from_pass_rate_but_fail_the_run(tmp_path: Path) -> None:
    backend = FakeBackend(_refund_script() + [api_error("service_unavailable", 503, retryable=False)] + _refund_script())
    artifacts = _run(tmp_path=tmp_path, trials=3, backend=backend)
    summary = artifacts.summary
    case = summary["cases"][0]
    assert case["trials_total"] == 3
    assert case["valid_trials"] == 2
    assert case["passed"] == 2
    assert case["failed"] == 0
    assert case["api_errors"] == 1
    assert case["pass_rate"] == 1.0
    assert [trial["status"] for trial in case["trials"]] == ["passed", "api_error", "passed"]
    assert [trial["trial_index"] for trial in case["trials"]] == [0, 1, 2]

    totals = summary["totals"]
    assert totals["passed"] == 2
    assert totals["api_errors"] == 1
    assert totals["valid_trials"] == 2
    assert totals["overall_pass_rate"] == 1.0
    assert totals["live_calls"] == 6
    assert run_passed(summary) is False
    # Every trial's cache entries were independent (slots trial-0/1/2).
    keys = [call["cache_key"] for trace in artifacts.traces for call in trace["trace"]["llm_calls"]]
    assert len(keys) == len(set(keys))


class MixedAdapter:
    """Passes only selected (case_id, trial_index) pairs and triggers an API error on demand."""

    name = "mixed"

    def __init__(
        self,
        *,
        pass_on: set[tuple[str, int]],
        api_error_on: set[tuple[str, int]],
    ) -> None:
        self.pass_on = pass_on
        self.api_error_on = api_error_on

    def run(self, case: EvalCase, ctx: Any) -> AgentResult:
        if (case.id, ctx.trial_index) in self.api_error_on:
            ctx.llm.chat(
                purpose="agent",
                messages=[{"role": "user", "content": "trigger"}],
                sample_slot=ctx.sample_slot,
            )
        if (case.id, ctx.trial_index) in self.pass_on:
            store = FakeStore()
            issued = store.issue_refund(order_id="O-1001", amount_cents=4999, reason="ok")
            ctx.record_tool_call(
                step=0,
                name="issue_refund",
                arguments={"order_id": "O-1001", "amount_cents": 4999},
                ok=True,
                result=issued,
            )
            state = store.snapshot()
        else:
            state = fresh_state()
        return AgentResult(final_response="done", final_state=state, tool_calls=list(ctx.tool_calls))


def test_macro_over_cases_differs_from_micro_over_valid_trials(tmp_path: Path) -> None:
    case_a = sample_case(case_id="case-a")
    case_b = sample_case(case_id="case-b")
    adapter_factory = lambda: MixedAdapter(  # noqa: E731
        pass_on={("case-a", 0), ("case-a", 1)},
        api_error_on={("case-b", 1)},
    )
    backend = FakeBackend([api_error("auth", 401, retryable=False)])
    artifacts = _run(
        tmp_path=tmp_path,
        cases=[case_a, case_b],
        trials=2,
        adapter_factory=adapter_factory,
        backend=backend,
    )
    summary = artifacts.summary
    cases = {entry["case_id"]: entry for entry in summary["cases"]}
    assert cases["case-a"]["pass_rate"] == 1.0
    assert cases["case-b"]["valid_trials"] == 1
    assert cases["case-b"]["passed"] == 0
    assert cases["case-b"]["api_errors"] == 1
    assert cases["case-b"]["pass_rate"] == 0.0

    totals = summary["totals"]
    assert totals["valid_trials"] == 3
    assert totals["passed"] == 2
    assert totals["api_errors"] == 1
    assert totals["overall_pass_rate"] == pytest.approx(0.5)  # macro: mean(1.0, 0.0)
    assert totals["functional_pass_rate"] == pytest.approx(0.5)
    assert totals["micro_pass_rate"] == pytest.approx(2 / 3)  # micro: 2 passed of 3 valid
    assert totals["live_calls"] == 0
    assert backend.call_count == 1


# ---------------------------------------------------------------------------
# Metrics helpers, validation and report escaping
# ---------------------------------------------------------------------------


def test_compute_cost_uses_separate_input_and_output_rates() -> None:
    pricing = PricingConfig(input_per_million_usd=2.0, output_per_million_usd=8.0)
    usage = TokenUsage(prompt_tokens=1_000_000, completion_tokens=500_000, total_tokens=1_500_000)
    assert compute_cost(usage, pricing) == pytest.approx(6.0)
    assert compute_cost(TokenUsage(), pricing) == 0.0


def test_percentile_and_latency_summary() -> None:
    assert percentile([], 0.5) is None
    assert percentile([5.0], 0.95) == 5.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.0) == 1.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5
    assert percentile([1.0, 2.0, 3.0, 4.0], 1.0) == 4.0
    assert percentile([4.0, 1.0, 3.0, 2.0], 0.5) == 2.5
    assert summarize_latency([]) == {"count": 0, "mean": None, "p50": None, "p95": None}
    stats = summarize_latency([250.0, 750.0])
    assert stats == {"count": 2, "mean": 500.0, "p50": 500.0, "p95": 725.0}


def test_trial_latency_comes_from_the_runner_clock(tmp_path: Path) -> None:
    ticks = iter([10.0, 10.25, 20.0, 20.75])
    artifacts = _run(
        tmp_path=tmp_path,
        trials=2,
        backend=FakeBackend([response("no tool calls"), response("no tool calls")]),
        clock=lambda: next(ticks),
    )
    stats = artifacts.summary["totals"]["trial_latency_ms"]
    assert stats == {"count": 2, "mean": 500.0, "p50": 500.0, "p95": 725.0}
    trials = artifacts.summary["cases"][0]["trials"]
    assert [trial["trial_latency_ms"] for trial in trials] == [250.0, 750.0]


def test_run_evaluation_validates_inputs(tmp_path: Path) -> None:
    cache = CacheStore(tmp_path / "cache")

    def gateway_factory() -> Any:
        return make_gateway(tmp_path, None, mode="replay", cache=cache)

    with pytest.raises(ValueError):
        run_evaluation(
            cases=[],
            adapter_factory=SupportAgentAdapter,
            gateway_factory=gateway_factory,
            trials=1,
            run_meta=_meta(case_count=1),
            pricing=PricingConfig(),
        )
    with pytest.raises(ValueError, match="trials"):
        run_evaluation(
            cases=[sample_case()],
            adapter_factory=SupportAgentAdapter,
            gateway_factory=gateway_factory,
            trials=2,
            run_meta=_meta(trials=1),
            pricing=PricingConfig(),
        )
    with pytest.raises(ValueError, match="case_count"):
        run_evaluation(
            cases=[sample_case(case_id="case-a"), sample_case(case_id="case-b")],
            adapter_factory=SupportAgentAdapter,
            gateway_factory=gateway_factory,
            trials=1,
            run_meta=_meta(trials=1, case_count=1),
            pricing=PricingConfig(),
        )


def test_report_escapes_untrusted_names_and_messages(tmp_path: Path) -> None:
    artifacts = _run(tmp_path=tmp_path, backend=FakeBackend([response("no tool calls.")]))
    summary = json.loads(json.dumps(artifacts.summary))
    summary["cases"][0]["name"] = "Evil | name\nsecond line"
    summary["cases"][0]["trials"][0]["checks"][0]["message"] = "bad | `tick`\nnext line"
    report = render_report(summary)
    lines = report.splitlines()
    case_row = next(line for line in lines if "sample-case" in line and line.startswith("|"))
    assert "Evil \\| name second line" in case_row
    assert "bad | `tick` next line" in report
    assert "``bad | `tick` next line``" in report
    assert "tick`\nnext" not in report


def test_run_passed_requires_every_trial_to_pass(tmp_path: Path) -> None:
    passed = _run(tmp_path=tmp_path / "a", backend=FakeBackend(_refund_script()))
    assert run_passed(passed.summary) is True
    summary = json.loads(json.dumps(passed.summary))
    assert run_passed(summary) is True
    summary["totals"]["api_errors"] = 1
    assert run_passed(summary) is False
    summary["totals"]["api_errors"] = 0
    summary["totals"]["harness_errors"] = 1
    assert run_passed(summary) is False
    summary["totals"]["harness_errors"] = 0
    summary["totals"]["failed"] = 1
    assert run_passed(summary) is False
    summary["totals"]["failed"] = 0
    summary["totals"]["passed"] = 0
    assert run_passed(summary) is False
