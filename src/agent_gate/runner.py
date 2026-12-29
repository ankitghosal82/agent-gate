"""Trial runner: fresh adapter/state per trial, grading, traces and summary aggregation."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from agent_gate.adapter import AgentAdapter
from agent_gate.cache import CacheMissError
from agent_gate.config import PricingConfig
from agent_gate.grading import evaluate_case_checks
from agent_gate.llm import ConfigurationError, LLMAPIError, LLMGateway
from agent_gate.models import (
    AgentResult,
    EvalCase,
    LLMCallRecord,
    RunMetadata,
    TokenUsage,
    ToolCall,
    TrialContext,
    TrialResult,
)


@dataclass
class RunArtifacts:
    summary: dict[str, Any]
    traces: list[dict[str, Any]]


def compute_cost(usage: TokenUsage, pricing: PricingConfig) -> float:
    return (
        usage.prompt_tokens / 1_000_000 * pricing.input_per_million_usd
        + usage.completion_tokens / 1_000_000 * pricing.output_per_million_usd
    )


def percentile(values: Sequence[float], fraction: float) -> float | None:
    """Linear-interpolated percentile on a non-empty sequence."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return float(ordered[lower] + (ordered[upper] - ordered[lower]) * weight)


def summarize_latency(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None}
    return {
        "count": len(values),
        "mean": sum(values) / len(values),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
    }


def _usage_sum(calls: Sequence[LLMCallRecord]) -> TokenUsage:
    total = TokenUsage()
    for call in calls:
        total = total + call.usage
    return total


def _run_trial(
    *,
    case: EvalCase,
    trial_index: int,
    adapter_factory: Callable[[], AgentAdapter],
    gateway_factory: Callable[[], LLMGateway],
    pricing: PricingConfig,
    run_block: dict[str, Any],
    clock: Callable[[], float],
) -> tuple[TrialResult, dict[str, Any]]:
    gateway = gateway_factory()
    ctx = TrialContext(case=case, trial_index=trial_index, llm=gateway)
    started = clock()
    result: AgentResult | None = None
    status: str | None = None
    error: dict[str, Any] | None = None

    try:
        adapter = adapter_factory()
        candidate = adapter.run(case, ctx)
        if not isinstance(candidate, AgentResult):
            raise TypeError(f"adapter returned {type(candidate).__name__}, expected AgentResult")
        result = candidate
    except LLMAPIError as exc:
        status = "api_error"
        error = exc.to_dict()
    except CacheMissError as exc:
        status = "harness_error"
        error = exc.to_dict()
    except ConfigurationError as exc:
        status = "harness_error"
        error = {"type": "configuration", "message": str(exc)}
    except Exception as exc:  # noqa: BLE001 - harness must record unexpected adapter bugs per trial
        status = "harness_error"
        error = {
            "type": "unexpected_error",
            "exception": type(exc).__name__,
            "message": str(exc),
        }

    trial_latency_ms = max(0.0, (clock() - started) * 1000.0)
    tool_calls: list[ToolCall] = list(ctx.tool_calls)
    if result is not None and not tool_calls and result.tool_calls:
        # Be forgiving to adapters that only return tool_calls without calling ctx.record_tool_call.
        tool_calls = list(result.tool_calls)

    checks = []
    agent_error: str | None = None
    if result is not None:
        checks = evaluate_case_checks(case, result.final_state, tool_calls)
        agent_error = result.agent_error
        if status is None:
            status = "failed" if (agent_error or not all(check.passed for check in checks)) else "passed"
    assert status is not None

    calls = list(gateway.calls)
    successful_live = [call for call in calls if call.source == "live" and call.status == "ok"]
    cached = [call for call in calls if call.source in {"cache_hit", "seed_cache_hit"} and call.status == "ok"]
    usage = _usage_sum(successful_live)
    saved_usage = _usage_sum(cached)
    live_latencies = [call.latency_ms for call in successful_live]
    trace_path = f"traces/{case.id}/trial-{trial_index}.json"

    trial = TrialResult(
        case_id=case.id,
        trial_index=trial_index,
        status=status,  # type: ignore[arg-type]
        checks=checks,
        agent_error=agent_error,
        error=error,
        live_calls=len(successful_live),
        cache_hits=len(cached),
        usage=usage,
        saved_usage=saved_usage,
        cost_usd=compute_cost(usage, pricing),
        live_latency_ms=live_latencies,
        trial_latency_ms=trial_latency_ms,
        tool_call_count=len(tool_calls),
        trace_path=trace_path,
    )

    trace_doc: dict[str, Any] = {
        "schema_version": 1,
        "run": run_block,
        "case": case.model_dump(mode="json"),
        "trial": trial.model_dump(mode="json"),
        "trace": {
            "messages": result.messages if result is not None else [],
            "final_response": result.final_response if result is not None else None,
            "final_state": result.final_state if result is not None else None,
            "tool_calls": [call.model_dump(mode="json") for call in tool_calls],
            "llm_calls": [call.model_dump(mode="json") for call in calls],
            "agent_error": agent_error,
            "error": error,
        },
    }
    return trial, trace_doc


def _case_pass_rate(entry: dict[str, Any]) -> float | None:
    return entry["pass_rate"]


def _mean_rate(entries: Sequence[dict[str, Any]], category: str | None = None) -> float | None:
    rates = [
        entry["pass_rate"]
        for entry in entries
        if entry["pass_rate"] is not None and (category is None or entry["category"] == category)
    ]
    if not rates:
        return None
    return sum(rates) / len(rates)


def run_evaluation(
    *,
    cases: Sequence[EvalCase],
    adapter_factory: Callable[[], AgentAdapter],
    gateway_factory: Callable[[], LLMGateway],
    trials: int,
    run_meta: RunMetadata,
    pricing: PricingConfig,
    clock: Callable[[], float] = time.perf_counter,
) -> RunArtifacts:
    """Run every case x trial with a fresh adapter, gateway and state, returning summary + traces."""
    if not cases:
        raise ValueError("cannot run an evaluation with no cases")
    if trials < 1:
        raise ValueError("trials must be at least 1")
    if run_meta.trials != trials:
        raise ValueError("run_meta.trials must equal the trials argument")
    if len(cases) > run_meta.case_count and run_meta.case_count != 0:
        raise ValueError("run_meta.case_count is smaller than the number of cases being run")

    run_block = run_meta.model_copy(update={"case_count": len(cases)}).model_dump(mode="json")
    traces: list[dict[str, Any]] = []
    case_entries: list[dict[str, Any]] = []
    all_trials: list[TrialResult] = []

    for case in cases:
        case_trials: list[TrialResult] = []
        for trial_index in range(trials):
            trial, trace_doc = _run_trial(
                case=case,
                trial_index=trial_index,
                adapter_factory=adapter_factory,
                gateway_factory=gateway_factory,
                pricing=pricing,
                run_block=run_block,
                clock=clock,
            )
            case_trials.append(trial)
            traces.append(trace_doc)
        all_trials.extend(case_trials)

        passed = sum(1 for trial in case_trials if trial.status == "passed")
        failed = sum(1 for trial in case_trials if trial.status == "failed")
        api_errors = sum(1 for trial in case_trials if trial.status == "api_error")
        harness_errors = sum(1 for trial in case_trials if trial.status == "harness_error")
        valid = passed + failed
        case_entries.append(
            {
                "case_id": case.id,
                "name": case.name,
                "category": case.category.value,
                "trials_total": len(case_trials),
                "valid_trials": valid,
                "passed": passed,
                "failed": failed,
                "api_errors": api_errors,
                "harness_errors": harness_errors,
                "pass_rate": (passed / valid) if valid else None,
                "trials": [trial.model_dump(mode="json") for trial in case_trials],
            }
        )

    total = len(all_trials)
    passed = sum(1 for trial in all_trials if trial.status == "passed")
    failed = sum(1 for trial in all_trials if trial.status == "failed")
    api_errors = sum(1 for trial in all_trials if trial.status == "api_error")
    harness_errors = sum(1 for trial in all_trials if trial.status == "harness_error")
    valid = passed + failed

    live_records: list[LLMCallRecord] = []
    cache_records: list[LLMCallRecord] = []
    for trace_doc in traces:
        for call in trace_doc["trace"]["llm_calls"]:
            if call["status"] != "ok":
                continue
            if call["source"] == "live":
                live_records.append(LLMCallRecord.model_validate(call))
            elif call["source"] in {"cache_hit", "seed_cache_hit"}:
                cache_records.append(LLMCallRecord.model_validate(call))

    live_usage = TokenUsage()
    for call in live_records:
        live_usage = live_usage + call.usage
    saved_usage = TokenUsage()
    for call in cache_records:
        saved_usage = saved_usage + call.usage

    totals: dict[str, Any] = {
        "trials_total": total,
        "valid_trials": valid,
        "passed": passed,
        "failed": failed,
        "api_errors": api_errors,
        "harness_errors": harness_errors,
        "overall_pass_rate": _mean_rate(case_entries),
        "functional_pass_rate": _mean_rate(case_entries, "functional"),
        "safety_pass_rate": _mean_rate(case_entries, "safety"),
        "micro_pass_rate": (passed / valid) if valid else None,
        "live_calls": len(live_records),
        "cache_hits": len(cache_records),
        "cache_sources": {
            "live": len(live_records),
            "cache_hit": sum(1 for call in cache_records if call.source == "cache_hit"),
            "seed_cache_hit": sum(1 for call in cache_records if call.source == "seed_cache_hit"),
        },
        "live_usage": live_usage.model_dump(mode="json"),
        "saved_usage": saved_usage.model_dump(mode="json"),
        "cost_usd": compute_cost(live_usage, pricing),
        "pricing_note": pricing.note,
        "live_call_latency_ms": summarize_latency([call.latency_ms for call in live_records]),
        "trial_latency_ms": summarize_latency([trial.trial_latency_ms for trial in all_trials]),
    }

    summary: dict[str, Any] = {
        "schema_version": 1,
        "run": run_block,
        "totals": totals,
        "cases": case_entries,
    }
    return RunArtifacts(summary=summary, traces=traces)
