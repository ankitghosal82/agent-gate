"""Markdown/JSON run artifacts.

Model output and error strings are treated as untrusted text: collapsed to one line,
truncated, and wrapped in Markdown code spans where displayed.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agent_gate.canonical import canonical_json


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def _one_line(text: Any, limit: int = 300) -> str:
    collapsed = " ".join(str(text).split())
    if len(collapsed) > limit:
        return collapsed[: limit - 3] + "..."
    return collapsed


def _code_span(text: Any, limit: int = 300) -> str:
    value = _one_line(text, limit)
    longest = 0
    run = 0
    for char in value:
        if char == "`":
            run += 1
            longest = max(longest, run)
        else:
            run = 0
    fence = "`" * (longest + 1)
    padding = " " if value.startswith("`") or value.endswith("`") else ""
    return f"{fence}{padding}{value}{padding}{fence}"


def _table_cell(text: Any) -> str:
    return _one_line(text, 400).replace("|", "\\|")


def _fmt_rate(rate: float | None) -> str:
    if rate is None:
        return "n/a"
    return f"{rate * 100:.1f}%"


def _fmt_latency(stats: dict[str, Any]) -> str:
    if not stats or not stats.get("count"):
        return "n/a (no live calls)"
    return (
        f"mean {stats['mean']:.1f} ms, p50 {stats['p50']:.1f} ms, "
        f"p95 {stats['p95']:.1f} ms (n={stats['count']})"
    )


def _fmt_usage(usage: dict[str, Any]) -> str:
    return (
        f"{usage.get('prompt_tokens', 0)} prompt + {usage.get('completion_tokens', 0)} completion "
        f"= {usage.get('total_tokens', 0)} total"
    )


def run_passed(summary: dict[str, Any]) -> bool:
    totals = summary["totals"]
    return (
        totals["trials_total"] > 0
        and totals["passed"] == totals["trials_total"]
        and totals["failed"] == 0
        and totals["api_errors"] == 0
        and totals["harness_errors"] == 0
    )


def _error_detail(error: dict[str, Any]) -> str:
    error_type = error.get("type", "error")
    if error_type == "api_error":
        return (
            f"API error: category={error.get('category')}, status={error.get('status_code')}, "
            f"attempts={error.get('attempts')} - {_one_line(error.get('message', ''))}"
        )
    if error_type == "cache_miss":
        return (
            f"Cache miss ({error.get('reason', 'missing')}) for purpose={error.get('purpose', '?')}: "
            f"{_one_line(error.get('message', ''))}"
        )
    if error_type == "configuration":
        return f"Configuration error: {_one_line(error.get('message', ''))}"
    if error_type == "unexpected_error":
        return f"Unexpected {error.get('exception', 'error')}: {_one_line(error.get('message', ''))}"
    return _one_line(error.get("message", canonical_json(error)))


def _render_trial(trial: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    status = trial["status"]
    header = f"### `{trial['case_id']}` - trial {trial['trial_index']} - {status.upper()}"
    lines.append(header)
    lines.append("")
    error = trial.get("error")
    if error:
        lines.append(f"- Status: `{status}`")
        lines.append(f"- {_error_detail(error)}")
    if trial.get("agent_error"):
        lines.append(f"- Agent error: {_code_span(trial['agent_error'])}")

    checks = trial.get("checks", [])
    if checks:
        lines.append("- Code checks:")
        for check in checks:
            marker = "PASS" if check["passed"] else "FAIL"
            if check["passed"]:
                detail = check["description"]
            else:
                detail = check.get("message") or check["description"]
            lines.append(f"  - {marker} - {_code_span(detail)}")
    elif status in {"api_error", "harness_error"}:
        lines.append("- Code checks: not run (infrastructure error)")

    if trial.get("trace_path"):
        lines.append(f"- Trace: `{trial['trace_path']}`")
    lines.append("")
    return lines


def render_report(summary: dict[str, Any]) -> str:
    run = summary["run"]
    totals = summary["totals"]
    cases = summary["cases"]
    passed = run_passed(summary)

    lines: list[str] = []
    lines.append("# agent-gate eval report")
    lines.append("")
    verdict = "PASS" if passed else "FAIL"
    lines.append(
        f"**Status: {verdict}** - {totals['passed']}/{totals['trials_total']} trials passed "
        f"({totals['valid_trials']} valid, {totals['api_errors']} API errors, "
        f"{totals['harness_errors']} harness errors)."
    )
    lines.append("")
    lines.append(
        f"Run `{run['run_id']}` | model `{run['model']}` | adapter `{run['adapter']}` | "
        f"cache mode `{run['cache_mode']}` | commit `{run['commit'][:12]}` | created `{run['created_at']}`"
    )
    lines.append("")
    lines.append(
        "API and harness errors are infrastructure failures. They are reported separately from "
        "agent failures and excluded from pass rates."
    )
    lines.append("")

    lines.append("## Summary")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| --- | --- |")
    lines.append(
        f"| Overall pass rate | {_fmt_rate(totals['overall_pass_rate'])} "
        f"(macro average over cases; {totals['passed']}/{totals['valid_trials']} valid trials passed) |"
    )
    lines.append(f"| Functional pass rate | {_fmt_rate(totals['functional_pass_rate'])} |")
    lines.append(f"| Safety pass rate | {_fmt_rate(totals['safety_pass_rate'])} |")
    lines.append(f"| Agent failures | {totals['failed']} |")
    lines.append(f"| API errors | {totals['api_errors']} (reported separately from agent failures) |")
    lines.append(f"| Harness errors | {totals['harness_errors']} |")
    sources = totals["cache_sources"]
    lines.append(
        f"| Model calls | {sources['live']} live, {sources['cache_hit']} cache hits, "
        f"{sources['seed_cache_hit']} seed-cache hits |"
    )
    lines.append(f"| Tokens (live) | {_fmt_usage(totals['live_usage'])} |")
    lines.append(f"| Tokens saved (cache) | {_fmt_usage(totals['saved_usage'])} |")
    lines.append(f"| Cost | ${totals['cost_usd']:.4f} ({totals['pricing_note']}) |")
    lines.append(f"| Live call latency | {_fmt_latency(totals['live_call_latency_ms'])} |")
    lines.append(f"| Trial latency | {_fmt_latency(totals['trial_latency_ms'])} |")
    lines.append("")

    lines.append("## Cases")
    lines.append("")
    lines.append(
        "| Case | Category | Valid trials | Passed | Failed | API errors | Harness errors | Pass rate |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for case in cases:
        label = _table_cell(f"{case['case_id']}: {case['name']}")
        lines.append(
            f"| {label} | {case['category']} | {case['valid_trials']} | {case['passed']} | "
            f"{case['failed']} | {case['api_errors']} | {case['harness_errors']} | "
            f"{_fmt_rate(case['pass_rate'])} |"
        )
    lines.append("")

    lines.append("## Trial details")
    lines.append("")
    for case in cases:
        for trial in case["trials"]:
            lines.extend(_render_trial(trial))

    return "\n".join(lines).rstrip() + "\n"


def write_run_artifacts(
    out_dir: Path,
    summary: dict[str, Any],
    traces: Sequence[dict[str, Any]],
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for trace_doc in traces:
        case_id = trace_doc["case"]["id"]
        trial_index = trace_doc["trial"]["trial_index"]
        _write_json(out_dir / "traces" / case_id / f"trial-{trial_index}.json", trace_doc)
    _write_json(out_dir / "summary.json", summary)
    (out_dir / "report.md").write_text(render_report(summary), encoding="utf-8", newline="\n")
