"""Command-line entry point for agent-gate."""

from __future__ import annotations

import argparse
import re
import secrets
import subprocess
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from agent_gate.adapter import AdapterLoadError, load_adapter_factory
from agent_gate.cache import CacheStore
from agent_gate.canonical import utc_now_iso
from agent_gate.config import (
    ConfigError,
    RunConfig,
    RuntimeSettings,
    config_hash,
    load_run_config,
)
from agent_gate.llm import LLMGateway, OpenAIBackend, RateLimiter
from agent_gate.models import RunMetadata
from agent_gate.report import run_passed, write_run_artifacts
from agent_gate.runner import run_evaluation
from agent_gate.suite import LoadedSuite, SuiteError, load_suite


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-gate",
        description="Run AI-agent evaluations against YAML cases with code graders and a replayable cache.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser("validate", help="validate config, cases and adapter import")
    validate_parser.add_argument("--suite-dir", default="evals", help="suite directory (default: evals)")
    validate_parser.set_defaults(handler=_cmd_validate)

    run_parser = subparsers.add_parser("run", help="run evaluation trials and write reports")
    run_parser.add_argument("--suite-dir", default="evals", help="suite directory (default: evals)")
    run_parser.add_argument("--out", default="reports/local", help="output directory (default: reports/local)")
    run_parser.add_argument(
        "--cache-mode",
        choices=("live", "replay", "refresh"),
        default="live",
        help="live: replay hits and record misses; replay: only cached calls, never network; refresh: call live and replace entries",
    )
    run_parser.add_argument("--case", dest="case_id", default=None, help="run only this case id")
    run_parser.set_defaults(handler=_cmd_run)
    return parser


def _load_bundle(suite_dir: Path) -> tuple[RunConfig, LoadedSuite, str, str]:
    if not suite_dir.is_dir():
        raise ConfigError(f"suite directory not found: {suite_dir}")
    config = load_run_config(suite_dir / "config.yaml")
    loaded = load_suite(suite_dir / "cases.yaml")
    return config, loaded, loaded.sha256, config_hash(config)


def _git_value(*args: str) -> str:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=Path.cwd(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    value = completed.stdout.strip()
    if completed.returncode != 0 or not value:
        return "unknown"
    return value


def _make_run_metadata(
    *,
    config: RunConfig,
    suite_sha: str,
    config_sha: str,
    model: str,
    cache_mode: str,
    case_count: int,
) -> RunMetadata:
    now = datetime.now(timezone.utc)
    commit = _git_value("rev-parse", "HEAD")
    branch = _git_value("rev-parse", "--abbrev-ref", "HEAD")
    commit_tag = commit[:7] if re.fullmatch(r"[0-9a-fA-F]{7,40}", commit) else "local"
    run_id = f"{now.strftime('%Y%m%dT%H%M%SZ')}-{commit_tag}-{secrets.token_hex(3)}"
    return RunMetadata(
        run_id=run_id,
        created_at=utc_now_iso(now),
        commit=commit,
        branch=branch,
        suite_hash=suite_sha,
        config_hash=config_sha,
        adapter=config.adapter,
        model=model,
        cache_mode=cache_mode,  # type: ignore[arg-type]
        trials=config.trials,
        case_count=case_count,
    )


def _cmd_validate(args: argparse.Namespace) -> int:
    suite_dir = Path(args.suite_dir).resolve()
    config, loaded, _, _ = _load_bundle(suite_dir)
    try:
        load_adapter_factory(config.adapter)
    except AdapterLoadError as exc:
        raise ConfigError(str(exc)) from exc
    cases = loaded.suite.cases
    functional = sum(1 for case in cases if case.category.value == "functional")
    safety = sum(1 for case in cases if case.category.value == "safety")
    state_checks = sum(len(case.state_checks) for case in cases)
    tool_checks = sum(len(case.tool_checks) for case in cases)
    print(
        f"Valid: {len(cases)} case(s) ({functional} functional, {safety} safety); "
        f"{state_checks} state check(s), {tool_checks} tool check(s); "
        f"adapter {config.adapter}; trials={config.trials}."
    )
    return 0


def _collapse(text: Any, limit: int = 300) -> str:
    value = " ".join(str(text).split())
    return value if len(value) <= limit else value[: limit - 3] + "..."


def _trial_failure_reason(trial: dict[str, Any]) -> str:
    status = trial["status"]
    error = trial.get("error") or {}
    if status == "failed":
        if trial.get("agent_error"):
            return f"agent error: {_collapse(trial['agent_error'])}"
        failed = [check["message"] for check in trial.get("checks", []) if not check["passed"]]
        return "; ".join(failed) if failed else "code checks failed"
    if error.get("type") == "api_error":
        return (
            f"API error [{error.get('category')}, status={error.get('status_code')}, "
            f"attempts={error.get('attempts')}]: {_collapse(error.get('message', ''))}"
        )
    if error.get("type") == "cache_miss":
        return f"cache miss ({error.get('reason')}): {_collapse(error.get('message', ''))}"
    if error.get("type") == "configuration":
        return f"configuration error: {_collapse(error.get('message', ''))}"
    if error.get("type") == "unexpected_error":
        return f"unexpected {error.get('exception')}: {_collapse(error.get('message', ''))}"
    if error:
        return f"{error.get('type', 'error')}: {_collapse(error.get('message', error))}"
    return status


def _print_summary(summary: dict[str, Any], out_dir: Path) -> None:
    totals = summary["totals"]
    verdict = "PASS" if run_passed(summary) else "FAIL"
    print(f"Eval result: {verdict} ({totals['passed']}/{totals['trials_total']} trials passed)")
    for case in summary["cases"]:
        rate = "n/a" if case["pass_rate"] is None else f"{case['pass_rate'] * 100:.1f}%"
        print(
            f"  {case['case_id']}: {rate} ({case['passed']}/{case['valid_trials']} valid trials, "
            f"{case['api_errors']} API errors, {case['harness_errors']} harness errors)"
        )
        for trial in case["trials"]:
            if trial["status"] != "passed":
                print(
                    f"    ! trial {trial['trial_index']} [{trial['status']}]: "
                    f"{_trial_failure_reason(trial)}"
                )
    sources = totals["cache_sources"]
    print(
        f"Model calls: {sources['live']} live, {sources['cache_hit']} cache hits, "
        f"{sources['seed_cache_hit']} seed-cache hits"
    )
    print(
        f"Tokens: {totals['live_usage']['total_tokens']} live, "
        f"{totals['saved_usage']['total_tokens']} saved by cache; "
        f"cost ${totals['cost_usd']:.4f} ({totals['pricing_note']})"
    )
    print(f"Report: {out_dir / 'report.md'}")
    print(f"Summary: {out_dir / 'summary.json'}")


def _cmd_run(args: argparse.Namespace) -> int:
    suite_dir = Path(args.suite_dir).resolve()
    config, loaded, suite_sha, cfg_sha = _load_bundle(suite_dir)
    cases = list(loaded.suite.cases)
    if args.case_id is not None:
        cases = [case for case in cases if case.id == args.case_id]
        if not cases:
            available = ", ".join(case.id for case in loaded.suite.cases)
            raise ConfigError(f"unknown case id {args.case_id!r}; available: {available}")

    mode: str = args.cache_mode
    settings = RuntimeSettings.from_env(require_api_key=mode != "replay")
    try:
        adapter_factory = load_adapter_factory(config.adapter)
    except AdapterLoadError as exc:
        raise ConfigError(str(exc)) from exc

    cache_dir = Path(config.cache.dir)
    if not cache_dir.is_absolute():
        cache_dir = Path.cwd() / cache_dir
    seed_dir = Path(config.cache.seed_dir)
    if not seed_dir.is_absolute():
        seed_dir = suite_dir / seed_dir
    cache = CacheStore(cache_dir, seed_dir)

    backend: OpenAIBackend | None = None
    if mode in {"live", "refresh"}:
        backend = OpenAIBackend(
            api_key=settings.api_key,
            base_url=settings.base_url,
            timeout_seconds=config.llm.timeout_seconds,
        )
    limiter = RateLimiter(settings.rpm)

    def gateway_factory() -> LLMGateway:
        return LLMGateway(
            endpoint=settings.base_url,
            model=settings.model,
            cache=cache,
            mode=mode,
            backend=backend,
            rate_limiter=limiter,
            max_attempts=config.llm.max_attempts,
            backoff_base_seconds=config.llm.backoff_base_seconds,
            backoff_cap_seconds=config.llm.backoff_cap_seconds,
        )

    run_meta = _make_run_metadata(
        config=config,
        suite_sha=suite_sha,
        config_sha=cfg_sha,
        model=settings.model,
        cache_mode=mode,
        case_count=len(cases),
    )

    try:
        artifacts = run_evaluation(
            cases=cases,
            adapter_factory=adapter_factory,
            gateway_factory=gateway_factory,
            trials=config.trials,
            run_meta=run_meta,
            pricing=config.pricing,
        )
    finally:
        if backend is not None:
            backend.close()

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = Path.cwd() / out_dir
    write_run_artifacts(out_dir, artifacts.summary, artifacts.traces)
    _print_summary(artifacts.summary, out_dir)
    return 0 if run_passed(artifacts.summary) else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    env_file = Path.cwd() / ".env"
    if env_file.is_file():
        load_dotenv(dotenv_path=env_file, override=False)
    try:
        return int(args.handler(args))
    except (ConfigError, SuiteError, AdapterLoadError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
