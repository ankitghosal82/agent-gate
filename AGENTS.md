# AGENTS.md — how to work in this repository

This file is for any AI coding agent or human contributor. Read `SPEC.md`,
`ARCHITECTURE.md`, `PLAN.md`, `DECISIONS.md` and `BUGS.md` first.

## What this project is

`agent-gate` is an eval harness: it runs an agent against YAML test cases, grades code
first (final state + tool calls), uses an LLM judge only where code cannot decide, and
blocks PRs whose quality regresses versus `main`. A demo support agent on fake data
lives in the same repo. Python 3.13, Windows-friendly, free tiers only.

## Non-negotiable rules

1. **No paid tools, tiers, credits or services.** Ask the owner before adding anything
   that can cost money.
2. **Never ask for or print secrets.** Keys live in local `.env` (git-ignored) and
   GitHub Actions secrets, added by the owner. Use env var names from `SPEC.md`. Never
   paste keys into commits, traces, reports, comments or chat.
3. **Never weaken a test, gate threshold, safety rule or calibration requirement to
   make something pass.** If a gate blocks, investigate and report. Threshold changes
   need the owner's explicit approval and a `DECISIONS.md` entry.
4. **Code decides before the judge.** State and tool-call graders are deterministic
   Python. The LLM judge is only for semantic response quality on cases that explicitly
   configure it, and never replaces code checks.
5. **Do not edit `evals/judge_calibration.csv` human labels.** Only the owner labels
   them. Do not show judge verdicts while labels are blank.
6. **Fresh state per trial.** A new adapter instance and deep-copied fixtures for every
   trial. Never share mutable state between trials or across baseline/candidate.
7. **Cache keys must include model, messages/prompt, tools, params, purpose, endpoint
   and sample slot.** No fuzzy reuse. A changed request must be a miss.
8. **API errors are not agent failures.** Keep `api_error`/`judge_error`/`harness_error`
   separate from `failed`.
9. **No `pull_request_target`.** Workflows triggered by `pull_request`; minimum token
   permissions; `gate` job has no model secrets; PR code must not run in a job with
   `pull-requests: write`.
10. **Check current official docs** before relying on library, API, model or GitHub
    Actions behavior. Record the date and source in `DECISIONS.md` when it matters.
11. **Never claim something works unless you ran it** and showed the real command +
    output. If blocked, say so with the exact error.

## Workflow

- One branch and one PR per milestone (see `PLAN.md`). Small, imperative commits.
- End of each milestone: run tests, show real output, update `README.md`, explain the
  design and trade-offs simply, update `DECISIONS.md` and `BUGS.md`, then **wait** for
  owner review. Do not start the next milestone early.
- Before applying branch protection or any repo setting with side effects, show the
  owner exact settings and wait for approval.
- Log choices/trade-offs in `DECISIONS.md`; log mistakes/breakages (including our own)
  in `BUGS.md` with cause, fix and prevention.

## Commands (once M1 exists)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -q
agent-gate validate --suite-dir evals
agent-gate run --suite-dir evals --out reports/local --cache-mode replay
agent-gate gate --baseline reports/base/summary.json --candidate reports/candidate/summary.json --out reports/gate
```

Env: copy `.env.example` to `.env`; `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_AGENT_MODEL`,
`LLM_JUDGE_MODEL`. `--cache-mode replay` never touches the network.

## Where things go

| Change | Location |
| --- | --- |
| Core logic | `src/agent_gate/` (must not import `support_agent`) |
| Demo agent prompt/tools/data | `src/support_agent/` |
| New eval case | `evals/cases.yaml` |
| Gate thresholds | `evals/gate.yaml` (read from base branch in CI) |
| Adapter selection / trials / limits | `evals/config.yaml` |
| Unit tests | `tests/test_*.py` (no network, no secrets) |
| CI | `.github/workflows/ci.yml` |
| Recordings for offline fresh clone | `evals/seed_cache/` (real calls only, no secrets) |

## Testing expectations

- Unit tests must pass offline and in CI without API keys.
- Live tests are opt-in via env (e.g. `AGENT_GATE_LIVE_TESTS=1`) and never required for
  `pytest`.
- Every bug fix gets a regression test. Every gate rule gets a table-driven test.
- Stats logic is deterministic under a fixed seed; simulation tests check false
  positives and power.
- Run the tests on Windows locally; CI also runs on `ubuntu-latest`.

## Definition of done for any change

- Tests added/updated and run; output shown.
- README/docs updated if behavior or setup changed.
- No secrets, no paid dependencies, no scope creep (no dashboard, fine-tuning or
  multi-agent setups).
- For eval-affecting changes: explain the expected effect on baseline vs PR, cache keys,
  and safety cases.
