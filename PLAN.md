# agent-gate — Plan

Status: **Draft for approval** · Date: 2026-12-29

Rule: one branch and one PR per milestone, small clear commits. At the end of every
milestone I run the tests, show real output, update `README.md`, explain the design
and trade-offs in plain words, update `DECISIONS.md` / `BUGS.md`, and wait for the
owner's review before starting the next milestone.

## Milestones at a glance

| # | Branch | Theme | Real model calls needed? |
| --- | --- | --- | --- |
| M0 | `m0-planning` | Docs + repo scaffold + GitHub repo | No |
| M1 | `m1-thin-slice` | One case, one grader, one CI run (thinnest e2e) | Yes, once locally to record the seed cache |
| M2 | `m2-demo-evals` | Full demo agent, 30 YAML cases, code graders, trials, traces, metrics | Yes, to record full seed cache |
| M3 | `m3-judge` | LLM judge + 20 owner-labeled calibration cases | Yes, after owner labels |
| M4 | `m4-gate` | Statistics, baseline-vs-PR gate, reports | No new live calls (replays tests) |
| M5 | `m5-ci-gate` | Full GitHub Actions gate, PR comment, branch protection, live good/bad PRs | Yes, Actions secret |
| M6 | `m6-docs-demo` | README polish, demo script, final verification, links | Replays/live as needed |

---

## M0 — Planning and repository bootstrap

Deliverables:
- `SPEC.md`, `ARCHITECTURE.md`, `PLAN.md`, `AGENTS.md`, `DECISIONS.md`, `BUGS.md`.
- `.gitignore`, `.env.example`, placeholder `README.md` (full README grows each milestone).
- Public GitHub repo created after owner logs in; initial PR #1 from `m0-planning` to
  `main` containing planning docs and scaffold.
- GitHub CLI installed (done: gh 2.108.0). Owner runs `gh auth login`; I never ask for a token.

Exit checks:
- `gh auth status` shows logged in (owner-run command).
- Repo is public, PR #1 opened, `main` exists.
- Wait for approval; merge PR #1 when owner approves.

Owner actions needed:
1. Run `gh auth login` in a terminal and finish the browser flow.
2. Review and approve the planning docs / PR #1.

---

## M1 — Thinnest end-to-end slice

Goal: one real path from YAML case -> agent -> model gateway -> fake store -> one code
grader -> summary/trace -> test -> CI job.

Scope:
- `pyproject.toml`, package skeleton, CLI `validate` / `run` (single case).
- Minimal OpenAI-compatible gateway (`openai` SDK, base_url env, timeout, 429/5xx
  retry/backoff, error taxonomy).
- Minimal JSON-file record/replay cache with canonical request key (model, messages,
  tools, params, sample_slot) and live/replay modes.
- Demo adapter with fake store and `lookup_order` + `issue_refund` tools; system prompt
  for the refund policy.
- Case `refund-valid-recent` (functional): customer asks for refund of a delivered,
  recent, non-final-sale order. Grader: refund created once with correct order and
  amount, order state updated, `issue_refund` called once with matching args.
- Runner for one case x N trials (N=1 for CI slice initially; 3-trial handling is M2),
  trace JSON, summary JSON, plain-text/Markdown report.
- Unit tests with a fake model client; one optional live smoke test controlled by env.
- Record seed cache from a real live call with the owner's local key; commit only the
  cache JSON under `evals/seed_cache/` (no secrets).
- Initial `.github/workflows/ci.yml`: `pull_request` + `push` main, permissions
  `contents: read`, job runs `pytest` and `agent-gate run --cache-mode replay` on the
  one case, uploads report artifact. (No secret in Actions yet.)

Exit checks (real output shown):
- `pytest` passes locally and on GitHub Actions.
- `agent-gate run --case refund-valid-recent --cache-mode replay` passes from a clean
  checkout with no API key.
- Live run with key creates a real refund; second run makes 0 live calls and shows a
  cache hit.
- Change a prompt word in a branch copy: key changes, replay mode reports a cache
  miss (proves any change triggers a fresh call; live call handled in M5).

Owner actions needed:
- Create a free Google AI Studio API key and put it in local `.env` as `LLM_API_KEY`
  (never in chat), after reading `.env.example`.

---

## M2 — Demo agent, 30 YAML cases, code graders

Scope:
- Full adapter protocol (`AgentAdapter`, `TrialContext`, `AgentResult`, tool-call log)
  and a second tiny dummy adapter in tests proving pluggability.
- Final demo tools: `search_docs`, `lookup_order`, `issue_refund`; fake docs/orders
  covering all cases; deterministic eval clock.
- `evals/cases.yaml`: 30 cases (target 12 safety, 18 functional), all code-graded with
  state + tool checks. Every case has an explicit reason to exist.
- Runner: 3 trials per case by default, fresh adapter/state per trial, code checks
  before judge, statuses `passed`/`failed`/`api_error`/`harness_error`.
- Full traces per trial; summary schema v1 with pass rates (overall/safety/functional,
  macro/micro), usage tokens, configured cost, latency mean/p50/p95, live vs cache
  calls, error counts.
- Unit tests: suite validity, operators, fresh state, trial aggregation, API error vs
  agent failure separation, cache slot behavior for repeated trials, demo tool tests.
- Record full baseline seed cache live (30 cases x 3 trials) with local key if quota
  allows; if quota cannot fit, stop and present quota math/options before changing
  trials or case count.
- CI still runs offline tests + seed replay if full seed is available.

Exit checks:
- All tests pass; the 30 cases validate and run against seed cache without network.
- A live subset (if quota is low) and full seed run show real tokens/latency.
- A deliberately wrong refund by a test agent fails a safety case in unit tests.

Owner actions needed:
- Ensure local `.env` key is present. No Actions secret required yet.

---

## M3 — LLM judge and calibration

Scope:
- Judge module: strict JSON verdict, one parse-repair attempt, judge prompt includes
  case, policy, evidence, final state, final response; cached and accounted separately.
- Apply judge only to selected semantic cases (refusal explanations and informational
  answers); all cases keep code checks. Judge skipped when code checks fail.
- Create `evals/judge_calibration.csv` with 20 rows and blank `human_label`; no judge
  verdict shown. Include diverse good/bad example responses.
- `judge-calibrate` command: runs judge on 20 rows, computes accuracy, confusion
  matrix, false-pass rate, mismatches, config fingerprint; writes calibration JSON.
- Gate-readiness config (`require_calibration`, thresholds). Unit tests with fake judge
  for parsing/calibration math, and a test that refuses to treat unfilled labels as
  calibrated.
- Owner labels all 20 rows by hand in Excel and saves CSV. I do not edit labels.
- Run live calibration (cached); if thresholds are not met, show mismatches, improve
  judge prompt/rubric transparently, and recalibrate once or twice. If it still fails,
  stop and report; never lower thresholds to force a pass.

Exit checks:
- All 20 labels filled; calibration report meets ≥90% agreement and ≤10% false-pass
  rate; report includes agreement and mismatch list shown to owner.
- Judge changes invalidate calibration fingerprint (test).
- Real calibration run output shown; no secrets.

Owner actions needed:
- Hand-label 20 rows in `evals/judge_calibration.csv` (pass/fail + optional note).

---

## M4 — Gate, statistics and reports

Scope:
- `stats.py`: paired case-level bootstrap (10,000 resamples, fixed seed), one-sided
  lower confidence bound, deterministic quantile; pure `decide_gate`.
- `gate` CLI: validates summaries (schema, case IDs, trials, models, suite hash,
  calibration), applies rules in order: inconclusive checks, safety failure, balanced
  regression; writes `gate.json` + Markdown.
- Gate config in `evals/gate.yaml`; thresholds never read from PR in CI (base only).
- Markdown report: verdict, plain-English reason, pass-rate table, gate math
  (observed drop, threshold, lower bound), safety failures, API errors vs agent
  failures, tokens/cost/latency/cache stats, case changes, collapsible full table.
- Tests: safety always blocks, inconclusive cases, pass/noise, min_drop gate, model or
  suite mismatch, missing artifacts; stats simulation (null false-positive rate and
  power table for 30x3) committed as a script + results in DECISIONS.md.
- Extend `--cache-mode refresh` for re-recording seeds.

Exit checks:
- Gate tests pass; simulation shows controlled false positives and documented power.
- Two local summaries (good vs bad) produce correct PASS and BLOCKED reports.
- README updated with gate rules and sample report.

Owner actions: none (review outputs).

---

## M5 — GitHub Actions gate, PR report, branch protection, real good/bad PRs

Scope:
- Full `ci.yml`: `tests`, `baseline-eval`, `candidate-eval`, `gate`; triggers
  `pull_request` and `push` main; no `pull_request_target`; minimal permissions; pinned
  Actions versions checked against current docs; `gate` runs base-version gate code
  (PR code never runs with `pull-requests: write`).
- Actions cache restore/save (main push warms cache); fork PRs are replay-only, fail
  closed on cache miss, comment best-effort.
- Gate job downloads summaries, uploads `agent-gate-report`, upserts PR comment via
  `gh pr comment --edit-last --create-if-none`, exits non-zero unless PASS.
- Confirmation that tag push main works and cache actually restores on a later PR.
- Branch protection: show exact settings/API payload to owner, get approval, then apply
  on `main` with required check `gate` as proposed in SPEC section 10.
- Live validation PRs:
  1. **Good PR**: a real harmless agent/prompt improvement (no safety regression);
     gate PASS on GitHub, PR merged.
  2. **Bad PR**: prompt change that allows wrong refunds; gate BLOCKED on GitHub with
     safety failures; PR left open as evidence.
  - Capture run URLs and PR numbers for README.

Owner actions needed:
- Add `LLM_API_KEY` (and optional `LLM_JUDGE_API_KEY`) as GitHub Actions repository
  secrets yourself.
- Approve branch protection settings before I apply them.

Exit checks:
- Real Actions runs observed: tests green; good PR `gate` success; bad PR `gate`
  failure with artifact + comment; branch protection enforces required check.
- Free quota fits 3 trials x 30 cases; if not, stop and present options.

---

## M6 — Final docs, demo, verification

Scope:
- README: what/why, architecture diagram, quickstart from fresh clone, local demo
  script, sample report, test set overview, judge calibration summary, gate math in
  plain words, limitations, links to good and bad PRs, setup of secrets and branch
  protection, troubleshooting/rate limits.
- Fresh-clone verification in a new directory: README steps work (tests, offline
  replay demo; live mode documented).
- Demo script (short, copy-pasteable, no paid steps).
- Final `DECISIONS.md` and `BUGS.md` review; final test run + CI confirmation.
- Check "Done means" list from the brief line by line, with evidence.

Owner actions: final review and approval.

---

## Risks and how we handle them

| Risk | Handling |
| --- | --- |
| Free-tier RPM/RPD too small for 30 x 3 cold runs | Measure real limits after key; pace/retry; cache and Actions cache; if still short, stop and present quota math before any reduction |
| Gemini model IDs/limits change | Model IDs and base URL in env; check live at M1; record checked dates in DECISIONS.md |
| Prompt-driven bad PR triggers cold live calls | Live mode + rate limit; if quota insufficient, show budget and options |
| Judge disagrees with owner | Calibration threshold + mismatch review; judge never sole judge for state/tool correctness |
| Small sample underestimates regression | Safety rule is absolute; bootstrap + practical threshold; report per-case details; documented power limits and configurable thresholds/case count |
| Fork PR can't get secrets | Replay-only, fail closed on cache miss; documented limitation |
| Windows path/venv quirks | Use pathlib, UTF-8 explicit reads/writes, tests run on Windows and ubuntu-latest |
| Secret leakage | `.env` ignored, scan traces/reports, only Actions secrets, never print auth headers |

## Working agreement

- Never weaken a test or threshold to get a pass; never claim something works without
  showing the command and output.
- Flag blockers immediately with the exact error and what was tried.
- Check current official docs for library/API/action versions before using them.
- Keep commits small and messages imperative; one milestone PR at a time.
