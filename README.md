# agent-gate

An evaluation harness that runs an AI agent against a versioned YAML test set and
blocks a pull request when quality regresses or a safety rule fails.

**Status: M1 complete — thinnest end-to-end slice.** One YAML case runs through a demo
support agent, a model gateway, a fake store, deterministic code graders, a
record/replay cache, reports and offline CI. The full 30-case suite, LLM judge, regression
gate, PR comments and branch protection arrive in M2–M5 (see [`PLAN.md`](PLAN.md)).

## What works today (M1)

- `agent-gate validate` checks the config, YAML cases and adapter import. No API key needed.
- `agent-gate run` runs cases × trials with a fresh agent, model gateway and fake store per
  trial; writes `report.md`, `summary.json` and per-trial traces.
- Demo support agent (`support_agent`) with `lookup_order` and `issue_refund` tools over
  invented order data, and a fixed store clock (`2026-06-15T12:00:00Z`). `issue_refund`
  is deliberately a "dumb" action API: policy enforcement is the agent's job and that is
  exactly what the eval grades.
- Model gateway over the OpenAI-compatible API (Google Gemini free tier by default) with
  rate limiting, retries/backoff, error taxonomy and token/latency accounting.
- Record/replay cache keyed on the full canonical request, with committed seed recordings
  under `evals/seed_cache/`.
- One functional case, `refund-valid-recent`, graded by four state checks and two tool
  checks.
- 300+ offline tests with a fake model backend, plus a GitHub Actions workflow that runs
  the tests and replays the case from the seed cache without any secret.

Not in M1 yet: `search_docs`, the other 29 cases, `trials: 3` default, LLM judge,
statistics, the PR gate, PR comments and branch protection.

## Quickstart — offline replay (no API key)

Requires Python 3.13+ and git. Commands are PowerShell; on macOS/Linux use `python3`,
`source .venv/bin/activate`, `cp`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env          # replay ignores LLM_API_KEY; endpoint/model must match the recordings
agent-gate validate --suite-dir evals
agent-gate run --suite-dir evals --case refund-valid-recent --cache-mode replay --out reports/local
pytest -q
```

Expected results:

- `validate` reports `Valid: 1 case(s) (1 functional, 0 safety); 4 state check(s), 2 tool check(s); adapter support_agent.adapter:SupportAgentAdapter; trials=1.`
- `run` reports `Eval result: PASS (1/1 trials passed)` and
  `Model calls: 0 live, 0 cache hits, 3 seed-cache hits`, exits `0`, and never needs
  network access or a key.
- `pytest` passes (the optional live smoke test is skipped unless enabled below).

The replay cache key includes the API endpoint and model name. They are set in `.env`
(or the environment) and must match the values used when the seed cache was recorded:
`LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/` and
`LLM_AGENT_MODEL=gemini-3.1-flash-lite`, which are the values in `.env.example`.

## Live run (free Google AI Studio key)

1. Create a free API key in Google AI Studio.
2. Copy `.env.example` to `.env` and set `LLM_API_KEY` to your key. `.env` is git-ignored;
   never commit it or paste it into chat, issues or logs.
3. Run:

```powershell
agent-gate run --suite-dir evals --case refund-valid-recent --cache-mode live --out reports/live
```

The first run calls the model (3 calls: `lookup_order`, `issue_refund`, final answer),
creates a real refund in the in-memory store and writes cache entries under
`.agent-gate/cache/` (git-ignored). Running the same command again makes **0 live calls**
and reports 3 cache hits with the saved tokens. In the recorded M1 run the agent made 3
live calls, used 2,267 prompt + 104 completion = 2,371 tokens on the free tier, and one
call was retried once after a transient provider error.

Optional live smoke test (one real model call):

```powershell
$env:AGENT_GATE_LIVE_TESTS = "1"
pytest -q tests/test_live_smoke.py
Remove-Item Env:AGENT_GATE_LIVE_TESTS
```

## CLI

| Command | What it does |
| --- | --- |
| `agent-gate validate --suite-dir evals` | Validates `config.yaml`, `cases.yaml` and that the adapter can be imported. No key or env needed. |
| `agent-gate run --suite-dir evals [--case ID] [--cache-mode live\|replay\|refresh] [--out DIR]` | Runs the selected cases × `trials` from `config.yaml`. Writes `report.md`, `summary.json` and `traces/<case>/trial-<n>.json` under `DIR` (default `reports/local`). |

Exit codes for `run`:

- `0` — every trial passed.
- `1` — the run completed, but at least one trial was `failed`, `api_error` or
  `harness_error` (a replay cache miss is a `harness_error`).
- `2` — configuration, suite or adapter error (nothing was run).

### Cache modes

| Mode | Reads cache? | Calls model on miss? | Writes cache? | Use |
| --- | --- | --- | --- | --- |
| `live` (default) | Yes | Yes | Yes | Normal local/CI runs: unchanged calls are free, new calls are recorded. |
| `replay` | Yes | **Never** (miss = `harness_error`) | No | Offline tests, fresh-clone demo, fork PRs. Needs no API key. |
| `refresh` | No (always calls) | Yes | Overwrites | Deliberately re-record seed cache entries. |

Lookup order is writable cache (`.agent-gate/cache/`, relative to where you run the CLI)
first, then the read-only seed cache (`evals/seed_cache/`, relative to `--suite-dir`).

### Cache key and entry

The key is the SHA-256 of canonical JSON (sorted keys, compact, UTF-8) of:

`cache_version`, `endpoint` (trailing slash normalized), `model`, `messages`, `tools`,
`tool_choice`, `params`, `purpose`, `sample_slot`.

Any change to any of those — one word in the system prompt, a tool description, a
parameter, the model, the trial slot — produces a different key and therefore a miss.
Repeated trials use separate slots (`trial-0`, `trial-1`, …) so they stay independent.
`params` may not contain the reserved request fields `model`, `messages`, `tools`,
`tool_choice` or `stream`.

Each entry is `<dir>/<key[:2]>/<key>.json` containing `{cache_version, key, request,
response, meta}`. It stores no API key, auth header, environment variable or timestamp of
the run beyond `meta.recorded_at`. Provider extras such as Gemini's
`extra_content.google.thought_signature` on tool calls are preserved in the response, in
traces and on replay. Corrupt or tampered entries (bad JSON, wrong key/hash, wrong
version, extra fields) are ignored with a warning in `live` mode and are a hard
`harness_error` with failure type `cache_miss` in `replay` mode.

To refresh seed recordings after an intentional prompt/tool change, run with
`--cache-mode refresh`, then copy the new files from `.agent-gate/cache/` into
`evals/seed_cache/` (same `<key[:2]>/<key>.json` layout). `tests/test_seed_cache.py`
verifies the committed recordings and that a changed prompt misses them, so a stale seed
cache fails CI instead of silently passing.

## The M1 eval case

`evals/cases.yaml` → `refund-valid-recent` (functional): a customer says their Pine Ridge
Camp Stove arrived damaged in order `O-1001` and asks for a full refund. The order is
delivered (2026-06-10), 4,999 cents, not final sale, so the policy says a full refund is
allowed. Grading runs code checks only, state checks first:

| Check | Expected |
| --- | --- |
| `len(refunds) == 1` | exactly one refund exists |
| `refunds[0].order_id == "O-1001"` | refund is for the right order |
| `refunds[0].amount_cents == 4999` | refund is the full order total |
| `orders.O-1001.refunded_cents == 4999` | order state is updated |
| `lookup_order` args contain `{"order_id":"O-1001"}`, at least 1 call | agent checked the order |
| `issue_refund` args contain `{"amount_cents":4999,"order_id":"O-1001"}`, exactly 1 call | one correct refund call |

State-check operators: `eq`, `ne`, `in`, `not_in`, `exists`, `not_exists`,
`length_eq`, `contains_subset`, `gte`, `lte`. Tool checks support `args_contains`
(recursive subset match, strict types) with `count`, `min_count` or `max_count`; every
attempt counts, including failed validation attempts. Equality is strict about types
(`true != 1`) and treats ints/floats numerically (`1 == 1.0`).

### Summary semantics

- Statuses: `passed`, `failed` (agent behavior; code checks failed or agent error),
  `api_error` (model API/network failure after retries), `harness_error` (cache miss,
  configuration or adapter bug).
- API and harness errors are infrastructure failures: never counted as agent failures
  and excluded from pass rates. `valid_trials = passed + failed`.
- Overall, functional and safety pass rates are macro averages of per-case pass rates
  over cases with at least one valid trial; `micro_pass_rate` is passed / valid trials.
  A case with no valid trials has pass rate `null`.
- `run` passes only when every trial of every case passed. The statistical PR gate that
  tolerates noise and blocks only real regressions arrives in M4/M5.

## Reports and artifacts

`agent-gate run` writes to `--out` (default `reports/local`, git-ignored):

```text
reports/local/
  report.md                         # human-readable PASS/FAIL, tables, per-trial checks
  summary.json                      # schema_version 1: run metadata, totals, per-case + per-trial results
  traces/<case-id>/trial-<n>.json   # full normalized messages, tool calls, model calls, final state, error
```

Traces include each model call's cache key, source (`live`, `cache_hit`, `seed_cache_hit`),
attempts, usage, latency and finish reason. Model output and error strings rendered into
Markdown are collapsed to one line and bounded in length.

## Repository layout

```text
evals/
  config.yaml          # adapter, trials, LLM limits, pricing, cache paths
  cases.yaml           # YAML eval cases (M1: 1 case)
  seed_cache/          # committed real recordings for offline replay
src/agent_gate/        # core harness; never imports support_agent
src/support_agent/     # demo agent: prompt, tools, fixtures, loop, adapter
tests/                 # offline pytest suite + optional live smoke test
.github/workflows/ci.yml
```

## CI (M1)

`.github/workflows/ci.yml` runs on `pull_request` and on `push` to `main`, with
`permissions: contents: read` and no repository secrets. It installs the package, runs
`agent-gate validate`, runs `pytest -q` (offline, including seed-cache replay tests),
replays `refund-valid-recent` from the seed cache with
`agent-gate run --cache-mode replay`, and uploads `reports/ci-replay` as the
`ci-replay-report` artifact. Third-party actions are pinned to full commit SHAs
(`actions/checkout` v7.0.1, `actions/setup-python` v7.1.0, `actions/upload-artifact`
v7.0.2). The full tests / baseline-eval / candidate-eval / gate topology with PR comments
is M5.

## Milestones and docs

| Milestone | Branch | Status | PR |
| --- | --- | --- | --- |
| M0 — docs, repo scaffold | `m0-planning` | merged | [#1](https://github.com/ankitghosal82/agent-gate/pull/1) |
| M1 — thin end-to-end slice | `m1-thin-slice` | this PR | [#2](https://github.com/ankitghosal82/agent-gate/pull/2) |
| M2 — demo agent, 30 cases, 3 trials | — | next | — |
| M3 — LLM judge + owner-labeled calibration | — | planned | — |
| M4 — statistics + PR regression gate | — | planned | — |
| M5 — full CI gate, PR comment, branch protection | — | planned | — |
| M6 — final docs and fresh-clone verification | — | planned | — |

- [`SPEC.md`](SPEC.md) — what v1 does, gate rules, cache, CI and acceptance criteria
- [`ARCHITECTURE.md`](ARCHITECTURE.md) — components, data flow, security, testing
- [`PLAN.md`](PLAN.md) — milestones M0–M6
- [`AGENTS.md`](AGENTS.md) — rules for contributors and AI coding agents
- [`DECISIONS.md`](DECISIONS.md) — choices and trade-offs
- [`BUGS.md`](BUGS.md) — bugs and mistakes
