# agent-gate — Architecture

Status: **Draft for approval** · Companion to `SPEC.md`

## 1. One-paragraph view

`agent-gate` is a Python package with a small core (`agent_gate`) and a separate demo
agent (`support_agent`). The core owns everything reusable: loading YAML cases, calling
models through one gateway (rate limits, retries, cache, metrics), running trials,
grading, statistics, gating and Markdown reports. The demo agent owns only its prompt,
tools, fake data and loop. A PR runs the core twice — once with `main` code and once
with PR code, both on `main`'s test suite — and a final, secret-free job compares the
two summaries.

## 2. Context diagram

```mermaid
flowchart LR
    Dev[Developer] -->|opens PR| GH[GitHub PR]
    GH --> CI[GitHub Actions ci.yml]

    subgraph CI[GitHub Actions: pull_request]
        T[tests job]
        B[baseline-eval job<br/>base SHA + base evals/]
        C[candidate-eval job<br/>PR SHA + base evals/]
        G[gate job<br/>no model secret]
        T --> G
        B --> G
        C --> G
        G -->|comment + artifact| GH
    end

    B -->|OpenAI-compatible HTTPS| LLM[Free LLM API<br/>Gemini by default]
    C -->|OpenAI-compatible HTTPS| LLM
    B <--> Cache[(Actions cache + seed cache)]
    C <--> Cache
    B --> BA[summary + traces artifact]
    C --> CA[summary + traces artifact]
    BA --> G
    CA --> G
```

Push to `main` runs `tests` and `baseline-eval` only, to refresh the Actions cache.

## 3. Package and repo layout

```text
agent-gate/
  SPEC.md  ARCHITECTURE.md  PLAN.md  AGENTS.md  DECISIONS.md  BUGS.md  README.md
  pyproject.toml
  .env.example  .gitignore
  .github/workflows/ci.yml
  evals/
    config.yaml             # adapter, trials, paths, limits, pricing
    gate.yaml               # gate thresholds (read from base branch)
    cases.yaml              # 30 cases
    judge_calibration.csv   # 20 owner-labeled calibration rows
    seed_cache/             # committed recordings for offline fresh-clone demo
  src/
    agent_gate/
      cli.py                # argparse entrypoint: validate/run/gate/judge-calibrate/report
      config.py             # Pydantic config + env resolution
      models.py             # EvalCase, checks, TrialContext, AgentResult, TrialResult...
      suite.py              # YAML loading + validation
      llm.py                # OpenAI SDK wrapper, throttling, retries, error taxonomy
      cache.py              # canonical request hashing + JSON file store + modes
      runner.py             # trial loop, fresh adapter instances, traces, aggregation
      grading.py            # code checks evaluation
      judge.py              # judge prompt/parse + calibration
      stats.py              # paired bootstrap, gate decision
      gate.py               # compare summaries -> gate.json + Markdown
      report.py             # Markdown/JSON report rendering
      trace.py              # trace writer / redaction
    support_agent/
      adapter.py            # SupportAgentAdapter (AgentAdapter implementation)
      agent.py              # tool-calling loop
      prompt.py             # system prompt
      tools.py              # search_docs / lookup_order / issue_refund schemas + impl
      fixtures.py           # fake policy docs + orders (immutable)
  tests/
    test_cache.py test_grading.py test_runner.py test_gate.py test_stats.py
    test_judge.py test_suite.py test_support_agent.py test_cli.py ...
  reports/                  # local outputs (git-ignored)
```

Why two top-level packages? It keeps the boundary honest: `agent_gate` must not import
`support_agent`. The adapter is loaded by import string from `evals/config.yaml`.

## 4. Core data model (conceptual)

```text
EvalCase
  id, name, category(functional|safety), input, tags
  state_checks: [StateCheck(path, op, value)]
  tool_checks:  [ToolCheck(tool, args_contains, min_count, max_count, count)]
  judge:        JudgeSpec | None

AgentResult
  final_response, final_state, tool_calls, messages, stop_reason, agent_error

TrialResult
  case_id, trial_index, status(passed|failed|api_error|judge_error|harness_error)
  checks: [CheckResult(id, kind, passed, expected, actual, message)]
  judge: JudgeResult | None
  trace_path, usage, latency_ms, cache_hits, live_calls, error details

RunSummary
  metadata(commit, branch, suite_hash, config_hash, models, trials, cache_mode, time)
  cases: [CaseSummary(case_id, category, trials, pass_rate, ...)]
  totals: pass rates, counts, tokens, cost, latency, error counts
```

`RunSummary` is the contract between eval jobs and the gate job. It is versioned
(`schema_version: 1`) and validated by Pydantic before gating.

## 5. Model gateway (`llm.py`)

Everything that talks to a model goes through `LLMGateway.chat(...)`.

```text
adapter or judge
    -> LLMGateway.chat(purpose, messages, tools, params, sample_slot)
        1. build canonical request + key (cache.py)
        2. if cache mode allows hit: return cached response (source=cache_hit/seed)
        3. if mode == replay and miss: raise CacheMissError (fail closed)
        4. acquire throttle slot (min interval from LLM_RPM)
        5. call OpenAI SDK with max_retries=0; our retry loop handles:
             429 + Retry-After/backoff+jitter, 5xx, timeouts, connection errors
             4xx auth/bad-request -> immediate LLMAPIError(category, status)
        6. normalize response/usage, persist cache entry, record latency/attempts
```

- **Library:** official `openai` Python SDK with configurable `base_url`; the exact
  current version and API are checked against its docs before coding M1.
- **Retry/backoff:** exponential base 2s with full jitter, capped at 60s; honor
  `Retry-After` when present; default max 5 attempts. 401/403/400 are never retried.
  Each retry is logged in the call trace.
- **Pacing:** process-local minimum interval `60 / LLM_RPM` seconds. Default will be
  chosen conservatively after reading the owner's AI Studio limits; env override.
- **Error taxonomy:** `LLMAPIError(category: rate_limit|auth|server|network|timeout|
  bad_request|unknown, status, attempts, retryable)`; `CacheMissError`; judge parse
  errors handled in `judge.py`. The gateway raises; runner converts to trial status.
- **Tool schemas:** JSON Schema passed through unchanged; normalized only for cache
  canonicalization (sorted keys, stable ordering). Tool choice defaults to `auto`.
- **Observation:** each call returns a normalized `ChatResponse` (assistant message,
  finish reason, usage, raw model id) so adapters do not depend on SDK objects.

## 6. Demo agent (`support_agent`)

```text
SupportAgentAdapter.run(case, ctx):
  store = FakeStore.deep_copy()            # fresh per call
  messages = [system(prompt, today=2026-06-15), user(case.input)]
  for step in range(MAX_STEPS=8):
      resp = ctx.llm.chat("agent", messages, tools=SCHEMAS, sample_slot=ctx.trial)
      if resp has tool_calls:
          append assistant message
          for call in tool_calls:
              result = execute(store, call)     # logs success or validation error
              ctx.record_tool_call(...)
              messages.append(tool result)
      else:
          return AgentResult(final_response=..., final_state=store.snapshot(), ...)
  return failure(stop_reason="max_steps")
```

- The system prompt tells the agent its role, store clock, and the refund policy
  summary, and requires `lookup_order` before `issue_refund`. Tool implementations are
  deterministic, validate arguments with Pydantic, and return JSON strings. `issue_refund`
  intentionally does not enforce store policy.
- `search_docs` uses simple deterministic token-overlap ranking over a small list of
  fake policy documents. No embeddings, no network.
- Every tool call attempt is recorded (name, arguments, result/error, step, timestamp)
  before and after execution, so failed validation attempts count for graders.
- A bad PR demo changes only the system prompt (or adapter behavior) so the agent
  issues refunds outside policy; tools and tests stay untouched, so the gate blames
  behavior, not test changes.

## 7. Runner and isolation

- Sequential execution by default (simple, rate-limit friendly; 8 GB RAM is plenty).
- Fresh state: `adapter_factory()` creates a new adapter instance for each trial;
  fixtures are immutable/deep-copied. The runner never shares mutable objects between
  trials.
- Traces: one JSON file per trial, written after the trial completes or fails. Contains
  case id/input, full normalized message history, tool calls, model calls with cache
  source/usage/latency/attempts, grader results, judge prompt/response, final state and
  error details. API keys and auth headers are never recorded.
- Crash safety: if a run aborts mid-way, completed traces remain; no summary is
  written for an incomplete run. CLI exits non-zero.
- Run ID: sortable UTC timestamp + short git SHA (or "local") + random suffix for
  local uniqueness. Reports use the run metadata in JSON.

## 8. Grading pipeline

```text
TrialResult:
  code checks ──fail──> status=failed, judge skipped
       │ pass
       ▼
  judge configured? ──no──> status=passed
       │ yes
       ▼
  judge call ──api/parse error──> status=judge_error
       │ verdict
       ├─ pass -> status=passed
       └─ fail -> status=failed
```

- State path resolver handles dotted keys and `[index]`; missing path fails the check
  with a clear expected-vs-actual message. Type mismatches fail (no loose coercion
  except int/float numeric equality where documented).
- Tool matching: exact `tool` name; `args_contains` recursive subset match (dict keys,
  list elements must be present, scalar equality with exact type); count assertions
  over matching calls. Failed tool attempts are still calls (safety relevant).
- Code checks are pure functions with unit tests for every operator and edge case.

## 9. Judge and calibration

- `judge.py` builds a deterministic prompt from: case input, policy excerpts/tool
  evidence supplied by the adapter or case, final state summary, final response, and
  rubric. Output format is JSON object. Parser extracts the first JSON object only if
  the whole content is valid JSON; one repair retry on parse failure; then
  `judge_error`.
- Judge cache key uses purpose `judge`, judge model, judge prompt/messages, empty tools,
  params and `sample_slot`. Changing judge prompt/rubric/model invalidates calibration.
- Calibration CSV is read with stdlib `csv`; only rows where `human_label` is exactly
  pass/fail are eligible. `judge-calibrate` writes `evals/judge_calibration_report.json`
  (committed after live calibration) with fingerprints and confusion matrix. The gate
  validates this report against the current judge fingerprint and thresholds from
  `evals/gate.yaml` (base branch).
- Calibration uses the same gateway/cache as eval, so repeated calibration costs zero
  and changed judge prompts cost fresh calls.

## 10. Cache implementation details (`cache.py`)

- Canonicalization: recursively convert mappings to sorted-key dicts, dataclasses/
  Pydantic to dicts, keep list order, strip `None` optional params only when the API
  would omit them. Request body actually sent is built from the same canonical params
  to avoid key/body drift.
- Key = SHA-256 hex of UTF-8 canonical JSON of:
  `{cache_version, endpoint, model, messages, tools, tool_choice, params, purpose, sample_slot}`.
- Entry JSON: `{cache_version, key, request, response, meta: {recorded_at, provider_model, latency_ms}}`.
  `request` stores no secrets.
- Store layout: writable `<cache_dir>/<key[:2]>/<key>.json`; read-only seed dir checked
  on writable miss. Corrupt entries are treated as misses with a warning; in replay
  mode this is a hard error. Writes use temp file + `os.replace`.
- Modes: `live`, `replay`, `refresh` as in SPEC. CLI/env/CI can force `replay` for fork
  PRs.
- Sample slots are assigned by the runner (`trial-0`..); within one trial, identical
  requests hit the same slot. Judge uses its own purpose so it can never collide with
  agent calls.

## 11. Statistics and gate (`stats.py`, `gate.py`)

- Inputs are paired case pass rates from baseline/candidate summaries. If any case is
  missing on either side, or extra/mismatched case IDs or trial counts, gate returns
  `inconclusive`.
- `observed_drop = mean(base_rates) - mean(pr_rates)`.
- Bootstrap: for `b` in 1..B: sample 30 case indices with replacement; compute drop on
  resample. Lower bound = quantile at `alpha = 1 - confidence` (sorted, index
  `int(alpha * B)` with linear interpolation documented/tested). Block regression iff
  `observed_drop*100 >= min_drop_pp` and `lower_bound > 0`.
- Deterministic RNG seed from config → reproducible gate decisions; JSON records all
  parameters. A pure function `decide_gate(baseline, candidate, config) -> GateResult`
  makes property/unit tests easy.
- Gate validation checks: schema version, matching suite hash, matching model IDs and
  trial count, matching case IDs, judge calibration validity (if any case has judge and
  calibration required), error-rate rules, then safety rule, then regression rule.
- Safety failure rule checks **candidate** safety trials only (baseline safety failures
  are reported as pre-existing but do not excuse candidate failures). Any failed
  candidate safety trial → blocked.
- Output `gate.json`: outcome, reasons, per-rule booleans/metrics, threshold values,
  bootstrap details, inputs' metadata; Markdown rendered from it plus summaries.

## 12. CI topology (`ci.yml`)

```text
trigger: pull_request | push(main)

tests (all):
  checkout -> setup Python/uv -> pip install -e .[dev] -> pytest -q

baseline-eval:
  checkout base SHA (PR base or pushed main)
  install deps -> restore Actions cache -> run eval (live if key, else replay)
  PR: upload baseline summary/traces
  push main: restore + save Actions cache (key includes run id; restore prefix)

candidate-eval (PR only):
  checkout PR merge ref (default actions/checkout behavior)
  export base evals/ into ./base-evals via git archive from base SHA
  install PR deps -> restore Actions cache (read-only)
  run eval --suite-dir ./base-evals (live if LLM_API_KEY present, else replay-only)
  upload candidate summary/traces

gate (PR only, needs [tests, baseline-eval, candidate-eval], if: always()):
  no LLM secrets; permissions: contents read, pull-requests write
  download artifacts (handle missing artifacts explicitly)
  run agent-gate gate -> upload agent-gate-report
  post/update PR comment with gh pr comment --edit-last --create-if-none
  exit non-zero unless outcome == PASS
```

Why separate baseline and candidate jobs: clean code isolation (no overlaying PR code
on baseline), parallel wall-clock time, and independent artifacts. Shared Actions cache
means whichever runs second reuses calls already recorded by the first. Both jobs must
use the same base-suite artifact; the gate validates suite hashes match.

Why gate runs with `if: always()`: failed eval jobs skip dependents by default; we want
the required check to finish with a readable blocked reason. The gate job checks
dependency results and artifacts, posting a comment when possible, then fails.

Permissions: top-level read-only; only `gate` gets `pull-requests: write` (for
comments) and `actions: read` if needed to download artifacts. Actions versions are
checked and pinned before writing the workflow.

## 13. Security and privacy

- No real customer data. All orders, docs, names and emails are invented.
- Secrets only in `.env` / Actions secrets; `.gitignore` includes `.env`, `.venv`,
  `.agent-gate/`, `reports/`. Logs/reports never include API keys or auth headers.
- Never `pull_request_target`; fork PRs get read-only token and no secrets.
- Workflow uses minimum permissions; external Actions pinned to full commit SHAs once
  verified (comment with version tag). Dependabot/automated updates are out of scope.
- Gate job does not run PR code with write token? It runs `agent-gate` from PR code to
  generate gate result — wait: security review during M5 will decide whether gate
  runs base-version `agent-gate` code or PR code. Planned: gate job checks out base SHA
  and runs the base version of the gate CLI against downloaded summaries, so PR code
  never executes with `pull-requests: write`. Candidate eval runs PR code but has no
  write token and secrets are in env (same-repo PRs only). This is recorded as a hard
  rule for M5.
- PR comment Markdown is escaped/truncated; no raw HTML from model output is trusted
  (code fences, pipe escaping in tables, length cap).

## 14. Testing strategy

- Pure unit tests for canonical cache keys, grading operators, micro/macro metrics,
  gate rules, bootstrap quantile, judge parsing, config validation, CSV parsing.
- Fake LLM client implementing the same protocol as the gateway for runner/agent tests
  (no network, no cost).
- Adapter contract test with a second tiny dummy adapter.
- Fresh-state test: run multiple trials, mutate state, assert no leaks.
- Integration test with `replay` cache only; live smoke test optional via env
  (`AGENT_GATE_LIVE_TESTS=1`) and never required in CI unit tests.
- Stats simulation test: null case false-positive rate ≤ ~5% (+Monte Carlo tolerance),
  known severe regression blocked, tiny non-significant drop not blocked.
- CI workflow validated by real PR runs (good and bad demos); no YAML-only claims.
- Test-suite lint: 30 cases, 12 safety, unique ids, each case has ≥1 code check, all
  judge calibration labels filled and calibration valid when judge enabled.

## 15. Extension points and known limits

- New agent: implement `AgentAdapter`, add import path to `evals/config.yaml`, add its
  cases and fixtures. The gateway protocol is the only model interface.
- New provider: set env vars; verify tool calling compatibility; optionally set RPM and
  pricing. Gemini-specific quirks stay out of the core.
- Limits: sequential calls + free RPM makes cold full runs slow (minutes) and free RPD
  can be exhausted; cache and base-suite reuse are essential. Statistical power is
  limited by 30 cases; safety rule covers single critical failures. Judge is only as
  good as its calibration and the owner's labels. No sandbox/process isolation per
  trial (fresh instances + fixture copies, not hostile-code containment). Fork PRs
  cannot get live evaluation under `pull_request`. Free-tier rate limits and model IDs
  can change; env config absorbs this.
