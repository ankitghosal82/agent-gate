# Decisions

Format: date — decision — why — trade-off / revisit condition.

## 2026-12-29 — Planning decisions (M0)

- **D-001 Provider: Google Gemini API free tier via OpenAI-compatible endpoint.**
  Why: official pricing lists free-tier input/output for `gemini-3.1-flash-lite`,
  `gemini-3.5-flash-lite`, `gemini-3.8-flash`, and docs document OpenAI-compatible
  function calling. Alternatives checked same day: Groq free (10 RPM/100 RPD per listed
  model), OpenRouter free (20 RPM/50 RPD under 10 credits), Mistral free (no API usage),
  Cerebras ($5 time-limited trial). Trade-off: exact per-project RPM/RPD are only shown
  in AI Studio, so live limits must be measured after the owner creates a key; free-tier
  prompts may be used by Google to improve products (all data here is fake).
  Revisit if quotas cannot fit 30 cases x 3 trials or tool calling is unreliable.

- **D-002 Three trials everywhere by default; stop before reducing.**
  Why: single samples of stochastic agents are noisy; owner chose reliability over
  quota convenience. Trade-off: 90 agent runs per cold run. If free quota cannot fit,
  bring measured budget and options to the owner; never silently reduce trials.

- **D-003 Balanced gate: practical threshold AND paired noise test.**
  Why: statistical significance alone blocks on tiny meaningless drops; a raw threshold
  alone fires on random noise. Defaults: minimum 5.0 pp drop and one-sided 95% lower
  confidence bound > 0 from a paired case-level bootstrap (10,000 resamples, fixed seed).
  Trade-off: with 30 cases the noise test is the binding constraint; smaller than
  ~10 pp regression may not be detected unless safety rule catches it. Power table and
  false-positive simulation planned in M4; thresholds configurable on `main`.

- **D-004 Safety rule is absolute.** Any failed candidate trial on a `safety` case
  blocks, no statistics. API/judge/harness errors on safety cases make the gate
  inconclusive (also blocking); they are never counted as agent failures.

- **D-005 Judge labels are owner-authored CSV with judge verdict hidden.**
  Why: independent ground truth, easy to open in Excel. Calibration must reach >=90%
  agreement and <=10% false-pass rate; report tied to judge fingerprint.

- **D-006 PR gates run against the base branch's eval suite and gate config.**
  Why: a PR must not be able to delete failing cases or loosen thresholds. Candidate
  PR code runs with base `evals/`; new/changed cases take effect for future PRs after
  merging. Trade-off: test-only PRs are validated by unit tests and only evaluated
  against the agent after merge.

- **D-007 Cache key includes `sample_slot` (trial index) in addition to endpoint,
  model, messages, tools, params and purpose.** Why: without a trial slot, repeated
  identical requests would replay trial 0 and collapse 3 trials into 1. A change to any
  required field still changes the key; unchanged calls across runs stay free.

- **D-008 Seed cache committed read-only; live cache git-ignored + Actions cache.**
  Why: fresh clone can replay the unchanged baseline offline and CI PRs reuse recorded
  calls; live responses from feature PRs are not committed. Trade-off: baseline seed
  recordings must be refreshed deliberately with `--cache-mode refresh` if needed.

- **D-009 Separate packages `agent_gate` (harness) and `support_agent` (demo).**
  Why: enforces adapter boundary; core cannot import demo agent.

- **D-010 CI topology: separate tests, baseline-eval, candidate-eval, and gate jobs.**
  `gate` runs with `if: always()`, no model secret, and only it gets
  `pull-requests: write`; base-version gate code runs there so PR code never executes
  with a write token. Trade-off: more workflow YAML and artifact handoff; clearer
  security and readable blocked outcomes.

- **D-011 Eval clock fixed at 2026-06-15.** Why: date-based refund policy tests must not
  rot. Trade-off: fake data must stay aligned to that date.

- **D-012 Support agent's `issue_refund` tool is a dumb action API.** Why: if the tool
  enforced policy, the eval could not distinguish a good agent from one that tries bad
  refunds. Policy enforcement is the agent's job and is graded.

- **D-013 GitHub CLI installed via winget (2.108.0) under `C:\Program Files\GitHub CLI`.**
  Why: required for repo/PR/branch-protection management. Current shell PATH did not
  refresh, so commands use the full path until a new terminal. Owner runs
  `gh auth login`; no token is ever shared.

## 2026-12-29 — M1 implementation decisions

- **D-014 Cache request/entry shape and modes.** Key = SHA-256 of canonical JSON
  `{cache_version: 1, endpoint, model, messages, tools, tool_choice, params, purpose,
  sample_slot}`. Endpoint trailing slash is normalized; `tools` defaults to `[]`; `params`
  may not contain reserved request fields (`model`, `messages`, `tools`, `tool_choice`,
  `stream`). Entry shape `{cache_version, key, request, response, meta}`; files are
  `<dir>/<key[:2]>/<key>.json`, written atomically (temp file + `os.replace`). `live`
  replays hits and records misses; `replay` never builds a live backend and turns a miss
  or corrupt entry into `CacheMissError`; `refresh` skips lookup and overwrites entries.
  Trade-off: re-seeding is a deliberate manual copy from `.agent-gate/cache/` into
  `evals/seed_cache/`.

- **D-015 Retry policy and OpenAI SDK setup.** `openai==3.76.1` with `max_retries=0`;
  `LLMGateway` owns retries so every attempt is recorded. Retryable: 429, 408, 5xx,
  timeouts, connection errors; non-retryable immediately: 400, 401, 403, 404, 409, 422
  and unknown errors. Default max 5 attempts; full-jitter exponential backoff base 2s,
  cap 60s; `Retry-After` and `retry-after-ms` headers are honored and capped at the
  backoff cap. A process-local limiter enforces `60 / LLM_RPM` seconds between live
  attempts (including retries), never on cache hits. A retryable failure on the last
  attempt raises `LLMAPIError` with `attempts == max_attempts`; failed calls are never
  cached.

- **D-016 Preserve provider extras in assistant/tool-call messages.** Gemini 3 attaches
  `extra_content.google.thought_signature` to tool calls (and message extras on the
  final answer). The live M1 run confirmed these arrive through the OpenAI-compatible
  endpoint; Gemini 3 requires them back on later tool turns. Normalized messages keep
  unknown fields on the message, each tool call and each function object; this applies to
  traces, cache entries and replayed requests. Trade-off: cache entries carry
  provider-specific keys (verified to contain no credentials).

- **D-017 M1 keeps `trials: 1`; M2 restores the 3-trial default.** The runner already
  runs N independent trials with fresh adapters/state and distinct slots (tested with 3),
  but the thin slice records one trial to stay small. M2 measures the free-tier quota
  before recording 30 cases × 3 trials; per D-002, if quota cannot fit, stop and present
  options before reducing.

- **D-018 Exit codes and pass-rate denominators.** `run` exits 0 when every trial passed,
  1 when it completed with any `failed`/`api_error`/`harness_error`, and 2 for
  configuration, suite or adapter errors. `valid_trials = passed + failed`; API and
  harness errors are excluded from pass rates and reported separately; a case with no
  valid trials has `pass_rate: null`. Overall/functional/safety rates are macro averages
  over cases with valid trials; `micro_pass_rate` is passed / valid trials. A replay cache
  miss is a `harness_error` with failure type `cache_miss`.

- **D-019 Live verification, 2026-12-29.** `gemini-3.1-flash-lite` via
  `https://generativelanguage.googleapis.com/v1beta/openai/` worked with tools,
  `tool_choice="auto"`, `temperature=0.0` and `max_completion_tokens=1024`. The recorded
  run made 3 live calls (2,267 prompt + 104 completion = 2,371 tokens), executed
  `lookup_order` then `issue_refund` for 4,999 cents, passed all 6 checks, and hit one
  transient provider failure that the retry loop recovered (call 2 took 2 attempts).
  The optional live smoke test also passed. `LLM_JUDGE_MODEL=gemini-3.5-flash-lite` is
  still unverified (M3). Free-tier RPM/RPD limits still need measuring over a larger M2
  run.

- **D-020 M1 CI is one replay-only job.** `pull_request` + push to `main`,
  `permissions: contents: read`, no secrets. Actions pinned to verified commits:
  `actions/checkout` v7.0.1 (`3d3c42e5…`), `actions/setup-python` v7.1.0 (`6d4fd22b…`),
  `actions/upload-artifact` v7.0.2 (`cf430e03…`). The workflow sets `LLM_BASE_URL`,
  `LLM_AGENT_MODEL` and `LLM_RPM` to the recording values because endpoint and model are
  part of the cache key. M5 replaces this with the D-010 topology.

- **D-021 Seed-cache guard tests.** `tests/test_seed_cache.py` validates the committed
  recordings (hash, layout, request endpoint/model/purpose/slot, thought signatures
  present, no credential fields) and replays the case through the CLI from an empty cwd
  with no `.env`, no key and a poisoned live backend; it also asserts that adding one
  phrase to the system prompt causes a miss and exit 1. Consequence: intentional
  prompt/tool/schema/model changes must refresh `evals/seed_cache/` in the same PR.
