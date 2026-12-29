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
