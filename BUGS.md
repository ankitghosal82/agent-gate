# Bugs and mistakes

Format: ID — date — what happened — cause — fix — prevention / follow-up.

## Environment notes (not code bugs)

- **E-001 — 2026-12-29 — `gh` not recognized in existing OpenCode shell after install.**
  Environment: winget installed GitHub CLI 2.108.0 to `C:\Program Files\GitHub CLI\gh.exe`,
  but the already-running shell did not inherit the updated PATH. Worked around by
  calling the full path. Fix for user: open a new terminal or run the full path.
  Follow-up: M0/M5 scripts should resolve `gh` via PATH or the standard install path.

- **E-002 — 2026-12-29 — `gh auth status`: not logged in.**
  Owner ran `gh auth login` themselves (account `ankitghosal82`); no token was shared.
  **Resolved same day:** public repo `ankitghosal82/agent-gate` created and M0 PR #1
  opened. This only blocked GitHub setup, not local planning docs.

- **E-003 — 2026-12-29 — `openai==3.76.1` depends on `httpx2`, not `httpx`.**
  Tests that construct real SDK error objects must import `httpx2`; `import httpx`
  raises `ModuleNotFoundError` in the project venv. Production code only catches
  `openai.*` exceptions and needs no direct transport import. Prevention: check the
  installed dependency names before writing tests that build SDK internals.

- **E-004 — 2026-12-29 — Owner pasted a live API key into chat.**
  The key was written to the git-ignored local `.env` without echoing it, and scans of
  cache files, traces, reports and all trackable files found no copy of it. However, the
  chat history exposes it, so treat it as compromised: regenerate the key in AI Studio
  before relying on it, then update local `.env` (and the Actions secret in M5).
  Prevention: enter secrets only into `.env` or GitHub's secret UI, never into chat.

## Code bugs

- **B-001 — 2026-12-29 — Six wrong test expectations on the first full pytest run (no
  product defect).** Cause: tests assumed the shared `sample_case()` had the real case's
  four state checks (it has three state + one tool), expected Markdown to contain
  `refunds length_eq 1` instead of the emitted `len(refunds) == 1 — actual: []`, expected
  backticks around the case label in the table, expected the un-normalized endpoint in a
  cache test, looked in the seed directory without writing the entry there, and asserted
  a truncated adapter module name. Fix: corrected the test expectations/data setup; the
  product code was unchanged. Prevention: assert against the documented output format
  and populate fixtures explicitly.

- **No product defects surfaced in M1.** The live run exercised the riskiest paths —
  Gemini thought signatures across tool turns, a transient error handled by our retry
  loop, and secret-free cache entries — and all behaved as designed.
