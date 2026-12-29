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

## Code bugs

_None yet — implementation starts at M1._
