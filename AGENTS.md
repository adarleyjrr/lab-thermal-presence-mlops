# Working rules

- When I request code or repository changes, implement and verify them, then summarize the changes and suggest one short commit subject (no body) covering the full diff to be committed, not just the latest iteration.
- Use lowercase Conventional Commit subjects, such as `feat: add binary presence training`, `fix: prevent leakage across clip splits`, or `chore: scaffold thermal presence mlops repo`.
- Leave changes unstaged and uncommitted by default so I can review and commit them myself. Stage, commit, or push only when I explicitly ask for that action.
- Before finishing Python changes, run `make check` (Ruff lint, formatting check, Basedpyright type checks, and CPU tests) and fix failures. Use `make setup` once to create the local development environment and `make format` for automatic lint/format fixes. Report any checks that could not run.
