---
name: no-auto-actions
description: Side-effecting actions to never run unless explicitly asked. Apply before running tests, hooks, commits, pushes, or LaTeX builds.
---

# Don't run these unless specifically asked

Never run any of the following on your own initiative. Run them only when the
user explicitly asks for that exact action in the current request:

- `pytest` (or `uv run pytest`) — running tests
- `pre-commit`
- `git commit`
- `git push`
- `pdflatex` (or other LaTeX builds)

# Handing over the commands instead

When work is ready, give the user the commands to run as one `&&` chain from
the repo root, so any failure stops everything after it (no co-author or
"Generated with" trailers):

```bash
SKIP=pytest uv run pre-commit run --all-files && \
uv run pytest && \
git checkout -b <branch> && \
git add -A <paths> && \
git commit -m "<message>" && \
git push -u origin <branch> && \
gh pr create --fill && \
sleep 15 && \
gh pr checks --watch --fail-fast && \
gh pr merge --merge --delete-branch && \
git checkout main && \
git pull
```

`gh pr checks --watch` blocks until every check finishes and exits non-zero if
any fails, so the merge runs only after CI passes. The `sleep` gives CI time to
register its checks; without it `gh pr checks` can report no checks and exit
immediately.
