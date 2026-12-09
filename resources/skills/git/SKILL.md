---
name: git
description: Safe git on this machine — inspect, branch, commit, stash, diff; what never to run without being asked
triggers: [git, commit, branch, merge, rebase, stash, git diff, git log, pull request, checkout, .gitignore]
apps: [git]
version: 1
starter: true
verified:
---
## Facts for this machine
- git: `{{apps.git}}`; Git Bash: `{{apps.git_bash}}` (useful for shell one-liners; run_command uses PowerShell by default).
- Before anything: `git status --short` and `git log --oneline -5` to see where you are. `git rev-parse --abbrev-ref HEAD` is the branch.

## Everyday commands (safe)
- See changes: `git diff --stat`, `git diff <file>`; staged: `git diff --cached`.
- New branch for work: `git switch -c <name>` (from the current branch).
- Commit only what the task touched: `git add <files>` (never `git add -A` blindly — check `git status` for stray files like logs or `.env`), then `git commit -m "<message>"`. Multi-line messages: write them to a temp file and use `git commit -F <file>` (quotes and newlines break on the command line).
- Put work aside: `git stash push -m "<why>"`, bring back: `git stash pop`.
- Undo an uncommitted change to ONE file the user asked you to revert: `git checkout -- <file>` (say so in the answer).

## Only when the user explicitly asks (destructive or outward-facing)
`git push`, `git push --force`, `git reset --hard`, `git clean -fd`, `git rebase`, deleting branches, changing remotes, rewriting history. If a task seems to need one of them, stop and ask with ask_user.

## Reading history
- Who changed a line: `git blame -L <start>,<end> <file>`.
- What a commit did: `git show --stat <sha>`.
- Find when something broke: `git log -S "<text>" --oneline`.

## Pitfalls
- `warning: LF will be replaced by CRLF` is harmless; do not "fix" line endings unless asked.
- A huge `git diff --stat` after a small edit means an editor changed line endings or the file was rewritten — restore it and make the edit again with edit_file.
- `.gitignore`d files never appear in `git status`; `git check-ignore -v <path>` explains why a file is ignored.

## Verify
Done when `git status --short` shows exactly the intended files (staged or committed) and `git log --oneline -1` shows your commit (if you were asked to commit).
