---
name: explore-codebase
description: Understand an unfamiliar project quickly and safely before changing it — layout, how it runs, how it is tested, where the feature lives
triggers: [explore, understand the code, how does this project, codebase, repository, repo, where is, find where, architecture, add a feature, implement, new feature]
apps: []
version: 1
starter: true
verified:
---
## 1. The 5-minute map (read-only)
1. `list_directory` the root. Read `README*`, then the manifest that tells you the stack: `package.json` (scripts!), `pyproject.toml`/`requirements.txt`, `*.csproj`/`*.sln`, `Cargo.toml`, `go.mod`, `*.uproject`, `ProjectSettings/` (Unity).
2. How it runs and tests: the scripts in the manifest, `Makefile`, `justfile`, `.github/workflows/*.yml`, `docker-compose*.yml`. Write the two commands you will use (run + test) into your todo list.
3. Find the entry point: `src/index.*`, `main.*`, `app.*`, `server.*`, `manage.py`, `Program.cs`. Read it top to bottom once.
4. `glob` for the folders that matter to the task (`**/*.test.*` shows how tests are written; `**/routes*`, `**/components/**`).

## 2. Locate the feature (grep is faster than reading)
- grep for the user-visible text (a button label, an error message, a route path, a config key) — it lands you in the right file in one step.
- grep for the symbol you must change; read the file; then read its tests. Follow imports only one level unless needed.
- Note the conventions you see: naming, error handling, how results are returned, logging. You will copy them.

## 3. Decide where the change goes
- Prefer the existing place that already does something similar (extend) over a new module. If a new file is needed, put it next to its siblings with the same naming.
- List every file you will touch in the todo list before editing. If the list is more than ~6 files, say so and check with the user that the scope is right.

## 4. Change, then verify like the project does
- Make the edits (edit_file, exact old_string). Run the project's own test command for the files you touched, then typecheck/build. Add a test in the project's style.

## 5. Report
Tell the user: how the project is structured in 3 lines, which files you changed and why, the commands you ran with their results, and open questions.

## Verify
Done when the project's own test/build commands pass after your change and your answer names the files and quotes the results.
