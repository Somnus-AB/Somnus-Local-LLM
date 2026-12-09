---
name: figure-out-any-tool
description: How to work with ANY program, CLI, SDK or file format you have no skill for — find it, read its help and docs, try small, read errors, then do the task
triggers: [how do i, unknown tool, never used, no skill for, figure out, which command, how to use, cli for, sdk, automate, headless, command line for, api for]
apps: []
version: 1
starter: true
verified:
---
This is the method behind every other skill. Use it whenever the task names a program, library or format that has no skill, or a skill's command does not work. Do not guess flags or function names from memory — look them up on this machine first.

## 1. Find it on this machine (2 minutes, read-only)
- Is it on PATH? `run_command: where <name>` (Windows) — prints the executable path or nothing.
- Known install roots: `C:\Program Files`, `C:\Program Files (x86)`, `%LOCALAPPDATA%\Programs`, `%APPDATA%`, `%USERPROFILE%`. Use list_directory on them and look for the product's folder; inside, look for `bin\`, `*.exe`, `python.exe`/`hython.exe`-style interpreters, `docs\`, `README*`, `*.chm`, `samples\`.
- Python package? `.venv\Scripts\python.exe -c "import <pkg>, inspect; print(<pkg>.__file__, getattr(<pkg>,'__version__',''))"`. Node package? `node -e "console.log(require.resolve('<pkg>'))"`.
- The project's own files tell you how it is used: package.json scripts, Makefile, pyproject, *.bat/*.ps1 in the repo, CI files (`.github/workflows/*.yml` are recipes written by the authors), README.

## 2. Ask the tool itself how it works
- `"<exe>" --help`, `-h`, `/?`, `help`, `<exe> <subcommand> --help`. Save long help to a file (`> help.txt`) and grep it for the words of your task.
- `"<exe>" --version` to know which docs apply.
- Libraries: `python -c "import <pkg>; help(<pkg>.<thing>)"`, `node -e "console.log(Object.keys(require('<pkg>')))"`, `pydoc`, type stubs (`*.pyi`, `*.d.ts`) in the package folder — read them with read_file; they are exact.
- Local docs beat memory: search the install folder for `*.md`, `*.html`, `*.txt` (glob), then grep for your keyword.

## 3. If still unclear, look it up (only when the user allows network)
- `http_request GET` the official docs page (project site → "docs"/"reference"), or search `https://html.duckduckgo.com/html/?q=<words>+site:docs.<vendor>.com` and read the first relevant result. Prefer official docs over blog posts; note the version.
- Record the exact command you found in your answer and in a knowledge card (remember) so next time no search is needed.

## 4. Try the smallest possible thing first
- One command that proves the tool runs and does the simplest version of the task (e.g. open the file and print its contents; render 1 frame at tiny size; run the tests of one file). Short timeout. Read ALL of its output.
- Only then build up to the real task, one step at a time, checking each.

## 5. Read errors like a developer
- The first error line that names a file/line/option is the real one; everything after is usually consequence. Copy that line into your reasoning.
- "not recognized"/"not found" → wrong path or not on PATH (go back to step 1). "unexpected argument"/"unknown option" → wrong flag (go back to step 2). "permission denied"/"in use" → another process holds it (list_processes, windows-processes skill). Exit code without text → run with `--verbose`/`-v`/`--log`.
- Change exactly one thing, re-run, compare. Never repeat an identical failing command.

## 6. When you cannot get further
After two different attempts at the same step fail, stop and tell the user: what you tried (exact commands), the exact error, what you think is missing (install, license, path, permission), and the two options you see. Do not keep spinning.

## Verify
A tool is "figured out" when you ran it once end-to-end, quoted its real output in your answer, and wrote the working command down (knowledge card or the task's own notes).
