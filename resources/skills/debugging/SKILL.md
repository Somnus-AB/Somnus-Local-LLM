---
name: debugging
description: Find the real cause of a bug or failing test and fix it — reproduce, read the error, narrow down, change one thing, prove it
triggers: [bug, debug, failing test, test fails, crash, exception, traceback, stack trace, not working, broken, error message, why does, doesn't work, does not work, regression]
apps: []
version: 1
starter: true
verified:
---
## 1. Reproduce before touching anything
- Find the exact command that shows the failure (the failing test file: `npx vitest run <file>` / `pytest <file>::<test>`; the script; the request). Run it. If you cannot reproduce it, say so and ask for the steps — do not fix what you cannot see.
- Write the first real error line (file, line, message) into your todo list as the thing to explain.

## 2. Read, don't guess
- Open the file and line from the error with read_file (with context: 30 lines around). Read the function that produced the value that is wrong, not only the line that threw.
- Follow the data: where does the bad value come from? grep for the symbol; read callers. A stack trace is a map — walk it from the throw site upward until the first frame in the project's own code.
- Check the obvious first: wrong path/working directory, undefined/null, off-by-one, wrong type (string vs number), async not awaited, stale build/cache (`dist/`, `__pycache__`, `node_modules/.vite`), environment variable missing.

## 3. Narrow down with evidence
- Add a temporary print/log of the suspicious values (prefix `DEBUG:`), re-run, read them. Remove the prints before finishing.
- Bisect: comment out half, or test the function alone in a tiny script. `git stash` / `git diff` to see whether a recent change introduced it (`git log -S"<text>"`).
- One hypothesis at a time. State it ("I think X is undefined because Y") and test exactly that.

## 4. Fix the cause, not the symptom
- Do not wrap the error in try/catch, loosen a type, skip the test or add a `?? default` unless that IS the correct behaviour. If the root cause is elsewhere, fix it there.
- Keep the change minimal and local; match the file's style.

## 5. Prove it
- Re-run the exact reproduction command: it must pass now. Then run the surrounding test file / build to be sure nothing else broke.
- If a test did not exist for this bug, add the smallest one that would have caught it (mirror the project's test style).

## 6. Report
Answer with: the cause in one sentence (what was wrong and why), the fix (files/lines), the command you ran and its passing output, and anything you are unsure about. If you could not find it: what you ruled out, with evidence.

## Verify
Done when the original failing command passes and you quoted its passing output.
