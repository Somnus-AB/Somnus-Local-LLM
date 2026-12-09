---
name: python-project
description: Work in a Python project on this machine — virtual env, dependencies, running scripts, pytest, ruff, common Windows pitfalls
triggers: [python, pytest, pip, venv, requirements.txt, pyproject, .py, uv, poetry, ruff, flask, fastapi, django, jupyter, notebook]
apps: [python]
version: 1
starter: true
verified:
---
## Facts for this machine
- Python: `{{apps.python}}` (the `py` launcher: `{{apps.py_launcher}}` — `py -3.11` picks a version).
- Always work inside the project's virtual environment. Look for `.venv\` or `venv\` in the project; if none, create one: `run_command: python -m venv .venv`.
- Use the venv's interpreter DIRECTLY instead of "activating" (activation does not persist between run_command calls): `.venv\Scripts\python.exe -m pip install -r requirements.txt`, `.venv\Scripts\python.exe -m pytest`.
- Long installs (torch, large wheels) can take minutes: give run_command a long timeout (600000+).

## Set up / install
1. Find how the project declares dependencies: `requirements.txt` → `pip install -r`; `pyproject.toml` with `[project]` → `pip install -e .`; `poetry.lock` → `poetry install`; `uv.lock` → `uv sync`.
2. `run_command: .venv\Scripts\python.exe -m pip install -r requirements.txt`
Check: exit 0 and the last line `Successfully installed …` (or `Requirement already satisfied`).

## Run
- A script: `.venv\Scripts\python.exe path\to\script.py`
- A module: `.venv\Scripts\python.exe -m package.module`
- A web server (Flask/FastAPI/Django) never exits → start_process with wait_for `Running on` / `Uvicorn running` / `Starting development server`, then http_request the URL.

## Test and lint
- `.venv\Scripts\python.exe -m pytest -q` (add `-x` to stop at the first failure, `-k name` to select). Check: the summary line `N passed` and no `failed`/`error`.
- `.venv\Scripts\python.exe -m ruff check .` and `-m ruff format .` if ruff is in the dev dependencies (else `-m flake8`).

## Windows pitfalls
- Paths: use raw strings or forward slashes in Python; `pathlib.Path` everywhere.
- `ModuleNotFoundError` right after installing → you used a different interpreter than the venv; re-run with `.venv\Scripts\python.exe`.
- Encoding errors when printing → set `PYTHONIOENCODING=utf-8` (run_command env) or `print(..., flush=True)` with ASCII.
- A script that reads `input()` hangs with run_command — pass values as arguments or environment variables instead.

## Verify
Done when the tests you ran show `passed` with 0 failures (quote the summary line), or the script's output shows the expected result, and lint has no errors.
