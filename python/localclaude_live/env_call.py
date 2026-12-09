"""Calls one function of the run's environment interface (``env_client``), e.g. ``reset()`` to wipe the paper account.

    python -m localclaude_live.env_call --client .localclaude/live/env_client.py --fn reset [--args "[1000]"]

Imports the client module from its path (its folder goes on sys.path, so the client's own imports work) and calls
``fn(*args)`` — a plain call (a coroutine an ``async def`` returns is run to completion). This is a deliberate action
the user or the engine asked for: unlike dryrun / replay / reward_test, NO order guard is installed, so the requests the
function makes reach the environment as they are.

Prints {"ok","missing","error","result"} as the last line:

* the function is missing (or not callable) → ok false, missing true, error "env_client has no <fn>() function"; exit 1
* the call raises → ok false, missing false, error = the short error ("Type: message"); exit 1
* otherwise result = the JSON-safe return value; ok is false when it is a dict with ``"ok": False`` or a non-empty
  ``"error"`` (error = that text), else true; exit 0 when ok, 1 otherwise.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import re
import sys
from typing import Any, Dict, Optional

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from localclaude_live.protocol import jsonable, load_module, setup_stdio  # noqa: E402

FN_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,99}$")
MAX_ERROR_CHARS = 600


def one_line_error(exc: BaseException) -> str:
    """``Type: message`` on one line (clipped) — the detail the user sees, not a traceback."""
    message = " ".join(str(exc).split())
    text = f"{type(exc).__name__}: {message}" if message else type(exc).__name__
    return text if len(text) <= MAX_ERROR_CHARS else text[: MAX_ERROR_CHARS - 1] + "…"


def _clip(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= MAX_ERROR_CHARS else text[: MAX_ERROR_CHARS - 1] + "…"


def returned_error(value: Any, fn: str) -> Optional[str]:
    """The failure a returned dict reports (``"ok": False`` or a non-empty ``"error"``), else None."""
    if not isinstance(value, dict):
        return None
    error = value.get("error")
    if error not in (None, "", False):
        if isinstance(error, str):
            return _clip(error)
        try:
            return _clip(json.dumps(jsonable(error), ensure_ascii=False))
        except (TypeError, ValueError):
            return _clip(str(error))
    if value.get("ok") is False:
        for key in ("message", "detail", "reason"):
            text = value.get(key)
            if isinstance(text, str) and text.strip():
                return _clip(text)
        try:
            return _clip(f"{fn}() returned {json.dumps(jsonable(value), ensure_ascii=False)}")
        except (TypeError, ValueError):
            return f"{fn}() returned ok: false"
    return None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Call one function of the LIVE environment interface (env_client)")
    parser.add_argument("--client", required=True)
    parser.add_argument("--fn", required=True)
    parser.add_argument("--args", default=None)
    args = parser.parse_args(argv)
    out = setup_stdio()

    result: Dict[str, Any] = {"ok": False, "missing": False, "error": None, "result": None}
    fn_name = (args.fn or "").strip()
    if not FN_NAME.match(fn_name):
        result["error"] = f"--fn must be a function name, not {fn_name!r}"
        out.emit(result)
        return 2
    call_args = []
    if args.args not in (None, ""):
        try:
            call_args = json.loads(args.args)
        except ValueError as exc:
            result["error"] = f"--args is not valid JSON: {exc}"
            out.emit(result)
            return 2
        if not isinstance(call_args, list):
            result["error"] = "--args must be a JSON array, e.g. [1000]"
            out.emit(result)
            return 2

    try:
        module = load_module(args.client, "localclaude_env_client")
    except BaseException as exc:  # noqa: BLE001 - a broken client is reported, not raised
        if isinstance(exc, KeyboardInterrupt):
            raise
        result["error"] = f"env_client failed to import: {one_line_error(exc)}"
        out.emit(result)
        return 1

    target = getattr(module, fn_name, None)
    if not callable(target):
        result["missing"] = True
        result["error"] = f"env_client has no {fn_name}() function"
        out.emit(result)
        return 1

    try:
        value = target(*call_args)
        if inspect.iscoroutine(value):
            value = asyncio.run(value)
    except BaseException as exc:  # noqa: BLE001 - the environment's failure is the result
        if isinstance(exc, KeyboardInterrupt):
            raise
        result["error"] = one_line_error(exc)
        out.emit(result)
        return 1

    error = returned_error(value, fn_name)
    result["result"] = jsonable(value)
    result["error"] = error
    result["ok"] = error is None
    out.emit(result)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
