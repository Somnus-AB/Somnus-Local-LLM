"""Runs the reward tests of a LIVE run and checks that every reward rule is exercised.

    python -m localclaude_live.reward_test --reward .localclaude/live/reward.py \
        --tests .localclaude/live/reward_test.py --rules .localclaude/live/rules.json

Test file contract: module-level functions named ``test_*`` (run in file order). A test may take one parameter — it
receives the ``reward`` function (``from reward import reward`` also works). Tests fail by raising (e.g. ``assert``).
A rule counts as covered when at least one reward() call during the tests returned a non-zero value for it
(``--allow-null``: a ``None`` value counts too — hybrid mode, the judge decides those rules).

Prints {"ok","tests","passed","failed":[{"name","error"}],"uncoveredRules":[...],"calls","error","declaredDelay"}
as the last line (``declaredDelay`` = the module's REWARD_DELAY_STEPS or null); exit code 0 when ok.
"""

from __future__ import annotations

import argparse
import inspect
import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from localclaude_live.protocol import (  # noqa: E402
    call_reward,
    declared_reward_delay,
    load_module,
    load_reward,
    parse_rules,
    setup_stdio,
    short_error,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run LIVE reward tests")
    parser.add_argument("--reward", required=True)
    parser.add_argument("--tests", required=True)
    parser.add_argument("--rules", default=None)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--allow-null", action="store_true")
    args = parser.parse_args(argv)
    out = setup_stdio()
    os.environ["LOCALCLAUDE_ACTION_MODE"] = "shadow"

    result = {
        "ok": False,
        "tests": 0,
        "passed": 0,
        "failed": [],
        "uncoveredRules": [],
        "calls": 0,
        "error": None,
        "declaredDelay": None,
    }
    try:
        rules = parse_rules(args.rules, args.weights)
        module, original = load_reward(args.reward)  # type: ignore[misc]
    except BaseException as exc:  # noqa: BLE001
        result["error"] = f"Reward function failed to load: {short_error(exc)}"
        out.emit(result)
        return 1
    result["declaredDelay"] = declared_reward_delay(module)

    covered = set()

    def recording_reward(history, t):
        value = original(history, t)
        result["calls"] += 1
        try:
            raw = call_reward(lambda h, i: value, history, t)
            for rule_id, magnitude in raw.items():
                if magnitude is None:
                    if args.allow_null:
                        covered.add(rule_id)
                elif magnitude != 0:
                    covered.add(rule_id)
        except Exception:  # noqa: BLE001 - the test decides what to do with a malformed value
            pass
        return value

    module.reward = recording_reward
    sys.modules["reward"] = module

    try:
        tests_module = load_module(args.tests, "localclaude_reward_tests")
    except BaseException as exc:  # noqa: BLE001
        result["error"] = f"Reward tests failed to import: {short_error(exc)}"
        out.emit(result)
        return 1

    tests = [
        (name, fn)
        for name, fn in vars(tests_module).items()
        if name.startswith("test") and inspect.isfunction(fn) and getattr(fn, "__module__", None) == tests_module.__name__
    ]
    tests.sort(key=lambda item: item[1].__code__.co_firstlineno)
    result["tests"] = len(tests)
    for name, fn in tests:
        try:
            params = [
                p
                for p in inspect.signature(fn).parameters.values()
                if p.default is inspect.Parameter.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
            ]
            if params:
                fn(recording_reward)
            else:
                fn()
            result["passed"] += 1
        except BaseException as exc:  # noqa: BLE001
            if isinstance(exc, KeyboardInterrupt):
                raise
            result["failed"].append({"name": name, "error": short_error(exc, 900)})

    result["uncoveredRules"] = [r["id"] for r in rules if r["id"] not in covered]
    if not tests:
        result["error"] = "No tests found — define functions named test_* in the tests file."
    result["ok"] = bool(tests) and not result["failed"] and not result["uncoveredRules"]
    out.emit(result)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
