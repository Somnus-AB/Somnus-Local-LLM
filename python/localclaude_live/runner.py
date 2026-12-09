"""Long-lived policy host (JSON lines on stdin/stdout).

    {"type":"observe","seq":12,"observation":{...}}                → {"type":"action","seq":12,"action":...,"ms":0.4,
                                                                        "reasoning":"…"|null,"signals":{…}|null,"traded":bool}
                                                                     | {"type":"error","seq":12,"message":"..."}
    (reasoning / signals / traded are lifted out of the action dict when the policy provides them — SPEC §12.1)
    {"type":"learn","seq":11,"observation":...,"action":...,"reward":1.0}   (no reply; failures → {"type":"log"})
    {"type":"save"}                                                  → {"type":"saved"} | {"type":"error","message"}
    {"type":"ping"}                                                  → {"type":"pong"}
    {"type":"shutdown"}                                              → saves, {"type":"bye"}, exits

On start: {"type":"ready","pid":…,"canLearn":bool} or {"type":"fatal","message":…} (exit code 2).
"""

from __future__ import annotations

import argparse
import os
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from localclaude_live.protocol import decision_fields, load_policy, read_messages, setup_stdio, short_error  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="LIVE policy runner")
    parser.add_argument("--policy", required=True, help="policy version folder containing policy.py")
    parser.add_argument("--state", required=True, help="state folder for this policy version")
    args = parser.parse_args(argv)
    out = setup_stdio()

    try:
        policy = load_policy(args.policy, args.state)
    except BaseException as exc:  # noqa: BLE001 - report every load failure
        out.emit({"type": "fatal", "message": f"Policy failed to load: {short_error(exc)}"})
        return 2
    out.emit({"type": "ready", "pid": os.getpid(), "canLearn": policy.can_learn, "paramsPath": policy.params_path})

    for msg, problem in read_messages():
        if msg is None:
            out.emit({"type": "error", "message": problem})
            continue
        # §14.2: params.json is re-read every LOCALCLAUDE_PARAMS_REFRESH_SECONDS (default 10) — tuning without a rebuild
        try:
            if policy.refresh_params():
                out.emit({"type": "log", "level": "info", "message": f"params reloaded from {policy.params_path}"})
        except BaseException as exc:  # noqa: BLE001
            if isinstance(exc, KeyboardInterrupt):
                raise
            out.emit({"type": "log", "level": "warn", "message": f"params reload failed: {short_error(exc, 600)}"})
        kind = msg.get("type")
        seq = msg.get("seq")
        if kind == "observe":
            started = time.perf_counter()
            try:
                action = policy.act(msg.get("observation"))
            except BaseException as exc:  # noqa: BLE001
                if isinstance(exc, KeyboardInterrupt):
                    raise
                out.emit({"type": "error", "seq": seq, "message": short_error(exc)})
                continue
            ms = round((time.perf_counter() - started) * 1000, 3)
            out.emit({"type": "action", "seq": seq, "action": action, "ms": ms, **decision_fields(action)})
        elif kind == "learn":
            try:
                reward = msg.get("reward")
                if reward is not None:
                    policy.learn(msg.get("observation"), msg.get("action"), float(reward))
            except BaseException as exc:  # noqa: BLE001
                if isinstance(exc, KeyboardInterrupt):
                    raise
                out.emit({"type": "log", "level": "warn", "seq": seq, "message": f"learn() failed: {short_error(exc, 600)}"})
        elif kind == "save":
            try:
                policy.save()
                out.emit({"type": "saved"})
            except BaseException as exc:  # noqa: BLE001
                out.emit({"type": "error", "message": f"save() failed: {short_error(exc, 600)}"})
        elif kind == "ping":
            out.emit({"type": "pong"})
        elif kind == "shutdown":
            try:
                policy.save()
            except BaseException as exc:  # noqa: BLE001
                out.emit({"type": "log", "level": "warn", "message": f"save() failed: {short_error(exc, 600)}"})
            out.emit({"type": "bye"})
            return 0
        else:
            out.emit({"type": "error", "seq": seq, "message": f"unknown message type {kind!r}"})

    try:
        policy.save()
    except BaseException:  # noqa: BLE001
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
