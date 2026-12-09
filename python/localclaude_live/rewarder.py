"""Long-lived reward host (JSON lines on stdin/stdout).

    {"type":"score","seq":12,"t":64,"history":[{"seq","observation","action"}...],
     "rules":[{"id","sign","weight"}...],"missing":"zero"|"null"}
        → {"type":"reward","seq":12,"total":1.0,"breakdown":{"rule":1.0},"raw":{"rule":1},"missing":[]}
        | {"type":"error","seq":12,"message":"..."}

OBSERVATION CACHE (SPEC-PHASE3.md §21.8): the process keeps every observation it was sent by its ``seq``. A history
entry ``{"seq": 812, "action": ..., "cached": true}`` carries no observation — it is filled in from that cache before
the reward function runs, so ``reward(history, t)`` always sees full ``{seq, observation, action}`` entries (shared
objects: treat them as read-only). After each message the cache drops the seqs below the window's lowest. A cached
seq the process does not hold → ``{"type":"error","seq":12,"code":"cache_miss","missing":[812],"message":"..."}`` (the
reward function is not called; the engine sends the window in full).

``weights`` ({rule_id: weight}) is accepted as well and overrides the weights of ``rules``.
Without ``--reward`` every rule is left to the judge (all values null).
On start: {"type":"ready","pid":…,"delay":N|null} or {"type":"fatal","message"} (exit code 2) — ``delay`` is the
``REWARD_DELAY_STEPS`` the reward module declares (SPEC-PHASE3.md §13.1.6), null when it declares none.
"""

from __future__ import annotations

import argparse
import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from localclaude_live.protocol import (  # noqa: E402
    apply_rules,
    call_reward,
    declared_reward_delay,
    load_reward,
    normalize_sign,
    read_messages,
    setup_stdio,
    short_error,
)


def restore_history(entries, cache):
    """§21.8: (history with every ``cached`` entry filled from ``cache``, seqs missing from it). Full entries with an
    integer seq are cached; afterwards the cache keeps only seqs at or above the window's lowest."""
    history = []
    missing = []
    low = None
    for entry in entries:
        seq = entry.get("seq") if isinstance(entry, dict) else None
        if isinstance(seq, int) and not isinstance(seq, bool):
            low = seq if low is None else min(low, seq)
            if entry.get("cached") is True:
                if seq in cache:
                    history.append({"seq": seq, "observation": cache[seq], "action": entry.get("action")})
                else:
                    missing.append(seq)
                continue
            if "observation" in entry:
                cache[seq] = entry["observation"]
        history.append(entry)
    if low is not None:
        for key in [k for k in cache if k < low]:
            del cache[key]
    return history, missing


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="LIVE reward function host")
    parser.add_argument("--reward", default=None, help="reward.py (omit in judge mode)")
    args = parser.parse_args(argv)
    out = setup_stdio()

    try:
        loaded = load_reward(args.reward)
    except BaseException as exc:  # noqa: BLE001
        out.emit({"type": "fatal", "message": f"Reward function failed to load: {short_error(exc)}"})
        return 2
    fn = loaded[1] if loaded else None
    out.emit({"type": "ready", "pid": os.getpid(), "delay": declared_reward_delay(loaded[0]) if loaded else None})

    cache = {}
    for msg, problem in read_messages():
        if msg is None:
            out.emit({"type": "error", "message": problem})
            continue
        kind = msg.get("type")
        seq = msg.get("seq")
        if kind == "ping":
            out.emit({"type": "pong"})
            continue
        if kind == "shutdown":
            out.emit({"type": "bye"})
            return 0
        if kind != "score":
            out.emit({"type": "error", "seq": seq, "message": f"unknown message type {kind!r}"})
            continue
        try:
            raw_history = msg.get("history")
            history, missing_seqs = restore_history(raw_history if isinstance(raw_history, list) else [], cache)
            if missing_seqs:
                out.emit(
                    {
                        "type": "error",
                        "seq": seq,
                        "code": "cache_miss",
                        "missing": missing_seqs[:20],
                        "message": f"the observations of seq {', '.join(str(s) for s in missing_seqs[:5])} were never sent to this reward process",
                    }
                )
                continue
            t = msg.get("t")
            if not isinstance(t, int):
                t = next((i for i, e in enumerate(history) if e.get("seq") == seq), len(history) - 1)
            rules = [
                {"id": str(r.get("id")), "sign": normalize_sign(r.get("sign")), "weight": float(r.get("weight", 1))}
                for r in (msg.get("rules") or [])
                if isinstance(r, dict) and r.get("id") is not None
            ]
            weights = msg.get("weights")
            if isinstance(weights, dict):
                for rule in rules:
                    if rule["id"] in weights:
                        rule["weight"] = float(weights[rule["id"]])
            raw = call_reward(fn, history, t) if fn else {}
            total, breakdown, missing = apply_rules(raw, rules, "null" if msg.get("missing") == "null" or fn is None else "zero")
            out.emit({"type": "reward", "seq": seq, "total": total, "breakdown": breakdown, "raw": raw, "missing": missing})
        except BaseException as exc:  # noqa: BLE001
            if isinstance(exc, KeyboardInterrupt):
                raise
            out.emit({"type": "error", "seq": seq, "message": short_error(exc)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
