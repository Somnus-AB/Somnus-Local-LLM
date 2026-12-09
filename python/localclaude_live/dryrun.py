"""Dry run: feeds up to 20 recorded (or sample) observations through a policy and the reward function.

    python -m localclaude_live.dryrun --policy .localclaude/live/policies/v1 --reward .localclaude/live/reward.py \
        --rules .localclaude/live/rules.json --delay 1 --data .localclaude/live/observations.jsonl \
        --samples .localclaude/live/sample_observations.jsonl

Uses the newest `--count` rows of `--data` when it has at least that many, otherwise `--samples`, otherwise whatever
`--data` has. The policy runs with LOCALCLAUDE_ACTION_MODE=shadow and a fresh temporary state folder. `--delay`
defaults to the REWARD_DELAY_STEPS the reward module declares (else 1).
Prints {"ok","source","observations","steps","scored","summary","errors":[...],"rewardErrors":[...],
"missingRules":[...],"meanReward","actions":[...],"error","trades","explained","delay","distinctRewards",
"holdRewards","tradeRewards","blockedOrders","signalStats"} as the last line; exit code 0 when ok.
`trades` counts decisions marked `"traded": true`, `explained` those carrying reasoning + signals (SPEC §12.1).
Orders are blocked in the dry run (the order guard of protocol.py — only LOCALCLAUDE_ACTION_MODE=live sends them):
`blockedOrders` counts the act() calls during which the guard blocked at least one order (POST / PUT / DELETE …). Such
a decision is a trade intent and counts in `trades` as well (once, also when it said "traded": true); an act() that
fails with the blocked order itself is not a policy error (its action is then None).
`signalStats` summarises the `signals` of every decision per key (at most 24 keys, first seen first):
{"distinct", "numeric", "min", "max", "examples"} — distinct values (numbers rounded to 6 decimals), whether every
value was a number, min / max of the numeric values (null without any) and up to 3 distinct example values; a signal
with distinct 1 never changed (e.g. a field the policy reads that the observations do not carry). {} without signals.
`scored` / `summary` ("scored N of M") say how many of the M observations got a reward: a delay of d scores M - d
steps, so a long declared REWARD_DELAY_STEPS simply scores fewer (SPEC §15.2) — zero scored steps is not a failure
when the delay exceeds the data, only a note. `holdRewards` / `tradeRewards` summarise the reward totals of hold
decisions (traded false) and trade decisions (count, distinct, min, max, mean) so counterfactual hold scoring is
visible.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from localclaude_live.protocol import (  # noqa: E402
    apply_rules,
    blocked_order_count,
    call_reward,
    decision_fields,
    effective_delay,
    history_window,
    is_order_blocked,
    load_policy,
    load_reward,
    parse_rules,
    read_rows,
    setup_stdio,
    short_error,
)


def _distribution(values):
    """count / distinct / min / max / mean of reward totals, or None when there are none."""
    if not values:
        return None
    return {
        "count": len(values),
        "distinct": len({round(v, 6) for v in values}),
        "min": round(min(values), 6),
        "max": round(max(values), 6),
        "mean": round(sum(values) / len(values), 6),
    }


MAX_SIGNAL_STAT_KEYS = 24
MAX_SIGNAL_EXAMPLES = 3


class SignalStats:
    """Per signal key over all decisions: distinct values, numeric or not, numeric min / max, first examples."""

    def __init__(self):
        self._keys = {}

    def add(self, signals):
        if not isinstance(signals, dict):
            return
        for key, value in signals.items():
            stat = self._keys.get(key)
            if stat is None:
                if len(self._keys) >= MAX_SIGNAL_STAT_KEYS:
                    continue
                stat = self._keys[key] = {"seen": set(), "numeric": True, "min": None, "max": None, "examples": []}
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                ident = ("n", round(value, 6))
                stat["min"] = value if stat["min"] is None else min(stat["min"], value)
                stat["max"] = value if stat["max"] is None else max(stat["max"], value)
            else:
                stat["numeric"] = False
                ident = ("b", value) if isinstance(value, bool) else ("s", str(value))
            if ident not in stat["seen"]:
                stat["seen"].add(ident)
                if len(stat["examples"]) < MAX_SIGNAL_EXAMPLES:
                    stat["examples"].append(value)

    def result(self):
        return {
            key: {
                "distinct": len(stat["seen"]),
                "numeric": stat["numeric"],
                "min": None if stat["min"] is None else round(stat["min"], 6),
                "max": None if stat["max"] is None else round(stat["max"], 6),
                "examples": list(stat["examples"]),
            }
            for key, stat in self._keys.items()
        }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Dry run of a LIVE policy + reward function")
    parser.add_argument("--policy", required=True)
    parser.add_argument("--reward", default=None)
    parser.add_argument("--rules", default=None)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--delay", default=None, help="reward delay in steps (default: the reward module's REWARD_DELAY_STEPS, else 1)")
    parser.add_argument("--data", default=None)
    parser.add_argument("--samples", default=None)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--missing", choices=["zero", "null"], default="zero")
    args = parser.parse_args(argv)
    out = setup_stdio()
    os.environ["LOCALCLAUDE_ACTION_MODE"] = "shadow"

    result = {
        "ok": False,
        "source": None,
        "observations": 0,
        "steps": 0,
        "errors": [],
        "rewardErrors": [],
        "missingRules": [],
        "meanReward": None,
        "actions": [],
        "error": None,
        "trades": 0,
        "explained": 0,
        "delay": None,
        "distinctRewards": 0,
        "scored": 0,
        "summary": "scored 0 of 0",
        "holdRewards": None,
        "tradeRewards": None,
        "blockedOrders": 0,
        "signalStats": {},
    }
    count = max(1, args.count)
    recorded = read_rows(args.data) if args.data else []
    samples = read_rows(args.samples) if args.samples else []
    if len(recorded) >= count:
        rows, result["source"] = recorded[-count:], "recorded"
    elif samples:
        rows, result["source"] = samples[:count], "samples"
    elif recorded:
        rows, result["source"] = recorded, "recorded"
    else:
        result["error"] = "No observations to dry-run with — record some or write sample_observations.jsonl (one JSON observation per line)."
        out.emit(result)
        return 1
    result["observations"] = len(rows)

    state_dir = tempfile.mkdtemp(prefix="lc-dryrun-")
    try:
        try:
            rules = parse_rules(args.rules, args.weights)
            policy = load_policy(args.policy, state_dir)
            loaded = load_reward(args.reward) if args.reward else None
        except BaseException as exc:  # noqa: BLE001
            result["error"] = short_error(exc)
            out.emit(result)
            return 1
        reward_fn = loaded[1] if loaded else None
        delay = effective_delay(args.delay, loaded[0] if loaded else None)
        result["delay"] = delay
        entries = []
        totals = []
        hold_totals = []
        trade_totals = []
        missing_rules = set()
        signal_stats = SignalStats()
        for index, (seq, observation) in enumerate(rows):
            action = None
            blocked_before = blocked_order_count()
            try:
                action = policy.act(observation)
            except Exception as exc:  # noqa: BLE001
                # an act() that fails with its own blocked order is a trade intent, not a policy error
                blocked_itself = blocked_order_count() > blocked_before and is_order_blocked(exc)
                if not blocked_itself and len(result["errors"]) < 5:
                    result["errors"].append({"seq": seq, "message": short_error(exc, 900)})
            order_blocked = blocked_order_count() > blocked_before
            if order_blocked:
                result["blockedOrders"] += 1
            fields = decision_fields(action)
            signal_stats.add(fields["signals"])
            if fields["traded"] or order_blocked:
                result["trades"] += 1
            if fields["reasoning"] is not None and fields["signals"] is not None:
                result["explained"] += 1
            if len(result["actions"]) < 3:
                result["actions"].append(action)
            entries.append({"seq": seq, "observation": observation, "action": action})
            scored = index - delay
            if scored < 0:
                continue
            window, t = history_window(entries, scored, delay)
            try:
                raw = call_reward(reward_fn, window, t) if reward_fn else {}
                total, _breakdown, missing = apply_rules(raw, rules, "null" if reward_fn is None else args.missing)
                if reward_fn is not None:
                    missing_rules.update(missing)
                if total is not None:
                    totals.append(total)
                    (trade_totals if decision_fields(entries[scored]["action"])["traded"] else hold_totals).append(total)
                    try:
                        policy.learn(entries[scored]["observation"], entries[scored]["action"], float(total))
                    except Exception as exc:  # noqa: BLE001
                        if len(result["errors"]) < 5:
                            result["errors"].append({"seq": seq, "message": f"learn(): {short_error(exc, 900)}"})
            except Exception as exc:  # noqa: BLE001
                if len(result["rewardErrors"]) < 5:
                    result["rewardErrors"].append({"seq": entries[scored]["seq"], "message": short_error(exc, 900)})
            result["steps"] += 1
        result["missingRules"] = sorted(missing_rules)
        result["meanReward"] = round(sum(totals) / len(totals), 6) if totals else None
        # how many different totals the reward function produced (1 = it cannot tell good from bad decisions)
        result["distinctRewards"] = len({round(t, 6) for t in totals})
        result["scored"] = result["steps"]
        result["summary"] = f"scored {result['steps']} of {result['observations']}"
        result["holdRewards"] = _distribution(hold_totals)
        result["tradeRewards"] = _distribution(trade_totals)
        result["signalStats"] = signal_stats.result()
        delay_exceeds_data = result["steps"] == 0 and delay >= len(rows)
        result["ok"] = (
            (result["steps"] > 0 or delay_exceeds_data)
            and not result["errors"]
            and not result["rewardErrors"]
            and not result["missingRules"]
        )
        if result["steps"] == 0:
            result["error"] = (
                f"scored 0 of {len(rows)}: the reward delay of {delay} step(s) exceeds the observations available, "
                "so the reward function was not exercised (the policy ran on every observation)."
                if delay_exceeds_data
                else f"Not enough observations for a reward delay of {delay} step(s)."
            )
        out.emit(result)
        return 0 if result["ok"] else 1
    finally:
        shutil.rmtree(state_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
