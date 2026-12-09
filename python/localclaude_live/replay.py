"""Walk-forward replay of one policy version over recorded observations (fresh policy state).

    python -m localclaude_live.replay --policy .localclaude/live/policies/v2 --reward .localclaude/live/reward.py \
        --data .localclaude/live/train/observations.jsonl --from 1 --to 400 --delay 1 --rules .localclaude/live/rules.json

The policy acts on every observation with from <= seq <= to (in order). The reward of step t is computed once the
observation t+delay has been acted on (so the last `delay` steps are not scored), and forwarded to learn() — exactly
like the live loop. `--delay` defaults to the REWARD_DELAY_STEPS the reward module declares (else 1). Prints one JSON
object as the last line:

    {"meanReward","steps","positiveRate","errors","totalReward","decisions","rewardErrors","missingRules","avgDecisionMs",
     "firstError","trades","explained","delay","objectiveMetric","objectiveSteps","ruleStats"}

`trades` counts decisions the policy marked `"traded": true`, `explained` those carrying reasoning + signals (§12.1).
`objectiveMetric` is the mean of the reward module's optional `objective_metric(history, t)` over the scored steps
(null without one; §14.1) and `ruleStats` gives per rule id {"meanAbs", "distinct"} — the mean absolute contribution
and how many distinct values the rule took (1 = it never changes).
`--steps-out <file>` writes one JSON line per decision:
{"seq","action","error","total","breakdown","raw","reasoning","signals","traded"}.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from localclaude_live.protocol import (  # noqa: E402
    apply_rules,
    call_objective_metric,
    call_reward,
    decision_fields,
    effective_delay,
    history_window,
    jsonable,
    load_policy,
    load_reward,
    objective_metric_of,
    parse_rules,
    read_rows,
    setup_stdio,
    short_error,
)

MAX_DISTINCT_TRACKED = 50


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Walk-forward replay of a LIVE policy")
    parser.add_argument("--policy", required=True)
    parser.add_argument("--reward", default=None)
    parser.add_argument("--data", required=True)
    parser.add_argument("--format", choices=["jsonl", "csv"], default=None)
    parser.add_argument("--from", dest="from_seq", type=int, default=None)
    parser.add_argument("--to", dest="to_seq", type=int, default=None)
    parser.add_argument("--delay", default=None, help="reward delay in steps (default: the reward module's REWARD_DELAY_STEPS, else 1)")
    parser.add_argument("--rules", default=None, help="rules JSON file")
    parser.add_argument("--weights", default=None, help="JSON {rule_id: weight} or a rules list")
    parser.add_argument("--missing", choices=["zero", "null"], default="zero")
    parser.add_argument("--state", default=None, help="state folder (default: a fresh temporary folder)")
    parser.add_argument("--steps-out", default=None)
    parser.add_argument("--no-learn", action="store_true", help="do not call learn() during the replay")
    args = parser.parse_args(argv)
    out = setup_stdio()
    os.environ.setdefault("LOCALCLAUDE_ACTION_MODE", "shadow")
    os.environ["LOCALCLAUDE_ACTION_MODE"] = "shadow"

    temp_state = None
    state_dir = args.state
    if not state_dir:
        temp_state = tempfile.mkdtemp(prefix="lc-replay-")
        state_dir = temp_state
    steps_fh = None
    try:
        rules = parse_rules(args.rules, args.weights)
        policy = load_policy(args.policy, state_dir)
        loaded = load_reward(args.reward) if args.reward else None
        reward_fn = loaded[1] if loaded else None
        metric_fn = objective_metric_of(loaded[0]) if loaded else None
        rows = [
            r
            for r in read_rows(args.data, args.format)
            if (args.from_seq is None or r[0] >= args.from_seq) and (args.to_seq is None or r[0] <= args.to_seq)
        ]
        delay = effective_delay(args.delay, loaded[0] if loaded else None)
        if args.steps_out:
            os.makedirs(os.path.dirname(os.path.abspath(args.steps_out)), exist_ok=True)
            steps_fh = open(args.steps_out, "w", encoding="utf-8", newline="\n")

        entries = []
        errors = 0
        reward_errors = 0
        totals = []
        positive = 0
        decision_ms = 0.0
        missing_rules = set()
        first_error = None
        trades = 0
        explained = 0
        metrics = []
        rule_abs = {}
        rule_values = {}
        for index, (seq, observation) in enumerate(rows):
            started = time.perf_counter()
            action = None
            error = None
            try:
                action = policy.act(observation)
            except Exception as exc:  # noqa: BLE001
                errors += 1
                error = short_error(exc, 600)
                first_error = first_error or error
            decision_ms += (time.perf_counter() - started) * 1000
            fields = decision_fields(action)
            if fields["traded"]:
                trades += 1
            if fields["reasoning"] is not None and fields["signals"] is not None:
                explained += 1
            entries.append({"seq": seq, "observation": observation, "action": action, "error": error, "fields": fields})
            scored = index - delay
            if scored < 0:
                continue
            entry = entries[scored]
            window, t = history_window(entries, scored, delay)
            total = None
            breakdown = {}
            raw = {}
            try:
                raw = call_reward(reward_fn, window, t) if reward_fn else {}
                total, breakdown, missing = apply_rules(raw, rules, "null" if reward_fn is None else args.missing)
                missing_rules.update(missing)
            except Exception as exc:  # noqa: BLE001
                reward_errors += 1
                first_error = first_error or f"reward: {short_error(exc, 600)}"
            if total is not None:
                totals.append(total)
                if total > 0:
                    positive += 1
                metric = call_objective_metric(metric_fn, window, t)
                if metric is not None:
                    metrics.append(metric)
                for rid, value in breakdown.items():
                    if value is None:
                        continue
                    rule_abs[rid] = rule_abs.get(rid, 0.0) + abs(value)
                    seen = rule_values.setdefault(rid, set())
                    if len(seen) < MAX_DISTINCT_TRACKED:
                        seen.add(round(value, 6))
                if not args.no_learn:
                    try:
                        policy.learn(entry["observation"], entry["action"], float(total))
                    except Exception as exc:  # noqa: BLE001
                        first_error = first_error or f"learn: {short_error(exc, 600)}"
            if steps_fh is not None:
                steps_fh.write(
                    json.dumps(
                        jsonable(
                            {
                                "seq": entry["seq"],
                                "action": entry["action"],
                                "error": entry["error"],
                                "total": total,
                                "breakdown": breakdown,
                                "raw": raw,
                                **entry["fields"],
                            }
                        ),
                        ensure_ascii=False,
                        allow_nan=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
            # Keep memory bounded on long replays: rewards only look HISTORY_BEFORE steps back.
            stale = scored - 2 * 64
            if stale >= 0 and entries[stale]["observation"] is not None:
                entries[stale] = {"seq": entries[stale]["seq"], "observation": None, "action": None, "error": None, "fields": None}

        steps = len(totals)
        total_reward = round(sum(totals), 6)
        result = {
            "meanReward": round(total_reward / steps, 6) if steps else None,
            "steps": steps,
            "positiveRate": round(positive / steps, 6) if steps else None,
            "errors": errors,
            "totalReward": total_reward,
            "decisions": len(rows),
            "rewardErrors": reward_errors,
            "missingRules": sorted(missing_rules),
            "avgDecisionMs": round(decision_ms / len(rows), 3) if rows else None,
            "firstError": first_error,
            "trades": trades,
            "explained": explained,
            "delay": delay,
            "objectiveMetric": round(sum(metrics) / len(metrics), 6) if metrics else None,
            "objectiveSteps": len(metrics),
            "ruleStats": {
                rid: {"meanAbs": round(rule_abs[rid] / steps, 6) if steps else 0.0, "distinct": len(rule_values.get(rid, ()))}
                for rid in sorted(rule_abs)
            },
        }
        out.emit(result)
        return 0
    except Exception as exc:  # noqa: BLE001
        out.emit({"meanReward": None, "steps": 0, "positiveRate": None, "errors": 1, "totalReward": 0, "fatal": short_error(exc)})
        return 2
    finally:
        if steps_fh is not None:
            steps_fh.close()
        if temp_state:
            shutil.rmtree(temp_state, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
