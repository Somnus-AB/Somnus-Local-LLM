"""Replays one policy version over the HOLDOUT part of the history sources (SPEC-PHASE3.md §21.6, §21.9).

    python -m localclaude_live.history_replay --policy .localclaude/live/policies/v2 \
        --adapter .localclaude/live/history_adapter.py --history past=C:/data/history [--history desk=...] \
        [--episodes-from 0.6] [--episodes-to 1] [--max-episodes 400] [--calibration .localclaude/live/calibration-train.json] \
        [--reward .localclaude/live/reward.py] [--delay N] [--rules .localclaude/live/rules.json] [--sides Up,Down] \
        [--slippage 0.01] [--max-rows 400000]

A policy that may bet once per round cannot be judged on three live rounds; it is judged on hundreds of old ones.
Every history source is read through the adapter (`history_episodes`, episodes with a known outcome), put in time
order (episode id, digit runs compared as numbers) and sliced to [--episodes-from, --episodes-to) — the part the
train-only calibration (`evidence --out-train`, the first 0.6) was NOT fitted on. The adapter's optional

    FILL_DELAY_SECONDS = 2   # seconds between an order and its fill (the desk fills 2 s after the request); default 0

    def synthetic_observation(episode, row, revealed, position=None):
        \"\"\"An observation shaped like the LIVE feed's, built from one history row: `episode` is the episode dict
        (id, source, outcome, rows), `row` the current row, `revealed` a list of (episode_id, outcome) of episodes
        that ended before this moment (so the observation can carry the settled results the live feed would show),
        `position` None when flat, else the position the replay holds: {"side", "paid", "shares", "cost": 1.0,
        "filledElapsed", "markBid"} — show it where the live feed shows open positions.
        Return None when the source cannot be made to look like the live feed.\"\"\"

turns each row into an observation the policy acts on (LOCALCLAUDE_ACTION_MODE=shadow — the order guard blocks
orders; params.json is respected; LOCALCLAUDE_CALIBRATION_PATH points lc_calibration at --calibration). The replay
passes `position` only when the function takes a 4th positional parameter (`inspect.signature`), else it calls it
with three arguments as before. Rows keep a "bid" map ({side: best bid}) when the adapter's rows carry one. Without
the function the result is {"ok": false, "available": false, ...}: history replay is not available for this run.
Never copy episode["outcome"] into the observation — that is the answer; `revealed` carries what the live feed shows.

Scoring (the reference-reward semantics, applied directly, with the desk's fill delay and early exits):
- BUY: the FIRST decision of an episode marked "traded": true that is not a SELL names a side (keys side / outcome /
  choice / direction / bet / position / token / buy / action / type / order; a value such as "BUY_UP" works). It
  fills at the first row of the episode whose elapsed ≥ decision elapsed + FILL_DELAY_SECONDS, at that row's price:
  paid = row["price"][side] + --slippage (default 0.01 for sources whose prices are mids; capped at 0.99). When no
  such row exists before the episode ends (none later, or at/after EPISODE_SECONDS) the order is NOT filled: a
  `lateOrders` count, neither scored nor an extra trade — the next traded decision may still enter the round.
  Later traded buys in the same episode count as extraTrades (never scored); a traded decision without a side or a
  price is an unscoredTrade. A filled buy is a position {side, paid, shares = 1/paid per $1, filledElapsed}.
- SELL: a "traded": true decision whose action / type / decision contains "SELL" (case-insensitive: "SELL",
  "SELL_UP") or that carries "sell": true. It is never read as a buy of the side it names. While a position is open
  (filled, and the sell names its side or no side) it closes the position at the held side's bid at the row
  FILL_DELAY_SECONDS later (same fill rule): bid = row["bid"][side] when the rows carry bids, else
  max(0.01, price − 2 × slippage); return = bid × shares − 1 per $ staked (`earlyExits`, `earlyExitReturn`). The
  round is then over for the policy (later traded decisions are extraTrades). A sell that cannot fill counts as a
  lateOrder and the position settles; a sell without an open position is a `strayExit`.
- SETTLEMENT: a position still open when the episode ends earns 1/paid − 1 when its side is the outcome, −1
  otherwise (`heldToSettlement`).
With --reward the reward module scores the stream too (history windows like the live engine: history[t] …
history[t + delay]), reported under "reward".

Last stdout line: {"ok","available","sources":[{"id","episodes","trades","wins","extraTrades","unscoredTrades",
"lateOrders","earlyExits","heldToSettlement","returnPerDollar","total","perEpisode"}],"episodes","decisions",
"trades","wins","winPct","extraTrades","unscoredTrades","lateOrders","earlyExits","earlyExitReturn",
"heldToSettlement","strayExits","fillDelaySeconds","positionAware","total","returnPerDollar","returnPerEpisode",
"maxDrawdownPerDollar","bySide":{side:{"trades","wins","returnPerDollar"}},"byElapsedBucket":[{"bucket","from","to",
"trades","wins","returnPerDollar"}],"errors":[{"episode","message"}],"policyErrors","explained","slippage",
"holdoutFrom","holdoutTo","reward","error"}. `trades` = heldToSettlement + earlyExits (scored entries, bucketed by
the elapsed of the buy decision); `returnPerEpisode` = total / episodes — a policy that trades rarely is judged on
what it earns per round.
"""

from __future__ import annotations

import argparse
import inspect
import math
import os
import re
import shutil
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from localclaude_live.evidence import Adapter, Episode, Problems, parse_history, read_history, sort_episodes  # noqa: E402
from localclaude_live.protocol import (  # noqa: E402
    apply_rules,
    call_reward,
    decision_fields,
    effective_delay,
    history_window,
    install_order_guard,
    load_module,
    load_policy,
    load_reward,
    parse_rules,
    setup_stdio,
    short_error,
)

SIDE_KEYS = ("side", "outcome", "choice", "direction", "bet", "position", "token", "buy", "action", "type", "order")
SELL_KEYS = ("action", "type", "decision")
MAX_ERRORS = 5
BUCKETS = 10
MAX_PAID = 0.99
MIN_BID = 0.01
EPS = 1e-9


def _num(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


class ReplayAdapter(Adapter):
    """The evidence adapter, keeping the optional per-side "bid" map of a row (what a held position sells at)."""

    def normalize_row(self, raw: Any) -> Optional[Dict[str, Any]]:
        row = super().normalize_row(raw)
        raw_bid = raw.get("bid") if row is not None and isinstance(raw, dict) else None
        if isinstance(raw_bid, dict):
            bid: Dict[str, Optional[float]] = {}
            for key, value in raw_bid.items():
                side = self.side_of(key)
                if side is None:
                    continue
                b = _num(value)
                bid[side] = b if b is not None and 0 <= b <= 1 else None
            if bid:
                row["bid"] = bid
        return row


def chosen_side(action: Any, sides: List[str], depth: int = 0) -> Optional[str]:
    """The side a traded decision names (one of `sides`), or None when the action does not say."""
    if not isinstance(action, dict) or depth > 1:
        return None
    lower = {s.lower(): s for s in sides}
    for key in SIDE_KEYS:
        value = action.get(key)
        if isinstance(value, str):
            text = value.strip().lower()
            if text in lower:
                return lower[text]
            for name in sorted(lower, key=len, reverse=True):
                if re.search(rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])", text):
                    return lower[name]
        elif isinstance(value, dict):
            found = chosen_side(value, sides, depth + 1)
            if found is not None:
                return found
    return None


def is_sell(action: Any) -> bool:
    """A decision that SELLS the open position: action / type / decision containing "sell", or "sell": true."""
    if not isinstance(action, dict):
        return False
    if action.get("sell") is True:
        return True
    for key in SELL_KEYS:
        value = action.get(key)
        if isinstance(value, str) and "sell" in value.lower():
            return True
    return False


def accepts_position(fn: Callable[..., Any]) -> bool:
    """True when synthetic_observation takes a 4th positional parameter (the replay's position) or *args."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    positional = 0
    for p in sig.parameters.values():
        if p.kind == p.VAR_POSITIONAL:
            return True
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD):
            positional += 1
    return positional >= 4


def fill_index(rows: List[Dict[str, Any]], i: int, delay: float, episode_seconds: Optional[float]) -> Optional[int]:
    """The row an order decided at rows[i] fills at: the first row whose elapsed ≥ rows[i].elapsed + delay (rows[i]
    itself without a delay); None when the episode ends first (no such row, or it lies at/after EPISODE_SECONDS)."""
    if delay <= 0:
        return i
    target = float(rows[i]["elapsed"]) + delay
    for j in range(i + 1, len(rows)):
        elapsed = float(rows[j]["elapsed"])
        if elapsed >= target - EPS:
            if episode_seconds is not None and elapsed >= episode_seconds:
                return None
            return j
    return None


def bid_of(row: Dict[str, Any], side: str, slippage: float) -> Optional[float]:
    """What the held side sells for at this row: row["bid"][side] when the rows carry bids, else price − 2 × slippage
    (at least 0.01); None without either."""
    bids = row.get("bid")
    if isinstance(bids, dict):
        b = _num(bids.get(side))
        if b is not None:
            return b
    price = _num((row.get("price") or {}).get(side))
    return None if price is None else max(MIN_BID, price - 2.0 * slippage)


class Tally:
    __slots__ = ("trades", "wins", "total", "episodes", "extra", "unscored", "late", "exits", "exit_total", "held", "stray")

    def __init__(self) -> None:
        self.trades = 0
        self.wins = 0
        self.total = 0.0
        self.episodes = 0
        self.extra = 0
        self.unscored = 0
        self.late = 0
        self.exits = 0
        self.exit_total = 0.0
        self.held = 0
        self.stray = 0

    def add(self, ret: float) -> None:
        self.trades += 1
        if ret > 0:
            self.wins += 1
        self.total += ret

    def per_dollar(self) -> Optional[float]:
        return round(self.total / self.trades, 6) if self.trades else None


def bucket_edges(episode_seconds: Optional[float], max_elapsed: float) -> List[float]:
    span = episode_seconds if episode_seconds else max(max_elapsed, 1.0)
    width = span / BUCKETS
    return [round(i * width, 6) for i in range(BUCKETS + 1)]


def bucket_index(elapsed: float, edges: List[float]) -> int:
    if elapsed <= edges[0]:
        return 0
    for i in range(len(edges) - 1):
        if elapsed < edges[i + 1]:
            return i
    return len(edges) - 2


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Replay a LIVE policy over the holdout part of the history sources")
    parser.add_argument("--policy", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--history", action="append", default=[], help="id=path (repeatable)")
    parser.add_argument("--episodes-from", type=float, default=0.6)
    parser.add_argument("--episodes-to", type=float, default=1.0)
    parser.add_argument("--max-episodes", type=int, default=400)
    parser.add_argument("--calibration", default=None, help="calibration table the policy reads (LOCALCLAUDE_CALIBRATION_PATH)")
    parser.add_argument("--reward", default=None)
    parser.add_argument("--delay", default=None)
    parser.add_argument("--rules", default=None)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--missing", choices=["zero", "null"], default="zero")
    parser.add_argument("--sides", default=None, help="comma-separated names the POLICY uses for the adapter's sides, in order")
    parser.add_argument("--slippage", type=float, default=0.01)
    parser.add_argument("--max-rows", type=int, default=400_000)
    args = parser.parse_args(argv)
    out = setup_stdio()
    os.environ["LOCALCLAUDE_ACTION_MODE"] = "shadow"
    install_order_guard()
    if args.calibration:
        os.environ["LOCALCLAUDE_CALIBRATION_PATH"] = os.path.abspath(args.calibration)
    slippage = max(0.0, float(args.slippage or 0.0))
    frac_from = max(0.0, min(1.0, float(args.episodes_from)))
    frac_to = max(frac_from, min(1.0, float(args.episodes_to)))
    max_episodes = max(1, int(args.max_episodes or 400))
    max_rows = max(1000, int(args.max_rows or 400_000))

    result: Dict[str, Any] = {
        "ok": False,
        "available": False,
        "sources": [],
        "episodes": 0,
        "decisions": 0,
        "trades": 0,
        "wins": 0,
        "winPct": None,
        "extraTrades": 0,
        "unscoredTrades": 0,
        "lateOrders": 0,
        "earlyExits": 0,
        "earlyExitReturn": 0.0,
        "heldToSettlement": 0,
        "strayExits": 0,
        "fillDelaySeconds": 0,
        "positionAware": False,
        "total": 0.0,
        "returnPerDollar": None,
        "returnPerEpisode": None,
        "maxDrawdownPerDollar": 0.0,
        "bySide": {},
        "byElapsedBucket": [],
        "errors": [],
        "policyErrors": 0,
        "explained": 0,
        "slippage": slippage,
        "holdoutFrom": frac_from,
        "holdoutTo": frac_to,
        "reward": None,
        "error": None,
    }
    problems = Problems()
    try:
        adapter = ReplayAdapter(load_module(args.adapter, "localclaude_history_adapter"))
    except BaseException as exc:  # noqa: BLE001
        if isinstance(exc, KeyboardInterrupt):
            raise
        result["error"] = f"The history adapter failed to load: {short_error(exc)}"
        out.emit(result)
        return 1
    synthetic = getattr(adapter.module, "synthetic_observation", None)
    if not callable(synthetic):
        result["error"] = "the history adapter has no synthetic_observation(episode, row, revealed) — history replay is not available for this run"
        out.emit(result)
        return 1
    result["available"] = True
    declared_delay = _num(getattr(adapter.module, "FILL_DELAY_SECONDS", None))
    fill_delay = declared_delay if declared_delay is not None and declared_delay > 0 else 0.0
    result["fillDelaySeconds"] = int(fill_delay) if fill_delay == int(fill_delay) else fill_delay
    position_aware = accepts_position(synthetic)
    result["positionAware"] = position_aware
    sides = list(adapter.sides)
    policy_sides = sides
    if args.sides:
        names = [s.strip() for s in str(args.sides).split(",") if s.strip()]
        if len(names) >= 2:
            policy_sides = names[: len(sides)] + sides[len(names) :]
    to_adapter = {policy_sides[i].lower(): sides[i] for i in range(min(len(sides), len(policy_sides)))}

    # the holdout slice of every source, in time order; trimmed proportionally to --max-episodes (newest kept)
    selected: List[Tuple[str, List[Episode]]] = []
    total_rows = 0
    for source_id, path in parse_history(args.history, problems):
        if not os.path.exists(path):
            problems.note(f"{source_id}: path {path} does not exist")
            selected.append((source_id, []))
            continue
        eps, _stats = read_history(adapter, source_id, path, max_rows, total_rows, problems)
        total_rows += sum(len(ep["rows"]) for ep in eps)
        ordered = sort_episodes(eps)
        n = len(ordered)
        start = int(math.floor(n * frac_from))
        end = n if frac_to >= 1.0 else int(math.floor(n * frac_to))
        selected.append((source_id, ordered[start:end]))
    total_selected = sum(len(eps) for _, eps in selected)
    if total_selected > max_episodes:
        trimmed: List[Tuple[str, List[Episode]]] = []
        for source_id, eps in selected:
            keep = int(round(len(eps) * max_episodes / total_selected)) if eps else 0
            keep = max(1, keep) if eps else 0
            trimmed.append((source_id, eps[-keep:] if keep else []))
        selected = trimmed
        problems.note(f"trimmed to {sum(len(e) for _, e in selected)} episodes (--max-episodes {max_episodes})")

    loaded = None
    reward_fn = None
    rules: List[Dict[str, Any]] = []
    try:
        if args.reward:
            loaded = load_reward(args.reward)
            reward_fn = loaded[1] if loaded else None
            rules = parse_rules(args.rules, args.weights)
    except BaseException as exc:  # noqa: BLE001
        if isinstance(exc, KeyboardInterrupt):
            raise
        result["error"] = f"The reward module failed to load: {short_error(exc)}"
        out.emit(result)
        return 1
    delay = effective_delay(args.delay, loaded[0] if loaded else None) if reward_fn else 0
    reward_totals: List[float] = []
    reward_errors = 0

    overall = Tally()
    by_side: Dict[str, Tally] = {s: Tally() for s in sides}
    by_bucket: List[Tally] = [Tally() for _ in range(BUCKETS)]
    bucket_trades: List[Tuple[float, float]] = []  # (elapsed of the buy decision, return) — bucketed once the span is known
    curve = {"value": 0.0, "peak": 0.0, "drawdown": 0.0, "max_elapsed": 0.0}
    policy_errors = 0

    def record_error(episode_id: Any, message: str) -> None:
        if len(result["errors"]) < MAX_ERRORS:
            result["errors"].append({"episode": None if episode_id is None else str(episode_id), "message": message[:600]})

    def score(tally: Tally, held: Dict[str, Any], ret: float) -> None:
        """One scored entry closed (sold early or settled) with `ret` per $ staked."""
        tally.add(ret)
        overall.add(ret)
        by_side[held["side"]].add(ret)
        bucket_trades.append((held["elapsed"], ret))
        curve["max_elapsed"] = max(curve["max_elapsed"], held["elapsed"])
        curve["value"] += ret
        curve["peak"] = max(curve["peak"], curve["value"])
        curve["drawdown"] = max(curve["drawdown"], curve["peak"] - curve["value"])

    def position_view(held: Dict[str, Any], row: Dict[str, Any]) -> Dict[str, Any]:
        """The open position as the adapter receives it (a fresh dict every row)."""
        mark = bid_of(row, held["side"], slippage)
        return {
            "side": held["side"],
            "paid": round(held["paid"], 6),
            "shares": round(held["shares"], 6),
            "cost": 1.0,
            "filledElapsed": held["filled"],
            "markBid": None if mark is None else round(mark, 6),
        }

    for source_id, eps in selected:
        tally = Tally()
        tally.episodes = len(eps)
        state_dir = tempfile.mkdtemp(prefix="lc-history-replay-")
        try:
            try:
                policy = load_policy(args.policy, state_dir)
            except BaseException as exc:  # noqa: BLE001
                if isinstance(exc, KeyboardInterrupt):
                    raise
                result["error"] = f"The policy failed to load: {short_error(exc)}"
                out.emit(result)
                return 1
            revealed: List[Tuple[Any, str]] = []
            entries: List[Dict[str, Any]] = []
            seq = 0
            for ep in eps:
                rows = ep["rows"]
                episode_view = {"id": ep["id"], "source": ep["source"], "outcome": ep["outcome"], "rows": rows}
                entered = False  # the round's one entry happened (filled, or traded without a side / price)
                done = False  # sold early: the round is over for the policy
                held: Optional[Dict[str, Any]] = None  # the position after a filled buy
                for i, row in enumerate(rows):
                    open_position = held if held is not None and not done and float(row["elapsed"]) >= held["filled"] - EPS else None
                    try:
                        if position_aware:
                            view = position_view(open_position, row) if open_position is not None else None
                            observation = synthetic(episode_view, row, list(revealed), view)
                        else:
                            observation = synthetic(episode_view, row, list(revealed))
                    except Exception as exc:  # noqa: BLE001
                        problems.error("synthetic_observation", exc)
                        continue
                    if observation is None:
                        continue
                    seq += 1
                    result["decisions"] += 1
                    action = None
                    try:
                        action = policy.act(observation)
                    except Exception as exc:  # noqa: BLE001
                        policy_errors += 1
                        record_error(ep["id"], short_error(exc, 600))
                    fields = decision_fields(action)
                    if fields["reasoning"] is not None and fields["signals"] is not None:
                        result["explained"] += 1
                    if fields["traded"]:
                        if done:
                            tally.extra += 1
                        elif is_sell(action):
                            # never a buy of the side it names: it closes the open position, or it is a stray exit
                            named = chosen_side(action, policy_sides)
                            side = to_adapter.get(named.lower()) if named else None
                            if open_position is None or (side is not None and side != open_position["side"]):
                                tally.stray += 1
                            else:
                                j = fill_index(rows, i, fill_delay, adapter.episode_seconds)
                                bid = bid_of(rows[j], open_position["side"], slippage) if j is not None else None
                                if bid is None:
                                    tally.late += 1
                                    if j is not None:
                                        record_error(ep["id"], f"no bid or price for {open_position['side']} at elapsed {rows[j]['elapsed']:g} — the sell could not fill; the position settles")
                                else:
                                    ret = bid * open_position["shares"] - 1.0
                                    tally.exits += 1
                                    tally.exit_total += ret
                                    score(tally, open_position, ret)
                                    done = True
                        elif entered:
                            tally.extra += 1
                        else:
                            named = chosen_side(action, policy_sides)
                            side = to_adapter.get(named.lower()) if named else None
                            if side is None:
                                entered = True
                                tally.unscored += 1
                                record_error(ep["id"], f"the decision said traded but named no side (action keys: {', '.join(sorted(action.keys())[:12]) if isinstance(action, dict) else type(action).__name__})")
                            else:
                                j = fill_index(rows, i, fill_delay, adapter.episode_seconds)
                                if j is None:
                                    tally.late += 1  # the round ends before the fill: not scored, the policy may try again
                                else:
                                    entered = True
                                    price = rows[j]["price"].get(side)
                                    if price is None:
                                        tally.unscored += 1
                                        record_error(ep["id"], f"no price for {side} at elapsed {rows[j]['elapsed']:g} — the trade could not be scored")
                                    else:
                                        paid = min(MAX_PAID, price + slippage)
                                        held = {"side": side, "paid": paid, "shares": 1.0 / paid, "filled": float(rows[j]["elapsed"]), "elapsed": float(row["elapsed"])}
                    if reward_fn is not None:
                        entries.append({"seq": seq, "observation": observation, "action": action})
                        scored = len(entries) - 1 - delay
                        if scored >= 0:
                            window, t = history_window(entries, scored, delay)
                            try:
                                raw = call_reward(reward_fn, window, t)
                                total, _breakdown, _missing = apply_rules(raw, rules, args.missing)
                                if total is not None:
                                    reward_totals.append(total)
                            except Exception as exc:  # noqa: BLE001
                                reward_errors += 1
                                if reward_errors == 1:
                                    record_error(ep["id"], f"reward: {short_error(exc, 600)}")
                            stale = scored - 2 * 64
                            if stale >= 0 and entries[stale]["observation"] is not None:
                                entries[stale] = {"seq": entries[stale]["seq"], "observation": None, "action": None}
                if held is not None and not done:
                    tally.held += 1
                    score(tally, held, (1.0 / held["paid"] - 1.0) if held["side"] == ep["outcome"] else -1.0)
                revealed.append((ep["id"], ep["outcome"]))
        finally:
            shutil.rmtree(state_dir, ignore_errors=True)
        result["sources"].append(
            {
                "id": source_id,
                "episodes": tally.episodes,
                "trades": tally.trades,
                "wins": tally.wins,
                "extraTrades": tally.extra,
                "unscoredTrades": tally.unscored,
                "lateOrders": tally.late,
                "earlyExits": tally.exits,
                "heldToSettlement": tally.held,
                "returnPerDollar": tally.per_dollar(),
                "total": round(tally.total, 6),
                "perEpisode": round(tally.total / tally.episodes, 6) if tally.episodes else None,
            }
        )
        overall.episodes += tally.episodes
        overall.extra += tally.extra
        overall.unscored += tally.unscored
        overall.late += tally.late
        overall.exits += tally.exits
        overall.exit_total += tally.exit_total
        overall.held += tally.held
        overall.stray += tally.stray

    edges = bucket_edges(adapter.episode_seconds, curve["max_elapsed"])
    for elapsed, ret in bucket_trades:
        by_bucket[bucket_index(elapsed, edges)].add(ret)
    result["byElapsedBucket"] = [
        {"bucket": f"{edges[i]:.0f}–{edges[i + 1]:.0f} s", "from": edges[i], "to": edges[i + 1], "trades": b.trades, "wins": b.wins, "returnPerDollar": b.per_dollar()}
        for i, b in enumerate(by_bucket)
        if b.trades
    ]
    result["bySide"] = {s: {"trades": t.trades, "wins": t.wins, "returnPerDollar": t.per_dollar()} for s, t in by_side.items()}
    result["episodes"] = overall.episodes
    result["trades"] = overall.trades
    result["wins"] = overall.wins
    result["winPct"] = round(100.0 * overall.wins / overall.trades, 2) if overall.trades else None
    result["extraTrades"] = overall.extra
    result["unscoredTrades"] = overall.unscored
    result["lateOrders"] = overall.late
    result["earlyExits"] = overall.exits
    result["earlyExitReturn"] = round(overall.exit_total, 6)
    result["heldToSettlement"] = overall.held
    result["strayExits"] = overall.stray
    result["total"] = round(overall.total, 6)
    result["returnPerDollar"] = overall.per_dollar()
    result["returnPerEpisode"] = round(overall.total / overall.episodes, 6) if overall.episodes else None
    result["maxDrawdownPerDollar"] = round(curve["drawdown"], 6)
    result["policyErrors"] = policy_errors
    if reward_fn is not None:
        result["reward"] = {
            "delay": delay,
            "steps": len(reward_totals),
            "total": round(sum(reward_totals), 6),
            "perEpisode": round(sum(reward_totals) / overall.episodes, 6) if overall.episodes else None,
            "errors": reward_errors,
        }
    notes = problems.lines()
    if overall.episodes == 0:
        result["error"] = "no history episode with an outcome in the holdout slice" + (f" ({' · '.join(notes)})" if notes else "")
    elif notes:
        result["notes"] = notes
    # errors are reported, not fatal: a policy that fails on some rows still gets its figures (policyErrors says how many)
    result["ok"] = overall.episodes > 0
    out.emit(result)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
