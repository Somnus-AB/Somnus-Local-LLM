"""Measures the EVIDENCE of a LIVE run from old episodes and from its own observations (SPEC-PHASE3.md §21.2).

    python -m localclaude_live.evidence --adapter .localclaude/live/history_adapter.py \
        [--history past=C:/data/history ...] --observations .localclaude/live/observations.jsonl \
        --out-json .localclaude/live/calibration.json --out-md .localclaude/live/evidence.md \
        [--buckets 10] [--max-rows 400000] [--since <epoch ms>]

The ADAPTER (written by the setup builder, or by hand) turns the user's data into one shape::

    SIDES = ["Up", "Down"]        # the choosable actions = the possible outcomes
    EPISODE_SECONDS = 300         # or None when episodes have no fixed length
    def history_episodes(path):   # a history source (folder or file) → iterator of
        yield {"id": "...", "source": "july", "outcome": "Up", "rows": [row, ...]}   # outcome None when unknown
    def live_row(observation):          # one live observation → row, or None when it carries no usable tick
    def live_episode_id(observation):   # the episode the observation belongs to, or None
    def live_outcome(observation):      # (episode_id, outcome) an observation REVEALS for a past episode, or None
    row = {"elapsed": 173.1, "signals": {"chg_pct": 0.021, ...}, "price": {"Up": 0.64, "Down": 0.37}}

Live observations (`{seq, at, observation}` lines, or bare observations) become episodes through `live_episode_id`
+ `live_row`; their outcomes come from `live_outcome` of LATER observations — an episode whose outcome is never
revealed is skipped. `--since` keeps only observations whose `at` is at or after that time (this run's own rows).
The OUTCOME LAG (§21.8) is measured on `{seq, at, observation}` lines: per episode, the seconds from its last
observation to the first observation revealing its outcome (not after a feed gap > 30 s, not above 6 episodes).

What it measures, with ONE row per episode per elapsed bucket (the row nearest the bucket's middle) so every episode
weighs the same:
- per elapsed bucket (EPISODE_SECONDS / buckets; without a length: elapsed deciles learned from the data) and per
  numeric signal: the side the signal points to (value above its center → SIDES[0], below → SIDES[1]; the center is
  0 for signals that take both signs, else the signal's median) → how often that side won, by |value − center| bins
  (quantile edges 0, p20, p40, p60, p80, p95), each cell {n, winRate %, avgPrice, ev};
- the price calibration per bucket: price bin (0–.1 … .9–1) → how often a side priced like that won, its average
  price, n and EV per $1 = winRate / avgPrice − 1;
- the signal ranking: lift = max |winRate − 50| (percentage points) over cells with n ≥ 30 for signals whose best
  |value| bin is at least 2.5 standard errors away from 50 % over its cells; other signals rank by that (small)
  bin-aggregate lift, so a chance cell never counts as evidence;
- ≤ 12 plain findings with numbers and field names, including a note when history and live evidence disagree by
  more than 10 points in a cell with n ≥ 30 on both sides.

Writes calibration.json (read by lc_calibration.py) and evidence.md (≤ 24 KB). With `--out-train <file>` it also
writes a TRAIN-ONLY table from the first `--train-fraction` (default 0.6) of every history source's episodes (in
episode-id order, the same order `history_replay` uses) plus all live episodes — the history replay scores a policy
on the remaining episodes with that table, so it is never judged on rounds its calibration was fitted on. Last stdout
line: {"ok","sources":[{"id","episodes","rows"}],"findings":[...],"signals":[{"name","lift"}],"adapterOk",
"adapterDetail","error","episodeSeconds","sides","trainEpisodes","outcomeLagSeconds":{"p50","p95","max","n"}|null}; with
at least 3 lag measurements a finding says how long outcomes take to be revealed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from localclaude_live.protocol import install_order_guard, load_module, setup_stdio, short_error  # noqa: E402

MIN_CELL_N = 30
PRICE_BINS = 10
MAGNITUDE_QUANTILES = (0.2, 0.4, 0.6, 0.8, 0.95)
MAX_FINDINGS = 12
MAX_MD_BYTES = 24 * 1024
MAX_SIGNALS = 40
LIVE_ID = "live"
NO_EDGE_POINTS = 3.0
DISAGREE_POINTS = 10.0
# §21.8 outcome lag: a reveal after a feed gap longer than this is not measured (the app or the feed was off)
LAG_GAP_SECONDS = 30.0
# ... nor a lag longer than this many episodes (the outcome was only seen after a long pause)
LAG_MAX_EPISODES = 6
# lag measurements needed before the finding (and the engine's reward delay) relies on them
LAG_MIN_ROUNDS = 3


def significant_rate(win_rate: float, n: int) -> bool:
    """A win rate at least 2.5 standard errors away from 50 % (|winRate − 50| ≥ 125 / √n) — chance alone rarely does that."""
    return n >= MIN_CELL_N and abs(win_rate - 50.0) >= 125.0 / math.sqrt(n)

Row = Dict[str, Any]
Episode = Dict[str, Any]


# ───────────────────────────── small helpers ─────────────────────────────


def _num(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _quantile(sorted_values: List[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    pos = (len(sorted_values) - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac


def _fmt(value: Optional[float], digits: int = 3) -> str:
    if value is None:
        return "?"
    if value == 0:
        return "0"
    if abs(value) >= 100:
        return f"{value:.0f}"
    return f"{value:.{digits}g}"


def _pct(value: Optional[float]) -> str:
    return "?" if value is None else f"{value:.0f}"


_NATURAL_RE = re.compile(r"(\d+)")


def natural_key(episode_id: Any) -> Tuple[Any, ...]:
    """Sort key putting episode ids in time order: digit runs compare as numbers ("ep9" < "ep10", slugs with timestamps)."""
    text = "" if episode_id is None else str(episode_id)
    return tuple((0, int(chunk)) if chunk.isdigit() else (1, chunk) for chunk in _NATURAL_RE.split(text) if chunk != "")


def sort_episodes(episodes: List["Episode"]) -> List["Episode"]:
    """The episodes of one source in time order (stable: equal ids keep the adapter's order)."""
    return sorted(episodes, key=lambda ep: natural_key(ep.get("id")))


def train_slice(episodes: List["Episode"], fraction: float) -> List["Episode"]:
    """The first `fraction` of a source's episodes in time order — the part a train-only table is fitted on."""
    ordered = sort_episodes(episodes)
    return ordered[: int(math.floor(len(ordered) * max(0.0, min(1.0, fraction))))]


class Problems:
    """Soft problems and adapter errors, reported in adapterDetail."""

    def __init__(self) -> None:
        self.notes: List[str] = []
        self.errors: Dict[str, Tuple[int, str]] = {}

    def note(self, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)

    def error(self, where: str, exc: BaseException) -> None:
        count, first = self.errors.get(where, (0, ""))
        self.errors[where] = (count + 1, first or f"{type(exc).__name__}: {exc}"[:200])

    def lines(self) -> List[str]:
        out = list(self.notes)
        for where, (count, first) in self.errors.items():
            out.append(f"{where} raised on {count} call{'s' if count != 1 else ''}: {first}")
        return out


# ───────────────────────────── the adapter ─────────────────────────────


class Adapter:
    def __init__(self, module: Any):
        self.module = module
        sides = getattr(module, "SIDES", None)
        if not isinstance(sides, (list, tuple)) or len(sides) < 2 or not all(isinstance(s, str) and s for s in sides):
            raise TypeError("SIDES must be a list of at least two side names (strings)")
        self.sides: List[str] = [str(s) for s in sides]
        self.lower = {s.lower(): s for s in self.sides}
        episode = getattr(module, "EPISODE_SECONDS", None)
        e = _num(episode)
        self.episode_seconds: Optional[float] = e if e is not None and e > 0 else None
        for name in ("history_episodes", "live_row", "live_episode_id", "live_outcome"):
            if not callable(getattr(module, name, None)):
                raise TypeError(f"the adapter must define {name}()")

    def side_of(self, value: Any) -> Optional[str]:
        if isinstance(value, str):
            return self.lower.get(value.strip().lower())
        return None

    def normalize_row(self, raw: Any) -> Optional[Row]:
        if not isinstance(raw, dict):
            return None
        elapsed = _num(raw.get("elapsed"))
        if elapsed is None:
            return None
        signals: Dict[str, float] = {}
        raw_signals = raw.get("signals")
        if isinstance(raw_signals, dict):
            for key, value in raw_signals.items():
                v = _num(value)
                if v is not None and isinstance(key, str) and key:
                    signals[key] = v
                    if len(signals) >= MAX_SIGNALS:
                        break
        price: Dict[str, Optional[float]] = {}
        raw_price = raw.get("price")
        if isinstance(raw_price, dict):
            for key, value in raw_price.items():
                side = self.side_of(key)
                if side is None:
                    continue
                p = _num(value)
                price[side] = p if p is not None and 0 < p <= 1 else None
        return {"elapsed": elapsed, "signals": signals, "price": price}


def _outcome_pair(value: Any, adapter: Adapter) -> Optional[Tuple[Any, str]]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        side = adapter.side_of(value[1])
        if side is not None and value[0] is not None:
            return value[0], side
    if isinstance(value, dict):
        ep = value.get("episode_id", value.get("episode", value.get("id")))
        side = adapter.side_of(value.get("outcome"))
        if side is not None and ep is not None:
            return ep, side
    return None


# ───────────────────────────── reading history and live rows ─────────────────────────────


def read_history(adapter: Adapter, source_id: str, path: str, max_rows: int, rows_so_far: int, problems: Problems) -> Tuple[List[Episode], Dict[str, int]]:
    stats = {"episodes": 0, "rows": 0, "noOutcome": 0, "invalidRows": 0}
    episodes: List[Episode] = []
    total = rows_so_far
    try:
        iterator = adapter.module.history_episodes(path)
        for raw in iterator:
            if not isinstance(raw, dict):
                stats["invalidRows"] += 1
                continue
            outcome = adapter.side_of(raw.get("outcome"))
            raw_rows = raw.get("rows")
            if outcome is None:
                stats["noOutcome"] += 1
                continue
            rows: List[Row] = []
            for r in raw_rows if isinstance(raw_rows, list) else []:
                row = adapter.normalize_row(r)
                if row is None:
                    stats["invalidRows"] += 1
                    continue
                rows.append(row)
            if not rows:
                stats["invalidRows"] += 1
                continue
            rows.sort(key=lambda r: r["elapsed"])
            episodes.append({"id": raw.get("id"), "source": source_id, "outcome": outcome, "rows": rows})
            stats["episodes"] += 1
            stats["rows"] += len(rows)
            total += len(rows)
            if total >= max_rows:
                problems.note(f"{source_id}: stopped after {max_rows} rows (--max-rows)")
                break
    except BaseException as exc:  # noqa: BLE001
        if isinstance(exc, KeyboardInterrupt):
            raise
        problems.error(f"history_episodes({source_id})", exc)
    return episodes, stats


def _observation_lines(path: str, since: Optional[float]) -> Iterable[Tuple[int, Optional[float], Any]]:
    """(seq, at epoch ms or None, observation) per line — bare observations carry no `at`."""
    index = 0
    with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            text = line.strip()
            if not text:
                continue
            try:
                rec = json.loads(text)
            except ValueError:
                continue
            index += 1
            if isinstance(rec, dict) and "observation" in rec and ("seq" in rec or "at" in rec):
                at = _num(rec.get("at"))
                if since is not None and at is not None and at < since:
                    continue
                yield (int(rec["seq"]) if isinstance(rec.get("seq"), int) else index), at, rec["observation"]
            else:
                yield index, None, rec


def read_live(
    adapter: Adapter, path: Optional[str], since: Optional[float], max_rows: int, problems: Problems
) -> Tuple[List[Episode], Dict[str, int], List[float]]:
    """Live episodes with outcomes, counts, and the OUTCOME LAGS (§21.8): seconds from an episode's last observation to
    the first observation revealing its outcome. Measured only on `{seq, at, observation}` lines, never across a feed
    gap of more than LAG_GAP_SECONDS, never above LAG_MAX_EPISODES x EPISODE_SECONDS."""
    stats = {"observations": 0, "rows": 0, "episodes": 0, "revealed": 0, "withOutcome": 0}
    lags: List[float] = []
    if not path or not os.path.isfile(path):
        if path:
            problems.note(f"observations file {path} does not exist")
        return [], stats, lags
    open_episodes: Dict[Any, Episode] = {}
    order: List[Any] = []
    settled: Dict[Any, str] = {}
    last_seen: Dict[Any, float] = {}
    previous_at: Optional[float] = None
    max_lag = LAG_MAX_EPISODES * adapter.episode_seconds if adapter.episode_seconds else None
    for _, at, obs in _observation_lines(path, since):
        stats["observations"] += 1
        after_gap = at is not None and previous_at is not None and (at - previous_at) / 1000.0 > LAG_GAP_SECONDS
        if at is not None:
            previous_at = at
        try:
            revealed = _outcome_pair(adapter.module.live_outcome(obs), adapter)
        except BaseException as exc:  # noqa: BLE001
            if isinstance(exc, KeyboardInterrupt):
                raise
            problems.error("live_outcome", exc)
            revealed = None
        if revealed is not None and revealed[0] not in settled:
            settled[revealed[0]] = revealed[1]
            stats["revealed"] += 1
            seen = last_seen.get(revealed[0])
            if at is not None and seen is not None and not after_gap:
                lag = (at - seen) / 1000.0
                if lag >= 0 and (max_lag is None or lag <= max_lag):
                    lags.append(lag)
        try:
            episode_id = adapter.module.live_episode_id(obs)
            raw_row = adapter.module.live_row(obs)
        except BaseException as exc:  # noqa: BLE001
            if isinstance(exc, KeyboardInterrupt):
                raise
            problems.error("live_row / live_episode_id", exc)
            continue
        if episode_id is not None and at is not None:
            last_seen[episode_id] = at
        if episode_id is None or raw_row is None or episode_id in settled:
            continue
        row = adapter.normalize_row(raw_row)
        if row is None:
            continue
        ep = open_episodes.get(episode_id)
        if ep is None:
            ep = {"id": episode_id, "source": LIVE_ID, "outcome": None, "rows": []}
            open_episodes[episode_id] = ep
            order.append(episode_id)
        ep["rows"].append(row)
        stats["rows"] += 1
        if stats["rows"] >= max_rows:
            problems.note(f"{LIVE_ID}: stopped after {max_rows} rows (--max-rows)")
            break
    stats["episodes"] = len(order)
    episodes: List[Episode] = []
    for episode_id in order:
        ep = open_episodes[episode_id]
        outcome = settled.get(episode_id)
        if outcome is None:
            continue
        ep["outcome"] = outcome
        ep["rows"].sort(key=lambda r: r["elapsed"])
        episodes.append(ep)
    stats["withOutcome"] = len(episodes)
    return episodes, stats, lags


def _tenth(value: float) -> float:
    return math.floor(value * 10 + 0.5) / 10


def outcome_lag_summary(lags: List[float]) -> Optional[Dict[str, Any]]:
    """{p50, p95, max, n} of the measured outcome lags in seconds (one decimal), or None without measurements."""
    if not lags:
        return None
    ordered = sorted(lags)
    return {"p50": _tenth(_quantile(ordered, 0.5)), "p95": _tenth(_quantile(ordered, 0.95)), "max": _tenth(ordered[-1]), "n": len(ordered)}


def outcome_lag_finding(lags: List[float]) -> Optional[str]:
    """The plain finding about the outcome lag (at least LAG_MIN_ROUNDS measurements), else None."""
    if len(lags) < LAG_MIN_ROUNDS:
        return None
    ordered = sorted(lags)
    lo = int(math.floor(ordered[0] + 0.5))
    hi = int(math.floor(ordered[-1] + 0.5))
    mid = int(math.floor(_quantile(ordered, 0.5) + 0.5))
    span = f"{lo}–{hi} s" if lo != hi else f"{hi} s"
    return f"Outcomes are revealed {span} after an episode's last observation (median {mid} s, n = {len(ordered)}) — rewards must wait that long."


# ───────────────────────────── measuring ─────────────────────────────


def bucket_edges(adapter: Adapter, episodes: List[Episode], buckets: int) -> List[float]:
    if adapter.episode_seconds:
        width = adapter.episode_seconds / buckets
        return [round(i * width, 6) for i in range(buckets + 1)]
    elapsed = sorted(r["elapsed"] for ep in episodes for r in ep["rows"])
    if not elapsed:
        return [float(i) for i in range(buckets + 1)]
    edges = [_quantile(elapsed, i / buckets) for i in range(buckets + 1)]
    # strictly increasing edges (duplicate quantiles collapse into one bucket)
    for i in range(1, len(edges)):
        if edges[i] <= edges[i - 1]:
            edges[i] = edges[i - 1] + 1e-9
    return edges


def bucket_index(elapsed: float, edges: List[float]) -> int:
    last = len(edges) - 2
    if elapsed <= edges[0]:
        return 0
    for i in range(len(edges) - 1):
        if elapsed < edges[i + 1]:
            return i
    return last


def representative_rows(episodes: List[Episode], edges: List[float]) -> List[Tuple[Episode, int, Row]]:
    """(episode, bucket, row) — one row per episode and bucket: the one nearest the bucket's middle."""
    out: List[Tuple[Episode, int, Row]] = []
    for ep in episodes:
        best: Dict[int, Tuple[float, Row]] = {}
        for row in ep["rows"]:
            b = bucket_index(row["elapsed"], edges)
            mid = (edges[b] + edges[b + 1]) / 2.0
            dist = abs(row["elapsed"] - mid)
            current = best.get(b)
            if current is None or dist < current[0]:
                best[b] = (dist, row)
        for b in sorted(best):
            out.append((ep, b, best[b][1]))
    return out


class Cell:
    __slots__ = ("n", "wins", "priced", "sum_price")

    def __init__(self) -> None:
        self.n = 0
        self.wins = 0
        self.priced = 0
        self.sum_price = 0.0

    def add(self, won: bool, price: Optional[float]) -> None:
        self.n += 1
        if won:
            self.wins += 1
        if price is not None:
            self.priced += 1
            self.sum_price += price

    @property
    def win_rate(self) -> float:
        return 100.0 * self.wins / self.n if self.n else 0.0

    @property
    def avg_price(self) -> Optional[float]:
        return self.sum_price / self.priced if self.priced else None

    @property
    def ev(self) -> Optional[float]:
        avg = self.avg_price
        if avg is None or avg <= 0:
            return None
        return (self.wins / self.n) / avg - 1.0 if self.n else None

    def to_json(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"n": self.n, "winRate": round(self.win_rate, 2)}
        avg = self.avg_price
        if avg is not None:
            out["avgPrice"] = round(avg, 4)
            out["ev"] = round(self.ev or 0.0, 4)
        return out


class SignalSpec:
    def __init__(self, name: str, values: List[float]):
        self.name = name
        self.values = values
        negatives = sum(1 for v in values if v < 0)
        positives = sum(1 for v in values if v > 0)
        share_neg = negatives / len(values) if values else 0.0
        share_pos = positives / len(values) if values else 0.0
        self.signed = share_neg >= 0.05 and share_pos >= 0.05
        sorted_values = sorted(values)
        self.center = 0.0 if self.signed else _quantile(sorted_values, 0.5)
        magnitudes = sorted(abs(v - self.center) for v in values)
        self.edges = [0.0] + [_quantile(magnitudes, q) for q in MAGNITUDE_QUANTILES]
        self.cells: Dict[Tuple[int, int], Cell] = {}
        self.group_cells: Dict[str, Dict[Tuple[int, int], Cell]] = {"history": {}, LIVE_ID: {}}
        self.lift = 0.0
        self.best_cell: Optional[Tuple[int, int]] = None
        self.significant = False
        self.best_bin: Optional[int] = None

    def bin_of(self, value: float) -> Tuple[Optional[str], int]:
        delta = value - self.center
        magnitude = abs(delta)
        k = sum(1 for e in self.edges[1:] if magnitude >= e)
        return (None if delta == 0 else ("+" if delta > 0 else "-")), k

    def bin_label(self, k: int) -> str:
        if k >= len(self.edges) - 1:
            return f"≥ {_fmt(self.edges[-1])}"
        return f"{_fmt(self.edges[k])}–{_fmt(self.edges[k + 1])}"

    def rank(self) -> None:
        self.lift = 0.0
        self.best_cell = None
        self.significant = False
        self.best_bin = None
        for key, cell in self.cells.items():
            if cell.n < MIN_CELL_N:
                continue
            lift = abs(cell.win_rate - 50.0)
            if lift > self.lift or (lift == self.lift and self.best_cell is None):
                self.lift = lift
                self.best_cell = key
        self.lift = round(self.lift, 2)
        # significance is judged per |value| bin over all its buckets with n ≥ 30 (one cell alone is too easy to pass by chance)
        best_lift = 0.0
        aggregate_lift = 0.0
        best_ev_bin: Optional[int] = None
        best_ev = 0.0
        for k in range(len(self.edges)):
            cells = [c for (b, kk), c in self.cells.items() if kk == k and c.n >= MIN_CELL_N]
            n = sum(c.n for c in cells)
            if not n:
                continue
            rate = 100.0 * sum(c.wins for c in cells) / n
            aggregate_lift = max(aggregate_lift, abs(rate - 50.0))
            if significant_rate(rate, n) and abs(rate - 50.0) > best_lift:
                best_lift = abs(rate - 50.0)
                self.best_bin = k
                self.significant = True
            # the bin that PAYS best (n-weighted EV of buying the signal's side at its price) — a 99 % cell priced 0.99
            # earns nothing; the finding should point at the cell with the return
            if significant_rate(rate, n) and rate >= 50.0:
                priced = [c for c in cells if c.ev is not None]
                n_p = sum(c.n for c in priced)
                if n_p:
                    ev_k = sum((c.ev or 0.0) * c.n for c in priced) / n_p
                    if ev_k > best_ev:
                        best_ev = ev_k
                        best_ev_bin = k
        if best_ev_bin is not None and best_ev >= 0.02:
            self.best_bin = best_ev_bin
        # a signal whose evidence does not survive the check is ranked by its (small) bin-aggregate lift, so one chance
        # cell among sixty never makes it "a signal with evidence"
        if not self.significant:
            self.lift = round(aggregate_lift, 2)


class Measurement:
    def __init__(self, adapter: Adapter, episodes: List[Episode], buckets: int):
        self.adapter = adapter
        self.episodes = episodes
        self.buckets = buckets
        self.edges = bucket_edges(adapter, episodes, buckets)
        self.rows = representative_rows(episodes, self.edges)
        self.signals: Dict[str, SignalSpec] = {}
        self.price_cells: Dict[Tuple[int, int], Cell] = {}
        self.sources: Dict[str, int] = {}
        self.base_wins = {s: 0 for s in adapter.sides}
        for ep in episodes:
            self.sources[ep["source"]] = self.sources.get(ep["source"], 0) + 1
            self.base_wins[ep["outcome"]] = self.base_wins.get(ep["outcome"], 0) + 1
        self._measure()

    def bucket_label(self, b: int) -> str:
        lo, hi = self.edges[b], self.edges[b + 1]
        if self.adapter.episode_seconds:
            return f"{lo:.0f}–{hi:.0f} s"
        return f"elapsed {_fmt(lo)}–{_fmt(hi)}"

    def bucket_start(self, b: int) -> str:
        return f"{self.edges[b]:.0f} s" if self.adapter.episode_seconds else f"elapsed {_fmt(self.edges[b])}"

    def _measure(self) -> None:
        values: Dict[str, List[float]] = {}
        for _, _, row in self.rows:
            for name, v in row["signals"].items():
                values.setdefault(name, []).append(v)
        for name, vals in values.items():
            if len(self.signals) >= MAX_SIGNALS:
                break
            self.signals[name] = SignalSpec(name, vals)
        sides = self.adapter.sides
        for ep, b, row in self.rows:
            outcome = ep["outcome"]
            group = LIVE_ID if ep["source"] == LIVE_ID else "history"
            for side in sides:
                price = row["price"].get(side)
                if price is None:
                    continue
                p = min(PRICE_BINS - 1, int(price * PRICE_BINS))
                self.price_cells.setdefault((b, p), Cell()).add(outcome == side, price)
            for name, v in row["signals"].items():
                spec = self.signals.get(name)
                if spec is None:
                    continue
                sign, k = spec.bin_of(v)
                if sign is None:
                    continue
                pointed = sides[0] if sign == "+" else sides[1]
                won = outcome == pointed
                price = row["price"].get(pointed)
                spec.cells.setdefault((b, k), Cell()).add(won, price)
                spec.group_cells[group].setdefault((b, k), Cell()).add(won, price)
        for spec in self.signals.values():
            spec.rank()

    def ranked(self) -> List[SignalSpec]:
        return sorted(self.signals.values(), key=lambda s: (-s.lift, s.name))

    # ───── findings ─────

    def findings(self) -> List[str]:
        out: List[str] = []
        sides = self.adapter.sides
        total = len(self.episodes)
        if not total:
            return ["No episode with a known outcome was found — nothing could be measured yet."]
        share = 100.0 * self.base_wins.get(sides[0], 0) / total
        src = ", ".join(f"{k} {v}" for k, v in sorted(self.sources.items(), key=lambda kv: -kv[1]))
        out.append(f"{sides[0]} won {share:.0f} % of the {total} episodes with a known outcome ({src}).")
        if total < MIN_CELL_N:
            out.append(f"Only {total} episodes have outcomes — cells need {MIN_CELL_N}, so no signal can be trusted yet; the tables fill in as episodes settle.")
        ranked = self.ranked()
        for spec in [s for s in ranked if s.significant and s.lift >= NO_EDGE_POINTS][:3]:
            sentence = self._signal_finding(spec)
            if sentence:
                out.append(sentence)
        out.extend(self._price_findings())
        out.extend(self._disagreements())
        flat = [s.name for s in ranked if s.cells and not s.significant and any(c.n >= MIN_CELL_N for c in s.cells.values())]
        if flat:
            out.append(f"{', '.join(flat[:6])}{' and others' if len(flat) > 6 else ''} show no edge: no |value| bin moves the win rate further from 50 % than chance would (2.5 standard errors over its cells with n ≥ {MIN_CELL_N}).")
        thin = [s.name for s in ranked if s.cells and not any(c.n >= MIN_CELL_N for c in s.cells.values())]
        if thin and total >= MIN_CELL_N:
            out.append(f"Too few episodes per cell yet for {', '.join(thin[:6])}{' and others' if len(thin) > 6 else ''} (no cell reaches n {MIN_CELL_N}).")
        return [f[:300] for f in out[:MAX_FINDINGS]]

    def _signal_finding(self, spec: SignalSpec) -> Optional[str]:
        sides = self.adapter.sides
        # the bin where the signal's side wins most (n-weighted over buckets with n ≥ 30)
        best_k = spec.best_bin
        if best_k is None:
            return None
        best_cells = [(b, c) for (b, k), c in spec.cells.items() if k == best_k and c.n >= MIN_CELL_N]
        n_all = sum(c.n for _, c in best_cells)
        rate = 100.0 * sum(c.wins for _, c in best_cells) / n_all if n_all else 50.0
        favours_signal = rate >= 50.0
        picked = [(b, c) for b, c in sorted(best_cells) if (c.win_rate >= 50.0) == favours_signal]
        if not picked:
            return None
        rates = [c.win_rate if favours_signal else 100.0 - c.win_rate for _, c in picked]
        ns = [c.n for _, c in picked]
        prices = [c.avg_price for _, c in picked if c.avg_price is not None]
        evs = [c.ev for _, c in picked if c.ev is not None]
        who = f"the {spec.name} side" if favours_signal else f"the side AGAINST {spec.name}"
        when = f"From {self.bucket_start(picked[0][0])} on" if len(picked) > 1 else f"At {self.bucket_label(picked[0][0])}"
        where = f"|{spec.name}| is {spec.bin_label(best_k)}" if spec.signed else f"{spec.name} is {spec.bin_label(best_k)} away from its median {_fmt(spec.center)}"
        def rng(vals, f):
            lo, hi = f(min(vals)), f(max(vals))
            return lo if lo == hi else f"{lo}–{hi}"

        text = f"{when}, when {where} {who} wins {rng(rates, _pct)} %"
        if favours_signal and prices:
            text += f" but is priced {rng(prices, lambda p: f'{p:.2f}')}"
            if evs:
                lo, hi = min(evs), max(evs)
                text += f" → EV {lo:+.2f}" + (f"…{hi:+.2f}" if hi != lo else "") + " per $"
        text += f" (n {rng(ns, str)}; {sides[0]} when {spec.name} is above {_fmt(spec.center)}, {sides[1]} below)."
        return text

    def _price_group(self, buckets: Iterable[int], leader: bool) -> Tuple[Cell, Optional[int]]:
        agg = Cell()
        first: Optional[int] = None
        for (b, p), cell in self.price_cells.items():
            if b not in buckets:
                continue
            if (p >= PRICE_BINS // 2) != leader:
                continue
            agg.n += cell.n
            agg.wins += cell.wins
            agg.priced += cell.priced
            agg.sum_price += cell.sum_price
            first = b if first is None or b < first else first
        return agg, first

    def _price_findings(self) -> List[str]:
        out: List[str] = []
        n_b = len(self.edges) - 1
        late = set(range(max(0, n_b - max(1, n_b // 3)), n_b))
        early = set(range(0, max(1, n_b // 3)))
        for label, buckets in (("after", late), ("before", early)):
            agg, first = self._price_group(buckets, leader=True)
            if agg.n < MIN_CELL_N or agg.ev is None or first is None:
                continue
            at = self.bucket_start(first) if label == "after" else self.bucket_start(max(buckets) + 1) if max(buckets) + 1 < n_b else self.bucket_label(max(buckets))
            ev = agg.ev
            verdict = "the market is calibrated" if abs(ev) < 0.03 else ("the leader is underpriced" if ev > 0 else "the leader is overpriced")
            out.append(f"Buying the price leader {label} {at} has EV {ev:+.2f} per $ (wins {agg.win_rate:.0f} % at an average price of {agg.avg_price:.2f}, n {agg.n}) — {verdict}.")
        agg, first = self._price_group(late, leader=False)
        if agg.n >= MIN_CELL_N and agg.ev is not None and first is not None:
            out.append(f"Buying the cheaper side after {self.bucket_start(first)} has EV {agg.ev:+.2f} per $ (wins {agg.win_rate:.0f} % at {agg.avg_price:.2f}, n {agg.n}).")
        return out[:3]

    def _disagreements(self) -> List[str]:
        out: List[str] = []
        for spec in self.ranked():
            for key, h in spec.group_cells["history"].items():
                l = spec.group_cells[LIVE_ID].get(key)
                if l is None or h.n < MIN_CELL_N or l.n < MIN_CELL_N:
                    continue
                if abs(h.win_rate - l.win_rate) > DISAGREE_POINTS:
                    b, k = key
                    out.append(
                        f"History and live disagree on {spec.name} at {self.bucket_label(b)}, bin {spec.bin_label(k)}: the {spec.name} side wins {h.win_rate:.0f} % in the history but {l.win_rate:.0f} % live (n {h.n} / {l.n}).",
                    )
                    if len(out) >= 2:
                        return out
        return out

    # ───── outputs ─────

    def calibration(self, sources: List[Dict[str, Any]], extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        signals: Dict[str, Any] = {}
        for spec in self.ranked():
            signals[spec.name] = {
                "edges": [round(e, 6) for e in spec.edges],
                "center": round(spec.center, 6),
                "signed": spec.signed,
                "lift": spec.lift,
                "significant": spec.significant,
                "cells": {f"{b}|{k}": cell.to_json() for (b, k), cell in sorted(spec.cells.items())},
            }
        return {
            "episodeSeconds": self.adapter.episode_seconds,
            "buckets": [round(e, 6) for e in self.edges],
            "sides": list(self.adapter.sides),
            "minCellN": MIN_CELL_N,
            "signals": signals,
            "price": {"cells": {f"{b}|{p}": cell.to_json() for (b, p), cell in sorted(self.price_cells.items())}},
            "generatedAt": int(time.time() * 1000),
            "sources": sources,
            "episodes": len(self.episodes),
            **(extra or {}),
        }

    def markdown(self, sources: List[Dict[str, Any]], findings: List[str], detail: str) -> str:
        sides = self.adapter.sides
        parts: List[str] = []
        parts.append("# Evidence measured by the run\n")
        parts.append(
            f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')}. Sources: "
            + (", ".join(f"{s['id']} {s['episodes']} episodes / {s['rows']} rows" for s in sources) or "none")
            + f". Sides: {' / '.join(sides)}. "
            + (f"Episode length {self.adapter.episode_seconds:g} s in {self.buckets} buckets." if self.adapter.episode_seconds else f"No fixed episode length — {self.buckets} elapsed deciles.")
            + (f" Adapter: {detail}" if detail else "")
            + "\n",
        )
        parts.append("## Findings\n" + "\n".join(f"{i + 1}. {f}" for i, f in enumerate(findings)) + "\n")
        ranked = self.ranked()
        parts.append(
            "## Signals ranked (lift = max |win rate − 50| over cells with n ≥ 30)\n| signal | lift (pp) | center | best cell | cells with n ≥ 30 |\n|---|---|---|---|---|\n"
            + "\n".join(
                f"| {s.name} | {s.lift:.1f} | {_fmt(s.center)}{' (signed)' if s.signed else ' (median)'} | "
                + (f"{self.bucket_label(s.best_cell[0])}, {s.bin_label(s.best_cell[1])}" if s.best_cell else "—")
                + f" | {sum(1 for c in s.cells.values() if c.n >= MIN_CELL_N)} |"
                for s in ranked
            )
            + "\n",
        )
        header = "| bucket | " + " | ".join(f"{p / PRICE_BINS:.1f}–{(p + 1) / PRICE_BINS:.1f}" for p in range(PRICE_BINS)) + " |"
        sep = "|---|" + "---|" * PRICE_BINS
        rows = []
        for b in range(len(self.edges) - 1):
            cells = []
            for p in range(PRICE_BINS):
                c = self.price_cells.get((b, p))
                cells.append(f"{c.win_rate:.0f} % ({c.n}{f', EV {c.ev:+.2f}' if c.ev is not None else ''})" if c else "—")
            rows.append(f"| {self.bucket_label(b)} | " + " | ".join(cells) + " |")
        parts.append("## Price calibration — how often a side priced like this won (n, EV per $)\n" + "\n".join([header, sep, *rows]) + "\n")
        text = "\n".join(parts)
        for spec in ranked:
            header = "| bucket | " + " | ".join(spec.bin_label(k) for k in range(len(spec.edges))) + " |"
            sep = "|---|" + "---|" * len(spec.edges)
            rows = []
            for b in range(len(self.edges) - 1):
                cells = []
                for k in range(len(spec.edges)):
                    c = spec.cells.get((b, k))
                    cells.append(f"{c.win_rate:.0f} % ({c.n}{f', EV {c.ev:+.2f}' if c.ev is not None else ''})" if c else "—")
                rows.append(f"| {self.bucket_label(b)} | " + " | ".join(cells) + " |")
            where = f"|{spec.name}|" if spec.signed else f"|{spec.name} − {_fmt(spec.center)}|"
            table = f"\n## {spec.name} — win rate of the side it points to ({sides[0]} above {_fmt(spec.center)}, {sides[1]} below) by bucket × {where} bin\n" + "\n".join([header, sep, *rows]) + "\n"
            if len((text + table).encode("utf-8")) > MAX_MD_BYTES - 200:
                text += f"\n(Tables of {', '.join(s.name for s in ranked[ranked.index(spec):])} omitted to stay under 24 KB — see calibration.json.)\n"
                break
            text += table
        return text


# ───────────────────────────── main ─────────────────────────────


def parse_history(items: List[str], problems: Problems) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for item in items or []:
        if "=" not in item:
            problems.note(f"--history {item!r} is not id=path")
            continue
        source_id, path = item.split("=", 1)
        source_id = source_id.strip() or f"history{len(out) + 1}"
        out.append((source_id, path.strip()))
    return out


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Measure the evidence of a LIVE run from history and live observations")
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--history", action="append", default=[], help="id=path (repeatable)")
    parser.add_argument("--observations", default=None)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-md", required=True)
    parser.add_argument("--buckets", type=int, default=10)
    parser.add_argument("--max-rows", type=int, default=400_000)
    parser.add_argument("--since", type=float, default=None, help="keep live observations with at ≥ this epoch ms")
    parser.add_argument("--out-train", default=None, help="also write a table fitted on the first --train-fraction of each history source")
    parser.add_argument("--train-fraction", type=float, default=0.6)
    args = parser.parse_args(argv)
    out = setup_stdio()
    os.environ["LOCALCLAUDE_ACTION_MODE"] = "shadow"
    install_order_guard()
    buckets = max(2, min(50, int(args.buckets or 10)))
    max_rows = max(1000, int(args.max_rows or 400_000))
    problems = Problems()
    result: Dict[str, Any] = {
        "ok": False,
        "sources": [],
        "findings": [],
        "signals": [],
        "adapterOk": False,
        "adapterDetail": "",
        "error": None,
        "episodeSeconds": None,
        "sides": [],
        "trainEpisodes": None,
        "outcomeLagSeconds": None,
    }
    try:
        adapter = Adapter(load_module(args.adapter, "localclaude_history_adapter"))
    except BaseException as exc:  # noqa: BLE001
        if isinstance(exc, KeyboardInterrupt):
            raise
        result["error"] = f"The history adapter failed to load: {short_error(exc)}"
        result["adapterDetail"] = result["error"]
        out.emit(result)
        return 1
    result["episodeSeconds"] = adapter.episode_seconds
    result["sides"] = list(adapter.sides)

    episodes: List[Episode] = []
    sources: List[Dict[str, Any]] = []
    details: List[str] = []
    history = parse_history(args.history, problems)
    existing_history = 0
    history_episodes = 0
    history_rows = 0
    total_rows = 0
    by_source: Dict[str, List[Episode]] = {}
    for source_id, path in history:
        if not os.path.exists(path):
            problems.note(f"{source_id}: path {path} does not exist")
            sources.append({"id": source_id, "episodes": 0, "rows": 0})
            continue
        existing_history += 1
        eps, stats = read_history(adapter, source_id, path, max_rows, total_rows, problems)
        by_source[source_id] = eps
        episodes.extend(eps)
        total_rows += stats["rows"]
        history_episodes += stats["episodes"]
        history_rows += stats["rows"]
        sources.append({"id": source_id, "episodes": stats["episodes"], "rows": stats["rows"]})
        extra = []
        if stats["noOutcome"]:
            extra.append(f"{stats['noOutcome']} without outcome skipped")
        if stats["invalidRows"]:
            extra.append(f"{stats['invalidRows']} invalid rows / episodes skipped")
        details.append(f"{source_id}: {stats['episodes']} episodes with outcomes, {stats['rows']} rows{(' (' + ', '.join(extra) + ')') if extra else ''}")
    live_eps, live_stats, live_lags = read_live(adapter, args.observations, args.since, max_rows, problems)
    result["outcomeLagSeconds"] = outcome_lag_summary(live_lags)
    if args.observations:
        episodes.extend(live_eps)
        sources.append({"id": LIVE_ID, "episodes": live_stats["withOutcome"], "rows": live_stats["rows"]})
        details.append(
            f"{LIVE_ID}: {live_stats['rows']} rows in {live_stats['episodes']} episodes from {live_stats['observations']} observations, "
            f"{live_stats['revealed']} outcomes revealed, {live_stats['withOutcome']} episodes measured",
        )
    history_ok = not history or existing_history == 0 or (history_episodes > 0 and history_rows > 0)
    live_ok = not args.observations or live_stats["observations"] == 0 or live_stats["rows"] > 0
    if history and existing_history and not (history_episodes > 0 and history_rows > 0):
        problems.note("the history sources produced no episode with rows and an outcome")
    if args.observations and live_stats["observations"] > 0 and live_stats["rows"] == 0:
        problems.note("live_row() / live_episode_id() produced no row from the live observations")
    result["adapterOk"] = bool(history_ok and live_ok and (history_episodes > 0 or live_stats["rows"] > 0))
    result["adapterDetail"] = " · ".join(details + problems.lines())[:1500]
    result["sources"] = sources

    try:
        m = Measurement(adapter, episodes, buckets)
        findings = m.findings()
        lag_finding = outcome_lag_finding(live_lags)
        if lag_finding:
            findings = findings[: MAX_FINDINGS - 1] + [lag_finding]
        result["findings"] = findings
        result["signals"] = [{"name": s.name, "lift": s.lift} for s in m.ranked()]
        outputs = [(args.out_json, json.dumps(m.calibration(sources), ensure_ascii=False, indent=1)), (args.out_md, m.markdown(sources, findings, result["adapterDetail"]))]
        if args.out_train:
            # the train-only table: the first --train-fraction of every history source (time order) + all live episodes
            fraction = max(0.0, min(1.0, float(args.train_fraction if args.train_fraction is not None else 0.6)))
            train_episodes: List[Episode] = []
            train_sources: List[Dict[str, Any]] = []
            holdout: Dict[str, Dict[str, int]] = {}
            for source_id, eps in by_source.items():
                part = train_slice(eps, fraction)
                train_episodes.extend(part)
                train_sources.append({"id": source_id, "episodes": len(part), "rows": sum(len(ep["rows"]) for ep in part)})
                holdout[source_id] = {"from": len(part), "total": len(eps)}
            train_episodes.extend(live_eps)
            if args.observations:
                train_sources.append({"id": LIVE_ID, "episodes": len(live_eps), "rows": sum(len(ep["rows"]) for ep in live_eps)})
            train = Measurement(adapter, train_episodes, buckets)
            outputs.append((args.out_train, json.dumps(train.calibration(train_sources, {"trainFraction": fraction, "holdout": holdout}), ensure_ascii=False, indent=1)))
            result["trainEpisodes"] = len(train_episodes)
        if not result["adapterOk"] and os.path.isfile(args.out_json):
            # a broken adapter must not wipe the calibration the policy reads — the earlier tables stay
            result["adapterDetail"] = (result["adapterDetail"] + " · kept the previous calibration.json")[:1500]
            outputs = []
        for file, text in outputs:
            folder = os.path.dirname(os.path.abspath(file))
            os.makedirs(folder, exist_ok=True)
            tmp = f"{file}.tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(text)
            os.replace(tmp, file)
        result["ok"] = True
    except BaseException as exc:  # noqa: BLE001
        if isinstance(exc, KeyboardInterrupt):
            raise
        result["error"] = f"Measuring the evidence failed: {short_error(exc)}"
    out.emit(result)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
