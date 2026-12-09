"""Feature helpers for LIVE policies — engine-owned, pure stdlib (Somnus AI DevTool, SPEC-PHASE3.md §21.2).

The run copies this file into `.localclaude/live/lc_features.py` and restores it after every builder session. Policies
import it from the live folder::

    import os, sys
    sys.path.insert(0, os.environ["LOCALCLAUDE_LIVE_DIR"])
    import lc_features as F

Everything here is RELATIVE: fractions of the episode, z-scores and percentile ranks against a window, rates of change
— so a policy never compares a raw signal with a magic constant.

    elapsed_frac(elapsed, episode_seconds)   -> 0.0 … 1.0 (where in the episode we are)
    zscore(values, x)                        -> (x − mean(values)) / std(values)  (0.0 when the std is 0)
    pct_rank(values, x)                      -> share of `values` below x (ties count half), 0.0 … 1.0
    rate_of_change(values, k)                -> relative change of the last value versus k steps earlier
    Rolling(window)                          -> push(x) / mean() / std() / zscore(x=None) / pct_rank(x=None) / slope()
"""

from __future__ import annotations

import math
from collections import deque
from typing import Deque, Iterable, List, Optional, Sequence

__all__ = ["Rolling", "elapsed_frac", "mean", "pct_rank", "rate_of_change", "slope", "std", "zscore"]


def _numbers(values: Iterable[object]) -> List[float]:
    out: List[float] = []
    for v in values:
        if isinstance(v, bool) or v is None:
            continue
        try:
            f = float(v)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            out.append(f)
    return out


def elapsed_frac(elapsed: object, episode_seconds: object) -> float:
    """Where in the episode we are, 0.0 (start) … 1.0 (end). 0.0 when either value is unknown or not positive."""
    try:
        e = float(elapsed)  # type: ignore[arg-type]
        total = float(episode_seconds)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(e) or not math.isfinite(total) or total <= 0:
        return 0.0
    return min(1.0, max(0.0, e / total))


def mean(values: Iterable[object]) -> float:
    nums = _numbers(values)
    return sum(nums) / len(nums) if nums else 0.0


def std(values: Iterable[object]) -> float:
    """Population standard deviation (0.0 for fewer than 2 values)."""
    nums = _numbers(values)
    if len(nums) < 2:
        return 0.0
    m = sum(nums) / len(nums)
    return math.sqrt(sum((v - m) ** 2 for v in nums) / len(nums))


def zscore(values: Iterable[object], x: object) -> float:
    """(x − mean) / std of `values`; 0.0 when the std is 0, the values are empty or x is not a number."""
    nums = _numbers(values)
    xs = _numbers([x])
    if not nums or not xs:
        return 0.0
    m = sum(nums) / len(nums)
    s = math.sqrt(sum((v - m) ** 2 for v in nums) / len(nums)) if len(nums) > 1 else 0.0
    return (xs[0] - m) / s if s > 0 else 0.0


def pct_rank(values: Iterable[object], x: object) -> float:
    """Share of `values` strictly below x plus half of the ties — 0.0 … 1.0 (0.5 for empty values)."""
    nums = _numbers(values)
    xs = _numbers([x])
    if not nums or not xs:
        return 0.5
    below = sum(1 for v in nums if v < xs[0])
    ties = sum(1 for v in nums if v == xs[0])
    return (below + 0.5 * ties) / len(nums)


def rate_of_change(values: Sequence[object], k: int = 1) -> float:
    """Relative change of the last value versus the one k steps earlier: (v[-1] − v[-1−k]) / |v[-1−k]| (the plain
    difference when that earlier value is 0). 0.0 with fewer than k+1 values."""
    nums = _numbers(values)
    k = int(k)
    if k < 1 or len(nums) <= k:
        return 0.0
    now, before = nums[-1], nums[-1 - k]
    return (now - before) / abs(before) if before != 0 else now - before


def slope(values: Sequence[object]) -> float:
    """Least-squares slope per step over the values (0.0 with fewer than 2 values)."""
    nums = _numbers(values)
    n = len(nums)
    if n < 2:
        return 0.0
    xm = (n - 1) / 2.0
    ym = sum(nums) / n
    sxx = sum((i - xm) ** 2 for i in range(n))
    sxy = sum((i - xm) * (y - ym) for i, y in enumerate(nums))
    return sxy / sxx if sxx > 0 else 0.0


class Rolling:
    """A rolling window of the last `window` numbers."""

    def __init__(self, window: int = 60):
        self.window = max(1, int(window))
        self.values: Deque[float] = deque(maxlen=self.window)

    def push(self, x: object) -> "Rolling":
        for v in _numbers([x]):
            self.values.append(v)
        return self

    def __len__(self) -> int:
        return len(self.values)

    @property
    def full(self) -> bool:
        return len(self.values) >= self.window

    @property
    def last(self) -> Optional[float]:
        return self.values[-1] if self.values else None

    def mean(self) -> float:
        return mean(self.values)

    def std(self) -> float:
        return std(self.values)

    def zscore(self, x: object = None) -> float:
        """z-score of x against the window (default: the last pushed value against the earlier ones)."""
        if x is None:
            if len(self.values) < 2:
                return 0.0
            return zscore(list(self.values)[:-1], self.values[-1])
        return zscore(self.values, x)

    def pct_rank(self, x: object = None) -> float:
        if x is None:
            if len(self.values) < 2:
                return 0.5
            return pct_rank(list(self.values)[:-1], self.values[-1])
        return pct_rank(self.values, x)

    def slope(self) -> float:
        return slope(self.values)

    def rate_of_change(self, k: int = 1) -> float:
        return rate_of_change(list(self.values), k)


# ───────────────────────────── regime helpers (§22.3: "how far from a flip, in what weather") ─────────────────────────────
# Candles are rows like Binance klines: [open time, open, high, low, close, volume, close time, quote volume, trades,
# taker buy base volume, ...] — `context.binance_klines_1m` in a LIVE observation (oldest first).


def _candle_floats(candles: Sequence[object], index: int) -> List[float]:
    out: List[float] = []
    for row in candles or []:
        try:
            v = float(row[index])  # type: ignore[index]
        except (TypeError, ValueError, IndexError):
            continue
        if math.isfinite(v):
            out.append(v)
    return out


def sigma_from_candles(candles: Sequence[object], minutes: int = 60) -> float:
    """Volatility of the BTC price PER SECOND (in % of price), from the closes of the last `minutes` candles
    (std of 1-minute log returns ÷ √60). 0.0 when fewer than 6 candles. Use 60 for the hour's weather, 10 for right now."""
    closes = _candle_floats(candles, 4)[-(minutes + 1) :]
    if len(closes) < 7:
        return 0.0
    rets = [100.0 * math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes)) if closes[i - 1] > 0 and closes[i] > 0]
    return std(rets) / math.sqrt(60.0) if len(rets) >= 6 else 0.0


def volume_ratio(candles: Sequence[object], recent: int = 10, base: int = 60) -> float:
    """BTC volume of the last `recent` candles vs the average of the last `base` candles (1.0 = normal, < 0.7 = quiet,
    > 1.5 = busy). 1.0 when there are not enough candles."""
    vols = _candle_floats(candles, 5)
    if len(vols) < max(6, recent):
        return 1.0
    b = vols[-base:]
    r = vols[-recent:]
    base_mean = sum(b) / len(b)
    return (sum(r) / len(r)) / base_mean if base_mean > 0 else 1.0


def taker_buy_share(candles: Sequence[object], minutes: int = 10) -> float:
    """Share of the last `minutes` candles' volume that came from aggressive BUYERS (0.0 … 1.0; 0.5 = balanced)."""
    vols = _candle_floats(candles, 5)[-minutes:]
    buys = _candle_floats(candles, 9)[-minutes:]
    total = sum(vols)
    return (sum(buys) / total) if total > 0 and len(buys) == len(vols) else 0.5


def flip_z(move_pct: object, sigma_per_sec: object, seconds_left: object) -> float:
    """How far the leader is from a flip, in units of the move BTC can plausibly still make: |move| / (σ · √seconds left).
    z ≥ 1.5 → a flip needs an unusual move; z < 1 → a flip is ordinary. 0.0 when inputs are missing."""
    try:
        m, s, t = abs(float(move_pct)), float(sigma_per_sec), max(1.0, float(seconds_left))
    except (TypeError, ValueError):
        return 0.0
    return m / (s * math.sqrt(t)) if s > 0 else 0.0


def hold_probability(z: object) -> float:
    """Probability that the side ahead by z (flip_z) is still ahead at the end, if BTC just wanders: Φ(z). 0.5 at z = 0."""
    try:
        x = float(z)
    except (TypeError, ValueError):
        return 0.5
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def regime(candles: Sequence[object], move_pct: object, seconds_left: object, hour_utc: object = None) -> dict:
    """The round's weather in one dict: sigma_hour, sigma_10m, sigma (the larger of the two), vol_ratio, taker_buy_share,
    z (flip distance with that sigma), p_hold (Φ(z) for the leader), leader ('Up' / 'Down' / None), quiet (vol_ratio < 0.7),
    hour_utc. Everything relative — nothing here is a magic constant."""
    s_h = sigma_from_candles(candles, 60)
    s_10 = sigma_from_candles(candles, 10)
    sigma = max(s_h, s_10)
    try:
        mv = float(move_pct)
    except (TypeError, ValueError):
        mv = 0.0
    z = flip_z(mv, sigma, seconds_left)
    vr = volume_ratio(candles)
    return {
        "sigma_hour": s_h,
        "sigma_10m": s_10,
        "sigma": sigma,
        "vol_ratio": vr,
        "taker_buy_share": taker_buy_share(candles),
        "z": z,
        "p_hold": hold_probability(z),
        "leader": "Up" if mv > 0 else "Down" if mv < 0 else None,
        "quiet": vr < 0.7,
        "hour_utc": hour_utc,
    }
