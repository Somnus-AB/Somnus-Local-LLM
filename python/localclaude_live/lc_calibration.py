"""Calibration helpers for LIVE policies — engine-owned, pure stdlib (Somnus AI DevTool, SPEC-PHASE3.md §21.2).

The run measures `calibration.json` from the history and from its own rounds (the `evidence` harness script) and
copies this module next to it into `.localclaude/live/`; both are restored after every builder session. A policy
imports it from the live folder::

    import os, sys
    sys.path.insert(0, os.environ["LOCALCLAUDE_LIVE_DIR"])
    import lc_calibration as C

    est = C.estimate(elapsed, {"chg_pct": 0.021, "taker_buy_pct": 61}, price_of_side={"Up": 0.64, "Down": 0.37})
    # → {"p": 0.73, "n": 410, "cell": "chg_pct:2|3", "edge": 0.09, "side": "Up", "source": "signal",
    #    "candidates": [{"signal": "chg_pct", "p": 0.73, "n": 410, "cell": "chg_pct:2|3"}]}
    if est["edge"] is not None and est["edge"] >= params["min_edge"]: buy(est["side"], ...)

`estimate(elapsed, signals, price_of_side, side=None, table=None)`:
  - finds the elapsed bucket; then, among the signals the table flags `significant` (sorted by `lift`, strongest
    first), takes the cell (n ≥ minCellN in this bucket) of the STRONGEST one that has a qualifying cell as `p` — the
    win probability of the side that signal points to, converted to the asked side (1 − p for two sides). Weak and
    junk signals never dilute a strong cell: a mean over every signal with n ≥ 30 pulled a 100 % cell down to 0.75
    and inflated edges elsewhere. `side=None` returns the better side of that cell;
  - `candidates` lists every significant signal with a qualifying cell ({signal, p, n, cell}, p for the returned
    side) so a policy can see when the signals disagree; `source` says where p came from: 'signal', 'price' (the
    price calibration of the bucket — how often a side priced like this won — when no signal qualifies) or 'none'
    (0.5 with n 0);
  - `edge` = p − price (None when no price is known); `price_of_side` may be the price of `side` or a dict per side.
`load(path=None)` reads the table (default: LOCALCLAUDE_CALIBRATION_PATH when set — the run points replays at the
train-only table —, else calibration.json next to this file; None when missing).
`edge(p, price)` = p − price. `confidence(n)` = n / (n + 60) — 0 without data, 0.5 at n 60, ~0.83 at n 300.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

__all__ = ["MIN_CELL_N", "bucket_of", "cell_of", "confidence", "edge", "estimate", "load", "signal_cell", "significant_signals"]

MIN_CELL_N = 30
_CACHE: Dict[str, Tuple[float, Optional[Dict[str, Any]]]] = {}


def default_path() -> str:
    configured = os.environ.get("LOCALCLAUDE_CALIBRATION_PATH", "").strip()
    if configured:
        return configured
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json")


def load(path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """The calibration table (re-read when the file changed), or None when it does not exist / is not valid JSON."""
    file = path or default_path()
    try:
        mtime = os.path.getmtime(file)
    except OSError:
        return None
    cached = _CACHE.get(file)
    if cached and cached[0] == mtime:
        return cached[1]
    try:
        with open(file, "r", encoding="utf-8-sig") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        data = None
    table = data if isinstance(data, dict) else None
    _CACHE[file] = (mtime, table)
    return table


def _num(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def bucket_of(elapsed: Any, table: Dict[str, Any]) -> Optional[int]:
    """Index of the elapsed bucket (edges in table["buckets"]); None without usable edges."""
    e = _num(elapsed)
    edges = [x for x in (table.get("buckets") or []) if _num(x) is not None]
    if e is None or len(edges) < 2:
        return None
    last = len(edges) - 2
    if e <= edges[0]:
        return 0
    for i in range(len(edges) - 1):
        if e < edges[i + 1]:
            return i
    return last


def signal_cell(value: Any, spec: Dict[str, Any], sides: List[str]) -> Optional[Tuple[str, int]]:
    """(side the signal points to, |value − center| bin) for one signal, or None when the value is unusable."""
    v = _num(value)
    if v is None or len(sides) < 2:
        return None
    center = _num(spec.get("center")) or 0.0
    delta = v - center
    if delta == 0:
        return None
    side = sides[0] if delta > 0 else sides[1]
    edges = [x for x in (spec.get("edges") or []) if _num(x) is not None]
    magnitude = abs(delta)
    k = 0
    for e in edges[1:]:
        if magnitude >= e:
            k += 1
    return side, k


def cell_of(table: Dict[str, Any], kind: str, name: Optional[str], b: int, k: int) -> Optional[Dict[str, Any]]:
    if kind == "price":
        cells = (table.get("price") or {}).get("cells") or {}
    else:
        cells = ((table.get("signals") or {}).get(name or "") or {}).get("cells") or {}
    cell = cells.get(f"{b}|{k}")
    return cell if isinstance(cell, dict) else None


def edge(p: Any, price: Any) -> Optional[float]:
    """Expected profit per $ of payout bought: p − price (None when either is unknown)."""
    pp, pr = _num(p), _num(price)
    if pp is None or pr is None:
        return None
    return pp - pr


def confidence(n: Any) -> float:
    """0 … 1: how much to trust a cell with n episodes (n / (n + 60))."""
    v = _num(n) or 0.0
    return v / (v + 60.0) if v > 0 else 0.0


def significant_signals(table: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    """(name, spec) of the signals the table flags significant, strongest lift first (ties by name)."""
    specs = table.get("signals") or {}
    out = [(str(name), spec) for name, spec in specs.items() if isinstance(spec, dict) and spec.get("significant") is True]
    out.sort(key=lambda item: (-(_num(item[1].get("lift")) or 0.0), item[0]))
    return out


def _price_for(price_of_side: Any, side: Optional[str]) -> Optional[float]:
    if isinstance(price_of_side, dict):
        return _num(price_of_side.get(side)) if side is not None else None
    return _num(price_of_side)


def _p_for_side(p_pointed: float, pointed: str, side: str, sides: List[str]) -> float:
    if side == pointed:
        return p_pointed
    return 1.0 - p_pointed if len(sides) == 2 else (1.0 - p_pointed) / (len(sides) - 1)


def estimate(
    elapsed: Any,
    signals: Any,
    price_of_side: Any = None,
    side: Optional[str] = None,
    table: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Win probability of `side` (or of the better side) in the current cell — see the module docstring."""
    table = table if table is not None else load()
    sides = [str(s) for s in ((table or {}).get("sides") or [])]
    result: Dict[str, Any] = {"p": 0.5, "n": 0, "cell": "none", "edge": None, "side": side, "source": "none", "candidates": []}
    if not table or len(sides) < 2:
        result["edge"] = edge(result["p"], _price_for(price_of_side, side))
        return result
    b = bucket_of(elapsed, table)
    if b is None:
        result["edge"] = edge(result["p"], _price_for(price_of_side, side))
        return result
    min_n = _num(table.get("minCellN")) or MIN_CELL_N
    asked = side if side in sides else None
    if side is not None and asked is None:
        # an unknown side name: nothing can be estimated for it
        result["edge"] = edge(result["p"], _price_for(price_of_side, side))
        return result
    # the qualifying cells of the significant signals, strongest first
    hits: List[Tuple[str, str, float, float, str]] = []  # (name, pointed side, p for the pointed side, n, label)
    if isinstance(signals, dict):
        for name, spec in significant_signals(table):
            if name not in signals:
                continue
            hit = signal_cell(signals[name], spec, sides)
            if hit is None:
                continue
            pointed, k = hit
            cell = cell_of(table, "signal", name, b, k)
            n = _num((cell or {}).get("n")) or 0.0
            wr = _num((cell or {}).get("winRate"))
            if cell is None or n < min_n or wr is None:
                continue
            hits.append((name, pointed, wr / 100.0, n, f"{name}:{b}|{k}"))
    best_side: Optional[str] = asked
    if hits:
        name, pointed, p_pointed, n, label = hits[0]
        if best_side is None:
            # the better side of the strongest cell
            best_side = pointed if p_pointed >= 0.5 or len(sides) != 2 else sides[1 if pointed == sides[0] else 0]
        result["side"] = best_side
        result["p"] = round(_p_for_side(p_pointed, pointed, best_side, sides), 6)
        result["n"] = int(n)
        result["cell"] = label
        result["source"] = "signal"
        result["candidates"] = [
            {"signal": h[0], "p": round(_p_for_side(h[2], h[1], best_side, sides), 6), "n": int(h[3]), "cell": h[4]} for h in hits
        ]
    else:
        # fallback: the price calibration of this bucket (how often a side priced like this won)
        best: Tuple[float, float, str] = (0.5, 0.0, "none")
        found: Optional[str] = None
        for s in [asked] if asked is not None else sides:
            price = _price_for(price_of_side, s)
            if price is None or not 0 < price < 1:
                continue
            cell = cell_of(table, "price", None, b, min(9, int(price * 10)))
            n = _num((cell or {}).get("n")) or 0
            wr = _num((cell or {}).get("winRate"))
            if cell is None or n < min_n or wr is None:
                continue
            p = wr / 100.0
            if found is None or p > best[0]:
                found, best = s, (p, n, f"price:{b}|{min(9, int(price * 10))}")
        if found is not None:
            best_side = found
            result["p"] = round(best[0], 6)
            result["n"] = int(best[1])
            result["cell"] = best[2]
            result["source"] = "price"
        result["side"] = best_side
    result["edge"] = edge(result["p"], _price_for(price_of_side, best_side))
    if result["edge"] is not None:
        result["edge"] = round(result["edge"], 6)
    return result
