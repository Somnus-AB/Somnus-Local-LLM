// Calibration helpers for LIVE policies — engine-owned, no dependencies (Somnus AI DevTool, SPEC-PHASE3.md §21.2).
// The run measures `calibration.json` from the history and from its own rounds (the `evidence` harness script) and
// copies this module next to it into `.localclaude/live/`; both are restored after every builder session.
//   const C = await import(pathToFileURL(path.join(process.env.LOCALCLAUDE_LIVE_DIR, 'lc_calibration.mjs')).href);
//   const est = C.estimate(elapsed, { chg_pct: 0.021, taker_buy_pct: 61 }, { Up: 0.64, Down: 0.37 });
//   // → { p: 0.73, n: 410, cell: 'chg_pct:2|3', edge: 0.09, side: 'Up', source: 'signal',
//   //     candidates: [{ signal: 'chg_pct', p: 0.73, n: 410, cell: 'chg_pct:2|3' }] }
//   if (est.edge !== null && est.edge >= params.min_edge) buy(est.side, …)
// estimate(elapsed, signals, priceOfSide, side = null, table = null): the elapsed bucket; then, among the signals the
// table flags `significant` (sorted by `lift`, strongest first), the cell (n ≥ minCellN in this bucket) of the
// STRONGEST one that has a qualifying cell gives p — the win probability of the side it points to, converted to the
// asked side (1 − p for two sides). Weak and junk signals never dilute a strong cell (a mean over every signal with
// n ≥ 30 pulled a 100 % cell down to 0.75 and inflated edges elsewhere). side null → the better side of that cell.
// `candidates` lists every significant signal with a qualifying cell ({ signal, p, n, cell }, p for the returned
// side) so a policy can see disagreements; `source` is 'signal', 'price' (the price calibration of the bucket when
// no signal qualifies) or 'none' (0.5 with n 0). edge = p − price.
// load(path?) reads the table (default: LOCALCLAUDE_CALIBRATION_PATH when set — the run points replays at the
// train-only table —, else calibration.json next to this file; null when missing).
// edge(p, price) = p − price. confidence(n) = n / (n + 60).

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const MIN_CELL_N = 30;
const cache = new Map();

export function default_path() {
  const configured = (process.env.LOCALCLAUDE_CALIBRATION_PATH ?? '').trim();
  if (configured) return configured;
  return path.join(path.dirname(fileURLToPath(import.meta.url)), 'calibration.json');
}

export function load(file = null) {
  const target = file || default_path();
  let mtime;
  try {
    mtime = fs.statSync(target).mtimeMs;
  } catch {
    return null;
  }
  const cached = cache.get(target);
  if (cached && cached.mtime === mtime) return cached.table;
  let table = null;
  try {
    const data = JSON.parse(fs.readFileSync(target, 'utf8').replace(/^﻿/, ''));
    table = data && typeof data === 'object' && !Array.isArray(data) ? data : null;
  } catch {
    table = null;
  }
  cache.set(target, { mtime, table });
  return table;
}

function num(value) {
  if (typeof value === 'boolean' || value === null || value === undefined) return null;
  const f = Number(value);
  return Number.isFinite(f) ? f : null;
}

export function bucket_of(elapsed, table) {
  const e = num(elapsed);
  const edges = (table.buckets ?? []).map(num).filter((x) => x !== null);
  if (e === null || edges.length < 2) return null;
  if (e <= edges[0]) return 0;
  for (let i = 0; i < edges.length - 1; i++) if (e < edges[i + 1]) return i;
  return edges.length - 2;
}

/** [side the signal points to, |value − center| bin] for one signal, or null when the value is unusable. */
export function signal_cell(value, spec, sides) {
  const v = num(value);
  if (v === null || !Array.isArray(sides) || sides.length < 2) return null;
  const center = num(spec.center) ?? 0;
  const delta = v - center;
  if (delta === 0) return null;
  const side = delta > 0 ? sides[0] : sides[1];
  const edges = (spec.edges ?? []).map(num).filter((x) => x !== null);
  const magnitude = Math.abs(delta);
  let k = 0;
  for (const e of edges.slice(1)) if (magnitude >= e) k++;
  return [side, k];
}

export function cell_of(table, kind, name, b, k) {
  const cells = kind === 'price' ? (table.price ?? {}).cells ?? {} : ((table.signals ?? {})[name ?? ''] ?? {}).cells ?? {};
  const cell = cells[`${b}|${k}`];
  return cell && typeof cell === 'object' ? cell : null;
}

export function edge(p, price) {
  const pp = num(p);
  const pr = num(price);
  return pp === null || pr === null ? null : pp - pr;
}

export function confidence(n) {
  const v = num(n) ?? 0;
  return v > 0 ? v / (v + 60) : 0;
}

/** [name, spec] of the signals the table flags significant, strongest lift first (ties by name). */
export function significant_signals(table) {
  const specs = table.signals ?? {};
  return Object.entries(specs)
    .filter(([, spec]) => spec && typeof spec === 'object' && spec.significant === true)
    .sort((a, b) => (num(b[1].lift) ?? 0) - (num(a[1].lift) ?? 0) || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
}

function priceFor(priceOfSide, side) {
  if (priceOfSide && typeof priceOfSide === 'object') return side === null || side === undefined ? null : num(priceOfSide[side]);
  return num(priceOfSide);
}

function pForSide(pPointed, pointed, side, sides) {
  if (side === pointed) return pPointed;
  return sides.length === 2 ? 1 - pPointed : (1 - pPointed) / (sides.length - 1);
}

const round6 = (x) => Math.round(x * 1e6) / 1e6;

export function estimate(elapsed, signals, priceOfSide = null, side = null, table = null) {
  const t = table ?? load();
  const sides = ((t ?? {}).sides ?? []).map(String);
  const result = { p: 0.5, n: 0, cell: 'none', edge: null, side, source: 'none', candidates: [] };
  if (!t || sides.length < 2) {
    result.edge = edge(result.p, priceFor(priceOfSide, side));
    return result;
  }
  const b = bucket_of(elapsed, t);
  if (b === null) {
    result.edge = edge(result.p, priceFor(priceOfSide, side));
    return result;
  }
  const minN = num(t.minCellN) ?? MIN_CELL_N;
  const asked = sides.includes(side) ? side : null;
  if (side !== null && side !== undefined && asked === null) {
    // an unknown side name: nothing can be estimated for it
    result.edge = edge(result.p, priceFor(priceOfSide, side));
    return result;
  }
  // the qualifying cells of the significant signals, strongest first: [name, pointed, p for the pointed side, n, label]
  const hits = [];
  if (signals && typeof signals === 'object') {
    for (const [name, spec] of significant_signals(t)) {
      if (!(name in signals)) continue;
      const hit = signal_cell(signals[name], spec, sides);
      if (!hit) continue;
      const [pointed, k] = hit;
      const cell = cell_of(t, 'signal', name, b, k);
      const n = num(cell?.n) ?? 0;
      const wr = num(cell?.winRate);
      if (!cell || n < minN || wr === null) continue;
      hits.push([name, pointed, wr / 100, n, `${name}:${b}|${k}`]);
    }
  }
  let bestSide = asked;
  if (hits.length) {
    const [, pointed, pPointed, n, label] = hits[0];
    if (bestSide === null) bestSide = pPointed >= 0.5 || sides.length !== 2 ? pointed : sides[pointed === sides[0] ? 1 : 0];
    result.side = bestSide;
    result.p = round6(pForSide(pPointed, pointed, bestSide, sides));
    result.n = Math.trunc(n);
    result.cell = label;
    result.source = 'signal';
    result.candidates = hits.map((h) => ({ signal: h[0], p: round6(pForSide(h[2], h[1], bestSide, sides)), n: Math.trunc(h[3]), cell: h[4] }));
  } else {
    // fallback: the price calibration of this bucket (how often a side priced like this won)
    let found = null;
    let best = [0.5, 0, 'none'];
    for (const s of asked !== null ? [asked] : sides) {
      const price = priceFor(priceOfSide, s);
      if (price === null || !(price > 0 && price < 1)) continue;
      const bin = Math.min(9, Math.floor(price * 10));
      const cell = cell_of(t, 'price', null, b, bin);
      const n = num(cell?.n) ?? 0;
      const wr = num(cell?.winRate);
      if (!cell || n < minN || wr === null) continue;
      const p = wr / 100;
      if (found === null || p > best[0]) {
        found = s;
        best = [p, n, `price:${b}|${bin}`];
      }
    }
    if (found !== null) {
      bestSide = found;
      result.p = round6(best[0]);
      result.n = Math.trunc(best[1]);
      result.cell = best[2];
      result.source = 'price';
    }
    result.side = bestSide;
  }
  const e = edge(result.p, priceFor(priceOfSide, bestSide));
  result.edge = e === null ? null : round6(e);
  return result;
}

export const defaultPath = default_path;
export const bucketOf = bucket_of;
export const signalCell = signal_cell;
export const cellOf = cell_of;
export const significantSignals = significant_signals;
