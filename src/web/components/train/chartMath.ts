/** Tiny, dependency-free math for the hand-made SVG charts in the Train section. Pure and unit tested. */

export type ScaleFn = (v: number) => number;

export function linearScale(domain: [number, number], range: [number, number]): ScaleFn {
  const [d0, d1] = domain;
  const [r0, r1] = range;
  const span = d1 - d0;
  if (span === 0 || !Number.isFinite(span)) return () => (r0 + r1) / 2;
  const k = (r1 - r0) / span;
  return (v) => r0 + (v - d0) * k;
}

function niceNum(range: number, round: boolean): number {
  const exponent = Math.floor(Math.log10(range));
  const fraction = range / 10 ** exponent;
  let nice: number;
  if (round) nice = fraction < 1.5 ? 1 : fraction < 3 ? 2 : fraction < 7 ? 5 : 10;
  else nice = fraction <= 1 ? 1 : fraction <= 2 ? 2 : fraction <= 5 ? 5 : 10;
  return nice * 10 ** exponent;
}

function roundToStep(v: number, step: number): number {
  const decimals = Math.max(0, Math.min(15, -Math.floor(Math.log10(step)) + 1));
  return Number(v.toFixed(decimals));
}

export interface NiceDomain {
  min: number;
  max: number;
  step: number;
  ticks: number[];
}

/** Expands [min, max] to round numbers and returns evenly spaced ticks (about `maxTicks`). */
export function niceDomain(min: number, max: number, maxTicks = 5): NiceDomain {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return { min: 0, max: 1, step: 0.25, ticks: [0, 0.25, 0.5, 0.75, 1] };
  let lo = Math.min(min, max);
  let hi = Math.max(min, max);
  if (lo === hi) {
    const pad = Math.abs(lo) * 0.1 || 1;
    lo -= pad;
    hi += pad;
  }
  const range = niceNum(hi - lo, false);
  const step = niceNum(range / Math.max(1, maxTicks - 1), true);
  const niceMin = Math.floor(lo / step) * step;
  const niceMax = Math.ceil(hi / step) * step;
  const ticks: number[] = [];
  for (let i = 0, v = niceMin; v <= niceMax + step * 1e-9 && i < 100; i++, v = niceMin + i * step) {
    ticks.push(roundToStep(v, step));
  }
  return { min: roundToStep(niceMin, step), max: roundToStep(niceMax, step), step, ticks };
}

export function extent(values: Iterable<number | null | undefined>): [number, number] | null {
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of values) {
    if (v === null || v === undefined || !Number.isFinite(v)) continue;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return lo === Infinity ? null : [lo, hi];
}

export interface XY {
  x: number;
  y: number | null;
}

const fmt = (n: number) => String(Math.round(n * 10) / 10);

/** SVG path through the points; null y values break the line into segments. */
export function linePath(points: readonly XY[], sx: ScaleFn, sy: ScaleFn): string {
  let d = '';
  let pen = false;
  for (const p of points) {
    if (p.y === null || !Number.isFinite(p.y) || !Number.isFinite(p.x)) {
      pen = false;
      continue;
    }
    d += `${pen ? 'L' : 'M'}${fmt(sx(p.x))} ${fmt(sy(p.y))}`;
    pen = true;
  }
  return d;
}

/** Step line (horizontal, then vertical) — used for "best so far". */
export function stepPath(points: readonly XY[], sx: ScaleFn, sy: ScaleFn): string {
  let d = '';
  let prevY: number | null = null;
  for (const p of points) {
    if (p.y === null || !Number.isFinite(p.y) || !Number.isFinite(p.x)) continue;
    const x = fmt(sx(p.x));
    const y = fmt(sy(p.y));
    if (prevY === null) d += `M${x} ${y}`;
    else d += `H${x}V${y}`;
    prevY = p.y;
  }
  return d;
}

/** Uniform stride that always keeps the first and last item. */
export function downsample<T>(items: readonly T[], max: number): T[] {
  if (max <= 0) return [];
  if (items.length <= max) return items.slice();
  if (max === 1) return [items[items.length - 1]];
  const out: T[] = [];
  const stride = (items.length - 1) / (max - 1);
  for (let i = 0; i < max; i++) out.push(items[Math.round(i * stride)]);
  return out;
}

/** Exponential moving average; nulls stay null and don't reset the average. */
export function ema(values: readonly (number | null)[], alpha: number): (number | null)[] {
  let prev: number | null = null;
  return values.map((v) => {
    if (v === null || !Number.isFinite(v)) return null;
    prev = prev === null ? v : prev + alpha * (v - prev);
    return prev;
  });
}

/** Index of the value in an ascending array closest to x; -1 for an empty array. */
export function nearestIndex(sortedXs: readonly number[], x: number): number {
  if (sortedXs.length === 0) return -1;
  let lo = 0;
  let hi = sortedXs.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (sortedXs[mid] <= x) lo = mid;
    else hi = mid;
  }
  return Math.abs(sortedXs[lo] - x) <= Math.abs(sortedXs[hi] - x) ? lo : hi;
}

function trimZeros(s: string): string {
  return s.includes('.') ? s.replace(/\.?0+$/, '') : s;
}

/** Compact axis labels: 12000 → "12k", 1500 → "1.5k", 0.00021 → "0.00021", 2.345 → "2.35" */
export function formatTick(v: number): string {
  if (!Number.isFinite(v)) return '';
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a >= 1e6) return `${trimZeros((v / 1e6).toFixed(1))}M`;
  if (a >= 1e4) return `${Math.round(v / 1e3)}k`;
  if (a >= 1000) return `${trimZeros((v / 1e3).toFixed(1))}k`;
  if (a >= 100 || Number.isInteger(v)) return String(Math.round(v));
  if (a >= 1) return trimZeros(v.toFixed(2));
  return trimZeros(v.toPrecision(2));
}
