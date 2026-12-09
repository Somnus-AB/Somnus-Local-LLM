/** Pure geometry for the Somnus HUD rings (SVG user units, ring centred on 0,0; y grows downwards). */

export interface RingTick {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  major: boolean;
}

const round2 = (n: number): number => Math.round(n * 100) / 100 + 0;

/**
 * Tick marks around a ring: `count` radial ticks starting at 12 o'clock, clockwise, beginning at radius `inner`.
 * Every `majorEvery`-th tick (starting with the first) is `majorLength` long, the others `minorLength`.
 */
export function ringTicks(opts: {
  count: number;
  inner: number;
  minorLength: number;
  majorLength: number;
  majorEvery: number;
}): RingTick[] {
  const { count, inner, minorLength, majorLength, majorEvery } = opts;
  const ticks: RingTick[] = [];
  if (!Number.isFinite(count) || count <= 0) return ticks;
  const n = Math.floor(count);
  for (let i = 0; i < n; i++) {
    const major = majorEvery > 0 && i % majorEvery === 0;
    const angle = (i / n) * Math.PI * 2 - Math.PI / 2;
    const outer = inner + (major ? majorLength : minorLength);
    const cos = Math.cos(angle);
    const sin = Math.sin(angle);
    ticks.push({
      x1: round2(cos * inner),
      y1: round2(sin * inner),
      x2: round2(cos * outer),
      y2: round2(sin * outer),
      major,
    });
  }
  return ticks;
}

export interface RingLabelPlacement {
  /** Leader line: ring edge → elbow → end of the horizontal arm (ring units) */
  points: [number, number][];
  /** Anchor point of the label box as a percentage of the square ring box */
  leftPct: number;
  topPct: number;
  /** Which side of the anchor the label box extends to */
  side: 'left' | 'right';
}

/**
 * Evenly spaced HUD label slots around a ring. Slot 0 sits top-left (−135°), then clockwise.
 * Each slot gets a leader line from `radius` diagonally out to `reach`, then a horizontal arm of `arm` units
 * pointing away from the ring; the label box is anchored at the arm's end.
 * `viewBox` is the full width (= height) of the square SVG viewBox in ring units.
 */
export function ringLabelPlacements(
  count: number,
  opts: { radius: number; reach: number; arm: number; viewBox: number },
): RingLabelPlacement[] {
  const out: RingLabelPlacement[] = [];
  if (!Number.isFinite(count) || count <= 0 || !(opts.viewBox > 0)) return out;
  const n = Math.floor(count);
  const step = 360 / n;
  for (let i = 0; i < n; i++) {
    const deg = -135 + i * step;
    const rad = (deg * Math.PI) / 180;
    const cos = Math.cos(rad);
    const sin = Math.sin(rad);
    const side: 'left' | 'right' = cos < -1e-6 ? 'left' : 'right';
    const x1 = round2(cos * opts.radius);
    const y1 = round2(sin * opts.radius);
    const x2 = round2(cos * opts.reach);
    const y2 = round2(sin * opts.reach);
    const x3 = round2(x2 + (side === 'left' ? -opts.arm : opts.arm));
    out.push({
      points: [
        [x1, y1],
        [x2, y2],
        [x3, y2],
      ],
      leftPct: round2(50 + (x3 / opts.viewBox) * 100),
      topPct: round2(50 + (y2 / opts.viewBox) * 100),
      side,
    });
  }
  return out;
}
