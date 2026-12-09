import { ringTicks } from './ringGeometry';

export interface MiniRingProps {
  /** Diameter in CSS px (default 14) */
  size?: number;
  /** Rotate the tick ring (default true; disabled for prefers-reduced-motion) */
  spinning?: boolean;
}

const TICKS = ringTicks({ count: 24, inner: 7.6, minorLength: 2.2, majorLength: 3.8, majorEvery: 6 });

/** Small rotating HUD tick ring — the "working" indicator (status line, running rows). Uses `currentColor`. */
export function MiniRing({ size = 14, spinning = true }: MiniRingProps) {
  return (
    <svg
      className="lc-miniring"
      data-spinning={spinning || undefined}
      width={size}
      height={size}
      viewBox="-12 -12 24 24"
      aria-hidden="true"
      focusable="false"
    >
      <g className="lc-miniring-ticks">
        {TICKS.map((t, i) => (
          <line key={i} x1={t.x1} y1={t.y1} x2={t.x2} y2={t.y2} className={t.major ? 'is-major' : undefined} />
        ))}
      </g>
      <circle className="lc-miniring-core" r="4" />
    </svg>
  );
}
