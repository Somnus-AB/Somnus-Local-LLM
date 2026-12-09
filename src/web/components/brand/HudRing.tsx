import { useId, useMemo, type CSSProperties } from 'react';
import { clsx } from 'clsx';
import { ringLabelPlacements, ringTicks } from './ringGeometry';

export interface HudRingLabel {
  id: string;
  label: string;
  active?: boolean;
  /** When set the label renders as a button */
  onClick?: () => void;
}

export interface HudRingProps {
  /** Maximum diameter in CSS px (the ring also shrinks to its container; default 440) */
  size?: number;
  /** HUD label boxes around the ring (top-left first, clockwise) */
  labels?: HudRingLabel[];
  /** Slowly rotate the tick ring (90 s per revolution; disabled for prefers-reduced-motion). Default true. */
  spinning?: boolean;
}

const VIEW = 500;
const OUTER_R = 170;
const INNER_R = 104;
const TICKS = ringTicks({ count: 120, inner: 180, minorLength: 6, majorLength: 13, majorEvery: 10 });

/**
 * The Somnus hero mark: a glowing outer ring with 120 tick marks, an inner ring and a black core
 * (SPEC-PHASE3.md §2). Colors come from the `--ring-*` tokens, so the light theme gets dark rings without glow.
 */
export function HudRing({ size = 440, labels, spinning = true }: HudRingProps) {
  const uid = 'lc-ring-' + useId().replace(/[^a-zA-Z0-9_-]/g, '');
  const count = labels?.length ?? 0;
  const placements = useMemo(
    () => ringLabelPlacements(count, { radius: 198, reach: 224, arm: 22, viewBox: VIEW }),
    [count],
  );
  const style = { '--lc-ring-size': `${Math.max(40, size)}px` } as CSSProperties;

  return (
    <div className="lc-hudring" data-spinning={spinning || undefined} data-labeled={count > 0 || undefined} style={style}>
      <svg
        className="lc-hudring-svg"
        viewBox={`${-VIEW / 2} ${-VIEW / 2} ${VIEW} ${VIEW}`}
        aria-hidden="true"
        focusable="false"
      >
        <defs>
          <radialGradient id={`${uid}-halo`} cx="0" cy="0" r={VIEW / 2} gradientUnits="userSpaceOnUse">
            <stop offset="0.6" className="lc-ring-halo-start" />
            <stop offset="0.685" className="lc-ring-halo-peak" />
            <stop offset="0.76" className="lc-ring-halo-tail" />
            <stop offset="0.98" className="lc-ring-halo-end" />
          </radialGradient>
          <radialGradient id={`${uid}-disc`} cx="0" cy="0" r={OUTER_R} gradientUnits="userSpaceOnUse">
            <stop offset="0.6" className="lc-ring-disc-core" />
            <stop offset="0.82" className="lc-ring-disc-mid" />
            <stop offset="1" className="lc-ring-disc-edge" />
          </radialGradient>
          <filter id={`${uid}-blur`} x="-50%" y="-50%" width="200%" height="200%">
            <feGaussianBlur stdDeviation="6" />
          </filter>
        </defs>
        <circle className="lc-hudring-halo" r={VIEW / 2} fill={`url(#${uid}-halo)`} />
        <circle className="lc-hudring-disc" r={OUTER_R} fill={`url(#${uid}-disc)`} />
        <g className="lc-hudring-ticks">
          {TICKS.map((t, i) => (
            <line key={i} x1={t.x1} y1={t.y1} x2={t.x2} y2={t.y2} className={t.major ? 'is-major' : undefined} />
          ))}
        </g>
        <circle className="lc-hudring-glow" r={OUTER_R} filter={`url(#${uid}-blur)`} />
        <circle className="lc-hudring-outer" r={OUTER_R} />
        <circle className="lc-hudring-inner" r={INNER_R} />
        <circle className="lc-hudring-core" r={INNER_R - 1.1} />
        {labels?.map((label, i) => {
          const p = placements[i];
          if (!p) return null;
          return (
            <polyline
              key={label.id}
              className="lc-hudring-leader"
              data-active={label.active || undefined}
              points={p.points.map(([x, y]) => `${x},${y}`).join(' ')}
            />
          );
        })}
      </svg>
      {labels?.map((label, i) => {
        const p = placements[i];
        if (!p) return null;
        const className = clsx('lc-hud-label', 'lc-hudring-label', p.side === 'left' ? 'is-left' : 'is-right');
        const pos: CSSProperties = { left: `${p.leftPct}%`, top: `${p.topPct}%` };
        const content = (
          <>
            <span className="lc-hudring-label-index" aria-hidden="true">
              {String(i + 1).padStart(2, '0')}
            </span>
            <span className="lc-hudring-label-text">{label.label}</span>
          </>
        );
        return label.onClick ? (
          <button
            key={label.id}
            type="button"
            className={className}
            style={pos}
            data-active={label.active || undefined}
            aria-pressed={!!label.active}
            onClick={label.onClick}
          >
            {content}
          </button>
        ) : (
          <span key={label.id} className={className} style={pos} data-active={label.active || undefined}>
            {content}
          </span>
        );
      })}
    </div>
  );
}
