import { useMemo, useState, type KeyboardEvent, type MouseEvent } from 'react';
import { clsx } from 'clsx';
import type { LiveStep } from '../../../../shared/reinforce';
import { useElementWidth } from '../hooks';
import { buildRewardChart, formatClock, formatCompact, formatReward, type RewardPoint } from './liveLogic';
import { Segmented } from './liveParts';

const HEIGHT = 260;

type WindowChoice = '200' | '1000' | 'all';
const WINDOWS: Record<WindowChoice, number | null> = { '200': 200, '1000': 1000, all: null };

export interface RewardChartProps {
  series: RewardPoint[];
  steps: LiveStep[];
  running: boolean;
  championVersion: number | null;
}

/** Hand-drawn SVG: per-step + / − reward bars, rolling mean, version-change markers and the shadow challenger line. */
export function RewardChart({ series, steps, running, championVersion }: RewardChartProps) {
  const [ref, width] = useElementWidth<HTMLDivElement>();
  const [windowChoice, setWindowChoice] = useState<WindowChoice>('1000');
  const [hover, setHover] = useState<number | null>(null);

  const model = useMemo(
    () => (width > 0 ? buildRewardChart(series, steps, { width, height: HEIGHT, window: WINDOWS[windowChoice] }) : null),
    [series, steps, width, windowChoice],
  );

  const hoverIndex = model && hover !== null ? Math.min(hover, model.points.length - 1) : null;
  const hovered = model && hoverIndex !== null && hoverIndex >= 0 ? (model.points[hoverIndex] ?? null) : null;
  const last = model && model.points.length > 0 ? model.points[model.points.length - 1] : null;

  const ariaLabel = !model
    ? 'Live reward chart'
    : model.count === 0
      ? 'Live reward chart: no rewards yet.'
      : `Live reward chart: ${model.count} rewarded steps in view, rolling mean ${formatReward(last?.rolling ?? null)}${
          championVersion !== null ? `, champion V${championVersion}` : ''
        }${model.shadowVersion !== null ? `, shadow challenger V${model.shadowVersion}` : ''}. Use the arrow keys to inspect.`;

  const onMouseMove = (e: MouseEvent<SVGSVGElement>) => {
    if (!model || model.points.length === 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / Math.max(1, rect.width)) * model.width;
    let lo = 0;
    let hi = model.points.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (model.points[mid].x < px) lo = mid + 1;
      else hi = mid;
    }
    const best = lo > 0 && Math.abs(model.points[lo - 1].x - px) < Math.abs(model.points[lo].x - px) ? lo - 1 : lo;
    setHover(best);
  };

  const onKeyDown = (e: KeyboardEvent<SVGSVGElement>) => {
    if (!model || model.points.length === 0) return;
    const n = model.points.length;
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
      e.preventDefault();
      const current = hoverIndex ?? n - 1;
      setHover(Math.max(0, Math.min(n - 1, current + (e.key === 'ArrowRight' ? 1 : -1))));
    } else if (e.key === 'Home') {
      e.preventDefault();
      setHover(0);
    } else if (e.key === 'End') {
      e.preventDefault();
      setHover(n - 1);
    } else if (e.key === 'Escape') {
      setHover(null);
    }
  };

  return (
    <section className="lc-rl-card lc-rl-chart-card" aria-label="Live reward">
      <header className="lc-rl-card-head">
        <div className="lc-rl-card-titles">
          <span className="lc-eyebrow">Live reward</span>
          {running && (
            <span className="lc-rl-live-badge">
              <span className="lc-rl-pulse" aria-hidden="true" />
              Live
            </span>
          )}
        </div>
        <ul className="lc-rl-legend" aria-hidden="true">
          <li>
            <span className="lc-rl-lg-bar is-pos" />+
          </li>
          <li>
            <span className="lc-rl-lg-bar is-neg" />−
          </li>
          <li>
            <svg width="18" height="8">
              <line x1="0" y1="4" x2="18" y2="4" className="lc-rl-lg-rolling" />
            </svg>
            Rolling mean
          </li>
          {model?.shadowVersion !== null && model?.shadowVersion !== undefined && (
            <li>
              <svg width="18" height="8">
                <line x1="0" y1="4" x2="18" y2="4" className="lc-rl-lg-shadow" />
              </svg>
              Shadow V{model.shadowVersion}
            </li>
          )}
          <li>
            <svg width="10" height="10">
              <line x1="5" y1="0" x2="5" y2="10" className="lc-rl-lg-version" />
            </svg>
            New champion
          </li>
        </ul>
        <Segmented
          value={windowChoice}
          ariaLabel="Chart range"
          options={[
            { value: '200', label: '200' },
            { value: '1000', label: '1k' },
            { value: 'all', label: 'All' },
          ]}
          onChange={(v) => {
            setWindowChoice(v);
            setHover(null);
          }}
        />
      </header>
      <div ref={ref} className="lc-rl-chart" style={{ height: HEIGHT }}>
        {model && (
          <svg
            className="lc-rl-chart-svg"
            width={model.width}
            height={model.height}
            viewBox={`0 0 ${model.width} ${model.height}`}
            role="img"
            aria-label={ariaLabel}
            tabIndex={model.count > 0 ? 0 : -1}
            onMouseMove={onMouseMove}
            onMouseLeave={() => setHover(null)}
            onKeyDown={onKeyDown}
            onBlur={() => setHover(null)}
          >
            <g className="lc-rl-chart-grid">
              {model.yTicks.map((t) => (
                <g key={`y${t.value}`}>
                  <line x1={model.plot.left} x2={model.plot.right} y1={t.pos} y2={t.pos} />
                  <text x={model.plot.left - 8} y={t.pos} dy="0.32em" textAnchor="end">
                    {t.label}
                  </text>
                </g>
              ))}
              {model.xTicks.map((t) => (
                <text key={`x${t.value}`} x={t.pos} y={model.plot.bottom + 17} textAnchor="middle">
                  {t.label}
                </text>
              ))}
            </g>

            <line className="lc-rl-chart-zero" x1={model.plot.left} x2={model.plot.right} y1={model.zeroY} y2={model.zeroY} />

            <g className="lc-rl-chart-bars">
              {model.bars.map((b, i) => (
                <g key={i}>
                  {b.posY !== null && (
                    <rect className="lc-rl-bar is-pos" x={b.x} y={b.posY} width={b.width} height={Math.max(0.75, model.zeroY - b.posY)} />
                  )}
                  {b.negY !== null && (
                    <rect className="lc-rl-bar is-neg" x={b.x} y={model.zeroY} width={b.width} height={Math.max(0.75, b.negY - model.zeroY)} />
                  )}
                </g>
              ))}
            </g>

            {model.markers.map((m) => (
              <g key={`m${m.seq}`} className="lc-rl-chart-marker">
                <line x1={m.x} x2={m.x} y1={model.plot.top} y2={model.plot.bottom} />
                <text x={m.x + 4} y={model.plot.top + 9}>
                  V{m.version}
                </text>
              </g>
            ))}

            {model.shadowPath && <path className="lc-rl-chart-shadow" d={model.shadowPath} />}
            {model.rollingPath && <path className="lc-rl-chart-rolling" d={model.rollingPath} />}
            {last && running && <circle className="lc-rl-chart-head" cx={last.x} cy={last.y} r={3} />}

            {hovered && (
              <g className="lc-rl-chart-hover">
                <line x1={hovered.x} x2={hovered.x} y1={model.plot.top} y2={model.plot.bottom} />
                <circle cx={hovered.x} cy={hovered.y} r={3.5} />
              </g>
            )}
          </svg>
        )}
        {model && hovered && (
          <div
            className={clsx('lc-rl-chart-tip', hovered.x > model.width * 0.62 && 'is-left')}
            style={{ left: hovered.x, top: model.plot.top }}
            aria-hidden="true"
          >
            <span className="lc-rl-tip-head">
              {hovered.count > 1 ? `#${formatCompact(hovered.seqFrom)}–${formatCompact(hovered.seqTo)}` : `#${hovered.seqTo}`}
              <span>{formatClock(hovered.at)}</span>
            </span>
            {hovered.count > 1 ? (
              <span className="lc-rl-tip-row">
                Range <strong>{formatReward(hovered.minReward)}</strong> … <strong>{formatReward(hovered.maxReward)}</strong>
              </span>
            ) : (
              <span className="lc-rl-tip-row">
                Reward <strong className={hovered.reward >= 0 ? 'is-pos' : 'is-neg'}>{formatReward(hovered.reward)}</strong>
              </span>
            )}
            <span className="lc-rl-tip-row">
              Rolling <strong>{formatReward(hovered.rolling)}</strong>
            </span>
            {hovered.shadowRolling !== null && (
              <span className="lc-rl-tip-row">
                Shadow <strong>{formatReward(hovered.shadowRolling)}</strong>
              </span>
            )}
            <span className="lc-rl-tip-row">Policy V{hovered.version}</span>
          </div>
        )}
        {model && model.count === 0 && (
          <div className="lc-rl-chart-empty">
            {running ? 'Rewards appear once the first outcomes are known.' : 'No rewards recorded yet.'}
          </div>
        )}
      </div>
    </section>
  );
}
