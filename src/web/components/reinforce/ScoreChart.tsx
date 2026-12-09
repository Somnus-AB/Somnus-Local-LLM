import { useMemo, useState, type KeyboardEvent } from 'react';
import { clsx } from 'clsx';
import type { ReinforceRun } from '../../../shared/protocol';
import { useElementWidth } from './hooks';
import { buildScoreChart, formatDelta, formatScore, type ChartPoint } from './reinforceLogic';

const HEIGHT = 240;

export interface ScoreChartProps {
  run: ReinforceRun;
  onSelectIteration?: (index: number) => void;
}

function pointLabel(p: ChartPoint): string {
  const name = p.baseline ? 'Baseline' : `Iteration ${p.index}`;
  const delta = formatDelta(p.delta);
  const outcome = p.baseline ? '' : p.kept === true ? ', kept' : p.kept === false ? ', reverted' : '';
  return `${name}: score ${formatScore(p.score)}${delta ? ` (${delta})` : ''}${outcome}`;
}

/** Hand-drawn SVG: total score per iteration, best-so-far step line, dashed target, kept/reverted markers. */
export function ScoreChart({ run, onSelectIteration }: ScoreChartProps) {
  const [ref, width] = useElementWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const running = run.status === 'running';
  const { iterations } = run;
  const { targetScore, maxIterations } = run.config;

  const model = useMemo(
    () =>
      width > 0 ? buildScoreChart(iterations, { width, height: HEIGHT, targetScore, maxIterations, running }) : null,
    [iterations, targetScore, maxIterations, running, width],
  );

  const hovered = model && hover !== null ? (model.points.find((p) => p.index === hover) ?? null) : null;
  const ariaLabel = model
    ? model.points.length === 0
      ? `Score chart: no scores yet. Target ${formatScore(targetScore)}.`
      : `Score chart. Target ${formatScore(targetScore)}. ${model.points.map(pointLabel).join('. ')}.`
    : 'Score chart';
  const hitWidth = model ? Math.max(14, Math.min(44, (model.plot.right - model.plot.left) / Math.max(1, model.xMax))) : 0;

  const onKey = (e: KeyboardEvent<SVGRectElement>, index: number) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      onSelectIteration?.(index);
    }
  };

  return (
    <section className="lc-rf-card lc-rf-chart-card" aria-label="Score per iteration">
      <header className="lc-rf-card-head">
        <span className="lc-rf-eyebrow">Score</span>
        <ul className="lc-rf-legend" aria-hidden="true">
          <li>
            <svg width="18" height="8">
              <line x1="0" y1="4" x2="18" y2="4" className="lc-rf-legend-score" />
            </svg>
            Score
          </li>
          <li>
            <svg width="18" height="8">
              <path d="M0 7 H9 V1 H18" className="lc-rf-legend-best" />
            </svg>
            Best
          </li>
          <li>
            <svg width="18" height="8">
              <line x1="0" y1="4" x2="18" y2="4" className="lc-rf-legend-target" />
            </svg>
            Target
          </li>
          <li>
            <svg width="10" height="10">
              <circle cx="5" cy="5" r="3.5" className="lc-rf-mk is-kept" />
            </svg>
            Kept
          </li>
          <li>
            <svg width="10" height="10">
              <circle cx="5" cy="5" r="3.5" className="lc-rf-mk is-reverted" />
            </svg>
            Reverted
          </li>
        </ul>
      </header>
      <div ref={ref} className="lc-rf-chart" style={{ height: HEIGHT }}>
        {model && (
          <svg
            className="lc-rf-chart-svg"
            width={model.width}
            height={model.height}
            viewBox={`0 0 ${model.width} ${model.height}`}
            role="img"
            aria-label={ariaLabel}
          >
            <g className="lc-rf-chart-grid">
              {model.yTicks.map((t) => (
                <g key={`y${t.value}`}>
                  <line x1={model.plot.left} x2={model.plot.right} y1={t.pos} y2={t.pos} />
                  <text x={model.plot.left - 8} y={t.pos} dy="0.32em" textAnchor="end">
                    {t.label}
                  </text>
                </g>
              ))}
              {model.xTicks.map((t) => (
                <text key={`x${t.value}`} x={t.pos} y={model.plot.bottom + 18} textAnchor="middle">
                  {t.label}
                </text>
              ))}
            </g>

            <line
              className="lc-rf-chart-target"
              x1={model.plot.left}
              x2={model.plot.right}
              y1={model.targetY}
              y2={model.targetY}
            />
            <text className="lc-rf-chart-target-label" x={model.plot.right} y={model.targetY - 6} textAnchor="end">
              TARGET {formatScore(targetScore)}
            </text>

            {model.currentX !== null && model.currentIndex !== null && (
              <g className="lc-rf-chart-current">
                <line x1={model.currentX} x2={model.currentX} y1={model.plot.top} y2={model.plot.bottom} />
                <circle className="lc-rf-chart-pulse" cx={model.currentX} cy={model.plot.bottom} r={4} />
                <text x={model.currentX} y={model.plot.top - 4} textAnchor="middle">
                  {model.currentIndex === 0 ? 'BASE' : `#${model.currentIndex}`}
                </text>
              </g>
            )}

            {model.bestPath && <path className="lc-rf-chart-best" d={model.bestPath} />}
            {model.scorePath && <path className="lc-rf-chart-score" d={model.scorePath} />}

            {model.points.map((p) => (
              <g key={p.index} className={clsx('lc-rf-chart-point', hover === p.index && 'is-hover')}>
                {p.baseline ? (
                  <rect className="lc-rf-mk is-base" x={p.x - 4} y={p.y - 4} width={8} height={8} />
                ) : p.kept === false ? (
                  <>
                    <circle className="lc-rf-mk is-reverted" cx={p.x} cy={p.y} r={4.5} />
                    <path
                      className="lc-rf-mk-cross"
                      d={`M${p.x - 2.2} ${p.y - 2.2} L${p.x + 2.2} ${p.y + 2.2} M${p.x + 2.2} ${p.y - 2.2} L${p.x - 2.2} ${p.y + 2.2}`}
                    />
                  </>
                ) : (
                  <circle className={clsx('lc-rf-mk', p.kept === true ? 'is-kept' : 'is-pending')} cx={p.x} cy={p.y} r={4} />
                )}
              </g>
            ))}

            {model.points.map((p) => (
              <rect
                key={`hit${p.index}`}
                className="lc-rf-chart-hit"
                x={p.x - hitWidth / 2}
                y={model.plot.top}
                width={hitWidth}
                height={model.plot.bottom - model.plot.top}
                tabIndex={0}
                role="button"
                aria-label={`${pointLabel(p)}. Show details.`}
                onMouseEnter={() => setHover(p.index)}
                onMouseLeave={() => setHover((h) => (h === p.index ? null : h))}
                onFocus={() => setHover(p.index)}
                onBlur={() => setHover((h) => (h === p.index ? null : h))}
                onClick={() => onSelectIteration?.(p.index)}
                onKeyDown={(e) => onKey(e, p.index)}
              />
            ))}
          </svg>
        )}
        {model && hovered && (
          <div
            className={clsx('lc-rf-chart-tip', hovered.x > model.width * 0.66 && 'is-left')}
            style={{ left: hovered.x, top: hovered.y }}
            aria-hidden="true"
          >
            <span className="lc-rf-chart-tip-name">{hovered.baseline ? 'BASELINE' : `ITERATION #${hovered.index}`}</span>
            <span className="lc-rf-chart-tip-score">{formatScore(hovered.score)}</span>
            <span className="lc-rf-chart-tip-meta">
              {formatDelta(hovered.delta)}
              {!hovered.baseline && (hovered.kept === true ? ' KEPT' : hovered.kept === false ? ' REVERTED' : '')}
            </span>
          </div>
        )}
        {model && model.points.length === 0 && (
          <div className="lc-rf-chart-empty">
            {run.status === 'draft' ? 'Scores appear once the run starts.' : 'Scores appear after the baseline evaluation.'}
          </div>
        )}
      </div>
    </section>
  );
}
