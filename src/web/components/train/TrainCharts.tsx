import { useLayoutEffect, useMemo, useRef, useState, type PointerEvent, type RefObject } from 'react';
import type { TrainingJob, TrainingMetricPoint } from '../../../shared/training';
import { downsample, ema, extent, formatTick, linePath, linearScale, nearestIndex, niceDomain } from './chartMath';
import { formatLearningRate, formatScore, referenceEvals } from './trainLogic';

/** Hand-made SVG charts for training jobs: loss (train/eval), RL rounds (reward & eval vs baseline/teacher/target). */

const MARGIN = { top: 14, right: 18, bottom: 28, left: 46 };

export function useElementWidth<T extends HTMLElement>(fallback: number): [RefObject<T | null>, number] {
  const ref = useRef<T | null>(null);
  const [width, setWidth] = useState(fallback);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const update = () => {
      const w = Math.floor(el.getBoundingClientRect().width);
      if (w > 0) setWidth((prev) => (prev === w ? prev : w));
    };
    update();
    if (typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, width];
}

function f(n: number): number {
  return Math.round(n * 10) / 10;
}

// ───────────────────────────── loss ─────────────────────────────

export function LossChart({ metrics, height = 240 }: { metrics: TrainingMetricPoint[]; height?: number }) {
  const [ref, width] = useElementWidth<HTMLDivElement>(640);
  const [hover, setHover] = useState<number | null>(null);

  const data = useMemo(() => {
    const sorted = metrics
      .filter((m) => Number.isFinite(m.step) && (isNum(m.loss) || isNum(m.evalLoss)))
      .sort((a, b) => a.step - b.step);
    const train = downsample(
      sorted.filter((m) => isNum(m.loss)),
      800,
    );
    const evals = downsample(
      sorted.filter((m) => isNum(m.evalLoss)),
      300,
    );
    const smooth = train.length > 40 ? ema(train.map((m) => m.loss), 0.12) : null;
    const hoverPoints = downsample(sorted, 1200);
    return { train, evals, smooth, hoverPoints, hoverSteps: hoverPoints.map((m) => m.step) };
  }, [metrics]);

  const empty = data.train.length === 0 && data.evals.length === 0;
  const innerW = Math.max(40, width - MARGIN.left - MARGIN.right);
  const innerH = Math.max(40, height - MARGIN.top - MARGIN.bottom);

  const steps = [...data.train.map((m) => m.step), ...data.evals.map((m) => m.step)];
  const xExt = extent(steps) ?? [0, 1];
  const x0 = xExt[0];
  const x1 = xExt[1] === xExt[0] ? xExt[0] + 1 : xExt[1];
  const yExt = extent([...data.train.map((m) => m.loss), ...data.evals.map((m) => m.evalLoss)]) ?? [0, 1];
  const pad = (yExt[1] - yExt[0]) * 0.06 || Math.abs(yExt[1]) * 0.1 || 0.1;
  const yd = niceDomain(Math.max(0, yExt[0] - pad), yExt[1] + pad, 5);
  const sx = linearScale([x0, x1], [MARGIN.left, MARGIN.left + innerW]);
  const sy = linearScale([yd.min, yd.max], [MARGIN.top + innerH, MARGIN.top]);
  const xTicks = niceDomain(x0, x1, Math.max(2, Math.min(8, Math.floor(innerW / 90)))).ticks.filter(
    (t) => t >= x0 - 1e-9 && t <= x1 + 1e-9,
  );

  const onMove = (e: PointerEvent<SVGRectElement>) => {
    const svg = e.currentTarget.ownerSVGElement;
    if (!svg || data.hoverSteps.length === 0) return;
    const rect = svg.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const step = x0 + ((px - MARGIN.left) / innerW) * (x1 - x0);
    setHover(nearestIndex(data.hoverSteps, step));
  };

  const hovered = hover !== null ? data.hoverPoints[hover] : null;
  const lastTrain = data.train[data.train.length - 1];
  const lastEval = data.evals[data.evals.length - 1];
  const lastSmooth = data.smooth ? data.smooth[data.smooth.length - 1] : null;

  return (
    <div className="lc-tr-chart" ref={ref}>
      {empty ? (
        <div className="lc-tr-chart-empty" style={{ height }}>
          The loss curve appears as soon as training reports its first step.
        </div>
      ) : (
        <>
          <svg
            className="lc-tr-chart-svg"
            width={width}
            height={height}
            viewBox={`0 0 ${width} ${height}`}
            role="img"
            aria-label={`Loss chart: ${data.train.length} train points${data.evals.length ? `, ${data.evals.length} eval points` : ''}`}
          >
            <g className="lc-tr-chart-grid">
              {yd.ticks.map((t) => (
                <line key={t} x1={MARGIN.left} x2={MARGIN.left + innerW} y1={f(sy(t))} y2={f(sy(t))} />
              ))}
            </g>
            <g className="lc-tr-chart-axis">
              {yd.ticks.map((t) => (
                <text key={t} x={MARGIN.left - 8} y={f(sy(t))} dy="0.32em" textAnchor="end">
                  {formatTick(t)}
                </text>
              ))}
              {xTicks.map((t) => (
                <text key={t} x={f(sx(t))} y={height - 8} textAnchor="middle">
                  {formatTick(t)}
                </text>
              ))}
            </g>
            <line
              className="lc-tr-chart-baseline"
              x1={MARGIN.left}
              x2={MARGIN.left + innerW}
              y1={MARGIN.top + innerH}
              y2={MARGIN.top + innerH}
            />
            {data.smooth && (
              <path className="lc-tr-line is-raw" d={linePath(data.train.map((m) => ({ x: m.step, y: m.loss })), sx, sy)} />
            )}
            <path
              className="lc-tr-line is-train"
              d={linePath(
                data.train.map((m, i) => ({ x: m.step, y: data.smooth ? data.smooth[i] : m.loss })),
                sx,
                sy,
              )}
            />
            {data.evals.length > 1 && (
              <path className="lc-tr-line is-eval" d={linePath(data.evals.map((m) => ({ x: m.step, y: m.evalLoss })), sx, sy)} />
            )}
            {data.evals.map((m) => (
              <circle key={`e${m.step}`} className="lc-tr-dot is-eval" cx={f(sx(m.step))} cy={f(sy(m.evalLoss as number))} r={3} />
            ))}
            {hovered && (
              <line
                className="lc-tr-chart-cursor"
                x1={f(sx(hovered.step))}
                x2={f(sx(hovered.step))}
                y1={MARGIN.top}
                y2={MARGIN.top + innerH}
              />
            )}
            <rect
              className="lc-tr-chart-hit"
              x={MARGIN.left}
              y={MARGIN.top}
              width={innerW}
              height={innerH}
              onPointerMove={onMove}
              onPointerLeave={() => setHover(null)}
            />
          </svg>
          {hovered && (
            <div
              className="lc-tr-chart-tip"
              style={{ left: Math.min(Math.max(sx(hovered.step) + 10, MARGIN.left), Math.max(MARGIN.left, width - 190)), top: MARGIN.top }}
            >
              <div className="lc-tr-chart-tip-title">Step {hovered.step}</div>
              <div>Epoch {Number.isFinite(hovered.epoch) ? hovered.epoch.toFixed(2) : '—'}</div>
              {isNum(hovered.loss) && <div>Loss {hovered.loss.toFixed(4)}</div>}
              {isNum(hovered.evalLoss) && <div>Eval {hovered.evalLoss.toFixed(4)}</div>}
              {isNum(hovered.learningRate) && <div>LR {formatLearningRate(hovered.learningRate)}</div>}
            </div>
          )}
        </>
      )}
      <div className="lc-tr-legend">
        <span className="lc-tr-legend-item is-train">Train loss{data.smooth ? ' (smoothed)' : ''}</span>
        <span className="lc-tr-legend-item is-eval">Eval loss</span>
        <span className="lc-tr-spacer" />
        {lastTrain && (
          <span className="lc-tr-legend-value">
            Last {(lastSmooth ?? lastTrain.loss ?? 0).toFixed(3)}
            {lastEval && isNum(lastEval.evalLoss) ? ` · eval ${lastEval.evalLoss.toFixed(3)}` : ''} · step {lastTrain.step}
          </span>
        )}
      </div>
    </div>
  );
}

function isNum(v: number | null | undefined): v is number {
  return typeof v === 'number' && Number.isFinite(v);
}

// ───────────────────────────── RL rounds ─────────────────────────────

export function RoundsChart({ job, height = 250 }: { job: TrainingJob; height?: number }) {
  const [ref, width] = useElementWidth<HTMLDivElement>(640);
  const [hover, setHover] = useState<number | null>(null);

  const rounds = useMemo(() => [...job.rounds].sort((a, b) => a.index - b.index), [job.rounds]);
  const refs = referenceEvals(job.evals);
  const target = job.config.rl?.targetScore ?? null;
  const planned = Math.max(job.config.rl?.rounds ?? 0, rounds.length, 1);

  const innerW = Math.max(40, width - MARGIN.left - MARGIN.right - 70);
  const innerH = Math.max(40, height - MARGIN.top - MARGIN.bottom);
  const sx = linearScale([0, planned], [MARGIN.left + 8, MARGIN.left + innerW]);
  const sy = linearScale([0, 100], [MARGIN.top + innerH, MARGIN.top]);
  const yTicks = [0, 25, 50, 75, 100];

  const evalPoints = [{ x: 0, y: refs.baseline }, ...rounds.map((r, i) => ({ x: i + 1, y: r.evalScore }))];
  const rewardPoints = rounds.map((r, i) => ({ x: i + 1, y: r.meanReward }));

  const lines: { key: string; label: string; value: number; cls: string }[] = [];
  if (refs.teacher !== null) lines.push({ key: 'teacher', label: 'Teacher', value: refs.teacher, cls: 'is-teacher' });
  if (refs.baseline !== null) lines.push({ key: 'baseline', label: 'Baseline', value: refs.baseline, cls: 'is-baseline' });
  if (target !== null) lines.push({ key: 'target', label: 'Target', value: target, cls: 'is-target' });
  // Keep reference labels from overlapping (sorted top to bottom, at least 12px apart).
  const labelled = lines
    .map((l) => ({ ...l, y: sy(Math.min(100, Math.max(0, l.value))) }))
    .sort((a, b) => a.y - b.y);
  for (let i = 1; i < labelled.length; i++) {
    if (labelled[i].y - labelled[i - 1].y < 12) labelled[i].y = labelled[i - 1].y + 12;
  }

  const onMove = (e: PointerEvent<SVGRectElement>) => {
    const svg = e.currentTarget.ownerSVGElement;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const x = ((px - (MARGIN.left + 8)) / (innerW - 8)) * planned;
    setHover(Math.max(0, Math.min(rounds.length, Math.round(x))));
  };

  const hoverRound = hover !== null && hover > 0 ? rounds[hover - 1] : null;
  const noData = rounds.length === 0 && refs.baseline === null;

  return (
    <div className="lc-tr-chart" ref={ref}>
      {noData ? (
        <div className="lc-tr-chart-empty" style={{ height }}>
          Scores appear after the baseline evaluation and each round.
        </div>
      ) : (
        <>
          <svg
            className="lc-tr-chart-svg"
            width={width}
            height={height}
            viewBox={`0 0 ${width} ${height}`}
            role="img"
            aria-label={`Reward and eval score per round: ${rounds.length} of ${planned} rounds`}
          >
            <g className="lc-tr-chart-grid">
              {yTicks.map((t) => (
                <line key={t} x1={MARGIN.left} x2={MARGIN.left + innerW} y1={f(sy(t))} y2={f(sy(t))} />
              ))}
            </g>
            <g className="lc-tr-chart-axis">
              {yTicks.map((t) => (
                <text key={t} x={MARGIN.left - 8} y={f(sy(t))} dy="0.32em" textAnchor="end">
                  {t}
                </text>
              ))}
              {Array.from({ length: planned + 1 }, (_, i) => i)
                .filter((i) => planned <= 12 || i % Math.ceil(planned / 12) === 0)
                .map((i) => (
                  <text key={i} x={f(sx(i))} y={height - 8} textAnchor="middle">
                    {i === 0 ? 'BASE' : `R${i}`}
                  </text>
                ))}
            </g>
            {labelled.map((l) => (
              <g key={l.key} className={`lc-tr-refline ${l.cls}`}>
                <line x1={MARGIN.left} x2={MARGIN.left + innerW} y1={f(sy(l.value))} y2={f(sy(l.value))} />
                <text x={MARGIN.left + innerW + 6} y={f(l.y)} dy="0.32em">
                  {l.label.toUpperCase()} {formatScore(l.value, 0)}
                </text>
              </g>
            ))}
            <path className="lc-tr-line is-reward" d={linePath(rewardPoints, sx, sy)} />
            {rewardPoints.map((p) =>
              isNum(p.y) ? <circle key={`r${p.x}`} className="lc-tr-dot is-reward" cx={f(sx(p.x))} cy={f(sy(p.y))} r={2.5} /> : null,
            )}
            <path className="lc-tr-line is-score" d={linePath(evalPoints, sx, sy)} />
            {refs.baseline !== null && (
              <circle className="lc-tr-dot is-base" cx={f(sx(0))} cy={f(sy(refs.baseline))} r={3.5} />
            )}
            {rounds.map((r, i) => {
              if (!isNum(r.evalScore)) return null;
              const cx = sx(i + 1);
              const cy = sy(r.evalScore);
              if (r.accepted === true) {
                return <rect key={r.index} className="lc-tr-mark is-kept" x={f(cx - 4)} y={f(cy - 4)} width={8} height={8} />;
              }
              if (r.accepted === false) {
                return (
                  <g key={r.index} className="lc-tr-mark is-rejected">
                    <rect x={f(cx - 4)} y={f(cy - 4)} width={8} height={8} />
                    <line x1={f(cx - 4)} y1={f(cy + 4)} x2={f(cx + 4)} y2={f(cy - 4)} />
                  </g>
                );
              }
              return <circle key={r.index} className="lc-tr-mark is-pending" cx={f(cx)} cy={f(cy)} r={4} />;
            })}
            {hover !== null && (
              <line className="lc-tr-chart-cursor" x1={f(sx(hover))} x2={f(sx(hover))} y1={MARGIN.top} y2={MARGIN.top + innerH} />
            )}
            <rect
              className="lc-tr-chart-hit"
              x={MARGIN.left}
              y={MARGIN.top}
              width={innerW}
              height={innerH}
              onPointerMove={onMove}
              onPointerLeave={() => setHover(null)}
            />
          </svg>
          {hover !== null && (
            <div
              className="lc-tr-chart-tip"
              style={{ left: Math.min(Math.max(sx(hover) + 10, MARGIN.left), Math.max(MARGIN.left, width - 200)), top: MARGIN.top }}
            >
              {hover === 0 ? (
                <>
                  <div className="lc-tr-chart-tip-title">Baseline</div>
                  <div>Eval {formatScore(refs.baseline)}</div>
                  {refs.teacher !== null && <div>Teacher {formatScore(refs.teacher)}</div>}
                </>
              ) : hoverRound ? (
                <>
                  <div className="lc-tr-chart-tip-title">
                    Round {hover} · {hoverRound.accepted === true ? 'kept' : hoverRound.accepted === false ? 'rejected' : 'in progress'}
                  </div>
                  <div>Eval {formatScore(hoverRound.evalScore)}</div>
                  <div>Mean reward {formatScore(hoverRound.meanReward)}</div>
                  <div>
                    {hoverRound.keptExamples} kept · {hoverRound.preferencePairs} pairs
                  </div>
                  {hoverRound.model && <div className="lc-mono">{hoverRound.model}</div>}
                </>
              ) : null}
            </div>
          )}
        </>
      )}
      <div className="lc-tr-legend">
        <span className="lc-tr-legend-item is-score">Eval score</span>
        <span className="lc-tr-legend-item is-reward">Mean reward</span>
        <span className="lc-tr-legend-item is-kept">Kept</span>
        <span className="lc-tr-legend-item is-rejected">Rejected</span>
      </div>
    </div>
  );
}

// ───────────────────────────── eval bars ─────────────────────────────

export function EvalBars({ evals }: { evals: TrainingJob['evals'] }) {
  if (evals.length === 0) return null;
  return (
    <ul className="lc-tr-evalbars">
      {evals.map((e, i) => (
        <li key={`${e.label}-${e.model}-${i}`} className="lc-tr-evalbars-row">
          <span className="lc-tr-evalbars-label">{e.label}</span>
          <span className="lc-tr-evalbars-model lc-mono" title={e.model}>
            {e.model}
          </span>
          <span className="lc-tr-evalbars-track" aria-hidden="true">
            <span className="lc-tr-evalbars-fill" style={{ width: `${Math.min(100, Math.max(0, e.score))}%` }} />
          </span>
          <span className="lc-tr-evalbars-score">{formatScore(e.score)}</span>
        </li>
      ))}
    </ul>
  );
}
