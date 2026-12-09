import type { LiveMetrics, LiveRunState, LiveStep } from '../../../shared/reinforce';
import { RECENT_STEPS_MAX, REWARD_SERIES_MAX, ROLLING_WINDOW } from './config';

/** Metrics, rolling reward, reward series downsampling and compact previews for LIVE runs. */

export const PREVIEW_MAX_CHARS = 2048;

const round = (n: number, digits = 6): number => {
  const f = 10 ** digits;
  return Math.round(n * f) / f;
};

/** A detached JSON copy of `value` when it fits `maxChars`, otherwise a truncated JSON string preview. */
export function previewJson(value: unknown, maxChars = PREVIEW_MAX_CHARS): unknown {
  if (value === undefined) return null;
  let text: string;
  try {
    text = JSON.stringify(value) ?? 'null';
  } catch {
    return String(value).slice(0, maxChars);
  }
  if (text.length <= maxChars) return JSON.parse(text) as unknown;
  return `${text.slice(0, maxChars - 1)}…`;
}

export interface RewardCounters {
  rewarded: number;
  positive: number;
  total: number;
  rolling: number[];
}

export function emptyCounters(): RewardCounters {
  return { rewarded: 0, positive: 0, total: 0, rolling: [] };
}

export function addReward(counters: RewardCounters, reward: number): void {
  counters.rewarded++;
  if (reward > 0) counters.positive++;
  counters.total += reward;
  counters.rolling.push(reward);
  if (counters.rolling.length > ROLLING_WINDOW) counters.rolling.shift();
}

export function rollingMean(counters: RewardCounters): number | null {
  if (!counters.rolling.length) return null;
  return round(counters.rolling.reduce((a, b) => a + b, 0) / counters.rolling.length);
}

/** Writes the counters into a LiveMetrics object (in place). */
export function applyCounters(metrics: LiveMetrics, counters: RewardCounters): void {
  metrics.totalReward = round(counters.total);
  metrics.meanReward = counters.rewarded ? round(counters.total / counters.rewarded) : null;
  metrics.rollingReward = rollingMean(counters);
  metrics.positiveRate = counters.rewarded ? round(counters.positive / counters.rewarded, 4) : null;
}

/** Inserts or replaces (same seq) a step in the recent list, keeping it ordered and ≤ max entries. */
export function upsertRecentStep(list: LiveStep[], step: LiveStep, max = RECENT_STEPS_MAX): void {
  // the list is sorted by seq; a step's reward arrives REWARD_DELAY_STEPS later (hundreds of steps for a settled
  // outcome), so the step is looked up in the whole list — never appended twice
  let lo = 0;
  let hi = list.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const seq = list[mid].seq;
    if (seq === step.seq) {
      list[mid] = step;
      return;
    }
    if (seq < step.seq) lo = mid + 1;
    else hi = mid - 1;
  }
  // a step that already scrolled out of a full list (its reward came later than `max` steps) is not re-added
  if (list.length >= max && step.seq < list[0].seq) return;
  list.splice(lo, 0, step);
  if (list.length > max) list.splice(0, list.length - max);
}

type SeriesPoint = LiveRunState['rewardSeries'][number];

/**
 * Appends a chart point. Above `max` points the older 75 % are thinned by half — points where the policy version
 * changes are always kept so version markers stay on the chart.
 */
export function appendRewardPoint(series: SeriesPoint[], point: SeriesPoint, max = REWARD_SERIES_MAX): void {
  series.push(point);
  if (series.length <= max) return;
  const keepTail = Math.floor(max / 4);
  const head = series.slice(0, series.length - keepTail);
  const tail = series.slice(series.length - keepTail);
  const thinned: SeriesPoint[] = [];
  head.forEach((p, i) => {
    const versionChange = i > 0 && head[i - 1].version !== p.version;
    if (i % 2 === 0 || versionChange) thinned.push(p);
  });
  series.splice(0, series.length, ...thinned, ...tail);
  if (series.length > max) series.splice(0, series.length - max);
}

export function mean(values: readonly number[]): number | null {
  if (!values.length) return null;
  return round(values.reduce((a, b) => a + b, 0) / values.length);
}
