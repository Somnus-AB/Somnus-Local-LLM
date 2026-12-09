/**
 * Champion / challenger decisions for LIVE runs (SPEC-PHASE3.md §9.1): walk-forward windows and promotion rules.
 * Pure functions — the engine does the I/O.
 */

/** Smallest improvement that counts when the baseline reward is 0. */
export const MIN_IMPROVEMENT = 1e-6;
/** Train / holdout split of the evaluation window. */
export const TRAIN_FRACTION = 0.8;

export interface EvaluationWindow {
  /** first observation seq of the window */
  from: number;
  /** first holdout seq — the builder only sees seq < holdoutStart */
  holdoutStart: number;
  /** last observation seq (inclusive) */
  to: number;
  trainCount: number;
  holdoutCount: number;
}

/**
 * Splits the last `evaluationWindow` observations (seq firstSeq…lastSeq, contiguous) into train (first 80 %) and
 * holdout (last 20 %). Null when the holdout would be too short to score (needs `delay + minScored` observations).
 */
export function splitEvaluationWindow(
  firstSeq: number,
  lastSeq: number,
  evaluationWindow: number,
  delay: number,
  minScored = 5,
): EvaluationWindow | null {
  if (!Number.isFinite(firstSeq) || !Number.isFinite(lastSeq) || lastSeq < firstSeq) return null;
  const from = Math.max(firstSeq, lastSeq - Math.max(1, Math.floor(evaluationWindow)) + 1);
  const count = lastSeq - from + 1;
  const trainCount = Math.floor(count * TRAIN_FRACTION);
  const holdoutCount = count - trainCount;
  if (trainCount < 1 || holdoutCount < delay + minScored) return null;
  return { from, holdoutStart: from + trainCount, to: lastSeq, trainCount, holdoutCount };
}

/** The reward a challenger must exceed: baseline + |baseline| × margin (at least MIN_IMPROVEMENT above it). */
export function improvementThreshold(baseline: number, marginPct: number): number {
  return baseline + Math.max((Math.abs(baseline) * Math.max(0, marginPct)) / 100, MIN_IMPROVEMENT);
}

export function beats(candidate: number, baseline: number, marginPct: number): boolean {
  return candidate >= improvementThreshold(baseline, marginPct);
}

const fmt = (n: number | null): string => (n === null ? 'n/a' : String(Math.round(n * 10000) / 10000));

export type ReplayDecision = 'rejected' | 'shadow' | 'promote';

/** Decision after the holdout replay of champion and candidate. */
export function decideAfterReplay(input: {
  candidate: number | null;
  champion: number | null;
  marginPct: number;
  shadowChallenger: boolean;
}): { decision: ReplayDecision; reason: string } {
  const { candidate, champion, marginPct } = input;
  if (candidate === null) return { decision: 'rejected', reason: 'The candidate produced no rewarded steps on the holdout window.' };
  if (champion !== null && !beats(candidate, champion, marginPct)) {
    return {
      decision: 'rejected',
      reason: `Holdout replay ${fmt(candidate)} does not beat the champion's ${fmt(champion)} by ${marginPct}% (needs ≥ ${fmt(improvementThreshold(champion, marginPct))}).`,
    };
  }
  const versus = champion === null ? 'no champion score to compare with' : `champion ${fmt(champion)}`;
  if (input.shadowChallenger) {
    return { decision: 'shadow', reason: `Holdout replay ${fmt(candidate)} vs ${versus} — shadowing live before promotion.` };
  }
  return { decision: 'promote', reason: `Holdout replay ${fmt(candidate)} vs ${versus}.` };
}

// ───────────────────────────── history replay (SPEC-PHASE3.md §21.6) ─────────────────────────────

/** Smallest improvement of the return per round (per $1 staked) that counts: +0.5 % per round. */
export const MIN_HISTORY_IMPROVEMENT = 0.005;
/** Scored trades a version needs on the history before its figures mean anything. */
export const HISTORY_MIN_TRADES = 10;

export interface HistoryReplayFigures {
  episodes: number;
  trades: number;
  winPct: number | null;
  returnPerEpisode: number | null;
}

export type HistoryDecision = ReplayDecision | 'inconclusive';

const signed = (n: number | null): string => (n === null ? 'n/a' : `${n >= 0 ? '+' : '−'}${Math.round(Math.abs(n) * 10000) / 10000}`);
const figures = (label: string, f: HistoryReplayFigures): string =>
  `${label} ${f.trades} trade${f.trades === 1 ? '' : 's'}${f.trades ? `, ${Math.round(f.winPct ?? 0)} % wins` : ''}`;

/** The return per round a challenger must reach: the champion's + max(|champion| × margin, +0.5 % per round). */
export function historyImprovementThreshold(baseline: number, marginPct: number): number {
  return baseline + Math.max((Math.abs(baseline) * Math.max(0, marginPct)) / 100, MIN_HISTORY_IMPROVEMENT);
}

/**
 * Decision after the history replays of candidate and champion on the same holdout rounds: a one-bet-per-round
 * policy is judged on what it earns PER ROUND over hundreds of rounds. `inconclusive` (both with fewer than
 * `minTrades` trades, or both earning ≈ 0) is neither a promotion nor a rejection that counts for patience.
 */
export function decideAfterHistoryReplay(input: {
  version: number;
  candidate: HistoryReplayFigures;
  champion: HistoryReplayFigures | null;
  championVersion: number | null;
  marginPct: number;
  minTrades?: number;
  shadowChallenger: boolean;
}): { decision: HistoryDecision; reason: string } {
  const { candidate, champion } = input;
  const minTrades = Math.max(1, Math.floor(input.minTrades ?? HISTORY_MIN_TRADES));
  const rounds = `${candidate.episodes} history round${candidate.episodes === 1 ? '' : 's'}`;
  const champLabel = input.championVersion !== null ? `v${input.championVersion}` : 'the champion';
  const cRpe = candidate.returnPerEpisode ?? 0;
  const hRpe = champion?.returnPerEpisode ?? 0;
  const bothFew = candidate.trades < minTrades && (!champion || champion.trades < minTrades);
  const bothZero = !!champion && Math.abs(cRpe) < 1e-6 && Math.abs(hRpe) < 1e-6;
  if (bothFew || bothZero) {
    const what = champion ? `v${input.version} made ${candidate.trades} trade${candidate.trades === 1 ? '' : 's'} and ${champLabel} ${champion.trades}` : `v${input.version} made ${candidate.trades} trade${candidate.trades === 1 ? '' : 's'}`;
    return {
      decision: 'inconclusive',
      reason: `Inconclusive: ${what} on ${rounds}${bothZero && !bothFew ? ` and both earned ${signed(cRpe)} per round` : ''} — nothing to compare yet.`,
    };
  }
  if (candidate.trades < minTrades) {
    return {
      decision: 'rejected',
      reason: `v${input.version} made only ${candidate.trades} trade${candidate.trades === 1 ? '' : 's'} on ${rounds} (at least ${minTrades} needed to judge it); ${champLabel} earned ${signed(hRpe)} per round with ${champion!.trades} trades.`,
    };
  }
  const own = `${figures(`v${input.version}`, candidate)}, ${signed(cRpe)} per round over ${rounds}`;
  if (!champion) {
    if (cRpe >= MIN_HISTORY_IMPROVEMENT) {
      const text = `History replay: ${own} — no champion figures to compare with.`;
      return input.shadowChallenger ? { decision: 'shadow', reason: `${text} Shadowing live before promotion.` } : { decision: 'promote', reason: text };
    }
    return { decision: 'rejected', reason: `History replay: ${own} — it does not earn at least ${signed(MIN_HISTORY_IMPROVEMENT)} per round on its own.` };
  }
  const threshold = historyImprovementThreshold(hRpe, input.marginPct);
  const versus = `${figures(champLabel, champion)}, ${signed(hRpe)} per round`;
  if (cRpe >= threshold) {
    const text = `History replay ${signed(cRpe)} vs ${signed(hRpe)} per round over ${rounds} (${figures(`v${input.version}`, candidate)}; ${versus}).`;
    return input.shadowChallenger ? { decision: 'shadow', reason: `${text} Shadowing live before promotion.` } : { decision: 'promote', reason: text };
  }
  return {
    decision: 'rejected',
    reason: `History replay ${signed(cRpe)} per round does not beat the champion's ${signed(hRpe)} by ${input.marginPct} % (needs ≥ ${signed(threshold)}) over ${rounds} (${figures(`v${input.version}`, candidate)}; ${versus}).`,
  };
}

/** Decision after shadowing: the shadow mean must beat the champion's live mean over the same steps by margin/2. */
export function decideAfterShadow(input: {
  shadowMean: number | null;
  championMean: number | null;
  marginPct: number;
}): { decision: 'promote' | 'rejected'; reason: string } {
  const { shadowMean, championMean } = input;
  const half = input.marginPct / 2;
  if (shadowMean === null) return { decision: 'rejected', reason: 'The challenger earned no rewards while shadowing.' };
  if (championMean === null) return { decision: 'promote', reason: `Shadow reward ${fmt(shadowMean)}; the champion has no rewards on the same steps.` };
  if (beats(shadowMean, championMean, half)) {
    return { decision: 'promote', reason: `Shadow reward ${fmt(shadowMean)} vs champion ${fmt(championMean)} on the same live steps.` };
  }
  return {
    decision: 'rejected',
    reason: `Shadow reward ${fmt(shadowMean)} does not beat the champion's ${fmt(championMean)} by ${half}% on the same live steps.`,
  };
}

/** Aggregates per-step totals (null = not rewarded). */
export function summarizeTotals(totals: readonly (number | null)[]): {
  meanReward: number | null;
  steps: number;
  positiveRate: number | null;
  totalReward: number;
} {
  const rewarded = totals.filter((t): t is number => typeof t === 'number' && Number.isFinite(t));
  const total = rewarded.reduce((a, b) => a + b, 0);
  const steps = rewarded.length;
  return {
    meanReward: steps ? Math.round((total / steps) * 1e6) / 1e6 : null,
    steps,
    positiveRate: steps ? Math.round((rewarded.filter((t) => t > 0).length / steps) * 1e6) / 1e6 : null,
    totalReward: Math.round(total * 1e6) / 1e6,
  };
}
