import type { LiveBet, LiveConfig, LiveMarketCheck, LiveRunState } from '../../../shared/reinforce';
import { policyChecks } from './decision';

/**
 * SPEC-PHASE3.md §22.2 — learn from BETS, not from seconds. A trading run reviews its champion after every N settled
 * bets (default 10) instead of every few hundred observations, and every M settled bets (default 3) the judge model
 * checks the bets against the wider market (the candles, 24 h move, funding, fear/greed and news the data sources put
 * under `context`). The checks are notes for the next review; one that finds the bets clearly hurt by the market asks
 * for the review to start early.
 */

export const BETS_MAX = 40;
export const MARKET_CHECKS_MAX = 12;
export const DEFAULT_REVIEW_EVERY_TRADES = 10;
export const DEFAULT_MARKET_CHECK_EVERY_TRADES = 3;
/** a review the market check asked for still needs this many settled bets */
export const MIN_BETS_FOR_EARLY_REVIEW = 3;

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function clip(s: string, n: number): string {
  const t = s.replace(/\s+/g, ' ').trim();
  return t.length > n ? `${t.slice(0, n - 1)}…` : t;
}

function numeric(v: unknown): number | null {
  if (typeof v === 'number') return Number.isFinite(v) ? v : null;
  if (typeof v === 'string' && v.trim() && /^[-+]?\d*\.?\d+(e[-+]?\d+)?$/i.test(v.trim())) {
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  }
  return null;
}

function compact(n: number): string {
  if (n === 0) return '0';
  const a = Math.abs(n);
  if (a >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (a >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (a >= 1000) return n.toFixed(0);
  if (a >= 1) return String(Math.round(n * 100) / 100);
  return String(Number(n.toPrecision(3)));
}

function signedPct(n: number): string {
  return `${n >= 0 ? '+' : ''}${n.toFixed(2)} %`;
}

/** The cadence a run uses: undefined config values default by objective (trading → 10 / 3), null = off. */
export function tradeCadence(cfg: LiveConfig, trading: boolean): { reviewEvery: number | null; checkEvery: number | null } {
  const pick = (v: number | null | undefined, fallback: number) => (v === undefined ? (trading ? fallback : null) : v === null ? null : v >= 1 ? Math.floor(v) : null);
  return { reviewEvery: pick(cfg.learnEveryTrades, DEFAULT_REVIEW_EVERY_TRADES), checkEvery: pick(cfg.marketCheckEveryTrades, DEFAULT_MARKET_CHECK_EVERY_TRADES) };
}

/**
 * OHLC candles ([time, open, high, low, close, …] rows — the layout Binance / OKX / most kline APIs use) as one line:
 * the move over the window, its range and the last five candles. Null when the rows are not candles.
 */
export function candleSummary(rows: unknown[]): string | null {
  const candles: { t: number; o: number; h: number; l: number; c: number }[] = [];
  for (const r of rows) {
    if (!Array.isArray(r) || r.length < 5) return null;
    const [t, o, h, l, c] = r.slice(0, 5).map(numeric);
    if (t === null || o === null || h === null || l === null || c === null || o <= 0 || h < l) return null;
    candles.push({ t, o, h, l, c });
  }
  if (candles.length < 2) return null;
  candles.sort((a, b) => a.t - b.t);
  const first = candles[0];
  const last = candles[candles.length - 1];
  const high = Math.max(...candles.map((k) => k.h));
  const low = Math.min(...candles.map((k) => k.l));
  const k5 = candles[Math.max(0, candles.length - 5)];
  return `${candles.length} candles ${signedPct(((last.c - first.o) / first.o) * 100)} (range ${(((high - low) / first.o) * 100).toFixed(2)} %, last ${Math.min(5, candles.length)} ${signedPct(((last.c - k5.o) / k5.o) * 100)}), close ${compact(last.c)}`;
}

/** The wider market of an observation (its `context`) as one compact line for the reviews. */
export function summarizeMarket(observation: unknown): string {
  const context = isPlainObject(observation) ? observation.context : null;
  if (!isPlainObject(context)) return '';
  const parts: string[] = [];
  for (const [key, value] of Object.entries(context)) {
    if (key.endsWith('_at')) continue;
    if (Array.isArray(value)) {
      const candles = candleSummary(value);
      if (candles) parts.push(`${key}: ${candles}`);
      continue;
    }
    if (isPlainObject(value)) {
      if (Array.isArray(value.headlines)) {
        const sentiment = numeric(value.sentiment);
        const summary = typeof value.summary === 'string' ? clip(value.summary, 160) : '';
        const titles = value.headlines
          .slice(0, 2)
          .map((h) => (isPlainObject(h) && typeof h.title === 'string' ? clip(h.title, 80) : null))
          .filter((t): t is string => t !== null);
        const lean = sentiment !== null ? `sentiment ${sentiment >= 0 ? '+' : ''}${sentiment}` : '';
        parts.push(`${key}: ${[lean, summary].filter(Boolean).join(' — ') || titles.join(' | ') || 'headlines'}`);
        continue;
      }
      const fields = Object.entries(value)
        .map(([k, v]) => {
          const n = numeric(v);
          if (n !== null) return `${k} ${compact(n)}`;
          return typeof v === 'string' && v.length <= 24 && v.trim() ? `${k} ${v}` : null;
        })
        .filter((x): x is string => x !== null)
        .slice(0, 5);
      if (fields.length) parts.push(`${key}: ${fields.join(', ')}`);
      continue;
    }
    const n = numeric(value);
    if (n !== null) parts.push(`${key} ${compact(n)}`);
  }
  return clip(parts.join(' · '), 900);
}

function flatSignals(signals: unknown): LiveBet['signals'] {
  const out: LiveBet['signals'] = {};
  if (!isPlainObject(signals)) return out;
  for (const [k, v] of Object.entries(signals).slice(0, 16)) {
    if (typeof v === 'number') out[clip(k, 40)] = Number.isFinite(v) ? Math.round(v * 1e4) / 1e4 : null;
    else if (typeof v === 'boolean' || v === null) out[clip(k, 40)] = v;
    else if (typeof v === 'string') out[clip(k, 40)] = clip(v, 40);
  }
  return out;
}

/** A champion decision that traded, as a bet record (reward filled in when it settles). */
export function betFromDecision(input: {
  seq: number;
  at: number;
  version: number;
  action: unknown;
  reasoning: string | null;
  signals: unknown;
  observation: unknown;
}): LiveBet {
  const a = isPlainObject(input.action) ? input.action : null;
  const side = a ? [a.side, a.outcome, a.choice, a.action].find((x) => typeof x === 'string' && x.trim()) : typeof input.action === 'string' ? input.action : null;
  return {
    seq: input.seq,
    at: input.at,
    version: input.version,
    side: typeof side === 'string' ? clip(side, 30) : null,
    amount: a && typeof a.amount === 'number' && Number.isFinite(a.amount) ? a.amount : null,
    reasoning: input.reasoning ? clip(input.reasoning, 240) : null,
    checks: (policyChecks(input.action) ?? []).filter((c) => c.ok === true).map((c) => c.rule),
    signals: flatSignals(input.signals),
    market: summarizeMarket(input.observation),
    reward: null,
    settledAt: null,
  };
}

export function pushBet(live: LiveRunState, bet: LiveBet): void {
  const bets = (live.bets ??= []);
  bets.push(bet);
  if (bets.length > BETS_MAX) bets.splice(0, bets.length - BETS_MAX);
}

/** Marks the bet of `seq` settled with its reward; returns it (null when it is not a recorded bet or already settled). */
export function settleBet(live: LiveRunState, seq: number, reward: number | null, at: number): LiveBet | null {
  const bet = (live.bets ?? []).find((b) => b.seq === seq);
  if (!bet || bet.settledAt !== null) return null;
  bet.reward = reward === null ? null : Math.round(reward * 1e6) / 1e6;
  bet.settledAt = at;
  return bet;
}

export function pushMarketCheck(live: LiveRunState, check: LiveMarketCheck): void {
  const checks = (live.marketChecks ??= []);
  checks.push(check);
  if (checks.length > MARKET_CHECKS_MAX) checks.splice(0, checks.length - MARKET_CHECKS_MAX);
}

function hhmm(at: number): string {
  return new Date(at).toISOString().slice(11, 19);
}

function rewardText(r: number | null): string {
  return r === null ? 'no reward' : r > 0 ? `won (reward ${r >= 0 ? '+' : ''}${r})` : r < 0 ? `lost (reward ${r})` : 'reward 0 (outcome not seen)';
}

/** One line per bet — the reviews' and the market check's view of what happened. */
export function betLine(b: LiveBet): string {
  const sig = Object.entries(b.signals)
    .slice(0, 6)
    .map(([k, v]) => `${k}=${v}`)
    .join(', ');
  return `${hhmm(b.at)} UTC v${b.version} ${b.side ?? '?'}${b.amount !== null ? ` $${b.amount}` : ''} — "${b.reasoning ?? 'no reason given'}"${sig ? ` [${sig}]` : ''}${b.market ? ` · market at entry: ${b.market}` : ''} → ${b.settledAt === null ? 'not settled yet' : rewardText(b.reward)}`;
}

// ───────────────────────────── the market check (judge model) ─────────────────────────────

export const MARKET_CHECK_SCHEMA = {
  type: 'object',
  properties: {
    regime: { type: 'string' },
    effect: { type: 'string', enum: ['helps', 'hurts', 'none', 'unclear'] },
    why: { type: 'string' },
    suggestion: { type: 'string' },
    reviewNow: { type: 'boolean' },
  },
  required: ['regime', 'effect', 'why', 'suggestion', 'reviewNow'],
} as const;

export function parseMarketCheck(value: unknown): Pick<LiveMarketCheck, 'regime' | 'effect' | 'why' | 'suggestion' | 'reviewNow'> {
  if (!isPlainObject(value)) throw new Error('the reply must be one JSON object');
  const regime = typeof value.regime === 'string' ? clip(value.regime, 240) : '';
  if (!regime) throw new Error('"regime" (one line on the market now) is required');
  const effect = typeof value.effect === 'string' && ['helps', 'hurts', 'none', 'unclear'].includes(value.effect) ? (value.effect as LiveMarketCheck['effect']) : null;
  if (!effect) throw new Error('"effect" must be one of helps, hurts, none, unclear');
  const why = typeof value.why === 'string' ? clip(value.why, 400) : '';
  return {
    regime,
    effect,
    why,
    suggestion: typeof value.suggestion === 'string' ? clip(value.suggestion, 300) : '',
    reviewNow: value.reviewNow === true && effect === 'hurts',
  };
}

export function buildMarketCheckPrompt(input: { mission: string | null; objective: string; recent: LiveBet[]; newest: number; marketNow: string }): { system: string; user: string } {
  const settled = input.recent.filter((b) => b.settledAt !== null);
  const wins = settled.filter((b) => (b.reward ?? 0) > 0).length;
  const newest = settled.slice(-input.newest);
  const older = settled.slice(0, Math.max(0, settled.length - input.newest));
  return {
    system:
      'You check a trading policy\'s latest bets against the wider market. Reply with ONLY one JSON object: {"regime": one line on the market now — trend and range of the candles, the 24 h move, funding, fear/greed, the news lean — with the numbers; "effect": "helps" | "hurts" | "none" | "unclear" — does that regime explain the wins and losses of the NEWEST bets (e.g. Up bets losing while the candles fall)?; "why": one or two sentences citing the numbers; "suggestion": one concrete rule the next review could test (e.g. "skip Up bets while the 15-candle move is below −0.30 %"), or "" when none; "reviewNow": true only when the newest bets are clearly hurt by the regime and waiting for more bets would lose money}. A handful of bets proves little: say "unclear" rather than invent a pattern, and never suggest more trading just to have more bets.',
    user: [
      input.mission ? `Mission: ${clip(input.mission, 600)}` : `Objective: ${clip(input.objective, 400)}`,
      `Newest ${newest.length} settled bet${newest.length === 1 ? '' : 's'} (oldest first):`,
      ...newest.map((b, i) => `${i + 1}. ${betLine(b)}`),
      older.length ? `Earlier settled bets (context):\n${older.map((b) => `- ${betLine(b)}`).join('\n')}` : '',
      `Record of these ${settled.length} settled bets: ${wins} won, ${settled.length - wins} lost or 0.`,
      `Market now: ${input.marketNow || 'no context data in the observations'}`,
    ]
      .filter(Boolean)
      .join('\n'),
  };
}

export function marketCheckLine(c: LiveMarketCheck): string {
  return `${hhmm(c.at)} UTC (${c.bets} bets, ${c.wins} won): ${c.regime} — effect on the bets: ${c.effect}${c.why ? ` (${c.why})` : ''}${c.suggestion ? ` Suggestion: ${c.suggestion}` : ''}`;
}

/** §22.2: the improve prompt's view of the bets since the last review and the market checks on them ('' when none). */
export function betsSection(bets: readonly LiveBet[], checks: readonly LiveMarketCheck[], reviewEvery: number | null): string {
  const settled = bets.filter((b) => b.settledAt !== null);
  if (!settled.length && !checks.length) return '';
  const wins = settled.filter((b) => (b.reward ?? 0) > 0).length;
  const total = settled.reduce((s, b) => s + (b.reward ?? 0), 0);
  const lines = [
    `# The bets since the last review (what happened)`,
    `${reviewEvery ? `This review runs after ${reviewEvery} settled bets. ` : ''}${settled.length} settled bet${settled.length === 1 ? '' : 's'}: ${wins} won, ${settled.length - wins} lost or scored 0, reward sum ${total >= 0 ? '+' : ''}${Math.round(total * 1e4) / 1e4}.`,
    ...settled.map((b) => `- ${betLine(b)}`),
    'Before changing anything, compare the winners with the losers: time in the round, price paid, the signals, the market at entry. Change the rules only where these bets AND the evidence agree; if nothing stands out, keep the champion\'s rules and say so in NOTES.md. Also decide per round whether HOLDING to settlement or SELLING EARLY would have been better (when the environment allows selling).',
  ];
  if (checks.length) lines.push('', '# Market checks since the last review (the judge model, every few bets)', ...checks.map((c) => `- ${marketCheckLine(c)}`));
  return lines.join('\n');
}

export function sanitizeBets(raw: unknown): LiveBet[] | undefined {
  if (!Array.isArray(raw)) return undefined;
  const out: LiveBet[] = [];
  for (const b of raw) {
    if (!isPlainObject(b) || typeof b.seq !== 'number' || typeof b.at !== 'number' || typeof b.version !== 'number') continue;
    out.push({
      seq: b.seq,
      at: b.at,
      version: b.version,
      side: typeof b.side === 'string' ? clip(b.side, 30) : null,
      amount: typeof b.amount === 'number' && Number.isFinite(b.amount) ? b.amount : null,
      reasoning: typeof b.reasoning === 'string' ? clip(b.reasoning, 240) : null,
      checks: Array.isArray(b.checks) ? b.checks.filter((c): c is string => typeof c === 'string').map((c) => clip(c, 80)).slice(0, 24) : [],
      signals: flatSignals(b.signals),
      market: typeof b.market === 'string' ? clip(b.market, 900) : '',
      reward: typeof b.reward === 'number' && Number.isFinite(b.reward) ? b.reward : null,
      settledAt: typeof b.settledAt === 'number' ? b.settledAt : null,
    });
  }
  return out.slice(-BETS_MAX);
}

export function sanitizeMarketChecks(raw: unknown): LiveMarketCheck[] | undefined {
  if (!Array.isArray(raw)) return undefined;
  const out: LiveMarketCheck[] = [];
  for (const c of raw) {
    if (!isPlainObject(c) || typeof c.at !== 'number') continue;
    try {
      const parsed = parseMarketCheck(c);
      out.push({
        at: c.at,
        bets: typeof c.bets === 'number' ? c.bets : 0,
        wins: typeof c.wins === 'number' ? c.wins : 0,
        ...parsed,
        reviewNow: c.reviewNow === true,
        model: typeof c.model === 'string' ? clip(c.model, 120) : '',
      });
    } catch {
      // a stored check that no longer parses is dropped
    }
  }
  return out.slice(-MARKET_CHECKS_MAX);
}
