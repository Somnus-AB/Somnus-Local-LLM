import { describe, expect, it } from 'vitest';
import type { LiveConfig, LiveRunState } from '../../src/shared/reinforce';
import {
  betFromDecision,
  betsSection,
  buildMarketCheckPrompt,
  candleSummary,
  parseMarketCheck,
  pushBet,
  sanitizeBets,
  sanitizeMarketChecks,
  settleBet,
  summarizeMarket,
  tradeCadence,
} from '../../src/server/reinforce/live/bets';

const kline = (t: number, o: number, h: number, l: number, c: number) => [t, String(o), String(h), String(l), String(c), '13.4', t + 59_999, '1125184.8', 2818];
const context = {
  binance_ticker: { priceChangePercent: '-3.202', lastPrice: '83503.72000000', volume: '19593.67', quoteVolume: '1659168081.14', count: 4730319 },
  binance_ticker_at: 1,
  binance_klines_1m: [kline(60_000, 100, 101, 99.5, 100.5), kline(120_000, 100.5, 100.6, 99, 99.2), kline(180_000, 99.2, 99.4, 98.8, 99)],
  fear_greed: { value: '71', value_classification: 'Greed' },
  news: { headlines: [{ title: 'Bitcoin slides as ETF outflows grow' }], sentiment: -0.4, summary: 'Outflows weigh on bitcoin.' },
  news_google: { headlines: [{ title: 'Which crypto will 10x?' }, { title: 'BTC holds 83k' }] },
};

function cfg(over: Partial<LiveConfig> = {}): LiveConfig {
  return { objective: 'x', rewardRules: [], ...over } as unknown as LiveConfig;
}

describe('§22.2 bets and market checks', () => {
  it('summarizes candles and the market context', () => {
    expect(candleSummary(context.binance_klines_1m)).toBe('3 candles -1.00 % (range 2.20 %, last 3 -1.00 %), close 99');
    expect(candleSummary([[1, 'a', 2, 3, 4]])).toBeNull();
    expect(candleSummary([1, 2, 3])).toBeNull();
    const text = summarizeMarket({ tick: {}, context });
    expect(text).toContain('binance_ticker: priceChangePercent -3.2, lastPrice 83504');
    expect(text).toContain('binance_klines_1m: 3 candles -1.00 %');
    expect(text).toContain('fear_greed: value 71, value_classification Greed');
    expect(text).toContain('news: sentiment -0.4 — Outflows weigh on bitcoin.');
    expect(text).toContain('news_google: Which crypto will 10x? | BTC holds 83k');
    expect(text).not.toContain('_at');
    expect(summarizeMarket({ tick: {} })).toBe('');
  });

  it('records, settles and renders bets', () => {
    const live = { bets: [] } as unknown as LiveRunState;
    const bet = betFromDecision({
      seq: 5,
      at: Date.UTC(2026, 9, 7, 11, 40, 5),
      version: 23,
      action: { action: 'BUY', side: 'Up', amount: 10, checks: [{ rule: 'Edge ≥ 0.15', ok: true }, { rule: 'Price ≤ 70¢', ok: null }] },
      reasoning: 'Edge 0.200 ≥ 0.15 and momentum aligns – buying Up for $10.00',
      signals: { edge_pct: 0.2, side: 'Up', nested: { a: 1 } },
      observation: { context },
    });
    expect(bet).toMatchObject({ side: 'Up', amount: 10, checks: ['Edge ≥ 0.15'], signals: { edge_pct: 0.2, side: 'Up' }, reward: null, settledAt: null });
    expect(bet.market).toContain('3 candles');
    pushBet(live, bet);
    expect(settleBet(live, 99, 1, 1)).toBeNull();
    expect(settleBet(live, 5, 1.1739, 1000)).toMatchObject({ reward: 1.1739, settledAt: 1000 });
    expect(settleBet(live, 5, 2, 2000)).toBeNull(); // settled once
    const section = betsSection(live.bets!, [], 10);
    expect(section).toContain('# The bets since the last review');
    expect(section).toContain('This review runs after 10 settled bets. 1 settled bet: 1 won, 0 lost or scored 0, reward sum +1.1739.');
    expect(section).toContain('11:40:05 UTC v23 Up $10 — "Edge 0.200 ≥ 0.15 and momentum aligns – buying Up for $10.00" [edge_pct=0.2, side=Up]');
    expect(section).toContain('→ won (reward +1.1739)');
    expect(section).toContain('SELLING EARLY');
    expect(betsSection([], [], 10)).toBe('');
    // stored state round-trips
    expect(sanitizeBets(JSON.parse(JSON.stringify(live.bets)))).toEqual(live.bets);
    expect(sanitizeBets('x')).toBeUndefined();
  });

  it('parses the judge reply and builds its prompt', () => {
    expect(() => parseMarketCheck({ regime: '', effect: 'hurts', why: '', suggestion: '', reviewNow: true })).toThrow(/regime/);
    expect(() => parseMarketCheck({ regime: 'down', effect: 'bad', why: '', suggestion: '', reviewNow: true })).toThrow(/effect/);
    // reviewNow only counts when the bets are hurt
    expect(parseMarketCheck({ regime: 'falling', effect: 'none', why: 'w', suggestion: '', reviewNow: true }).reviewNow).toBe(false);
    expect(parseMarketCheck({ regime: 'falling', effect: 'hurts', why: 'w', suggestion: 's', reviewNow: true }).reviewNow).toBe(true);
    const stored = sanitizeMarketChecks([{ at: 1, bets: 3, wins: 1, regime: 'falling', effect: 'hurts', why: 'w', suggestion: 's', reviewNow: true, model: 'm' }, { at: 2 }]);
    expect(stored).toEqual([{ at: 1, bets: 3, wins: 1, regime: 'falling', effect: 'hurts', why: 'w', suggestion: 's', reviewNow: true, model: 'm' }]);
    const bets = [1, 2, 3, 4].map((i) => ({ ...betFromDecision({ seq: i, at: i * 1000, version: 1, action: { side: i % 2 ? 'Up' : 'Down', traded: true }, reasoning: `r${i}`, signals: null, observation: null }), reward: i % 2 ? -1 : 0.5, settledAt: i * 2000 }));
    const p = buildMarketCheckPrompt({ mission: 'One bet per round.', objective: 'o', recent: bets, newest: 3, marketNow: 'binance_klines_1m: 15 candles -0.40 %' });
    expect(p.system).toContain('"reviewNow"');
    expect(p.user).toContain('Mission: One bet per round.');
    expect(p.user).toContain('Newest 3 settled bets (oldest first):');
    expect(p.user).toContain('Earlier settled bets (context):');
    expect(p.user).toContain('Record of these 4 settled bets: 2 won, 2 lost or 0.');
    expect(p.user).toContain('Market now: binance_klines_1m: 15 candles -0.40 %');
  });

  it('defaults the cadence by objective', () => {
    expect(tradeCadence(cfg(), true)).toEqual({ reviewEvery: 10, checkEvery: 3 });
    expect(tradeCadence(cfg(), false)).toEqual({ reviewEvery: null, checkEvery: null });
    expect(tradeCadence(cfg({ learnEveryTrades: 5, marketCheckEveryTrades: null }), true)).toEqual({ reviewEvery: 5, checkEvery: null });
    expect(tradeCadence(cfg({ learnEveryTrades: 20 }), false)).toEqual({ reviewEvery: 20, checkEvery: null });
  });
});

describe('§22.2 cadence config', () => {
  const FEED = { kind: 'http', url: 'http://127.0.0.1:1/api/state', everySeconds: 1 };
  it('parses learnEveryTrades / marketCheckEveryTrades (absent = default, null = off, 1–1000)', async () => {
    const { normalizeLiveConfig, sanitizeStoredLiveConfig } = await import('../../src/server/reinforce/live/config');
    const base = { objective: 'trade the desk', feed: FEED, rewardRules: [] };
    const plain = normalizeLiveConfig(base);
    expect('learnEveryTrades' in plain).toBe(false);
    expect('marketCheckEveryTrades' in plain).toBe(false);
    expect(normalizeLiveConfig({ ...base, learnEveryTrades: 10, marketCheckEveryTrades: null })).toMatchObject({ learnEveryTrades: 10, marketCheckEveryTrades: null });
    expect(() => normalizeLiveConfig({ ...base, learnEveryTrades: 0 })).toThrow(/learnEveryTrades/);
    expect(() => normalizeLiveConfig({ ...base, marketCheckEveryTrades: 2.5 })).toThrow(/marketCheckEveryTrades/);
    // stored (lenient) config drops a broken value instead of failing
    const stored = sanitizeStoredLiveConfig({ ...plain, learnEveryTrades: -3, marketCheckEveryTrades: 3 });
    expect(stored).not.toBeNull();
    expect(stored!.marketCheckEveryTrades).toBe(3);
    expect(stored!.learnEveryTrades).toBeUndefined();
  });
});

describe('recent steps with late rewards', () => {
  it('updates a step wherever it is in the list and never appends a duplicate', async () => {
    const { upsertRecentStep } = await import('../../src/server/reinforce/live/metrics');
    const step = (seq: number, reward: number | null = null) => ({ seq, at: seq, observation: '', action: '', reward, breakdown: [], policyVersion: 1, shadow: null, error: null, reasoning: null, signals: null }) as never;
    const list: { seq: number; reward: number | null }[] = [];
    for (let i = 1; i <= 200; i++) upsertRecentStep(list as never, step(i));
    upsertRecentStep(list as never, step(30, 1.5)); // 170 steps back — beyond the old 50-entry search
    expect(list).toHaveLength(200);
    expect(new Set(list.map((s) => s.seq)).size).toBe(200);
    expect(list.find((s) => s.seq === 30)!.reward).toBe(1.5);
    for (let i = 201; i <= 260; i++) upsertRecentStep(list as never, step(i));
    upsertRecentStep(list as never, step(5, 2)); // scrolled out long ago: not re-added
    expect(list[0].seq).toBe(61);
    expect(list.some((s) => s.seq === 5)).toBe(false);
    upsertRecentStep(list as never, step(259, 3));
    expect(list.at(-2)).toMatchObject({ seq: 259, reward: 3 });
    expect(list.map((s) => s.seq)).toEqual([...list.map((s) => s.seq)].sort((a, b) => a - b));
  });
});

describe('§22.2 cadence through the PATCH / stored-run validator (validate.ts)', () => {
  it('keeps, turns off, refuses and drops the bet counts like the engine config does', async () => {
    const { normalizeLiveConfig, sanitizeStoredLiveConfig } = await import('../../src/server/reinforce/validate');
    const base = normalizeLiveConfig({ objective: 'trade the desk', feed: { kind: 'poll_command', command: 'python feed.py' }, rewardRules: [] });
    expect('learnEveryTrades' in base).toBe(false);
    const set = normalizeLiveConfig({ learnEveryTrades: 10, marketCheckEveryTrades: 3 }, base);
    expect(set).toMatchObject({ learnEveryTrades: 10, marketCheckEveryTrades: 3 });
    // a later PATCH of something else keeps them; null turns one off
    expect(normalizeLiveConfig({ learnEveryMinutes: 180 }, set)).toMatchObject({ learnEveryTrades: 10, marketCheckEveryTrades: 3, learnEveryMinutes: 180 });
    expect(normalizeLiveConfig({ marketCheckEveryTrades: null }, set)).toMatchObject({ learnEveryTrades: 10, marketCheckEveryTrades: null });
    expect(() => normalizeLiveConfig({ learnEveryTrades: 0 }, set)).toThrow(/learnEveryTrades/);
    const stored = sanitizeStoredLiveConfig({ ...set, marketCheckEveryTrades: 'x' }, 'o');
    expect(stored.learnEveryTrades).toBe(10);
    expect('marketCheckEveryTrades' in stored).toBe(false);
  });
});
