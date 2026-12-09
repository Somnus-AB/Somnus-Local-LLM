import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import type { LiveOutcomeLag } from '../../src/shared/reinforce';
import { sanitizeEvidence } from '../../src/server/reinforce/live/config';
import {
  JsonLineChild,
  OUTCOME_LAG_MIN_ROUNDS,
  RewarderProcess,
  activeHarnessPids,
  declaredRewardDelaySteps,
  describeReferenceRewardDelay,
  killAllHarnessProcesses,
  REFERENCE_TEMPLATE_STAMP,
  referenceRewardDelayOf,
  referenceRewardInputOf,
  referenceRewardOutdated,
  renderReferenceReward,
  runEvidence,
  type HistoryEntry,
} from '../../src/server/reinforce/live/harness';
import { harnessEnv, harnessScript, resolveInterpreter, type LiveRuntime } from '../../src/server/reinforce/live/paths';
import { writeFile } from './live-fixtures';

/**
 * SPEC-PHASE3.md §21.8 — rewards wait for the real outcome; the rewarder keeps the window:
 * - the evidence harness (Python and Node) measures the OUTCOME LAG (episode's last observation → the observation
 *   revealing its outcome), skipping reveals after a feed gap and lags longer than 6 episodes;
 * - the reference reward's delay covers one episode plus that lag (one more episode while it is not measured);
 * - a decision 124 s into a round whose outcome is revealed 645 s later earns 1/price − 1 with the new delay (0 with the
 *   old one-round delay);
 * - the live rewarder protocol caches observations by seq: cached entries are filled in, the cache is pruned below the
 *   window, a missing seq is a `cache_miss`, and `RewarderProcess` writes about one observation per step.
 * The engine-level checks (the blind watch, `cached: true` from the live loop) are in live-evidence.test.ts.
 */

let root: string;
const available: Record<LiveRuntime, boolean> = {
  python: await resolveInterpreter('python', os.tmpdir()).then(() => true, () => false),
  node: await resolveInterpreter('node', os.tmpdir()).then(() => true, () => false),
};

beforeAll(() => {
  root = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-live-reward-lag-'));
});

afterEach(() => {
  vi.restoreAllMocks();
});

afterAll(async () => {
  expect(activeHarnessPids()).toEqual([]);
  await killAllHarnessProcesses();
  fs.rmSync(root, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
});

// ───────────────────────────── fixtures ─────────────────────────────

/** The paper-desk measurement: outcomes revealed 146–451 s after a round ends (p50 371, p95 422). */
const DESK_LAG: LiveOutcomeLag = { p50: 371, p95: 422, max: 451, n: 40 };

/** A minimal history adapter for observations `{ round: { slug, elapsed, price_up, chg_pct }, rounds: [{ slug, outcome }] }`. */
function adapterSource(runtime: LiveRuntime): string {
  if (runtime === 'python') {
    return [
      'SIDES = ["Up", "Down"]',
      'EPISODE_SECONDS = 300',
      '',
      '',
      'def history_episodes(path):',
      '    return iter(())',
      '',
      '',
      'def live_row(observation):',
      '    r = observation.get("round") if isinstance(observation, dict) else None',
      '    if not isinstance(r, dict) or "elapsed" not in r:',
      '        return None',
      '    up = r.get("price_up")',
      '    return {"elapsed": r["elapsed"], "signals": {"chg_pct": r.get("chg_pct", 0)}, "price": {"Up": up, "Down": round(1 - up, 3) if isinstance(up, (int, float)) else None}}',
      '',
      '',
      'def live_episode_id(observation):',
      '    r = observation.get("round") if isinstance(observation, dict) else None',
      '    return r.get("slug") if isinstance(r, dict) else None',
      '',
      '',
      'def live_outcome(observation):',
      '    rounds = observation.get("rounds") if isinstance(observation, dict) else None',
      '    if not rounds:',
      '        return None',
      '    last = rounds[-1]',
      '    return (last.get("slug"), last.get("outcome")) if last.get("outcome") in SIDES else None',
      '',
    ].join('\n');
  }
  return [
    "export const SIDES = ['Up', 'Down'];",
    'export const EPISODE_SECONDS = 300;',
    'export async function* historyEpisodes() {}',
    'export function liveRow(observation) {',
    '  const r = observation && observation.round;',
    "  if (!r || typeof r.elapsed !== 'number') return null;",
    "  const up = typeof r.price_up === 'number' ? r.price_up : null;",
    '  return { elapsed: r.elapsed, signals: { chg_pct: r.chg_pct ?? 0 }, price: { Up: up, Down: up === null ? null : Math.round((1 - up) * 1000) / 1000 } };',
    '}',
    'export function liveEpisodeId(observation) {',
    '  return observation && observation.round ? observation.round.slug ?? null : null;',
    '}',
    'export function liveOutcome(observation) {',
    '  const rounds = observation && observation.rounds;',
    '  if (!Array.isArray(rounds) || !rounds.length) return null;',
    '  const last = rounds[rounds.length - 1];',
    '  return SIDES.includes(last.outcome) ? [last.slug, last.outcome] : null;',
    '}',
    '',
  ].join('\n');
}

const ext = (runtime: LiveRuntime) => (runtime === 'python' ? 'py' : 'mjs');

/**
 * One observation per second, round k = seconds [300k, 300k + 299]. Reveals (the round appended to `rounds`):
 * r0 371 s, r1 146 s, r2 451 s after the round's last observation — measured; r3 400 s after, but right after a 39 s
 * feed gap — not measured; r4 1850 s after (more than 6 rounds: the app was off) — not measured.
 */
function lagObservationLines(): string[] {
  const startAt = 1_700_000_000_000;
  const lastOf = (k: number) => 300 * k + 299;
  const reveals = new Map<number, string>([
    [lastOf(0) + 371, 'r0'],
    [lastOf(1) + 146, 'r1'],
    [lastOf(2) + 451, 'r2'],
    [lastOf(3) + 400, 'r3'],
    [lastOf(4) + 1850, 'r4'],
  ]);
  const gap = { from: 1561, to: 1598 }; // r3's reveal at 1599 follows the gap
  const settled: { slug: string; outcome: string }[] = [];
  const lines: string[] = [];
  for (let s = 0; s <= lastOf(4) + 1850; s++) {
    if (s >= gap.from && s <= gap.to) continue;
    const revealed = reveals.get(s);
    if (revealed) settled.push({ slug: revealed, outcome: Number(revealed.slice(1)) % 2 ? 'Down' : 'Up' });
    const k = Math.floor(s / 300);
    const observation = { round: { slug: `r${k}`, elapsed: s - 300 * k, chg_pct: 0.01, price_up: 0.55 }, rounds: settled.slice(-3) };
    lines.push(JSON.stringify({ seq: lines.length + 1, at: startAt + s * 1000, observation }));
  }
  return lines;
}

interface WireMessage {
  type?: string;
  history?: Record<string, unknown>[];
}

/** The `score` messages written to reward processes (spied on JsonLineChild.send). */
function scoreMessages(spy: { mock: { calls: unknown[][] } }): WireMessage[] {
  return spy.mock.calls.map(([m]) => m as WireMessage).filter((m) => m.type === 'score');
}

// ───────────────────────────── the delay (pure) ─────────────────────────────

describe('reference reward delay (§21.8)', () => {
  it('covers one round plus the measured outcome lag (max(p95 + 60, max + 30)) plus 15 observations', () => {
    // the paper desk at one observation per second: 300 + max(482, 481) + 15
    const desk = referenceRewardDelayOf({ episodeSeconds: 300, intervalSeconds: 1, outcomeLag: DESK_LAG, fallbackSteps: 1 });
    expect(desk).toMatchObject({ delay: 797, lagSeconds: 482, measured: true });
    expect(describeReferenceRewardDelay(desk)).toBe(
      'one round of 300 s plus 482 s for its outcome — outcomes are revealed up to 451 s after a round ends (median 371 s), measured on 40 live rounds',
    );
    // a long tail: max + 30 wins over p95 + 60
    expect(referenceRewardDelayOf({ episodeSeconds: 300, intervalSeconds: 1, outcomeLag: { p50: 50, p95: 100, max: 300, n: 5 }, fallbackSteps: 1 })).toMatchObject({
      delay: 645,
      lagSeconds: 330,
    });
    // 5 s per observation
    expect(referenceRewardDelayOf({ episodeSeconds: 300, intervalSeconds: 5, outcomeLag: DESK_LAG, fallbackSteps: 1 }).delay).toBe(Math.ceil(782 / 5) + 15);
  });

  it('assumes up to one more round while fewer than 3 live rounds were measured, and keeps the delay in force without a round length', () => {
    const none = referenceRewardDelayOf({ episodeSeconds: 300, intervalSeconds: 1, outcomeLag: null, fallbackSteps: 1 });
    expect(none).toMatchObject({ delay: 615, lagSeconds: 300, measured: false });
    expect(describeReferenceRewardDelay(none)).toBe(
      'one round of 300 s plus up to one more round for its outcome to be revealed — the outcome lag is not measured on live rounds yet',
    );
    const few = referenceRewardDelayOf({
      episodeSeconds: 300,
      intervalSeconds: 1,
      outcomeLag: { p50: 900, p95: 900, max: 900, n: OUTCOME_LAG_MIN_ROUNDS - 1 },
      fallbackSteps: 1,
    });
    expect(few).toMatchObject({ delay: 615, measured: false });
    expect(describeReferenceRewardDelay(few)).toMatch(/the outcome lag is only 2 live rounds measured so far$/);
    expect(referenceRewardDelayOf({ episodeSeconds: 300, intervalSeconds: 5, outcomeLag: undefined, fallbackSteps: 1 }).delay).toBe(135);
    // no round length: the delay in force (clamped to 1–5000), nothing to describe
    const fallback = referenceRewardDelayOf({ episodeSeconds: null, intervalSeconds: 1, outcomeLag: DESK_LAG, fallbackSteps: 40 });
    expect(fallback).toMatchObject({ delay: 40, lagSeconds: null, measured: false });
    expect(describeReferenceRewardDelay(fallback)).toBe('');
    expect(referenceRewardDelayOf({ episodeSeconds: null, intervalSeconds: 1, outcomeLag: null, fallbackSteps: 9000 }).delay).toBe(5000);
    expect(referenceRewardDelayOf({ episodeSeconds: 3600, intervalSeconds: 0.1, outcomeLag: null, fallbackSteps: 1 }).delay).toBe(5000);
  });

  it('reads the declared REWARD_DELAY_STEPS from a Python or Node reward module', async () => {
    expect(declaredRewardDelaySteps('import os\nREWARD_DELAY_STEPS = 797\nPLUS_RULE = "profit"\n')).toBe(797);
    expect(declaredRewardDelaySteps('export const REWARD_DELAY_STEPS = 315;\n')).toBe(315);
    expect(declaredRewardDelaySteps('const REWARD_DELAY_STEPS: number = 12;')).toBe(12);
    // a comment that mentions the name is not a declaration
    expect(declaredRewardDelaySteps('//   REWARD_DELAY_STEPS covers one whole episode = 5 minutes\n')).toBeNull();
    expect(declaredRewardDelaySteps('def reward(history, t):\n    return {}\n')).toBeNull();
    for (const runtime of ['python', 'node'] as const) {
      const rendered = await renderReferenceReward(runtime, { plusRule: 'profit', minusRule: 'loss', otherRules: [], delay: 797 });
      expect(declaredRewardDelaySteps(rendered.reward)).toBe(797);
    }
  });

  it('stores the measured lag on the evidence (sanitized; absent in older state)', () => {
    const base = { at: 1, sources: [], findings: [], reportPath: 'e.md', calibrationPath: 'c.json', signals: [], adapterOk: true, adapterDetail: '' };
    expect(sanitizeEvidence({ ...base, outcomeLag: DESK_LAG })?.outcomeLag).toEqual(DESK_LAG);
    expect(sanitizeEvidence({ ...base, outcomeLag: { p50: 1, p95: 2, max: 'x', n: 3 } })?.outcomeLag).toBeNull();
    expect(sanitizeEvidence({ ...base, outcomeLag: { p50: 1, p95: 2, max: 3, n: 0 } })?.outcomeLag).toBeNull();
    expect(sanitizeEvidence({ ...base, outcomeLag: null })?.outcomeLag).toBeNull();
    expect(sanitizeEvidence(base)).not.toHaveProperty('outcomeLag');
  });
});

describe('reference reward templates (§21.8)', () => {
  it.for(['python', 'node'] as const)('a render older than the templates is outdated; a current one — extended by a builder or not — and any other reward are not (%s)', async (runtime) => {
    const input = { plusRule: 'profit', minusRule: 'loss', otherRules: ['overtrading'], delay: 797 };
    const fresh = (await renderReferenceReward(runtime, input)).reward;
    const comment = runtime === 'python' ? '#' : '//';
    // the stamp is the last line: the hash of both templates
    expect(fresh.trimEnd().split('\n').pop()).toMatch(new RegExp(`^${comment} ${REFERENCE_TEMPLATE_STAMP}: [0-9a-f]{16}$`));
    expect(referenceRewardInputOf(fresh)).toEqual(input);
    expect(await referenceRewardOutdated(runtime, fresh)).toBe(false);
    expect(await referenceRewardOutdated(runtime, fresh.replace(/\n/g, '\r\n'))).toBe(false);
    // a builder extends the current render (the stamp stays): kept
    const extended = `${fresh}${runtime === 'python' ? '\n\ndef overtrading(history, t):\n    return 0.0\n' : '\nexport function overtrading() { return 0; }\n'}`;
    expect(await referenceRewardOutdated(runtime, extended)).toBe(false);
    // rendered from other templates: a different stamp, or (renders before the stamp existed) different text
    expect(await referenceRewardOutdated(runtime, fresh.replace(/: [0-9a-f]{16}\n$/, ': 0123456789abcdef\n'))).toBe(true);
    const unstamped = fresh.replace(new RegExp(`${comment} ${REFERENCE_TEMPLATE_STAMP}: [0-9a-f]+\\n$`), '');
    expect(await referenceRewardOutdated(runtime, unstamped)).toBe(false);
    const older = unstamped.replace('Reference reward: the SETTLED RETURN', 'Reference reward (older template): the SETTLED RETURN');
    expect(older).not.toBe(unstamped);
    expect(referenceRewardInputOf(older)).toEqual(input);
    expect(await referenceRewardOutdated(runtime, older)).toBe(true);
    // not a reference reward: never outdated
    const own = runtime === 'python' ? 'REWARD_DELAY_STEPS = 5\n\ndef reward(history, t):\n    return {"breakdown": {}}\n' : 'export const REWARD_DELAY_STEPS = 5;\nexport function reward() { return { breakdown: {} }; }\n';
    expect(referenceRewardInputOf(own)).toBeNull();
    expect(await referenceRewardOutdated(runtime, own)).toBe(false);
  });
});

// ───────────────────────────── the real harness ─────────────────────────────

describe.for(['python', 'node'] as const)('outcome lag & reward window (%s)', (runtime) => {
  let dir: string;
  let adapter: string;

  beforeAll(() => {
    if (!available[runtime]) return;
    dir = path.join(root, runtime);
    adapter = path.join(dir, `history_adapter.${ext(runtime)}`);
    writeFile(adapter, adapterSource(runtime));
  });

  it.skipIf(!available[runtime])('the evidence measures how long outcomes take to be revealed — not across a feed gap, not beyond 6 episodes', async () => {
    const observations = path.join(dir, 'observations.jsonl');
    const lines = lagObservationLines();
    fs.writeFileSync(observations, `${lines.join('\n')}\n`);
    const outJson = path.join(dir, 'calibration.json');
    const outMd = path.join(dir, 'evidence.md');
    const res = await runEvidence({ runtime, workspace: dir, adapterFile: adapter, history: [], observationsFile: observations, outJson, outMd, timeoutMs: 120_000 });
    expect(res.error).toBeNull();
    expect(res.adapterOk).toBe(true);
    // r0 371 s, r1 146 s, r2 451 s; r3 (after the gap) and r4 (1850 s > 6 × 300 s) are not measured
    expect(res.outcomeLag).toEqual({ p50: 371, p95: 443, max: 451, n: 3 });
    const finding = "Outcomes are revealed 146–451 s after an episode's last observation (median 371 s, n = 3) — rewards must wait that long.";
    expect(res.findings).toContain(finding);
    expect(res.findings[0]).not.toBe(finding);
    expect(fs.readFileSync(outMd, 'utf8')).toContain(finding);
    // bare observations carry no time: no lag, no finding
    const bare = path.join(dir, 'bare.jsonl');
    fs.writeFileSync(bare, `${lines.map((l) => JSON.stringify((JSON.parse(l) as { observation: unknown }).observation)).join('\n')}\n`);
    const untimed = await runEvidence({ runtime, workspace: dir, adapterFile: adapter, history: [], observationsFile: bare, outJson, outMd, timeoutMs: 120_000 });
    expect(untimed.adapterOk).toBe(true);
    expect(untimed.outcomeLag).toBeNull();
    expect(untimed.findings.some((f) => f.startsWith('Outcomes are revealed'))).toBe(false);
    // two measured rounds are reported but make no finding yet
    const two = path.join(dir, 'two.jsonl');
    fs.writeFileSync(two, `${lines.slice(0, 900).join('\n')}\n`);
    const early = await runEvidence({ runtime, workspace: dir, adapterFile: adapter, history: [], observationsFile: two, outJson, outMd, timeoutMs: 120_000 });
    expect(early.outcomeLag).toMatchObject({ p50: 258.5, max: 371, n: 2 });
    expect(Math.abs(early.outcomeLag!.p95 - 359.75)).toBeLessThanOrEqual(0.051);
    expect(early.findings.some((f) => f.startsWith('Outcomes are revealed'))).toBe(false);
  }, 120_000);

  it.skipIf(!available[runtime])('a decision 124 s into a round whose outcome is revealed 645 s later earns 1/price − 1 with the new delay (0 with one round + 15)', async () => {
    const live = path.join(dir, 'live');
    fs.mkdirSync(live, { recursive: true });
    fs.copyFileSync(adapter, path.join(live, path.basename(adapter)));
    const delay = referenceRewardDelayOf({ episodeSeconds: 300, intervalSeconds: 1, outcomeLag: DESK_LAG, fallbackSteps: 1 }).delay;
    expect(delay).toBe(797);
    const rendered = await renderReferenceReward(runtime, { plusRule: 'profit', minusRule: 'loss', otherRules: [], delay });
    const rewardFile = path.join(live, `reward.${ext(runtime)}`);
    writeFile(rewardFile, rendered.reward);
    // one observation per second; the decision buys Up at 0.6 at second 424 (r1, elapsed 124); r0's result shows at 900,
    // r1's (Up) at 424 + 645 = 1069 — 470 s after r1 ended
    const decisionAt = 424;
    const settled: { slug: string; outcome: string }[] = [];
    const history: HistoryEntry[] = [];
    for (let s = 0; s <= decisionAt + delay; s++) {
      if (s === 900) settled.push({ slug: 'r0', outcome: 'Down' });
      if (s === decisionAt + 645) settled.push({ slug: 'r1', outcome: 'Up' });
      const k = Math.floor(s / 300);
      history.push({
        seq: s + 1,
        observation: { round: { slug: `r${k}`, elapsed: s - 300 * k, chg_pct: 0.02, price_up: 0.6 }, rounds: settled.slice(-3), pad: 'x'.repeat(200) },
        action: s === decisionAt ? { action: 'BUY', side: 'Up', traded: true } : { action: 'HOLD', traded: false },
      });
    }
    const rules = [
      { id: 'profit', sign: '+' as const, weight: 1 },
      { id: 'loss', sign: '-' as const, weight: 1 },
    ];
    // the window the engine hands the rewarder for history[idx]: 64 before, `d` after
    const windowOf = (idx: number, d: number) => {
      const start = Math.max(0, idx - 64);
      return { history: history.slice(start, idx + d + 1), t: idx - start };
    };
    const sends = vi.spyOn(JsonLineChild.prototype, 'send');
    const rewarder = new RewarderProcess({ runtime, workspace: live, rewardFile, cacheObservations: true });
    try {
      await rewarder.start();
      expect(rewarder.declaredDelay).toBe(797);
      const hold = await rewarder.score({ ...windowOf(decisionAt - 1, delay), rules, missing: 'zero' });
      expect(hold.total).toBe(0);
      const win = await rewarder.score({ ...windowOf(decisionAt, delay), rules, missing: 'zero' });
      expect(win.total).toBeCloseTo(1 / 0.6 - 1, 5);
      expect(win.breakdown).toEqual({ profit: expect.closeTo(1 / 0.6 - 1, 5), loss: 0 });
      // the old delay (one round + 15 = 315) ends the window before the outcome is revealed: 0
      const short = await rewarder.score({ ...windowOf(decisionAt, 315), rules, missing: 'zero' });
      expect(short.total).toBe(0);
      // the second window went out as one new observation, the rest by seq; the third only by seq
      const scores = scoreMessages(sends);
      expect(scores).toHaveLength(3);
      expect(scores[0].history!.every((e) => 'observation' in e)).toBe(true);
      expect(scores[1].history!.filter((e) => 'observation' in e).map((e) => e.seq)).toEqual([decisionAt + delay + 1]);
      expect(scores[1].history!.filter((e) => e.cached === true)).toHaveLength(64 + delay);
      expect(scores[2].history!.every((e) => e.cached === true)).toBe(true);
    } finally {
      await rewarder.stop();
    }
  }, 120_000);

  it.skipIf(!available[runtime])('the rewarder fills cached entries from its cache, prunes below the window and reports a missing seq', async () => {
    const work = path.join(dir, 'cache');
    fs.mkdirSync(work, { recursive: true });
    // the probe sees full entries: `seen` counts observations whose v is 10 × seq, `acted` actions whose n is the seq
    const probe = path.join(work, `reward.${ext(runtime)}`);
    writeFile(
      probe,
      runtime === 'python'
        ? [
            'def reward(history, t):',
            '    seen = sum(1 for e in history if isinstance(e.get("observation"), dict) and e["observation"].get("v") == e["seq"] * 10)',
            '    acted = sum(1 for e in history if isinstance(e.get("action"), dict) and e["action"].get("n") == e["seq"])',
            '    flagged = sum(1 for e in history if "cached" in e)',
            '    return {"breakdown": {"seen": seen, "acted": acted, "size": len(history), "flagged": flagged}}',
            '',
          ].join('\n')
        : [
            'export function reward(history, t) {',
            '  const seen = history.filter((e) => e.observation && e.observation.v === e.seq * 10).length;',
            '  const acted = history.filter((e) => e.action && e.action.n === e.seq).length;',
            "  const flagged = history.filter((e) => 'cached' in e).length;",
            '  return { breakdown: { seen, acted, size: history.length, flagged } };',
            '}',
            '',
          ].join('\n'),
    );
    const interpreter = await resolveInterpreter(runtime, work);
    const child = new JsonLineChild('Reward function', interpreter.file, [...interpreter.args, harnessScript(runtime, 'rewarder'), '--reward', probe], {
      cwd: work,
      env: harnessEnv(interpreter, { LOCALCLAUDE_WORKSPACE: work, LOCALCLAUDE_ACTION_MODE: 'shadow' }),
    });
    const rules = ['seen', 'acted', 'size', 'flagged'].map((id) => ({ id, sign: '+', weight: 1 }));
    const full = (seq: number) => ({ seq, observation: { v: seq * 10, book: 'x'.repeat(100) }, action: { n: seq } });
    const cached = (seq: number) => ({ seq, action: { n: seq }, cached: true });
    let counter = 0;
    const ask = async (history: unknown[]) => {
      const seq = ++counter;
      const reply = child.waitFor((m) => m.seq === seq && (m.type === 'reward' || m.type === 'error'), 30_000, 'a reward');
      child.send({ type: 'score', seq, t: 0, history, rules, missing: 'zero' });
      return reply;
    };
    try {
      await child.waitFor((m) => m.type === 'ready', 60_000, '"ready"');
      expect((await ask([1, 2, 3, 4, 5].map(full))).raw).toEqual({ seen: 5, acted: 5, size: 5, flagged: 0 });
      // 3–5 from the cache, 6–7 new: the reward function still sees five full entries (no `cached` key left)
      expect((await ask([cached(3), cached(4), cached(5), full(6), full(7)])).raw).toEqual({ seen: 5, acted: 5, size: 5, flagged: 0 });
      // seqs 1–2 were pruned with that window (its lowest seq was 3)
      const miss = await ask([cached(2), cached(3)]);
      expect(miss).toMatchObject({ type: 'error', code: 'cache_miss', missing: [2] });
      expect(String(miss.message)).toMatch(/seq 2 were never sent/);
      // everything the window still needs is there
      expect((await ask([3, 4, 5, 6, 7].map(cached))).raw).toEqual({ seen: 5, acted: 5, size: 5, flagged: 0 });
      // a full entry replaces the cached observation of its seq
      expect((await ask([{ seq: 7, observation: { v: 1 }, action: { n: 7 } }])).raw).toEqual({ seen: 0, acted: 1, size: 1, flagged: 0 });
      expect((await ask([cached(7)])).raw).toEqual({ seen: 0, acted: 1, size: 1, flagged: 0 });
    } finally {
      child.send({ type: 'shutdown' });
      child.endInput();
      if (!(await child.waitExit(5000))) await child.kill();
    }
  }, 120_000);

  it.skipIf(!available[runtime])('RewarderProcess writes about one observation per step, starts over with a restarted process and resends a window the process lost', async () => {
    const work = path.join(dir, 'process');
    fs.mkdirSync(work, { recursive: true });
    const probe = path.join(work, `reward.${ext(runtime)}`);
    writeFile(
      probe,
      runtime === 'python'
        ? 'def reward(history, t):\n    return {"breakdown": {"seen": sum(1 for e in history if len(e["observation"]["book"]) == 20000)}}\n'
        : 'export function reward(history, t) {\n  return { breakdown: { seen: history.filter((e) => e.observation.book.length === 20000).length } };\n}\n',
    );
    // ~20 KB observations like the paper desk's order books
    const observations = new Map<number, unknown>();
    const obs = (seq: number) => {
      if (!observations.has(seq)) observations.set(seq, { seq, book: String(seq % 10).repeat(20000) });
      return observations.get(seq);
    };
    const windowOf = (last: number, size: number): HistoryEntry[] => {
      const out: HistoryEntry[] = [];
      for (let s = Math.max(1, last - size + 1); s <= last; s++) out.push({ seq: s, observation: obs(s), action: { n: s } });
      return out;
    };
    const rules = [{ id: 'seen', sign: '+' as const, weight: 1 }];
    const scores: { full: number; cached: number; bytes: number }[] = [];
    const original = JsonLineChild.prototype.send;
    vi.spyOn(JsonLineChild.prototype, 'send').mockImplementation(function (this: JsonLineChild, msg: Record<string, unknown>) {
      if (msg.type === 'score' && Array.isArray(msg.history)) {
        const h = msg.history as Record<string, unknown>[];
        scores.push({ full: h.filter((e) => 'observation' in e).length, cached: h.filter((e) => e.cached === true).length, bytes: JSON.stringify(msg).length });
      }
      return original.call(this, msg);
    });
    const rewarder = new RewarderProcess({ runtime, workspace: work, rewardFile: probe, cacheObservations: true });
    try {
      // a window of 100 slides one observation per step, like the live loop
      for (let last = 100; last < 110; last++) {
        const res = await rewarder.score({ history: windowOf(last, 100), t: 0, rules, missing: 'zero' });
        expect(res.total).toBe(100);
      }
      expect(scores[0]).toMatchObject({ full: 100, cached: 0 });
      expect(scores[0].bytes).toBeGreaterThan(2_000_000);
      for (const s of scores.slice(1)) {
        expect(s).toMatchObject({ full: 1, cached: 99 });
        // one 20 KB observation plus the small references — not the 2 MB window
        expect(s.bytes).toBeLessThan(25_000);
      }
      // the reward process dies: the restarted one gets the whole window again, then single observations
      const proc = (rewarder as unknown as { proc: JsonLineChild }).proc;
      await proc.kill();
      scores.length = 0;
      expect((await rewarder.score({ history: windowOf(110, 100), t: 0, rules, missing: 'zero' })).total).toBe(100);
      expect((await rewarder.score({ history: windowOf(111, 100), t: 0, rules, missing: 'zero' })).total).toBe(100);
      expect(scores.map((s) => s.full)).toEqual([100, 1]);
      // the process lacks an observation the engine believes it sent (it should never happen): the window goes in full once
      const record = (rewarder as unknown as { sentObservations: { bySeq: Map<number, unknown> } }).sentObservations.bySeq;
      record.set(112, obs(112));
      scores.length = 0;
      expect((await rewarder.score({ history: windowOf(112, 100), t: 0, rules, missing: 'zero' })).total).toBe(100);
      expect(scores.map((s) => [s.full, s.cached])).toEqual([
        [0, 100],
        [100, 0],
      ]);
      // and the cache works again afterwards
      scores.length = 0;
      expect((await rewarder.score({ history: windowOf(113, 100), t: 0, rules, missing: 'zero' })).total).toBe(100);
      expect(scores.map((s) => s.full)).toEqual([1]);
    } finally {
      await rewarder.stop();
    }
  }, 120_000);

  it.skipIf(!available[runtime])('callers without the cache option still send every observation', async () => {
    const work = path.join(dir, 'nocache');
    fs.mkdirSync(work, { recursive: true });
    const probe = path.join(work, `reward.${ext(runtime)}`);
    writeFile(
      probe,
      runtime === 'python' ? 'def reward(history, t):\n    return {"breakdown": {"size": len(history)}}\n' : 'export function reward(history, t) {\n  return { breakdown: { size: history.length } };\n}\n',
    );
    const sends = vi.spyOn(JsonLineChild.prototype, 'send');
    const rewarder = new RewarderProcess({ runtime, workspace: work, rewardFile: probe });
    try {
      const history = [1, 2, 3].map((seq) => ({ seq, observation: { seq }, action: null }));
      for (let i = 0; i < 2; i++) {
        expect((await rewarder.score({ history, t: 0, rules: [{ id: 'size', sign: '+', weight: 1 }], missing: 'zero' })).total).toBe(3);
      }
      expect(scoreMessages(sends).map((m) => m.history!.filter((e) => 'observation' in e).length)).toEqual([3, 3]);
    } finally {
      await rewarder.stop();
    }
  }, 60_000);
});
