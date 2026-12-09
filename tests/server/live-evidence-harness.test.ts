import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import {
  REFERENCE_REWARD_MARKER,
  activeHarnessPids,
  evidenceArgs,
  killAllHarnessProcesses,
  referenceRewardOtherRules,
  renderReferenceReward,
  runEvidence,
  runRewardTest,
  runScript,
} from '../../src/server/reinforce/live/harness';
import { harnessAsset, resolveInterpreter, type LiveRuntime } from '../../src/server/reinforce/live/paths';
import { EPISODE_SECONDS, historyAdapterFileName, historyAdapterSource, liveObservationLines, writeSyntheticHistory } from './live-evidence-fixtures';
import { writeFile } from './live-fixtures';

/**
 * SPEC-PHASE3.md §21.2 with the real Python and Node harness: the `evidence` script measures a synthetic history where
 * the signal's side wins 75 % after half the episode and the price lags by 0.10 — the findings must say so —, reports
 * a broken adapter, builds live episodes whose outcomes later observations reveal (and keeps only this run's rows with
 * --since); the engine-owned helper modules agree across runtimes; the rendered reference reward passes its own tests
 * through the real reward_test harness.
 */

let root: string;
const available: Record<LiveRuntime, boolean> = {
  python: await resolveInterpreter('python', os.tmpdir()).then(() => true, () => false),
  node: await resolveInterpreter('node', os.tmpdir()).then(() => true, () => false),
};

beforeAll(() => {
  root = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-live-evidence-'));
});

afterAll(async () => {
  await killAllHarnessProcesses();
  fs.rmSync(root, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
});

function lastJson(res: { result: Record<string, unknown> | null }): Record<string, unknown> {
  expect(res.result).not.toBeNull();
  return res.result!;
}

describe.for(['python', 'node'] as const)('evidence harness (%s)', (runtime) => {
  let dir: string;
  let history: string;
  let adapter: string;
  let observations: string;

  beforeAll(() => {
    if (!available[runtime]) return;
    dir = path.join(root, runtime);
    history = path.join(dir, 'history');
    writeSyntheticHistory(history, 300, 7);
    adapter = path.join(dir, historyAdapterFileName(runtime));
    writeFile(adapter, historyAdapterSource(runtime));
    const live = writeSyntheticHistory(path.join(dir, 'live-src'), 50, 99);
    observations = path.join(dir, 'observations.jsonl');
    fs.writeFileSync(observations, `${liveObservationLines(live).join('\n')}\n`);
  });

  it.skipIf(!available[runtime])('measures where the edge is: the signal side wins ~75 % after half the episode and is priced 0.65', async () => {
    const outJson = path.join(dir, 'calibration.json');
    const outMd = path.join(dir, 'evidence.md');
    const res = await runEvidence({
      runtime,
      workspace: dir,
      adapterFile: adapter,
      history: [
        { id: 'july', path: history },
        { id: 'missing', path: path.join(dir, 'does-not-exist') },
      ],
      observationsFile: observations,
      outJson,
      outMd,
      timeoutMs: 120_000,
    });
    expect(res.error).toBeNull();
    expect(res.ok).toBe(true);
    expect(res.adapterOk).toBe(true);
    expect(res.episodeSeconds).toBe(EPISODE_SECONDS);
    expect(res.sides).toEqual(['Up', 'Down']);
    expect(res.sources).toEqual([
      { id: 'july', episodes: 300, rows: 18_000 },
      { id: 'missing', episodes: 0, rows: 0 },
      { id: 'live', episodes: 49, rows: 3000 },
    ]);
    // the missing path is a soft problem: reported, the rest measured
    expect(res.adapterDetail).toMatch(/july: 300 episodes with outcomes, 18000 rows/);
    expect(res.adapterDetail).toMatch(/live: 3000 rows in 50 episodes from 3000 observations, 49 outcomes revealed, 49 episodes measured/);
    expect(res.adapterDetail).toMatch(/missing: path .*does-not-exist does not exist/);
    // the ranking: chg_pct carries the edge, noise does not
    expect(res.signals[0].name).toBe('chg_pct');
    expect(res.signals[0].lift).toBeGreaterThan(15);
    expect(res.signals.map((s) => s.name)).toEqual(['chg_pct', 'noise']);
    // noise has no significant bin: its lift is the (small) bin-aggregate one, not its luckiest cell
    expect(res.signals[1].lift).toBeLessThan(5);
    // the findings say so, with numbers and field names
    expect(res.findings[0]).toMatch(/^(Up|Down) won \d+ % of the 349 episodes with a known outcome \(july 300, live 49\)\.$/);
    const edge = res.findings.find((f) => f.startsWith('From 150 s on, when |chg_pct| is'));
    expect(edge).toBeDefined();
    expect(edge).toMatch(/the chg_pct side wins 7\d(?:–\d\d)? % but is priced 0\.65 → EV \+0\.\d\d(?:…\+0\.\d\d)? per \$ \(n \d+(?:–\d+)?; Up when chg_pct is above 0, Down below\)\.$/);
    expect(res.findings).toContainEqual(expect.stringMatching(/^Buying the price leader after 2\d0 s has EV \+0\.1\d per \$ .* — the leader is underpriced\.$/));
    expect(res.findings).toContainEqual(expect.stringMatching(/^noise show no edge: no \|value\| bin moves the win rate further from 50 % than chance would/));
    expect(res.findings.length).toBeLessThanOrEqual(12);
    for (const f of res.findings) expect(f.length).toBeLessThanOrEqual(300);
    // calibration.json: the table the policy reads
    const table = JSON.parse(fs.readFileSync(outJson, 'utf8')) as Record<string, unknown>;
    expect(table).toMatchObject({ episodeSeconds: EPISODE_SECONDS, sides: ['Up', 'Down'], minCellN: 30, episodes: 349 });
    expect(table.buckets).toEqual([0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300]);
    expect(typeof table.generatedAt).toBe('number');
    expect(table.sources).toEqual(res.sources);
    const signals = table.signals as Record<string, { edges: number[]; center: number; lift: number; cells: Record<string, { n: number; winRate: number; avgPrice?: number; ev?: number }> }>;
    expect(Object.keys(signals)).toEqual(['chg_pct', 'noise']);
    expect(signals.chg_pct.edges).toHaveLength(6);
    expect(signals.chg_pct.edges[0]).toBe(0);
    expect(signals.chg_pct.center).toBe(0);
    // a late cell of the strongest bin: ~75 % of 349 episodes' worth, priced 0.65 → EV ≈ +0.15
    const late = Object.entries(signals.chg_pct.cells).filter(([key, c]) => Number(key.split('|')[0]) >= 6 && c.n >= 30);
    expect(late.length).toBeGreaterThan(0);
    const strong = late.reduce((a, b) => (b[1].n > a[1].n ? b : a));
    expect(strong[1].winRate).toBeGreaterThan(65);
    expect(strong[1].avgPrice).toBeCloseTo(0.65, 2);
    expect(strong[1].ev).toBeGreaterThan(0.05);
    const price = (table.price as { cells: Record<string, { n: number; winRate: number; avgPrice: number; ev: number }> }).cells;
    expect(Object.keys(price).length).toBeGreaterThan(10);
    expect(price['9|6']).toMatchObject({ avgPrice: expect.closeTo(0.65, 2) });
    expect(price['9|6'].winRate).toBeGreaterThan(65);
    // evidence.md: tables + findings, under 24 KB
    const md = fs.readFileSync(outMd, 'utf8');
    expect(Buffer.byteLength(md, 'utf8')).toBeLessThanOrEqual(24 * 1024);
    expect(md).toContain('# Evidence measured by the run');
    expect(md).toContain('## Findings');
    expect(md).toContain(edge!);
    expect(md).toContain('## Signals ranked');
    expect(md).toContain('## Price calibration');
    expect(md).toContain('## chg_pct — win rate of the side it points to');
    expect(activeHarnessPids()).toEqual([]);
  }, 120_000);

  it.skipIf(!available[runtime])('reports a broken adapter (adapterOk false, the failing function named) and keeps the previous calibration', async () => {
    const outJson = path.join(dir, 'calibration.json');
    const before = fs.readFileSync(outJson, 'utf8');
    const broken = path.join(dir, 'broken', historyAdapterFileName(runtime));
    writeFile(broken, historyAdapterSource(runtime, { broken: true }));
    const res = await runEvidence({ runtime, workspace: dir, adapterFile: broken, history: [{ id: 'july', path: history }], observationsFile: observations, outJson, outMd: path.join(dir, 'evidence.md'), timeoutMs: 120_000 });
    expect(res.ok).toBe(true);
    expect(res.adapterOk).toBe(false);
    expect(res.error).toBeNull();
    expect(res.adapterDetail).toMatch(/july: 0 episodes with outcomes, 0 rows/);
    expect(res.adapterDetail).toMatch(/the history sources produced no episode with rows and an outcome/);
    expect(res.adapterDetail).toMatch(/history_?[eE]pisodes\(july\) raised on 1 call: .*cannot read the history/);
    expect(res.adapterDetail).toMatch(/kept the previous calibration\.json/);
    expect(fs.readFileSync(outJson, 'utf8')).toBe(before);
    expect(res.findings).toEqual(['No episode with a known outcome was found — nothing could be measured yet.']);
    // an adapter that does not even load
    const missing = await runEvidence({ runtime, workspace: dir, adapterFile: path.join(dir, 'nope', historyAdapterFileName(runtime)), history: [], observationsFile: null, outJson: path.join(dir, 'x.json'), outMd: path.join(dir, 'x.md'), timeoutMs: 60_000 });
    expect(missing.ok).toBe(false);
    expect(missing.adapterOk).toBe(false);
    expect(missing.error).toMatch(/^The history adapter failed to load: /);
  }, 120_000);

  it.skipIf(!available[runtime])('builds live episodes from observations whose outcomes later observations reveal, and --since keeps only this run\'s rows', async () => {
    const outJson = path.join(dir, 'live-only.json');
    const outMd = path.join(dir, 'live-only.md');
    const all = await runEvidence({ runtime, workspace: dir, adapterFile: adapter, history: [], observationsFile: observations, outJson, outMd, timeoutMs: 120_000 });
    expect(all.ok).toBe(true);
    expect(all.adapterOk).toBe(true);
    // 50 live rounds; the last one's outcome is never revealed
    expect(all.sources).toEqual([{ id: 'live', episodes: 49, rows: 3000 }]);
    expect(all.findings[0]).toMatch(/of the 49 episodes with a known outcome \(live 49\)/);
    // --since: rows recorded before this run do not count (the lines carry `at`; rounds are 60 lines × 5 s apart)
    const lines = fs.readFileSync(observations, 'utf8').trim().split('\n');
    const cut = JSON.parse(lines[60 * 10]) as { at: number };
    const own = await runEvidence({ runtime, workspace: dir, adapterFile: adapter, history: [], observationsFile: observations, outJson, outMd, since: cut.at, timeoutMs: 120_000 });
    expect(own.sources).toEqual([{ id: 'live', episodes: 39, rows: 2400 }]);
    expect(own.adapterDetail).toMatch(/from 2400 observations/);
    // only the sample observations (no outcome inside): live rows exist, nothing to measure — the adapter still counts as working
    const samples = path.join(dir, 'samples.jsonl');
    fs.writeFileSync(samples, `${lines.slice(0, 3).map((l) => JSON.stringify((JSON.parse(l) as { observation: unknown }).observation)).join('\n')}\n`);
    const few = await runEvidence({ runtime, workspace: dir, adapterFile: adapter, history: [], observationsFile: samples, outJson, outMd, timeoutMs: 60_000 });
    expect(few.adapterOk).toBe(true);
    expect(few.sources).toEqual([{ id: 'live', episodes: 0, rows: 3 }]);
    expect(few.findings).toEqual(['No episode with a known outcome was found — nothing could be measured yet.']);
    // the argument list the engine renders for the builder
    expect(evidenceArgs({ adapterFile: 'a', history: [{ id: 'july', path: 'C:/h' }], observationsFile: 'o', outJson: 'c.json', outMd: 'e.md', since: 1700000000000 })).toEqual([
      '--adapter', 'a', '--history', 'july=C:/h', '--observations', 'o', '--out-json', 'c.json', '--out-md', 'e.md', '--since', '1700000000000',
    ]);
  }, 120_000);

  it.skipIf(!available[runtime])('lc_calibration estimates the win probability of a cell and lc_features computes relative features', async () => {
    // the modules as the engine copies them next to calibration.json
    const lib = path.join(dir, 'lib');
    const ext = runtime === 'python' ? 'py' : 'mjs';
    fs.mkdirSync(lib, { recursive: true });
    fs.copyFileSync(harnessAsset(runtime, 'lc_calibration'), path.join(lib, `lc_calibration.${ext}`));
    fs.copyFileSync(harnessAsset(runtime, 'lc_features'), path.join(lib, `lc_features.${ext}`));
    fs.copyFileSync(path.join(dir, 'calibration.json'), path.join(lib, 'calibration.json'));
    const script = path.join(lib, `probe.${ext}`);
    writeFile(
      script,
      runtime === 'python'
        ? [
            'import json, os, sys',
            'sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))',
            'import lc_calibration as C, lc_features as F',
            'r = F.Rolling(5)',
            'for v in [1, 2, 3, 4, 5, 6]:',
            '    r.push(v)',
            'print(json.dumps({',
            '  "loaded": C.load() is not None,',
            '  "late": C.estimate(200, {"chg_pct": 0.03, "noise": 0.1}, {"Up": 0.64, "Down": 0.37}),',
            '  "against": C.estimate(200, {"chg_pct": -0.03}, {"Up": 0.64, "Down": 0.37}, side="Up"),',
            '  "priceOnly": C.estimate(200, {}, {"Up": 0.65, "Down": 0.35}),',
            '  "empty": C.estimate(200, {"chg_pct": 0.03}, 0.6, side="Up", table={}),',
            '  "edge": C.edge(0.7, 0.6), "conf": [C.confidence(0), C.confidence(60), C.confidence(300)],',
            '  "frac": F.elapsed_frac(150, 300), "z": F.zscore([1, 2, 3], 3), "rank": F.pct_rank([1, 2, 3, 4], 2.5),',
            '  "roc": F.rate_of_change([10, 12], 1), "slope": F.slope([1, 3, 5]),',
            '  "rolling": [len(r), r.mean(), r.std(), r.zscore(), r.pct_rank(), r.slope(), r.rate_of_change(2)],',
            '  "regime": F.regime([[0, 0, 0, 0, 100 + i * 0.01 * (1 if i % 2 else -1), 10 + (i % 5), 0, 0, 0, 6] for i in range(70)], 0.06, 90, 20),',
            '  "fz": F.flip_z(0.09, 0.006, 90), "phold": F.hold_probability(1.5), "vr": F.volume_ratio([[0,0,0,0,1,v,0,0,0,0] for v in [1]*50 + [3]*10]),',
            '}))',
          ].join('\n')
        : [
            "import * as C from './lc_calibration.mjs';",
            "import * as F from './lc_features.mjs';",
            'const r = new F.Rolling(5);',
            'for (const v of [1, 2, 3, 4, 5, 6]) r.push(v);',
            'console.log(JSON.stringify({',
            '  loaded: C.load() !== null,',
            '  late: C.estimate(200, { chg_pct: 0.03, noise: 0.1 }, { Up: 0.64, Down: 0.37 }),',
            "  against: C.estimate(200, { chg_pct: -0.03 }, { Up: 0.64, Down: 0.37 }, 'Up'),",
            '  priceOnly: C.estimate(200, {}, { Up: 0.65, Down: 0.35 }),',
            "  empty: C.estimate(200, { chg_pct: 0.03 }, 0.6, 'Up', {}),",
            '  edge: C.edge(0.7, 0.6), conf: [C.confidence(0), C.confidence(60), C.confidence(300)],',
            '  frac: F.elapsed_frac(150, 300), z: F.zscore([1, 2, 3], 3), rank: F.pct_rank([1, 2, 3, 4], 2.5),',
            '  roc: F.rate_of_change([10, 12], 1), slope: F.slope([1, 3, 5]),',
            '  rolling: [r.length, r.mean(), r.std(), r.zscore(), r.pct_rank(), r.slope(), r.rate_of_change(2)],',
            '  regime: F.regime(Array.from({ length: 70 }, (_, i) => [0, 0, 0, 0, 100 + i * 0.01 * (i % 2 ? 1 : -1), 10 + (i % 5), 0, 0, 0, 6]), 0.06, 90, 20),',
            '  fz: F.flip_z(0.09, 0.006, 90), phold: F.hold_probability(1.5), vr: F.volume_ratio([...Array(50).fill(1), ...Array(10).fill(3)].map((v) => [0, 0, 0, 0, 1, v, 0, 0, 0, 0])),',
            '}));',
          ].join('\n'),
    );
    const out = lastJson(await runScript({ runtime, workspace: lib, script, label: 'probe', timeoutMs: 60_000 }));
    expect(out.loaded).toBe(true);
    const late = out.late as { p: number; n: number; cell: string; edge: number; side: string };
    expect(late.side).toBe('Up');
    expect(late.p).toBeGreaterThan(0.65);
    expect(late.n).toBeGreaterThanOrEqual(30);
    expect(late.cell).toMatch(/^chg_pct:6\|\d$/);
    expect(late.edge).toBeCloseTo(late.p - 0.64, 6);
    const against = out.against as { p: number; side: string; edge: number };
    expect(against.side).toBe('Up');
    expect(against.p).toBeLessThan(0.35);
    expect(against.edge).toBeLessThan(0);
    const priceOnly = out.priceOnly as { p: number; cell: string; side: string };
    expect(priceOnly.cell).toBe('price:6|6');
    expect(priceOnly.p).toBeGreaterThan(0.65);
    expect(priceOnly.side).toBe('Up');
    expect(out.empty).toEqual({ p: 0.5, n: 0, cell: 'none', edge: expect.closeTo(-0.1, 6), side: 'Up', source: 'none', candidates: [] });
    expect(out.edge).toBeCloseTo(0.1, 6);
    expect(out.conf).toEqual([0, 0.5, expect.closeTo(0.8333, 3)]);
    expect(out.frac).toBe(0.5);
    expect(out.z).toBeCloseTo(1.2247, 3);
    expect(out.rank).toBe(0.5);
    expect(out.roc).toBeCloseTo(0.2, 6);
    expect(out.slope).toBe(2);
    expect(out.rolling).toEqual([5, 4, expect.closeTo(1.4142, 3), expect.closeTo(2.2361, 3), 1, 1, 0.5]);
    // §22.3 regime helpers (same numbers in both runtimes)
    const reg = out.regime as Record<string, unknown>;
    expect(reg.leader).toBe('Up');
    expect(reg.hour_utc).toBe(20);
    expect(reg.quiet).toBe(false);
    expect(reg.sigma_hour).toBeCloseTo(0.11017, 4);
    expect(reg.sigma_10m).toBeCloseTo(0.16541, 4);
    expect(reg.z).toBeCloseTo(0.03824, 4);
    expect(reg.p_hold).toBeCloseTo(0.51525, 4);
    expect(reg.taker_buy_share).toBe(0.5);
    expect(out.fz).toBeCloseTo(0.09 / (0.006 * Math.sqrt(90)), 6);
    expect(out.phold).toBeCloseTo(0.9332, 3);
    expect(out.vr).toBeCloseTo(3 / ((50 * 1 + 10 * 3) / 60), 6);
  }, 60_000);

  it.skipIf(!available[runtime])('the rendered reference reward scores settled returns through the adapter and passes its own tests in the real harness', async () => {
    const live = path.join(dir, 'live');
    const ext = runtime === 'python' ? 'py' : 'mjs';
    fs.mkdirSync(live, { recursive: true });
    fs.copyFileSync(adapter, path.join(live, historyAdapterFileName(runtime)));
    const lines = fs.readFileSync(observations, 'utf8').trim().split('\n').slice(0, 3);
    fs.writeFileSync(path.join(live, 'sample_observations.jsonl'), `${lines.map((l) => JSON.stringify((JSON.parse(l) as { observation: unknown }).observation)).join('\n')}\n`);
    const rendered = await renderReferenceReward(runtime, { plusRule: 'profit', minusRule: 'loss', otherRules: ['overtrading'], delay: 75 });
    expect(rendered.reward.split('\n')[0]).toContain(REFERENCE_REWARD_MARKER);
    expect(rendered.reward).toContain('REWARD_DELAY_STEPS = 75');
    expect(rendered.reward).not.toContain('__PLUS_RULE__');
    expect(rendered.test).not.toContain('__MINUS_RULE__');
    expect(referenceRewardOtherRules(rendered.reward)).toEqual(['overtrading']);
    expect(referenceRewardOtherRules('def reward(history, t):\n    return {}')).toBeNull();
    const rewardFile = path.join(live, `reward.${ext}`);
    const testsFile = path.join(live, `reward_test.${ext}`);
    writeFile(rewardFile, rendered.reward);
    writeFile(testsFile, rendered.test);
    const rulesFile = path.join(live, 'rules.json');
    writeFile(rulesFile, JSON.stringify({ rewardRules: [{ id: 'profit', sign: '+', weight: 1 }, { id: 'loss', sign: '-', weight: 1 }, { id: 'overtrading', sign: '-', weight: 0.5 }] }));
    const res = await runRewardTest({ runtime, workspace: live, rewardFile, testsFile, rulesFile, allowNull: false, timeoutMs: 60_000 });
    expect(res.error).toBeNull();
    expect(res.failed).toEqual([]);
    // win, loss, hold, not revealed yet, a SELL is never a buy, sold early at the bid, the buy filled 2 s later (§21.9)
    expect(res.tests).toBe(7);
    expect(res.passed).toBe(7);
    expect(res.declaredDelay).toBe(75);
    // the rule the reference reward cannot measure is the only uncovered one (the engine tolerates exactly that)
    expect(res.uncoveredRules).toEqual(['overtrading']);
    // with only the two settled-return rules the harness is fully satisfied
    writeFile(rulesFile, JSON.stringify({ rewardRules: [{ id: 'profit', sign: '+', weight: 1 }, { id: 'loss', sign: '-', weight: 1 }] }));
    const two = await runRewardTest({ runtime, workspace: live, rewardFile, testsFile, rulesFile, allowNull: false, timeoutMs: 60_000 });
    expect(two).toMatchObject({ ok: true, tests: 7, passed: 7, uncoveredRules: [] });
  }, 120_000);

  it.skipIf(!available[runtime])('the reference reward prices a buy and a SELL FILL_DELAY_SECONDS after the decision (sold early at the held side\'s bid) and never reads a SELL as a buy (§21.9)', async () => {
    const live = path.join(dir, 'live-sell');
    const ext = runtime === 'python' ? 'py' : 'mjs';
    writeFile(path.join(live, historyAdapterFileName(runtime)), historyAdapterSource(runtime, { fillDelay: 2 }));
    const rendered = await renderReferenceReward(runtime, { plusRule: 'profit', minusRule: 'loss', otherRules: [], delay: 75 });
    writeFile(path.join(live, `reward.${ext}`), rendered.reward);
    // observations in the fixture's live shape; round e1 is lost by Up (revealed by an observation of round e2)
    const r3 = (x: number) => Math.round(x * 1000) / 1000;
    const o = (slug: string, t: number, up: number, bidUp?: number) => ({
      round: { slug, elapsed: t, chg_pct: 0, noise: 0, price_up: up, ...(bidUp !== undefined ? { bid_up: bidUp, bid_down: r3(1 - up - 0.02) } : {}) },
      rounds: [],
    });
    const reveal = (outcome: string) => ({ round: { slug: 'e2', elapsed: 1, chg_pct: 0, noise: 0, price_up: 0.5 }, rounds: [{ slug: 'e1', outcome }] });
    const step = (observation: unknown, action: unknown = null) => ({ seq: 0, observation, action });
    const BUY = { action: 'BUY', side: 'Up', traded: true };
    const SELL = { action: 'SELL', side: 'Up', traded: true };
    // the buy at 100 s (Up 0.40) fills at the first observation ≥ 102 s (Up 0.48)
    const buy = step(o('e1', 100, 0.4, 0.38), BUY);
    const filled = step(o('e1', 102, 0.48, 0.46));
    const cases: Record<string, unknown[]> = {
      held: [buy, filled, step(o('e1', 150, 0.58, 0.55)), step(reveal('Down'))],
      heldWin: [buy, filled, step(reveal('Up'))],
      buyFillSkipsEarlierRows: [buy, step(o('e1', 101, 0.45, 0.43)), filled, step(reveal('Up'))],
      buyFillNotInWindow: [buy, step(reveal('Up'))],
      buyFillOtherRound: [buy, step(o('e2', 5, 0.3, 0.28)), step(reveal('Up'))],
      soldAfterFill: [buy, filled, step(o('e1', 150, 0.58, 0.55), SELL), step(o('e1', 151, 0.6, 0.57)), step(o('e1', 152, 0.62, 0.61)), step(reveal('Down'))],
      soldAtSellRow: [buy, filled, step(o('e1', 150, 0.58, 0.55), SELL), step(reveal('Down'))],
      soldNoBids: [step(o('e1', 100, 0.4), BUY), step(o('e1', 102, 0.48)), step(o('e1', 150, 0.58), SELL), step(reveal('Down'))],
      sellWordNamesSide: [buy, filled, step(o('e1', 150, 0.58, 0.55), { action: 'SELL_UP', traded: true }), step(reveal('Down'))],
      sellOtherSide: [buy, step(o('e1', 150, 0.58, 0.55), { action: 'SELL', side: 'Down', traded: true }), step(reveal('Down'))],
      sellNotTraded: [buy, step(o('e1', 150, 0.58, 0.55), { action: 'SELL', side: 'Up', traded: false }), step(reveal('Down'))],
      sellOtherRound: [buy, step(o('e2', 10, 0.5, 0.48), SELL), step(reveal('Down'))],
      sellIsNotABuy: [step(o('e1', 100, 0.4, 0.38), SELL), step(o('e1', 150, 0.58, 0.55)), step(reveal('Up'))],
      sellFlagIsNotABuy: [step(o('e1', 100, 0.4, 0.38), { side: 'Up', sell: true, traded: true }), step(reveal('Up'))],
    };
    fs.writeFileSync(path.join(live, 'cases.json'), JSON.stringify(cases));
    const script = path.join(live, `probe.${ext}`);
    writeFile(
      script,
      runtime === 'python'
        ? [
            'import json, os, sys',
            'HERE = os.path.dirname(os.path.abspath(__file__))',
            'sys.path.insert(0, HERE)',
            'import reward as R',
            'cases = json.load(open(os.path.join(HERE, "cases.json"), encoding="utf-8"))',
            'out = {}',
            'for name, history in cases.items():',
            '    ret, why = R.settled_return(history, 0)',
            '    b = R.reward(history, 0)["breakdown"]',
            '    out[name] = {"ret": ret, "why": why, "net": b["profit"] - b["loss"], "decision": list(R.decision_of(history[0]["action"]))}',
            'print(json.dumps(out))',
          ].join('\n')
        : [
            "import fs from 'node:fs';",
            "import path from 'node:path';",
            "import { fileURLToPath, pathToFileURL } from 'node:url';",
            'const HERE = path.dirname(fileURLToPath(import.meta.url));',
            "const R = await import(pathToFileURL(path.join(HERE, 'reward.mjs')).href);",
            "const cases = JSON.parse(fs.readFileSync(path.join(HERE, 'cases.json'), 'utf8'));",
            'const out = {};',
            'for (const [name, history] of Object.entries(cases)) {',
            '  const [ret, why] = R.settledReturn(history, 0);',
            '  const b = R.reward(history, 0).breakdown;',
            '  out[name] = { ret, why, net: b.profit - b.loss, decision: R.decisionOf(history[0].action) };',
            '}',
            'console.log(JSON.stringify(out));',
          ].join('\n'),
    );
    const res = await runScript({ runtime, workspace: live, script, label: 'probe', timeoutMs: 60_000 });
    const out = lastJson(res) as Record<string, { ret: number; why: string; net: number; decision: [boolean, string | null] }>;
    const expectCase = (name: string, ret: number, why: string) => {
      expect(out[name].why, name).toBe(why);
      expect(out[name].ret, name).toBeCloseTo(ret, 9);
      expect(out[name].net, name).toBeCloseTo(ret, 9);
    };
    expectCase('held', -1, 'settled');
    // the buy pays the price 2 s later (0.48), like the desk and the history replay fill it
    expectCase('heldWin', 1 / 0.48 - 1, 'settled');
    expectCase('buyFillSkipsEarlierRows', 1 / 0.48 - 1, 'settled');
    // the fill observation is not in the window (or the round ended first): the decision row's price
    expectCase('buyFillNotInWindow', 1 / 0.4 - 1, 'settled');
    expectCase('buyFillOtherRound', 1 / 0.4 - 1, 'settled');
    // the sell at 150 s fills 2 s later (152 s) at bid 0.61: 0.61 × (1 / 0.48) − 1 — not the −1 of the lost round
    expectCase('soldAfterFill', 0.61 / 0.48 - 1, 'sold early');
    // the history ends before the sell's fill row: the sell row's own bid
    expectCase('soldAtSellRow', 0.55 / 0.48 - 1, 'sold early');
    // a row without bids sells at its price − 0.02
    expectCase('soldNoBids', 0.56 / 0.48 - 1, 'sold early');
    expectCase('sellWordNamesSide', 0.55 / 0.48 - 1, 'sold early');
    // a sell of the other side, an untraded sell and a sell in another round do not close the position
    expectCase('sellOtherSide', -1, 'settled');
    expectCase('sellNotTraded', -1, 'settled');
    expectCase('sellOtherRound', -1, 'settled');
    // a SELL naming Up in a round Up won is not a buy of Up
    expectCase('sellIsNotABuy', 0, 'sell');
    expect(out.sellIsNotABuy.decision).toEqual([false, 'Up']);
    expectCase('sellFlagIsNotABuy', 0, 'sell');
  }, 60_000);
});
