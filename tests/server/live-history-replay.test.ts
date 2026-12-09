import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import type { GlobalSettings, PermissionMode, ServerEvent, Session } from '../../src/shared/protocol';
import type { LiveConfig, LivePolicyVersion, ReinforceConfig, ReinforceRun } from '../../src/shared/reinforce';
import type { RunThreadEntry } from '../../src/shared/reinforceThread';
import type { RunOutcome } from '../../src/server/agent/types';
import type { OllamaChatRequest, OllamaClient } from '../../src/server/ollama/types';
import { defaultSettings } from '../../src/server/config';
import { Git } from '../../src/server/reinforce/git';
import { createLiveController, initialLiveRunState, type LiveController, type LiveControllerOptions, type LiveDeps } from '../../src/server/reinforce/live';
import { sanitizeStoredLiveState } from '../../src/server/reinforce/live/config';
import { isInconclusive } from '../../src/server/reinforce/live/engine';
import { HISTORY_MIN_TRADES, MIN_HISTORY_IMPROVEMENT, decideAfterHistoryReplay, historyImprovementThreshold } from '../../src/server/reinforce/live/evaluate';
import {
  HISTORY_TRAIN_FRACTION,
  activeHarnessPids,
  describeHistoryReplay,
  historyReplayArgs,
  killAllHarnessProcesses,
  runEvidence,
  runHistoryReplay,
  runScript,
} from '../../src/server/reinforce/live/harness';
import { harnessAsset, liveLayout, resolveInterpreter, type LiveRuntime } from '../../src/server/reinforce/live/paths';
import { adapterHasSyntheticObservation, buildHistoryAdapterPrompt, buildImprovePrompt, historyReplaySection, type HarnessCommands } from '../../src/server/reinforce/live/prompts';
import {
  historyAdapterFileName,
  historyAdapterSource,
  historyToyPolicySource,
  liveObservationLines,
  scriptedEpisode,
  writeEpisodes,
  writeSyntheticHistory,
  type HistoryToyPolicy,
  type PlanStep,
} from './live-evidence-fixtures';
import { writeFile } from './live-fixtures';

/**
 * SPEC-PHASE3.md §21.6 — history replay evaluation: a one-bet-per-round policy is judged on hundreds of old rounds
 * (the holdout part of every history source, with a calibration fitted on the rest), not on three live rounds.
 * Harness (Python + Node): the `history_replay` script scores one trade per round with the reference-reward
 * semantics, counts extra trades, applies slippage, honours the train-only calibration through
 * LOCALCLAUDE_CALIBRATION_PATH; `evidence` writes calibration-train.json; lc_calibration takes the strongest
 * significant signal instead of a diluting mean. Engine (Node): the improvement cycle is decided on the history —
 * inconclusive without trades (not a rejection for patience), rejected when worse, promoted when better — and falls
 * back to the live holdout replay when the adapter has no synthetic_observation.
 */

const available: Record<LiveRuntime, boolean> = {
  python: await resolveInterpreter('python', os.tmpdir()).then(() => true, () => false),
  node: await resolveInterpreter('node', os.tmpdir()).then(() => true, () => false),
};

const HISTORY_EPISODES = 150;

// ───────────────────────────── harness ─────────────────────────────

describe.for(['python', 'node'] as const)('history replay harness (%s)', (runtime) => {
  let root: string;
  let dir: string;
  let history: string;
  let adapter: string;
  let live: string;
  let trainTable: string;
  const ext = runtime === 'python' ? 'py' : 'mjs';

  function policyDir(kind: HistoryToyPolicy): string {
    const folder = path.join(dir, 'policies', kind);
    writeFile(path.join(folder, `policy.${ext}`), historyToyPolicySource(runtime, kind));
    return folder;
  }

  function replay(kind: HistoryToyPolicy, extra: Partial<Parameters<typeof runHistoryReplay>[0]> = {}) {
    return runHistoryReplay({
      runtime,
      workspace: dir,
      policyDir: policyDir(kind),
      adapterFile: adapter,
      history: [{ id: 'july', path: history }],
      calibrationFile: trainTable,
      timeoutMs: 180_000,
      env: { LOCALCLAUDE_LIVE_DIR: live },
      ...extra,
    });
  }

  beforeAll(async () => {
    root = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-live-history-'));
    if (!available[runtime]) return;
    dir = path.join(root, runtime);
    history = path.join(dir, 'history');
    writeSyntheticHistory(history, HISTORY_EPISODES, 7);
    adapter = path.join(dir, historyAdapterFileName(runtime));
    writeFile(adapter, historyAdapterSource(runtime));
    live = path.join(dir, 'live');
    fs.mkdirSync(live, { recursive: true });
    fs.copyFileSync(harnessAsset(runtime, 'lc_calibration'), path.join(live, `lc_calibration.${ext}`));
    trainTable = path.join(live, 'calibration-train.json');
  });

  afterAll(async () => {
    await killAllHarnessProcesses();
    fs.rmSync(root, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
  });

  it.skipIf(!available[runtime])('evidence writes the train-only table from the first 60 % of each source (time order)', async () => {
    const res = await runEvidence({
      runtime,
      workspace: dir,
      adapterFile: adapter,
      history: [{ id: 'july', path: history }],
      observationsFile: null,
      outJson: path.join(live, 'calibration.json'),
      outMd: path.join(live, 'evidence.md'),
      outTrain: trainTable,
      trainFraction: HISTORY_TRAIN_FRACTION,
      timeoutMs: 120_000,
    });
    expect(res.error).toBeNull();
    expect(res.ok).toBe(true);
    expect(res.adapterOk).toBe(true);
    expect(res.sources).toEqual([{ id: 'july', episodes: HISTORY_EPISODES, rows: HISTORY_EPISODES * 60 }]);
    expect(res.trainEpisodes).toBe(90);
    const train = JSON.parse(fs.readFileSync(trainTable, 'utf8')) as Record<string, unknown>;
    expect(train).toMatchObject({ episodes: 90, trainFraction: 0.6, holdout: { july: { from: 90, total: HISTORY_EPISODES } }, sides: ['Up', 'Down'] });
    expect(train.sources).toEqual([{ id: 'july', episodes: 90, rows: 5400 }]);
    // the full table (the default lc_calibration reads) knows every episode and carries no train marker
    const full = JSON.parse(fs.readFileSync(path.join(live, 'calibration.json'), 'utf8')) as Record<string, unknown>;
    expect(full.episodes).toBe(HISTORY_EPISODES);
    expect(full.trainFraction).toBeUndefined();
    const signals = full.signals as Record<string, { significant: boolean; lift: number }>;
    expect(signals.chg_pct.significant).toBe(true);
    expect(signals.noise.significant).toBe(false);
  }, 120_000);

  it.skipIf(!available[runtime])('scores one trade per holdout round at the price paid (plus slippage), honouring the train calibration', async () => {
    const res = await replay('edge');
    expect(res.error).toBeNull();
    expect(res.available).toBe(true);
    expect(res.ok).toBe(true);
    // the holdout: episodes 90 … 149 of the 150 (the train table saw the first 90)
    expect(res.episodes).toBe(60);
    expect(res.sources).toHaveLength(1);
    expect(res.sources[0]).toMatchObject({ id: 'july', episodes: 60, trades: 60, extraTrades: 0, unscoredTrades: 0 });
    expect(res.decisions).toBe(3600);
    expect(res.explained).toBe(3600);
    expect(res.policyErrors).toBe(0);
    expect(res.errors).toEqual([]);
    // one scored trade per round, the signal side wins ~75 % priced 0.65 (+0.01 slippage)
    expect(res.trades).toBe(60);
    expect(res.extraTrades).toBe(0);
    expect(res.winPct).toBeGreaterThan(55);
    expect(res.winPct).toBeLessThan(95);
    expect(res.wins).toBe(Math.round((res.winPct! * 60) / 100));
    const expectedTotal = res.wins * (1 / 0.66 - 1) - (60 - res.wins);
    expect(res.total).toBeCloseTo(expectedTotal, 3);
    expect(res.returnPerDollar).toBeCloseTo(expectedTotal / 60, 3);
    expect(res.returnPerEpisode).toBeCloseTo(expectedTotal / 60, 3);
    expect(res.returnPerEpisode).toBeGreaterThan(0);
    expect(res.maxDrawdownPerDollar).toBeGreaterThanOrEqual(0);
    expect(res.slippage).toBe(0.01);
    expect(res.sources[0].perEpisode).toBeCloseTo(res.returnPerEpisode!, 6);
    // all trades at the first row of the second half
    expect(res.byElapsedBucket).toEqual([{ bucket: '150–180 s', from: 150, to: 180, trades: 60, wins: res.wins, returnPerDollar: res.returnPerDollar }]);
    expect(Object.keys(res.bySide).sort()).toEqual(['Down', 'Up']);
    expect(res.bySide.Up.trades + res.bySide.Down.trades).toBe(60);
    expect(res.bySide.Up.wins + res.bySide.Down.wins).toBe(res.wins);
    expect(res.reward).toBeNull();
    // slippage is a flag: without it the same wins pay 1/0.65 − 1
    const noSlip = await replay('edge', { slippage: 0 });
    expect(noSlip.trades).toBe(60);
    expect(noSlip.wins).toBe(res.wins);
    expect(noSlip.total).toBeCloseTo(res.wins * (1 / 0.65 - 1) - (60 - res.wins), 3);
    expect(noSlip.total).toBeGreaterThan(res.total);
    // without --calibration the policy reads the full table (no train marker) and holds: the override is what it saw
    const plain = await replay('edge', { calibrationFile: null });
    expect(plain.ok).toBe(true);
    expect(plain.trades).toBe(0);
    expect(plain.episodes).toBe(60);
    expect(plain.returnPerEpisode).toBe(0);
    expect(plain.winPct).toBeNull();
    expect(plain.byElapsedBucket).toEqual([]);
  }, 180_000);

  it.skipIf(!available[runtime])('counts re-entries as extraTrades, slices the sources by fraction and caps the episodes', async () => {
    const every = await replay('every');
    expect(every.ok).toBe(true);
    expect(every.trades).toBe(60);
    // rows at 155 … 285 s re-enter the round already entered (up to 27 per round; some rows fall in a cell the train
    // table has not filled yet and estimate too small an edge there)
    expect(every.extraTrades).toBeGreaterThan(60 * 10);
    expect(every.extraTrades).toBeLessThanOrEqual(60 * 27);
    expect(every.sources[0].extraTrades).toBe(every.extraTrades);
    const edge = await replay('edge');
    expect(every.total).toBeCloseTo(edge.total, 6);
    // the train part itself, and a cap
    const train = await replay('edge', { episodesFrom: 0, episodesTo: 0.6 });
    expect(train.episodes).toBe(90);
    const capped = await replay('edge', { maxEpisodes: 20 });
    expect(capped.episodes).toBe(20);
    expect(capped.trades).toBe(20);
  }, 180_000);

  it.skipIf(!available[runtime])('a policy against the signal loses, a never-trading one has nothing scored, a failing one reports its errors', async () => {
    const against = await replay('against');
    expect(against.ok).toBe(true);
    expect(against.trades).toBe(60);
    expect(against.winPct).toBeLessThan(45);
    expect(against.returnPerEpisode).toBeLessThan(0);
    const never = await replay('never');
    expect(never).toMatchObject({ ok: true, available: true, episodes: 60, trades: 0, extraTrades: 0, returnPerEpisode: 0, winPct: null, decisions: 3600 });
    const broken = await replay('broken');
    expect(broken.ok).toBe(true);
    expect(broken.trades).toBe(0);
    expect(broken.policyErrors).toBe(3600);
    expect(broken.errors.length).toBeGreaterThan(0);
    expect(broken.errors[0].message).toMatch(/boom/);
    expect(broken.errors[0].episode).toMatch(/^ep\d+$/);
  }, 180_000);

  it.skipIf(!available[runtime])('an adapter without synthetic_observation makes the history replay unavailable; a missing source is a soft problem', async () => {
    const bare = path.join(dir, 'bare', historyAdapterFileName(runtime));
    writeFile(bare, historyAdapterSource(runtime, { noSynthetic: true }));
    const res = await replay('edge', { adapterFile: bare });
    expect(res.available).toBe(false);
    expect(res.ok).toBe(false);
    expect(res.error).toMatch(/no synthetic_?[oO]bservation\(episode, row, revealed\) — history replay is not available for this run/);
    const missing = await replay('edge', { history: [{ id: 'gone', path: path.join(dir, 'nope') }] });
    expect(missing.available).toBe(true);
    expect(missing.ok).toBe(false);
    expect(missing.episodes).toBe(0);
    expect(missing.error).toMatch(/no history episode with an outcome in the holdout slice \(gone: path .*nope does not exist\)/);
    // the argument list the engine renders for the builder
    expect(historyReplayArgs({ policyDir: 'p', adapterFile: 'a', history: [{ id: 'july', path: 'C:/h' }], episodesFrom: 0.6, maxEpisodes: 400, calibrationFile: 'c-train.json' })).toEqual([
      '--policy', 'p', '--adapter', 'a', '--history', 'july=C:/h', '--episodes-from', '0.6', '--max-episodes', '400', '--calibration', 'c-train.json',
    ]);
    expect(historyReplayArgs({ policyDir: 'p', adapterFile: 'a', history: [], rewardFile: 'r', rulesFile: 'rules.json', delay: 75, sides: ['YES', 'NO'], slippage: 0 })).toEqual([
      '--policy', 'p', '--adapter', 'a', '--reward', 'r', '--rules', 'rules.json', '--delay', '75', '--sides', 'YES,NO', '--slippage', '0',
    ]);
  }, 120_000);

  // §21.9 — the desk fills an order 2 s after the request and a position can be sold early at the bid
  it.skipIf(!available[runtime])('fills orders FILL_DELAY_SECONDS later, counts late orders, sells early at the bid and never reads a SELL as a buy', async () => {
    // two scripted rounds with the same rows (Up 0.40 at 100 s, 0.48 at 102 s; bid_up 0.55 at 150 s, 0.61 at 152 s), won by Up and by Down
    const withBids = path.join(dir, 'scripted');
    const noBids = path.join(dir, 'scripted-nobid');
    writeEpisodes(withBids, [scriptedEpisode('s0', 'Up', true), scriptedEpisode('s1', 'Down', true)]);
    writeEpisodes(noBids, [scriptedEpisode('s0', 'Up', false), scriptedEpisode('s1', 'Down', false)]);
    const adapterFile = (name: string, opts: Parameters<typeof historyAdapterSource>[1]) => {
      const file = path.join(dir, `adapter-${name}`, historyAdapterFileName(runtime));
      writeFile(file, historyAdapterSource(runtime, opts));
      return file;
    };
    const plain = adapterFile('plain', {});
    const delayed = adapterFile('delayed', { fillDelay: 2 });
    const positioned = adapterFile('positioned', { fillDelay: 2, withPosition: true });
    let n = 0;
    const play = (plan: PlanStep[], adapter: string, history = withBids) => {
      const folder = path.join(dir, 'policies', `script-${++n}`);
      writeFile(path.join(folder, `policy.${ext}`), historyToyPolicySource(runtime, 'script'));
      writeFile(path.join(folder, 'params.json'), JSON.stringify({ plan }));
      return runHistoryReplay({ runtime, workspace: dir, policyDir: folder, adapterFile: adapter, history: [{ id: 'script', path: history }], episodesFrom: 0, calibrationFile: null, timeoutMs: 120_000 });
    };
    const BUY_UP = { action: 'BUY', side: 'Up', traded: true };
    const SELL_UP = { action: 'SELL', side: 'Up', traded: true };
    const won = (paid: number) => 1 / paid - 1;

    // the fill delay moves the price paid: a decision at 100 s pays 0.40 + 0.01 at once, 0.48 + 0.01 two seconds later
    const instant = await play([{ at: 100, action: BUY_UP }], plain);
    expect(instant.error).toBeNull();
    expect(instant).toMatchObject({ ok: true, episodes: 2, trades: 2, wins: 1, fillDelaySeconds: 0, lateOrders: 0, heldToSettlement: 2, earlyExits: 0, positionAware: false });
    expect(instant.total).toBeCloseTo(won(0.41) - 1, 6);
    const filled = await play([{ at: 100, action: BUY_UP }], delayed);
    expect(filled).toMatchObject({ ok: true, trades: 2, wins: 1, fillDelaySeconds: 2, lateOrders: 0, heldToSettlement: 2, positionAware: false });
    expect(filled.total).toBeCloseTo(won(0.49) - 1, 6);
    expect(filled.byElapsedBucket).toEqual([{ bucket: '90–120 s', from: 90, to: 120, trades: 2, wins: 1, returnPerDollar: expect.closeTo((won(0.49) - 1) / 2, 6) }]);

    // too late to fill: a decision at 298 s (the fill row is the 300 s end) or 299 s (no later row) is a lateOrder, not an extra trade
    const late = await play([{ at: 298, action: BUY_UP }, { at: 299, action: BUY_UP }], delayed);
    expect(late).toMatchObject({ ok: true, trades: 0, lateOrders: 4, extraTrades: 0, unscoredTrades: 0, returnPerEpisode: 0 });
    const lateInstant = await play([{ at: 298, action: BUY_UP }, { at: 299, action: BUY_UP }], plain);
    expect(lateInstant).toMatchObject({ trades: 2, lateOrders: 0, extraTrades: 2 });

    // buy at 100 s, sell at 150 s when the observation shows the position: the sell fills at 152 s at bid 0.61
    const sellPlan: PlanStep[] = [
      { at: 100, action: BUY_UP },
      { at: 150, action: SELL_UP, when_position: { side: 'Up', paid: 0.49, shares: 2.040816, cost: 1, filledElapsed: 102, markBid: 0.55 } },
    ];
    const sold = await play(sellPlan, positioned);
    expect(sold.error).toBeNull();
    expect(sold).toMatchObject({ ok: true, positionAware: true, trades: 2, wins: 2, earlyExits: 2, heldToSettlement: 0, strayExits: 0, lateOrders: 0, extraTrades: 0 });
    expect(sold.earlyExitReturn).toBeCloseTo(2 * (0.61 / 0.49 - 1), 6);
    expect(sold.total).toBeCloseTo(2 * (0.61 / 0.49 - 1), 6);
    expect(sold.returnPerEpisode).toBeCloseTo(0.61 / 0.49 - 1, 6);
    // the 3-argument synthetic_observation still works: the policy never sees the position, so it holds to settlement
    const blind = await play(sellPlan, delayed);
    expect(blind).toMatchObject({ ok: true, positionAware: false, trades: 2, earlyExits: 0, heldToSettlement: 2 });
    expect(blind.total).toBeCloseTo(won(0.49) - 1, 6);
    // rows without bids sell at price − 2 × slippage (0.62 − 0.02 at 152 s)
    const noBid = await play([{ at: 100, action: BUY_UP }, { at: 150, action: SELL_UP, when_position: {} }], positioned, noBids);
    expect(noBid).toMatchObject({ earlyExits: 2, heldToSettlement: 0 });
    expect(noBid.total).toBeCloseTo(2 * (0.6 / 0.49 - 1), 6);

    // a SELL is never a buy of the side it names: without a position it is a strayExit, and a later BUY still enters
    const stray = await play([{ at: 100, action: SELL_UP }, { at: 101, action: { action: 'SELL_UP', traded: true } }, { at: 150, action: { action: 'BUY', side: 'Down', traded: true } }], positioned);
    expect(stray).toMatchObject({ ok: true, strayExits: 4, trades: 2, wins: 1, extraTrades: 0, earlyExits: 0, heldToSettlement: 2 });
    expect(stray.bySide.Up.trades).toBe(0);
    expect(stray.bySide.Down.trades).toBe(2);
    expect(stray.total).toBeCloseTo(won(0.39) - 1, 6);

    // after a sell the round is over (later traded decisions are extra); a sell too late to fill leaves the position to settle
    const after = await play([{ at: 100, action: BUY_UP }, { at: 150, action: SELL_UP, when_position: {} }, { at: 200, action: { action: 'BUY', side: 'Down', traded: true } }, { at: 250, action: SELL_UP }], positioned);
    expect(after).toMatchObject({ earlyExits: 2, extraTrades: 4, strayExits: 0, trades: 2 });
    const lateSell = await play([{ at: 100, action: BUY_UP }, { at: 299, action: SELL_UP, when_position: {} }], positioned);
    expect(lateSell).toMatchObject({ earlyExits: 0, heldToSettlement: 2, lateOrders: 2, trades: 2 });
    expect(lateSell.total).toBeCloseTo(won(0.49) - 1, 6);

    if (runtime === 'node') {
      // `position = null` hides the 4th parameter from fn.length — the replay reads the parameter list instead
      const defaulted = await play(sellPlan, adapterFile('defaulted', { fillDelay: 2, withPosition: 'default' }));
      expect(defaulted).toMatchObject({ positionAware: true, earlyExits: 2 });
    }
  }, 180_000);

  it.skipIf(!available[runtime])('lc_calibration takes the cell of the STRONGEST significant signal — weak and junk signals never dilute it', async () => {
    const table = {
      episodeSeconds: 300,
      buckets: [0, 150, 300],
      sides: ['Up', 'Down'],
      minCellN: 30,
      signals: {
        // the strong one: 100 % in its cell, n 40
        chg_pct: { edges: [0, 0.01], center: 0, signed: true, lift: 50, significant: true, cells: { '1|1': { n: 40, winRate: 100, avgPrice: 0.99, ev: 0.0101 } } },
        // a weak but significant one: 55 % with a huge n — it must not pull p down
        twap_pct: { edges: [0, 0.01], center: 0, signed: true, lift: 5, significant: true, cells: { '1|1': { n: 500, winRate: 55, avgPrice: 0.5, ev: 0.1 } } },
        // junk: a lucky cell, flagged NOT significant — ignored entirely
        funding: { edges: [0, 1], center: 0, signed: true, lift: 50, significant: false, cells: { '1|1': { n: 35, winRate: 0 } } },
      },
      price: { cells: { '1|3': { n: 80, winRate: 66, avgPrice: 0.3, ev: 1.2 }, '1|9': { n: 80, winRate: 97, avgPrice: 0.99, ev: -0.02 } } },
    };
    fs.writeFileSync(path.join(live, 'strongest.json'), JSON.stringify(table));
    const script = path.join(live, `probe.${ext}`);
    writeFile(
      script,
      runtime === 'python'
        ? [
            'import json, os, sys',
            'sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))',
            'import lc_calibration as C',
            'T = C.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "strongest.json"))',
            'print(json.dumps({',
            '  "best": C.estimate(200, {"chg_pct": 0.05, "twap_pct": 0.02, "funding": 3}, {"Up": 0.99, "Down": 0.01}, table=T),',
            '  "down": C.estimate(200, {"chg_pct": -0.05, "twap_pct": 0.02}, {"Up": 0.3, "Down": 0.7}, table=T),',
            '  "asked": C.estimate(200, {"chg_pct": -0.05, "twap_pct": 0.02}, {"Up": 0.3, "Down": 0.7}, side="Up", table=T),',
            '  "junkOnly": C.estimate(200, {"funding": 3}, {"Up": 0.3, "Down": 0.7}, table=T),',
            '  "nothing": C.estimate(200, {"funding": 3}, {"Up": 0.5, "Down": 0.5}, table=T),',
            '  "envPath": C.default_path(),',
            '}))',
          ].join('\n')
        : [
            "import * as C from './lc_calibration.mjs';",
            "import path from 'node:path';",
            "import { fileURLToPath } from 'node:url';",
            "const T = C.load(path.join(path.dirname(fileURLToPath(import.meta.url)), 'strongest.json'));",
            'console.log(JSON.stringify({',
            '  best: C.estimate(200, { chg_pct: 0.05, twap_pct: 0.02, funding: 3 }, { Up: 0.99, Down: 0.01 }, null, T),',
            '  down: C.estimate(200, { chg_pct: -0.05, twap_pct: 0.02 }, { Up: 0.3, Down: 0.7 }, null, T),',
            "  asked: C.estimate(200, { chg_pct: -0.05, twap_pct: 0.02 }, { Up: 0.3, Down: 0.7 }, 'Up', T),",
            '  junkOnly: C.estimate(200, { funding: 3 }, { Up: 0.3, Down: 0.7 }, null, T),',
            '  nothing: C.estimate(200, { funding: 3 }, { Up: 0.5, Down: 0.5 }, null, T),',
            '  envPath: C.default_path(),',
            '}));',
          ].join('\n'),
    );
    const res = await runScript({ runtime, workspace: live, script, label: 'probe', timeoutMs: 60_000, env: { LOCALCLAUDE_CALIBRATION_PATH: path.join(live, 'elsewhere.json') } });
    expect(res.result).not.toBeNull();
    const out = res.result!;
    // the strongest significant signal decides: p = 1.0 (not the n-weighted 0.58 the mean would give), edge +0.01 at 0.99
    expect(out.best).toEqual({
      p: 1,
      n: 40,
      cell: 'chg_pct:1|1',
      edge: expect.closeTo(0.01, 6),
      side: 'Up',
      source: 'signal',
      candidates: [
        { signal: 'chg_pct', p: 1, n: 40, cell: 'chg_pct:1|1' },
        { signal: 'twap_pct', p: 0.55, n: 500, cell: 'twap_pct:1|1' },
      ],
    });
    // the signal points Down → the better side is Down with p 1; twap_pct (pointing Up) disagrees: 0.45 for Down
    expect(out.down).toMatchObject({ p: 1, side: 'Down', source: 'signal', edge: expect.closeTo(0.3, 6) });
    expect((out.down as { candidates: unknown[] }).candidates).toEqual([
      { signal: 'chg_pct', p: 1, n: 40, cell: 'chg_pct:1|1' },
      { signal: 'twap_pct', p: 0.45, n: 500, cell: 'twap_pct:1|1' },
    ]);
    // the asked side gets the converted probability
    expect(out.asked).toMatchObject({ p: 0, side: 'Up', source: 'signal', edge: expect.closeTo(-0.3, 6) });
    // only junk → the price calibration of the bucket (a side priced 0.3 won 66 %)
    expect(out.junkOnly).toEqual({ p: 0.66, n: 80, cell: 'price:1|3', edge: expect.closeTo(0.36, 6), side: 'Up', source: 'price', candidates: [] });
    // no price cell either → 0.5 with n 0 (and no side, so no edge)
    expect(out.nothing).toEqual({ p: 0.5, n: 0, cell: 'none', edge: null, side: null, source: 'none', candidates: [] });
    expect(out.envPath).toBe(path.join(live, 'elsewhere.json'));
  }, 60_000);
});

// ───────────────────────────── pure helpers ─────────────────────────────

describe('history replay decision (§21.6)', () => {
  const f = (episodes: number, trades: number, winPct: number | null, returnPerEpisode: number | null) => ({ episodes, trades, winPct, returnPerEpisode });

  it('is inconclusive when neither version has enough trades (or both earn nothing), with the text the thread shows', () => {
    const res = decideAfterHistoryReplay({ version: 23, candidate: f(243, 2, 50, 0.004), champion: f(243, 0, null, 0), championVersion: 1, marginPct: 5, shadowChallenger: false });
    expect(res).toEqual({ decision: 'inconclusive', reason: 'Inconclusive: v23 made 2 trades and v1 0 on 243 history rounds — nothing to compare yet.' });
    expect(isInconclusive({ error: res.reason })).toBe(true);
    expect(isInconclusive({ error: 'History replay +0.004 per round does not beat' })).toBe(false);
    expect(isInconclusive({ error: null })).toBe(false);
    const zero = decideAfterHistoryReplay({ version: 5, candidate: f(100, 20, 50, 0), champion: f(100, 30, 50, 0), championVersion: 4, marginPct: 5, shadowChallenger: false });
    expect(zero.decision).toBe('inconclusive');
    expect(zero.reason).toBe('Inconclusive: v5 made 20 trades and v4 30 on 100 history rounds and both earned +0 per round — nothing to compare yet.');
    expect(decideAfterHistoryReplay({ version: 2, candidate: f(40, 0, null, 0), champion: null, championVersion: null, marginPct: 5, shadowChallenger: false })).toEqual({
      decision: 'inconclusive',
      reason: 'Inconclusive: v2 made 0 trades on 40 history rounds — nothing to compare yet.',
    });
  });

  it('rejects a candidate with too few trades against a champion that has enough, and one that does not beat the champion by the margin', () => {
    expect(decideAfterHistoryReplay({ version: 23, candidate: f(243, 2, 100, 0.01), champion: f(243, 31, 58, 0.012), championVersion: 1, marginPct: 5, shadowChallenger: false })).toEqual({
      decision: 'rejected',
      reason: 'v23 made only 2 trades on 243 history rounds (at least 10 needed to judge it); v1 earned +0.012 per round with 31 trades.',
    });
    const worse = decideAfterHistoryReplay({ version: 23, candidate: f(243, 31, 58, 0.004), champion: f(243, 28, 61, 0.012), championVersion: 1, marginPct: 5, shadowChallenger: false });
    expect(worse).toEqual({
      decision: 'rejected',
      reason: "History replay +0.004 per round does not beat the champion's +0.012 by 5 % (needs ≥ +0.017) over 243 history rounds (v23 31 trades, 58 % wins; v1 28 trades, 61 % wins, +0.012 per round).",
    });
    // the margin is at least +0.5 % per round, also when the champion is at 0 or negative
    expect(historyImprovementThreshold(0.012, 5)).toBeCloseTo(0.017, 6);
    expect(historyImprovementThreshold(0, 5)).toBe(MIN_HISTORY_IMPROVEMENT);
    expect(historyImprovementThreshold(-0.004, 5)).toBeCloseTo(0.001, 6);
    expect(historyImprovementThreshold(1, 5)).toBeCloseTo(1.05, 6);
    expect(HISTORY_MIN_TRADES).toBe(10);
  });

  it('promotes (or shadows) a candidate that beats the champion per round, also a never-trading champion, and judges alone without one', () => {
    const better = decideAfterHistoryReplay({ version: 23, candidate: f(243, 31, 58, 0.012), champion: f(243, 28, 61, -0.004), championVersion: 1, marginPct: 5, shadowChallenger: false });
    expect(better).toEqual({ decision: 'promote', reason: 'History replay +0.012 vs −0.004 per round over 243 history rounds (v23 31 trades, 58 % wins; v1 28 trades, 61 % wins, −0.004 per round).' });
    const shadow = decideAfterHistoryReplay({ version: 23, candidate: f(243, 31, 58, 0.012), champion: f(243, 28, 61, -0.004), championVersion: 1, marginPct: 5, shadowChallenger: true });
    expect(shadow.decision).toBe('shadow');
    expect(shadow.reason).toMatch(/ Shadowing live before promotion\.$/);
    // a champion that never trades (0, 0 trades) is beaten by anything earning ≥ +0.005 per round
    expect(decideAfterHistoryReplay({ version: 4, candidate: f(40, 40, 75, 0.1), champion: f(40, 0, null, 0), championVersion: 1, marginPct: 5, shadowChallenger: false })).toEqual({
      decision: 'promote',
      reason: 'History replay +0.1 vs +0 per round over 40 history rounds (v4 40 trades, 75 % wins; v1 0 trades, +0 per round).',
    });
    expect(decideAfterHistoryReplay({ version: 4, candidate: f(40, 40, 25, -0.3), champion: f(40, 0, null, 0), championVersion: 1, marginPct: 5, shadowChallenger: false })).toMatchObject({
      decision: 'rejected',
      reason: expect.stringMatching(/^History replay −0\.3 per round does not beat the champion's \+0 by 5 % \(needs ≥ \+0\.005\) over 40 history rounds \(v4 40 trades, 25 % wins; v1 0 trades, \+0 per round\)\.$/),
    });
    // no champion figures: judged on its own return per round
    expect(decideAfterHistoryReplay({ version: 2, candidate: f(40, 12, 58, 0.009), champion: null, championVersion: 1, marginPct: 5, shadowChallenger: false })).toEqual({
      decision: 'promote',
      reason: 'History replay: v2 12 trades, 58 % wins, +0.009 per round over 40 history rounds — no champion figures to compare with.',
    });
    expect(decideAfterHistoryReplay({ version: 2, candidate: f(40, 12, 40, -0.02), champion: null, championVersion: 1, marginPct: 5, shadowChallenger: false })).toEqual({
      decision: 'rejected',
      reason: 'History replay: v2 12 trades, 40 % wins, −0.02 per round over 40 history rounds — it does not earn at least +0.005 per round on its own.',
    });
    expect(describeHistoryReplay({ episodes: 243, trades: 12, winPct: 58.3, returnPerEpisode: 0.009 })).toBe('12 trades, 58 % wins, +0.009 per round over 243 rounds');
    expect(describeHistoryReplay({ episodes: 1, trades: 0, winPct: null, returnPerEpisode: 0 })).toBe('0 trades, +0 per round over 1 round');
  });

  it('the stored historyReplay of a version survives the state sanitizer (leniently)', () => {
    const state = sanitizeStoredLiveState({
      championVersion: 1,
      versions: [
        { version: 1, status: 'champion', historyReplay: { episodes: 243, trades: 31, winPct: 58.06, returnPerDollar: 0.094, returnPerEpisode: 0.012 } },
        { version: 2, status: 'rejected', historyReplay: { episodes: 40, trades: null, winPct: 'x', returnPerEpisode: -0.3 } },
        { version: 3, status: 'rejected', historyReplay: 'nope' },
        { version: 4, status: 'rejected' },
      ],
    });
    expect(state.versions.map((v) => v.historyReplay)).toEqual([
      { episodes: 243, trades: 31, winPct: 58.06, returnPerDollar: 0.094, returnPerEpisode: 0.012 },
      { episodes: 40, trades: 0, winPct: null, returnPerDollar: null, returnPerEpisode: -0.3 },
      undefined,
      undefined,
    ]);
  });
});

describe('history replay prompts (§21.6)', () => {
  function cfg(runtime: LiveRuntime): LiveConfig {
    return {
      objective: 'trade the 5-minute Up/Down rounds once per round or skip',
      feed: { kind: 'file', path: 'feed.jsonl', format: 'jsonl' },
      intervalSeconds: 1,
      rewardRules: [
        { id: 'profit', sign: '+', weight: 1, description: 'settled with a profit' },
        { id: 'loss', sign: '-', weight: 1, description: 'settled with a loss' },
      ],
      rewardMode: 'code',
      rewardDelaySteps: 1,
      actionMode: 'shadow',
      policyKind: 'code',
      policyModel: null,
      runtime,
      learnEveryObservations: null,
      learnEveryMinutes: null,
      evaluationWindow: 100,
      promoteMarginPct: 5,
      shadowChallenger: false,
      shadowObservations: 36,
      maxPolicyVersions: null,
      decisionTimeoutSeconds: 5,
      episodeSeconds: 300,
    };
  }
  function run(c: LiveConfig, versions: LivePolicyVersion[] = []): ReinforceRun {
    return { id: 'r1', title: 'Desk', config: { kind: 'live', goal: c.objective, workspace: 'C:/tmp/desk', live: c }, live: { versions }, learnings: [] } as unknown as ReinforceRun;
  }
  const champion: LivePolicyVersion = {
    version: 1,
    createdAt: 1,
    status: 'champion',
    path: '.localclaude/live/policies/v1',
    sessionId: null,
    commit: null,
    approach: 'calibrated edge',
    summary: '',
    replayReward: 0.012,
    baselineReplayReward: null,
    shadowReward: null,
    shadowSteps: 0,
    liveReward: null,
    liveSteps: 0,
    learnings: [],
    error: null,
    historyReplay: { episodes: 243, trades: 31, winPct: 58, returnPerDollar: 0.094, returnPerEpisode: 0.012 },
  };
  const commands: HarnessCommands = {
    interpreter: 'Python 3.12',
    rewardTest: 'py reward_test.py',
    dryrun: 'py dryrun.py --policy .localclaude/live/policies/v1',
    replay: (v) => `py replay.py --policy .localclaude/live/policies/v${v}`,
    historyReplay: (v) => `py history_replay.py --policy .localclaude/live/policies/v${v} --adapter .localclaude/live/history_adapter.py --history july=C:/data/july --episodes-from 0.6 --max-episodes 400 --calibration .localclaude/live/calibration-train.json`,
  };

  it('the adapter contract and its summary carry the optional synthetic_observation, and the source check finds it', () => {
    const c = cfg('python');
    const py = buildHistoryAdapterPrompt({ run: run(c), cfg: c, runtime: 'python', evidenceCommand: null, history: [], samples: [], existing: false });
    expect(py).toContain('def synthetic_observation(episode, row, revealed, position=None):   # OPTIONAL — enables the history replay (how versions are judged)');
    expect(py).toContain('`revealed` a list of (episode_id, outcome) of episodes');
    expect(py).toContain('Return None when the source cannot be made to look like the live feed.');
    expect(py).toContain('NEVER episode["outcome"]');
    expect(py).toContain('Also write `synthetic_observation(episode, row, revealed)` whenever the history rows carry what the live feed carries');
    expect(py).toContain('so `live_row(synthetic_observation(...))` gives back the row');
    // §21.9: the fill delay, the bids and the held position
    expect(py).toContain('FILL_DELAY_SECONDS = 2        # OPTIONAL — seconds between an order and its fill');
    expect(py).toContain('"bid": {"Up": 0.63, "Down": 0.36}}      # OPTIONAL — the best bid of each side (what a held side SELLS for)');
    expect(py).toContain('`position` is None when flat, else the position the replay holds after a filled buy: {"side", "paid", "shares",');
    expect(py).toContain('declare `FILL_DELAY_SECONDS` when the live environment fills an order some seconds after the request');
    expect(py).toContain('give `synthetic_observation` the 4th parameter `position` (None when flat)');
    const nc = cfg('node');
    const js = buildHistoryAdapterPrompt({ run: run(nc), cfg: nc, runtime: 'node', evidenceCommand: null, history: [], samples: [], existing: false });
    expect(js).toContain('export function syntheticObservation(episode, row, revealed, position) {}   // OPTIONAL — enables the history replay (how versions are judged):');
    expect(js).toContain('`revealed` = [[episodeId, outcome], …] of episodes that ended before this moment');
    expect(js).toContain('Also write `syntheticObservation(episode, row, revealed)`');
    expect(js).toContain("export const FILL_DELAY_SECONDS = 2;   // OPTIONAL — seconds between an order and its fill");
    expect(js).toContain('declare all four parameters, no default value');
    expect(js).toContain('give `syntheticObservation` the 4th parameter `position` (null when flat)');
    for (const runtime of ['python', 'node'] as const) {
      expect(adapterHasSyntheticObservation(historyAdapterSource(runtime), runtime)).toBe(true);
      expect(adapterHasSyntheticObservation(historyAdapterSource(runtime, { noSynthetic: true }), runtime)).toBe(false);
      expect(adapterHasSyntheticObservation(historyAdapterSource(runtime, { broken: true }), runtime)).toBe(false);
    }
    expect(adapterHasSyntheticObservation('export const syntheticObservation = (episode, row, revealed) => null;\n', 'node')).toBe(true);
    expect(adapterHasSyntheticObservation('function syntheticObservation() {}\nexport { SIDES, syntheticObservation };\n', 'node')).toBe(true);
    expect(adapterHasSyntheticObservation('# synthetic_observation is not written\nasync def synthetic_observation(episode, row, revealed):\n    return None\n', 'python')).toBe(true);
    expect(adapterHasSyntheticObservation('def live_row(o):\n    return synthetic_observation\n', 'python')).toBe(false);
  });

  it('the improve prompt says how the run judges the version, shows the champion\'s history figures and the command', () => {
    const c = cfg('python');
    const text = buildImprovePrompt({
      run: run(c, [champion]),
      cfg: c,
      runtime: 'python',
      version: 23,
      champion,
      championNotes: '# Approach: calibrated edge',
      window: { from: 1, holdoutStart: 81, to: 100, trainCount: 80, holdoutCount: 20 },
      best: [],
      worst: [],
      lessons: [],
      commands,
      regenerateRules: [],
      rollingReward: 0.01,
      historyReplay: { episodes: 243, minTrades: 10, champion: champion.historyReplay! },
    });
    expect(text).toContain('# How the run judges v23 (history replay)');
    expect(text).toContain('The run judges v23 on 243 history rounds it has never fitted its calibration on (the policy reads the train-only table during the replay) — expect few trades per round; what counts is the return per round and the win rate at the prices paid.');
    expect(text).toContain('v23 needs at least 10 scored trades and a better return per round than the champion to be promoted.');
    // §21.9: the fill delay and selling early are part of how the version is judged
    expect(text).toContain("Orders fill the adapter's FILL_DELAY_SECONDS later at the price then");
    expect(text).toContain('sells it at the bid then — bid × shares − 1 per $ instead of waiting for settlement — and ends the round (a SELL is never a buy)');
    expect(text).toContain('Champion v1 on those rounds: 31 trades, 58 % wins, +0.012 per round over 243 history rounds.');
    expect(text).toContain(`Replay on history: \`${commands.historyReplay!(23)}\` — run it before you finish and quote its returnPerEpisode, trades and winPct in NOTES.md.`);
    expect(text).toContain(`Judge yourself the way the run does (section "How the run judges v23"): \`${commands.historyReplay!(23)}\` replays v23 on the 243 holdout history rounds`);
    expect(text).toContain(`- Replay on history (the holdout rounds of the old data, one scored trade per round — how the run judges versions): \`${commands.historyReplay!(1)}\``);
    // the versions list carries the figures too
    expect(text).toContain('- v1 [champion] · "calibrated edge" · history 31 trades, 58 % wins, +0.012 per round over 243 history rounds · replay 0.012');
    // without a champion replay, and without history at all
    expect(historyReplaySection(23, champion, { episodes: 0, minTrades: 10, champion: null }, commands)).toContain('The run judges v23 on the holdout rounds of the history it has never fitted');
    expect(historyReplaySection(23, champion, { episodes: 0, minTrades: 10, champion: null }, commands)).toContain('The champion could not be replayed on the history');
    expect(historyReplaySection(23, champion, null, commands)).toBe('');
    const plain = buildImprovePrompt({
      run: run(c, [champion]),
      cfg: c,
      runtime: 'python',
      version: 23,
      champion,
      championNotes: '',
      window: { from: 1, holdoutStart: 81, to: 100, trainCount: 80, holdoutCount: 20 },
      best: [],
      worst: [],
      lessons: [],
      commands: { ...commands, historyReplay: null },
      regenerateRules: [],
      rollingReward: null,
    });
    expect(plain).not.toContain('How the run judges');
    expect(plain).not.toContain('Replay on history');
  });
});

// ───────────────────────────── engine (node) ─────────────────────────────

interface BuilderCall {
  sessionId: string;
  text: string;
  opts: { maxAgentTurns?: number; permissionMode?: PermissionMode } | undefined;
  title: string;
  iteration: number;
}

let tmp: string;
let ws: string;
let dataDir: string;
let git: Git;
let settings: GlobalSettings;
let runsById: Map<string, ReinforceRun>;
let threadEntries: { runId: string; entry: RunThreadEntry }[];
let calls: BuilderCall[];
let childSessions: Map<string, { title: string; iteration: number }>;
let builder: (call: BuilderCall) => Promise<RunOutcome>;
let controllers: LiveController[];
let sessionCounter = 0;

function fakeOllama(): OllamaClient {
  return {
    baseUrl: 'http://fake',
    version: async () => '0.0.0',
    listModels: async () => [],
    getModel: async () => null,
    chatStream: async function* () {},
    chat: async (req: OllamaChatRequest) => ({
      // §22.2: the market check asks for {regime, effect, why, suggestion, reviewNow}
      content: JSON.stringify(
        JSON.stringify(req.messages ?? []).includes('reviewNow')
          ? { regime: 'candles falling 0.4 %', effect: 'hurts', why: 'the Up bets lost while the candles fell', suggestion: 'skip Up bets while the candles fall', reviewNow: false }
          : { learnings: ['The edge lives in the second half of the round.'], general: [false] },
      ),
      thinking: '',
      toolCalls: [],
      doneReason: 'stop',
      promptEvalCount: 1,
      evalCount: 1,
      evalDurationNs: 1,
    }),
  } as unknown as OllamaClient;
}

function makeController(extraOptions: LiveControllerOptions = {}): LiveController {
  const deps: LiveDeps = {
    getRun: (id) => runsById.get(id),
    saveRun: (run) => {
      runsById.set(run.id, run);
    },
    broadcast: (_event: ServerEvent) => undefined,
    runs: {
      runAndWait: async (sessionId, input, opts) => {
        const session = childSessions.get(sessionId);
        if (!session) throw new Error('unknown child session');
        const call: BuilderCall = { sessionId, text: input.text, opts, ...session };
        calls.push(call);
        return builder(call);
      },
      abort: () => true,
      forceStop: () => true,
    },
    createChildSession: (_run, opts) => {
      const id = `child-${++sessionCounter}`;
      childSessions.set(id, { title: opts.title, iteration: opts.iteration });
      return { id } as Session;
    },
    getOllama: () => fakeOllama(),
    getSettings: () => settings,
    dataDir: () => dataDir,
    onThreadEvent: (runId, entry) => {
      threadEntries.push({ runId, entry });
    },
  };
  const controller = createLiveController(deps, {
    git,
    minRewardedSteps: 20,
    broadcastIntervalMs: 20,
    tickMs: 50,
    startGraceMs: 300,
    feedBackoffMinMs: 100,
    feedBackoffMaxMs: 400,
    sampleTimeoutMs: 8000,
    setupRepairRounds: 1,
    // the never-trading champion of this test must not be replaced by the no-trade watchdog
    deadPolicyMinDecisions: 1_000_000,
    deadPolicyMinutes: 1_000_000,
    ...extraOptions,
  });
  controllers.push(controller);
  return controller;
}

const RULES = [
  { id: 'profit', sign: '+' as const, weight: 1, description: 'the position settled with a profit' },
  { id: 'loss', sign: '-' as const, weight: 1, description: 'the position settled with a loss' },
];

function makeRun(live: Partial<LiveConfig> = {}, config: Partial<ReinforceConfig> = {}): ReinforceRun {
  const liveConfig: LiveConfig = {
    objective: 'trade the 5-minute Up/Down rounds: buy the side with an edge once per round, or skip the round',
    feed: { kind: 'file', path: 'feed.jsonl', format: 'jsonl' },
    intervalSeconds: 5,
    rewardRules: RULES.map((r) => ({ ...r })),
    rewardMode: 'code',
    rewardDelaySteps: 1,
    actionMode: 'shadow',
    policyKind: 'code',
    policyModel: null,
    runtime: 'node',
    learnEveryObservations: null,
    learnEveryMinutes: null,
    evaluationWindow: 100,
    promoteMarginPct: 5,
    shadowChallenger: false,
    shadowObservations: 36,
    maxPolicyVersions: null,
    decisionTimeoutSeconds: 5,
    mission: 'Each 5-minute round: at most ONE position (Up or Down) or skip the round. Enter only on a calibrated edge.',
    baseFacts: [{ id: 'round_length', text: 'One round lasts 300 s.', source: 'you', verified: true }],
    ...live,
  };
  const now = Date.now();
  const run: ReinforceRun = {
    id: `${now.toString(16)}${Math.floor(Math.random() * 0xffffff).toString(16)}`.padEnd(16, '0').slice(0, 16),
    title: 'Rounds desk',
    createdAt: now,
    updatedAt: now,
    config: {
      kind: 'live',
      goal: liveConfig.objective,
      workspace: ws,
      successCriteria: '',
      checks: [],
      appStartCommand: null,
      appUrl: null,
      appReadyPattern: null,
      builderModel: 'builder:latest',
      judgeModel: 'judge:latest',
      effort: 'medium',
      contextWindow: 8192,
      maxIterations: 8,
      maxMinutes: null,
      targetScore: 90,
      patience: 1,
      stepsPerIteration: 40,
      yolo: true,
      keepBest: true,
      live: liveConfig,
      ...config,
    },
    status: 'draft',
    phase: 'setup',
    phaseDetail: null,
    branch: null,
    iterations: [],
    bestIteration: null,
    bestScore: null,
    learnings: [],
    stopReason: null,
    live: initialLiveRunState(),
    thread: [],
    pendingInstructions: [],
  };
  runsById.set(run.id, run);
  return run;
}

function layout() {
  return liveLayout(ws, 'node');
}

function versionEntry(version: number, status: LivePolicyVersion['status'], approach: string): LivePolicyVersion {
  return {
    version,
    status,
    path: `.localclaude/live/policies/v${version}`,
    approach,
    summary: '',
    replayReward: null,
    baselineReplayReward: null,
    shadowReward: null,
    shadowSteps: 0,
    liveReward: null,
    liveSteps: 0,
    createdAt: Date.now(),
    sessionId: null,
    commit: null,
    learnings: [],
    error: null,
  };
}

/** A reward that varies with the data (so the blind-reward watch stays quiet) but ignores the action: both versions score alike on the live holdout. */
const NOISE_REWARD = [
  'export const REWARD_DELAY_STEPS = 1;',
  'export function reward(history, t) {',
  '  const noise = ((history[t].observation || {}).round || {}).noise ?? 0;',
  '  return { breakdown: { profit: noise > 0 ? noise : 0, loss: noise < 0 ? -noise : 0 } };',
  '}',
  '',
].join('\n');
const NOISE_REWARD_TEST = [
  "import assert from 'node:assert/strict';",
  'export function testProfit(reward) { const r = reward([{ seq: 1, observation: { round: { noise: 0.5 } }, action: null }, { seq: 2, observation: { round: { noise: 0 } }, action: null }], 0).breakdown; assert.equal(r.profit, 0.5); assert.equal(r.loss, 0); }',
  'export function testLoss(reward) { const r = reward([{ seq: 1, observation: { round: { noise: -0.5 } }, action: null }, { seq: 2, observation: { round: { noise: 0 } }, action: null }], 0).breakdown; assert.equal(r.loss, 0.5); assert.equal(r.profit, 0); }',
  '',
].join('\n');

function writePolicy(version: number, kind: HistoryToyPolicy, approach: string): void {
  writeFile(layout().policyEntry(version), historyToyPolicySource('node', kind));
  writeFile(layout().notes(version), `# Approach: ${approach}\n\n${approach}.\n\n\`\`\`signals\n[{"name": "edge", "role": "entry filter", "weight": 1}]\n\`\`\`\n`);
}

function describeRun(run: ReinforceRun): string {
  const thread = threadEntries
    .filter((e) => e.runId === run.id)
    .map(({ entry }) => `${entry.kind}${'event' in entry ? `/${String(entry.event)}` : ''}: ${'text' in entry ? String(entry.text).slice(0, 400) : ''}`);
  return `status ${run.status}, phase ${run.phase} (${run.phaseDetail}), stop reason ${run.stopReason}, steps ${run.live?.metrics.steps}\nversions: ${JSON.stringify(run.live?.versions.map((v) => [v.version, v.status, v.error]))}\nthread:\n${thread.join('\n')}`;
}

async function until<T>(fn: () => T | null | undefined | false, timeoutMs = 30_000, label = 'condition', run: ReinforceRun | null = null): Promise<T> {
  const started = Date.now();
  for (;;) {
    const value = fn();
    if (value) return value;
    if (Date.now() - started > timeoutMs) throw new Error(`${label} not met within ${timeoutMs} ms${run ? ` — ${describeRun(run)}` : ''}`);
    await new Promise((r) => setTimeout(r, 10));
  }
}

function versionOf(run: ReinforceRun, version: number): LivePolicyVersion | undefined {
  return run.live!.versions.find((v) => v.version === version);
}

function policyTexts(run: ReinforceRun, version: number): string[] {
  return threadEntries.flatMap(({ runId, entry }) => (runId === run.id && entry.kind === 'policy' && entry.version === version ? [entry.text] : []));
}

function eventsOf(run: ReinforceRun, event: string): string[] {
  return threadEntries.flatMap(({ runId, entry }) => (runId === run.id && entry.kind === 'event' && entry.event === event ? [entry.text] : []));
}

describe('live engine — improvement cycles decided on the history (§21.6, node)', () => {
  beforeEach(() => {
    tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-live-history-engine-'));
    ws = path.join(tmp, 'project');
    dataDir = path.join(tmp, 'data');
    fs.mkdirSync(ws);
    fs.mkdirSync(dataDir);
    const globalConfig = path.join(tmp, 'gitconfig');
    fs.writeFileSync(globalConfig, '');
    git = new Git({ env: { GIT_CONFIG_GLOBAL: globalConfig, GIT_CONFIG_NOSYSTEM: '1', GIT_CEILING_DIRECTORIES: tmp } });
    settings = defaultSettings();
    runsById = new Map();
    threadEntries = [];
    calls = [];
    childSessions = new Map();
    builder = async () => ({ reason: 'completed' });
    controllers = [];
  });

  afterEach(async () => {
    for (const c of controllers) await c.shutdown();
    expect(activeHarnessPids()).toEqual([]);
    fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
  });

  it('inconclusive without trades (no patience hit), rejected when worse, promoted when better; the live replay decides once synthetic_observation is gone', async () => {
    const historyDir = path.join(tmp, 'july');
    writeSyntheticHistory(historyDir, 100, 7);
    const liveRounds = writeSyntheticHistory(path.join(tmp, 'live-src'), 14, 42);
    const lines = liveObservationLines(liveRounds).map((l) => JSON.stringify((JSON.parse(l) as { observation: unknown }).observation));
    const feedFile = path.join(ws, 'feed.jsonl');
    fs.writeFileSync(feedFile, '');
    writeFile(layout().historyAdapter, historyAdapterSource('node'));
    writeFile(layout().samples, `${lines.slice(30, 33).join('\n')}\n`);
    writeFile(layout().reward, NOISE_REWARD);
    writeFile(layout().rewardTest, NOISE_REWARD_TEST);
    writePolicy(1, 'never', 'never trades');
    const controller = makeController();
    const run = makeRun({ history: [{ id: 'july', path: historyDir, note: 'July rounds' }] });
    const live = run.live!;
    live.championVersion = 1;
    live.versions = [versionEntry(1, 'champion', 'never trades')];
    live.rewardFunctionPath = '.localclaude/live/reward.mjs';
    live.rewardFunctionApproved = true;
    const kinds: HistoryToyPolicy[] = ['never', 'against', 'edge', 'against'];
    builder = async (call) => {
      const m = /Build policy version (\d+)/.exec(call.text);
      if (!m) throw new Error(`unexpected builder prompt: ${call.text.slice(0, 160)}`);
      const version = Number(m[1]);
      writePolicy(version, kinds[version - 2], `${kinds[version - 2]} policy`);
      return { reason: 'completed' };
    };

    await controller.start(run.id);
    await until(() => run.status === 'running' && run.phase === 'live' && run.live!.metrics.feedStatus === 'running', 90_000, 'live loop', run);
    expect(calls).toHaveLength(0);
    // the evidence at start wrote both tables: the full one and the train-only one (60 of 100 July rounds)
    expect(run.live!.evidence).toMatchObject({ adapterOk: true });
    expect(fs.existsSync(layout().calibration)).toBe(true);
    const train = JSON.parse(fs.readFileSync(layout().calibrationTrain, 'utf8')) as Record<string, unknown>;
    expect(train).toMatchObject({ episodes: 60, trainFraction: 0.6, holdout: { july: { from: 60, total: 100 } } });

    fs.appendFileSync(feedFile, `${lines.join('\n')}\n`);
    await until(() => run.live!.metrics.steps >= 150 && run.live!.recentSteps.filter((s) => s.reward !== null).length >= 20, 120_000, 'rewarded steps', run);
    // §22.1: every live step publishes the champion's decision for the environment's own UI
    expect(JSON.parse(fs.readFileSync(layout().decision, 'utf8'))).toMatchObject({ runId: run.id, championVersion: 1, current: { version: 1, traded: false } });

    // cycle 1 → v2 never trades, like the champion: inconclusive
    await controller.learnNow(run.id);
    await until(() => !run.live!.learning && versionOf(run, 2)?.status === 'rejected', 120_000, 'v2 evaluated', run);
    const v2 = versionOf(run, 2)!;
    // the noise reward ignores the action, so both versions score alike on the live holdout (not necessarily 0)
    expect(v2.error).toMatch(/^Inconclusive: v2 made 0 trades and v1 0 on 40 history rounds — nothing to compare yet\. Live holdout replay (-?[\d.]+) vs \1\.$/);
    expect(isInconclusive(v2)).toBe(true);
    expect(v2.historyReplay).toEqual({ episodes: 40, trades: 0, winPct: null, returnPerDollar: null, returnPerEpisode: 0 });
    expect(v2.replayReward).toBe(0);
    expect(v2.baselineReplayReward).toBe(0);
    expect(versionOf(run, 1)!.historyReplay).toEqual({ episodes: 40, trades: 0, winPct: null, returnPerDollar: null, returnPerEpisode: 0 });
    expect(policyTexts(run, 2)).toContainEqual(expect.stringMatching(/^v2 was not promoted — Inconclusive: v2 made 0 trades and v1 0 on 40 history rounds — nothing to compare yet\./));
    // the builder saw how it is judged, the champion's figures and the command (with the train table)
    const prompt2 = calls[0].text;
    expect(prompt2).toContain('# How the run judges v2 (history replay)');
    expect(prompt2).toContain('The run judges v2 on 40 history rounds it has never fitted its calibration on');
    expect(prompt2).toContain('Champion v1 on those rounds: 0 trades, +0 per round over 40 history rounds.');
    expect(prompt2).toMatch(/Replay on history: `[^`\n]*history_replay\.mjs --policy \.localclaude\/live\/policies\/v2 --adapter \.localclaude\/live\/history_adapter\.mjs --history july=[^`\n]* --episodes-from 0\.6 --max-episodes 400 --calibration \.localclaude\/live\/calibration-train\.json`/);
    expect(prompt2).toContain('- Replay on history (the holdout rounds of the old data, one scored trade per round — how the run judges versions)');
    expect(prompt2).not.toContain('# Exploration');

    // cycle 2 → v3 bets against the signal: rejected on the history (patience was not touched by the inconclusive v2)
    await controller.learnNow(run.id);
    await until(() => !run.live!.learning && versionOf(run, 3)?.status === 'rejected', 120_000, 'v3 evaluated', run);
    expect(calls[1].text).not.toContain('# Exploration');
    expect(calls[1].text).toContain('- v2 [rejected] · "never policy" · history 0 trades, +0 per round over 40 history rounds · replay 0 vs champion 0');
    const v3 = versionOf(run, 3)!;
    expect(isInconclusive(v3)).toBe(false);
    expect(v3.historyReplay!.episodes).toBe(40);
    expect(v3.historyReplay!.trades).toBe(40);
    expect(v3.historyReplay!.winPct).toBeLessThan(45);
    expect(v3.replayReward).toBeLessThan(0);
    expect(v3.baselineReplayReward).toBe(0);
    expect(policyTexts(run, 3)).toContainEqual(
      expect.stringMatching(/^v3 was rejected — History replay −0\.\d+ per round does not beat the champion's \+0 by 5 % \(needs ≥ \+0\.005\) over 40 history rounds \(v3 40 trades, \d+ % wins; v1 0 trades, \+0 per round\)\. Live holdout replay [-\d.]+ vs [-\d.]+\./),
    );

    // cycle 3 → v4 trades the calibrated edge: promoted on the history although the live replay sees no difference
    await controller.learnNow(run.id);
    await until(() => !run.live!.learning && ['rejected', 'champion'].includes(versionOf(run, 4)?.status ?? ''), 120_000, 'v4 evaluated', run);
    // one real rejection in a row ≥ patience 1 → the exploration hint
    expect(calls[2].text).toContain('# Exploration');
    const v4 = versionOf(run, 4)!;
    expect(v4.status).toBe('champion');
    expect(run.live!.championVersion).toBe(4);
    expect(v4.historyReplay!.trades).toBeGreaterThanOrEqual(30);
    expect(v4.historyReplay!.winPct).toBeGreaterThan(55);
    expect(v4.historyReplay!.returnPerEpisode).toBeGreaterThan(0.005);
    expect(v4.replayReward).toBe(v4.historyReplay!.returnPerEpisode);
    expect(v4.baselineReplayReward).toBe(0);
    expect(policyTexts(run, 4)).toContainEqual(
      expect.stringMatching(/^v4 is the new champion — History replay \+0\.\d+ vs \+0 per round over 40 history rounds \(v4 \d+ trades, \d+ % wins; v1 0 trades, \+0 per round\)\. Live holdout replay [-\d.]+ vs [-\d.]+\./),
    );

    // the adapter loses synthetic_observation → the live holdout replay decides again (both score alike → rejected)
    writeFile(layout().historyAdapter, historyAdapterSource('node', { noSynthetic: true }));
    await controller.learnNow(run.id);
    await until(() => !run.live!.learning && versionOf(run, 5)?.status === 'rejected', 120_000, 'v5 evaluated', run);
    expect(calls[3].text).not.toContain('How the run judges');
    expect(calls[3].text).not.toContain('Replay on history');
    const v5 = versionOf(run, 5)!;
    expect(v5.historyReplay).toBeUndefined();
    expect(policyTexts(run, 5)).toContainEqual(expect.stringMatching(/^v5 was rejected — Holdout replay [-\d.]+ does not beat the champion's [-\d.]+ by 5%/));
    expect(eventsOf(run, 'error')).toEqual([]);
    await controller.stop(run.id);
  }, 300_000);

  it('§22.2: records the champion\'s bets, runs a market check every 2 settled bets and reviews after 4 — the review prompt lists them', async () => {
    const historyDir = path.join(tmp, 'july');
    writeSyntheticHistory(historyDir, 60, 7);
    const liveRounds = writeSyntheticHistory(path.join(tmp, 'live-src'), 14, 42);
    const lines = liveObservationLines(liveRounds).map((l) => JSON.stringify((JSON.parse(l) as { observation: unknown }).observation));
    const feedFile = path.join(ws, 'feed.jsonl');
    fs.writeFileSync(feedFile, '');
    writeFile(layout().historyAdapter, historyAdapterSource('node'));
    writeFile(layout().samples, `${lines.slice(30, 33).join('\n')}\n`);
    writeFile(layout().reward, NOISE_REWARD);
    writeFile(layout().rewardTest, NOISE_REWARD_TEST);
    writePolicy(1, 'against', 'bets every round');
    const controller = makeController();
    const run = makeRun({ history: [{ id: 'july', path: historyDir, note: 'July rounds' }], learnEveryTrades: 4, marketCheckEveryTrades: 2 });
    const live = run.live!;
    live.championVersion = 1;
    live.versions = [versionEntry(1, 'champion', 'bets every round')];
    live.rewardFunctionPath = '.localclaude/live/reward.mjs';
    live.rewardFunctionApproved = true;
    builder = async (call) => {
      const m = /Build policy version (\d+)/.exec(call.text);
      if (m) writePolicy(Number(m[1]), 'never', 'never policy');
      return { reason: 'completed' };
    };
    await controller.start(run.id);
    await until(() => run.status === 'running' && run.phase === 'live' && run.live!.metrics.feedStatus === 'running', 90_000, 'live loop', run);
    fs.appendFileSync(feedFile, `${lines.join('\n')}\n`);
    // the review starts from the bet count (no observation / time trigger is configured)
    await until(() => calls.length >= 1, 120_000, 'review after 4 settled bets', run);
    const prompt = calls[0].text;
    expect(prompt).toContain('# The bets since the last review (what happened)');
    expect(prompt).toContain('This review runs after 4 settled bets.');
    expect(prompt).toMatch(/v1 (Up|Down) — "edge/);
    expect(prompt).toContain('# Market checks since the last review');
    expect(prompt).toContain('candles falling 0.4 % — effect on the bets: hurts');
    const checks = eventsOf(run, 'phase').filter((t) => t.startsWith('Market check:'));
    expect(checks.length).toBeGreaterThanOrEqual(1);
    expect(checks[0]).toContain('Next review after');
    expect(run.live!.marketChecks!.length).toBeGreaterThanOrEqual(1);
    const bets = run.live!.bets!;
    expect(bets.filter((b) => b.settledAt !== null).length).toBeGreaterThanOrEqual(4);
    expect(bets.every((b) => b.version === 1 && (b.side === 'Up' || b.side === 'Down'))).toBe(true);
    expect(run.live!.tradesSinceReview!).toBeLessThan(4);
    await controller.stop(run.id);
  }, 300_000);
});
