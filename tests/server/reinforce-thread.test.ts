import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { ReinforceConfig, ReinforceIteration, ReinforceRun } from '../../src/shared/protocol';
import type { LivePolicyStatus, LivePolicyVersion } from '../../src/shared/reinforce';
import type { RunThreadEntry } from '../../src/shared/reinforceThread';
import { defaultSettings } from '../../src/server/config';
import {
  detectRunKind,
  draftFeed,
  evaluateConfigPatch,
  parseCoordinatorDecision,
  parseDraftReply,
  parseIntervalSeconds,
  parseRewardStatements,
} from '../../src/server/reinforce/coordinator';
import { ReinforceStore, initialEngineState, initialLiveState } from '../../src/server/reinforce/store';
import {
  CONVERSATION_KEEP_MS,
  INTERRUPTED_COORDINATOR_TEXT,
  THREAD_HARD_MAX_ENTRIES,
  THREAD_MAX_ENTRIES,
  appendThreadEntry,
  changedConfigFields,
  consumeInstructions,
  describeConfigChanges,
  dropPendingInstruction,
  initialThreadSync,
  looksLikeQuestion,
  restoreInstructions,
  syncThread,
  trimThread,
} from '../../src/server/reinforce/thread';
import { normalizeReinforceConfig } from '../../src/server/reinforce/validate';

let tmp: string;
let ws: string;
const settings = { ...defaultSettings(), defaultCodeModel: 'coder:latest' };

beforeEach(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-rf-thread-'));
  ws = path.join(tmp, 'project');
  fs.mkdirSync(ws);
});

afterEach(() => {
  fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 });
});

function goalConfig(overrides: Record<string, unknown> = {}): ReinforceConfig {
  return normalizeReinforceConfig(
    { goal: 'Build a status page', workspace: ws, builderModel: 'coder:latest', checks: [{ id: 'j', kind: 'judge', label: 'Meets the goal' }], ...overrides },
    settings,
  );
}

function liveConfig(): ReinforceConfig {
  return normalizeReinforceConfig(
    {
      kind: 'live',
      workspace: ws,
      builderModel: 'coder:latest',
      live: {
        objective: 'Predict the next tick',
        feed: { kind: 'poll_command', command: 'python feed.py' },
        intervalSeconds: 2,
        rewardRules: [
          { sign: '+', description: 'right direction' },
          { sign: '-', description: 'wrong direction' },
        ],
      },
    },
    settings,
  );
}

function makeRun(config: ReinforceConfig, patch: Partial<ReinforceRun> = {}): ReinforceRun {
  return {
    id: 'aaaaaaaaaaaaaaaa',
    title: 'Run',
    createdAt: 1,
    updatedAt: 100,
    config,
    status: 'draft',
    phase: 'setup',
    phaseDetail: null,
    branch: null,
    iterations: [],
    bestIteration: null,
    bestScore: null,
    learnings: [],
    stopReason: null,
    thread: [],
    pendingInstructions: [],
    ...patch,
  };
}

function iteration(index: number, patch: Partial<ReinforceIteration> = {}): ReinforceIteration {
  return {
    index,
    startedAt: 1,
    endedAt: null,
    phase: 'planning',
    plan: '',
    sessionId: null,
    builderReport: '',
    score: null,
    delta: null,
    kept: null,
    commit: null,
    learnings: [],
    screenshots: [],
    error: null,
    ...patch,
  };
}

function version(v: number, status: LivePolicyStatus, patch: Partial<LivePolicyVersion> = {}): LivePolicyVersion {
  return {
    version: v,
    createdAt: 1,
    status,
    path: `.localclaude/live/policies/v${v}`,
    sessionId: null,
    commit: null,
    approach: '',
    summary: '',
    replayReward: null,
    baselineReplayReward: null,
    shadowReward: null,
    shadowSteps: 0,
    liveReward: null,
    liveSteps: 0,
    learnings: [],
    error: null,
    ...patch,
  };
}

function brief(e: RunThreadEntry): string {
  switch (e.kind) {
    case 'event':
      return `event:${e.event}:${e.text}`;
    case 'iteration':
      return `iteration:${e.index}:${e.stage}`;
    case 'policy':
      return `policy:v${e.version}:${e.status}`;
    case 'learnings':
      return `learnings:${e.items.join('|')}`;
    case 'operator_turn':
      return `operator_turn:${e.status}`;
    default:
      return `${e.kind}:${e.text}`;
  }
}

const user = (id: string, at: number): RunThreadEntry => ({ id, at, kind: 'user', text: id, appliedAt: null, appliedIn: null });

describe('run thread', () => {
  it('trims events first, then old conversation, and keeps recent conversation up to the hard cap', () => {
    const now = Date.now();
    const old = now - CONVERSATION_KEEP_MS - 1000;
    const entries: RunThreadEntry[] = [user('u_old', old)];
    for (let i = 0; i < 990; i++) entries.push({ id: `e${i}`, at: now - 5000 + i, kind: 'event', event: 'phase', text: `phase ${i}` });
    for (let i = 0; i < 20; i++) entries.push(user(`u${i}`, now));
    const trimmed = trimThread(entries, now);
    expect(trimmed).toHaveLength(THREAD_MAX_ENTRIES);
    expect(trimmed[0].id).toBe('u_old');
    expect(trimmed.some((e) => e.id === 'e10')).toBe(false);
    expect(trimmed.some((e) => e.id === 'e11')).toBe(true);

    const conversation: RunThreadEntry[] = [];
    for (let i = 0; i < 10; i++) conversation.push({ id: `old${i}`, at: old, kind: 'coordinator', text: 'x', replyTo: null, configPatch: null, patchState: null });
    for (let i = 0; i < 1000; i++) conversation.push(user(`new${i}`, now));
    const kept = trimThread(conversation, now, new Set(['old3']));
    expect(kept).toHaveLength(1001);
    expect(kept.some((e) => e.id === 'old3')).toBe(true);
    expect(kept.some((e) => e.id === 'old4')).toBe(false);

    const flood = Array.from({ length: THREAD_HARD_MAX_ENTRIES + 5 }, (_, i) => user(`n${i}`, now));
    expect(trimThread(flood, now)).toHaveLength(THREAD_HARD_MAX_ENTRIES);

    const run = makeRun(goalConfig(), { thread: Array.from({ length: THREAD_MAX_ENTRIES }, (_, i) => user(`te_old${i}`, old)) });
    run.pendingInstructions = [{ id: 'te_old0', text: 'still waiting', at: old }];
    appendThreadEntry(run, { kind: 'event', event: 'phase', text: 'new' }, now);
    expect(run.thread).toHaveLength(THREAD_MAX_ENTRIES);
    expect(run.thread![0].id).toBe('te_old0');
    expect(run.thread!.some((e) => e.id === 'te_old1')).toBe(false);
  });

  it('turns goal run state changes into ordered thread entries', () => {
    const run = makeRun(goalConfig());
    const sync = initialThreadSync();
    run.status = 'running';
    syncThread(run, sync, 10);
    run.iterations.push(iteration(0, { phase: 'baseline' }));
    syncThread(run, sync, 11);
    run.iterations[0].phase = 'done';
    syncThread(run, sync, 12);
    run.iterations.push(iteration(1));
    run.phase = 'planning';
    syncThread(run, sync, 13);
    syncThread(run, sync, 14);
    run.phase = 'learning';
    run.iterations[1].phase = 'learning';
    run.learnings = ['Run the build before testing in the browser.'];
    syncThread(run, sync, 15);
    run.iterations[1].phase = 'done';
    syncThread(run, sync, 16);
    run.status = 'completed';
    run.phase = 'done';
    run.stopReason = 'Target reached.';
    run.bestIteration = 1;
    run.bestScore = 95;
    syncThread(run, sync, 17);
    expect(run.thread!.map(brief)).toEqual([
      'event:started:Run started.',
      'iteration:0:started',
      'iteration:0:finished',
      'iteration:1:started',
      'event:phase:Planning iteration #1',
      'event:phase:Learning from iteration #1',
      'iteration:1:finished',
      'learnings:Run the build before testing in the browser.',
      'event:completed:Target reached.',
    ]);

    run.status = 'running';
    syncThread(run, sync, 18);
    expect(run.thread!.at(-1)).toMatchObject({ kind: 'event', event: 'started', text: 'Started again — continuing from the best version (iteration #1, score 95).' });
    run.iterations.push(iteration(2));
    syncThread(run, sync, 19);
    run.iterations.pop(); // never built (time budget) — its entry goes away
    syncThread(run, sync, 20);
    expect(run.thread!.some((e) => e.kind === 'iteration' && e.index === 2)).toBe(false);
    run.iterations.push(iteration(2));
    syncThread(run, sync, 21);
    expect(run.thread!.filter((e) => e.kind === 'iteration' && e.index === 2)).toHaveLength(1);
    run.status = 'paused';
    run.phase = 'paused';
    run.phaseDetail = 'Paused by you.';
    syncThread(run, sync, 22);
    expect(run.thread!.at(-1)).toMatchObject({ kind: 'event', event: 'paused', text: 'Paused by you.' });
  });

  it('reports live policy changes, consumed instructions, feed errors and reward approval once', () => {
    const run = makeRun(liveConfig(), { status: 'running', phase: 'live', live: initialLiveState() });
    run.thread!.push({ id: 'te_u1', at: 1, kind: 'user', text: 'Try momentum features', appliedAt: null, appliedIn: null });
    run.pendingInstructions = [{ id: 'te_u1', text: 'Try momentum features', at: 1 }];
    const sync = initialThreadSync(run);
    run.live!.versions.push(version(1, 'champion'));
    run.live!.championVersion = 1;
    syncThread(run, sync, 5);
    run.phase = 'improving';
    run.phaseDetail = 'Building v2';
    run.live!.learning = true;
    run.live!.versions.push(version(2, 'building'));
    run.pendingInstructions = []; // the live engine took it without marking it
    syncThread(run, sync, 6);
    expect(run.thread![0]).toMatchObject({ appliedAt: 6, appliedIn: 'Improvement cycle → v2' });
    run.live!.versions[1].status = 'candidate';
    syncThread(run, sync, 7);
    run.live!.versions[1] = { ...run.live!.versions[1], status: 'champion', replayReward: 0.5, baselineReplayReward: 0.25, approach: 'momentum' };
    run.live!.versions[0].status = 'retired';
    run.live!.championVersion = 2;
    run.live!.learning = false;
    run.phase = 'live';
    syncThread(run, sync, 8);
    run.live!.metrics.feedStatus = 'error';
    run.live!.metrics.feedError = 'HTTP 503';
    syncThread(run, sync, 9);
    run.live!.metrics.feedError = 'HTTP 503 (retry 2)';
    syncThread(run, sync, 10);
    run.live!.rewardFunctionApproved = true;
    syncThread(run, sync, 11);
    expect(run.thread!.map(brief)).toEqual([
      'user:Try momentum features',
      'policy:v1:champion',
      'event:phase:Improving the policy — Building v2',
      'policy:v2:candidate',
      'policy:v2:champion',
      'event:phase:Acting on live data with policy v2',
      'event:error:Data feed error: HTTP 503 — retrying.',
      'event:reward_approved:The reward function is approved — the policy may act on the data.',
    ]);
    expect(run.thread!.find((e) => e.kind === 'policy' && e.version === 2 && e.status === 'champion')).toMatchObject({
      text: 'v2 is the champion (replay 0.5 vs 0.25) — momentum',
    });
  });

  it('recognises plain questions that must not become builder instructions', () => {
    expect(looksLikeQuestion('What signals does the current policy use and has anything traded since my last instruction?')).toBe(true);
    expect(looksLikeQuestion('Is the desk still running?')).toBe(true);
    expect(looksLikeQuestion('  How often does it trade? ')).toBe(true);
    expect(looksLikeQuestion('Could it trade less often?')).toBe(true); // the operator keeps or drops it
    // instructions, statements and mixed messages stay instructions
    expect(looksLikeQuestion('Trade less often.')).toBe(false);
    expect(looksLikeQuestion('Only buy after a clear rise')).toBe(false);
    expect(looksLikeQuestion('Add a stop-loss. Can you do that?')).toBe(false);
    expect(looksLikeQuestion('Rewrite the policy to use momentum?')).toBe(false);
    expect(looksLikeQuestion('')).toBe(false);
  });

  it('consumes, restores and drops pending instructions', () => {
    const run = makeRun(goalConfig());
    for (const id of ['te_a', 'te_b', 'te_c']) {
      run.thread!.push({ id, at: 1, kind: 'user', text: id, appliedAt: null, appliedIn: null });
      run.pendingInstructions!.push({ id, text: `do ${id}`, at: id === 'te_a' ? 1 : 2 });
    }
    const taken = consumeInstructions(run, ['te_a', 'te_b'], 'Iteration 3', 50);
    expect(taken.map((t) => t.text)).toEqual(['do te_a', 'do te_b']);
    expect(run.pendingInstructions!.map((p) => p.id)).toEqual(['te_c']);
    expect(run.thread![0]).toMatchObject({ appliedAt: 50, appliedIn: 'Iteration 3' });
    restoreInstructions(run, taken);
    expect(run.pendingInstructions!.map((p) => p.id)).toEqual(['te_a', 'te_b', 'te_c']);
    expect(run.thread![1]).toMatchObject({ appliedAt: null, appliedIn: null });
    const sync = initialThreadSync(run);
    expect(dropPendingInstruction(run, 'te_b', sync)).toBe(true);
    expect(sync.pendingIds).toEqual(['te_a', 'te_c']);
    syncThread(run, sync, 60);
    expect(run.thread![1]).toMatchObject({ appliedAt: null }); // a dropped (answered) message is not "applied"
    expect(consumeInstructions(run, null, 'Iteration 4', 70).map((p) => p.id)).toEqual(['te_a', 'te_c']);
  });

  it('backfills stored runs without a thread, settles interrupted replies and saves them right away', async () => {
    const dataDir = path.join(tmp, 'data');
    const dir = path.join(dataDir, 'reinforce');
    fs.mkdirSync(dir, { recursive: true });
    const legacy: Partial<ReinforceRun> = makeRun(goalConfig(), {
      id: 'cccccccccccccccc',
      status: 'completed',
      phase: 'done',
      stopReason: 'Target reached: best score 95.',
      iterations: [iteration(0, { phase: 'done', startedAt: 5, endedAt: 6 }), iteration(1, { phase: 'done', startedAt: 7, endedAt: 8 })],
      learnings: ['Keep the status data in one JSON file.'],
    });
    delete legacy.thread;
    delete legacy.pendingInstructions;
    const { thread: _t, instructions: _i, continueAfter: _c, restartFromBest: _r, ...oldEngine } = initialEngineState();
    fs.writeFileSync(path.join(dir, 'cccccccccccccccc.json'), JSON.stringify({ version: 1, run: legacy, engine: oldEngine }));
    const interrupted = makeRun(goalConfig(), {
      id: 'dddddddddddddddd',
      thread: [{ id: 'te_c1', at: 1, kind: 'coordinator', text: '', replyTo: null, configPatch: null, patchState: null, pending: true }],
    });
    fs.writeFileSync(path.join(dir, 'dddddddddddddddd.json'), JSON.stringify({ version: 1, run: interrupted, engine: initialEngineState() }));

    const store = new ReinforceStore(dataDir, { debounceMs: 5 });
    store.load();
    const loaded = store.get('cccccccccccccccc')!;
    expect(loaded.run.thread!.map(brief)).toEqual([
      'event:created:Run created.',
      'iteration:0:started',
      'iteration:0:finished',
      'iteration:1:started',
      'iteration:1:finished',
      'event:completed:Target reached: best score 95.',
    ]);
    store.save(loaded);
    expect(loaded.run.thread).toHaveLength(6);
    const settled = store.get('dddddddddddddddd')!.run.thread![0];
    expect(settled).toMatchObject({ kind: 'coordinator', text: INTERRUPTED_COORDINATOR_TEXT });
    expect('pending' in settled).toBe(false);
    await store.close();
    const onDisk = JSON.parse(fs.readFileSync(path.join(dir, 'cccccccccccccccc.json'), 'utf8'));
    expect(onDisk.run.thread).toHaveLength(6);
    expect(onDisk.engine.thread).toMatchObject({ status: 'completed', iterationFinished: 1 });
  });

  it('describes config changes by field', () => {
    const a = goalConfig();
    const b: ReinforceConfig = { ...a, maxIterations: 12, yolo: false, checks: [] };
    expect(changedConfigFields(a, b)).toEqual(['checks', 'maxIterations', 'yolo']);
    expect(describeConfigChanges(a, b)).toBe('Checks: 1 check → 0 checks · Max iterations: 8 → 12 · YOLO: on → off');
    // short text: clipped as before
    expect(describeConfigChanges({ ...a, goal: 'Build a todo page' }, { ...a, goal: 'Build a todo list' })).toBe(
      'Goal: "Build a todo page" → "Build a todo list"',
    );
    // a sentence appended to a long goal: both sides start just before the difference, so the change is visible
    const longGoal = 'Build a minimal todo web page with HTML and JavaScript. The code should be self-contained in a single HTML file.';
    const appended = describeConfigChanges({ ...a, goal: longGoal }, { ...a, goal: `${longGoal} Also include a dark mode toggle.` });
    expect(appended).toBe('Goal: "…a single HTML file." → "…a single HTML file. Also include a dark mode toggle."');
    const l = liveConfig();
    expect(changedConfigFields(l, { ...l, goal: 'x', live: { ...l.live!, objective: 'x', intervalSeconds: 10 } })).toEqual([
      'live.objective',
      'live.intervalSeconds',
    ]);
  });
});

describe('coordinator helpers', () => {
  it('validates config patches against what may change in the run state', () => {
    const cfg = goalConfig();
    const other = path.join(tmp, 'other');
    fs.mkdirSync(other);

    const running = evaluateConfigPatch(cfg, { ...cfg, maxIterations: '12', successCriteria: '' }, { mode: 'running', settings });
    expect(running).toMatchObject({ fields: ['maxIterations'], refused: [], error: null, patch: { maxIterations: 12 } });
    const refused = evaluateConfigPatch(cfg, { workspace: other, targetScore: 95 }, { mode: 'running', settings });
    expect(refused).toMatchObject({ refused: ['workspace'], fields: ['targetScore'] });
    expect(evaluateConfigPatch(cfg, { workspace: other }, { mode: 'stopped', settings }).refused).toEqual(['workspace']);
    expect(evaluateConfigPatch(cfg, { workspace: other }, { mode: 'draft', settings }).fields).toEqual(['workspace']);
    expect(evaluateConfigPatch(cfg, { maxIterations: 0 }, { mode: 'running', settings }).error).toMatch(/maxIterations/);
    expect(evaluateConfigPatch(cfg, { bogus: 1 }, { mode: 'running', settings })).toMatchObject({ fields: [], patch: null, error: null });

    expect(evaluateConfigPatch(cfg, { kind: 'live' }, { mode: 'draft', settings }).error).toMatch(/cannot be changed/);
    expect(evaluateConfigPatch(cfg, { kind: 'live' }, { mode: 'running', settings }).refused).toEqual(['kind']);
    const switched = evaluateConfigPatch(cfg, { kind: 'live' }, { mode: 'draft', settings, allowKindChange: true });
    expect(switched.next).toMatchObject({ kind: 'live', live: { objective: 'Build a status page', feed: { kind: 'agent_built' } } });
    expect(switched.confirmations[0]).toMatch(/LIVE/);

    const lc = liveConfig();
    expect(evaluateConfigPatch(lc, { live: { actionMode: 'live', intervalSeconds: 3 } }, { mode: 'running', settings })).toMatchObject({
      refused: ['live.actionMode'],
      fields: ['live.intervalSeconds'],
      patch: { live: { intervalSeconds: 3 } },
    });
    expect(evaluateConfigPatch(lc, { live: { actionMode: 'live' } }, { mode: 'stopped', settings }).confirmations.join(' ')).toMatch(/real side effects/);
    const fewerRules = evaluateConfigPatch(lc, { live: { rewardRules: [{ sign: '+', description: 'right direction' }] } }, { mode: 'running', settings });
    expect(fewerRules.fields).toEqual(['live.rewardRules']);
    expect(fewerRules.confirmations.join(' ')).toMatch(/wrong direction/);
    expect(evaluateConfigPatch({ ...cfg, yolo: false }, { yolo: true }, { mode: 'running', settings }).confirmations.join(' ')).toMatch(/YOLO/);
    expect(evaluateConfigPatch(lc, { goal: 'Predict better' }, { mode: 'running', settings })).toMatchObject({ fields: ['live.objective'], refused: [] });
    expect(evaluateConfigPatch(lc, { ...lc, live: { ...lc.live!, feed: { ...lc.live!.feed } } }, { mode: 'running', settings }).refused).toEqual([]);
  });

  it('parses intervals, + / − statements and the run kind from a description', () => {
    expect(parseIntervalSeconds('a new price every 5 seconds')).toBe(5);
    expect(parseIntervalSeconds('check each minute')).toBe(60);
    expect(parseIntervalSeconds('every 250 ms')).toBe(0.25);
    expect(parseIntervalSeconds('pay every month')).toBeNull();
    expect(parseRewardStatements('Predict BTC every 5 s. + for a correct up/down prediction, − for a wrong one.')).toEqual([
      { sign: '+', description: 'a correct up/down prediction', weight: 1 },
      { sign: '-', description: 'a wrong one', weight: 1 },
    ]);
    expect(parseRewardStatements('Reward when the order makes money, penalize when it loses money')).toEqual([
      { sign: '+', description: 'the order makes money', weight: 1 },
      { sign: '-', description: 'it loses money', weight: 1 },
    ]);
    expect(parseRewardStatements('- build the page\n- add tests')).toEqual([]);
    expect(detectRunKind('Learn to predict the next price move every 5 seconds. + if right, − if wrong')).toBe('live');
    expect(detectRunKind('Build a todo app with tags and tests')).toBe('goal');
  });

  it('parses coordinator and draft replies defensively', () => {
    expect(parseCoordinatorDecision({ reply: 'Done.', configPatch: {}, instruction: 'none', needsConfirmation: false })).toEqual({
      reply: 'Done.',
      configPatch: null,
      instruction: null,
      needsConfirmation: false,
      learnNow: false,
    });
    expect(() => parseCoordinatorDecision({ reply: '  ' })).toThrow(/reply/);
    const parsed = parseDraftReply({
      kind: 'live',
      title: 'Ticks',
      goal: 'Predict ticks',
      successCriteria: '',
      reply: 'ok',
      missing: [],
      live: { feedKind: 'poll_command', feedCommand: 'python fetch.py', feedDescription: 'BTC prices', intervalSeconds: 0.001, rewardRules: [{ sign: '−', description: 'wrong' }] },
    });
    expect(parsed.live.intervalSeconds).toBe(0.05);
    expect(parsed.live.rewardRules).toEqual([{ sign: '-', description: 'wrong', weight: 1 }]);
    expect(draftFeed(parsed.live, 'run python fetch.py every 5 s')).toEqual({ kind: 'poll_command', command: 'python fetch.py' });
    expect(draftFeed(parsed.live, 'prices every 5 s')).toEqual({ kind: 'agent_built', description: 'BTC prices' });
  });
});
