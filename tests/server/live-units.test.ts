import fs from 'node:fs';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type { LiveConfig, LiveRunState, LiveStep, ReinforceRun } from '../../src/shared/reinforce';
import type { RunThreadEntry } from '../../src/shared/reinforceThread';
import { initialLiveRunState } from '../../src/server/reinforce/live/config';
import { INTERRUPTED_BY_RESTART, findWorkspaceScript, parseNotes, recoverLiveRun, requiredEvaluationWindow } from '../../src/server/reinforce/live/engine';
import { PAUSED_BY_RESTART_DETAIL, initialEngineState, pausedByShutdown, recoverAfterRestart } from '../../src/server/reinforce/store';
import {
  decideAfterReplay,
  decideAfterShadow,
  improvementThreshold,
  splitEvaluationWindow,
  summarizeTotals,
} from '../../src/server/reinforce/live/evaluate';
import { collectObservations, parseCommandOutput, parseCsvLine, pickJsonPath } from '../../src/server/reinforce/live/feeds';
import { appenderFor, readLastJsonLine, readRunLines, scanLines } from '../../src/server/reinforce/live/jsonl';
import { addReward, appendRewardPoint, applyCounters, emptyCounters, previewJson, upsertRecentStep } from '../../src/server/reinforce/live/metrics';
import { buildImprovePrompt, type HarnessCommands } from '../../src/server/reinforce/live/prompts';
import { markInstructionsApplied, pendingInstructionsOf, requeueInstructionsOfVersion } from '../../src/server/reinforce/live/threadHooks';
import { bumpInstructionImpact, recordAppliedInstructions } from '../../src/server/reinforce/autopilot';
import { initialLiveMetrics } from '../../src/server/reinforce/live/config';
import { TOY_RULES } from './live-fixtures';

let tmp: string;

beforeAll(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-live-units-'));
});

afterAll(() => {
  fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
});

function liveConfig(overrides: Partial<LiveConfig> = {}): LiveConfig {
  return {
    objective: 'predict whether the value goes up or down next',
    feed: { kind: 'file', path: 'feed.jsonl', format: 'jsonl' },
    intervalSeconds: 1,
    rewardRules: TOY_RULES,
    rewardMode: 'code',
    rewardDelaySteps: 1,
    actionMode: 'shadow',
    policyKind: 'auto',
    policyModel: null,
    runtime: 'node',
    learnEveryObservations: null,
    learnEveryMinutes: null,
    evaluationWindow: 100,
    promoteMarginPct: 5,
    shadowChallenger: false,
    shadowObservations: 20,
    maxPolicyVersions: null,
    decisionTimeoutSeconds: 5,
    ...overrides,
  };
}

function liveRun(overrides: Partial<ReinforceRun> = {}): ReinforceRun {
  const live = liveConfig();
  return {
    id: 'run1',
    title: 'Sine',
    createdAt: 1,
    updatedAt: 1,
    config: {
      kind: 'live',
      goal: live.objective,
      workspace: tmp,
      successCriteria: '',
      checks: [],
      appStartCommand: null,
      appUrl: null,
      appReadyPattern: null,
      builderModel: 'builder',
      judgeModel: null,
      effort: 'medium',
      contextWindow: 8192,
      maxIterations: 8,
      maxMinutes: null,
      targetScore: 90,
      patience: 3,
      stepsPerIteration: 40,
      yolo: true,
      keepBest: true,
      live,
    },
    status: 'running',
    phase: 'live',
    phaseDetail: null,
    branch: null,
    iterations: [],
    bestIteration: null,
    bestScore: null,
    learnings: [],
    stopReason: null,
    live: initialLiveRunState(),
    ...overrides,
  };
}

describe('live evaluation rules', () => {
  it('knows the smallest window whose holdout can hold a long reward delay', () => {
    expect(requiredEvaluationWindow(1)).toBe(31);
    expect(requiredEvaluationWindow(180)).toBe(926);
    // the widened window really yields a usable holdout for that delay (the default window of 500 would not)
    expect(splitEvaluationWindow(1, 926, 926, 180)).toMatchObject({ holdoutCount: 186 });
    expect(splitEvaluationWindow(1, 926, 500, 180)).toBeNull();
    expect(requiredEvaluationWindow(0)).toBe(26);
  });

  it('splits the evaluation window into train (80 %) and holdout (20 %)', () => {
    expect(splitEvaluationWindow(1, 120, 100, 1)).toEqual({ from: 21, holdoutStart: 101, to: 120, trainCount: 80, holdoutCount: 20 });
    expect(splitEvaluationWindow(1, 50, 500, 2)).toEqual({ from: 1, holdoutStart: 41, to: 50, trainCount: 40, holdoutCount: 10 });
    // holdout shorter than delay + 5 scored steps
    expect(splitEvaluationWindow(1, 10, 100, 1)).toBeNull();
    expect(splitEvaluationWindow(5, 4, 100, 1)).toBeNull();
  });

  it('promotes only with the required margin (also for negative baselines)', () => {
    expect(improvementThreshold(0.5, 10)).toBeCloseTo(0.55);
    expect(improvementThreshold(-0.2, 5)).toBeCloseTo(-0.19);
    expect(improvementThreshold(0, 5)).toBeGreaterThan(0);
    expect(decideAfterReplay({ candidate: null, champion: 0.1, marginPct: 5, shadowChallenger: false }).decision).toBe('rejected');
    expect(decideAfterReplay({ candidate: 0.5, champion: 0.49, marginPct: 5, shadowChallenger: false }).decision).toBe('rejected');
    expect(decideAfterReplay({ candidate: 0.6, champion: 0.49, marginPct: 5, shadowChallenger: true }).decision).toBe('shadow');
    expect(decideAfterReplay({ candidate: 0.6, champion: 0.49, marginPct: 5, shadowChallenger: false }).decision).toBe('promote');
    expect(decideAfterReplay({ candidate: -0.18, champion: -0.2, marginPct: 5, shadowChallenger: false }).decision).toBe('promote');
    expect(decideAfterReplay({ candidate: 0.1, champion: null, marginPct: 5, shadowChallenger: false }).decision).toBe('promote');
  });

  it('decides after shadowing with half the margin on the same live steps', () => {
    expect(decideAfterShadow({ shadowMean: 0.3, championMean: 0.29, marginPct: 10 }).decision).toBe('rejected');
    expect(decideAfterShadow({ shadowMean: 0.31, championMean: 0.29, marginPct: 10 }).decision).toBe('promote');
    expect(decideAfterShadow({ shadowMean: null, championMean: 0.29, marginPct: 10 }).decision).toBe('rejected');
    expect(decideAfterShadow({ shadowMean: 0.1, championMean: null, marginPct: 10 }).decision).toBe('promote');
  });

  it('summarizes rewarded totals', () => {
    expect(summarizeTotals([1, -1, null, 1])).toEqual({ meanReward: 0.333333, steps: 3, positiveRate: 0.666667, totalReward: 1 });
    expect(summarizeTotals([null])).toEqual({ meanReward: null, steps: 0, positiveRate: null, totalReward: 0 });
  });
});

describe('live metrics', () => {
  it('keeps a rolling mean of the last 100 rewarded steps', () => {
    const counters = emptyCounters();
    for (let i = 0; i < 150; i++) addReward(counters, i < 50 ? 1 : 0);
    const metrics = initialLiveMetrics();
    applyCounters(metrics, counters);
    expect(metrics.rollingReward).toBe(0);
    expect(metrics.meanReward).toBeCloseTo(50 / 150, 5);
    expect(metrics.positiveRate).toBeCloseTo(0.3333, 4);
    expect(metrics.totalReward).toBe(50);
  });

  it('thins the reward series but keeps policy version changes', () => {
    const series: LiveRunState['rewardSeries'] = [];
    for (let seq = 1; seq <= 60; seq++) {
      appendRewardPoint(series, { at: seq, seq, reward: 1, rolling: 1, version: seq >= 7 ? 2 : 1 }, 20);
    }
    expect(series.length).toBeLessThanOrEqual(20);
    expect(series[series.length - 1].seq).toBe(60);
    const seqs = series.map((p) => p.seq);
    expect([...seqs].sort((a, b) => a - b)).toEqual(seqs);
  });

  it('upserts recent steps by seq and previews large values', () => {
    const step = (seq: number, reward: number | null): LiveStep => ({
      seq,
      at: seq,
      observation: { seq },
      action: 'up',
      reward,
      breakdown: [],
      policyVersion: 1,
      shadow: null,
      error: null,
    });
    const list: LiveStep[] = [];
    upsertRecentStep(list, step(1, null), 3);
    upsertRecentStep(list, step(2, null), 3);
    upsertRecentStep(list, step(1, 1), 3);
    upsertRecentStep(list, step(3, null), 3);
    upsertRecentStep(list, step(4, null), 3);
    expect(list.map((s) => [s.seq, s.reward])).toEqual([
      [2, null],
      [3, null],
      [4, null],
    ]);
    const preview = previewJson({ text: 'x'.repeat(5000) });
    expect(typeof preview).toBe('string');
    expect((preview as string).length).toBeLessThanOrEqual(2048);
    expect(previewJson({ a: 1 })).toEqual({ a: 1 });
    expect(previewJson(undefined)).toBeNull();
  });
});

describe('live run thread hooks (§10.1)', () => {
  it('consumes pending instructions and marks the matching user entries applied', () => {
    const user = (id: string, text: string, at: number): RunThreadEntry => ({ id, at, kind: 'user', text, appliedAt: null, appliedIn: null });
    const run = liveRun({
      thread: [
        user('u1', 'Use momentum over the last 3 values', 10),
        user('u2', 'What does the reward measure?', 20),
        user('u3', 'try a moving average', 30),
        { id: 'c1', at: 31, kind: 'coordinator', text: 'Okay', replyTo: 'u3', configPatch: null, patchState: null },
      ],
      pendingInstructions: [
        { id: 'p3', text: 'try a moving average', at: 30 },
        { id: 'u1', text: 'Use momentum over the last 3 values.', at: 10 },
        { id: 'blank', text: '   ', at: 40 },
      ],
    });
    const pending = pendingInstructionsOf(run);
    expect(pending.map((p) => p.id)).toEqual(['u1', 'p3']);
    expect(run.pendingInstructions).toHaveLength(3);
    expect(markInstructionsApplied(run, pending, 'Improvement cycle → v3', 1234)).toBe(2);
    expect(run.pendingInstructions).toEqual([{ id: 'blank', text: '   ', at: 40 }]);
    const users = run.thread!.filter((e): e is Extract<RunThreadEntry, { kind: 'user' }> => e.kind === 'user');
    expect(users.map((u) => [u.id, u.appliedAt, u.appliedIn])).toEqual([
      ['u1', 1234, 'Improvement cycle → v3'],
      ['u2', null, null],
      ['u3', 1234, 'Improvement cycle → v3'],
    ]);
    expect(pendingInstructionsOf(liveRun())).toEqual([]);
    expect(markInstructionsApplied(liveRun(), [], 'x', 1)).toBe(0);
  });

  it('hands the instructions of a version that never got evaluated back to the queue (§12.3)', () => {
    const user = (id: string, text: string, at: number): RunThreadEntry => ({ id, at, kind: 'user', text, appliedAt: null, appliedIn: null });
    const run = liveRun({
      thread: [user('u1', 'Use momentum over the last 3 values', 10), user('u2', 'Only trade in the first minute', 20)],
      pendingInstructions: [
        { id: 'u1', text: 'Use momentum over the last 3 values', at: 10 },
        { id: 'u2', text: 'Only trade in the first minute', at: 20 },
      ],
    });
    const first = pendingInstructionsOf(run).slice(0, 1);
    markInstructionsApplied(run, first, 'Improvement cycle → v2', 100);
    recordAppliedInstructions(run, first, 'Improvement cycle → v2', 2, 100);
    bumpInstructionImpact(run, 2, true, 101);
    expect(run.pendingInstructions!.map((p) => p.id)).toEqual(['u2']);
    expect(run.instructionImpact).toEqual([{ instructionId: 'u1', stepsSince: 1, tradesSince: 1, lastTradeAt: 101 }]);

    // v2 failed before it was evaluated: u1 is pending again, its counters and "applied" record are gone
    expect(requeueInstructionsOfVersion(run, 2)).toBe(1);
    expect(run.pendingInstructions).toEqual([
      { id: 'u2', text: 'Only trade in the first minute', at: 20 },
      { id: 'u1', text: 'Use momentum over the last 3 values', at: 100 },
    ]);
    expect(run.appliedInstructions).toEqual([]);
    expect(run.instructionImpact).toEqual([]);
    expect(run.thread!.find((e) => e.id === 'u1')).toMatchObject({ kind: 'user', appliedAt: null, appliedIn: null });
    // nothing to do twice or for other versions; the next cycle applies both
    expect(requeueInstructionsOfVersion(run, 2)).toBe(0);
    expect(requeueInstructionsOfVersion(run, 3)).toBe(0);
    expect(pendingInstructionsOf(run).map((p) => p.id)).toEqual(['u2', 'u1']);
  });

  it('puts the user instructions into the improvement prompt', () => {
    const run = liveRun();
    const commands: HarnessCommands = {
      interpreter: 'Node 22',
      rewardTest: 'node reward_test.mjs',
      dryrun: 'node dryrun.mjs --policy .localclaude/live/policies/v1',
      replay: (v) => `node replay.mjs --policy .localclaude/live/policies/v${v}`,
    };
    const base = {
      run,
      cfg: run.config.live!,
      runtime: 'node' as const,
      version: 3,
      champion: null,
      championNotes: '',
      window: { from: 21, holdoutStart: 101, to: 120, trainCount: 80, holdoutCount: 20 },
      best: [],
      worst: [],
      lessons: [],
      commands,
      regenerateRules: [],
      rollingReward: 0.2,
    };
    const withInstructions = buildImprovePrompt({ ...base, instructions: ['Use momentum over the last 3 values'], trainFirstSeq: 1 });
    expect(withInstructions).toContain('# The user asked\n- Use momentum over the last 3 values');
    expect(withInstructions).toMatch(/Apply what the user asked .* in v3/);
    expect(withInstructions).toContain('(seq 1–100)');
    const without = buildImprovePrompt(base);
    expect(without).not.toContain('The user asked');
    expect(without).toContain('(seq 21–100)');
  });
});

describe('live feed scripts (command feeds a builder can repair)', () => {
  it('finds the workspace script a command feed runs', () => {
    const ws = path.join(tmp, 'feed-ws');
    fs.mkdirSync(path.join(ws, 'scripts'), { recursive: true });
    fs.writeFileSync(path.join(ws, 'feed.py'), 'print("{}")\n');
    fs.writeFileSync(path.join(ws, 'scripts', 'poll.mjs'), 'console.log("{}")\n');
    expect(findWorkspaceScript('python feed.py --once', ws)).toEqual({ file: path.join(ws, 'feed.py'), rel: 'feed.py' });
    expect(findWorkspaceScript('node "scripts/poll.mjs" --fast', ws)).toEqual({ file: path.join(ws, 'scripts', 'poll.mjs'), rel: 'scripts/poll.mjs' });
    expect(findWorkspaceScript('./feed.py', ws)).toMatchObject({ rel: 'feed.py' });
    // programs, URLs, missing files and files outside the project are not repairable scripts
    expect(findWorkspaceScript('npm run feed', ws)).toBeNull();
    expect(findWorkspaceScript('curl -s https://example.com/api/state', ws)).toBeNull();
    expect(findWorkspaceScript('python missing.py', ws)).toBeNull();
    expect(findWorkspaceScript(`python ${path.join(tmp, 'feed-ws-outside.py')}`, ws)).toBeNull();
  });
});

describe('live stored state', () => {
  it('treats a run the previous instance paused for its own shutdown like a crash recovery', () => {
    const run = liveRun({ status: 'paused', phase: 'paused', phaseDetail: PAUSED_BY_RESTART_DETAIL });
    expect(pausedByShutdown(run)).toBe(true);
    expect(recoverAfterRestart({ run, engine: initialEngineState() }, 5)).toBe(true);
    expect(run).toMatchObject({ status: 'paused', phaseDetail: PAUSED_BY_RESTART_DETAIL });
    // a pause by the user is never resumed automatically
    const byUser = liveRun({ status: 'paused', phase: 'paused', phaseDetail: 'Paused — the feed is off and the policy state is saved.' });
    expect(pausedByShutdown(byUser)).toBe(false);
    expect(recoverAfterRestart({ run: byUser, engine: initialEngineState() }, 5)).toBe(false);
    expect(pausedByShutdown(liveRun({ status: 'stopped', phaseDetail: PAUSED_BY_RESTART_DETAIL }))).toBe(false);
  });

  it('recovers a run after a restart as paused with unfinished versions failed', () => {
    const run = liveRun();
    const live = run.live!;
    live.championVersion = 1;
    live.challengerVersion = 3;
    live.learning = true;
    live.nextLearnAt = 99;
    live.metrics.feedStatus = 'running';
    const v = (version: number, status: 'champion' | 'building' | 'candidate' | 'rejected') => ({
      version,
      createdAt: 1,
      status,
      path: `.localclaude/live/policies/v${version}`,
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
    });
    live.versions = [v(1, 'champion'), v(2, 'rejected'), v(3, 'candidate'), v(4, 'building')];
    recoverLiveRun(run, 555);
    expect(run.status).toBe('paused');
    expect(run.phase).toBe('paused');
    expect(run.updatedAt).toBe(555);
    expect(live.learning).toBe(false);
    expect(live.nextLearnAt).toBeNull();
    expect(live.metrics.feedStatus).toBe('idle');
    expect(live.challengerVersion).toBeNull();
    expect(live.versions.map((x) => [x.status, x.error])).toEqual([
      ['champion', null],
      ['rejected', null],
      ['failed', INTERRUPTED_BY_RESTART],
      ['failed', INTERRUPTED_BY_RESTART],
    ]);
    const paused = liveRun({ status: 'stopped', phase: 'done' });
    recoverLiveRun(paused);
    expect(paused.status).toBe('stopped');
  });

  it('parses NOTES.md approach and summary', () => {
    expect(parseNotes('﻿# Approach: momentum\n\nPredicts the direction of the\nlast change.\n\n## Details\nmore')).toEqual({
      approach: 'momentum',
      summary: 'Predicts the direction of the last change.',
    });
    expect(parseNotes('Approach: q-learning\nTabular over 12 buckets.')).toEqual({ approach: 'q-learning', summary: 'Tabular over 12 buckets.' });
  });
});

describe('live jsonl logs', () => {
  it('appends in order, pages run-tagged lines and reads the last complete line', async () => {
    const file = path.join(tmp, 'logs', 'steps.jsonl');
    const log = appenderFor(file);
    for (let i = 1; i <= 7; i++) {
      log.append(`{"runId":"a","seq":${i}}`);
      if (i % 2 === 0) log.append({ runId: 'b', seq: i });
    }
    const page = await readRunLines(file, 'a', 2, 3);
    expect(page.total).toBe(7);
    expect(page.items).toEqual([
      { runId: 'a', seq: 3 },
      { runId: 'a', seq: 4 },
      { runId: 'a', seq: 5 },
    ]);
    log.append('{"runId":"a","seq":8}');
    expect((await readRunLines(file, 'a', 7, 10)).items).toEqual([{ runId: 'a', seq: 8 }]);
    expect((await readRunLines(file, 'b', 0, 10)).total).toBe(3);
    fs.appendFileSync(file, '{"runId":"a","seq":9');
    expect(await readLastJsonLine(file)).toEqual({ runId: 'a', seq: 8 });
  });

  it('scans CRLF files line by line with byte offsets', async () => {
    const file = path.join(tmp, 'crlf.jsonl');
    fs.writeFileSync(file, '{"seq":1}\r\n\r\n{"seq":2,"text":"åäö"}\r\n{"seq":3');
    const seen: [string, number][] = [];
    const end = await scanLines(file, (line, offset) => {
      seen.push([line, offset]);
    });
    expect(seen).toEqual([
      ['{"seq":1}', 0],
      ['{"seq":2,"text":"åäö"}', 13],
    ]);
    expect(end).toBe(Buffer.byteLength('{"seq":1}\r\n\r\n{"seq":2,"text":"åäö"}\r\n'));
  });
});

describe('live feeds', () => {
  it('parses CSV lines, JSON paths and command output', () => {
    expect(parseCsvLine('a,"b,c","say ""hi""",')).toEqual(['a', 'b,c', 'say "hi"', '']);
    expect(pickJsonPath({ data: { items: [{ price: 1 }, { price: 2 }] } }, 'data.items[1].price')).toBe(2);
    expect(pickJsonPath({ data: {} }, 'data.missing.x')).toBeUndefined();
    expect(parseCommandOutput('warming up\n{"price": 3}\n')).toEqual({ price: 3 });
    expect(() => parseCommandOutput('')).toThrow(/printed nothing/);
    expect(() => parseCommandOutput('not json')).toThrow(/not JSON/);
  });

  it('reads CSV files with a BOM and CRLF line breaks', async () => {
    const file = path.join(tmp, 'prices.csv');
    fs.writeFileSync(file, '﻿time,price,up\r\n1,10.5,true\r\n2,"11",false\r\n');
    const result = await collectObservations(
      { kind: 'file', path: file, format: 'csv' },
      { workspace: tmp, intervalSeconds: 0.1, runtime: 'node', shell: 'powershell', fileFromStart: true },
      2,
      5000,
    );
    expect(result.observations).toEqual([
      { time: 1, price: 10.5, up: true },
      { time: 2, price: 11, up: false },
    ]);
  });

  describe('http', () => {
    let server: http.Server;
    let url: string;
    let requests = 0;

    beforeAll(async () => {
      server = http.createServer((_req, res) => {
        requests++;
        if (requests === 1) {
          res.writeHead(503, { 'content-type': 'text/plain' });
          res.end('warming up');
          return;
        }
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ data: { tick: requests, price: 100 + requests } }));
      });
      await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
      url = `http://127.0.0.1:${(server.address() as AddressInfo).port}/quote`;
    });

    afterAll(async () => {
      await new Promise<void>((resolve) => server.close(() => resolve()));
    });

    it('retries after an HTTP error and narrows the response with a JSON path', async () => {
      const statuses: string[] = [];
      const result = await collectObservations(
        { kind: 'http', url, method: 'GET', headers: {}, body: null, jsonPath: 'data' },
        {
          workspace: tmp,
          intervalSeconds: 0.05,
          runtime: 'node',
          shell: 'powershell',
          backoffMinMs: 50,
          backoffMaxMs: 100,
        },
        2,
        10_000,
      );
      statuses.push(...result.observations.map((o) => JSON.stringify(o)));
      expect(result.observations).toEqual([
        { tick: 2, price: 102 },
        { tick: 3, price: 103 },
      ]);
      expect(result.error).toBeNull();
      expect(requests).toBeGreaterThanOrEqual(3);
      expect(statuses).toHaveLength(2);
    });
  });
});
