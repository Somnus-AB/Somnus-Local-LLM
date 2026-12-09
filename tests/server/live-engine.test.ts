import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { GlobalSettings, PermissionMode, ServerEvent, Session } from '../../src/shared/protocol';
import type { LiveConfig, LivePolicyStatus, LivePolicyVersion, ReinforceConfig, ReinforceRun } from '../../src/shared/reinforce';
import type { RunThreadEntry } from '../../src/shared/reinforceThread';
import type { RunOutcome } from '../../src/server/agent/types';
import type { OllamaChatRequest, OllamaClient } from '../../src/server/ollama/types';
import { defaultSettings } from '../../src/server/config';
import { Git } from '../../src/server/reinforce/git';
import {
  createLiveController,
  initialLiveRunState,
  type LiveController,
  type LiveControllerOptions,
  type LiveDeps,
} from '../../src/server/reinforce/live';
import { INTERRUPTED_BY_RESTART } from '../../src/server/reinforce/live/engine';
import { activeHarnessPids } from '../../src/server/reinforce/live/harness';
import { liveLayout, resolveInterpreter, type LiveRuntime } from '../../src/server/reinforce/live/paths';
import {
  DESK_SPEC,
  FakeEnvironment,
  TOY_RULES,
  policySource,
  rewardFileName,
  rewardSource,
  rewardTestSource,
  sineObservations,
  writeFile,
  type ToyPolicy,
} from './live-fixtures';

/**
 * LIVE engine (SPEC-PHASE3.md §9.1 + §10.1 hooks) end to end with the real harness on the noisy sine-wave toy
 * environment. The builder agent is faked: `runAndWait` writes the reward function / policies into the workspace.
 * The feed tails `feed.jsonl`, so the tests decide exactly when observations arrive.
 */

const pythonAvailable = await resolveInterpreter('python', os.tmpdir()).then(
  () => true,
  () => false,
);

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
let events: ServerEvent[];
let threadEntries: { runId: string; entry: RunThreadEntry }[];
let calls: BuilderCall[];
let childSessions: Map<string, { title: string; iteration: number }>;
let builder: (call: BuilderCall) => Promise<RunOutcome>;
let controllers: LiveController[];
let reflectionRequests: OllamaChatRequest[];
let nextT: number;
let sessionCounter = 0;

beforeEach(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-live-engine-'));
  ws = path.join(tmp, 'project');
  dataDir = path.join(tmp, 'data');
  fs.mkdirSync(ws);
  fs.mkdirSync(dataDir);
  const globalConfig = path.join(tmp, 'gitconfig');
  fs.writeFileSync(globalConfig, '');
  git = new Git({ env: { GIT_CONFIG_GLOBAL: globalConfig, GIT_CONFIG_NOSYSTEM: '1', GIT_CEILING_DIRECTORIES: tmp } });
  settings = defaultSettings();
  runsById = new Map();
  events = [];
  threadEntries = [];
  calls = [];
  childSessions = new Map();
  builder = async () => ({ reason: 'completed' });
  controllers = [];
  reflectionRequests = [];
  nextT = 0;
});

afterEach(async () => {
  for (const c of controllers) await c.shutdown();
  expect(activeHarnessPids()).toEqual([]);
  fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
});

// ───────────────────────────── fakes & helpers ─────────────────────────────

function fakeOllama(): OllamaClient {
  return {
    baseUrl: 'http://fake',
    version: async () => '0.0.0',
    listModels: async () => [],
    getModel: async () => null,
    chatStream: async function* () {},
    chat: async (req: OllamaChatRequest) => {
      reflectionRequests.push(req);
      return {
        content: JSON.stringify({ learnings: ['Following the direction of the last change predicts a smooth wave well.'], general: [false] }),
        thinking: '',
        toolCalls: [],
        doneReason: 'stop',
        promptEvalCount: 1,
        evalCount: 1,
        evalDurationNs: 1,
      };
    },
  } as unknown as OllamaClient;
}

function makeController(extraDeps: Partial<LiveDeps> = {}, extraOptions: LiveControllerOptions = {}): LiveController {
  const deps: LiveDeps = {
    getRun: (id) => runsById.get(id),
    saveRun: (run) => {
      runsById.set(run.id, run);
    },
    broadcast: (event) => {
      events.push(event);
    },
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
    ...extraDeps,
  };
  const controller = createLiveController(deps, {
    git,
    minRewardedSteps: 20,
    broadcastIntervalMs: 20,
    tickMs: 50,
    startGraceMs: 300,
    feedBackoffMinMs: 100,
    feedBackoffMaxMs: 400,
    sampleTimeoutMs: 5000,
    setupRepairRounds: 1,
    ...extraOptions,
  });
  controllers.push(controller);
  return controller;
}

function makeRun(runtime: LiveRuntime, live: Partial<LiveConfig> = {}, config: Partial<ReinforceConfig> = {}): ReinforceRun {
  const liveConfig: LiveConfig = {
    objective: 'predict whether the sine wave goes up or down next',
    feed: { kind: 'file', path: 'feed.jsonl', format: 'jsonl' },
    intervalSeconds: 0.2,
    rewardRules: TOY_RULES.map((r) => ({ ...r })),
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
    ...live,
  };
  const now = Date.now();
  const run: ReinforceRun = {
    id: `${now.toString(16)}${Math.floor(Math.random() * 0xffffff).toString(16)}`.padEnd(16, '0').slice(0, 16),
    title: 'Sine wave',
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
      patience: 3,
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

function versionEntry(version: number, status: LivePolicyStatus, approach: string): LivePolicyVersion {
  return {
    version,
    createdAt: Date.now(),
    status,
    path: `.localclaude/live/policies/v${version}`,
    sessionId: null,
    commit: null,
    approach,
    summary: '',
    replayReward: null,
    baselineReplayReward: null,
    shadowReward: null,
    shadowSteps: 0,
    liveReward: null,
    liveSteps: 0,
    learnings: [],
    error: null,
  };
}

function writePolicy(runtime: LiveRuntime, version: number, kind: ToyPolicy, approach: string): void {
  const layout = liveLayout(ws, runtime);
  writeFile(layout.policyEntry(version), policySource(runtime, kind));
  writeFile(layout.notes(version), `# Approach: ${approach}\n\nA ${approach} policy for the sine wave.\n`);
}

function writeRewardFiles(runtime: LiveRuntime): void {
  const layout = liveLayout(ws, runtime);
  writeFile(layout.reward, rewardSource(runtime));
  writeFile(layout.rewardTest, rewardTestSource(runtime, 'full'));
}

/** A workspace that already went through setup: reward function, v1 always-up champion, approved. */
function seedSetUp(run: ReinforceRun, runtime: LiveRuntime): void {
  writeRewardFiles(runtime);
  writePolicy(runtime, 1, 'alwaysUp', 'always up');
  const live = run.live!;
  live.championVersion = 1;
  live.versions = [versionEntry(1, 'champion', 'always up')];
  live.rewardFunctionPath = `.localclaude/live/${rewardFileName(runtime)}`;
  live.rewardFunctionApproved = true;
  fs.writeFileSync(feedFile(), '');
}

function feedFile(name = 'feed.jsonl'): string {
  return path.join(ws, name);
}

function observationLines(count: number, extra: Record<string, unknown> = {}): string {
  const rows = sineObservations(count, 11 + nextT, nextT).map((o) => JSON.stringify({ ...o, ...extra }));
  nextT += count;
  return `${rows.join('\n')}\n`;
}

function appendObservations(count: number, extra: Record<string, unknown> = {}, name = 'feed.jsonl'): void {
  fs.appendFileSync(feedFile(name), observationLines(count, extra));
}

async function until<T>(fn: () => T | null | undefined | false, timeoutMs = 30_000, label = 'condition'): Promise<T> {
  const started = Date.now();
  for (;;) {
    const value = fn();
    if (value) return value;
    if (Date.now() - started > timeoutMs) throw new Error(`${label} not met within ${timeoutMs} ms`);
    await new Promise((r) => setTimeout(r, 10));
  }
}

function waitLive(run: ReinforceRun): Promise<boolean> {
  return until(
    () => run.status === 'running' && (run.phase === 'live' || run.phase === 'shadowing') && run.live!.metrics.feedStatus === 'running',
    30_000,
    'live loop',
  );
}

function rewarded(run: ReinforceRun): number {
  return run.live!.recentSteps.filter((s) => s.reward !== null).length;
}

function waitRewarded(run: ReinforceRun, count: number): Promise<boolean> {
  return until(() => rewarded(run) >= count, 60_000, `${count} rewarded steps`);
}

function versionOf(run: ReinforceRun, version: number): LivePolicyVersion | undefined {
  return run.live!.versions.find((v) => v.version === version);
}

function policyEntries(run: ReinforceRun): [number, LivePolicyStatus][] {
  return threadEntries.flatMap(({ runId, entry }) =>
    runId === run.id && entry.kind === 'policy' ? [[entry.version, entry.status] as [number, LivePolicyStatus]] : [],
  );
}

function isAlive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

// ───────────────────────────── tests ─────────────────────────────

describe.for(pythonAvailable ? (['node', 'python'] as const) : (['node'] as const))('live engine (%s)', (runtime) => {
  it('sets up, waits for reward approval, applies a thread instruction and promotes a better policy', async () => {
    const controller = makeController();
    const run = makeRun(runtime, {}, { yolo: false });
    appendObservations(20); // what the setup samples from the feed
    builder = async (call) => {
      if (call.text.includes('setting up a LIVE reinforcement run')) {
        writeRewardFiles(runtime);
        writePolicy(runtime, 1, 'alwaysUp', 'always up');
        return { reason: 'completed' };
      }
      if (call.text.includes('Build policy version 2')) {
        writePolicy(runtime, 2, 'momentum', 'momentum');
        return { reason: 'completed' };
      }
      throw new Error(`unexpected builder prompt: ${call.text.slice(0, 120)}`);
    };

    await controller.start(run.id);
    expect(run.status).toBe('running');
    await until(() => run.live!.championVersion === 1 && /approve/i.test(run.phaseDetail ?? ''), 60_000, 'setup');
    expect(calls).toHaveLength(1);
    expect(calls[0].opts?.permissionMode).toBe('acceptEdits');
    expect(calls[0].text).toContain('`correct`');
    expect(fs.readFileSync(liveLayout(ws, runtime).samples, 'utf8').trim().split('\n')).toHaveLength(20);
    expect(run.live!.rewardFunctionPath).toBe(`.localclaude/live/${rewardFileName(runtime)}`);
    expect(run.live!.rewardFunctionApproved).toBe(false);
    expect(run.live!.versions).toMatchObject([{ version: 1, status: 'champion', approach: 'always up' }]);
    expect(run.live!.metrics.steps).toBe(0);
    expect(policyEntries(run)).toEqual([[1, 'champion']]);

    await controller.approveReward(run.id);
    await waitLive(run);
    appendObservations(120);
    await until(() => run.live!.metrics.steps === 120 && rewarded(run) >= 119, 60_000, 'observations');
    expect(run.live!.recentSteps.every((s) => s.policyVersion === 1 && s.error === null)).toBe(true);

    const at = Date.now();
    run.thread = [{ id: 'u1', at, kind: 'user', text: 'Follow the momentum of the last change', appliedAt: null, appliedIn: null }];
    run.pendingInstructions = [{ id: 'u1', text: 'Follow the momentum of the last change', at }];
    await controller.learnNow(run.id);
    await expect(controller.learnNow(run.id)).rejects.toThrow(/already running/);
    await until(() => versionOf(run, 2)?.status === 'champion', 60_000, 'v2 promoted');

    const v2 = versionOf(run, 2)!;
    expect(v2.approach).toBe('momentum');
    expect(v2.replayReward!).toBeGreaterThan(v2.baselineReplayReward!);
    expect(v2.replayReward!).toBeGreaterThan(0.3);
    expect(versionOf(run, 1)!.status).toBe('retired');
    expect(run.live!.championVersion).toBe(2);
    const improveCall = calls.find((c) => c.text.includes('Build policy version 2'))!;
    expect(improveCall.iteration).toBe(2);
    expect(improveCall.text).toContain('# The user asked\n- Follow the momentum of the last change');
    expect(improveCall.text).toContain('seq 101 on are held out');
    expect(run.pendingInstructions).toEqual([]);
    expect(run.thread[0]).toMatchObject({ appliedIn: 'Improvement cycle → v2', appliedAt: expect.any(Number) });

    await until(() => !run.live!.learning && versionOf(run, 2)!.learnings.length > 0, 30_000, 'reflection');
    expect(reflectionRequests.length).toBeGreaterThan(0);
    expect(run.learnings).toContain('Following the direction of the last change predicts a smooth wave well.');
    expect(policyEntries(run)).toEqual([
      [1, 'champion'],
      [2, 'candidate'],
      [2, 'champion'],
    ]);
    expect(threadEntries.some(({ entry }) => entry.kind === 'learnings' && entry.items.length === 1)).toBe(true);
    const log = (await git.run(ws, ['log', '--format=%s'])).stdout;
    expect(log).toMatch(/live: v2 promoted \(replay/);

    // the champion runner is hot-swapped at the next observation
    appendObservations(5);
    await until(() => run.live!.recentSteps.some((s) => s.policyVersion === 2), 30_000, 'v2 acting');
    expect(events.some((e) => e.type === 'reinforce_live_steps' && e.runId === run.id && e.steps.length > 0)).toBe(true);

    await controller.stop(run.id);
    expect(run.status).toBe('stopped');
    expect(run.phase).toBe('done');
  }, 150_000);
});

describe('live engine (node)', () => {
  it('rejects a worse challenger on the holdout replay; manual promote and rollback switch the champion', async () => {
    const controller = makeController();
    const run = makeRun('node');
    seedSetUp(run, 'node');
    builder = async () => {
      writePolicy('node', 2, 'contrarian', 'contrarian');
      return { reason: 'completed' };
    };
    await controller.start(run.id);
    await waitLive(run);
    expect(calls).toHaveLength(0); // already set up
    appendObservations(120);
    await waitRewarded(run, 119);
    await controller.learnNow(run.id);
    await until(() => versionOf(run, 2)?.status === 'rejected' && !run.live!.learning, 60_000, 'v2 rejected');
    const v2 = versionOf(run, 2)!;
    expect(v2.replayReward!).toBeLessThan(v2.baselineReplayReward!);
    expect(run.live!.championVersion).toBe(1);
    expect(run.phase).toBe('live');
    expect(policyEntries(run)).toEqual([
      [2, 'candidate'],
      [2, 'rejected'],
    ]);
    expect((await git.run(ws, ['log', '--format=%s'])).stdout).toMatch(/live: v2 rejected/);

    expect(controller.isActive?.(run.id)).toBe(true);
    await controller.promote(run.id, 2);
    expect(run.live!.championVersion).toBe(2);
    await controller.rollback(run.id, 1);
    expect(run.live!.championVersion).toBe(1);
    expect(run.live!.versions.map((v) => v.status)).toEqual(['champion', 'retired']);
    expect(policyEntries(run).slice(-2)).toEqual([
      [2, 'champion'],
      [1, 'champion'],
    ]);
    await controller.stop(run.id);
  }, 120_000);

  it('shadows a promising challenger on live observations before promoting it', async () => {
    const controller = makeController();
    const run = makeRun('node', { shadowChallenger: true, shadowObservations: 36 });
    seedSetUp(run, 'node');
    builder = async () => {
      writePolicy('node', 2, 'momentum', 'momentum');
      return { reason: 'completed' };
    };
    await controller.start(run.id);
    await waitLive(run);
    appendObservations(120);
    await waitRewarded(run, 119);
    await controller.learnNow(run.id);
    await until(() => versionOf(run, 2)?.status === 'shadow' && run.phase === 'shadowing', 60_000, 'v2 shadowing');
    expect(run.live!.challengerVersion).toBe(2);
    await expect(controller.learnNow(run.id)).rejects.toThrow(/being shadowed/);

    appendObservations(50);
    await until(() => versionOf(run, 2)?.status === 'champion', 60_000, 'v2 promoted after shadowing');
    const v2 = versionOf(run, 2)!;
    expect(v2.shadowSteps).toBeGreaterThanOrEqual(36);
    expect(v2.shadowReward!).toBeGreaterThan(0.3);
    expect(run.live!.challengerVersion).toBeNull();
    expect(run.live!.recentSteps.some((s) => s.shadow?.version === 2 && s.shadow.reward !== null)).toBe(true);
    expect(policyEntries(run)).toEqual([
      [2, 'candidate'],
      [2, 'shadow'],
      [2, 'champion'],
    ]);
    await until(() => !run.live!.learning && run.phase === 'live', 30_000, 'cycle finished');
    await controller.stop(run.id);
  }, 120_000);

  it('handles feed errors, delayed rewards, stalls and a decision timeout', async () => {
    const controller = makeController();
    const run = makeRun('node', {
      rewardDelaySteps: 2,
      decisionTimeoutSeconds: 1,
      feed: { kind: 'file', path: 'late.jsonl', format: 'jsonl' },
    });
    seedSetUp(run, 'node');
    await controller.start(run.id);
    await until(() => run.live!.metrics.feedStatus === 'error', 30_000, 'feed error');
    expect(run.live!.metrics.feedError).toMatch(/File not found/);

    // the file appears: its rows are new data; step t is rewarded once observation t+2 arrived
    fs.writeFileSync(feedFile('late.jsonl'), observationLines(3));
    await until(() => run.live!.recentSteps.length === 3 && run.live!.recentSteps[0].reward !== null, 30_000, 'three steps');
    expect(run.live!.recentSteps.map((s) => s.reward === null)).toEqual([false, true, true]);
    expect(run.live!.metrics.feedError).toBeNull();
    appendObservations(1, {}, 'late.jsonl');
    await until(() => run.live!.recentSteps.length === 4 && run.live!.recentSteps[1].reward !== null, 30_000, 'fourth step');
    expect(run.live!.recentSteps.map((s) => s.reward === null)).toEqual([false, false, true, true]);

    // no observation for 3 × interval → stalled
    await until(() => run.live!.metrics.feedStatus === 'stalled', 10_000, 'stall');
    expect(run.live!.metrics.feedError).toMatch(/No observation for/);

    // a hanging decision is cut off, the runner restarts and the next observations are decided again
    appendObservations(1, { hang: true }, 'late.jsonl');
    appendObservations(2, {}, 'late.jsonl');
    await until(() => run.live!.recentSteps.length === 7 && run.live!.recentSteps[4].reward !== null, 30_000, 'steps after the timeout');
    const [hung, after] = [run.live!.recentSteps[4], run.live!.recentSteps[5]];
    expect(hung.error).toMatch(/timed out after 1 s/);
    expect(hung.action).toBeNull();
    expect(after.error).toBeNull();
    expect(after.action).toEqual({ direction: 'up' });

    const batches = events.filter((e): e is Extract<ServerEvent, { type: 'reinforce_live_steps' }> => e.type === 'reinforce_live_steps');
    expect(batches.length).toBeGreaterThan(1);
    expect(batches.some((b) => b.metrics.feedStatus === 'error')).toBe(true);
    const page = await controller.steps(run.id, 0, 50);
    expect(page.total).toBe(5);
    expect(page.steps.map((s) => s.seq)).toEqual([1, 2, 3, 4, 5]);
    expect(page.steps.every((s) => s.reward !== null)).toBe(true);
    await controller.stop(run.id, { force: true });
    expect(run.stopReason).toMatch(/Force-stopped/);
  }, 120_000);

  it('pauses on restart and resumes where it left off', async () => {
    const controller = makeController();
    const run = makeRun('node');
    seedSetUp(run, 'node');
    await controller.start(run.id);
    await waitLive(run);
    appendObservations(30);
    await until(() => run.live!.metrics.steps === 30 && rewarded(run) === 29, 30_000, '30 steps');
    const totalBefore = run.live!.metrics.totalReward;

    // a crash leaves the stored run "running": the next boot pauses it and fails unfinished versions
    const stored = JSON.parse(JSON.stringify(run)) as ReinforceRun;
    stored.live!.versions.push(versionEntry(2, 'building', ''));
    stored.live!.learning = true;
    controller.recover(stored);
    expect(stored).toMatchObject({ status: 'paused', phase: 'paused' });
    expect(stored.live!.learning).toBe(false);
    expect(stored.live!.versions[1]).toMatchObject({ status: 'failed', error: INTERRUPTED_BY_RESTART });

    // closing the app pauses the run (never auto-resumed) and stops every harness process
    const pids = activeHarnessPids();
    expect(pids.length).toBeGreaterThanOrEqual(2); // champion runner + rewarder
    await controller.shutdown();
    expect(run.status).toBe('paused');
    expect(run.phaseDetail).toMatch(/closed/);
    expect(run.live!.metrics.feedStatus).toBe('idle');
    await until(() => pids.every((pid) => !isAlive(pid)), 10_000, 'harness processes gone');

    const controller2 = makeController();
    await controller2.resume(run.id);
    await waitLive(run);
    expect(run.live!.metrics.totalReward).toBe(totalBefore);
    appendObservations(5);
    await until(() => run.live!.recentSteps.at(-1)?.seq === 35 && run.live!.recentSteps.at(-2)?.reward !== null, 30_000, 'resumed steps');
    // the last step before the pause keeps no reward: its outcome would be an observation from after the pause
    expect(run.live!.recentSteps.find((s) => s.seq === 30)?.reward).toBeNull();
    expect(rewarded(run)).toBe(33);
    expect(run.live!.metrics.steps).toBe(35);
    expect(run.live!.recentSteps.at(-1)!.policyVersion).toBe(1);

    // policyModel is a hot config field: the champion runner restarts with it at the next observation
    const before = new Set(activeHarnessPids());
    run.config.live!.policyModel = 'qwen3:4b';
    appendObservations(1);
    await until(() => run.live!.recentSteps.at(-1)?.seq === 36, 30_000, 'step after the model change');
    expect(run.live!.recentSteps.at(-1)!.error).toBeNull();
    expect(activeHarnessPids().filter((pid) => !before.has(pid))).toHaveLength(1);

    await controller2.pause(run.id);
    expect(run.status).toBe('paused');
    expect(run.phaseDetail).toMatch(/Paused/);
  }, 120_000);
});

describe('live engine — managed environment and builders that finish (node)', () => {
  it('waits for the environment before acting, retries a failed ensure, and stops it on pause and stop', async () => {
    const env = new FakeEnvironment();
    env.failures = 2;
    const controller = makeController({ environment: env }, { environmentRetryMs: [150] });
    const run = makeRun('node', {}, { environment: [{ ...DESK_SPEC }] });
    seedSetUp(run, 'node');

    await controller.start(run.id);
    await until(() => /^Waiting for the environment — Desk is failed \(port 8787 is already in use\)\./.test(run.phaseDetail ?? ''), 20_000, 'waiting detail');
    expect(run.live!.metrics.feedStatus).toBe('error');
    expect(run.live!.metrics.feedError).toMatch(/^Environment not ready: Desk is failed/);
    await waitLive(run);
    expect(env.log[0]).toBe('active:true');
    expect(env.log.filter((e) => e === 'ensure')).toHaveLength(4); // before setup: 2 failures + ready; before the feed: ready
    expect(env.log).not.toContain('stop:paused');

    await controller.pause(run.id);
    expect(run.status).toBe('paused');
    expect(env.log.slice(-2)).toEqual(['active:false', 'stop:paused']);

    await controller.resume(run.id);
    await waitLive(run);
    expect(env.log.filter((e) => e === 'ensure')).toHaveLength(6);
    await controller.stop(run.id);
    expect(run.status).toBe('stopped');
    expect(env.log.slice(-2)).toEqual(['active:false', 'stop:all']);

    // restart recovery keeps the run paused and never touches the environment
    const stored = JSON.parse(JSON.stringify(run)) as ReinforceRun;
    stored.status = 'running';
    const before = env.log.length;
    controller.recover(stored);
    expect(stored.status).toBe('paused');
    expect(env.log).toHaveLength(before);
  }, 120_000);

  it('reminds the builder in the same session until the policy exists; policies live in policyDir with their own source tag', async () => {
    const controller = makeController();
    const run = makeRun('node', { policyDir: 'rl/models', sourceTagTemplate: 'desk-v{version}' });
    const layout = liveLayout(ws, 'node', 'rl/models');
    writeRewardFiles('node');
    writeFile(
      layout.policyEntry(1),
      "export function createPolicy() {\n  return { act() { return { direction: 'up', source: process.env.LOCALCLAUDE_SOURCE_TAG, mode: process.env.LOCALCLAUDE_ACTION_MODE }; } };\n}\n",
    );
    writeFile(layout.notes(1), '# Approach: always up\n');
    run.live!.championVersion = 1;
    run.live!.versions = [{ ...versionEntry(1, 'champion', 'always up'), path: 'rl/models/v1' }];
    run.live!.rewardFunctionPath = '.localclaude/live/reward.mjs';
    run.live!.rewardFunctionApproved = true;
    fs.writeFileSync(feedFile(), '');
    builder = async () => {
      if (calls.length === 3) writePolicyFile(layout.policyEntry(2), 'contrarian');
      return { reason: 'completed' };
    };

    await controller.start(run.id);
    await waitLive(run);
    appendObservations(120);
    await waitRewarded(run, 119);
    expect(run.live!.recentSteps[0].action).toEqual({ direction: 'up', source: 'desk-v1', mode: 'shadow' });

    await controller.learnNow(run.id);
    await until(() => versionOf(run, 2)?.status === 'rejected' && !run.live!.learning, 60_000, 'v2 evaluated');
    expect(calls).toHaveLength(3);
    expect(new Set(calls.map((c) => c.sessionId)).size).toBe(1);
    expect(calls[0].text).toContain('`rl/models/v2/policy.mjs`');
    for (const nudge of calls.slice(1)) {
      expect(nudge.text).toMatch(/^You have not created `rl\/models\/v2\/policy\.mjs` yet\. Stop exploring and create it now with write_file \(it must implement `export function createPolicy/);
      expect(nudge.text).toMatch(/then run `[^`]*replay[^`]* --policy rl\/models\/v2 [^`]*`\.$/);
    }
    expect(versionOf(run, 2)).toMatchObject({ path: 'rl/models/v2', error: null });
    const log = (await git.run(ws, ['log', '--name-only', '--format=%s'])).stdout;
    expect(log).toContain('rl/models/v2/policy.mjs');
    await controller.stop(run.id);
  }, 120_000);

  it('fails the version after two unanswered reminders', async () => {
    const controller = makeController();
    const run = makeRun('node');
    seedSetUp(run, 'node');
    await controller.start(run.id);
    await waitLive(run);
    appendObservations(120);
    await waitRewarded(run, 119);
    await controller.learnNow(run.id);
    await until(() => versionOf(run, 2)?.status === 'failed' && !run.live!.learning, 60_000, 'v2 failed');
    expect(calls).toHaveLength(3);
    expect(calls.slice(1).every((c) => c.text.startsWith('You have not created `.localclaude/live/policies/v2/policy.mjs` yet.'))).toBe(true);
    expect(versionOf(run, 2)!.error).toBe('The builder did not create .localclaude/live/policies/v2/policy.mjs.');
    expect(run.live!.championVersion).toBe(1);
    await controller.stop(run.id);
  }, 120_000);

  it('reminds a builder that only explored after the exploration budget, not after all its steps (§11.3)', async () => {
    const controller = makeController({}, { explorationTurns: 5 });
    const run = makeRun('node');
    seedSetUp(run, 'node');
    const layout = liveLayout(ws, 'node');
    builder = async () => {
      if (calls.length === 1) return { reason: 'max_turns' }; // 5 steps of reading and grepping, nothing written
      writePolicyFile(layout.policyEntry(2), 'contrarian');
      return { reason: 'completed' };
    };
    await controller.start(run.id);
    await waitLive(run);
    appendObservations(120);
    await waitRewarded(run, 119);
    await controller.learnNow(run.id);
    await until(() => versionOf(run, 2)?.status === 'rejected' && !run.live!.learning, 60_000, 'v2 evaluated');
    expect(calls).toHaveLength(2);
    expect(new Set(calls.map((c) => c.sessionId)).size).toBe(1);
    expect(calls[0].opts?.maxAgentTurns).toBe(5);
    expect(calls[1].text.startsWith('You have not created `.localclaude/live/policies/v2/policy.mjs` yet. Stop exploring')).toBe(true);
    expect(calls[1].opts?.maxAgentTurns).toBe(40);
    expect(versionOf(run, 2)).toMatchObject({ error: null });
    await controller.stop(run.id);
  }, 120_000);

  it('lets a builder that wrote its files within the exploration budget continue with the remaining steps', async () => {
    const controller = makeController({}, { explorationTurns: 5 });
    const run = makeRun('node');
    seedSetUp(run, 'node');
    const layout = liveLayout(ws, 'node');
    const details: string[] = [];
    builder = async () => {
      if (calls.length === 1) {
        writePolicyFile(layout.policyEntry(2), 'contrarian');
        return { reason: 'max_turns' }; // still verifying when the exploration budget ran out
      }
      details.push(run.phaseDetail ?? '');
      return { reason: 'completed' };
    };
    await controller.start(run.id);
    await waitLive(run);
    appendObservations(120);
    await waitRewarded(run, 119);
    await controller.learnNow(run.id);
    await until(() => versionOf(run, 2)?.status === 'rejected' && !run.live!.learning, 60_000, 'v2 evaluated');
    expect(calls).toHaveLength(2);
    expect(calls[0].opts?.maxAgentTurns).toBe(5);
    expect(calls[1].text.startsWith('Continue exactly where you left off — the required files exist now.')).toBe(true);
    expect(calls[1].text.endsWith('You have 35 more steps.')).toBe(true);
    expect(calls[1].opts?.maxAgentTurns).toBe(35);
    expect(details).toEqual(['Building policy v2 — continuing with the remaining 35 steps']);
    await controller.stop(run.id);
  }, 120_000);

  it('runs the builder with the full budget when the exploration budget is off or not smaller', async () => {
    const controller = makeController({}, { explorationTurns: 0 });
    const run = makeRun('node');
    seedSetUp(run, 'node');
    const layout = liveLayout(ws, 'node');
    builder = async () => {
      writePolicyFile(layout.policyEntry(2), 'contrarian');
      return { reason: 'completed' };
    };
    await controller.start(run.id);
    await waitLive(run);
    appendObservations(120);
    await waitRewarded(run, 119);
    await controller.learnNow(run.id);
    await until(() => versionOf(run, 2)?.status === 'rejected' && !run.live!.learning, 60_000, 'v2 evaluated');
    expect(calls).toHaveLength(1);
    expect(calls[0].opts?.maxAgentTurns).toBe(40);
    await controller.stop(run.id);
  }, 120_000);
});

function writePolicyFile(file: string, kind: ToyPolicy): void {
  writeFile(file, policySource('node', kind));
}
