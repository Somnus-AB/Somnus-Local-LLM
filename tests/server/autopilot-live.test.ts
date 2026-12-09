import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { GlobalSettings, ModelInfo, PermissionMode, ServerEvent, Session } from '../../src/shared/protocol';
import type { EnvironmentProcessState, LiveConfig, LivePolicyStatus, LivePolicyVersion, ReinforceConfig, ReinforceRun } from '../../src/shared/reinforce';
import type { RunThreadEntry } from '../../src/shared/reinforceThread';
import type { RunOutcome } from '../../src/server/agent/types';
import type { OllamaChatRequest, OllamaClient } from '../../src/server/ollama/types';
import { defaultSettings } from '../../src/server/config';
import { initialAutopilotState } from '../../src/server/reinforce/autopilot';
import { Git } from '../../src/server/reinforce/git';
import { createLiveController, initialLiveRunState, type LiveController, type LiveControllerOptions, type LiveDeps } from '../../src/server/reinforce/live';
import { activeHarnessPids } from '../../src/server/reinforce/live/harness';
import { liveLayout } from '../../src/server/reinforce/live/paths';
import { explorationHint } from '../../src/server/reinforce/live/prompts';
import { delayedRewardSource, explainedNotes, explainedPolicySource } from './live-explained-fixtures';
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
 * AUTOPILOT of LIVE runs (SPEC-PHASE3.md §13) with the real Node harness on the noisy sine-wave toy: retries with
 * back-off and the "previous attempt" prompt prefix, the fallback builder model, self-healing of a stalled /
 * broken feed and a failed environment process, the rewarder-declared reward delay (§13.1.6), decision visibility
 * (§12.1) and the instruction impact counters (§12.3). The builder agent is faked: `runAndWait` writes files.
 */

interface BuilderCall {
  sessionId: string;
  text: string;
  opts: { maxAgentTurns?: number; permissionMode?: PermissionMode } | undefined;
  title: string;
  iteration: number;
  /** builder model the child session was created with */
  model: string;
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
let childSessions: Map<string, { title: string; iteration: number; model: string }>;
let builder: (call: BuilderCall) => Promise<RunOutcome>;
let controllers: LiveController[];
let models: ModelInfo[];
let nextT: number;
let sessionCounter = 0;

beforeEach(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-autopilot-live-'));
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
  models = [];
  nextT = 0;
});

afterEach(async () => {
  for (const c of controllers) await c.shutdown();
  expect(activeHarnessPids()).toEqual([]);
  fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
});

// ───────────────────────────── fakes & helpers ─────────────────────────────

function model(name: string, gb: number, extra: Partial<ModelInfo> = {}): ModelInfo {
  return {
    name,
    family: 'fake',
    parameterSize: `${gb}B`,
    quantization: 'Q4_K_M',
    sizeBytes: Math.round(gb * 1024 ** 3),
    contextLength: 8192,
    capabilities: { completion: true, tools: true, thinking: false, vision: false },
    isCloud: false,
    modifiedAt: '',
    supportedEfforts: [],
    ...extra,
  };
}

function fakeOllama(): OllamaClient {
  return {
    baseUrl: 'http://fake',
    version: async () => '0.0.0',
    listModels: async () => models,
    getModel: async () => null,
    chatStream: async function* () {},
    chat: async (_req: OllamaChatRequest) => ({
      content: JSON.stringify({ learnings: ['Momentum works on a smooth wave.'], general: [false] }),
      thinking: '',
      toolCalls: [],
      doneReason: 'stop',
      promptEvalCount: 1,
      evalCount: 1,
      evalDurationNs: 1,
    }),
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
    createChildSession: (run, opts) => {
      const id = `child-${++sessionCounter}`;
      childSessions.set(id, { title: opts.title, iteration: opts.iteration, model: run.autopilotState?.fallbackBuilderModel ?? run.config.builderModel });
      return { id } as Session;
    },
    getOllama: () => fakeOllama(),
    getSettings: () => settings,
    dataDir: () => dataDir,
    onThreadEvent: (runId, entry) => {
      threadEntries.push({ runId, entry });
    },
    sessionTail: (sessionId) => `last words of ${sessionId}`,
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
    sampleTimeoutMs: 3000,
    setupRepairRounds: 1,
    retryBackoffMs: [300, 300],
    ...extraOptions,
  });
  controllers.push(controller);
  return controller;
}

function makeRun(live: Partial<LiveConfig> = {}, config: Partial<ReinforceConfig> = {}): ReinforceRun {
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
    runtime: 'node',
    learnEveryObservations: null,
    learnEveryMinutes: null,
    evaluationWindow: 100,
    promoteMarginPct: 5,
    shadowChallenger: false,
    shadowObservations: 36,
    maxPolicyVersions: null,
    decisionTimeoutSeconds: 5,
    rewardDelayAuto: true,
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
      autopilot: true,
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

function writePolicy(version: number, kind: ToyPolicy, approach: string): void {
  const layout = liveLayout(ws, 'node');
  writeFile(layout.policyEntry(version), policySource('node', kind));
  writeFile(layout.notes(version), `# Approach: ${approach}\n\nA ${approach} policy for the sine wave.\n`);
}

function writeRewardFiles(): void {
  const layout = liveLayout(ws, 'node');
  writeFile(layout.reward, rewardSource('node'));
  writeFile(layout.rewardTest, rewardTestSource('node', 'full'));
}

/** A workspace that already went through setup: reward function, v1 always-up champion, approved. */
function seedSetUp(run: ReinforceRun, opts: { reward?: string } = {}): void {
  const layout = liveLayout(ws, 'node');
  writeFile(layout.reward, opts.reward ?? rewardSource('node'));
  writeFile(layout.rewardTest, rewardTestSource('node', 'full'));
  writePolicy(1, 'alwaysUp', 'always up');
  const live = run.live!;
  live.championVersion = 1;
  live.versions = [versionEntry(1, 'champion', 'always up')];
  live.rewardFunctionPath = `.localclaude/live/${rewardFileName('node')}`;
  live.rewardFunctionApproved = true;
  fs.writeFileSync(feedFile(), '');
}

function feedFile(name = 'feed.jsonl'): string {
  return path.join(ws, name);
}

function appendObservations(count: number): void {
  const rows = sineObservations(count, 11 + nextT, nextT).map((o) => JSON.stringify(o));
  nextT += count;
  fs.appendFileSync(feedFile(), `${rows.join('\n')}\n`);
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

function versionOf(run: ReinforceRun, version: number): LivePolicyVersion | undefined {
  return run.live!.versions.find((v) => v.version === version);
}

function eventsOf(run: ReinforceRun, event: string): string[] {
  return threadEntries.flatMap(({ runId, entry }) => (runId === run.id && entry.kind === 'event' && entry.event === event ? [entry.text] : []));
}

const OOM = 'Ollama ran out of memory running "builder:latest" (CUDA error: out of memory). Try a smaller model or a smaller context window.';

// ───────────────────────────── tests ─────────────────────────────

describe('live autopilot — retries (§13.1.2)', () => {
  it('retries a failed setup with back-off, starts the next prompt with the failure and clears the counter after success', async () => {
    const controller = makeController();
    const run = makeRun();
    appendObservations(20);
    builder = async (call) => {
      if (calls.length === 1) return { reason: 'error', error: 'boom: the builder crashed' };
      expect(call.text).toMatch(/^# Previous attempt failed \(this is attempt 2\)/);
      expect(call.text).toContain('The setup builder failed: boom: the builder crashed');
      expect(call.text).toContain(`last words of ${calls[0].sessionId}`);
      writeRewardFiles();
      writePolicy(1, 'alwaysUp', 'always up');
      return { reason: 'completed' };
    };

    await controller.start(run.id);
    await until(() => run.autopilotState?.retries.setup === 1, 30_000, 'first setup failure');
    expect(run.status).toBe('running');
    expect(run.phase).toBe('setup');
    expect(run.phaseDetail).toMatch(/^Retrying setup in 1 s · attempt 2$/);
    expect(run.autopilotState).toMatchObject({ nextRetryAt: expect.any(Number), nextRetryReason: expect.stringContaining('boom') });
    expect(versionOf(run, 1)).toMatchObject({ status: 'failed', error: expect.stringContaining('boom') });
    expect(eventsOf(run, 'retry')).toEqual([expect.stringMatching(/^Setup failed \(attempt 1\): The setup builder failed: boom.*retrying in 1 s \(attempt 2\)\./)]);

    await waitLive(run);
    expect(calls).toHaveLength(2);
    // the retried setup reused v1 instead of leaving a dangling "building" version behind
    expect(run.live!.versions.map((v) => [v.version, v.status])).toEqual([[1, 'champion']]);
    expect(run.autopilotState).toMatchObject({ retries: {}, nextRetryAt: null, nextRetryReason: null });
    await controller.stop(run.id);
    expect(run.status).toBe('stopped');
  }, 90_000);

  it('does not retry without autopilot: the run fails as before', async () => {
    const controller = makeController();
    const run = makeRun({}, { autopilot: false });
    appendObservations(20);
    builder = async () => ({ reason: 'error', error: 'boom' });
    await controller.start(run.id);
    await until(() => run.status === 'failed', 30_000, 'failed run');
    expect(run.stopReason).toMatch(/boom/);
    expect(calls).toHaveLength(1);
    expect(run.autopilotState?.retries ?? {}).toEqual({});
  }, 60_000);

  it('switches to a fallback builder model after two model-caused failures', async () => {
    models = [model('builder:latest', 12), model('big-tool:latest', 15), model('mid-tool:latest', 9), model('tiny-notool', 2, { capabilities: { completion: true, tools: false, thinking: false, vision: false } })];
    const controller = makeController({ gpuMemoryGb: async () => 12 });
    const run = makeRun();
    appendObservations(20);
    builder = async () => {
      if (calls.length <= 2) return { reason: 'error', error: OOM };
      writeRewardFiles();
      writePolicy(1, 'alwaysUp', 'always up');
      return { reason: 'completed' };
    };

    await controller.start(run.id);
    await until(() => run.autopilotState?.retries.setup === 1, 30_000, 'first failure');
    expect(run.autopilotState!.fallbackBuilderModel).toBeNull();
    await until(() => run.autopilotState?.retries.setup === 2, 30_000, 'second failure');
    // 12 GB × 0.92 = 11 GB budget → mid-tool (big-tool does not fit, the failed builder is excluded)
    expect(run.autopilotState!.fallbackBuilderModel).toBe('mid-tool:latest');
    expect(eventsOf(run, 'retry')[1]).toContain('Switched the builder to the fallback model `mid-tool:latest` (builder:latest failed repeatedly; fits GPU · est.');
    await waitLive(run);
    expect(calls.map((c) => c.model)).toEqual(['builder:latest', 'builder:latest', 'mid-tool:latest']);
    expect(run.phaseDetail).toBeNull();
    await controller.stop(run.id);
  }, 90_000);

  it('retries a failed improvement cycle by itself (reusing its version number) and widens the exploration hint once patience is used up', async () => {
    const controller = makeController();
    const run = makeRun({}, { patience: 1 });
    seedSetUp(run);
    builder = async (call) => {
      if (calls.length === 1) return { reason: 'error', error: 'boom in the improve builder' };
      if (calls.length === 2) {
        expect(call.text).toContain('Build policy version 2.');
        writePolicy(2, 'contrarian', 'contrarian');
        return { reason: 'completed' };
      }
      writePolicy(3, 'momentum', 'momentum');
      return { reason: 'completed' };
    };
    await controller.start(run.id);
    await waitLive(run);
    appendObservations(120);
    await until(() => rewarded(run) >= 119, 60_000, 'rewarded steps');

    await controller.learnNow(run.id);
    await until(() => versionOf(run, 2)?.status === 'failed' && !run.live!.learning, 60_000, 'v2 failed');
    expect(run.status).toBe('running');
    expect(run.phase).toBe('live');
    expect(run.phaseDetail).toMatch(/^Retrying the improvement cycle in 1 s · attempt 2$/);
    expect(run.autopilotState).toMatchObject({ retries: { 'improve:v2': 1 }, nextRetryAt: expect.any(Number) });
    expect(eventsOf(run, 'retry')).toHaveLength(1);

    // the retry starts on its own (no LEARN NOW), rebuilds v2 instead of piling up failed entries, and its prompt
    // starts with what went wrong
    await until(() => calls.length >= 2, 30_000, 'retried cycle');
    expect(calls[1].text).toMatch(/^# Previous attempt failed \(this is attempt 2\)/);
    expect(calls[1].text).toContain('boom in the improve builder');
    await until(() => versionOf(run, 2)?.status === 'rejected' && !run.live!.learning, 60_000, 'v2 rejected');
    expect(run.live!.versions.map((v) => [v.version, v.status])).toEqual([
      [1, 'champion'],
      [2, 'rejected'],
    ]);
    expect(run.autopilotState).toMatchObject({ retries: {}, nextRetryAt: null, nextRetryReason: null });

    // v2 rejected = 1 version in a row without a new champion ≥ patience 1 → exploration hint, no stop
    await controller.learnNow(run.id);
    await until(() => calls.length >= 3, 30_000, 'third cycle');
    expect(calls[2].text).not.toMatch(/Previous attempt failed/);
    expect(calls[2].text).toContain(`# Exploration\n${explorationHint(1)}`);
    await until(() => versionOf(run, 3)?.status === 'champion', 60_000, 'v3 promoted');
    expect(run.status).toBe('running');
    await controller.stop(run.id);
  }, 150_000);

  it('re-applies the user instruction in the retry when the failed attempt never got evaluated (§12.3)', async () => {
    const controller = makeController();
    const run = makeRun();
    seedSetUp(run);
    const instruction = 'Only trade when the last three values rose';
    run.thread!.push({ id: 'u1', at: 5, kind: 'user', text: instruction, appliedAt: null, appliedIn: null });
    run.pendingInstructions = [{ id: 'u1', text: instruction, at: 5 }];
    builder = async () => {
      if (calls.length === 1) return { reason: 'error', error: 'boom in the improve builder' };
      writePolicy(2, 'contrarian', 'contrarian'); // the retry rebuilds v2
      return { reason: 'completed' };
    };
    await controller.start(run.id);
    await waitLive(run);
    appendObservations(120);
    await until(() => rewarded(run) >= 119, 60_000, 'rewarded steps');

    await controller.learnNow(run.id);
    await until(() => versionOf(run, 2)?.status === 'failed' && !run.live!.learning, 60_000, 'v2 failed');
    expect(calls[0].text).toContain('# The user asked\n- Only trade when the last three values rose');
    // the failed attempt hands the instruction back: pending again, no "applied in v2" record, no counters
    expect(run.pendingInstructions!.map((p) => p.id)).toEqual(['u1']);
    expect(run.appliedInstructions).toEqual([]);
    expect(run.instructionImpact).toEqual([]);
    expect(run.thread!.find((e) => e.id === 'u1')).toMatchObject({ appliedAt: null, appliedIn: null });

    // the autopilot retry applies it (counters anchored to the version that was really built)
    await until(() => versionOf(run, 2)?.status === 'rejected' && !run.live!.learning, 60_000, 'v2 evaluated');
    expect(calls[1].text).toContain('# The user asked\n- Only trade when the last three values rose');
    expect(run.pendingInstructions).toEqual([]);
    expect(run.appliedInstructions).toMatchObject([{ id: 'u1', appliedIn: 'Improvement cycle → v2', sinceVersion: 2 }]);
    expect(run.instructionImpact).toMatchObject([{ instructionId: 'u1' }]);
    expect(run.thread!.find((e) => e.id === 'u1')).toMatchObject({ appliedIn: 'Improvement cycle → v2' });
    await controller.stop(run.id);
  }, 150_000);

  it('hands the instruction back when a pause interrupts the cycle that consumed it', async () => {
    const controller = makeController();
    const run = makeRun();
    seedSetUp(run);
    const instruction = 'Only trade when the last three values rose';
    run.thread!.push({ id: 'u1', at: 5, kind: 'user', text: instruction, appliedAt: null, appliedIn: null });
    run.pendingInstructions = [{ id: 'u1', text: instruction, at: 5 }];
    builder = async () => {
      if (calls.length === 1) {
        setTimeout(() => void controller.pause(run.id), 0); // the operator pauses the run while v2 is being built
        await new Promise((r) => setTimeout(r, 400));
        return { reason: 'aborted' };
      }
      writePolicy(3, 'contrarian', 'contrarian');
      return { reason: 'completed' };
    };
    await controller.start(run.id);
    await waitLive(run);
    appendObservations(120);
    await until(() => rewarded(run) >= 119, 60_000, 'rewarded steps');
    await controller.learnNow(run.id);
    await until(() => run.status === 'paused', 30_000, 'paused');
    expect(versionOf(run, 2)).toMatchObject({ status: 'failed', error: 'Interrupted because the run was paused or stopped.' });
    expect(run.pendingInstructions!.map((p) => p.id)).toEqual(['u1']);
    expect(run.appliedInstructions).toEqual([]);
    expect(run.thread!.find((e) => e.id === 'u1')).toMatchObject({ appliedAt: null, appliedIn: null });
    expect(run.autopilotState?.nextRetryAt ?? null).toBeNull(); // a pause is not a failure

    // the interrupted cycle starts again by itself after the resume (no LEARN NOW, no count / time trigger needed)
    await controller.resume(run.id);
    await until(() => calls.length >= 2, 30_000, 're-armed cycle');
    await until(() => versionOf(run, 3)?.status === 'rejected' && !run.live!.learning, 60_000, 'v3 evaluated');
    expect(calls[1].text).toContain('# The user asked\n- Only trade when the last three values rose');
    expect(calls[1].text).not.toMatch(/Previous attempt failed/);
    expect(run.appliedInstructions).toMatchObject([{ id: 'u1', appliedIn: 'Improvement cycle → v3', sinceVersion: 3 }]);
    await controller.stop(run.id);
  }, 150_000);

  it('keeps a pending improvement retry across a pause and re-arms it on resume', async () => {
    const controller = makeController();
    const run = makeRun();
    seedSetUp(run);
    // a retry the previous session scheduled far ahead (as stored after a pause or an app restart)
    run.autopilotState = {
      ...initialAutopilotState(),
      retries: { 'improve:v2': 1 },
      nextRetryAt: Date.now() + 60_000,
      nextRetryReason: 'Improvement cycle failed: boom before the restart',
    };
    builder = async () => {
      writePolicy(2, 'momentum', 'momentum');
      return { reason: 'completed' };
    };
    await controller.start(run.id);
    await waitLive(run);
    appendObservations(120);
    await until(() => rewarded(run) >= 119, 60_000, 'rewarded steps');
    await controller.pause(run.id);
    expect(run.status).toBe('paused');
    expect(run.autopilotState.nextRetryAt).toEqual(expect.any(Number));
    expect(calls).toHaveLength(0);

    // the back-off has elapsed by the time the run resumes → the retry fires right after going live
    run.autopilotState.nextRetryAt = Date.now() + 300;
    await controller.resume(run.id);
    await waitLive(run);
    await until(() => calls.length >= 1, 30_000, 're-armed retry');
    expect(calls[0].text).toMatch(/^# Previous attempt failed \(this is attempt 2\)/);
    expect(calls[0].text).toContain('boom before the restart');
    await until(() => versionOf(run, 2)?.status === 'champion' && !run.live!.learning, 60_000, 'v2 promoted');
    expect(run.autopilotState).toMatchObject({ retries: {}, nextRetryAt: null, nextRetryReason: null });
    // stop clears the retry state for good
    await controller.stop(run.id);
    expect(run.autopilotState).toMatchObject({ nextRetryAt: null, nextRetryReason: null });
  }, 120_000);
});

describe('live autopilot — declared reward delay (§13.1.6), decisions (§12.1) and instruction impact (§12.3)', () => {
  it('adopts REWARD_DELAY_STEPS from the reward module, keeps reasoning / signals / trades and counts steps since an instruction', async () => {
    const controller = makeController();
    const run = makeRun();
    seedSetUp(run, { reward: delayedRewardSource('node', 2) });
    const layout = liveLayout(ws, 'node');
    builder = async (call) => {
      expect(call.text).toContain('Reward delay 2 step(s) (declared by the reward module)');
      writeFile(layout.policyEntry(2), explainedPolicySource('node'));
      writeFile(layout.notes(2), explainedNotes());
      return { reason: 'completed' };
    };
    await controller.start(run.id);
    await waitLive(run);
    expect(run.autopilotState?.declaredRewardDelay).toBe(2);
    expect(eventsOf(run, 'config_changed')).toEqual([expect.stringContaining('REWARD_DELAY_STEPS = 2: rewards are now computed 2 steps after each action (the configured delay is 1)')]);
    expect(JSON.parse(fs.readFileSync(layout.rules, 'utf8')).rewardDelaySteps).toBe(2);

    appendObservations(3);
    await until(() => run.live!.recentSteps.length === 3 && run.live!.recentSteps[0].reward !== null, 30_000, 'first reward');
    // step t is rewarded once observation t+2 exists
    expect(run.live!.recentSteps.map((s) => s.reward === null)).toEqual([false, true, true]);
    appendObservations(117);
    await until(() => rewarded(run) >= 118, 60_000, 'rewarded steps');
    // the always-up champion explains nothing: plain steps
    expect(run.live!.recentSteps.at(-1)).toMatchObject({ policyVersion: 1, reasoning: null, signals: null });

    const at = Date.now();
    run.thread = [{ id: 'u1', at, kind: 'user', text: 'Only buy after a clear rise', appliedAt: null, appliedIn: null }];
    run.pendingInstructions = [{ id: 'u1', text: 'Only buy after a clear rise', at }];
    await controller.learnNow(run.id);
    await until(() => versionOf(run, 2)?.status === 'champion', 60_000, 'v2 promoted');
    expect(run.appliedInstructions).toEqual([{ id: 'u1', text: 'Only buy after a clear rise', appliedAt: expect.any(Number), appliedIn: 'Improvement cycle → v2', sinceVersion: 2 }]);
    expect(run.instructionImpact).toEqual([{ instructionId: 'u1', stepsSince: 0, tradesSince: 0, lastTradeAt: null }]);
    expect(versionOf(run, 2)!.signalSummary).toEqual([
      { name: 'rise', role: 'last change of the value', weight: 0.7 },
      { name: 'streak', role: 'consecutive rises', weight: 0.3 },
      { name: 'min_rise', role: 'entry threshold', weight: null },
    ]);
    expect(versionOf(run, 1)!.signalSummary ?? null).toBeNull();

    // the explained champion acts: every step carries reasoning + signals, trades are counted per instruction
    appendObservations(40);
    await until(() => run.live!.recentSteps.filter((s) => s.policyVersion === 2).length >= 40, 60_000, 'v2 steps');
    const v2Steps = run.live!.recentSteps.filter((s) => s.policyVersion === 2);
    expect(v2Steps.every((s) => typeof s.reasoning === 'string' && /threshold/.test(s.reasoning))).toBe(true);
    expect(v2Steps.every((s) => s.signals && typeof s.signals.rise === 'number' && typeof s.signals.regime === 'string' && !('nested' in s.signals))).toBe(true);
    const trades = v2Steps.filter((s) => (s.action as { direction?: string }).direction === 'up');
    expect(trades.length).toBeGreaterThan(0);
    expect(trades.length).toBeLessThan(v2Steps.length);
    const impact = run.instructionImpact![0];
    expect(impact.stepsSince).toBe(v2Steps.length);
    expect(impact.tradesSince).toBe(trades.length);
    expect(impact.lastTradeAt).toBe(trades.at(-1)!.at);
    await controller.stop(run.id);
  }, 150_000);

  it('records a declared delay without using it when the reward delay is set manually', async () => {
    const controller = makeController();
    const run = makeRun({ rewardDelayAuto: false });
    seedSetUp(run, { reward: delayedRewardSource('node', 3) });
    await controller.start(run.id);
    await waitLive(run);
    expect(run.autopilotState?.declaredRewardDelay).toBe(3);
    expect(eventsOf(run, 'config_changed')).toEqual([expect.stringContaining('set manually to 1')]);
    appendObservations(2);
    await until(() => run.live!.recentSteps.length === 2 && run.live!.recentSteps[0].reward !== null, 30_000, 'delay 1 in force');
    await controller.stop(run.id);
  }, 60_000);
});

describe('live autopilot — self-healing (§13.1.3)', () => {
  function writeFeedAdapter(source: string): void {
    writeFile(liveLayout(ws, 'node').feed, source);
  }

  const HANGING_FEED = "setInterval(() => {}, 1000); // prints nothing\n";
  const WORKING_FEED = [
    'let t = 0;',
    "setInterval(() => { process.stdout.write(JSON.stringify({ t, value: Math.round(Math.sin(t * 0.35) * 1e4) / 1e4 }) + '\\n'); t++; }, 100);",
    '',
  ].join('\n');

  it('restarts a stalled feed and, after repeated restarts, repairs the agent-built adapter in a builder session', async () => {
    const controller = makeController({}, { healStallFactor: 1, healStallMinMs: 400, startGraceMs: 100, healMaxFeedRestarts: 2, feedRepairTestMs: 5000 });
    const run = makeRun({ feed: { kind: 'agent_built', description: 'the sine wave desk' } });
    seedSetUp(run);
    writeFeedAdapter(HANGING_FEED);
    builder = async (call) => {
      expect(call.title).toMatch(/feed repair/);
      expect(call.text).toContain('# The feed adapter stopped working');
      expect(call.text).toContain('restarted the adapter 2 times without getting a single new observation');
      expect(call.text).toContain('.localclaude/live/feed.mjs');
      writeFeedAdapter(WORKING_FEED);
      return { reason: 'completed' };
    };

    await controller.start(run.id);
    await until(() => eventsOf(run, 'self_heal').length >= 2, 30_000, 'two feed restarts');
    expect(eventsOf(run, 'self_heal')[0]).toMatch(/^The feed stalled — no observation for \d+ s .*Restarting the feed \(1 of 2 before the adapter is repaired\)/);
    expect(run.autopilotState).toMatchObject({ lastSelfHealAt: expect.any(Number), lastSelfHealText: expect.stringContaining('Restarting the feed') });
    await until(() => calls.length === 1, 30_000, 'repair session');
    await until(() => run.live!.metrics.steps >= 3, 30_000, 'observations after the repair');
    const heals = eventsOf(run, 'self_heal');
    expect(heals.some((t) => /a builder session repairs \.localclaude\/live\/feed\.mjs/.test(t))).toBe(true);
    expect(heals.at(-1)).toBe('The repaired feed adapter delivers observations again — restarting the feed.');
    expect(run.status).toBe('running');
    expect(run.autopilotState?.retries ?? {}).toEqual({});
    await controller.stop(run.id);
  }, 90_000);

  it('starts a failed environment process again periodically', async () => {
    class FailingEnvironment extends FakeEnvironment {
      started = 0;
      override status(): EnvironmentProcessState[] {
        const base = super.status()[0];
        return [this.started ? base : { ...base, status: 'failed', error: 'Restarted 5 times within 10 min and exited again.' }];
      }
      override async start(): Promise<void> {
        this.started++;
        await super.start();
      }
    }
    const env = new FailingEnvironment();
    const controller = makeController({ environment: env }, { healEnvironmentRetryMs: 200 });
    const run = makeRun({}, { environment: [{ ...DESK_SPEC }] });
    seedSetUp(run);
    await controller.start(run.id);
    await waitLive(run);
    await until(() => env.started >= 1, 20_000, 'environment start');
    expect(eventsOf(run, 'self_heal')).toEqual([expect.stringMatching(/^Environment process Desk failed \(too many restarts\) — starting it again \(retried every 1 s\)\./)]);
    expect(env.log).toContain('start');
    await controller.stop(run.id);
  }, 60_000);
});

describe('live autopilot — no silent stalls (reward repair, bounded shadow, champion that no longer loads, command feeds)', () => {
  /** The toy reward raising on live observations from t = fromT on (its tests and the samples carry no `t`). */
  function rewardFailingFrom(fromT: number): string {
    return [
      'export function reward(history, t) {',
      '  const step = history[t];',
      `  if (typeof step.observation.t === 'number' && step.observation.t >= ${fromT}) throw new Error('live data: field missing outside market hours');`,
      '  const later = history[history.length - 1];',
      '  const wentUp = later.observation.value >= step.observation.value;',
      "  const ok = ((step.action && step.action.direction) === 'up') === wentUp;",
      '  return { breakdown: { correct: ok ? 1 : 0, wrong: ok ? 0 : 1 } };',
      '}',
      '',
    ].join('\n');
  }
  const BROKEN_POLICY = "throw new Error('cannot import torch');\n";

  it('repairs a reward function that fails on live observations in a builder session and restarts the rewarder', async () => {
    const controller = makeController({}, { healRewardErrors: 5 });
    const run = makeRun();
    seedSetUp(run, { reward: rewardFailingFrom(0) });
    const layout = liveLayout(ws, 'node');
    builder = async (call) => {
      expect(call.title).toMatch(/reward repair/);
      expect(call.text).toContain('# The reward function fails on live observations');
      expect(call.text).toContain('live data: field missing outside market hours');
      expect(call.text).toContain('.localclaude/live/reward.mjs');
      writeFile(layout.reward, rewardSource('node'));
      return { reason: 'completed' };
    };
    await controller.start(run.id);
    await waitLive(run);
    appendObservations(10);
    await until(() => run.live!.recentSteps.filter((s) => /field missing/.test(s.error ?? '')).length >= 5, 30_000, 'reward errors');
    await until(() => calls.length === 1, 30_000, 'repair session');
    await until(() => eventsOf(run, 'self_heal').some((t) => /passes its tests again/.test(t)), 60_000, 'repaired');
    expect(eventsOf(run, 'self_heal')[0]).toMatch(/^The reward function failed on \d+ live observations in a row .* a builder session repairs \.localclaude\/live\/reward\.mjs now/);
    appendObservations(20);
    await until(() => run.live!.recentSteps.filter((s) => s.reward !== null).length >= 10, 30_000, 'rewards after the repair');
    expect(run.status).toBe('running');
    expect(run.autopilotState?.retries ?? {}).toEqual({});
    await controller.stop(run.id);
  }, 120_000);

  it('rejects a challenger whose shadow test cannot conclude because the reward path went dead', async () => {
    const controller = makeController({}, { healRewardErrors: 100_000, shadowPatienceFactor: 2 });
    const run = makeRun({ shadowChallenger: true, shadowObservations: 20 });
    seedSetUp(run, { reward: rewardFailingFrom(122) });
    builder = async () => {
      writePolicy(2, 'momentum', 'momentum');
      return { reason: 'completed' };
    };
    await controller.start(run.id);
    await waitLive(run);
    appendObservations(120);
    await until(() => rewarded(run) >= 119, 60_000, 'rewarded steps');
    await controller.learnNow(run.id);
    await until(() => versionOf(run, 2)?.status === 'shadow', 60_000, 'v2 shadowing');
    appendObservations(60);
    await until(() => versionOf(run, 2)?.status === 'rejected' && run.live!.challengerVersion === null, 60_000, 'shadow abandoned');
    expect(versionOf(run, 2)!.error).toMatch(/of the 20 shadow steps were rewarded after \d+ live observations — the reward function is not scoring them/);
    expect(versionOf(run, 2)!.shadowSteps).toBeLessThan(20);
    expect(run.status).toBe('running');
    expect(run.live!.learning).toBe(false);
    expect(run.autopilotState?.retries ?? {}).toEqual({});
    await controller.stop(run.id);
  }, 150_000);

  it('rolls back to the previous version when the champion no longer starts', async () => {
    const controller = makeController();
    const run = makeRun();
    seedSetUp(run);
    const layout = liveLayout(ws, 'node');
    writeFile(layout.policyEntry(2), BROKEN_POLICY);
    run.live!.versions = [versionEntry(1, 'retired', 'always up'), versionEntry(2, 'champion', 'broken')];
    run.live!.championVersion = 2;
    await controller.start(run.id);
    await waitLive(run);
    expect(run.live!.championVersion).toBe(1);
    expect(versionOf(run, 1)!.status).toBe('champion');
    expect(versionOf(run, 2)).toMatchObject({ status: 'failed', error: expect.stringMatching(/^Policy v2 failed to start: .*cannot import torch/) });
    expect(eventsOf(run, 'self_heal')).toEqual([expect.stringMatching(/^Champion v2 does not start .* rolled back to v1, which ran before\./)]);
    expect(eventsOf(run, 'retry')).toHaveLength(2);
    expect(run.autopilotState).toMatchObject({ retries: {}, nextRetryAt: null });
    expect(calls).toHaveLength(0);
    await controller.stop(run.id);
  }, 90_000);

  it('repairs the champion folder in a builder session when no other version can take over', async () => {
    const controller = makeController();
    const run = makeRun();
    seedSetUp(run);
    const layout = liveLayout(ws, 'node');
    writeFile(layout.policyEntry(1), BROKEN_POLICY);
    builder = async (call) => {
      expect(call.title).toMatch(/v1 repair/);
      expect(call.text).toContain('# Policy v1 no longer starts');
      expect(call.text).toContain('cannot import torch');
      writeFile(layout.policyEntry(1), policySource('node', 'alwaysUp'));
      return { reason: 'completed' };
    };
    await controller.start(run.id);
    await until(() => calls.length === 1, 60_000, 'repair session');
    await waitLive(run);
    expect(run.live!.championVersion).toBe(1);
    expect(eventsOf(run, 'self_heal')).toEqual([
      expect.stringMatching(/^Champion v1 does not start .* no other version can take over — a builder session repairs \.localclaude\/live\/policies\/v1 now\./),
    ]);
    expect(run.autopilotState).toMatchObject({ retries: {}, nextRetryAt: null });
    await controller.stop(run.id);
  }, 90_000);

  it('judges the candidate on its own when the champion fails its holdout replay', async () => {
    const controller = makeController();
    const run = makeRun();
    seedSetUp(run);
    const layout = liveLayout(ws, 'node');
    builder = async () => {
      writePolicy(2, 'momentum', 'momentum');
      return { reason: 'completed' };
    };
    await controller.start(run.id);
    await waitLive(run);
    appendObservations(120);
    await until(() => rewarded(run) >= 119, 60_000, 'rewarded steps');
    writeFile(layout.policyEntry(1), BROKEN_POLICY); // the champion's code breaks on disk while its runner keeps deciding
    await controller.learnNow(run.id);
    await until(() => versionOf(run, 2)?.status === 'champion' && !run.live!.learning, 90_000, 'v2 promoted');
    expect(versionOf(run, 2)!.baselineReplayReward).toBeNull();
    expect(eventsOf(run, 'error')).toEqual([expect.stringMatching(/^Champion v1 failed on the holdout replay .* v2 is judged on its own\./)]);
    expect(run.phaseDetail).toMatch(/judged on its own/);
    await controller.stop(run.id);
  }, 120_000);

  it('treats repeated empty builder replies as a model failure and switches to the fallback builder', async () => {
    models = [model('builder:latest', 12), model('mid-tool:latest', 9)];
    // one builder call per attempt: no deliverable reminders and no verification repair round
    const controller = makeController({ gpuMemoryGb: async () => 12, sessionTail: () => '', builderSilent: () => true }, { deliverableNudges: 0, setupRepairRounds: 0 });
    const run = makeRun();
    appendObservations(20);
    builder = async () => {
      if (calls.length <= 2) return { reason: 'completed' }; // said nothing, wrote nothing
      writeRewardFiles();
      writePolicy(1, 'alwaysUp', 'always up');
      return { reason: 'completed' };
    };
    await controller.start(run.id);
    await until(() => run.autopilotState?.retries.setup === 2, 60_000, 'second failure');
    expect(eventsOf(run, 'retry')[0]).toMatch(/is missing.*repeated empty replies/);
    expect(run.autopilotState!.fallbackBuilderModel).toBe('mid-tool:latest');
    await waitLive(run);
    expect(calls.map((c) => c.model)).toEqual(['builder:latest', 'builder:latest', 'mid-tool:latest']);
    await controller.stop(run.id);
  }, 120_000);

  it('repairs the workspace script of a command feed and keeps the feed failure out of the next improvement prompt', async () => {
    // the broken script fails fast (error path); a poll that spawns node must not count as a stall meanwhile
    const controller = makeController(
      {},
      { healFeedErrorMs: 300, healStallMinMs: 5000, healMaxFeedRestarts: 2, feedRepairTestMs: 3000, minRewardedSteps: 10, retryBackoffMs: [2000, 2000] },
    );
    const script = path.join(ws, 'feed-script.mjs');
    const BROKEN_SCRIPT = "console.error('exchange API changed');\nprocess.exit(1);\n";
    const WORKING_SCRIPT = "const t = Math.floor(Date.now() / 100) % 100000;\nprocess.stdout.write(JSON.stringify({ t, value: Math.round(Math.sin(t * 0.35) * 1e4) / 1e4 }) + '\\n');\n";
    fs.writeFileSync(script, BROKEN_SCRIPT);
    const run = makeRun({ feed: { kind: 'poll_command', command: 'node feed-script.mjs' }, intervalSeconds: 0.2 });
    seedSetUp(run);
    builder = async (call) => {
      if (calls.length === 1) {
        expect(call.title).toMatch(/feed repair/);
        expect(call.text).toContain('# The feed script stopped working');
        expect(call.text).toContain('Fix `feed-script.mjs` (run by the feed command `node feed-script.mjs`');
        fs.writeFileSync(script, BROKEN_SCRIPT); // the repair did not help
        return { reason: 'completed' };
      }
      writePolicy(2, 'momentum', 'momentum');
      return { reason: 'completed' };
    };
    await controller.start(run.id);
    await until(() => (run.autopilotState?.retries.feed ?? 0) >= 1, 60_000, 'failed feed repair');
    expect(eventsOf(run, 'self_heal').some((t) => /a builder session repairs feed-script\.mjs now/.test(t))).toBe(true);
    expect(run.autopilotState!.nextRetryReason).toMatch(/^The feed repair failed: The feed script still delivers no observation/);
    // the exchange (or the user) fixes the script: the feed delivers again and the feed-repair retry is done with
    fs.writeFileSync(script, WORKING_SCRIPT);
    await until(() => run.live!.metrics.steps >= 40 && rewarded(run) >= 30, 90_000, 'observations after the fix');
    expect(run.autopilotState).toMatchObject({ retries: {}, nextRetryAt: null, nextRetryReason: null });
    await controller.learnNow(run.id);
    await until(() => calls.length >= 2, 30_000, 'improvement cycle');
    expect(calls[1].title).toMatch(/v2$/);
    expect(calls[1].text).not.toMatch(/Previous attempt failed/);
    await until(() => !run.live!.learning && ['rejected', 'champion'].includes(versionOf(run, 2)?.status ?? ''), 90_000, 'v2 evaluated');
    await controller.stop(run.id);
  }, 180_000);

  it('reports the endless restart of a feed nobody can repair once per window', async () => {
    const controller = makeController({}, { healStallFactor: 1, healStallMinMs: 300, startGraceMs: 100, healMaxFeedRestarts: 2 });
    const run = makeRun(); // a file feed that never delivers
    seedSetUp(run);
    await controller.start(run.id);
    await until(() => run.status === 'running' && run.phase === 'live', 30_000, 'live');
    await until(() => /restart 5\)/.test(run.autopilotState?.lastSelfHealText ?? ''), 30_000, 'fifth restart');
    expect(eventsOf(run, 'self_heal')).toHaveLength(3);
    expect(eventsOf(run, 'self_heal')[2]).toMatch(/Restarting the feed \(restart 3\)/);
    await controller.stop(run.id);
  }, 60_000);

  it('blocks a policy that never trades (§17.3), then gives one quality round for a reward that cannot discriminate and a missing delay', async () => {
    const controller = makeController({}, { deliverableNudges: 0 });
    const run = makeRun({ objective: 'trade the sine wave: buy when it will rise — the settlement is known five observations later' });
    appendObservations(20);
    const layout = liveLayout(ws, 'node');
    const CONSTANT_REWARD = 'export function reward() {\n  return { breakdown: { correct: 0.5, wrong: 0.5 } };\n}\n';
    const LOOSE_TESTS = [
      "import assert from 'node:assert/strict';",
      'export function testBoth(reward) {',
      "  const r = reward([{ seq: 1, observation: { value: 0 }, action: { direction: 'up' } }, { seq: 2, observation: { value: 1 }, action: null }], 0).breakdown;",
      '  assert.ok(r.correct > 0);',
      '  assert.ok(r.wrong > 0);',
      '}',
      '',
    ].join('\n');
    const TRADING_POLICY = [
      'export function createPolicy() {',
      '  let entered = false;',
      '  return {',
      '    act(observation) {',
      '      const up = observation.value > 0 && !entered; // one entry per round (§18.2)',
      '      if (up) entered = true;',
      "      return { direction: up ? 'up' : 'down', reasoning: up ? 'value above 0 — buying' : 'value at or below 0 — holding', signals: { value: observation.value }, traded: up };",
      '    },',
      '  };',
      '}',
      '',
    ].join('\n');
    builder = async (call) => {
      if (calls.length === 1) {
        writeFile(layout.reward, CONSTANT_REWARD);
        writeFile(layout.rewardTest, LOOSE_TESTS);
        writePolicy(1, 'alwaysUp', 'always up'); // never marks a decision as traded
        return { reason: 'completed' };
      }
      if (calls.length === 2) {
        // a policy that never trades — not even on the amplified probe copies — is a blocking problem, not a note
        expect(call.text).toMatch(/^The automatic verification of your setup failed:/);
        expect(call.text).toContain('The policy never trades — none of the 20 observations the feed delivers produced a trade (no act() return had "traded": true and no order was attempted).');
        expect(call.text).toContain('Amplified copies of the observations did not make it trade either (numeric fields ×3: 0 trades;');
        expect(call.text).toMatch(/The observations the feed delivers have these fields \(nested paths; arrays show their first element\): t = 19; value = /);
        writeFile(layout.policyEntry(1), TRADING_POLICY);
        return { reason: 'completed' };
      }
      expect(call.text).toMatch(/^Your setup passes its tests and the dry run, but the quality checks found issues/);
      expect(call.text).toContain('returned the same total (0) for all');
      expect(call.text).toContain('declares no REWARD_DELAY_STEPS although the objective or rules speak of an outcome that is only known later');
      expect(call.text).not.toContain('never trades');
      writeRewardFiles(); // a discriminating reward — the delay stays as it is
      return { reason: 'completed' };
    };
    await controller.start(run.id);
    await waitLive(run);
    expect(calls).toHaveLength(3);
    expect(versionOf(run, 1)!.status).toBe('champion');
    // what the builder did not address in its quality round is accepted, but visible in the thread
    const notes = eventsOf(run, 'error');
    expect(notes).toHaveLength(1);
    expect(notes[0]).toMatch(/^Setup quality notes for v1: The reward module declares no REWARD_DELAY_STEPS /);
    expect(notes[0]).not.toMatch(/same total|never trades/);
    await controller.stop(run.id);
  }, 90_000);

  it('widens the evaluation window for a long declared reward delay instead of skipping every cycle', async () => {
    const controller = makeController();
    const run = makeRun();
    seedSetUp(run, { reward: delayedRewardSource('node', 30) });
    builder = async () => {
      writePolicy(2, 'momentum', 'momentum');
      return { reason: 'completed' };
    };
    await controller.start(run.id);
    await waitLive(run);
    expect(run.autopilotState?.declaredRewardDelay).toBe(30);
    appendObservations(120);
    await until(() => rewarded(run) >= 90, 60_000, 'rewarded steps');
    await controller.learnNow(run.id);
    await until(() => !run.live!.learning && /Not enough observations/.test(run.phaseDetail ?? ''), 30_000, 'skipped');
    expect(run.phaseDetail).toBe('Not enough observations for a holdout evaluation yet: 120 recorded, about 176 needed with a reward delay of 30 steps.');
    expect(eventsOf(run, 'phase')).toEqual([expect.stringMatching(/^Improvement cycle skipped — Not enough observations/)]);
    expect(calls).toHaveLength(0);
    appendObservations(80);
    await until(() => run.live!.metrics.steps >= 200, 60_000, '200 observations');
    await controller.learnNow(run.id);
    await until(() => calls.length === 1, 30_000, 'cycle started');
    expect(calls[0].text).toContain('Reward delay 30 step(s) (declared by the reward module)');
    await until(() => !run.live!.learning && ['rejected', 'champion'].includes(versionOf(run, 2)?.status ?? ''), 90_000, 'v2 evaluated');
    await controller.stop(run.id);
  }, 150_000);
});

describe('live — no-trade watchdog (SPEC-PHASE3.md §17.4)', () => {
  /** Reads `observation[field]` (0 when it is not there) and trades when it clears 0 — once per 50-t round (§18.2). */
  function fieldPolicy(field: string): string {
    return [
      'export const THRESHOLDS = { value: 0 };',
      'export function createPolicy() {',
      '  let lastRound = null;',
      '  return {',
      '    act(observation) {',
      `      const v = typeof observation.${field} === 'number' ? observation.${field} : 0;`,
      '      const round = Math.floor(observation.t / 50);',
      '      const trade = v > THRESHOLDS.value && round !== lastRound;',
      '      if (trade) lastRound = round;',
      "      return { direction: trade ? 'up' : 'down', reasoning: trade ? 'value above 0 — buying' : 'value at or below 0 — holding', signals: { value: v }, traded: trade };",
      '    },',
      '  };',
      '}',
      '',
    ].join('\n');
  }

  function writeVersion(version: number, source: string, approach: string): void {
    const layout = liveLayout(ws, 'node');
    writeFile(layout.policyEntry(version), source);
    writeFile(layout.notes(version), `# Approach: ${approach}\n\nReads the value.\n`);
  }

  function policyTexts(run: ReinforceRun, version: number): string[] {
    return threadEntries.flatMap(({ runId, entry }) => (runId === run.id && entry.kind === 'policy' && entry.version === version ? [entry.text] : []));
  }

  it('replaces a champion that never trades on live data with a repaired version built from the live evidence', async () => {
    const controller = makeController({}, { deadPolicyMinDecisions: 20, deadPolicyMinutes: 0 });
    const run = makeRun({ objective: 'trade the sine wave: buy when it will rise' });
    seedSetUp(run);
    // v1 reads a field the feed does not deliver: its only signal is always 0 and it never trades
    writeVersion(1, fieldPolicy('level'), 'threshold on level');
    builder = async (call) => {
      expect(call.title).toMatch(/v2 \(no-trade repair\)$/);
      expect(call.text).toContain('# Champion v1 never trades');
      expect(call.text).toMatch(/It made no trade in 2\d live decisions/);
      expect(call.text).toContain('Its signals over that time: value: always 0.');
      expect(call.text).toContain('Its reasoning: "value at or below 0 — holding"');
      expect(call.text).toContain('# Fields of the newest live observation');
      expect(call.text).toMatch(/\n- t = \d+\n- value = -?\d/);
      expect(call.text).toContain('# Newest live observations');
      expect(call.text).toContain('Do not lower thresholds just to force trades');
      expect(call.text).toMatch(/dryrun\.mjs[^\n]*--policy \.localclaude\/live\/policies\/v2/);
      writeVersion(2, fieldPolicy('value'), 'threshold on value');
      return { reason: 'completed' };
    };

    await controller.start(run.id);
    await waitLive(run);
    appendObservations(60);
    await until(() => run.live!.championVersion === 2, 60_000, 'v2 champion');
    expect(calls).toHaveLength(1);
    expect(eventsOf(run, 'self_heal')).toContainEqual(
      expect.stringMatching(/^Champion v1 made no trade in 2\d live decisions \(about 1 min\) — its signals: value: always 0\. A builder writes a repaired version from the live data\.$/),
    );
    expect(policyTexts(run, 2)).toContainEqual(
      expect.stringMatching(/^v2 replaces v1, which made no trade in 2\d live decisions — on the newest live observations v2 traded \d+ times? in \d+ decisions \(about \d+ s\)\.$/),
    );
    expect(versionOf(run, 2)).toMatchObject({ status: 'champion', approach: 'threshold on value' });
    // the new champion trades on the live data
    appendObservations(30);
    await until(() => run.live!.recentSteps.some((s) => s.policyVersion === 2 && s.reasoning === 'value above 0 — buying'), 30_000, 'a v2 trade');
    expect(run.status).toBe('running');
    await controller.stop(run.id);
  }, 120_000);

  it('rejects a repair that still never trades, keeps the champion and pauses after too many failures', async () => {
    const controller = makeController({}, { deadPolicyMinDecisions: 20, deadPolicyMinutes: 0, policyRepairMaxFailures: 1, policyRepairPauseMs: 60 * 60_000 });
    const run = makeRun({ objective: 'trade the sine wave: buy when it will rise' });
    seedSetUp(run);
    writeVersion(1, fieldPolicy('level'), 'threshold on level');
    builder = async () => {
      writeVersion(2, fieldPolicy('still_missing'), 'another missing field');
      return { reason: 'completed' };
    };

    await controller.start(run.id);
    await waitLive(run);
    appendObservations(60);
    await until(() => versionOf(run, 2)?.status === 'rejected', 60_000, 'v2 rejected');
    expect(versionOf(run, 2)!.error).toMatch(
      /^v2 did not pass the checks on the newest live observations: On the \d+ observations the feed really delivers, every signal the policy reports stays the same \(value = 0\) and it never trades/,
    );
    expect(versionOf(run, 2)!.error).toMatch(/The observations the feed delivers have these fields \(nested paths; arrays show their first element\): t = \d+; value = /);
    expect(run.live!.championVersion).toBe(1);
    expect(eventsOf(run, 'error')).toContainEqual(
      expect.stringMatching(/^1 no-trade repair in a row did not produce a policy that trades on the live data — the next attempt waits 60 min\./),
    );
    // paused: a whole new window without a trade does not start another repair
    const stepsBefore = run.live!.metrics.steps;
    appendObservations(40);
    await until(() => run.live!.metrics.steps >= stepsBefore + 30, 30_000, 'more observations');
    expect(calls).toHaveLength(1);
    expect(run.status).toBe('running');
    await controller.stop(run.id);
  }, 120_000);
});

describe('live — mission limits, budget resets and rewards that see outcomes (SPEC-PHASE3.md §18)', () => {
  /** Trades whenever `observation.value` clears `threshold`; with `perRound` at most once per `perRound` t-units. */
  function tradingPolicy(threshold: number, perRound: number | null = null): string {
    return [
      'export function createPolicy() {',
      '  let lastRound = null;',
      '  return {',
      '    act(observation) {',
      '      const v = observation.value;',
      `      const round = ${perRound === null ? 'null' : `Math.floor(observation.t / ${perRound})`};`,
      `      const trade = v > ${threshold} && (round === null || round !== lastRound);`,
      '      if (trade) lastRound = round;',
      "      return { direction: trade ? 'up' : 'down', reasoning: trade ? 'value high — buying' : 'holding', signals: { value: v }, traded: trade };",
      '    },',
      '  };',
      '}',
      '',
    ].join('\n');
  }

  function writeVersion(version: number, source: string, approach: string): void {
    const layout = liveLayout(ws, 'node');
    writeFile(layout.policyEntry(version), source);
    writeFile(layout.notes(version), `# Approach: ${approach}\n\nTrades the wave.\n`);
  }

  function policyTexts(run: ReinforceRun, version: number): string[] {
    return threadEntries.flatMap(({ runId, entry }) => (runId === run.id && entry.kind === 'policy' && entry.version === version ? [entry.text] : []));
  }

  /** An env_client whose reset() appends the cash it was called with to resets.log next to it. */
  const RESET_CLIENT = [
    "import fs from 'node:fs';",
    'export function state() { return {}; }',
    'export function reset(cash) {',
    "  fs.appendFileSync(new URL('./resets.log', import.meta.url), `${cash ?? 'default'}\n`);",
    '  return { ok: true, cash: cash ?? 1000 };',
    '}',
    '',
  ].join('\n');

  it('replaces a champion that trades on every observation, and resets the paper budget for each champion', async () => {
    const controller = makeController();
    const run = makeRun({
      objective: 'trade the sine wave: buy when it will rise',
      actionMode: 'live',
      mission: 'Each round (60 s) open at most ONE position, then hold.',
      episodeSeconds: 60,
      maxEntriesPerEpisode: 1,
      budgetCash: 500,
    });
    seedSetUp(run);
    writeVersion(1, tradingPolicy(-2), 'buys on every observation');
    const layout = liveLayout(ws, 'node');
    writeFile(layout.envClient, RESET_CLIENT);
    const resets = () => (fs.existsSync(path.join(path.dirname(layout.envClient), 'resets.log')) ? fs.readFileSync(path.join(path.dirname(layout.envClient), 'resets.log'), 'utf8').trim().split('\n') : []);
    builder = async (call) => {
      expect(call.title).toMatch(/v2 \(overtrading repair\)$/);
      expect(call.text).toContain('# Mission — always follow it (it overrides your own ideas)\nEach round (60 s) open at most ONE position, then hold.');
      expect(call.text).toContain('# Champion v1 trades far too often');
      expect(call.text).toMatch(/It opened \d+ positions in the last 60 s — the mission allows one round \/ episode lasts 60 s · at most 1 entry \(new positions\) per round\./);
      expect(call.text).toContain('- POSITION DISCIPLINE: act() runs on EVERY observation');
      writeVersion(2, tradingPolicy(0, 50), 'one entry per round');
      return { reason: 'completed' };
    };

    await controller.start(run.id);
    await waitLive(run);
    // the champion that starts acting gets a fresh budget once
    await until(() => resets().length === 1 && run.live!.budgetResetVersion === 1, 20_000, 'first budget reset');
    expect(resets()).toEqual(['500']);
    expect(eventsOf(run, 'phase')).toContainEqual(expect.stringMatching(/^v1 starts acting — paper budget reset so it starts from the same bankroll: Paper budget reset to \$500/));
    appendObservations(40);
    await until(() => run.live!.championVersion === 2, 60_000, 'v2 champion');
    expect(calls).toHaveLength(1);
    expect(eventsOf(run, 'self_heal')).toContainEqual(expect.stringMatching(/^Champion v1 opened \d+ positions within 60 s — the mission allows .* A builder writes a repaired version from the live data\.$/));
    expect(policyTexts(run, 2)).toContainEqual(
      expect.stringMatching(/^v2 replaces v1, which opened \d+ positions within 60 s — the mission allows .* — on the newest live observations v2 traded \d+ times? in \d+ decisions \(about \d+ s\)\.$/),
    );
    // the new champion starts from a fresh budget too — once
    await until(() => resets().length === 2 && run.live!.budgetResetVersion === 2, 20_000, 'second budget reset');
    expect(eventsOf(run, 'phase')).toContainEqual(expect.stringMatching(/^v2 took over — paper budget reset so it starts from the same bankroll: Paper budget reset to \$500/));
    await controller.stop(run.id);
    expect(resets()).toHaveLength(2);
  }, 120_000);

  it('repairs a reward that returns the same value for every step although the champion trades', async () => {
    const controller = makeController();
    const run = makeRun({ objective: 'trade the sine wave: buy when it will rise' });
    const BLIND_REWARD = 'export function reward() {\n  return { breakdown: { correct: 0, wrong: 0 } };\n}\n';
    seedSetUp(run, { reward: BLIND_REWARD });
    writeVersion(1, tradingPolicy(0.8), 'buys the peaks');
    builder = async (call) => {
      expect(call.title).toMatch(/reward repair$/);
      expect(call.text).toContain('# The reward cannot see outcomes');
      expect(call.text).toMatch(/The champion traded \d+ times in the last \d+ rewarded steps, yet every step got the same reward \(0\)\./);
      expect(call.text).toContain('# Recent live observations');
      writeFile(liveLayout(ws, 'node').reward, rewardSource('node'));
      return { reason: 'completed' };
    };

    await controller.start(run.id);
    await waitLive(run);
    appendObservations(120);
    await until(() => calls.length === 1, 60_000, 'reward repair session');
    await until(() => eventsOf(run, 'self_heal').some((t) => t.startsWith('The repaired reward function passes its tests again')), 60_000, 'repair verified');
    expect(eventsOf(run, 'self_heal')).toContainEqual(
      expect.stringMatching(/^Every reward of champion v1 is 0 although it traded \d+ times in \d+ rewarded steps — the reward cannot see outcomes/),
    );
    // the repaired reward tells good decisions from bad ones
    appendObservations(60);
    await until(() => new Set(run.live!.recentSteps.filter((s) => s.reward !== null).slice(-30).map((s) => s.reward)).size > 1, 60_000, 'varying rewards');
    await controller.stop(run.id);
  }, 150_000);
});

describe('live — a locked base collects proposals (SPEC-PHASE3.md §19)', () => {
  function oncePerRound(threshold: number): string {
    return [
      'export function createPolicy() {',
      '  let lastRound = null;',
      '  return {',
      '    act(observation) {',
      '      const round = Math.floor(observation.t / 50);',
      `      const trade = observation.value > ${threshold} && round !== lastRound;`,
      '      if (trade) lastRound = round;',
      "      return { direction: trade ? 'up' : 'down', reasoning: trade ? 'peak — buying' : 'holding', signals: { value: observation.value }, traded: trade };",
      '    },',
      '  };',
      '}',
      '',
    ].join('\n');
  }

  it("turns a contradiction in the live data and a builder's \"Base change proposal\" into proposals — the base itself stays as it is", async () => {
    const controller = makeController();
    const run = makeRun({
      objective: 'trade the sine wave: buy when it will rise',
      mission: 'Each round open at most one position.',
      baseFacts: [{ id: 'counter', text: 'The counter t starts at 0.', source: 'observation: t = 0', verified: true, evidencePath: 't', evidenceValue: 0 }],
    });
    seedSetUp(run);
    const layout = liveLayout(ws, 'node');
    writeFile(layout.policyEntry(1), oncePerRound(0.8));
    builder = async (call) => {
      const m = /Build policy version (\d+)/.exec(call.text);
      if (!m) throw new Error(`unexpected builder prompt: ${call.text.slice(0, 120)}`);
      expect(call.text).toContain('# Base facts — how the environment works');
      expect(call.text).toContain('- ✓ The counter t starts at 0. (observation: t = 0)');
      expect(call.text).toContain('# The base is fixed');
      writeFile(layout.policyEntry(Number(m[1])), oncePerRound(0.6));
      writeFile(layout.notes(Number(m[1])), '# Approach: earlier entries\n\nBuys a bit earlier.\n\nBase change proposal: allow a second entry per round when the wave reverses.\n');
      return { reason: 'completed' };
    };

    await controller.start(run.id);
    await waitLive(run);
    appendObservations(120);
    await until(() => (run.live!.baseProposals ?? []).some((p) => p.by === 'data check'), 60_000, 'data-check proposal');
    const data = run.live!.baseProposals!.find((p) => p.by === 'data check')!;
    expect(data).toMatchObject({ field: 'baseFacts', status: 'pending' });
    expect(data.summary).toMatch(/^"The counter t starts at 0\." — the live data now shows t = \d+ \(it was 0\)$/);
    expect(run.config.live!.baseFacts![0]).toMatchObject({ evidenceValue: 0, verified: true }); // locked: unchanged
    expect(eventsOf(run, 'phase')).toContainEqual(expect.stringMatching(/^Proposed base change \(data check\): "The counter t starts at 0\." — .* waits for your approval/));

    await until(() => rewarded(run) >= 100, 60_000, 'rewarded');
    await controller.learnNow(run.id);
    await until(() => (run.live!.baseProposals ?? []).some((p) => p.by === 'builder v2'), 90_000, 'builder proposal');
    expect(run.live!.baseProposals!.find((p) => p.by === 'builder v2')).toMatchObject({
      field: 'mission',
      proposed: null,
      status: 'pending',
      summary: 'allow a second entry per round when the wave reverses.',
    });
    expect(eventsOf(run, 'phase')).toContainEqual(expect.stringMatching(/^Proposed base change \(builder v2\): allow a second entry per round/));
    expect(run.config.live!.mission).toBe('Each round open at most one position.');
    await until(() => !run.live!.learning, 90_000, 'cycle over');
    await controller.stop(run.id);
  }, 200_000);
});

describe('live — the run audits its builders (SPEC-PHASE3.md §20.1)', () => {
  const STUB_POLICY = [
    'export function createPolicy() {',
    '  return {',
    '    act(observation) {',
    '      // TODO: replace this with the real signal',
    "      return { direction: 'up', reasoning: 'always up for now', signals: { value: observation.value }, traded: false };",
    '    },',
    '  };',
    '}',
    '',
  ].join('\n');

  it('turns placeholder code in the setup builder\'s work into a quality round, and audits improvement builders in the thread', async () => {
    const controller = makeController();
    const run = makeRun();
    appendObservations(20);
    const layout = liveLayout(ws, 'node');
    builder = async (call) => {
      if (calls.length === 1) {
        writeFile(layout.reward, rewardSource('node'));
        writeFile(layout.rewardTest, rewardTestSource('node', 'full'));
        writePolicy(1, 'alwaysUp', 'always up');
        writeFile(layout.policyEntry(1), STUB_POLICY);
        return { reason: 'completed' };
      }
      if (calls.length === 2) {
        expect(call.text).toMatch(/^Your setup passes its tests and the dry run, but the quality checks found issues/);
        expect(call.text).toMatch(/Audit by the run: \.localclaude\/live\/policies\/v1\/policy\.mjs:4 — /);
        writePolicy(1, 'momentum', 'momentum');
        return { reason: 'completed' };
      }
      const m = /Build policy version (\d+)/.exec(call.text);
      if (m) {
        writePolicy(Number(m[1]), 'contrarian', 'contrarian');
        writeFile(
          layout.policyEntry(Number(m[1])),
          policySource('node', 'contrarian').replace('export function createPolicy() {', "export function createPolicy() {\n  // FIXME: the threshold is a guess\n  throw new Error('not implemented');"),
        );
        return { reason: 'completed' };
      }
      throw new Error(`unexpected builder prompt: ${call.text.slice(0, 120)}`);
    };

    await controller.start(run.id);
    await waitLive(run);
    expect(calls).toHaveLength(2);
    expect(eventsOf(run, 'error').filter((t) => t.startsWith('Setup quality notes'))).toEqual([]);

    appendObservations(120);
    await until(() => rewarded(run) >= 100, 60_000, 'rewarded');
    await controller.learnNow(run.id);
    await until(() => eventsOf(run, 'error').some((t) => t.startsWith('Audit of v2:')), 90_000, 'audit of v2');
    const note = eventsOf(run, 'error').find((t) => t.startsWith('Audit of v2:'))!;
    expect(note).toMatch(/policies\/v2\/policy\.mjs:\d+ — /);
    await until(() => !run.live!.learning, 90_000, 'cycle over');
    expect(versionOf(run, 2)!.summary).toMatch(/Audit by the run: .*policies\/v2\/policy\.mjs:\d+ — /);
    await controller.stop(run.id);
  }, 200_000);
});

describe('live — an old reward that reads outcomes from the decision is repaired first (SPEC-PHASE3.md §20.6)', () => {
  it('checks the reward code when the run starts and repairs it before any improvement cycle', async () => {
    const controller = makeController();
    const run = makeRun();
    const PNL_REWARD = [
      'export function reward(history, t) {',
      '  const action = history[t].action || {};',
      '  const pnl = action.pnl ?? 0;',
      '  return { breakdown: { correct: pnl > 0 ? 1 : 0, wrong: pnl < 0 ? 1 : 0 } };',
      '}',
      '',
    ].join('\n');
    seedSetUp(run, { reward: PNL_REWARD });
    builder = async (call) => {
      expect(call.title).toMatch(/reward repair$/);
      expect(call.text).toContain('# The reward cannot see outcomes\nThe run checked the reward code when it started.');
      expect(call.text).toContain('It reads `action.pnl`');
      writeFile(liveLayout(ws, 'node').reward, rewardSource('node'));
      return { reason: 'completed' };
    };
    await controller.start(run.id);
    await waitLive(run);
    expect(eventsOf(run, 'error')).toContainEqual(expect.stringMatching(/^The reward code reads action\.pnl — no decision carries an outcome/));
    appendObservations(5);
    await until(() => calls.length === 1, 30_000, 'reward repair session');
    await until(() => eventsOf(run, 'self_heal').some((t) => t.startsWith('The repaired reward function passes its tests again')), 60_000, 'repair verified');
    expect(eventsOf(run, 'self_heal')).toContainEqual(expect.stringMatching(/^The reward code reads action\.pnl, which no decision carries/));
    expect(calls).toHaveLength(1);
    await controller.stop(run.id);
  }, 120_000);
});

describe('live — the training data is this run\'s own (SPEC-PHASE3.md §20.6)', () => {
  it('never hands a builder observations that older runs wrote into the shared log', async () => {
    const controller = makeController();
    const run = makeRun();
    seedSetUp(run);
    const layout = liveLayout(ws, 'node');
    // an older run left rows in another layout
    const old = Array.from({ length: 30 }, (_, i) => JSON.stringify({ seq: i + 1, at: 1000 + i, observation: { old_layout: true, up_bid: 0.5 } }));
    writeFile(layout.observations, `${old.join('\n')}\n`);
    let trainText = '';
    builder = async (call) => {
      const m = /Build policy version (\d+)/.exec(call.text);
      if (!m) throw new Error(`unexpected builder prompt: ${call.text.slice(0, 120)}`);
      trainText = fs.readFileSync(path.join(ws, '.localclaude', 'live', 'train', 'observations.jsonl'), 'utf8');
      writePolicy(Number(m[1]), 'momentum', 'momentum');
      return { reason: 'completed' };
    };
    await controller.start(run.id);
    await waitLive(run);
    appendObservations(120);
    await until(() => rewarded(run) >= 100, 60_000, 'rewarded');
    await controller.learnNow(run.id);
    await until(() => trainText !== '', 60_000, 'builder saw the training data');
    expect(trainText).not.toContain('old_layout');
    expect(trainText.trim().split('\n').length).toBeGreaterThan(10);
    await until(() => !run.live!.learning, 90_000, 'cycle over');
    await controller.stop(run.id);
  }, 150_000);
});

describe('live — extra data sources ride along in every observation (SPEC-PHASE3.md §21.1)', () => {
  it('merges the latest value under context.<id>, picks up a source added while running, and stops with the feed', async () => {
    const http = await import('node:http');
    let hits = 0;
    const server = http.createServer((req, res) => {
      hits++;
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ data: { value: 42 + hits, classification: 'Greed' }, other: 'x' }));
    });
    await new Promise<void>((r) => server.listen(0, '127.0.0.1', r));
    const port = (server.address() as { port: number }).port;
    try {
      const controller = makeController();
      const run = makeRun({
        dataSources: [{ id: 'mood', label: 'Mood', kind: 'http', url: `http://127.0.0.1:${port}/mood`, everySeconds: 5, jsonPath: 'data', fields: ['value', 'classification'], enabled: true }],
      });
      seedSetUp(run);
      await controller.start(run.id);
      await waitLive(run);
      appendObservations(10);
      await until(() => run.live!.recentSteps.length >= 5, 30_000, 'steps');
      const step = run.live!.recentSteps.at(-1)!;
      const obs = (typeof step.observation === 'string' ? JSON.parse(step.observation) : step.observation) as Record<string, unknown>;
      const context = obs.context as Record<string, unknown>;
      expect(context.mood).toMatchObject({ value: expect.any(Number), classification: 'Greed' });
      expect(typeof context.mood_at).toBe('number');
      expect(run.live!.dataSourceStates).toEqual([expect.objectContaining({ id: 'mood', status: 'ok' })]);
      // a second source added through the config while running (HOT) joins the next observations
      run.config = { ...run.config, live: { ...run.config.live!, dataSources: [...run.config.live!.dataSources!, { id: 'mood2', label: 'Mood 2', kind: 'http', url: `http://127.0.0.1:${port}/two`, everySeconds: 5, jsonPath: 'other', enabled: true }] } };
      await until(() => (run.live!.dataSourceStates ?? []).some((s) => s.id === 'mood2' && s.status === 'ok'), 20_000, 'second source polled');
      appendObservations(5);
      await until(() => {
        const last = run.live!.recentSteps.at(-1)!;
        const o = (typeof last.observation === 'string' ? JSON.parse(last.observation) : last.observation) as { context?: Record<string, unknown> };
        return o.context?.mood2 === 'x';
      }, 20_000, 'second source in the observation');
      const before = hits;
      await controller.stop(run.id);
      await new Promise((r) => setTimeout(r, 1500));
      expect(hits - before).toBeLessThanOrEqual(1); // the poller stopped with the feed
    } finally {
      server.close();
    }
  }, 90_000);
});
