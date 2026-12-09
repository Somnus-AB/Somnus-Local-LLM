import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type {
  AssistantMessage,
  GlobalSettings,
  ModelInfo,
  PermissionMode,
  ReinforceConfig,
  ReinforceRun,
  ServerEvent,
  Session,
  SessionRuntimeState,
} from '../../src/shared/protocol';
import type { AuditFinding, IterationAudit, RunRequirements } from '../../src/shared/reinforce';
import type { RunInput, RunOutcome } from '../../src/server/agent/types';
import type { OllamaChatRequest, OllamaClient } from '../../src/server/ollama/types';
import { defaultSettings } from '../../src/server/config';
import { SessionStore } from '../../src/server/sessions/store';
import { requirementsBasis, type AuditInput } from '../../src/server/reinforce/audit';
import {
  FORCE_STOPPED_BY_USER,
  ReinforceEngine,
  STOPPED_BY_USER,
  WAITING_FOR_APPROVAL,
  runBranchName,
  type ReinforceRunManager,
} from '../../src/server/reinforce/engine';
import { Git } from '../../src/server/reinforce/git';
import { globalLearningsFile, projectLearningsFile, readLessons } from '../../src/server/reinforce/learnings';
import {
  INTERRUPTED_BY_RESTART,
  INTERRUPTED_BY_STOP,
  PAUSED_BY_RESTART_DETAIL,
  ReinforceStore,
  initialEngineState,
  shortRunId,
} from '../../src/server/reinforce/store';
import { normalizeReinforceConfig } from '../../src/server/reinforce/validate';
import { DESK_SPEC, FakeEnvironment } from './live-fixtures';

// ───────────────────────────── fakes ─────────────────────────────

interface BuilderCall {
  sessionId: string;
  session: Session;
  input: RunInput;
  opts: { maxAgentTurns?: number; permissionMode?: PermissionMode } | undefined;
  iteration: number;
  signal: AbortSignal;
}

class FakeRuns implements ReinforceRunManager {
  builder: (call: BuilderCall) => Promise<RunOutcome> = async () => ({ reason: 'completed' });
  readonly calls: BuilderCall[] = [];
  readonly aborted: string[] = [];
  readonly forceStopped: string[] = [];
  readonly running = new Map<string, AbortController>();
  readonly states = new Map<string, SessionRuntimeState>();

  constructor(private readonly sessions: SessionStore) {}

  async runAndWait(sessionId: string, input: RunInput, opts?: { maxAgentTurns?: number; permissionMode?: PermissionMode }): Promise<RunOutcome> {
    const session = this.sessions.get(sessionId);
    if (!session) throw new Error('Session not found.');
    const controller = new AbortController();
    this.running.set(sessionId, controller);
    const call: BuilderCall = { sessionId, session, input, opts, iteration: session.origin?.kind === 'reinforce' ? session.origin.iteration : -1, signal: controller.signal };
    this.calls.push(call);
    try {
      return await this.builder(call);
    } finally {
      this.running.delete(sessionId);
    }
  }

  abort(sessionId: string): boolean {
    this.aborted.push(sessionId);
    const c = this.running.get(sessionId);
    c?.abort();
    return Boolean(c);
  }

  forceStop(sessionId: string): boolean {
    this.forceStopped.push(sessionId);
    return this.running.has(sessionId);
  }

  isRunning(sessionId: string): boolean {
    return this.running.has(sessionId);
  }

  getState(sessionId: string): SessionRuntimeState {
    return (
      this.states.get(sessionId) ?? {
        sessionId,
        running: this.running.has(sessionId),
        status: 'idle',
        statusDetail: null,
        pendingPermission: null,
        pendingQuestion: null,
        startedAt: null,
      }
    );
  }
}

class FakeOllama {
  judgeScores: number[] = [];
  readonly planRequests: OllamaChatRequest[] = [];
  readonly judgeRequests: OllamaChatRequest[] = [];
  reflections = 0;
  /** installed models (fallback builder selection, SPEC-PHASE3.md §13.1.2) */
  models: ModelInfo[] = [];

  client(): OllamaClient {
    return {
      baseUrl: 'http://fake',
      version: async () => '0.0.0',
      listModels: async () => this.models,
      getModel: async () => null,
      chatStream: async function* () {},
      chat: async (req: OllamaChatRequest) => this.reply(req),
    } as unknown as OllamaClient;
  }

  private reply(req: OllamaChatRequest) {
    const props = ((req.format as { properties?: Record<string, unknown> } | undefined)?.properties ?? {}) as Record<string, unknown>;
    let content: string;
    if ('plan' in props) {
      this.planRequests.push(req);
      content = JSON.stringify({ plan: `Plan for step ${this.planRequests.length}`, focus: 'the main flow', avoid: 'rewrites' });
    } else if ('scores' in props) {
      this.judgeRequests.push(req);
      const score = this.judgeScores.shift();
      if (score === undefined) throw new Error('unexpected judge call');
      content = JSON.stringify({ scores: { j: score }, summary: `Scored ${score}`, issues: score < 90 ? ['Still missing features'] : [] });
    } else if ('learnings' in props) {
      this.reflections++;
      const lessons = [
        'Verify the page in the browser after every change.',
        'Keep the status data in one JSON file so the tests can load it.',
        'Run the build before the judge looks at the output folder.',
      ];
      content = JSON.stringify({
        learnings: [lessons[(this.reflections - 1) % lessons.length]],
        general: [this.reflections === 1],
      });
    } else {
      throw new Error('unexpected model call');
    }
    return Promise.resolve({ content, thinking: '', toolCalls: [], doneReason: 'stop', promptEvalCount: 1, evalCount: 1, evalDurationNs: 1 });
  }
}

/** An audit without findings (the engine tests inject the audit; the audit itself has its own tests). */
function cleanAudit(input: AuditInput, patch: Partial<IterationAudit> = {}): IterationAudit {
  return {
    at: Date.now(),
    files: [],
    findings: [],
    penalty: 0,
    blocking: false,
    requirements: input.requirements.map((r) => ({ id: r.id, text: r.text, status: 'unknown', evidence: null })),
    reviewer: null,
    scoreBefore: null,
    ...patch,
  };
}

function finding(patch: Partial<AuditFinding> = {}): AuditFinding {
  return { kind: 'stub', severity: 'warn', file: 'app.txt', line: 1, message: 'Placeholder code was added.', evidence: 'TODO', grounded: true, ...patch };
}

function requirementsOf(goal: string, successCriteria: string, texts: string[], model: string | null = 'judge:latest'): RunRequirements {
  return { basis: requirementsBasis(goal, successCriteria), items: texts.map((text, i) => ({ id: `r${i + 1}`, text })), at: Date.now(), model };
}

// ───────────────────────────── harness ─────────────────────────────

let tmp: string;
let ws: string;
let dataDir: string;
let settings: GlobalSettings;
let sessions: SessionStore;
let store: ReinforceStore;
let runs: FakeRuns;
let ollama: FakeOllama;
let git: Git;
let events: ServerEvent[];
let stoppedProcessSessions: string[];
let engines: ReinforceEngine[];

beforeEach(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-rf-engine-'));
  ws = path.join(tmp, 'project');
  dataDir = path.join(tmp, 'data');
  fs.mkdirSync(ws);
  fs.mkdirSync(dataDir);
  const globalConfig = path.join(tmp, 'gitconfig');
  fs.writeFileSync(globalConfig, '');
  git = new Git({ env: { GIT_CONFIG_GLOBAL: globalConfig, GIT_CONFIG_NOSYSTEM: '1', GIT_CEILING_DIRECTORIES: tmp } });
  settings = defaultSettings();
  sessions = new SessionStore(dataDir, { debounceMs: 5 });
  sessions.load();
  store = new ReinforceStore(dataDir, { debounceMs: 5 });
  store.load();
  runs = new FakeRuns(sessions);
  ollama = new FakeOllama();
  events = [];
  stoppedProcessSessions = [];
  engines = [];
});

afterEach(async () => {
  for (const e of engines) {
    for (const id of e.activeRunIds()) e.forceStop(id);
    await e.shutdown();
  }
  await store.close();
  await sessions.close();
  fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
});

function makeEngine(
  targetStore: ReinforceStore = store,
  extra: Partial<ConstructorParameters<typeof ReinforceEngine>[0]> = {},
): ReinforceEngine {
  const engine = new ReinforceEngine({
    store: targetStore,
    sessions,
    runs,
    getOllama: () => ollama.client(),
    getSettings: () => settings,
    broadcast: (e) => events.push(e),
    dataDir,
    git,
    processes: {
      start: () => {
        throw new Error('no app in these tests');
      },
      get: () => undefined,
      waitFor: async () => 'exited',
      waitForQuiet: async () => 'exited',
      readOutput: () => '',
      stop: async () => undefined,
      stopAllForSession: async (sid: string) => {
        stoppedProcessSessions.push(sid);
      },
    },
    browser: null,
    vision: null,
    broadcastIntervalMs: 10,
    stopWaitMs: 3000,
    permissionPollMs: 10,
    // §20: deterministic fakes by default (no requirements, a clean audit)
    audit: async (input) => cleanAudit(input),
    deriveRequirements: async (input) => requirementsOf(input.goal, input.successCriteria, [], null),
    ...extra,
  });
  engines.push(engine);
  return engine;
}

function createRun(overrides: Record<string, unknown> = {}, targetStore: ReinforceStore = store): ReinforceRun {
  const config: ReinforceConfig = normalizeReinforceConfig(
    {
      goal: 'Build a small status page',
      workspace: ws,
      builderModel: 'builder:latest',
      judgeModel: 'judge:latest',
      checks: [{ id: 'j', kind: 'judge', label: 'Meets the goal', rubric: 'Does what the goal says' }],
      maxIterations: 5,
      targetScore: 90,
      ...overrides,
    },
    settings,
  );
  const now = Date.now();
  const run: ReinforceRun = {
    id: `${now.toString(16)}${Math.floor(Math.random() * 0xfff).toString(16)}`.padEnd(16, '0').slice(0, 16),
    title: 'Status page',
    createdAt: now,
    updatedAt: now,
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
  };
  targetStore.put({ run, engine: initialEngineState() });
  return run;
}

async function until<T>(fn: () => T | null | undefined | false, timeoutMs = 20_000, label = 'condition'): Promise<T> {
  const started = Date.now();
  for (;;) {
    const value = fn();
    if (value) return value;
    if (Date.now() - started > timeoutMs) throw new Error(`${label} not met in time`);
    await new Promise((r) => setTimeout(r, 10));
  }
}

async function finished(engine: ReinforceEngine, runId: string, targetStore: ReinforceStore = store): Promise<ReinforceRun> {
  await until(() => !engine.isActive(runId), 45_000, 'run to finish');
  return targetStore.get(runId)!.run;
}

function appText(): string | null {
  const file = path.join(ws, 'app.txt');
  return fs.existsSync(file) ? fs.readFileSync(file, 'utf8') : null;
}

function report(call: BuilderCall, text: string): void {
  const msg: AssistantMessage = {
    id: `m_${call.session.messages.length}_${Date.now()}`,
    createdAt: Date.now(),
    role: 'assistant',
    content: text,
    thinking: '',
    toolCalls: [],
    model: 'builder:latest',
    complete: true,
    thinkingMs: null,
    durationMs: 1,
    usage: null,
    error: null,
    aborted: false,
  };
  call.session.messages.push(msg);
}

/** Default builder: records the file content it starts from, writes v<iteration>, reports. */
function writingBuilder(startContents: Map<number, string | null>) {
  return async (call: BuilderCall): Promise<RunOutcome> => {
    startContents.set(call.iteration, appText());
    fs.writeFileSync(path.join(ws, 'app.txt'), `v${call.iteration}`);
    report(call, `Changed app.txt to v${call.iteration}. Nothing fails.`);
    return { reason: 'completed' };
  };
}

async function gitLog(): Promise<string[]> {
  const r = await git.run(ws, ['log', '--format=%s']);
  return r.stdout.trim().split('\n');
}

async function gitTags(): Promise<string> {
  return (await git.run(ws, ['tag', '--list'])).stdout;
}

function deferred<T = void>() {
  let resolve!: (v: T) => void;
  const promise = new Promise<T>((r) => {
    resolve = r;
  });
  return { promise, resolve };
}

// ───────────────────────────── tests ─────────────────────────────

describe('reinforce engine', () => {
  it('improves, keeps the best version and completes when the target is reached', async () => {
    const engine = makeEngine();
    const run = createRun();
    ollama.judgeScores = [40, 95];
    const starts = new Map<number, string | null>();
    runs.builder = writingBuilder(starts);

    const started = await engine.start(run.id);
    expect(started.status).toBe('running');
    const done = await finished(engine, run.id);

    expect(done.status).toBe('completed');
    expect(done.stopReason).toMatch(/Target reached: best score 95/);
    expect(done.branch).toBe(runBranchName(run.id));
    expect(done.iterations.map((it) => [it.index, it.phase, it.score?.total, it.kept])).toEqual([
      [0, 'done', 0, true],
      [1, 'done', 40, true],
      [2, 'done', 95, true],
    ]);
    expect(done.iterations[2].delta).toBe(55);
    expect(done.bestIteration).toBe(2);
    expect(done.bestScore).toBe(95);
    expect(done.iterations[1].plan).toContain('Plan for step 1');
    expect(done.iterations[1].builderReport).toContain('v1');
    expect(ollama.judgeRequests).toHaveLength(2); // the empty baseline needs no judge

    expect(await git.currentBranch(ws)).toBe(`reinforce/${shortRunId(run.id)}`);
    expect(await gitLog()).toEqual(['reinforce: #2 score 95', 'reinforce: #1 score 40', 'reinforce: baseline']);
    expect(appText()).toBe('v2');

    expect(runs.calls).toHaveLength(2);
    expect(runs.calls[0].opts).toEqual({ maxAgentTurns: 40, permissionMode: 'bypass' });
    expect(runs.calls[0].input.text).toContain('Plan for step 1');
    const child = sessions.get(done.iterations[1].sessionId!)!;
    expect(child.origin).toEqual({ kind: 'reinforce', runId: run.id, iteration: 1 });
    expect(child.mode).toBe('code');
    expect(child.settings).toMatchObject({ model: 'builder:latest', permissionMode: 'bypass' });
    expect(child.title).toBe('Reinforce · Status page · #1');
    expect(stoppedProcessSessions).toContain(child.id);

    expect(done.learnings).toHaveLength(2);
    expect(await readLessons(projectLearningsFile(ws))).toHaveLength(2);
    expect(await readLessons(globalLearningsFile(dataDir))).toHaveLength(1);
    expect(await git.isDirty(ws)).toBe(false); // .localclaude/ is excluded

    await until(() => events.some((e) => e.type === 'reinforce_updated' && e.run.id === run.id && e.run.status === 'completed'), 2000, 'final broadcast');
    expect(events.some((e) => e.type === 'session_updated' && e.summary.origin?.kind === 'reinforce' && e.summary.origin.runId === run.id)).toBe(true);
    await store.flush(run.id);
    const onDisk = JSON.parse(fs.readFileSync(path.join(dataDir, 'reinforce', `${run.id}.json`), 'utf8'));
    expect(onDisk.run.status).toBe('completed');
    expect(onDisk.engine.bestCommit).toBeTruthy();
  }, 90_000);

  it('resets a regression to the best checkpoint, keeps near misses and checks out the best version at the end', async () => {
    const engine = makeEngine();
    const run = createRun({ maxIterations: 3, targetScore: 100 });
    ollama.judgeScores = [60, 30, 59];
    const starts = new Map<number, string | null>();
    runs.builder = writingBuilder(starts);

    await engine.start(run.id);
    const done = await finished(engine, run.id);

    expect(done.status).toBe('completed');
    expect(done.stopReason).toMatch(/limit of 3 iterations/);
    expect(done.stopReason).toMatch(/best version \(iteration #1\) is checked out/);
    expect(done.iterations.slice(1).map((it) => [it.score?.total, it.delta, it.kept])).toEqual([
      [60, 60, true],
      [30, -30, false],
      [59, -1, true],
    ]);
    expect(starts.get(2)).toBe('v1');
    expect(starts.get(3)).toBe('v1'); // iteration 2 was reverted
    expect(appText()).toBe('v1');
    const tags = await gitTags();
    expect(tags).toContain(`reinforce/${shortRunId(run.id)}/iter-2`);
    expect(tags).toContain(`reinforce/${shortRunId(run.id)}/iter-3`);
    expect(store.get(run.id)!.engine.headCommit).toBe(store.get(run.id)!.engine.bestCommit);
  }, 90_000);

  it('tries a different approach once patience runs out, then stops', async () => {
    const engine = makeEngine();
    const run = createRun({ patience: 1, maxIterations: 10, targetScore: 100 });
    ollama.judgeScores = [50, 50, 50];
    runs.builder = writingBuilder(new Map());

    await engine.start(run.id);
    const done = await finished(engine, run.id);

    expect(done.status).toBe('completed');
    expect(done.stopReason).toMatch(/also after trying a different approach/);
    expect(done.iterations).toHaveLength(4);
    expect(runs.calls[1].input.text).not.toContain('different approach');
    expect(runs.calls[2].input.text).toContain('take a different approach');
    expect(ollama.planRequests[2].messages[1].content).toContain('DIFFERENT approach');
  }, 90_000);

  it('stop aborts the builder, marks the iteration interrupted, and a resume discards its leftovers', async () => {
    const engine = makeEngine();
    const run = createRun({ maxIterations: 2, targetScore: 100 });
    ollama.judgeScores = [70];
    const starts = new Map<number, string | null>();
    runs.builder = async (call) => {
      fs.writeFileSync(path.join(ws, 'app.txt'), 'partial');
      await new Promise<void>((resolve) => call.signal.addEventListener('abort', () => resolve(), { once: true }));
      return { reason: 'aborted' };
    };

    await engine.start(run.id);
    const child = await until(() => [...runs.running.keys()][0], 20_000, 'builder to start');
    const stopped = await engine.stop(run.id);

    expect(stopped.status).toBe('stopped');
    expect(stopped.stopReason).toBe(STOPPED_BY_USER);
    expect(runs.aborted).toContain(child);
    expect(stopped.iterations[1]).toMatchObject({ phase: 'done', kept: false, error: INTERRUPTED_BY_STOP });
    expect(engine.isActive(run.id)).toBe(false);
    expect(stoppedProcessSessions).toContain(child);

    runs.builder = writingBuilder(starts);
    await engine.start(run.id);
    const done = await finished(engine, run.id);
    expect(done.status).toBe('completed');
    expect(starts.get(2)).toBeNull(); // the partial work of #1 was put aside
    expect(done.iterations[1].commit).toBeTruthy();
    const tag = `reinforce/${shortRunId(run.id)}/iter-1`;
    expect(await gitTags()).toContain(tag);
    expect(await gitLog()).not.toContain('reinforce: #1 interrupted'); // reset away on the run branch …
    const tagged = await git.run(ws, ['show', '-s', '--format=%s', tag]);
    expect(tagged.stdout.trim()).toBe('reinforce: #1 interrupted'); // … but kept reachable through the tag
    expect((await git.run(ws, ['show', `${tag}:app.txt`])).stdout).toBe('partial');
  }, 90_000);

  it('force stop marks the run stopped instantly and ignores the detached loop', async () => {
    const engine = makeEngine();
    const run = createRun();
    const gate = deferred<RunOutcome>();
    runs.builder = () => gate.promise; // ignores abort: a hung builder

    await engine.start(run.id);
    const child = await until(() => [...runs.running.keys()][0], 20_000, 'builder to start');
    const result = engine.forceStop(run.id);

    expect(result.status).toBe('stopped');
    expect(result.stopReason).toBe(FORCE_STOPPED_BY_USER);
    expect(result.iterations[1]).toMatchObject({ phase: 'done', error: INTERRUPTED_BY_STOP });
    expect(runs.forceStopped).toContain(child);
    expect(engine.isActive(run.id)).toBe(false);
    expect(store.get(run.id)!.run).toBe(result);

    const eventsAtStop = events.length;
    ollama.judgeScores = [99];
    gate.resolve({ reason: 'completed' });
    expect(await engine.waitForIdle(run.id, 10_000)).toBe(true);
    await new Promise((r) => setTimeout(r, 50));
    expect(store.get(run.id)!.run).toBe(result);
    expect(result.status).toBe('stopped');
    expect(ollama.judgeRequests).toHaveLength(0);
    const later = events.slice(eventsAtStop).filter((e) => e.type === 'reinforce_updated');
    expect(later.every((e) => e.type === 'reinforce_updated' && e.run.status === 'stopped')).toBe(true);
  }, 60_000);

  it('pause finishes the current phase; resume continues with the next one', async () => {
    const engine = makeEngine();
    const run = createRun({ yolo: false, maxIterations: 1, targetScore: 90 });
    const gate = deferred();
    runs.builder = async (call) => {
      runs.states.set(call.sessionId, {
        sessionId: call.sessionId,
        running: true,
        status: 'waiting_permission',
        statusDetail: null,
        pendingPermission: {
          requestId: 'perm_1',
          sessionId: call.sessionId,
          toolCallId: 'c1',
          toolName: 'run_command',
          args: {},
          title: 'Run command',
          description: 'npm test',
          preview: null,
          alwaysAllowLabel: 'Always',
        },
        pendingQuestion: null,
        startedAt: Date.now(),
      });
      await gate.promise;
      runs.states.delete(call.sessionId);
      fs.writeFileSync(path.join(ws, 'app.txt'), 'v1');
      report(call, 'Done.');
      return { reason: 'completed' };
    };

    await engine.start(run.id);
    await until(() => store.get(run.id)!.run.phaseDetail === WAITING_FOR_APPROVAL, 20_000, 'approval detail');
    expect(runs.calls[0].opts?.permissionMode).toBe('acceptEdits');
    expect(sessions.get(runs.calls[0].sessionId)!.settings.permissionMode).toBe('acceptEdits');

    const pausing = engine.pause(run.id);
    expect(pausing.status).toBe('running');
    await until(() => /pausing after this phase/.test(store.get(run.id)!.run.phaseDetail ?? ''), 5000, 'pausing detail');
    gate.resolve();
    const paused = await finished(engine, run.id);
    expect(paused.status).toBe('paused');
    expect(paused.phase).toBe('paused');
    expect(paused.iterations[1].phase).toBe('evaluating');
    expect(ollama.judgeRequests).toHaveLength(0);

    ollama.judgeScores = [95];
    await engine.start(run.id);
    const done = await finished(engine, run.id);
    expect(done.status).toBe('completed');
    expect(done.iterations[1]).toMatchObject({ phase: 'done', kept: true });
    expect(done.iterations[1].score?.total).toBe(95);
    expect(runs.calls).toHaveLength(1);
    expect(appText()).toBe('v1');
  }, 90_000);

  it('after a restart the run is paused and resuming discards the interrupted iteration', async () => {
    const engine = makeEngine();
    const run = createRun({ maxIterations: 2, targetScore: 100 });
    const gate = deferred<RunOutcome>();
    runs.builder = async () => {
      fs.writeFileSync(path.join(ws, 'app.txt'), 'half-done');
      return gate.promise;
    };
    await engine.start(run.id);
    await until(() => runs.running.size > 0 && store.get(run.id)!.run.iterations[1]?.sessionId, 20_000, 'builder to start');
    await until(() => appText() === 'half-done', 5000, 'partial write');

    // Snapshot the files as they are "at the crash", then silence the old loop.
    await store.flushAll();
    const file = path.join(dataDir, 'reinforce', `${run.id}.json`);
    const crashed = fs.readFileSync(file, 'utf8');
    engine.forceStop(run.id);
    gate.resolve({ reason: 'aborted' });
    await engine.waitForIdle(run.id, 10_000);
    await store.close();
    fs.writeFileSync(file, crashed);
    fs.rmSync(`${file}.bak`, { force: true });

    const restartedStore = new ReinforceStore(dataDir, { debounceMs: 5 });
    const report = restartedStore.load();
    expect(report.recovered).toBe(1);
    const recovered = restartedStore.get(run.id)!.run;
    expect(recovered.status).toBe('paused');
    expect(recovered.phaseDetail).toBe(PAUSED_BY_RESTART_DETAIL);
    expect(recovered.iterations[1]).toMatchObject({ phase: 'done', kept: false, error: INTERRUPTED_BY_RESTART });

    store = restartedStore;
    const restarted = makeEngine(restartedStore);
    const starts = new Map<number, string | null>();
    runs.builder = writingBuilder(starts);
    ollama.judgeScores = [80];
    await restarted.start(run.id);
    const done = await finished(restarted, run.id, restartedStore);
    expect(done.status).toBe('completed');
    expect(starts.get(2)).toBeNull();
    expect(done.iterations[2].score?.total).toBe(80);
    expect(await gitTags()).toContain(`reinforce/${shortRunId(run.id)}/iter-1`);
  }, 90_000);

  it('fails with a clear reason after repeated builder errors and refuses to restore while running', async () => {
    const engine = makeEngine();
    // without autopilot (SPEC-PHASE3.md §13) repeated failures still end the run
    const run = createRun({ maxIterations: 10, autopilot: false });
    const gate = deferred();
    let calls = 0;
    runs.builder = async () => {
      calls++;
      if (calls === 1) await gate.promise;
      return { reason: 'error', error: 'model "builder:latest" not found' };
    };
    await engine.start(run.id);
    await until(() => runs.running.size > 0, 20_000, 'builder to start');
    await expect(engine.restore(run.id, 0)).rejects.toMatchObject({ status: 409 });
    gate.resolve();
    const done = await finished(engine, run.id);
    expect(done.status).toBe('failed');
    expect(done.stopReason).toMatch(/3 failed iterations in a row.*not found/);
    expect(done.iterations.slice(1).every((it) => it.kept === false && it.error?.includes('not found'))).toBe(true);

    const restored = await engine.restore(run.id, 0);
    expect(restored.phaseDetail).toMatch(/Restored the version of iteration #0/);
    await expect(engine.restore(run.id, 2)).rejects.toMatchObject({ status: 400 });
  }, 90_000);
});

describe('reinforce engine — managed environment and builders that finish', () => {
  it('ensures the environment at the start and before every evaluation, and stops it when the run ends', async () => {
    const env = new FakeEnvironment();
    env.failures = 1;
    const details: (string | null)[] = [];
    const engine = makeEngine(store, { environment: env, environmentRetryMs: [50] });
    const run = createRun({ maxIterations: 1, targetScore: 90 });
    run.config.environment = [{ ...DESK_SPEC }];
    env.onEnsure = () => details.push(store.get(run.id)!.run.phaseDetail);
    ollama.judgeScores = [95];
    runs.builder = writingBuilder(new Map());

    await engine.start(run.id);
    const done = await finished(engine, run.id);
    expect(done.status).toBe('completed');
    expect(env.log[0]).toBe('active:true');
    expect(env.log.filter((e) => e === 'ensure')).toHaveLength(4); // start (failed + retry), baseline, iteration #1
    expect(details[1]).toMatch(/^Waiting for the environment — Desk is failed \(port 8787 is already in use\)/);
    expect(env.log.slice(-2)).toEqual(['active:false', 'stop:all']);
  }, 90_000);

  it('pausing keeps the keep-running environment processes', async () => {
    const env = new FakeEnvironment();
    const engine = makeEngine(store, { environment: env });
    const run = createRun({ maxIterations: 2, targetScore: 100 });
    run.config.environment = [{ ...DESK_SPEC }];
    const gate = deferred();
    runs.builder = async (call) => {
      await gate.promise;
      fs.writeFileSync(path.join(ws, 'app.txt'), 'v1');
      report(call, 'Done.');
      return { reason: 'completed' };
    };
    ollama.judgeScores = [50];
    await engine.start(run.id);
    await until(() => runs.running.size > 0, 20_000, 'builder to start');
    engine.pause(run.id);
    gate.resolve();
    const paused = await finished(engine, run.id);
    expect(paused.status).toBe('paused');
    expect(env.log.slice(-2)).toEqual(['active:false', 'stop:paused']);
  }, 90_000);

  it('reminds a builder that changed nothing once, in the same session', async () => {
    const engine = makeEngine();
    const run = createRun({ maxIterations: 1, targetScore: 90 });
    ollama.judgeScores = [95];
    runs.builder = async (call) => {
      if (runs.calls.length === 1) {
        report(call, "I read the project. Now I'll build the status page:");
        return { reason: 'completed' };
      }
      fs.writeFileSync(path.join(ws, 'app.txt'), 'v1');
      report(call, 'Built app.txt.');
      return { reason: 'completed' };
    };

    await engine.start(run.id);
    const done = await finished(engine, run.id);
    expect(done.status).toBe('completed');
    expect(runs.calls).toHaveLength(2);
    expect(runs.calls[1].sessionId).toBe(runs.calls[0].sessionId);
    expect(runs.calls[1].input.text).toBe(
      'You have not changed any files yet. Stop exploring and make the changes of the plan now with write_file / edit_file, then verify the result. Finish with a short report of what you changed.',
    );
    expect(done.iterations[1].builderReport).toBe('Built app.txt.');
    expect(appText()).toBe('v1');
  }, 90_000);
});

describe('reinforce engine — autopilot (SPEC-PHASE3.md §13)', () => {
  const toolModel = (name: string, gb: number): ModelInfo => ({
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
  });

  function retryEvents(run: ReinforceRun): string[] {
    return (run.thread ?? []).flatMap((e) => (e.kind === 'event' && e.event === 'retry' ? [e.text] : []));
  }

  it('retries failed iterations with back-off, prefixes the next prompt with the failure and switches to a fallback builder', async () => {
    ollama.models = [toolModel('builder:latest', 12), toolModel('big-tool:latest', 15), toolModel('huge:latest', 30)];
    const engine = makeEngine(store, { retryBackoffMs: [100, 100] });
    const run = createRun({ maxIterations: 10, targetScore: 90 }); // autopilot follows YOLO (on)
    ollama.judgeScores = [95];
    runs.builder = async (call) => {
      if (runs.calls.length <= 2) {
        report(call, 'I could not even start.');
        return { reason: 'error', error: 'Model "builder:latest" was not found in Ollama. Pull it with `ollama pull builder:latest` or choose another model.' };
      }
      fs.writeFileSync(path.join(ws, 'app.txt'), 'v3');
      report(call, 'Built app.txt.');
      return { reason: 'completed' };
    };

    await engine.start(run.id);
    await until(() => retryEvents(store.get(run.id)!.run).length >= 1, 20_000, 'first retry');
    const during = store.get(run.id)!.run;
    expect(during.status).toBe('running');
    expect(during.autopilotState).toMatchObject({ retries: { iteration: 1 }, nextRetryReason: expect.stringContaining('was not found') });
    expect(retryEvents(during)[0]).toMatch(/^The iteration failed \(attempt 1\): The builder stopped with an error: Model "builder:latest" was not found.*retrying in 1 s \(attempt 2\)\.$/);

    const done = await finished(engine, run.id);
    expect(done.status).toBe('completed');
    expect(done.stopReason).toMatch(/Target reached: best score 95/);
    expect(done.iterations.map((it) => [it.index, it.kept, it.score?.total ?? null])).toEqual([
      [0, true, 0],
      [1, false, null],
      [2, false, null],
      [3, true, 95],
    ]);
    expect(runs.calls).toHaveLength(3);
    // attempt 3 starts with what went wrong (reason + the builder's last words)
    expect(runs.calls[2].input.text).toMatch(/^# Previous attempt failed/);
    expect(runs.calls[2].input.text).toContain('was not found');
    expect(runs.calls[2].input.text).toContain('I could not even start.');
    // two model-caused failures → the largest installed tool-capable model that fits 20 GB (huge does not) and isn't the failed one
    expect(done.autopilotState?.fallbackBuilderModel).toBe('big-tool:latest');
    expect(retryEvents(done)[1]).toContain('Switched the builder to the fallback model `big-tool:latest`');
    expect(sessions.get(runs.calls[1].sessionId)!.settings.model).toBe('builder:latest');
    expect(sessions.get(runs.calls[2].sessionId)!.settings.model).toBe('big-tool:latest');
    // the success cleared the retry bookkeeping
    expect(done.autopilotState).toMatchObject({ retries: {}, nextRetryAt: null, nextRetryReason: null });
    expect(retryEvents(done)).toHaveLength(2);
  }, 90_000);

  it('does not spend patience on failed iterations: only scored iterations count as "no improvement"', async () => {
    const engine = makeEngine(store, { retryBackoffMs: [100, 100] });
    const run = createRun({ maxIterations: 10, targetScore: 90, patience: 1 });
    ollama.judgeScores = [95];
    runs.builder = async (call) => {
      if (runs.calls.length <= 2) {
        report(call, 'Could not do it.');
        return { reason: 'error', error: 'the builder crashed' };
      }
      fs.writeFileSync(path.join(ws, 'app.txt'), 'v3');
      report(call, 'Built app.txt.');
      return { reason: 'completed' };
    };

    await engine.start(run.id);
    const done = await finished(engine, run.id);
    // two failed (unscored) iterations did not end the run as "No improvement … after trying a different approach"
    expect(done.status).toBe('completed');
    expect(done.stopReason).toMatch(/Target reached: best score 95/);
    expect(runs.calls).toHaveLength(3);
    expect(store.get(run.id)!.engine.noImprovement).toBe(0);
    expect(store.get(run.id)!.engine.differentApproach).toBe('none');
    expect(retryEvents(done)).toHaveLength(2);
  }, 90_000);

  it('retries a crashed loop instead of failing the run, and a pause during the wait pauses it', async () => {
    const engine = makeEngine(store, { retryBackoffMs: [400] });
    const run = createRun({ maxIterations: 3, targetScore: 90 });
    ollama.judgeScores = [95];
    const create = sessions.create.bind(sessions);
    let crashes = 0;
    sessions.create = ((...args: Parameters<typeof create>) => {
      if (crashes++ === 0) throw new Error('disk full');
      return create(...args);
    }) as typeof sessions.create;
    runs.builder = writingBuilder(new Map());

    await engine.start(run.id);
    await until(() => retryEvents(store.get(run.id)!.run).length >= 1, 20_000, 'retry after the crash');
    const during = store.get(run.id)!.run;
    expect(during.status).toBe('running');
    expect(during.phaseDetail).toMatch(/^Retrying the iteration in 1 s · attempt 2$/);
    expect(retryEvents(during)[0]).toContain('Could not create the builder session: disk full');
    expect(during.iterations.at(-1)).toMatchObject({ index: 1, phase: 'done', kept: false, error: expect.stringContaining('disk full') });

    engine.pause(run.id);
    const paused = await finished(engine, run.id);
    expect(paused.status).toBe('paused');
    expect(paused.autopilotState).toMatchObject({ retries: { iteration: 1 }, nextRetryAt: expect.any(Number) });

    await engine.start(run.id);
    const done = await finished(engine, run.id);
    expect(done.status).toBe('completed');
    expect(done.iterations.map((it) => it.index)).toEqual([0, 1, 2]);
    expect(runs.calls[0].input.text).toMatch(/^# Previous attempt failed/);
    expect(done.autopilotState).toMatchObject({ retries: {}, nextRetryAt: null });
  }, 90_000);
});

describe('reinforce engine — requirements and the builder audit (SPEC-PHASE3.md §20)', () => {
  function phaseEvents(run: ReinforceRun): string[] {
    return (run.thread ?? []).flatMap((e) => (e.kind === 'event' && e.event === 'phase' ? [e.text] : []));
  }

  function errorEvents(run: ReinforceRun): string[] {
    return (run.thread ?? []).flatMap((e) => (e.kind === 'event' && e.event === 'error' ? [e.text] : []));
  }

  function reviewed(input: AuditInput, statuses: ('met' | 'partial' | 'unmet' | 'unknown')[]): Partial<IterationAudit> {
    return {
      reviewer: { model: 'judge:latest', verdict: statuses.includes('unmet') ? 'issues' : 'correct', summary: 'Reviewed.', dropped: 0 },
      requirements: input.requirements.map((r, i) => ({ id: r.id, text: r.text, status: statuses[i] ?? 'unknown', evidence: null })),
    };
  }

  it('works out the requirements before the first planning and again after the goal changed', async () => {
    const derived: { goal: string; model: string }[] = [];
    const audits: AuditInput[] = [];
    const engine = makeEngine(store, {
      deriveRequirements: async (input) => {
        derived.push({ goal: input.goal, model: input.model });
        const texts = input.goal.includes('big') ? ['Shows a big header', 'Lists every service'] : ['Shows the status', 'Has a header'];
        return { ...requirementsOf(input.goal, input.successCriteria, texts), basis: 'whatever the deriver says' };
      },
      audit: async (input) => {
        audits.push(input);
        return cleanAudit(input);
      },
    });
    const run = createRun({ maxIterations: 3, targetScore: 100 });
    ollama.judgeScores = [50, 60, 70];
    runs.builder = async (call) => {
      fs.writeFileSync(path.join(ws, 'app.txt'), `v${call.iteration}`);
      report(call, 'Done.');
      if (call.iteration === 1) store.get(run.id)!.run.config.goal = 'Build a big status page'; // a hot change in the run chat
      return { reason: 'completed' };
    };

    await engine.start(run.id);
    const done = await finished(engine, run.id);
    expect(done.status).toBe('completed');
    // derived once for the first goal, once more after it changed — not for iteration #3
    expect(derived).toEqual([
      { goal: 'Build a small status page', model: 'judge:latest' },
      { goal: 'Build a big status page', model: 'judge:latest' },
    ]);
    expect(done.requirements).toMatchObject({
      basis: requirementsBasis('Build a big status page', done.config.successCriteria),
      items: [
        { id: 'r1', text: 'Shows a big header' },
        { id: 'r2', text: 'Lists every service' },
      ],
      model: 'judge:latest',
    });
    const phase = phaseEvents(done);
    expect(phase).toContain('Worked out 2 requirements from the goal: (1) Shows the status (2) Has a header');
    expect(phase).toContain('The goal changed — worked out 2 requirements again: (1) Shows a big header (2) Lists every service');
    // builders and planners see them; the audit rates them
    expect(runs.calls[0].input.text).toContain('# Requirements');
    expect(runs.calls[0].input.text).toContain('- ? Shows the status');
    expect(runs.calls[1].input.text).toContain('- ? Shows a big header');
    expect(ollama.planRequests[1].messages[1].content).toContain('Lists every service');
    expect(audits.map((x) => x.requirements.map((r) => r.text))).toEqual([
      ['Shows the status', 'Has a header'],
      ['Shows a big header', 'Lists every service'],
      ['Shows a big header', 'Lists every service'],
    ]);
  }, 90_000);

  it('audits every iteration from the commit it started from, with the run, checks and reviewer', async () => {
    const audits: { input: AuditInput; head: string; dirty: boolean }[] = [];
    const engine = makeEngine(store, {
      audit: async (input) => {
        audits.push({ input, head: await git.headSha(ws), dirty: await git.isDirty(ws) });
        return cleanAudit(input);
      },
    });
    const run = createRun({ maxIterations: 3, targetScore: 100 });
    ollama.judgeScores = [60, 30, 59];
    runs.builder = writingBuilder(new Map());

    await engine.start(run.id);
    const done = await finished(engine, run.id);
    expect(done.status).toBe('completed');
    const [it0, it1, it2] = done.iterations;
    expect(it2.kept).toBe(false); // #2 regressed → reverted to #1
    // #1 starts from the baseline, #2 from #1, #3 from #1 again (after the revert)
    expect(audits.map((x) => x.input.fromCommit)).toEqual([it0.commit, it1.commit, it1.commit]);
    // the engine had not committed yet: HEAD is that start commit and the builder's work is uncommitted
    expect(audits.map((x) => x.head)).toEqual([it0.commit, it1.commit, it1.commit]);
    expect(audits.every((x) => x.dirty)).toBe(true);
    const first = audits[0].input;
    expect(first).toMatchObject({
      workspace: ws,
      builderReport: 'Changed app.txt to v1. Nothing fails.',
      goal: 'Build a small status page',
      mode: 'goal',
      reviewer: { model: 'judge:latest', keepAlive: settings.keepAlive },
    });
    expect(first.checks.map((c) => c.id)).toEqual(['j']);
    expect(first.results).toMatchObject([{ checkId: 'j', score: 60 }]);
    expect(first.signal).toBeInstanceOf(AbortSignal);
    expect(done.iterations.slice(1).every((it) => it.audit && it.audit.penalty === 0 && it.audit.scoreBefore === it.score?.total)).toBe(true);
  }, 90_000);

  it('subtracts the penalty, lists the findings as issues, and an audit failure never fails the iteration', async () => {
    let calls = 0;
    const engine = makeEngine(store, {
      audit: async (input) => {
        calls++;
        if (calls === 2) throw new Error('reviewer exploded');
        return cleanAudit(input, {
          findings: [
            finding({ severity: 'info', kind: 'review', message: 'Could be faster.' }),
            finding({ severity: 'warn', message: 'Placeholder code was added.' }),
            finding({ severity: 'warn', kind: 'claim', file: null, line: null, message: 'The report says the tests pass, but no test ran.' }),
          ],
          penalty: 12,
          files: ['app.txt'],
        });
      },
    });
    const run = createRun({ maxIterations: 2, targetScore: 100 });
    ollama.judgeScores = [80, 90];
    runs.builder = writingBuilder(new Map());

    await engine.start(run.id);
    const done = await finished(engine, run.id);
    expect(done.status).toBe('completed');
    const it1 = done.iterations[1];
    expect(it1.score?.total).toBe(68);
    expect(it1.audit).toMatchObject({ penalty: 12, scoreBefore: 80, blocking: false, files: ['app.txt'] });
    expect(it1.score?.issues.slice(0, 2)).toEqual(['Audit: app.txt:1 — Placeholder code was added.', 'Audit: The report says the tests pass, but no test ran.']);
    expect(it1.score?.issues).toContain('Still missing features'); // the judge's own issues stay
    expect(it1.score?.issues.some((i) => i.includes('Could be faster'))).toBe(false); // info findings cost nothing
    expect(it1.delta).toBe(68);
    expect(it1.kept).toBe(true);
    // #2: the audit failed → scored without it, noted, the run goes on
    const it2 = done.iterations[2];
    expect(it2.audit ?? null).toBeNull();
    expect(it2.score?.total).toBe(90);
    expect(it2.error).toBeNull();
    expect(it2.kept).toBe(true);
    expect(errorEvents(done)).toContain("Iteration #2: the audit of the builder's work failed (reviewer exploded) — scored without it.");
    expect(done.bestScore).toBe(90);
    // the next builder sees the audit of the version it starts from
    expect(runs.calls[1].input.text).toContain('Audit of iteration #1 — fix these first');
    expect(runs.calls[1].input.text).toContain('Placeholder code was added.');
    expect(ollama.planRequests[1].messages[1].content).toContain('Audit of iteration #1 — fix these first');
  }, 90_000);

  it('a blocking audit is reverted to the best version even within the tolerance and never becomes the best', async () => {
    let calls = 0;
    const blockFinding = finding({ kind: 'test_removed', severity: 'block', file: 'test_app.py', line: null, message: 'The test file test_app.py was deleted.', evidence: null });
    const engine = makeEngine(store, {
      audit: async (input) => {
        calls++;
        return calls === 2 ? cleanAudit(input, { findings: [blockFinding], penalty: 15, blocking: true }) : cleanAudit(input);
      },
    });
    const run = createRun({ maxIterations: 3, targetScore: 100 });
    ollama.judgeScores = [60, 90, 65]; // #2 would be a new best (90 − 15 = 75 > 60)
    const starts = new Map<number, string | null>();
    runs.builder = writingBuilder(starts);

    await engine.start(run.id);
    const done = await finished(engine, run.id);
    expect(done.status).toBe('completed');
    expect(done.iterations.slice(1).map((it) => [it.score?.total, it.delta, it.kept])).toEqual([
      [60, 60, true],
      [75, 15, false],
      [65, 5, true],
    ]);
    expect(done.bestIteration).toBe(3);
    expect(starts.get(3)).toBe('v1'); // #2 was reverted to the best version (#1)
    expect(phaseEvents(done)).toContain('Iteration #2 was reverted: test_app.py — The test file test_app.py was deleted.');
    const tag = `reinforce/${shortRunId(run.id)}/iter-2`;
    expect((await git.run(ws, ['show', '-s', '--format=%s', tag])).stdout.trim()).toBe('reinforce: #2 attempt (score 75, blocked by the audit)');
    // the next planner and builder learn why
    expect(runs.calls[2].input.text).toContain('Iteration #2 was reverted because of these proven problems');
    expect(runs.calls[2].input.text).toContain('The test file test_app.py was deleted.');
    expect(ollama.planRequests[2].messages[1].content).toContain('Iteration #2 was reverted');
    expect(store.get(run.id)!.engine.noImprovement).toBe(0);
  }, 90_000);

  it('without keepBest a blocking audit is kept in place but never becomes the best', async () => {
    const engine = makeEngine(store, {
      audit: async (input) => cleanAudit(input, { findings: [finding({ kind: 'syntax', severity: 'block', message: 'app.txt does not parse.' })], penalty: 15, blocking: true }),
    });
    const run = createRun({ maxIterations: 1, targetScore: 50, keepBest: false });
    ollama.judgeScores = [90];
    runs.builder = writingBuilder(new Map());

    await engine.start(run.id);
    const done = await finished(engine, run.id);
    expect(done.status).toBe('completed');
    expect(done.stopReason).toMatch(/limit of 1 iteration/); // 75 ≥ 50, but a blocked iteration never becomes the best
    expect(done.iterations[1]).toMatchObject({ kept: true, delta: 75 });
    expect(done.bestIteration).toBe(0);
    expect(phaseEvents(done)).toContain('Iteration #1 was not kept as the new best: app.txt:1 — app.txt does not parse.');
    expect(appText()).toBe('v1');
  }, 90_000);

  it('the target only completes the run once the best version meets every requirement', async () => {
    let calls = 0;
    const engine = makeEngine(store, {
      deriveRequirements: async (input) => requirementsOf(input.goal, input.successCriteria, ['Shows the status', 'Has a header']),
      audit: async (input) => {
        calls++;
        return cleanAudit(input, reviewed(input, calls === 1 ? ['met', 'unmet'] : ['met', 'met']));
      },
    });
    const run = createRun({ maxIterations: 4, targetScore: 90 });
    ollama.judgeScores = [95, 95];
    runs.builder = writingBuilder(new Map());

    await engine.start(run.id);
    const done = await finished(engine, run.id);
    expect(done.status).toBe('completed');
    expect(done.stopReason).toMatch(/^Target reached: best score 95 ≥ 90 and no requirement is unmet\./);
    expect(done.iterations).toHaveLength(3); // #1 reached 95 with an unmet requirement → one more iteration
    expect(phaseEvents(done)).toContain('The score target is reached, but 1 requirement is still unmet — continuing: Has a header');
    // #2 meets more requirements at the same score → it becomes the best version
    expect(done.iterations[2]).toMatchObject({ kept: true, delta: 0 });
    expect(done.bestIteration).toBe(2);
    // the builder of #2 was told which requirement is missing
    expect(runs.calls[1].input.text).toContain('- ✗ Has a header');
    expect(runs.calls[1].input.text).toContain('- ✓ Shows the status');
    expect(ollama.planRequests[1].messages[1].content).toContain('- ✗ Has a header');
  }, 90_000);
});
