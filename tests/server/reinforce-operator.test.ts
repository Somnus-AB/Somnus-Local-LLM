import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import express from 'express';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { GlobalSettings, ReinforceRun, ServerEvent, Session, SessionRuntimeState } from '../../src/shared/protocol';
import type { EnvironmentProcessState, LiveFeedTestRequest, RewardRule } from '../../src/shared/reinforce';
import type { RunThreadEntry } from '../../src/shared/reinforceThread';
import type { RunInput, RunOutcome } from '../../src/server/agent/types';
import type { OllamaClient } from '../../src/server/ollama/types';
import { defaultSettings } from '../../src/server/config';
import { errorHandler } from '../../src/server/security';
import { SessionStore, normalizeOrigin } from '../../src/server/sessions/store';
import { getToolsForSession } from '../../src/server/tools/index';
import type { ToolContext, ToolDefinition } from '../../src/server/tools/types';
import type { CodeChangeReport, EnvironmentManager, EnvironmentManagerDeps, RebuildOptions, RebuildReport } from '../../src/server/reinforce/environment';
import { detectEnvironment } from '../../src/server/reinforce/coordinator';
import { Git } from '../../src/server/reinforce/git';
import { createReinforceRouter } from '../../src/server/reinforce/router';
import { ReinforceService } from '../../src/server/reinforce/service';

// ───────────────────────────── fakes ─────────────────────────────

type LiveFactory = ConstructorParameters<typeof ReinforceService>[1];

class FakeOllama {
  /** null = the model is unknown to Ollama */
  tools: boolean | null = true;
  readonly replies: unknown[] = [];
  readonly chats: string[] = [];

  client(): OllamaClient {
    return {
      baseUrl: 'http://fake',
      version: async () => '0.0.0',
      listModels: async () => [],
      getModel: async (name: string) =>
        this.tools === null ? null : { name, capabilities: { completion: true, tools: this.tools, thinking: false, vision: false } },
      chatStream: async function* () {},
      chat: async (req: { messages: { content: string }[] }) => {
        this.chats.push(req.messages.map((m) => m.content).join('\n'));
        const value = this.replies.shift();
        if (value === undefined) throw new Error('offline');
        return { content: JSON.stringify(value), thinking: '', toolCalls: [], doneReason: 'stop', promptEvalCount: 1, evalCount: 1, evalDurationNs: 1 };
      },
    } as unknown as OllamaClient;
  }
}

/** RunManager fake: a started run adds its user message shortly after and waits until finished or aborted. */
class FakeRuns {
  readonly calls: { sessionId: string; input: RunInput }[] = [];
  private readonly pending = new Map<string, (o: RunOutcome) => void>();
  failNextStart: Error | null = null;

  constructor(private readonly sessions: () => SessionStore) {}

  start(sessionId: string, input: RunInput): Promise<RunOutcome> {
    this.calls.push({ sessionId, input });
    if (this.failNextStart) {
      const err = this.failNextStart;
      this.failNextStart = null;
      throw err;
    }
    if (this.pending.has(sessionId)) throw new Error('A response is already in progress for this session.');
    const n = this.calls.length;
    return new Promise<RunOutcome>((resolve) => {
      const timer = setTimeout(() => {
        this.sessions().get(sessionId)?.messages.push({ id: `m_user_${n}`, createdAt: Date.now(), role: 'user', content: input.text } as never);
      }, 15);
      this.pending.set(sessionId, (o) => {
        clearTimeout(timer);
        this.pending.delete(sessionId);
        resolve(o);
      });
    });
  }
  finish(sessionId: string, outcome: RunOutcome): void {
    this.pending.get(sessionId)?.(outcome);
  }
  async runAndWait(): Promise<RunOutcome> {
    return { reason: 'completed' };
  }
  abort(sessionId: string): boolean {
    const p = this.pending.get(sessionId);
    if (!p) return false;
    p({ reason: 'aborted' });
    return true;
  }
  forceStop(sessionId: string): boolean {
    return this.abort(sessionId);
  }
  isRunning(sessionId: string): boolean {
    return this.pending.has(sessionId);
  }
  getState(sessionId: string): SessionRuntimeState {
    return { sessionId, running: this.isRunning(sessionId), status: 'idle', statusDetail: null, pendingPermission: null, pendingQuestion: null, startedAt: null };
  }
}

class FakeEnvironment implements EnvironmentManager {
  readonly calls: unknown[][] = [];
  deps!: EnvironmentManagerDeps;
  states: EnvironmentProcessState[] = [];

  async ensure(run: ReinforceRun) {
    this.calls.push(['ensure', run.id]);
    return this.states;
  }
  async start(run: ReinforceRun, processId?: string) {
    this.calls.push(['start', run.id, processId ?? null, this.deps.sessionIdFor(run)]);
  }
  async stop(runId: string, opts?: { includeKeepRunning?: boolean; processId?: string }) {
    this.calls.push(['stop', runId, opts ?? null]);
  }
  async restart(run: ReinforceRun, processId?: string) {
    this.calls.push(['restart', run.id, processId ?? null]);
  }
  status() {
    return this.states;
  }
  logs(runId: string, processId: string, tailLines: number) {
    this.calls.push(['logs', runId, processId, tailLines]);
    return 'desk listening on 8787\nGET /api/state 200\n';
  }
  setActive() {}
  async shutdown() {
    this.calls.push(['shutdown']);
  }
  changed: string[] = [];
  async codeChangedSince(run: ReinforceRun, spec: { id: string }): Promise<CodeChangeReport> {
    this.calls.push(['codeChangedSince', run.id, spec.id]);
    return { files: this.changed, count: this.changed.length, since: this.changed.length ? 1 : null, method: this.changed.length ? 'git' : 'none' };
  }
  async rebuildIfChanged(run: ReinforceRun, opts: RebuildOptions): Promise<RebuildReport[]> {
    this.calls.push(['rebuild', run.id, opts.processId ?? null, opts.reason]);
    const specs = (run.config.environment ?? []).filter((s) => !opts.processId || s.id === opts.processId);
    return specs.map((s) => ({
      processId: s.id,
      name: s.name,
      action: this.changed.length ? 'rebuilt' : 'unchanged',
      changedFiles: this.changed,
      changedCount: this.changed.length,
      built: this.changed.length ? Boolean(s.buildCommand) : null,
      error: null,
      outputTail: '',
    }));
  }
}

function fakeLive() {
  return (d: Parameters<LiveFactory>[0]) => {
    const update = (runId: string, patch: Partial<ReinforceRun>) => {
      const run = d.getRun(runId)!;
      Object.assign(run, patch);
      d.saveRun(run);
    };
    return {
      start: async (id: string) => update(id, { status: 'running', phase: 'live' }),
      pause: async (id: string) => update(id, { status: 'paused', phase: 'paused' }),
      resume: async (id: string) => update(id, { status: 'running', phase: 'live' }),
      stop: async (id: string) => update(id, { status: 'stopped', phase: 'done' }),
      learnNow: async () => undefined,
      promote: async () => undefined,
      rollback: async () => undefined,
      approveReward: async () => undefined,
      updateRules: async (id: string, rules: RewardRule[]) => {
        const run = d.getRun(id)!;
        run.config = { ...run.config, live: { ...run.config.live!, rewardRules: rules } };
        d.saveRun(run);
      },
      steps: async (_id: string, offset: number, limit: number) => ({ offset, limit, total: 0, steps: [] }),
      testFeed: async (_req: LiveFeedTestRequest) => ({ ok: true, observations: [], error: null, elapsedMs: 1 }),
      recover: (run: ReinforceRun) => run,
      shutdown: async () => undefined,
      rewardSource: async () => ({ files: [] }),
      isActive: (id: string) => d.getRun(id)?.status === 'running',
    } as unknown as ReturnType<LiveFactory>;
  };
}

// ───────────────────────────── harness ─────────────────────────────

let tmp: string;
let ws: string;
let dataDir: string;
let settings: GlobalSettings;
let sessions: SessionStore;
let events: ServerEvent[];
let ollama: FakeOllama;
let runs: FakeRuns;
let env: FakeEnvironment;
let deleted: string[];
let service: ReinforceService | null;
let server: http.Server | null;
let base: string;

beforeEach(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-rf-operator-'));
  ws = path.join(tmp, 'project');
  dataDir = path.join(tmp, 'data');
  fs.mkdirSync(ws);
  fs.mkdirSync(dataDir);
  settings = { ...defaultSettings(), defaultCodeModel: 'coder:latest' };
  sessions = new SessionStore(dataDir, { debounceMs: 5 });
  sessions.load();
  events = [];
  ollama = new FakeOllama();
  runs = new FakeRuns(() => sessions);
  env = new FakeEnvironment();
  deleted = [];
  service = null;
  server = null;
});

afterEach(async () => {
  if (server) await new Promise<void>((resolve) => server!.close(() => resolve()));
  if (service) await service.shutdown();
  await sessions.close();
  fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
});

async function startApp(): Promise<void> {
  const globalConfig = path.join(tmp, 'gitconfig');
  fs.writeFileSync(globalConfig, '');
  service = new ReinforceService(
    {
      dataDir,
      sessions,
      runs,
      getOllama: () => ollama.client(),
      getSettings: () => settings,
      broadcast: (e) => events.push(e),
      deleteSession: async (id) => {
        deleted.push(id);
        return sessions.delete(id);
      },
      git: new Git({ env: { GIT_CONFIG_GLOBAL: globalConfig, GIT_CONFIG_NOSYSTEM: '1', GIT_CEILING_DIRECTORIES: tmp } }),
      processes: {
        start: () => {
          throw new Error('unused');
        },
        get: () => undefined,
        waitFor: async () => 'exited',
        waitForQuiet: async () => 'exited',
        readOutput: () => '',
        stop: async () => undefined,
        stopAllForSession: async () => undefined,
      },
      browser: null,
      vision: null,
      guardCommand: async () => null,
      broadcastIntervalMs: 5,
      saveDebounceMs: 5,
      operatorPollMs: 5,
      createEnvironmentManager: (d) => {
        env.deps = d;
        return env;
      },
    },
    fakeLive(),
  );
  service.load();
  await service.toolsReady;
  const app = express();
  app.use('/api', express.json(), createReinforceRouter(service), (_req: express.Request, res: express.Response) => {
    res.status(404).json({ error: 'Not found' });
  });
  app.use(errorHandler);
  server = http.createServer(app);
  await new Promise<void>((resolve) => server!.listen(0, '127.0.0.1', resolve));
  base = `http://127.0.0.1:${(server!.address() as { port: number }).port}/api`;
}

async function api<T = unknown>(method: string, url: string, body?: unknown): Promise<{ status: number; body: T }> {
  const res = await fetch(`${base}${url}`, {
    method,
    headers: body === undefined ? {} : { 'content-type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const text = await res.text();
  return { status: res.status, body: (text ? JSON.parse(text) : null) as T };
}

async function until(fn: () => boolean, timeoutMs = 5000, label = 'condition'): Promise<void> {
  const started = Date.now();
  while (!fn()) {
    if (Date.now() - started > timeoutMs) throw new Error(`${label} not met in time`);
    await new Promise((r) => setTimeout(r, 5));
  }
}

const goalConfig = () => ({ goal: 'Build a status page', workspace: ws, checks: [{ id: 'j', kind: 'judge', label: 'Meets the goal' }] });

const liveConfig = () => ({
  kind: 'live',
  workspace: ws,
  live: {
    objective: 'Learn to trade the paper desk',
    feed: { kind: 'http', url: 'http://127.0.0.1:8787/api/state' },
    intervalSeconds: 5,
    rewardRules: [
      { sign: '+', description: 'the trade made money' },
      { sign: '-', description: 'the trade lost money' },
    ],
  },
});

async function createRun(config: unknown = goalConfig()): Promise<ReinforceRun> {
  const res = await api<ReinforceRun>('POST', '/reinforce', { config });
  expect(res.status).toBe(200);
  return res.body;
}

function operatorTurns(run: ReinforceRun): Extract<RunThreadEntry, { kind: 'operator_turn' }>[] {
  return (run.thread ?? []).filter((e): e is Extract<RunThreadEntry, { kind: 'operator_turn' }> => e.kind === 'operator_turn');
}

function toolContext(sessionId: string): ToolContext {
  return {
    sessionId,
    workspace: ws,
    signal: new AbortController().signal,
    settings,
    onOutput: () => undefined,
    askUser: async () => '',
    setTodos: () => undefined,
    maxOutputChars: 40_000,
  };
}

function toolOf(session: Session, name: string): ToolDefinition {
  const tool = getToolsForSession(session, settings).find((t) => t.name === name);
  if (!tool) throw new Error(`${name} is not offered`);
  return tool;
}

// ───────────────────────────── tests ─────────────────────────────

describe('run operator tools', () => {
  it('offers the run_* tools only to operator sessions of the service runs', async () => {
    await startApp();
    const run = await createRun();
    const plain = sessions.create({ mode: 'code', workspace: ws }, settings);
    const names = (s: Session) => getToolsForSession(s, settings).map((t) => t.name);
    expect(names(plain)).not.toContain('run_status');
    expect(names(plain)).toContain('read_file');

    const operator = service!.operator.ensureSession(service!.get(run.id));
    expect(operator.origin).toEqual({ kind: 'reinforce_operator', runId: run.id });
    expect(operator.settings).toMatchObject({ model: 'coder:latest', permissionMode: 'bypass' });
    expect(service!.get(run.id).operatorSessionId).toBe(operator.id);
    expect(service!.operator.ensureSession(service!.get(run.id)).id).toBe(operator.id);
    const all = names(operator);
    expect(all).toEqual(expect.arrayContaining(['read_file', 'run_command', 'run_status', 'run_control', 'run_config', 'run_environment']));
    expect(new Set(all).size).toBe(all.length);
    const tools = getToolsForSession(operator, settings);
    expect(tools.find((t) => t.name === 'run_status')!.permission).toBe('read');
    expect(tools.find((t) => t.name === 'run_control')!.permission).toBe('execute');
    expect(tools.find((t) => t.name === 'run_environment')!.permissionTarget!({ action: 'logs' }, { sessionId: operator.id, workspace: ws }).cls).toBe('read');
    expect(tools.find((t) => t.name === 'run_environment')!.permissionTarget!({ action: 'restart' }, { sessionId: operator.id, workspace: ws }).cls).toBe('execute');

    // plan mode: read-only run tools only
    const planNames = names({ ...operator, settings: { ...operator.settings, permissionMode: 'plan' } });
    expect(planNames).toContain('run_status');
    expect(planNames).not.toContain('run_control');
    expect(planNames).not.toContain('run_config');

    // hidden like other child sessions; the origin survives a reload
    expect(sessions.list({ includeChildren: false }).map((s) => s.id)).not.toContain(operator.id);
    expect(normalizeOrigin({ kind: 'reinforce_operator', runId: run.id })).toEqual({ kind: 'reinforce_operator', runId: run.id });
    expect(normalizeOrigin({ kind: 'reinforce_operator' })).toBeNull();

    // a session whose run belongs to no service gets no run tools; after shutdown the provider is gone
    const stranger = { ...operator, origin: { kind: 'reinforce_operator' as const, runId: 'ffffffffffffffff' } };
    expect(names(stranger)).not.toContain('run_status');
    await service!.shutdown();
    expect(names(operator)).not.toContain('run_status');
  });

  it('answers chat messages with operator turns: running → done, queued, aborted, error', async () => {
    await startApp();
    const run = await createRun();
    const sent = await api<ReinforceRun>('POST', `/reinforce/${run.id}/messages`, { text: 'Restart the desk and check it works' });
    expect(sent.status).toBe(200);
    const [user, turn] = sent.body.thread!.slice(-2);
    expect(user).toMatchObject({ kind: 'user', text: 'Restart the desk and check it works' });
    expect(turn).toMatchObject({ kind: 'operator_turn', status: 'running', userMessageId: '' });
    expect(sent.body.pendingInstructions!.map((p) => p.id)).toEqual([user.id]);
    const sessionId = sent.body.operatorSessionId!;
    expect(turn).toMatchObject({ sessionId });
    expect(runs.calls).toHaveLength(1);
    const prompt = runs.calls[0].input.text;
    expect(prompt).toContain('# You operate a Reinforce run');
    expect(prompt).toContain('never kill processes by name'.replace('never', 'Never'));
    expect(prompt).toContain('# Run brief');
    expect(prompt).toContain('## Environment processes');
    expect(prompt).toMatch(/# The user's message\nRestart the desk and check it works$/);
    await until(() => operatorTurns(service!.get(run.id))[0].userMessageId === 'm_user_1', 5000, 'user message id');

    // a second message waits for the running turn
    const second = await api<ReinforceRun>('POST', `/reinforce/${run.id}/messages`, { text: 'Then show me the logs' });
    expect(operatorTurns(second.body)).toHaveLength(1);
    expect(runs.calls).toHaveLength(1);

    runs.finish(sessionId, { reason: 'completed' });
    await until(() => operatorTurns(service!.get(run.id)).length === 2, 5000, 'queued turn');
    expect(operatorTurns(service!.get(run.id))[0].status).toBe('done');
    expect(runs.calls[1].input.text).toMatch(/Then show me the logs$/);
    await until(() => events.some((e) => e.type === 'reinforce_updated' && operatorTurns(e.run)[0]?.status === 'done'), 3000, 'broadcast');

    // STOP aborts the turn, never the run
    const stopped = await api<ReinforceRun>('POST', `/reinforce/${run.id}/operator/stop`);
    expect(stopped.status).toBe(200);
    await service!.operatorIdle(run.id);
    let current = service!.get(run.id);
    expect(operatorTurns(current)[1].status).toBe('aborted');
    expect(current.status).toBe('draft');
    expect((await api('POST', `/reinforce/${run.id}/operator/stop`)).status).toBe(200); // nothing running: no-op

    // the session run ends with an error
    await api('POST', `/reinforce/${run.id}/messages`, { text: 'Try again' });
    runs.finish(sessionId, { reason: 'error', error: 'model crashed' });
    await service!.operatorIdle(run.id);
    current = service!.get(run.id);
    expect(operatorTurns(current)[2].status).toBe('error');
    expect(current.thread!.at(-1)).toMatchObject({ kind: 'event', event: 'error', text: expect.stringContaining('model crashed') });

    // the run manager refuses to start
    runs.failNextStart = new Error('Choose a model first');
    await api('POST', `/reinforce/${run.id}/messages`, { text: 'Once more' });
    await service!.operatorIdle(run.id);
    current = service!.get(run.id);
    expect(operatorTurns(current)[3].status).toBe('error');
    expect(current.thread!.at(-1)).toMatchObject({ kind: 'event', event: 'error', text: expect.stringContaining('Choose a model first') });

    // a turn interrupted by shutdown is aborted and stays so after a restart; the session id is kept
    await api('POST', `/reinforce/${run.id}/messages`, { text: 'Last one' });
    await service!.shutdown();
    service = null;
    expect(operatorTurns(JSON.parse(fs.readFileSync(path.join(dataDir, 'reinforce', `${run.id}.json`), 'utf8')).run).at(-1)!.status).toBe('aborted');
    await startApp();
    current = service!.get(run.id);
    expect(operatorTurns(current).at(-1)!.status).toBe('aborted');
    expect(current.operatorSessionId).toBe(sessionId);
  });

  it('falls back to the JSON coordinator when the model has no native tool support', async () => {
    await startApp();
    const run = await createRun();
    ollama.tools = false;
    ollama.replies.push({ reply: 'The run has not started yet.', configPatch: {}, instruction: '', needsConfirmation: false, learnNow: false });
    const sent = await api<ReinforceRun>('POST', `/reinforce/${run.id}/messages`, { text: 'What is the status?' });
    expect(sent.body.thread!.slice(-2).map((e) => e.kind)).toEqual(['user', 'coordinator']);
    await service!.coordinatorIdle(run.id);
    const reply = service!.get(run.id).thread!.at(-1)!;
    expect(reply).toMatchObject({ kind: 'coordinator' });
    expect('text' in reply && reply.text).toContain('The run has not started yet.');
    expect('text' in reply && reply.text).toContain('has no native tool support');
    expect(runs.calls).toHaveLength(0);
    expect(operatorTurns(service!.get(run.id))).toHaveLength(0);

    // a model Ollama doesn't know: also answered without tools
    ollama.tools = null;
    ollama.replies.push({ reply: 'Noted.', configPatch: {}, instruction: '', needsConfirmation: false, learnNow: false });
    await api('POST', `/reinforce/${run.id}/messages`, { text: 'ok' });
    await service!.coordinatorIdle(run.id);
    const second = service!.get(run.id).thread!.at(-1)!;
    expect('text' in second && second.text).toMatch(/couldn't find `coder:latest`/);
  });

  it('run_config validates like the settings PATCH for the run state', async () => {
    await startApp();
    const draft = await createRun({ ...goalConfig(), yolo: false });
    const draftOperator = service!.operator.ensureSession(service!.get(draft.id));
    expect(draftOperator.settings.permissionMode).toBe('default');
    const config = toolOf(draftOperator, 'run_config');
    const ctx = toolContext(draftOperator.id);

    const applied = await config.execute({ patch: { maxIterations: 12 } }, ctx);
    expect(applied.isError).toBe(false);
    expect(applied.content).toContain('Max iterations: 8 → 12');
    expect(service!.get(draft.id).config.maxIterations).toBe(12);
    expect(service!.get(draft.id).thread!.at(-1)).toMatchObject({ kind: 'event', event: 'config_changed' });

    const yolo = await config.execute({ patch: { yolo: true } }, ctx);
    expect(yolo.isError).toBe(true);
    expect(yolo.content).toContain('only the user');
    expect(service!.get(draft.id).config.yolo).toBe(false);

    const invalid = await config.execute({ patch: { maxIterations: 'lots' } }, ctx);
    expect(invalid.isError).toBe(true);
    expect(invalid.content).toMatch(/maxIterations/);
    expect((await config.execute({ patch: 'nope' }, ctx)).isError).toBe(true);

    // an active LIVE run: hot fields only
    const live = await createRun(liveConfig());
    expect((await api('POST', `/reinforce/${live.id}/start`)).status).toBe(200);
    const liveOperator = service!.operator.ensureSession(service!.get(live.id));
    const liveCtx = toolContext(liveOperator.id);
    const liveConfigTool = toolOf(liveOperator, 'run_config');
    const refused = await liveConfigTool.execute({ patch: { live: { runtime: 'node' } } }, liveCtx);
    expect(refused.isError).toBe(true);
    expect(refused.content).toContain('live.runtime');
    const actionMode = await liveConfigTool.execute({ patch: { live: { actionMode: 'live' } } }, liveCtx);
    expect(actionMode.isError).toBe(true);
    expect(service!.get(live.id).config.live!.actionMode).toBe('shadow');
    const hot = await liveConfigTool.execute({ patch: { live: { intervalSeconds: 10, runtime: 'node' } } }, liveCtx);
    expect(hot.isError).toBe(false);
    expect(hot.content).toContain('Interval (seconds): 5 → 10');
    expect(hot.content).toContain('**Refused**');
    expect(service!.get(live.id).config.live).toMatchObject({ intervalSeconds: 10, runtime: 'python' });

    // run_control acts on the operator's own run
    const control = toolOf(liveOperator, 'run_control');
    const paused = await control.execute({ action: 'pause' }, liveCtx);
    expect(paused.content).toContain('Paused the run');
    expect(service!.get(live.id).status).toBe('paused');
    expect((await control.execute({ action: 'promote' }, liveCtx)).isError).toBe(true);
    expect((await control.execute({ action: 'explode' }, liveCtx)).isError).toBe(true);
    const status = await toolOf(liveOperator, 'run_status').execute({}, liveCtx);
    expect(status.content).toContain('status **paused**');
    expect(status.content).toContain('## Live');
  });

  it('run_environment defines, starts, stops, restarts and reads the managed processes (tools + REST)', async () => {
    await startApp();
    const run = await createRun();
    const operator = service!.operator.ensureSession(service!.get(run.id));
    const tool = toolOf(operator, 'run_environment');
    const ctx = toolContext(operator.id);

    expect((await tool.execute({ action: 'status' }, ctx)).content).toContain('No environment processes');
    expect((await tool.execute({ action: 'start' }, ctx)).content).toMatch(/no environment processes/i);

    const bad = async (processes: unknown, pattern: RegExp) => {
      const result = await tool.execute({ action: 'define', processes }, ctx);
      expect(result.isError).toBe(true);
      expect(result.content).toMatch(pattern);
    };
    await bad([{ id: 'desk', name: 'desk', command: 'npm start', readyUrl: 'http://example.com/' }], /on this machine/);
    await bad([{ id: 'desk', name: 'desk', command: 'npm start', cwd: '../elsewhere' }], /inside the project folder/);
    await bad([{ id: 'desk', name: 'desk', command: 'npm start', readyTimeoutSeconds: 3 }], /between 5 and 600/);
    await bad([{ id: 'desk', name: 'desk', command: '' }], /command is required/);
    await bad([{ id: 'desk', name: '', command: 'npm start' }], /name is required/);
    await bad(
      [
        { id: 'desk', name: 'desk', command: 'npm start' },
        { id: 'desk', name: 'desk 2', command: 'npm run worker' },
      ],
      /used twice/,
    );

    fs.mkdirSync(path.join(ws, 'server'));
    const defined = await tool.execute(
      { action: 'define', processes: [{ id: 'desk', name: 'desk', command: 'npm start', cwd: path.join(ws, 'server'), readyUrl: 'http://127.0.0.1:8787/' }] },
      ctx,
    );
    expect(defined.isError).toBe(false);
    expect(defined.content).toContain('Defined 1 environment process');
    expect(service!.get(run.id).config.environment).toEqual([
      {
        id: 'desk',
        name: 'desk',
        command: 'npm start',
        cwd: 'server',
        readyUrl: 'http://127.0.0.1:8787/',
        readyPattern: null,
        readyTimeoutSeconds: 60,
        restartOnExit: true,
        keepRunningWhenPaused: true,
        buildCommand: null,
        hotReload: false,
      },
    ]);

    expect((await tool.execute({ action: 'start', process_id: 'desk' }, ctx)).isError).toBe(false);
    expect(env.calls.at(-1)).toEqual(['start', run.id, 'desk', operator.id]);
    await tool.execute({ action: 'stop', process_id: 'desk' }, ctx);
    expect(env.calls.at(-1)).toEqual(['stop', run.id, { includeKeepRunning: true, processId: 'desk' }]);
    await tool.execute({ action: 'restart' }, ctx);
    expect(env.calls.at(-1)).toEqual(['restart', run.id, null]);
    expect((await tool.execute({ action: 'restart', process_id: 'nope' }, ctx)).isError).toBe(true);
    const logs = await tool.execute({ action: 'logs', process_id: 'desk', tail_lines: 5 }, ctx);
    expect(logs.content).toContain('desk listening on 8787');
    expect(env.calls.at(-1)).toEqual(['logs', run.id, 'desk', 5]);
    expect((await tool.execute({ action: 'logs' }, ctx)).isError).toBe(true);

    // REST
    const restarted = await api<ReinforceRun>('POST', `/reinforce/${run.id}/environment/restart`, { processId: 'desk' });
    expect(restarted.status).toBe(200);
    expect(env.calls.at(-1)).toEqual(['restart', run.id, 'desk']);
    expect((await api('POST', `/reinforce/${run.id}/environment/stop`, {})).status).toBe(200);
    expect(env.calls.at(-1)).toEqual(['stop', run.id, { includeKeepRunning: true }]);
    expect((await api('POST', `/reinforce/${run.id}/environment/start`, { processId: 'ghost' })).status).toBe(404);
    expect((await api('POST', `/reinforce/${run.id}/environment/explode`, {})).status).toBe(404);
    const restLogs = await api<{ output: string }>('GET', `/reinforce/${run.id}/environment/logs?processId=desk&tail=7`);
    expect(restLogs).toMatchObject({ status: 200, body: { output: expect.stringContaining('GET /api/state 200') } });
    expect(env.calls.at(-1)).toEqual(['logs', run.id, 'desk', 7]);
    expect((await api('GET', `/reinforce/${run.id}/environment/logs`)).status).toBe(400);

    // manager → run: states stored, thread events, broadcast
    const state: EnvironmentProcessState = {
      id: 'desk',
      processId: 'p7',
      pid: 4242,
      status: 'crashed',
      restarts: 1,
      lastStartedAt: Date.now(),
      lastExitCode: 1,
      error: 'exited with code 1',
      external: false,
    };
    env.deps.onChange(run.id, [state], { processId: 'desk', kind: 'crashed', text: 'desk crashed (exit code 1) — restarting in 2 s' });
    expect(service!.get(run.id).environment).toEqual([state]);
    expect(service!.get(run.id).thread!.at(-1)).toMatchObject({ kind: 'event', event: 'error', text: expect.stringContaining('desk crashed') });
    env.states = [{ ...state, status: 'ready', error: null }];
    expect((await tool.execute({ action: 'status' }, ctx)).content).toContain('ready · pid 4242');

    // create / PATCH validate the environment too
    expect((await api('POST', '/reinforce', { config: { ...goalConfig(), environment: [{ name: 'x', command: 'npm start', readyUrl: 'ftp://127.0.0.1' }] } })).status).toBe(400);
    const patched = await api<ReinforceRun>('PATCH', `/reinforce/${run.id}`, { config: { environment: [] } });
    expect(patched.status).toBe(200);
    expect(patched.body.config.environment).toBeUndefined();

    // deleting the run deletes its operator session and stops its environment
    expect((await api('DELETE', `/reinforce/${run.id}`)).status).toBe(200);
    expect(deleted).toContain(operator.id);
    expect(env.calls).toContainEqual(['stop', run.id, { includeKeepRunning: true }]);
    expect((await tool.execute({ action: 'status' }, ctx)).isError).toBe(true);
  });
});

describe('run operator rebuild (§14.2)', () => {
  it('run_environment "rebuild" and POST /environment/rebuild build + restart only where code changed; status shows the change', async () => {
    await startApp();
    const run = await createRun({ ...goalConfig(), environment: [{ id: 'desk', name: 'desk', command: 'npm start', buildCommand: 'npm run build' }] });
    expect(service!.get(run.id).config.environment![0]).toMatchObject({ buildCommand: 'npm run build', hotReload: false });
    const operator = service!.operator.ensureSession(service!.get(run.id));
    const tool = toolOf(operator, 'run_environment');
    const ctx = toolContext(operator.id);
    expect(tool.description).toContain('"rebuild"');

    const unchanged = await tool.execute({ action: 'rebuild' }, ctx);
    expect(unchanged.isError).toBe(false);
    expect(unchanged.content).toContain('desk: no code changed since it started.');
    expect(env.calls.at(-1)).toEqual(['rebuild', run.id, null, 'requested by the run operator']);

    env.changed = ['server.mjs', 'lib/util.mjs'];
    env.states = [{ id: 'desk', processId: 'p1', pid: 4242, status: 'ready', restarts: 0, lastStartedAt: Date.now(), lastExitCode: null, error: null, external: false, codeChanged: true, changedFiles: 2 }];
    const status = await tool.execute({ action: 'status' }, ctx);
    expect(status.content).toContain('Code changed since start: `desk` (2 files)');
    expect(env.calls.some((c) => c[0] === 'codeChangedSince' && c[1] === run.id && c[2] === 'desk')).toBe(true);
    const brief = (await toolOf(operator, 'run_status').execute({}, ctx)).content;
    expect(brief).toContain('build `npm run build`');
    expect(brief).toContain('code changed since start (2 files) — run_environment rebuild loads it');

    const rebuilt = await tool.execute({ action: 'rebuild', process_id: 'desk' }, ctx);
    expect(rebuilt.isError).toBe(false);
    expect(rebuilt.content).toContain('desk: rebuilt and restarted to load 2 changed files (server.mjs, lib/util.mjs).');
    expect(env.calls.at(-1)).toEqual(['rebuild', run.id, 'desk', 'requested by the run operator']);
    expect((await tool.execute({ action: 'rebuild', process_id: 'nope' }, ctx)).isError).toBe(true);

    // REST: same shape as start / stop / restart
    const rest = await api<ReinforceRun>('POST', `/reinforce/${run.id}/environment/rebuild`, { processId: 'desk' });
    expect(rest.status).toBe(200);
    expect(rest.body.id).toBe(run.id);
    expect(env.calls.at(-1)).toEqual(['rebuild', run.id, 'desk', 'requested by the user']);
    expect((await api('POST', `/reinforce/${run.id}/environment/rebuild`, { processId: 'ghost' })).status).toBe(404);

    // define validates buildCommand through the command guard and keeps hotReload
    const bad = await tool.execute({ action: 'define', processes: [{ id: 'desk', name: 'desk', command: 'npm start', buildCommand: 'taskkill /F /IM node.exe' }] }, ctx);
    expect(bad.isError).toBe(true);
    expect(bad.content).toMatch(/buildCommand was refused/);
    const hot = await tool.execute({ action: 'define', processes: [{ id: 'desk', name: 'desk', command: 'npm run dev', hotReload: true }] }, ctx);
    expect(hot.isError).toBe(false);
    expect(service!.get(run.id).config.environment![0]).toMatchObject({ command: 'npm run dev', buildCommand: null, hotReload: true });

    // the manager's rebuilt / build_failed events become thread events the UI renders
    env.deps.onChange(run.id, env.states, { processId: 'desk', kind: 'rebuilt', text: 'Rebuilt and restarted desk to load 2 changed files (server.mjs, util.mjs) — after the builder session.' });
    expect(service!.get(run.id).thread!.at(-1)).toMatchObject({ kind: 'event', event: 'rebuilt', text: expect.stringContaining('Rebuilt and restarted desk') });
    env.deps.onChange(run.id, env.states, { processId: 'desk', kind: 'build_failed', text: 'desk: the build failed.' });
    expect(service!.get(run.id).thread!.at(-1)).toMatchObject({ kind: 'event', event: 'error', text: 'desk: the build failed.' });
  });
});

describe('environment detection', () => {
  function writeDesk(dir: string): void {
    fs.writeFileSync(
      path.join(dir, 'README.md'),
      [
        '# Paper trading desk',
        '',
        'Install: `npm install`',
        'Start the desk: `npm start`',
        'The API listens on http://127.0.0.1:8787 (dashboard at http://127.0.0.1:8787/).',
        'Run the tests: `npm test`',
      ].join('\n'),
    );
    fs.writeFileSync(path.join(dir, 'package.json'), JSON.stringify({ name: 'paper-desk', scripts: { start: 'node server.mjs', test: 'node --test' } }));
  }

  it('derives the environment from README lines and package.json scripts', async () => {
    writeDesk(ws);
    expect(await detectEnvironment(ws)).toEqual([
      {
        id: 'desk',
        name: 'desk',
        command: 'npm start',
        cwd: null,
        readyUrl: 'http://127.0.0.1:8787',
        readyPattern: null,
        readyTimeoutSeconds: 60,
        restartOnExit: true,
        keepRunningWhenPaused: true,
        buildCommand: null,
        hotReload: false,
      },
    ]);
    const scriptOnly = path.join(tmp, 'script-only');
    fs.mkdirSync(scriptOnly);
    fs.writeFileSync(path.join(scriptOnly, 'package.json'), JSON.stringify({ name: '@acme/api', scripts: { dev: 'vite --port 5174' } }));
    expect(await detectEnvironment(scriptOnly)).toMatchObject([{ id: 'api', name: 'api', command: 'npm run dev', readyUrl: 'http://127.0.0.1:5174' }]);
    const empty = path.join(tmp, 'empty');
    fs.mkdirSync(empty);
    expect(await detectEnvironment(empty)).toEqual([]);
    expect(await detectEnvironment('')).toEqual([]);
  });

  it('chat-first drafts propose the detected environment and mention it', async () => {
    writeDesk(ws);
    await startApp();
    const res = await api<ReinforceRun>('POST', '/reinforce/draft', { text: 'Improve the trading policy of my paper desk', workspace: ws, kind: 'goal' });
    expect(res.status).toBe(200);
    expect(res.body.config.environment).toMatchObject([{ id: 'desk', command: 'npm start', readyUrl: 'http://127.0.0.1:8787' }]);
    const reply = res.body.thread!.at(-1)!;
    expect(reply.kind).toBe('coordinator');
    expect('text' in reply && reply.text).toContain('- Environment: **desk** — `npm start` · ready at http://127.0.0.1:8787 (found in the project folder)');
  });
});
