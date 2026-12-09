import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import express from 'express';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { GlobalSettings, PermissionMode, ReinforceRun, ServerEvent, SessionRuntimeState } from '../../src/shared/protocol';
import type { LiveFeedTestRequest, LivePolicyStatus, LivePolicyVersion, RewardRule } from '../../src/shared/reinforce';
import type { RunThreadEntry } from '../../src/shared/reinforceThread';
import type { RunInput, RunOutcome } from '../../src/server/agent/types';
import type { OllamaChatRequest, OllamaClient } from '../../src/server/ollama/types';
import { defaultSettings } from '../../src/server/config';
import { errorHandler } from '../../src/server/security';
import { SessionStore } from '../../src/server/sessions/store';
import { Git } from '../../src/server/reinforce/git';
import { createReinforceRouter } from '../../src/server/reinforce/router';
import { ReinforceService } from '../../src/server/reinforce/service';

// ───────────────────────────── fakes ─────────────────────────────

type LiveFactory = ConstructorParameters<typeof ReinforceService>[1];
type LiveDepsArg = Parameters<LiveFactory>[0] & { onThreadEvent?: (runId: string, entry: RunThreadEntry) => void };
type Reply = unknown;

/** Ollama fake that answers by the JSON schema of the request (coordinator, draft, suggest, plan, judge, reflection). */
class ScriptedOllama {
  readonly requests: { kind: string; req: OllamaChatRequest }[] = [];
  private readonly queues = new Map<string, Reply[]>();

  script(kind: string, ...replies: Reply[]): void {
    const queue = this.queues.get(kind) ?? [];
    queue.push(...replies);
    this.queues.set(kind, queue);
  }

  judge(scores: number[]): void {
    for (const s of scores) this.script('judge', { scores: { j: s }, summary: `Scored ${s}`, issues: [] });
  }

  of(kind: string): OllamaChatRequest[] {
    return this.requests.filter((r) => r.kind === kind).map((r) => r.req);
  }

  client(): OllamaClient {
    return {
      baseUrl: 'http://fake',
      version: async () => '0.0.0',
      listModels: async () => [],
      getModel: async () => null,
      chatStream: async function* () {},
      chat: (req: OllamaChatRequest) => this.reply(req),
    } as unknown as OllamaClient;
  }

  private reply(req: OllamaChatRequest) {
    const props = (req.format as { properties?: Record<string, unknown> } | undefined)?.properties ?? {};
    const kind =
      'configPatch' in props
        ? 'coordinator'
        : 'missing' in props
          ? 'draft'
          : 'appUrl' in props
            ? 'suggest'
            : 'plan' in props
              ? 'plan'
              : 'scores' in props
                ? 'judge'
                : 'learnings' in props
                  ? 'reflection'
                  : 'explanation' in props
                    ? 'derive'
                    : 'verdict' in props
                      ? 'audit'
                      : 'unknown';
    this.requests.push({ kind, req });
    let value = this.queues.get(kind)?.shift();
    if (value === undefined) {
      if (kind === 'plan') value = { plan: 'Implement the goal step by step.', focus: 'the main page', avoid: 'rewrites' };
      else if (kind === 'reflection') value = { learnings: [], general: [] };
      else return Promise.reject(new Error(`unexpected ${kind} model call`));
    }
    if (value instanceof Error) return Promise.reject(value);
    return Promise.resolve({ content: JSON.stringify(value), thinking: '', toolCalls: [], doneReason: 'stop', promptEvalCount: 1, evalCount: 1, evalDurationNs: 1 });
  }
}

class FakeRuns {
  builder: (call: { sessionId: string; input: RunInput }) => Promise<RunOutcome> = async () => ({ reason: 'completed' });
  readonly calls: { sessionId: string; input: RunInput; opts?: { maxAgentTurns?: number; permissionMode?: PermissionMode } }[] = [];

  async runAndWait(sessionId: string, input: RunInput, opts?: { maxAgentTurns?: number; permissionMode?: PermissionMode }): Promise<RunOutcome> {
    this.calls.push({ sessionId, input, opts });
    return this.builder({ sessionId, input });
  }
  abort(): boolean {
    return false;
  }
  forceStop(): boolean {
    return false;
  }
  isRunning(): boolean {
    return false;
  }
  getState(sessionId: string): SessionRuntimeState {
    return { sessionId, running: false, status: 'idle', statusDetail: null, pendingPermission: null, pendingQuestion: null, startedAt: null };
  }
}

class FakeLive {
  readonly calls: unknown[][] = [];
  deps!: LiveDepsArg;
  /** simulated improvement cycle */
  learn: ((runId: string) => Promise<void>) | null = null;

  create(d: LiveDepsArg) {
    this.deps = d;
    const update = (runId: string, patch: Partial<ReinforceRun>) => {
      const run = d.getRun(runId)!;
      Object.assign(run, patch);
      d.saveRun(run);
    };
    return {
      start: async (id: string) => update(id, { status: 'running', phase: 'live' }),
      pause: async (id: string) => update(id, { status: 'paused', phase: 'paused', phaseDetail: 'Paused.' }),
      resume: async (id: string) => update(id, { status: 'running', phase: 'live' }),
      stop: async (id: string) => update(id, { status: 'stopped', phase: 'done' }),
      learnNow: async (id: string) => {
        this.calls.push(['learnNow', id]);
        if (this.learn) await this.learn(id);
      },
      promote: async () => undefined,
      rollback: async () => undefined,
      approveReward: async () => undefined,
      updateRules: async (id: string, rules: RewardRule[]) => {
        this.calls.push(['updateRules', id, rules]);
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
    };
  }
}

function policyVersion(version: number, status: LivePolicyStatus): LivePolicyVersion {
  return {
    version,
    createdAt: Date.now(),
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
  };
}

// ───────────────────────────── harness ─────────────────────────────

let tmp: string;
let ws: string;
let dataDir: string;
let settings: GlobalSettings;
let sessions: SessionStore;
let events: ServerEvent[];
let ollama: ScriptedOllama;
let runs: FakeRuns;
let live: FakeLive;
let service: ReinforceService | null;
let server: http.Server | null;
let base: string;

beforeEach(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-rf-chat-'));
  ws = path.join(tmp, 'project');
  dataDir = path.join(tmp, 'data');
  fs.mkdirSync(ws);
  fs.mkdirSync(dataDir);
  settings = { ...defaultSettings(), defaultCodeModel: 'coder:latest' };
  sessions = new SessionStore(dataDir, { debounceMs: 5 });
  sessions.load();
  events = [];
  ollama = new ScriptedOllama();
  runs = new FakeRuns();
  live = new FakeLive();
  service = null;
  server = null;
});

afterEach(async () => {
  if (server) await new Promise<void>((resolve) => server!.close(() => resolve()));
  if (service) {
    for (const id of service.engine.activeRunIds()) service.engine.forceStop(id);
    await service.shutdown();
  }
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
      git: new Git({ env: { GIT_CONFIG_GLOBAL: globalConfig, GIT_CONFIG_NOSYSTEM: '1', GIT_CEILING_DIRECTORIES: tmp } }),
      processes: {
        start: () => {
          throw new Error('no app in these tests');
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
      stopWaitMs: 3000,
      permissionPollMs: 10,
    },
    (d) => live.create(d) as unknown as ReturnType<LiveFactory>,
  );
  service.load();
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

async function until(fn: () => boolean, timeoutMs = 20_000, label = 'condition'): Promise<void> {
  const started = Date.now();
  while (!fn()) {
    if (Date.now() - started > timeoutMs) throw new Error(`${label} not met in time`);
    await new Promise((r) => setTimeout(r, 10));
  }
}

function deferred() {
  let resolve!: () => void;
  const promise = new Promise<void>((r) => {
    resolve = r;
  });
  return { promise, resolve };
}

function textOf(entry: RunThreadEntry | undefined): string {
  return entry && 'text' in entry ? entry.text : '';
}

function coordinatorReply(id: string, patch: Record<string, unknown>) {
  return { reply: 'OK.', configPatch: {}, instruction: '', needsConfirmation: false, learnNow: false, ...patch };
}

const liveConfig = () => ({
  kind: 'live',
  workspace: ws,
  live: {
    objective: 'Learn to predict the next tick',
    feed: { kind: 'poll_command', command: 'python feed.py' },
    intervalSeconds: 2,
    rewardRules: [
      { sign: '+', description: 'predicted direction was right' },
      { sign: '-', description: 'predicted direction was wrong' },
    ],
  },
});

// ───────────────────────────── tests ─────────────────────────────

describe('reinforce run chat', () => {
  it('answers messages with the coordinator: applied, proposed, dismissed, question-only, refined and failed', async () => {
    await startApp();
    const created = await api<ReinforceRun>('POST', '/reinforce', {
      config: { goal: 'Build a status page', workspace: ws, checks: [{ id: 'j', kind: 'judge', label: 'Meets the goal' }] },
    });
    const id = created.body.id;
    expect(created.body.thread!.map((e) => (e.kind === 'event' ? e.event : e.kind))).toEqual(['created']);

    // small, clear change → applied right away
    ollama.script('coordinator', coordinatorReply(id, { reply: 'Sure — 12 iterations.', configPatch: { maxIterations: 12 } }));
    const sent = await api<ReinforceRun>('POST', `/reinforce/${id}/messages`, { text: 'Give it 12 iterations' });
    expect(sent.status).toBe(200);
    const [u1, c1] = sent.body.thread!.slice(-2);
    expect(u1).toMatchObject({ kind: 'user', text: 'Give it 12 iterations', appliedAt: null, appliedIn: null });
    expect(c1).toMatchObject({ kind: 'coordinator', pending: true, replyTo: u1.id, text: '' });
    expect(sent.body.pendingInstructions).toEqual([{ id: u1.id, text: 'Give it 12 iterations', at: expect.any(Number) }]);
    await service!.coordinatorIdle(id);
    let run = service!.get(id);
    const reply1 = run.thread!.find((e) => e.id === c1.id)!;
    expect(reply1).toMatchObject({ patchState: 'applied', configPatch: { maxIterations: 12 } });
    expect('pending' in reply1).toBe(false);
    expect(textOf(reply1)).toContain('Max iterations: 8 → 12');
    expect(run.config.maxIterations).toBe(12);
    expect(run.pendingInstructions).toEqual([]); // a settings change is not an instruction
    expect(run.thread!.find((e) => e.id === u1.id)).toMatchObject({ appliedAt: null });
    expect(run.thread!.some((e) => e.kind === 'event' && e.event === 'config_changed' && e.text === 'Max iterations: 8 → 12')).toBe(true);
    const prompt = ollama.of('coordinator')[0].messages[1].content;
    expect(prompt).toContain("# The user's new message\nGive it 12 iterations");
    expect(prompt).toContain('- maxIterations = 8 [changeable now]');
    expect(ollama.of('coordinator')[0].model).toBe('coder:latest');
    await until(() => events.some((e) => e.type === 'reinforce_updated' && e.run.id === id && e.run.config.maxIterations === 12), 3000, 'broadcast');

    // a change that removes a check → proposed, then applied by the user
    ollama.script('coordinator', coordinatorReply(id, { configPatch: { checks: [{ kind: 'command', label: 'Tests', command: 'npm test' }] } }));
    const second = await api<ReinforceRun>('POST', `/reinforce/${id}/messages`, { text: 'Only use npm test as the check' });
    await service!.coordinatorIdle(id);
    run = service!.get(id);
    const proposal = run.thread!.find((e) => e.kind === 'coordinator' && e.replyTo === second.body.thread!.at(-2)!.id)!;
    expect(proposal).toMatchObject({ patchState: 'proposed' });
    expect(textOf(proposal)).toMatch(/Proposed change[\s\S]*Removes check: Meets the goal/);
    expect(run.config.checks.map((c) => c.kind)).toEqual(['judge']);
    const applied = await api<ReinforceRun>('POST', `/reinforce/${id}/messages/${proposal.id}/apply`);
    expect(applied.status).toBe(200);
    expect(applied.body.config.checks.map((c) => c.command)).toEqual(['npm test']);
    expect(applied.body.thread!.find((e) => e.id === proposal.id)).toMatchObject({ patchState: 'applied' });
    expect((await api('POST', `/reinforce/${id}/messages/${proposal.id}/apply`)).status).toBe(200);
    expect((await api('POST', `/reinforce/${id}/messages/${proposal.id}/dismiss`)).status).toBe(409);

    // the model asks for confirmation → dismissed by the user
    ollama.script('coordinator', coordinatorReply(id, { configPatch: { targetScore: 99 }, needsConfirmation: true }));
    await api('POST', `/reinforce/${id}/messages`, { text: 'Maybe a higher target?' });
    await service!.coordinatorIdle(id);
    const third = service!.get(id).thread!.filter((e) => e.kind === 'coordinator').at(-1)!;
    expect(third).toMatchObject({ patchState: 'proposed', configPatch: { targetScore: 99 } });
    const dismissed = await api<ReinforceRun>('POST', `/reinforce/${id}/messages/${third.id}/dismiss`);
    expect(dismissed.body.thread!.find((e) => e.id === third.id)).toMatchObject({ patchState: 'dismissed' });
    expect(dismissed.body.config.targetScore).toBe(90);
    expect((await api('POST', `/reinforce/${id}/messages/${third.id}/apply`)).status).toBe(409);
    expect((await api('POST', `/reinforce/${id}/messages/te_missing/apply`)).status).toBe(404);
    expect((await api('POST', `/reinforce/${id}/messages/${u1.id}/dismiss`)).status).toBe(404);

    // a pure question is answered and not kept; an instruction replaces the raw text
    ollama.script('coordinator', coordinatorReply(id, { reply: 'It has not started yet.' }));
    ollama.script('coordinator', coordinatorReply(id, { reply: 'Next iteration.', instruction: 'Add a dark mode toggle to the status page.' }));
    const question = await api<ReinforceRun>('POST', `/reinforce/${id}/messages`, { text: 'How far is it?' });
    const instruction = await api<ReinforceRun>('POST', `/reinforce/${id}/messages`, { text: 'add dark mode pls' });
    await service!.coordinatorIdle(id);
    run = service!.get(id);
    expect(run.pendingInstructions!.map((p) => [p.id, p.text])).toEqual([[instruction.body.thread!.at(-2)!.id, 'Add a dark mode toggle to the status page.']]);
    expect(run.thread!.find((e) => e.id === question.body.thread!.at(-2)!.id)).toMatchObject({ appliedAt: null, appliedIn: null });

    // the model fails → the message is kept as written
    ollama.script('coordinator', new Error('model not found'));
    await api('POST', `/reinforce/${id}/messages`, { text: 'and a footer' });
    await service!.coordinatorIdle(id);
    run = service!.get(id);
    expect(textOf(run.thread!.at(-1))).toMatch(/couldn't get an answer[\s\S]*model not found[\s\S]*kept as written/);
    expect(run.pendingInstructions!.map((p) => p.text)).toEqual(['Add a dark mode toggle to the status page.', 'and a footer']);

    expect((await api('POST', `/reinforce/${id}/messages`, { text: '  ' })).status).toBe(400);
    expect((await api('POST', `/reinforce/${id}/messages`, {})).status).toBe(400);
    expect((await api('POST', '/reinforce/0123456789abcdef/messages', { text: 'x' })).status).toBe(404);

    await service!.store.flush(id);
    const onDisk = JSON.parse(fs.readFileSync(path.join(dataDir, 'reinforce', `${id}.json`), 'utf8'));
    expect(onDisk.run.thread).toHaveLength(run.thread!.length);
    expect(onDisk.run.pendingInstructions).toHaveLength(2);
  });

  it('drafts goal and live runs from a description, and a folder set in the chat gets suggested checks', async () => {
    await startApp();
    fs.writeFileSync(path.join(ws, 'package.json'), JSON.stringify({ scripts: { test: 'vitest run' } }));
    ollama.script('draft', {
      kind: 'goal',
      title: 'Status page',
      goal: 'Build a status page that shows the uptime of three services.',
      successCriteria: 'Uptime is visible for every service.',
      reply: 'I will build and test a status page.',
      missing: [],
    });
    ollama.script('suggest', {
      checks: [
        { kind: 'command', label: 'Tests pass', command: 'npm test' },
        { kind: 'judge', label: 'Meets the goal', rubric: 'Shows the uptime' },
      ],
      appStartCommand: '',
      appUrl: '',
      appReadyPattern: '',
      successCriteria: 'Everything passes',
    });
    const goal = await api<ReinforceRun>('POST', '/reinforce/draft', { text: 'status page with uptime for 3 services', workspace: ws });
    expect(goal.status).toBe(200);
    expect(goal.body).toMatchObject({
      status: 'draft',
      title: 'Status page',
      config: { kind: 'goal', workspace: ws, builderModel: 'coder:latest', successCriteria: 'Uptime is visible for every service.' },
    });
    expect(goal.body.config.checks.map((c) => c.label)).toEqual(['Tests pass', 'Meets the goal']);
    expect(goal.body.thread!.map((e) => e.kind)).toEqual(['event', 'user', 'coordinator']);
    expect(goal.body.thread![1]).toMatchObject({ text: 'status page with uptime for 3 services', appliedIn: 'Run setup' });
    expect(goal.body.thread![2]).toMatchObject({ replyTo: goal.body.thread![1].id, patchState: null });
    const goalReply = textOf(goal.body.thread![2]);
    expect(goalReply).toContain('I will build and test a status page.');
    expect(goalReply).toContain('**Proposed setup**');
    expect(goalReply).toContain('(suggested from the folder)');
    expect(goalReply).not.toContain('Before it can start');
    expect(ollama.of('draft')[0].messages[1].content).toContain(`# Project folder\n${ws}`);

    // LIVE detected from the text, no folder, model offline → derived from the text itself
    ollama.script('draft', new Error('connection refused'));
    const liveDraft = await api<ReinforceRun>('POST', '/reinforce/draft', {
      text: 'Learn to predict whether BTC goes up or down every 10 seconds. + for a correct prediction, − for a wrong one.',
    });
    expect(liveDraft.status).toBe(200);
    expect(liveDraft.body.config).toMatchObject({
      kind: 'live',
      workspace: '',
      live: {
        intervalSeconds: 10,
        feed: { kind: 'agent_built' },
        actionMode: 'shadow',
        rewardRules: [
          { sign: '+', description: 'a correct prediction' },
          { sign: '-', description: 'a wrong one' },
        ],
      },
    });
    expect(liveDraft.body.live).toMatchObject({ championVersion: null });
    const liveReply = textOf(liveDraft.body.thread![2]);
    expect(liveReply).toMatch(/Choose the project folder/);
    expect(liveReply).toMatch(/was not available/);
    const cannotStart = await api<{ error: string }>('POST', `/reinforce/${liveDraft.body.id}/start`);
    expect(cannotStart.status).toBe(400);
    expect(cannotStart.body.error).toMatch(/project folder/);

    expect((await api('POST', '/reinforce/draft', { text: '' })).status).toBe(400);
    expect((await api('POST', '/reinforce/draft', { text: 'x', kind: 'bogus' })).status).toBe(400);
    expect((await api('POST', '/reinforce/draft', { text: 'x', workspace: path.join(tmp, 'missing') })).status).toBe(400);

    // a goal draft without a folder: the chat sets the folder and the placeholder check is replaced by suggestions
    ollama.script('draft', { kind: 'goal', title: 'Landing page', goal: 'Build a landing page.', successCriteria: '', reply: 'A landing page it is.', missing: ['Which folder should I use?'] });
    const noFolder = await api<ReinforceRun>('POST', '/reinforce/draft', { text: 'landing page', kind: 'goal' });
    expect(noFolder.body.config.checks).toEqual([expect.objectContaining({ id: 'goal', kind: 'judge' })]);
    expect(textOf(noFolder.body.thread![2])).not.toContain('Which folder');
    const draftId = noFolder.body.id;
    ollama.script('coordinator', coordinatorReply(draftId, { reply: 'Using that folder.', configPatch: { workspace: ws } }));
    ollama.script('suggest', { checks: [{ kind: 'command', label: 'Tests pass', command: 'npm test' }], appStartCommand: '', appUrl: '', appReadyPattern: '', successCriteria: '' });
    await api('POST', `/reinforce/${draftId}/messages`, { text: `use ${ws}` });
    await service!.coordinatorIdle(draftId);
    const withFolder = service!.get(draftId);
    expect(withFolder.config.workspace).toBe(ws);
    expect(withFolder.config.checks.map((c) => c.label)).toEqual(['Tests pass', 'Meets the goal']);
    expect(withFolder.thread!.at(-1)).toMatchObject({ kind: 'event', event: 'config_changed' });
    expect(textOf(withFolder.thread!.filter((e) => e.kind === 'coordinator').at(-1))).toMatch(/set up 2 checks: Tests pass, Meets the goal/);

    // drafts without a folder survive a restart
    await service!.shutdown();
    service = null;
    await startApp();
    expect(service!.get(liveDraft.body.id).config.workspace).toBe('');
    expect(service!.get(liveDraft.body.id).thread).toHaveLength(3);
  });

  it('feeds instructions into planning and builder prompts, takes hot changes while running and starts again from the best version', async () => {
    await startApp();
    const other = path.join(tmp, 'other');
    fs.mkdirSync(other);
    const created = await api<ReinforceRun>('POST', '/reinforce', {
      config: { goal: 'Build a status page', workspace: ws, judgeModel: 'judge:latest', maxIterations: 1, checks: [{ id: 'j', kind: 'judge', label: 'Meets the goal' }] },
    });
    const id = created.body.id;
    ollama.script('coordinator', coordinatorReply(id, { reply: 'Noted.', instruction: 'Add a dark mode toggle.' }));
    const msg = await api<ReinforceRun>('POST', `/reinforce/${id}/messages`, { text: 'dark mode please' });
    const userId = msg.body.thread!.at(-2)!.id;
    await service!.coordinatorIdle(id);
    expect(ollama.of('coordinator')[0].model).toBe('judge:latest');

    const gate = deferred();
    runs.builder = async () => {
      await gate.promise;
      fs.writeFileSync(path.join(ws, 'app.txt'), 'v1');
      return { reason: 'completed' };
    };
    ollama.judge([95]);
    const started = await api<ReinforceRun>('POST', `/reinforce/${id}/start`);
    expect(started.body.status).toBe('running');
    await until(() => runs.calls.length === 1, 30_000, 'builder to start');

    expect(ollama.of('plan')[0].messages[1].content).toContain('- Add a dark mode toggle.');
    expect(runs.calls[0].input.text).toContain('# The user asked\n- Add a dark mode toggle.');
    let run = service!.get(id);
    expect(run.pendingInstructions).toEqual([]);
    expect(run.thread!.find((e) => e.id === userId)).toMatchObject({ appliedIn: 'Iteration 1', appliedAt: expect.any(Number) });

    const hot = await api<ReinforceRun>('PATCH', `/reinforce/${id}`, { config: { ...run.config, patience: 5 } });
    expect(hot.status).toBe(200);
    expect(hot.body.config.patience).toBe(5);
    expect(hot.body.thread!.some((e) => e.kind === 'event' && e.event === 'config_changed' && e.text === 'Patience: 3 → 5 (applies at the next phase)')).toBe(true);
    const refused = await api<{ error: string; refused: string[] }>('PATCH', `/reinforce/${id}`, { config: { workspace: other, patience: 6 } });
    expect(refused.status).toBe(409);
    expect(refused.body.refused).toEqual(['workspace']);
    expect(refused.body.error).toMatch(/new run/);
    expect(service!.get(id).config.patience).toBe(5);

    // arrives while building → waits for the next iteration
    ollama.script('coordinator', coordinatorReply(id, { instruction: 'Add a footer with the last update time.' }));
    await api('POST', `/reinforce/${id}/messages`, { text: 'footer too' });
    await service!.coordinatorIdle(id);

    gate.resolve();
    await until(() => service!.get(id).status === 'completed', 60_000, 'run to complete');
    run = service!.get(id);
    expect(run.stopReason).toMatch(/Target reached/);
    expect(run.pendingInstructions!.map((p) => p.text)).toEqual(['Add a footer with the last update time.']);
    const labels = run.thread!.map((e) => (e.kind === 'event' ? `event:${e.event}` : e.kind === 'iteration' ? `iteration:${e.index}:${e.stage}` : e.kind));
    for (const label of ['event:started', 'iteration:0:started', 'iteration:0:finished', 'iteration:1:started', 'event:phase', 'iteration:1:finished', 'event:completed']) {
      expect(labels).toContain(label);
    }
    expect(labels.indexOf('iteration:1:finished')).toBeLessThan(labels.indexOf('event:completed'));

    // a message to a finished run offers START AGAIN
    ollama.script('coordinator', coordinatorReply(id, { reply: 'Sure.', instruction: 'Make the footer sticky.' }));
    await api('POST', `/reinforce/${id}/messages`, { text: 'sticky footer' });
    await service!.coordinatorIdle(id);
    expect(textOf(service!.get(id).thread!.at(-1))).toContain('START AGAIN');

    runs.builder = async () => {
      fs.writeFileSync(path.join(ws, 'app.txt'), 'v2');
      return { reason: 'completed' };
    };
    ollama.judge([97]);
    const again = await api<ReinforceRun>('POST', `/reinforce/${id}/start`);
    expect(again.status).toBe(200);
    await until(() => service!.get(id).status === 'completed' && service!.get(id).iterations.length === 3, 60_000, 'second completion');
    run = service!.get(id);
    expect(run.config.maxIterations).toBe(2);
    expect(run.iterations[2].score?.total).toBe(97);
    const secondPlan = ollama.of('plan')[1].messages[1].content;
    expect(secondPlan).toContain('- Add a footer with the last update time.');
    expect(secondPlan).toContain('- Make the footer sticky.');
    expect(runs.calls[1].input.text).toContain('Make the footer sticky.');
    expect(run.pendingInstructions).toEqual([]);
    expect(run.thread!.some((e) => e.kind === 'event' && e.event === 'config_changed' && e.text.startsWith('Max iterations: 1 → 2'))).toBe(true);
    expect(run.thread!.some((e) => e.kind === 'event' && e.event === 'started' && e.text.startsWith('Started again — continuing from the best version (iteration #1'))).toBe(true);
  }, 150_000);

  it('passes instructions to the next live improvement cycle and records policy entries once', async () => {
    await startApp();
    const created = await api<ReinforceRun>('POST', '/reinforce', { config: liveConfig(), start: true });
    expect(created.status).toBe(200);
    const id = created.body.id;
    const deps = live.deps;
    const initial = deps.getRun(id)!;
    initial.live!.versions.push(policyVersion(1, 'champion'));
    initial.live!.championVersion = 1;
    deps.saveRun(initial);

    const cyclePrompts: string[] = [];
    live.learn = async (runId) => {
      const run = deps.getRun(runId)!;
      cyclePrompts.push((run.pendingInstructions ?? []).map((p) => p.text).join('\n'));
      run.phase = 'improving';
      run.phaseDetail = 'Building v2';
      run.live!.learning = true;
      run.live!.versions.push(policyVersion(2, 'building'));
      run.pendingInstructions = [];
      deps.saveRun(run);
      run.live!.versions[1].status = 'candidate';
      deps.saveRun(run);
      deps.onThreadEvent!(runId, { id: 'te_x1', at: Date.now(), kind: 'policy', version: 2, status: 'candidate', text: 'v2 uses momentum features' });
      deps.onThreadEvent!(runId, { id: 'te_x2', at: Date.now(), kind: 'learnings', items: ['Momentum features help on trending data.'] });
      run.learnings = ['Momentum features help on trending data.'];
      deps.saveRun(run);
      deps.onThreadEvent!(runId, { id: 'te_x3', at: Date.now(), kind: 'event', event: 'started', text: 'duplicate status event' });
      deps.onThreadEvent!(runId, { id: 'te_x4', at: Date.now(), kind: 'event', event: 'error', text: 'Replay of v2 was slow.' });
      run.phase = 'live';
      run.live!.learning = false;
      deps.saveRun(run);
    };

    ollama.script(
      'coordinator',
      coordinatorReply(id, {
        reply: 'Improving now.',
        configPatch: { live: { runtime: 'node', intervalSeconds: 3 } },
        instruction: 'Use momentum features in the next policy.',
        learnNow: true,
      }),
    );
    const sent = await api<ReinforceRun>('POST', `/reinforce/${id}/messages`, { text: 'improve it now, try momentum' });
    const userId = sent.body.thread!.at(-2)!.id;
    await service!.coordinatorIdle(id);

    const run = service!.get(id);
    expect(cyclePrompts).toEqual(['Use momentum features in the next policy.']);
    expect(live.calls).toContainEqual(['learnNow', id]);
    expect(run.config.live).toMatchObject({ intervalSeconds: 3, runtime: 'python' });
    expect(run.thread!.find((e) => e.id === userId)).toMatchObject({ appliedIn: 'Improvement cycle → v2' });
    const reply = run.thread!.find((e) => e.kind === 'coordinator' && e.replyTo === userId)!;
    expect(reply).toMatchObject({ patchState: 'applied', configPatch: { live: { intervalSeconds: 3 } } });
    expect(textOf(reply)).toContain("Runtime can't change after the run has started");
    expect(textOf(reply)).toContain('Starting an improvement cycle now.');
    expect(run.thread!.filter((e) => e.kind === 'policy').map((e) => `v${(e as { version: number }).version}:${(e as { status: string }).status}:${textOf(e)}`)).toEqual([
      'v1:champion:v1 is the champion',
      'v2:candidate:v2 uses momentum features',
    ]);
    expect(run.thread!.filter((e) => e.kind === 'learnings')).toHaveLength(1);
    expect(run.thread!.some((e) => textOf(e) === 'duplicate status event')).toBe(false);
    expect(run.thread!.some((e) => e.kind === 'event' && e.event === 'error' && e.text === 'Replay of v2 was slow.')).toBe(true);
    expect(run.thread!.some((e) => e.kind === 'event' && e.event === 'phase' && e.text === 'Improving the policy — Building v2')).toBe(true);

    // HOT rule changes reach the live engine; finished live runs offer START AGAIN
    const rules = await api<ReinforceRun>('PATCH', `/reinforce/${id}`, { config: { live: { rewardRules: [...run.config.live!.rewardRules, { sign: '+', description: 'confident and right', weight: 2 }] } } });
    expect(rules.status).toBe(200);
    expect(live.calls.some((c) => c[0] === 'updateRules')).toBe(true);
    expect(rules.body.thread!.some((e) => e.kind === 'event' && e.event === 'config_changed' && e.text.startsWith('Reward rules: 2 rules'))).toBe(true);
    await api('POST', `/reinforce/${id}/stop`);
    ollama.script('coordinator', coordinatorReply(id, { instruction: 'Try a gradient boosting policy.' }));
    await api('POST', `/reinforce/${id}/messages`, { text: 'try boosting' });
    await service!.coordinatorIdle(id);
    expect(textOf(service!.get(id).thread!.at(-1))).toContain('START AGAIN');
    const stoppedEvents = service!.get(id).thread!.filter((e) => e.kind === 'event' && e.event === 'stopped');
    expect(stoppedEvents).toHaveLength(1);
  });

  it('works out the reward rules itself: a live draft without + / − derives them from the objective and the folder, START is allowed, DERIVE AGAIN re-runs it (§14.1)', async () => {
    await startApp();
    fs.writeFileSync(
      path.join(ws, 'README.md'),
      '# Desk\n\nThe reward is the PnL of every settled trade (`account.equity` in GET /api/state).\n\n`POST /api/buy` places an order; a rejected order counts as an error.\n',
    );
    ollama.script('draft', {
      kind: 'live',
      title: 'Desk trader',
      goal: 'Trade the desk profitably',
      successCriteria: '',
      reply: 'A live run it is.',
      missing: [],
      live: { objective: 'trade the desk profitably', feedKind: 'http', feedUrl: 'http://127.0.0.1:8787/api/state', intervalSeconds: 5, rewardRules: [] },
    });
    ollama.script('derive', {
      rules: [
        { sign: '+', description: 'the trade made money', weight: 2, definition: 'account.equity delta between the decision step and the first later step with a settled trade' },
        { sign: '-', description: 'the trade lost money', weight: 2, definition: 'negative account.equity delta after settlement' },
        { sign: '-', description: 'an order was rejected', weight: 1, definition: 'a POST /api/buy that answered with an error' },
      ],
      explanation: "I'll measure progress like this: equity deltas from account.equity after every settlement, rejected orders from POST /api/buy.",
      sources: ['README.md', 'POST /api/buy'],
    });
    const draft = await api<ReinforceRun>('POST', '/reinforce/draft', { text: 'Trade the desk profitably, data from http://127.0.0.1:8787/api/state every 5 seconds', workspace: ws, kind: 'live' });
    expect(draft.status).toBe(200);
    const id = draft.body.id;
    expect(draft.body.config.live!.rewardRules).toMatchObject([
      { sign: '+', description: 'the trade made money', weight: 2, source: 'derived', definition: expect.stringContaining('account.equity') },
      { sign: '-', description: 'the trade lost money', source: 'derived' },
      { sign: '-', description: 'an order was rejected', source: 'derived' },
    ]);
    expect(draft.body.live!.derivedRules).toMatchObject({ explanation: expect.stringMatching(/^I'll measure progress like this/), sources: ['README.md', 'POST /api/buy'], model: 'coder:latest' });
    expect(draft.body.thread!.map((e) => e.kind)).toEqual(['event', 'user', 'coordinator', 'coordinator', 'event']);
    expect(draft.body.thread![4]).toMatchObject({ kind: 'event', event: 'rules_derived', text: expect.stringContaining('Derived 3 reward rules from README.md') });
    expect(textOf(draft.body.thread![3])).toContain('**Reward rules**');
    expect(textOf(draft.body.thread![3])).toContain('measured as: account.equity delta');
    const reply = textOf(draft.body.thread![2]);
    expect(reply).toContain('worked out from the objective and the project');
    expect(reply).not.toContain('Before it can start');
    expect(reply).not.toMatch(/what counts as/);
    const deriveRequest = ollama.of('derive')[0];
    expect(deriveRequest.messages[1].content).toContain('# README.md (reward-related parts)');
    expect(deriveRequest.messages[1].content).toContain('POST /api/buy');

    // START is allowed without any user-written rule
    const started = await api<ReinforceRun>('POST', `/reinforce/${id}/start`);
    expect(started.status).toBe(200);
    expect(started.body.status).toBe('running');

    // DERIVE AGAIN: the UI's exact message re-runs the derivation — no builder instruction, no operator turn
    ollama.script('derive', {
      rules: [
        { sign: '+', description: 'equity went up', weight: 1, definition: 'account.equity delta' },
        { sign: '-', description: 'equity went down', weight: 1, definition: 'negative account.equity delta' },
      ],
      explanation: "I'll measure progress like this: equity only.",
      sources: ['README.md'],
    });
    const builderCallsBefore = runs.calls.length;
    const posted = await api<ReinforceRun>('POST', `/reinforce/${id}/messages`, { text: 'Work out the reward rules again from the objective and the project.' });
    expect(posted.status).toBe(200);
    expect(posted.body.pendingInstructions).toEqual([]);
    expect(posted.body.thread!.at(-2)).toMatchObject({ kind: 'user', appliedIn: 'Rule derivation', appliedAt: expect.any(Number) });
    expect(posted.body.thread!.at(-1)).toMatchObject({ kind: 'coordinator', pending: true });
    await service!.coordinatorIdle(id);
    const after = service!.get(id);
    expect(after.config.live!.rewardRules.map((r) => [r.description, r.source])).toEqual([
      ['equity went up', 'derived'],
      ['equity went down', 'derived'],
    ]);
    expect(after.live!.derivedRules!.explanation).toBe("I'll measure progress like this: equity only.");
    expect(after.thread!.at(-1)).toMatchObject({ kind: 'event', event: 'rules_derived' });
    expect(after.thread!.at(-2)).toMatchObject({ kind: 'coordinator', text: expect.stringContaining('equity went up') });
    expect((after.thread!.at(-2) as { pending?: boolean }).pending).toBeUndefined();
    expect(live.calls.filter((c) => c[0] === 'updateRules')).toHaveLength(1); // the running engine got the new rules
    expect(runs.calls).toHaveLength(builderCallsBefore);
    expect(ollama.of('coordinator')).toHaveLength(0);

    // a user edit marks the edited rule as the user's; the untouched one keeps its DERIVED badge
    const [up, down] = after.config.live!.rewardRules;
    const patched = await api<ReinforceRun>('PATCH', `/reinforce/${id}`, { config: { live: { rewardRules: [{ ...up, description: 'equity rose' }, { ...down, weight: 3 }] } } });
    expect(patched.status).toBe(200);
    expect(patched.body.config.live!.rewardRules.map((r) => [r.description, r.weight, r.source])).toEqual([
      ['equity rose', 1, 'user'],
      ['equity went down', 3, 'derived'],
    ]);

    // a live draft without a folder is not blocked by missing rules — only by the folder
    ollama.script('draft', new Error('offline'));
    const noFolder = await api<ReinforceRun>('POST', '/reinforce/draft', { text: 'Learn to trade the desk, data every 5 seconds', kind: 'live' });
    expect(noFolder.body.config.live!.rewardRules).toEqual([]);
    const noFolderReply = textOf(noFolder.body.thread![2]);
    expect(noFolderReply).toMatch(/work them out from the objective/);
    expect(noFolderReply).not.toMatch(/what counts as/);
    expect(noFolderReply).toMatch(/Choose the project folder/);
    expect((await api<{ error: string }>('POST', `/reinforce/${noFolder.body.id}/start`)).body.error).toMatch(/project folder/);
  });
});
