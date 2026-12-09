import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import express from 'express';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { GlobalSettings, ReinforceRun, ServerEvent, SessionRuntimeState } from '../../src/shared/protocol';
import type { LiveFeedTestRequest, RewardRule } from '../../src/shared/reinforce';
import type { OllamaClient } from '../../src/server/ollama/types';
import { defaultSettings } from '../../src/server/config';
import { errorHandler } from '../../src/server/security';
import { SessionStore } from '../../src/server/sessions/store';
import { createReinforceRouter } from '../../src/server/reinforce/router';
import { ReinforceService } from '../../src/server/reinforce/service';
import { initialEngineState, initialLiveState } from '../../src/server/reinforce/store';

type LiveFactory = ConstructorParameters<typeof ReinforceService>[1];
type LiveDepsArg = Parameters<LiveFactory>[0];

let tmp: string;
let ws: string;
let dataDir: string;
let settings: GlobalSettings;
let sessions: SessionStore;
let events: ServerEvent[];
let deletedSessions: string[];
let service: ReinforceService | null;
let server: http.Server | null;
let base: string;
let live: ReturnType<typeof fakeLive>;

function fakeLive() {
  const calls: unknown[][] = [];
  let deps: LiveDepsArg | null = null;
  const update = (runId: string, patch: Partial<ReinforceRun>) => {
    const run = deps!.getRun(runId)!;
    Object.assign(run, patch);
    deps!.saveRun(run);
  };
  return {
    calls,
    get deps() {
      return deps!;
    },
    create(d: LiveDepsArg) {
      deps = d;
      return {
        start: async (id: string) => {
          calls.push(['start', id]);
          update(id, { status: 'running', phase: 'live' });
        },
        pause: async (id: string) => {
          calls.push(['pause', id]);
          update(id, { status: 'paused', phase: 'paused' });
        },
        resume: async (id: string) => {
          calls.push(['resume', id]);
          update(id, { status: 'running', phase: 'live' });
        },
        stop: async (id: string, opts?: { force?: boolean }) => {
          calls.push(['stop', id, opts ?? null]);
          update(id, { status: 'stopped', phase: 'done' });
        },
        learnNow: async (id: string) => {
          calls.push(['learnNow', id]);
        },
        promote: async (id: string, version: number) => {
          calls.push(['promote', id, version]);
        },
        rollback: async (id: string, version: number) => {
          calls.push(['rollback', id, version]);
        },
        approveReward: async (id: string) => {
          calls.push(['approveReward', id]);
          const run = deps!.getRun(id)!;
          run.live!.rewardFunctionApproved = true;
          deps!.saveRun(run);
        },
        updateRules: async (id: string, rules: RewardRule[]) => {
          calls.push(['updateRules', id, rules]);
          const run = deps!.getRun(id)!;
          run.config.live!.rewardRules = rules;
          deps!.saveRun(run);
        },
        steps: async (id: string, offset: number, limit: number) => {
          calls.push(['steps', id, offset, limit]);
          return { offset, limit, total: 0, steps: [] };
        },
        testFeed: async (req: LiveFeedTestRequest) => {
          calls.push(['testFeed', req]);
          return { ok: true, observations: [{ price: 1 }], error: null, elapsedMs: 3 };
        },
        recover: (run: ReinforceRun) => {
          calls.push(['recover', run.id]);
          return { ...run, status: 'paused' as const, phase: 'paused' as const, phaseDetail: 'Feed stopped (restart)' };
        },
        shutdown: async () => {
          calls.push(['shutdown']);
        },
        rewardSource: async (id: string) => {
          calls.push(['rewardSource', id]);
          return { files: [{ path: '.localclaude/live/reward.py', content: 'def reward(history, t): ...' }] };
        },
        isActive: (id: string) => deps!.getRun(id)?.status === 'running',
        resetBudget: async (id: string) => {
          calls.push(['resetBudget', id]);
          return { ok: true, detail: 'Paper budget reset to $1000.' };
        },
        decideBaseProposal: async (id: string, proposalId: string, decision: 'approve' | 'reject') => {
          calls.push(['decideBaseProposal', id, proposalId, decision]);
          throw new Error('not used in this test');
        },
      };
    },
  };
}

const idle = (sessionId: string): SessionRuntimeState => ({
  sessionId,
  running: false,
  status: 'idle',
  statusDetail: null,
  pendingPermission: null,
  pendingQuestion: null,
  startedAt: null,
});

async function startApp(): Promise<void> {
  live = fakeLive();
  const failingOllama = {
    baseUrl: 'http://fake',
    version: async () => '0',
    listModels: async () => [],
    getModel: async () => null,
    chatStream: async function* () {},
    chat: async () => {
      throw new Error('offline');
    },
  } as unknown as OllamaClient;
  service = new ReinforceService(
    {
      dataDir,
      sessions,
      runs: {
        runAndWait: async () => ({ reason: 'completed' }),
        abort: () => false,
        forceStop: () => false,
        isRunning: () => false,
        getState: idle,
      },
      getOllama: () => failingOllama,
      getSettings: () => settings,
      broadcast: (e) => events.push(e),
      deleteSession: async (id) => {
        deletedSessions.push(id);
        return sessions.delete(id);
      },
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
    },
    (d) => live.create(d),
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

async function until(fn: () => boolean, timeoutMs = 3000): Promise<void> {
  const started = Date.now();
  while (!fn()) {
    if (Date.now() - started > timeoutMs) throw new Error('condition not met in time');
    await new Promise((r) => setTimeout(r, 5));
  }
}

beforeEach(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-rf-router-'));
  ws = path.join(tmp, 'project');
  dataDir = path.join(tmp, 'data');
  fs.mkdirSync(ws);
  fs.mkdirSync(dataDir);
  settings = { ...defaultSettings(), defaultCodeModel: 'coder:latest' };
  sessions = new SessionStore(dataDir, { debounceMs: 5 });
  sessions.load();
  events = [];
  deletedSessions = [];
  service = null;
  server = null;
});

afterEach(async () => {
  if (server) await new Promise<void>((resolve) => server!.close(() => resolve()));
  if (service) await service.shutdown();
  await sessions.close();
  fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 });
});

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

describe('reinforce REST API', () => {
  it('creates, lists, reads and patches goal runs with validation', async () => {
    await startApp();
    const created = await api<ReinforceRun>('POST', '/reinforce', { config: { goal: 'Build a todo app\nwith tags', workspace: ws, checks: [] } });
    expect(created.status).toBe(200);
    expect(created.body).toMatchObject({ status: 'draft', title: 'Build a todo app', config: { kind: 'goal', builderModel: 'coder:latest' } });
    const id = created.body.id;

    const list = await api<unknown[]>('GET', '/reinforce');
    expect(list.body).toEqual([expect.objectContaining({ id, kind: 'goal', iterations: 0, workspace: ws })]);
    expect((await api('GET', `/reinforce/${id}`)).status).toBe(200);
    expect((await api('GET', '/reinforce/not-an-id')).status).toBe(404);
    expect((await api('GET', '/reinforce/0123456789abcdef')).status).toBe(404);

    const start = await api<{ error: string }>('POST', `/reinforce/${id}/start`);
    expect(start.status).toBe(400);
    expect(start.body.error).toMatch(/at least one check/);

    const patched = await api<ReinforceRun>('PATCH', `/reinforce/${id}`, { title: '  Todo   app ', config: { maxIterations: 3, checks: [{ kind: 'judge' }] } });
    expect(patched.status).toBe(200);
    expect(patched.body.title).toBe('Todo app');
    expect(patched.body.config).toMatchObject({ maxIterations: 3, goal: 'Build a todo app\nwith tags' });
    expect(patched.body.config.checks).toHaveLength(1);

    expect((await api('PATCH', `/reinforce/${id}`, { config: { kind: 'live' } })).status).toBe(400);
    expect((await api('POST', '/reinforce', { config: { goal: '', workspace: ws } })).status).toBe(400);
    expect((await api('POST', '/reinforce', { config: { goal: 'x', workspace: path.join(tmp, 'missing') } })).status).toBe(400);
    expect((await api('POST', `/reinforce/${id}/restore`, { iteration: 1 })).status).toBe(404);
    expect((await api('POST', `/reinforce/${id}/restore`, {})).status).toBe(400);
    expect((await api('POST', `/reinforce/${id}/pause`)).status).toBe(409);
    expect((await api('POST', `/reinforce/${id}/live/learn-now`)).status).toBe(400);
    expect((await api('POST', `/reinforce/${id}/live/reset-budget`)).status).toBe(400);
    await until(() => events.some((e) => e.type === 'reinforce_updated' && e.run.id === id && e.run.title === 'Todo app'));

    const suggestion = await api<{ checks: { kind: string }[] }>('POST', '/reinforce/suggest', { workspace: ws, goal: 'A todo app' });
    expect(suggestion.status).toBe(200);
    expect(suggestion.body.checks.map((c) => c.kind)).toEqual(['judge']);

    const deleted = await api('DELETE', `/reinforce/${id}`);
    expect(deleted).toEqual({ status: 200, body: { ok: true } });
    expect(events.some((e) => e.type === 'reinforce_deleted' && e.runId === id)).toBe(true);
    expect((await api('GET', '/reinforce')).body).toEqual([]);
    expect(fs.existsSync(path.join(dataDir, 'reinforce', `${id}.json`))).toBe(false);
  });

  it('delegates live runs and /live routes to the live controller', async () => {
    await startApp();
    const created = await api<ReinforceRun>('POST', '/reinforce', { config: liveConfig(), start: true });
    expect(created.status).toBe(200);
    const id = created.body.id;
    expect(created.body).toMatchObject({ status: 'running', config: { kind: 'live', goal: 'Learn to predict the next tick' } });
    expect(created.body.live).toMatchObject({ championVersion: null, rewardFunctionApproved: false });
    expect(live.calls).toContainEqual(['start', id]);

    const conflict = await api<{ error: string }>('POST', '/reinforce', { config: liveConfig(), start: true });
    expect(conflict.status).toBe(409);
    expect(conflict.body.error).toMatch(/already running in this folder/);

    const summary = (await api<Record<string, unknown>[]>('GET', '/reinforce')).body.find((s) => s.id === id)!;
    expect(summary).toMatchObject({ kind: 'live', liveReward: null, championVersion: null, iterations: 0 });

    // SPEC-PHASE3 §10.1: HOT fields change while running; anything else is refused with the list of fields.
    const hot = await api<ReinforceRun>('PATCH', `/reinforce/${id}`, { config: { live: { intervalSeconds: 5 } } });
    expect(hot.status).toBe(200);
    expect(hot.body.config.live!.intervalSeconds).toBe(5);
    const refused = await api<{ error: string; refused: string[] }>('PATCH', `/reinforce/${id}`, {
      config: { live: { runtime: 'node', rewardMode: 'judge', intervalSeconds: 5 } },
    });
    expect(refused.status).toBe(409);
    expect([...refused.body.refused].sort()).toEqual(['live.rewardMode', 'live.runtime']);

    expect((await api<ReinforceRun>('POST', `/reinforce/${id}/pause`)).body.status).toBe('paused');
    expect((await api<ReinforceRun>('POST', `/reinforce/${id}/resume`)).body.status).toBe('running');
    expect(live.calls.slice(-2)).toEqual([
      ['pause', id],
      ['resume', id],
    ]);

    expect((await api('POST', `/reinforce/${id}/live/learn-now`)).status).toBe(200);
    expect((await api('POST', `/reinforce/${id}/live/promote`, { version: 2 })).status).toBe(200);
    expect((await api('POST', `/reinforce/${id}/live/rollback`, { version: 1 })).status).toBe(200);
    expect(live.calls).toContainEqual(['promote', id, 2]);
    expect(live.calls).toContainEqual(['rollback', id, 1]);
    expect((await api('POST', `/reinforce/${id}/live/promote`, { version: 0 })).status).toBe(400);
    const approved = await api<ReinforceRun>('POST', `/reinforce/${id}/live/approve-reward`);
    expect(approved.body.live!.rewardFunctionApproved).toBe(true);
    // paper budget reset: { ok, detail } from the controller
    expect(await api('POST', `/reinforce/${id}/live/reset-budget`)).toEqual({ status: 200, body: { ok: true, detail: 'Paper budget reset to $1000.' } });
    expect(live.calls).toContainEqual(['resetBudget', id]);
    expect((await api('POST', '/reinforce/0123456789abcdef/live/reset-budget')).status).toBe(404);
    // HOT: the budget settings change while running
    const budget = await api<ReinforceRun>('PATCH', `/reinforce/${id}`, { config: { live: { budgetCash: 500, resetBudgetOnNewChampion: false } } });
    expect(budget.status).toBe(200);
    expect(budget.body.config.live).toMatchObject({ budgetCash: 500, resetBudgetOnNewChampion: false });

    expect((await api('PATCH', `/reinforce/${id}/live/rules`, { rewardRules: [] })).status).toBe(400);
    const rules = await api<ReinforceRun>('PATCH', `/reinforce/${id}/live/rules`, {
      rewardRules: [{ sign: '+', description: 'made money', weight: 3 }],
    });
    expect(rules.status).toBe(200);
    expect(rules.body.config.live!.rewardRules).toEqual([{ id: 'r1', sign: '+', description: 'made money', weight: 3, definition: null, source: 'user' }]);

    expect((await api('GET', `/reinforce/${id}/live/steps?offset=5&limit=10`)).body).toEqual({ offset: 5, limit: 10, total: 0, steps: [] });
    expect((await api('GET', `/reinforce/${id}/live/steps`)).body).toMatchObject({ offset: 0, limit: 100 });
    expect((await api('GET', `/reinforce/${id}/live/steps?limit=5000`)).status).toBe(400);
    const source = await api<{ files: { path: string }[] }>('GET', `/reinforce/${id}/live/reward-source`);
    expect(source.status).toBe(200);
    expect(source.body.files[0].path).toBe('.localclaude/live/reward.py');
    expect(live.calls).toContainEqual(['rewardSource', id]);
    expect((await api('POST', `/reinforce/${id}/restore`, { iteration: 0 })).status).toBe(400);

    const feed = await api('POST', '/reinforce/live/test-feed', { workspace: ws, feed: { kind: 'http', url: 'http://127.0.0.1:9/x' } });
    expect(feed).toEqual({ status: 200, body: { ok: true, observations: [{ price: 1 }], error: null, elapsedMs: 3 } });
    expect(live.calls).toContainEqual([
      'testFeed',
      { workspace: ws, feed: { kind: 'http', url: 'http://127.0.0.1:9/x', method: 'GET', headers: {}, body: null, jsonPath: null } },
    ]);
    expect((await api('POST', '/reinforce/live/test-feed', { workspace: ws, feed: { kind: 'nope' } })).status).toBe(400);

    expect((await api<ReinforceRun>('POST', `/reinforce/${id}/force-stop`)).body.status).toBe('stopped');
    expect(live.calls).toContainEqual(['stop', id, { force: true }]);
    await api('POST', `/reinforce/${id}/start`);
    expect((await api<ReinforceRun>('POST', `/reinforce/${id}/stop`)).body.status).toBe('stopped');
    expect(live.calls.at(-1)).toEqual(['stop', id, null]);

    // LiveDeps.createChildSession: hidden code session with origin, persisted by the session store
    const run = live.deps.getRun(id)!;
    const child = live.deps.createChildSession(run, { title: 'Live · setup', iteration: 0 });
    expect(child.origin).toEqual({ kind: 'reinforce', runId: id, iteration: 0 });
    expect(child.settings).toMatchObject({ model: 'coder:latest', permissionMode: 'bypass' });
    await sessions.flush(child.id);
    expect(JSON.parse(fs.readFileSync(path.join(dataDir, 'sessions', `${child.id}.json`), 'utf8')).origin).toEqual({
      kind: 'reinforce',
      runId: id,
      iteration: 0,
    });
    expect(live.deps.dataDir()).toBe(dataDir);

    const del = await api('DELETE', `/reinforce/${id}`);
    expect(del.status).toBe(200);
    expect(deletedSessions).toEqual([child.id]);
    expect(events.some((e) => e.type === 'reinforce_deleted' && e.runId === id)).toBe(true);

    await service!.shutdown();
    expect(live.calls.at(-1)).toEqual(['shutdown']);
  });

  it('recovers stored live runs through the controller and goal runs as paused on boot', async () => {
    const dir = path.join(dataDir, 'reinforce');
    fs.mkdirSync(dir, { recursive: true });
    // runs without autopilot (SPEC-PHASE3.md §13.1.4) stay paused after a restart
    const baseRun = {
      title: 'Stored',
      createdAt: 1,
      updatedAt: 1,
      status: 'running',
      phase: 'live',
      phaseDetail: null,
      branch: null,
      iterations: [],
      bestIteration: null,
      bestScore: null,
      learnings: [],
      stopReason: null,
    };
    const liveId = 'aaaaaaaaaaaaaaaa';
    fs.writeFileSync(
      path.join(dir, `${liveId}.json`),
      JSON.stringify({
        version: 1,
        run: { ...baseRun, id: liveId, config: { ...liveConfig(), goal: 'Learn', checks: [], autopilot: false }, live: initialLiveState() },
        engine: initialEngineState(),
      }),
    );
    const goalId = 'bbbbbbbbbbbbbbbb';
    fs.writeFileSync(
      path.join(dir, `${goalId}.json`),
      JSON.stringify({
        version: 1,
        run: { ...baseRun, id: goalId, phase: 'planning', config: { goal: 'Goal', workspace: ws, checks: [], autopilot: false } },
        engine: initialEngineState(),
      }),
    );
    await startApp();
    expect(live.calls).toEqual([['recover', liveId]]);
    expect((await api<ReinforceRun>('GET', `/reinforce/${liveId}`)).body).toMatchObject({ status: 'paused', phaseDetail: 'Feed stopped (restart)' });
    expect((await api<ReinforceRun>('GET', `/reinforce/${goalId}`)).body).toMatchObject({ status: 'paused', phase: 'paused' });
  });
});
