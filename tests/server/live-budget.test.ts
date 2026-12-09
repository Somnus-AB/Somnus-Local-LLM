import fs from 'node:fs';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import os from 'node:os';
import path from 'node:path';
import express from 'express';
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import type { GlobalSettings, ReinforceRun, SessionRuntimeState } from '../../src/shared/protocol';
import type { LiveBudgetResetResult } from '../../src/shared/reinforce';
import { defaultSettings } from '../../src/server/config';
import type { OllamaClient } from '../../src/server/ollama/types';
import { errorHandler } from '../../src/server/security';
import { SessionStore } from '../../src/server/sessions/store';
import type { ToolContext } from '../../src/server/tools/types';
import { createLiveController } from '../../src/server/reinforce/live';
import { resetEnvironmentBudget, runEnvironmentUrl } from '../../src/server/reinforce/live/budget';
import {
  normalizeLiveConfig as engineNormalizeLiveConfig,
  sanitizeStoredLiveConfig as engineSanitizeStoredLiveConfig,
  sanitizeStoredLiveState,
} from '../../src/server/reinforce/live/config';
import { killAllHarnessProcesses, runEnvCall, runHarnessTool } from '../../src/server/reinforce/live/harness';
import { resolveInterpreter, type LiveRuntime } from '../../src/server/reinforce/live/paths';
import { createReinforceRouter } from '../../src/server/reinforce/router';
import { createRunControlTools, type RunControlHost } from '../../src/server/reinforce/runControlTools';
import { ReinforceService } from '../../src/server/reinforce/service';
import { normalizeLiveState } from '../../src/server/reinforce/store';
import { normalizeLiveConfig, sanitizeStoredLiveConfig } from '../../src/server/reinforce/validate';

/**
 * Paper budget reset: the `env_call` harness script (Python + Node) against a tiny env_client whose reset() posts to a
 * local test desk, resetEnvironmentBudget (budget.ts), the controller / REST route of a run without an active engine,
 * the operator's run_reset_budget tool and the new LiveConfig fields (mission, rounds, budget).
 */

const available: Record<LiveRuntime, boolean> = {
  python: await resolveInterpreter('python', os.tmpdir()).then(
    () => true,
    () => false,
  ),
  node: await resolveInterpreter('node', os.tmpdir()).then(
    () => true,
    () => false,
  ),
};

// ───────────────────────────── test desk + env_client fixtures ─────────────────────────────

interface DeskRequest {
  method: string;
  url: string;
  body: unknown;
  actionMode: string | undefined;
}

interface Desk {
  origin: string;
  requests: DeskRequest[];
  close(): Promise<void>;
}

/** A paper desk on port 0: POST /api/reset {"cash"?} → {"ok": true, "cash": <cash or 1000>}. */
async function startDesk(): Promise<Desk> {
  const requests: DeskRequest[] = [];
  const server = http.createServer((req, res) => {
    let raw = '';
    req.on('data', (chunk) => (raw += chunk));
    req.on('end', () => {
      let body: unknown = null;
      try {
        body = raw ? JSON.parse(raw) : null;
      } catch {
        body = raw;
      }
      requests.push({ method: req.method ?? '', url: req.url ?? '', body, actionMode: req.headers['x-action-mode'] as string | undefined });
      res.setHeader('content-type', 'application/json');
      if (req.method === 'POST' && req.url === '/api/reset') {
        const cash = body && typeof body === 'object' && typeof (body as { cash?: unknown }).cash === 'number' ? (body as { cash: number }).cash : 1000;
        res.end(JSON.stringify({ ok: true, cash }));
        return;
      }
      res.end(JSON.stringify({ cash: 12.5, positions: [] }));
    });
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address() as AddressInfo;
  return {
    origin: `http://127.0.0.1:${port}`,
    requests,
    close: () => new Promise<void>((resolve) => server.close(() => resolve())),
  };
}

type ClientVariant = 'reset' | 'missing' | 'raising' | 'refused';

function envClientSource(runtime: LiveRuntime, variant: ClientVariant): string {
  if (runtime === 'python') {
    const reset = {
      reset: ['def reset(cash=None):', '    return _post("/api/reset", {} if cash is None else {"cash": cash})'],
      missing: [],
      raising: ['def reset(cash=None):', '    raise RuntimeError("desk is busy: 409 an order is pending")'],
      refused: ['def reset(cash=None):', '    return {"ok": False, "error": "an order is pending"}'],
    }[variant];
    return [
      'import json, os, urllib.request',
      '',
      'BASE_URL = os.environ.get("LOCALCLAUDE_ENV_URL", "http://127.0.0.1:9").rstrip("/")',
      '',
      '',
      'def _post(path, body):',
      '    headers = {"content-type": "application/json", "x-action-mode": os.environ.get("LOCALCLAUDE_ACTION_MODE", "")}',
      '    req = urllib.request.Request(BASE_URL + path, data=json.dumps(body).encode("utf-8"), method="POST", headers=headers)',
      '    with urllib.request.urlopen(req, timeout=10) as r:',
      '        return json.load(r)',
      '',
      '',
      'def state():',
      '    with urllib.request.urlopen(BASE_URL + "/api/state", timeout=5) as r:',
      '        return json.load(r)',
      '',
      '',
      ...reset,
      '',
    ].join('\n');
  }
  const reset = {
    reset: ["export function reset(cash) { return post('/api/reset', cash === undefined || cash === null ? {} : { cash }); }"],
    missing: [],
    raising: ["export async function reset() { throw new Error('desk is busy: 409 an order is pending'); }"],
    refused: ["export function reset() { return { ok: false, error: 'an order is pending' }; }"],
  }[variant];
  return [
    "const BASE_URL = (process.env.LOCALCLAUDE_ENV_URL || 'http://127.0.0.1:9').replace(/\\/$/, '');",
    'async function post(path, body) {',
    "  const headers = { 'content-type': 'application/json', 'x-action-mode': process.env.LOCALCLAUDE_ACTION_MODE || '' };",
    "  const res = await fetch(BASE_URL + path, { method: 'POST', headers, body: JSON.stringify(body) });",
    '  return res.json();',
    '}',
    "export async function state() { return (await fetch(BASE_URL + '/api/state')).json(); }",
    ...reset,
    '',
  ].join('\n');
}

/** Writes `.localclaude/live/env_client.<ext>` into `ws`; returns its path. */
function writeEnvClient(ws: string, runtime: LiveRuntime, variant: ClientVariant): string {
  const file = path.join(ws, '.localclaude', 'live', `env_client.${runtime === 'python' ? 'py' : 'mjs'}`);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, envClientSource(runtime, variant));
  return file;
}

let root: string;
let desk: Desk;

beforeAll(async () => {
  root = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-live-budget-'));
  desk = await startDesk();
});

afterAll(async () => {
  await desk.close();
  await killAllHarnessProcesses();
  fs.rmSync(root, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
});

let wsCounter = 0;
function freshWorkspace(): string {
  const ws = path.join(root, `ws-${++wsCounter}`);
  fs.mkdirSync(ws, { recursive: true });
  return ws;
}

// ───────────────────────────── env_call harness script ─────────────────────────────

describe.for(['python', 'node'] as const)('env_call harness script (%s)', (runtime) => {
  it.skipIf(!available[runtime])('calls reset(cash) without the order guard: the POST reaches the desk in live mode', async () => {
    const ws = freshWorkspace();
    const client = writeEnvClient(ws, runtime, 'reset');
    const before = desk.requests.length;
    const res = await runEnvCall({ runtime, workspace: ws, clientFile: client, fn: 'reset', args: [500], timeoutMs: 60_000, env: { LOCALCLAUDE_ENV_URL: desk.origin } });
    expect(res).toEqual({ ok: true, missing: false, error: null, result: { ok: true, cash: 500 } });
    const sent = desk.requests.slice(before);
    expect(sent).toEqual([{ method: 'POST', url: '/api/reset', body: { cash: 500 }, actionMode: 'live' }]);

    // the raw script: result on the last stdout line, exit code 0
    const raw = await runHarnessTool({
      runtime,
      workspace: ws,
      tool: 'env_call',
      args: ['--client', client, '--fn', 'reset'],
      timeoutMs: 60_000,
      env: { LOCALCLAUDE_ENV_URL: desk.origin },
    });
    expect(raw.exitCode).toBe(0);
    expect(raw.result).toEqual({ ok: true, missing: false, error: null, result: { ok: true, cash: 1000 } });
    expect(desk.requests.at(-1)).toMatchObject({ method: 'POST', url: '/api/reset', body: {} });
  });

  it.skipIf(!available[runtime])('reports a missing reset() function (exit 1)', async () => {
    const ws = freshWorkspace();
    const client = writeEnvClient(ws, runtime, 'missing');
    const res = await runEnvCall({ runtime, workspace: ws, clientFile: client, fn: 'reset', timeoutMs: 60_000, env: { LOCALCLAUDE_ENV_URL: desk.origin } });
    expect(res).toEqual({ ok: false, missing: true, error: 'env_client has no reset() function', result: null });
    const raw = await runHarnessTool({ runtime, workspace: ws, tool: 'env_call', args: ['--client', client, '--fn', 'reset'], timeoutMs: 60_000 });
    expect(raw.exitCode).toBe(1);
    expect(raw.result).toEqual({ ok: false, missing: true, error: 'env_client has no reset() function', result: null });
  });

  it.skipIf(!available[runtime])('reports a raising reset() with a short error', async () => {
    const ws = freshWorkspace();
    const client = writeEnvClient(ws, runtime, 'raising');
    const res = await runEnvCall({ runtime, workspace: ws, clientFile: client, fn: 'reset', args: [1000], timeoutMs: 60_000 });
    expect(res.ok).toBe(false);
    expect(res.missing).toBe(false);
    expect(res.result).toBeNull();
    expect(res.error).toBe(`${runtime === 'python' ? 'RuntimeError' : 'Error'}: desk is busy: 409 an order is pending`);
  });

  it.skipIf(!available[runtime])('treats a returned {"ok": false, "error"} as a failure and keeps the result', async () => {
    const ws = freshWorkspace();
    const client = writeEnvClient(ws, runtime, 'refused');
    const res = await runEnvCall({ runtime, workspace: ws, clientFile: client, fn: 'reset', timeoutMs: 60_000 });
    expect(res).toEqual({ ok: false, missing: false, error: 'an order is pending', result: { ok: false, error: 'an order is pending' } });
  });

  it.skipIf(!available[runtime])('turns a timeout or a missing client file into ok: false', async () => {
    const ws = freshWorkspace();
    const gone = await runEnvCall({ runtime, workspace: ws, clientFile: path.join(ws, 'nope', 'env_client.x'), fn: 'reset', timeoutMs: 60_000 });
    expect(gone.ok).toBe(false);
    expect(gone.missing).toBe(false);
    expect(gone.error).toMatch(/^env_client failed to import: /);
    const aborted = new AbortController();
    aborted.abort();
    const cancelled = await runEnvCall({ runtime, workspace: ws, clientFile: path.join(ws, 'x'), fn: 'reset', timeoutMs: 60_000, signal: aborted.signal });
    expect(cancelled).toEqual({ ok: false, missing: false, error: 'env_client.reset() was cancelled.', result: null });
  });
});

// ───────────────────────────── budget.ts ─────────────────────────────

describe('resetEnvironmentBudget', () => {
  const runtime: LiveRuntime = available.node ? 'node' : 'python';

  it('explains a run without an environment interface', async () => {
    const ws = freshWorkspace();
    expect(await resetEnvironmentBudget({ runtime: 'python', workspace: ws, envUrl: desk.origin, cash: 1000 })).toEqual({
      ok: false,
      detail: 'The run has no environment interface yet (.localclaude/live/env_client.py) — it is built during setup.',
    });
    expect((await resetEnvironmentBudget({ runtime: 'node', workspace: ws, envUrl: null, cash: null })).detail).toContain('.localclaude/live/env_client.mjs');
  });

  it.skipIf(!available[runtime])('passes the cash and the environment URL to env_client.reset()', async () => {
    const ws = freshWorkspace();
    writeEnvClient(ws, runtime, 'reset');
    const before = desk.requests.length;
    const withCash = await resetEnvironmentBudget({ runtime, workspace: ws, envUrl: desk.origin, cash: 750 });
    expect(withCash).toEqual({ ok: true, detail: 'Paper budget reset to $750. The environment answered: {"ok":true,"cash":750}' });
    const byDefault = await resetEnvironmentBudget({ runtime, workspace: ws, envUrl: desk.origin, cash: null });
    expect(byDefault).toEqual({ ok: true, detail: 'Paper budget reset. The environment answered: {"ok":true,"cash":1000}' });
    expect(desk.requests.slice(before).map((r) => [r.url, r.body, r.actionMode])).toEqual([
      ['/api/reset', { cash: 750 }, 'live'],
      ['/api/reset', {}, 'live'],
    ]);
    // no environment URL: the client's own default (nothing listens there) → a plain-language failure
    const noUrl = await resetEnvironmentBudget({ runtime, workspace: ws, envUrl: null, cash: 750 });
    expect(noUrl.ok).toBe(false);
    expect(noUrl.detail).toMatch(/^The paper budget reset failed: /);
  });

  it.skipIf(!available[runtime])('explains a missing reset() and a refused reset', async () => {
    const ws = freshWorkspace();
    writeEnvClient(ws, runtime, 'missing');
    expect(await resetEnvironmentBudget({ runtime, workspace: ws, envUrl: desk.origin, cash: null })).toEqual({
      ok: false,
      detail:
        "env_client has no reset() function — the next setup (or a builder session) adds it when the environment documents a reset; until then use the environment's own reset (e.g. its dashboard).",
    });
    writeEnvClient(ws, runtime, 'refused');
    expect(await resetEnvironmentBudget({ runtime, workspace: ws, envUrl: desk.origin, cash: 1000 })).toEqual({
      ok: false,
      detail: 'The paper budget reset failed: an order is pending',
    });
    expect((await resetEnvironmentBudget({ runtime, workspace: ws, envUrl: desk.origin, cash: 0 })).ok).toBe(false);
  });

  it('finds the environment URL: first environment readyUrl, else an http feed, else null', () => {
    const run = (config: Record<string, unknown>) => ({ config: { kind: 'live', ...config } }) as unknown as ReinforceRun;
    const httpFeed = { kind: 'http', url: 'http://127.0.0.1:8787/api/state?x=1', method: 'GET', headers: {}, body: null, jsonPath: null };
    expect(
      runEnvironmentUrl(
        run({
          environment: [
            { id: 'a', readyUrl: null },
            { id: 'b', readyUrl: 'not a url' },
            { id: 'c', readyUrl: 'http://localhost:3000/health' },
          ],
          live: { feed: httpFeed },
        }),
      ),
    ).toBe('http://localhost:3000');
    expect(runEnvironmentUrl(run({ environment: [], live: { feed: httpFeed } }))).toBe('http://127.0.0.1:8787');
    expect(runEnvironmentUrl(run({ live: { feed: { kind: 'poll_command', command: 'python feed.py' } } }))).toBeNull();
  });
});

// ───────────────────────────── controller + REST route (no active engine) ─────────────────────────────

describe('POST /reinforce/:id/live/reset-budget without an active engine', () => {
  let tmp: string;
  let dataDir: string;
  let sessions: SessionStore;
  let service: ReinforceService | null = null;
  let server: http.Server | null = null;
  let base: string;
  let settings: GlobalSettings;

  const offlineOllama = {
    baseUrl: 'http://fake',
    version: async () => '0',
    listModels: async () => [],
    getModel: async () => null,
    chatStream: async function* () {},
    chat: async () => {
      throw new Error('offline');
    },
  } as unknown as OllamaClient;

  const idle = (sessionId: string): SessionRuntimeState => ({
    sessionId,
    running: false,
    status: 'idle',
    statusDetail: null,
    pendingPermission: null,
    pendingQuestion: null,
    startedAt: null,
  });

  beforeEach(async () => {
    tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-live-budget-api-'));
    dataDir = path.join(tmp, 'data');
    fs.mkdirSync(dataDir);
    settings = { ...defaultSettings(), defaultCodeModel: 'coder:latest' };
    sessions = new SessionStore(dataDir, { debounceMs: 5 });
    sessions.load();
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
        getOllama: () => offlineOllama,
        getSettings: () => settings,
        broadcast: () => undefined,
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
        registerTools: false,
      },
      createLiveController,
    );
    service.load();
    const app = express();
    app.use('/api', express.json(), createReinforceRouter(service));
    app.use(errorHandler);
    server = http.createServer(app);
    await new Promise<void>((resolve) => server!.listen(0, '127.0.0.1', resolve));
    base = `http://127.0.0.1:${(server!.address() as AddressInfo).port}/api`;
  });

  afterEach(async () => {
    if (server) await new Promise<void>((resolve) => server!.close(() => resolve()));
    if (service) await service.shutdown();
    await sessions.close();
    service = null;
    server = null;
    fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
  });

  async function api<T = unknown>(method: string, url: string, body?: unknown): Promise<{ status: number; body: T }> {
    const res = await fetch(`${base}${url}`, {
      method,
      headers: body === undefined ? {} : { 'content-type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    const text = await res.text();
    return { status: res.status, body: (text ? JSON.parse(text) : null) as T };
  }

  const runtime: LiveRuntime = available.node ? 'node' : 'python';

  it.skipIf(!available[runtime])('resets through env_client, notes it in the run thread and saves the operator amount first', async () => {
    const ws = path.join(tmp, 'project');
    fs.mkdirSync(ws);
    const created = await api<ReinforceRun>('POST', '/reinforce', {
      config: {
        kind: 'live',
        workspace: ws,
        live: {
          objective: 'Learn to trade the paper desk',
          runtime,
          feed: { kind: 'http', url: `${desk.origin}/api/state` },
          intervalSeconds: 5,
          rewardRules: [{ sign: '+', description: 'the trade made money' }],
          budgetCash: 1000,
        },
      },
    });
    expect(created.status).toBe(200);
    const id = created.body.id;
    expect(created.body.status).toBe('draft');
    expect(created.body.config.live).toMatchObject({ budgetCash: 1000, resetBudgetOnNewChampion: true, mission: null, episodeSeconds: null, maxEntriesPerEpisode: null });

    // no environment interface yet
    const early = await api<LiveBudgetResetResult>('POST', `/reinforce/${id}/live/reset-budget`);
    expect(early.status).toBe(200);
    expect(early.body.ok).toBe(false);
    expect(early.body.detail).toMatch(/no environment interface yet/);

    writeEnvClient(ws, runtime, 'reset');
    const before = desk.requests.length;
    const done = await api<LiveBudgetResetResult>('POST', `/reinforce/${id}/live/reset-budget`);
    expect(done).toEqual({ status: 200, body: { ok: true, detail: 'Paper budget reset to $1000. The environment answered: {"ok":true,"cash":1000}' } });
    expect(desk.requests.slice(before)).toEqual([{ method: 'POST', url: '/api/reset', body: { cash: 1000 }, actionMode: 'live' }]);

    const run = (await api<ReinforceRun>('GET', `/reinforce/${id}`)).body;
    const events = (run.thread ?? []).filter((e) => e.kind === 'event');
    expect(events.at(-1)).toMatchObject({ kind: 'event', event: 'phase', text: 'Reset by the user: Paper budget reset to $1000. The environment answered: {"ok":true,"cash":1000}' });
    expect(events.some((e) => e.kind === 'event' && e.event === 'error' && /no environment interface yet/.test(e.text))).toBe(true);
    expect(run.live?.budgetResetVersion).toBeNull();

    // the operator path: an amount is saved as live.budgetCash (config_changed) before the reset
    const operator = await service!.resetBudget(id, 250);
    expect(operator).toEqual({ ok: true, detail: 'Paper budget reset to $250. The environment answered: {"ok":true,"cash":250} Saved $250 as the run\'s reset amount.' });
    const after = (await api<ReinforceRun>('GET', `/reinforce/${id}`)).body;
    expect(after.config.live?.budgetCash).toBe(250);
    expect((after.thread ?? []).some((e) => e.kind === 'event' && e.event === 'config_changed' && /Reset budget to/.test(e.text))).toBe(true);
    expect(desk.requests.at(-1)).toMatchObject({ url: '/api/reset', body: { cash: 250 } });

    // unknown run → 404, goal run → 400
    expect((await api('POST', '/reinforce/0123456789abcdef/live/reset-budget')).status).toBe(404);
    const goal = await api<ReinforceRun>('POST', '/reinforce', { config: { goal: 'Build a page', workspace: ws, checks: [{ kind: 'judge' }] } });
    expect((await api('POST', `/reinforce/${goal.body.id}/live/reset-budget`)).status).toBe(400);
  });
});

// ───────────────────────────── operator tool ─────────────────────────────

describe('run_reset_budget operator tool', () => {
  function fakeHost(result: LiveBudgetResetResult | Error) {
    const calls: [string, number | null | undefined][] = [];
    const host: RunControlHost = {
      runIdForSession: (sessionId) => (sessionId === 'op' ? 'run1' : null),
      ownsRun: () => true,
      status: () => ({ content: '' }),
      control: async () => ({ content: '' }),
      configure: async () => ({ content: '' }),
      environmentCommand: async () => ({ content: '' }),
      resetBudget: async (runId, cash) => {
        calls.push([runId, cash]);
        if (result instanceof Error) throw result;
        return result;
      },
    };
    return { host, calls };
  }

  const ctx = (sessionId: string) => ({ sessionId }) as unknown as ToolContext;

  it('resets through the host (optional cash, "$1,000" works) and reports the detail', async () => {
    const { host, calls } = fakeHost({ ok: true, detail: 'Paper budget reset to $1000.' });
    const tool = createRunControlTools(host).find((t) => t.name === 'run_reset_budget')!;
    expect(tool.permission).toBe('execute');
    expect(tool.allowedInPlanMode).toBe(false);
    expect(await tool.execute({}, ctx('op'))).toEqual({ content: 'Paper budget reset to $1000.', isError: false });
    expect(await tool.execute({ cash: '$1,000' }, ctx('op'))).toEqual({ content: 'Paper budget reset to $1000.', isError: false });
    expect(calls).toEqual([
      ['run1', undefined],
      ['run1', 1000],
    ]);
    expect(tool.permissionTarget?.({ cash: 500 }, { sessionId: 'op', workspace: root })).toMatchObject({ cls: 'execute', rule: 'execute:run_reset_budget' });
  });

  it('refuses a bad amount, reports failed resets as errors and needs an operator session', async () => {
    const failed = fakeHost({ ok: false, detail: 'The paper budget reset failed: an order is pending' });
    const tool = createRunControlTools(failed.host).find((t) => t.name === 'run_reset_budget')!;
    expect((await tool.execute({ cash: -5 }, ctx('op'))).isError).toBe(true);
    expect(failed.calls).toEqual([]);
    expect(await tool.execute({}, ctx('op'))).toEqual({ content: 'The paper budget reset failed: an order is pending', isError: true });
    expect((await tool.execute({}, ctx('someone-else'))).isError).toBe(true);
    const thrown = fakeHost(new Error('This is not a live run.'));
    const t2 = createRunControlTools(thrown.host).find((t) => t.name === 'run_reset_budget')!;
    expect(await t2.execute({}, ctx('op'))).toEqual({ content: 'Error: This is not a live run.', isError: true });
  });
});

// ───────────────────────────── config fields ─────────────────────────────

describe('LiveConfig mission / rounds / budget fields', () => {
  const base = { objective: 'trade the desk', feed: { kind: 'poll_command', command: 'python feed.py' }, rewardRules: [] };

  it('validates them strictly on the service side (null clears, defaults when absent)', () => {
    const cfg = normalizeLiveConfig({ ...base });
    expect(cfg).toMatchObject({ mission: null, episodeSeconds: null, maxEntriesPerEpisode: null, resetBudgetOnNewChampion: true, budgetCash: null });
    const set = normalizeLiveConfig({
      ...base,
      mission: '  Only trade BTC 5-minute markets.  ',
      episodeSeconds: 300,
      maxEntriesPerEpisode: 2,
      resetBudgetOnNewChampion: false,
      budgetCash: '1000',
    });
    expect(set).toMatchObject({ mission: 'Only trade BTC 5-minute markets.', episodeSeconds: 300, maxEntriesPerEpisode: 2, resetBudgetOnNewChampion: false, budgetCash: 1000 });
    // PATCH semantics: merged over the base; null / '' clear
    expect(normalizeLiveConfig({ budgetCash: null, mission: '' }, set)).toMatchObject({ budgetCash: null, mission: null, episodeSeconds: 300 });
    for (const bad of [{ budgetCash: 0 }, { budgetCash: -1 }, { episodeSeconds: 'soon' }, { maxEntriesPerEpisode: 1.5 }, { maxEntriesPerEpisode: 0 }, { mission: 'x'.repeat(4001) }, { resetBudgetOnNewChampion: 'yes' }]) {
      expect(() => normalizeLiveConfig({ ...base, ...bad })).toThrow();
    }
    // stored runs: invalid values fall back, an over-long mission is clipped
    const stored = sanitizeStoredLiveConfig({ ...base, budgetCash: -3, episodeSeconds: 'x', maxEntriesPerEpisode: 2.5, resetBudgetOnNewChampion: 'no', mission: 'm'.repeat(5000) }, '');
    expect(stored).toMatchObject({ budgetCash: null, episodeSeconds: null, maxEntriesPerEpisode: null, resetBudgetOnNewChampion: true });
    expect(stored.mission).toHaveLength(4000);
    expect(sanitizeStoredLiveConfig({ ...base, budgetCash: 500, episodeSeconds: 60, maxEntriesPerEpisode: 3, resetBudgetOnNewChampion: false }, '')).toMatchObject({
      budgetCash: 500,
      episodeSeconds: 60,
      maxEntriesPerEpisode: 3,
      resetBudgetOnNewChampion: false,
    });
  });

  it('normalizes them in the live engine config and keeps budgetResetVersion in the stored state', () => {
    expect(engineNormalizeLiveConfig({ ...base, budgetCash: 1000, mission: ' be careful ' })).toMatchObject({ budgetCash: 1000, mission: 'be careful', resetBudgetOnNewChampion: true });
    expect(() => engineNormalizeLiveConfig({ ...base, budgetCash: 0 })).toThrow(/budgetCash/);
    expect(() => engineNormalizeLiveConfig({ ...base, maxEntriesPerEpisode: 0.5 })).toThrow(/maxEntriesPerEpisode/);
    expect(engineSanitizeStoredLiveConfig({ ...base, budgetCash: 'lots', episodeSeconds: 0, maxEntriesPerEpisode: 4 })).toMatchObject({ budgetCash: null, episodeSeconds: null, maxEntriesPerEpisode: 4 });

    expect(sanitizeStoredLiveState({ budgetResetVersion: 3 }).budgetResetVersion).toBe(3);
    expect(sanitizeStoredLiveState({ budgetResetVersion: null }).budgetResetVersion).toBeNull();
    expect('budgetResetVersion' in sanitizeStoredLiveState({})).toBe(false);
    expect(sanitizeStoredLiveState({ budgetResetVersion: 1.5 }).budgetResetVersion).toBeUndefined();
    expect(normalizeLiveState({ budgetResetVersion: 2 }).budgetResetVersion).toBe(2);
    expect('budgetResetVersion' in normalizeLiveState({ budgetResetVersion: 'x' })).toBe(false);
  });
});
