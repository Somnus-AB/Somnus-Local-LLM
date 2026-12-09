import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import WebSocket from 'ws';
import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import type {
  AssistantMessage,
  ClientMessage,
  ProcessInfo,
  ServerEvent,
  Session,
  SessionSummary,
  UserMessage,
} from '../../src/shared/protocol';
import type { RunContext, RunInput, RunOutcome } from '../../src/server/agent/types';

const fake = vi.hoisted(() => {
  const infos = new Map<string, ProcessInfo>();
  const outputs = new Map<string, string>();
  const listeners = new Set<(list: ProcessInfo[]) => void>();
  return {
    infos,
    outputs,
    listeners,
    stoppedSessions: [] as string[],
    notify() {
      const list = [...infos.values()].map((p) => ({ ...p }));
      for (const l of listeners) l(list);
    },
    agent: {
      runSession: null as null | ((ctx: RunContext, input: RunInput) => Promise<RunOutcome>),
    },
  };
});

vi.mock('../../src/server/agent/loop', () => ({
  runSession: (ctx: RunContext, input: RunInput) => {
    if (!fake.agent.runSession) throw new Error('fake runSession not set');
    return fake.agent.runSession(ctx, input);
  },
}));
vi.mock('../../src/server/agent/context', () => ({
  compactSession: async () => {},
  estimateTokens: (text: string) => Math.ceil(text.length / 3.5),
}));
vi.mock('../../src/server/tools/processes', async (importOriginal) => ({
  // The real tool definitions pass through (tools/index imports them); only processManager is faked.
  ...(await importOriginal<typeof import('../../src/server/tools/processes')>()),
  processManager: {
    start: () => {
      throw new Error('not used in server tests');
    },
    list: (sessionId?: string) =>
      [...fake.infos.values()].filter((p) => !sessionId || p.sessionId === sessionId).map((p) => ({ ...p })),
    get: (id: string) => fake.infos.get(id),
    readOutput: (id: string, opts?: { tailLines?: number }) => {
      const lines = (fake.outputs.get(id) ?? '').split('\n');
      return (opts?.tailLines ? lines.slice(-opts.tailLines) : lines).join('\n');
    },
    waitFor: async () => 'exited',
    stop: async (id: string) => {
      const p = fake.infos.get(id);
      if (!p) return undefined;
      p.status = 'killed';
      p.endedAt = Date.now();
      fake.notify();
      return { ...p };
    },
    stopAllForSession: async (sessionId: string) => {
      fake.stoppedSessions.push(sessionId);
    },
    stopAll: async () => {},
    onChange: (cb: (list: ProcessInfo[]) => void) => {
      fake.listeners.add(cb);
      return () => fake.listeners.delete(cb);
    },
  },
}));

import { startServer } from '../../src/server/app';

// ───────────────────────────── helpers ─────────────────────────────

interface Res<T = any> {
  status: number;
  json: T;
}

function request<T = any>(port: number, method: string, pathname: string, body?: unknown): Promise<Res<T>> {
  return new Promise((resolve, reject) => {
    const data = body === undefined ? undefined : JSON.stringify(body);
    const headers: Record<string, string> = { 'X-LocalClaude': '1' };
    if (data !== undefined) {
      headers['Content-Type'] = 'application/json';
      headers['Content-Length'] = String(Buffer.byteLength(data));
    }
    const req = http.request({ host: '127.0.0.1', port, method, path: pathname, headers, agent: false }, (res) => {
      const chunks: Buffer[] = [];
      res.on('data', (c: Buffer) => chunks.push(c));
      res.on('end', () => {
        const text = Buffer.concat(chunks).toString('utf8');
        let json: any = null;
        try {
          json = JSON.parse(text);
        } catch {
          json = text;
        }
        resolve({ status: res.statusCode ?? 0, json });
      });
      res.on('error', reject);
    });
    req.on('error', reject);
    req.end(data);
  });
}

class Client {
  readonly events: ServerEvent[] = [];
  private constructor(readonly ws: WebSocket) {
    ws.on('message', (data) => this.events.push(JSON.parse(String(data)) as ServerEvent));
  }

  static open(port: number): Promise<Client> {
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(`ws://127.0.0.1:${port}/ws`);
      const client = new Client(ws);
      ws.once('open', () => resolve(client));
      ws.once('error', reject);
    });
  }

  send(msg: ClientMessage | Record<string, unknown> | string): void {
    this.ws.send(typeof msg === 'string' ? msg : JSON.stringify(msg));
  }

  async waitFor<T extends ServerEvent = ServerEvent>(
    pred: (e: ServerEvent) => boolean,
    from = 0,
    timeoutMs = 5000,
  ): Promise<T> {
    const start = Date.now();
    for (;;) {
      const found = this.events.slice(from).find(pred);
      if (found) return found as T;
      if (Date.now() - start > timeoutMs) {
        throw new Error(`event not received; got: ${this.events.slice(from).map((e) => e.type).join(', ')}`);
      }
      await new Promise((r) => setTimeout(r, 5));
    }
  }

  close(): Promise<void> {
    return new Promise((resolve) => {
      if (this.ws.readyState === WebSocket.CLOSED) return resolve();
      this.ws.once('close', () => resolve());
      this.ws.close();
    });
  }
}

type Ev<K extends ServerEvent['type']> = Extract<ServerEvent, { type: K }>;

const PERMISSION = {
  toolCallId: 'call_1',
  toolName: 'run_command',
  args: { command: 'npm test' },
  title: 'Run command',
  description: 'npm test',
  preview: null,
  alwaysAllowLabel: 'Always allow `npm test` commands in this session',
};

function pushUser(ctx: RunContext, text: string): void {
  const user: UserMessage = { id: `m_user_${ctx.session.messages.length}`, role: 'user', content: text, createdAt: Date.now() };
  ctx.session.messages.push(user);
  ctx.emit({ type: 'message_added', sessionId: ctx.session.id, message: user });
  ctx.persist();
}

function pushAssistant(ctx: RunContext, content: string): void {
  const message: AssistantMessage = {
    id: `m_asst_${ctx.session.messages.length}`,
    role: 'assistant',
    content,
    thinking: '',
    toolCalls: [],
    model: ctx.session.settings.model,
    complete: true,
    thinkingMs: null,
    durationMs: 1,
    usage: null,
    error: null,
    aborted: false,
    createdAt: Date.now(),
  };
  ctx.session.messages.push(message);
  ctx.emit({ type: 'message_added', sessionId: ctx.session.id, message });
  ctx.persist();
}

// ───────────────────────────── suite ─────────────────────────────

const UNREACHABLE_OLLAMA = 'http://127.0.0.1:9';

let tmp: string;
let dataDir: string;
let workspace: string;
let port: number;
let closeServer: () => Promise<void>;
const api = <T = any>(method: string, pathname: string, body?: unknown) => request<T>(port, method, pathname, body);

beforeAll(async () => {
  tmp = fs.realpathSync.native(fs.mkdtempSync(path.join(os.tmpdir(), 'lc-api-')));
  dataDir = path.join(tmp, 'data');
  fs.mkdirSync(dataDir);
  fs.writeFileSync(path.join(dataDir, 'settings.json'), JSON.stringify({ ollamaUrl: UNREACHABLE_OLLAMA }));
  workspace = path.join(tmp, 'project');
  for (const rel of ['src/app.ts', 'src/utils/helpers.ts', 'README.md', 'node_modules/pkg/helpers.js']) {
    fs.mkdirSync(path.dirname(path.join(workspace, rel)), { recursive: true });
    fs.writeFileSync(path.join(workspace, rel), '// file\n');
  }
  const server = await startServer({ port: 0, dataDir, staticDir: path.join(tmp, 'no-web-build') });
  port = server.port;
  closeServer = server.close;
});

afterAll(async () => {
  await closeServer?.();
  fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 });
});

beforeEach(() => {
  fake.agent.runSession = null;
});

describe('REST: status, models, settings', () => {
  it('reports Ollama as unreachable and answers /api/models with 503', async () => {
    const status = await api('GET', '/api/status');
    expect(status.status).toBe(200);
    expect(status.json).toMatchObject({ ok: false, url: UNREACHABLE_OLLAMA, version: null });
    expect(typeof status.json.error).toBe('string');

    const models = await api('GET', '/api/models?refresh=1');
    expect(models.status).toBe(503);
    expect(models.json.error).toContain('127.0.0.1:9');
  });

  it('reads, validates and persists settings', async () => {
    const initial = await api('GET', '/api/settings');
    expect(initial.status).toBe(200);
    expect(initial.json).toMatchObject({ ollamaUrl: UNREACHABLE_OLLAMA, maxAgentTurns: 60, defaultEffort: 'medium' });

    for (const bad of [{ maxAgentTurns: 0 }, { theme: 'blue' }, { ollamaUrl: 'ftp://x' }, { compactThreshold: 'high' }, ['x']]) {
      const res = await api('PUT', '/api/settings', bad);
      expect(res.status, JSON.stringify(bad)).toBe(400);
      expect(typeof res.json.error).toBe('string');
    }

    const updated = await api('PUT', '/api/settings', { theme: 'dark', keepAlive: '1h', ollamaUrl: '0.0.0.0:9' });
    expect(updated.status).toBe(200);
    expect(updated.json).toMatchObject({ theme: 'dark', keepAlive: '1h', ollamaUrl: 'http://127.0.0.1:9', maxAgentTurns: 60 });
    const onDisk = JSON.parse(fs.readFileSync(path.join(dataDir, 'settings.json'), 'utf8'));
    expect(onDisk).toMatchObject({ theme: 'dark', keepAlive: '1h' });
    expect((await api('GET', '/api/settings')).json.theme).toBe('dark');

    // The Hugging Face token is write-only: stored on disk, never returned.
    const withToken = await api('PUT', '/api/settings', { huggingfaceToken: 'hf_test_token', trainingDevice: 'cpu' });
    expect(withToken.status).toBe(200);
    expect(withToken.json).toMatchObject({ huggingfaceToken: '', huggingfaceTokenSet: true, trainingDevice: 'cpu' });
    expect(JSON.parse(fs.readFileSync(path.join(dataDir, 'settings.json'), 'utf8')).huggingfaceToken).toBe('hf_test_token');
    const echoed = await api('PUT', '/api/settings', (await api('GET', '/api/settings')).json);
    expect(echoed.json).toMatchObject({ huggingfaceToken: '', huggingfaceTokenSet: true });
    expect(JSON.stringify((await api('GET', '/api/settings')).json)).not.toContain('hf_test_token');
  });
});

describe('REST: sessions', () => {
  it('supports create / get / list / patch / clear / compact / state / delete', async () => {
    expect((await api('POST', '/api/sessions', { mode: 'bogus' })).status).toBe(400);
    expect((await api('POST', '/api/sessions', { mode: 'code', workspace: path.join(tmp, 'missing') })).status).toBe(400);

    const created = await api<Session>('POST', '/api/sessions', {
      mode: 'code',
      workspace,
      settings: { model: 'fake:latest', effort: 'high' },
    });
    expect(created.status).toBe(200);
    const session = created.json;
    expect(session).toMatchObject({
      mode: 'code',
      title: 'New session',
      workspace,
      settings: { model: 'fake:latest', effort: 'high', contextWindow: 32768, temperature: null, permissionMode: 'default' },
      messages: [],
    });
    expect((await api('GET', '/api/settings')).json.recentWorkspaces[0]).toBe(workspace);

    const chat = (await api<Session>('POST', '/api/sessions', { mode: 'chat' })).json;
    expect(chat).toMatchObject({ mode: 'chat', title: 'New chat', workspace: null, settings: { model: '' } });

    const list = await api<SessionSummary[]>('GET', '/api/sessions');
    expect(list.json.map((s) => s.id)).toEqual(expect.arrayContaining([session.id, chat.id]));
    const sorted = [...list.json].sort((a, b) => b.updatedAt - a.updatedAt);
    expect(list.json).toEqual(sorted);

    expect((await api('GET', `/api/sessions/${session.id}`)).json.id).toBe(session.id);
    expect((await api('GET', '/api/sessions/s_nope')).status).toBe(404);
    expect((await api('GET', '/api/sessions/..%2F..%2Fsettings')).status).toBe(404);

    const client = await Client.open(port);
    const from = client.events.length;
    const patched = await api<Session>('PATCH', `/api/sessions/${session.id}`, {
      title: '  Renamed  ',
      settings: { permissionMode: 'plan', temperature: 0.2 },
    });
    expect(patched.status).toBe(200);
    expect(patched.json.title).toBe('Renamed');
    expect(patched.json.settings).toMatchObject({ permissionMode: 'plan', temperature: 0.2, effort: 'high' });
    const updatedEvent = await client.waitFor<Ev<'session_updated'>>(
      (e) => e.type === 'session_updated' && e.summary.id === session.id,
      from,
    );
    expect(updatedEvent.summary.title).toBe('Renamed');

    expect((await api('PATCH', `/api/sessions/${session.id}`, { settings: { effort: 'turbo' } })).status).toBe(400);
    expect((await api('PATCH', `/api/sessions/${session.id}`, { workspace: path.join(tmp, 'missing') })).status).toBe(400);
    expect((await api('PATCH', '/api/sessions/s_nope', { title: 'x' })).status).toBe(404);

    const clearFrom = client.events.length;
    const cleared = await api<Session>('POST', `/api/sessions/${session.id}/clear`);
    expect(cleared.status).toBe(200);
    expect(cleared.json.messages).toEqual([]);
    await client.waitFor((e) => e.type === 'messages_replaced' && e.sessionId === session.id, clearFrom);

    const compact = await api('POST', `/api/sessions/${session.id}/compact`);
    expect(compact.status).toBe(400);

    expect((await api('GET', `/api/sessions/${session.id}/state`)).json).toMatchObject({
      sessionId: session.id,
      running: false,
      status: 'idle',
    });

    const deleteFrom = client.events.length;
    expect((await api('DELETE', `/api/sessions/${chat.id}`)).json).toEqual({ ok: true });
    await client.waitFor((e) => e.type === 'session_deleted' && e.sessionId === chat.id, deleteFrom);
    expect((await api('GET', `/api/sessions/${chat.id}`)).status).toBe(404);
    expect((await api('DELETE', `/api/sessions/${chat.id}`)).status).toBe(404);
    expect(fs.existsSync(path.join(dataDir, 'sessions', `${chat.id}.json`))).toBe(false);
    await client.close();
  });

  it('answers unknown API routes with a JSON 404', async () => {
    const res = await api('GET', '/api/does-not-exist');
    expect(res.status).toBe(404);
    expect(res.json.error).toMatch(/Not found/);
  });
});

describe('REST: processes and files', () => {
  it('lists, tails and stops background processes', async () => {
    fake.infos.set('p1', {
      id: 'p1',
      sessionId: 's_proc',
      name: 'dev',
      command: 'npm run dev',
      cwd: workspace,
      status: 'running',
      exitCode: null,
      pid: 1234,
      startedAt: Date.now(),
      endedAt: null,
    });
    fake.outputs.set('p1', 'line1\nline2\nline3');

    expect((await api<ProcessInfo[]>('GET', '/api/processes')).json.map((p) => p.id)).toContain('p1');
    expect((await api('GET', '/api/processes?sessionId=s_proc')).json).toHaveLength(1);
    expect((await api('GET', '/api/processes?sessionId=s_other')).json).toEqual([]);
    expect((await api('GET', '/api/processes/p1/output?tail=2')).json).toEqual({ output: 'line2\nline3' });
    expect((await api('GET', '/api/processes/p9/output')).status).toBe(404);

    const client = await Client.open(port);
    const from = client.events.length;
    const stopped = await api<ProcessInfo>('POST', '/api/processes/p1/stop');
    expect(stopped.status).toBe(200);
    expect(stopped.json).toMatchObject({ id: 'p1', status: 'killed' });
    const event = await client.waitFor<Ev<'processes_updated'>>((e) => e.type === 'processes_updated', from);
    expect(event.processes.find((p) => p.id === 'p1')?.status).toBe('killed');
    expect((await api('POST', '/api/processes/p9/stop')).status).toBe(404);
    await client.close();
    fake.infos.delete('p1');
  });

  it('browses folders', async () => {
    const res = await api('GET', `/api/fs/browse?path=${encodeURIComponent(workspace)}`);
    expect(res.status).toBe(200);
    expect(res.json.path).toBe(workspace);
    expect(res.json.parent).toBe(tmp);
    expect(res.json.entries.map((e: { name: string }) => e.name)).toEqual(['node_modules', 'src']);

    const roots = await api('GET', '/api/fs/browse?path=');
    expect(roots.json.path).toBe('');
    expect(roots.json.entries.length).toBeGreaterThan(0);

    expect((await api('GET', '/api/fs/browse')).json.path).toBe(os.homedir());
    expect((await api('GET', `/api/fs/browse?path=${encodeURIComponent(path.join(tmp, 'missing'))}`)).status).toBe(404);
  });

  it('suggests workspace files for @mentions', async () => {
    const res = await api<{ path: string; isDirectory: boolean }[]>(
      'GET',
      `/api/fs/suggest?workspace=${encodeURIComponent(workspace)}&q=helpers`,
    );
    expect(res.status).toBe(200);
    expect(res.json[0]).toEqual({ path: 'src/utils/helpers.ts', isDirectory: false });
    expect(res.json.some((s) => s.path.includes('node_modules'))).toBe(false);
    expect(res.json.length).toBeLessThanOrEqual(50);

    const all = await api<{ path: string }[]>('GET', `/api/fs/suggest?workspace=${encodeURIComponent(workspace)}&q=`);
    expect(all.json.map((s) => s.path)).toEqual(expect.arrayContaining(['src', 'README.md']));

    expect((await api('GET', '/api/fs/suggest?q=x')).status).toBe(400);
    expect((await api('GET', `/api/fs/suggest?workspace=${encodeURIComponent(path.join(tmp, 'missing'))}`)).status).toBe(400);
  });
});

describe('WebSocket protocol', () => {
  it('sends processes_updated on connect, answers subscribe/ping and reports bad frames', async () => {
    const client = await Client.open(port);
    await client.waitFor((e) => e.type === 'processes_updated');
    client.send({ type: 'subscribe', sessionId: 's_unknown' });
    const state = await client.waitFor<Ev<'session_state'>>((e) => e.type === 'session_state');
    expect(state.state).toMatchObject({ sessionId: 's_unknown', running: false, status: 'idle' });

    client.send({ type: 'ping' });
    await client.waitFor((e) => e.type === 'pong');

    let from = client.events.length;
    client.send('{not json');
    expect(await client.waitFor<Ev<'error'>>((e) => e.type === 'error', from)).toMatchObject({ message: expect.stringMatching(/JSON/) });
    from = client.events.length;
    client.send({ type: 'teleport' });
    expect(await client.waitFor<Ev<'error'>>((e) => e.type === 'error', from)).toMatchObject({ message: expect.stringMatching(/teleport/) });
    from = client.events.length;
    client.send({ type: 'send', text: 'no session id' });
    await client.waitFor((e) => e.type === 'error', from);
    await client.close();
  });

  it('runs a message with permission and question round-trips in the documented order', async () => {
    const session = (await api<Session>('POST', '/api/sessions', { mode: 'code', workspace, settings: { model: 'fake:latest' } })).json;
    fake.agent.runSession = async (ctx, input) => {
      pushUser(ctx, input.text);
      ctx.setStatus('running_tool', 'Run npm test');
      const permission = await ctx.requestPermission(PERMISSION);
      const answer = await ctx.askQuestion({ toolCallId: 'call_2', question: 'Which one?', options: ['a', 'b'] });
      pushAssistant(ctx, `${permission.decision}/${answer}`);
      return { reason: 'completed' };
    };

    const client = await Client.open(port);
    client.send({ type: 'subscribe', sessionId: session.id });
    await client.waitFor((e) => e.type === 'session_state' && e.state.sessionId === session.id);

    const from = client.events.length;
    client.send({ type: 'send', sessionId: session.id, text: 'run the tests' });
    const permState = await client.waitFor<Ev<'session_state'>>(
      (e) => e.type === 'session_state' && e.state.sessionId === session.id && e.state.pendingPermission !== null,
      from,
    );
    const requestId = permState.state.pendingPermission!.requestId;
    client.send({ type: 'permission_response', sessionId: session.id, requestId, decision: 'allow_once' });

    const questionState = await client.waitFor<Ev<'session_state'>>(
      (e) => e.type === 'session_state' && e.state.sessionId === session.id && e.state.pendingQuestion !== null,
      from,
    );
    client.send({
      type: 'question_response',
      sessionId: session.id,
      requestId: questionState.state.pendingQuestion!.requestId,
      answer: 'b',
    });

    const finished = await client.waitFor<Ev<'run_finished'>>((e) => e.type === 'run_finished' && e.sessionId === session.id, from);
    expect(finished).toEqual({ type: 'run_finished', sessionId: session.id, reason: 'completed' });

    const events = client.events.slice(from);
    const iRunning = events.findIndex((e) => e.type === 'session_state' && e.state.running);
    const iUser = events.findIndex((e) => e.type === 'message_added' && e.message.role === 'user');
    const iUpdated = events.findIndex((e) => e.type === 'session_updated' && e.summary.id === session.id);
    const iIdle = events.findLastIndex((e) => e.type === 'session_state' && !e.state.running);
    const iFinished = events.findIndex((e) => e.type === 'run_finished');
    expect((events[iRunning] as Ev<'session_state'>).state.status).toBe('waiting_model');
    expect(iRunning).toBeLessThan(iUser);
    expect(iUser).toBeLessThan(iUpdated);
    expect(iIdle).toBeLessThan(iFinished);
    expect(iFinished).toBe(events.length - 1);

    const saved = (await api<Session>('GET', `/api/sessions/${session.id}`)).json;
    expect(saved.messages.map((m) => m.role)).toEqual(['user', 'assistant']);
    expect((saved.messages[1] as AssistantMessage).content).toBe('allow_once/b');

    const staleFrom = client.events.length;
    client.send({ type: 'permission_response', sessionId: session.id, requestId, decision: 'allow_once' });
    const stale = await client.waitFor<Ev<'error'>>((e) => e.type === 'error', staleFrom);
    expect(stale).toMatchObject({ sessionId: session.id, message: expect.stringMatching(/no longer pending/) });
    await client.close();
  });

  it('reports refused messages as error events', async () => {
    const chat = (await api<Session>('POST', '/api/sessions', { mode: 'chat' })).json;
    const client = await Client.open(port);
    const from = client.events.length;
    client.send({ type: 'send', sessionId: chat.id, text: 'hello' });
    const error = await client.waitFor<Ev<'error'>>((e) => e.type === 'error', from);
    expect(error).toEqual({ type: 'error', sessionId: chat.id, message: 'Choose a model first' });
    expect(client.events.slice(from).some((e) => e.type === 'session_state' && e.state.running)).toBe(false);
    await client.close();
  });

  it('aborts runs and deletes running sessions cleanly', async () => {
    const session = (await api<Session>('POST', '/api/sessions', { mode: 'chat', settings: { model: 'fake:latest' } })).json;
    let abortName: string | null = null;
    fake.agent.runSession = async (ctx, input) => {
      pushUser(ctx, input.text);
      try {
        await ctx.requestPermission(PERMISSION);
      } catch (err) {
        abortName = (err as Error).name;
        return { reason: 'aborted' };
      }
      return { reason: 'completed' };
    };

    const client = await Client.open(port);
    let from = client.events.length;
    client.send({ type: 'send', sessionId: session.id, text: 'first' });
    await client.waitFor((e) => e.type === 'session_state' && e.state.sessionId === session.id && e.state.pendingPermission !== null, from);
    client.send({ type: 'abort', sessionId: session.id });
    const aborted = await client.waitFor<Ev<'run_finished'>>((e) => e.type === 'run_finished' && e.sessionId === session.id, from);
    expect(aborted.reason).toBe('aborted');
    expect(abortName).toBe('AbortError');
    expect((await api('GET', `/api/sessions/${session.id}/state`)).json).toMatchObject({ running: false, status: 'idle' });

    from = client.events.length;
    client.send({ type: 'send', sessionId: session.id, text: 'second' });
    await client.waitFor((e) => e.type === 'session_state' && e.state.sessionId === session.id && e.state.pendingPermission !== null, from);
    expect((await api('POST', `/api/sessions/${session.id}/clear`)).status).toBe(409);
    expect((await api('POST', `/api/sessions/${session.id}/compact`)).status).toBe(409);

    const deleted = await api('DELETE', `/api/sessions/${session.id}`);
    expect(deleted.json).toEqual({ ok: true });
    await client.waitFor((e) => e.type === 'run_finished' && e.sessionId === session.id, from);
    await client.waitFor((e) => e.type === 'session_deleted' && e.sessionId === session.id, from);
    expect(fake.stoppedSessions).toContain(session.id);
    expect((await api('GET', `/api/sessions/${session.id}`)).status).toBe(404);
    await new Promise((r) => setTimeout(r, 400));
    expect(fs.existsSync(path.join(dataDir, 'sessions', `${session.id}.json`))).toBe(false);
    await client.close();
  });
});

describe('persistence across restarts', () => {
  it('reloads sessions, repairs mid-run leftovers and quarantines corrupt files (with another server live)', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {});
    const dir = path.join(tmp, 'restart-data');
    fs.mkdirSync(dir);
    fs.writeFileSync(path.join(dir, 'settings.json'), JSON.stringify({ ollamaUrl: UNREACHABLE_OLLAMA }));

    const first = await startServer({ port: 0, dataDir: dir, staticDir: path.join(tmp, 'no-web-build') });
    const created = await request<Session>(first.port, 'POST', '/api/sessions', { mode: 'chat', settings: { model: 'fake:latest' } });
    const id = created.json.id;
    await first.close();

    const file = path.join(dir, 'sessions', `${id}.json`);
    const stored = JSON.parse(fs.readFileSync(file, 'utf8')) as Session;
    stored.messages.push({
      id: 'm_partial',
      role: 'assistant',
      content: 'half an ans',
      thinking: '',
      toolCalls: [],
      model: 'fake:latest',
      complete: false,
      thinkingMs: null,
      durationMs: null,
      usage: null,
      error: null,
      aborted: false,
      createdAt: Date.now(),
    });
    fs.writeFileSync(file, JSON.stringify(stored));
    fs.writeFileSync(path.join(dir, 'sessions', 's_broken.json'), '{ nope');

    const second = await startServer({ port: 0, dataDir: dir, staticDir: path.join(tmp, 'no-web-build') });
    try {
      const list = await request<SessionSummary[]>(second.port, 'GET', '/api/sessions');
      expect(list.json.map((s) => s.id)).toEqual([id]);
      const session = (await request<Session>(second.port, 'GET', `/api/sessions/${id}`)).json;
      expect(session.messages[0]).toMatchObject({ id: 'm_partial', complete: true, aborted: true });
      expect(fs.existsSync(path.join(dir, 'sessions', 's_broken.json.corrupt'))).toBe(true);
      // The main suite server is still serving.
      expect((await api('GET', '/api/sessions')).status).toBe(200);
    } finally {
      await second.close();
    }
  });
});
