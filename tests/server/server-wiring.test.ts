import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import WebSocket from 'ws';
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';
import type { ClientMessage, ServerEvent, Session, SessionSummary } from '../../src/shared/protocol';

/**
 * Stage 2 server wiring (SPEC-PHASE3 §6): terminals / browser over WS + REST, images route, child-session filter,
 * feature routers, session delete + shutdown cleanup. The terminal and browser managers are replaced by fakes so no
 * shell or browser is started.
 */

const fx = vi.hoisted(() => {
  const PNG_BASE64 = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';
  type Info = Record<string, unknown> & { id: string; sessionId: string };

  const terminals = new Map<string, Info>();
  const outputListeners = new Set<(id: string, data: string) => void>();
  const changeListeners = new Set<(list: Info[]) => void>();
  const notifyChange = () => {
    for (const l of changeListeners) l([...terminals.values()]);
  };
  const terminal = {
    terminals,
    create: vi.fn((opts: Record<string, unknown>) => {
      const info: Info = {
        id: `t${terminals.size + 1}`,
        sessionId: String(opts.sessionId),
        name: opts.name ?? 'Terminal 1',
        cwd: opts.cwd,
        shell: opts.shell,
        pid: 4242,
        status: 'running',
        exitCode: null,
        createdBy: opts.createdBy,
        cols: opts.cols ?? 120,
        rows: opts.rows ?? 32,
        createdAt: Date.now(),
      };
      terminals.set(info.id, info);
      notifyChange();
      return info;
    }),
    write: vi.fn(),
    resize: vi.fn(),
    kill: vi.fn(async (id: string) => {
      terminals.delete(id);
      notifyChange();
    }),
    killAllForSession: vi.fn(async (_sessionId: string) => {}),
    killAll: vi.fn(async () => {}),
    list: vi.fn((sessionId?: string) => [...terminals.values()].filter((t) => !sessionId || t.sessionId === sessionId)),
    get: vi.fn((id: string) => terminals.get(id)),
    getRawBuffer: vi.fn((_id: string) => '\u001b[32mPS C:\\project>\u001b[0m '),
    onOutput(cb: (id: string, data: string) => void) {
      outputListeners.add(cb);
      return () => outputListeners.delete(cb);
    },
    onChange(cb: (list: Info[]) => void) {
      changeListeners.add(cb);
      return () => changeListeners.delete(cb);
    },
    emitOutput(id: string, data: string) {
      for (const l of outputListeners) l(id, data);
    },
  };

  const frameListeners = new Set<(sessionId: string, frame: { data: string; width: number; height: number }) => void>();
  const stateListeners = new Set<(state: Record<string, unknown>) => void>();
  const consoleListeners = new Set<(sessionId: string, entry: Record<string, unknown>) => void>();
  const closedState = (sessionId: string) => ({
    sessionId,
    open: false,
    url: null,
    title: null,
    loading: false,
    tabs: [],
    viewport: { width: 1280, height: 800 },
    consoleErrorCount: 0,
    lastAgentActionAt: null,
    error: null,
  });
  const browser = {
    closedState,
    configure: vi.fn(),
    noteSettings: vi.fn(),
    setWatching: vi.fn(),
    unwatchAll: vi.fn(),
    navigate: vi.fn(async (_sessionId: string, url: string, _opts?: unknown) => ({ url, title: 'App', status: 200 })),
    command: vi.fn(async (_sessionId: string, _cmd: string) => {}),
    input: vi.fn(async (_sessionId: string, _event: unknown) => {}),
    screenshot: vi.fn(async (_sessionId: string) => ({
      data: Buffer.from(PNG_BASE64, 'base64'),
      width: 1,
      height: 1,
      url: 'http://localhost:5173/',
    })),
    getState: vi.fn((sessionId: string) => closedState(sessionId)),
    consoleEntries: vi.fn((_sessionId: string, _opts?: unknown) => [
      { id: 1, level: 'error', text: 'Uncaught TypeError', url: null, line: null, timestamp: 1 },
    ]),
    closeSession: vi.fn(async (_sessionId: string) => {}),
    closeAll: vi.fn(async () => {}),
    onFrame(cb: (sessionId: string, frame: { data: string; width: number; height: number }) => void) {
      frameListeners.add(cb);
      return () => frameListeners.delete(cb);
    },
    onState(cb: (state: Record<string, unknown>) => void) {
      stateListeners.add(cb);
      return () => stateListeners.delete(cb);
    },
    onConsole(cb: (sessionId: string, entry: Record<string, unknown>) => void) {
      consoleListeners.add(cb);
      return () => consoleListeners.delete(cb);
    },
    emitFrame(sessionId: string, frame: { data: string; width: number; height: number }) {
      for (const l of frameListeners) l(sessionId, frame);
    },
    emitState(state: Record<string, unknown>) {
      for (const l of stateListeners) l(state);
    },
    emitConsole(sessionId: string, entry: Record<string, unknown>) {
      for (const l of consoleListeners) l(sessionId, entry);
    },
  };
  return { PNG_BASE64, terminal, browser };
});

vi.mock('../../src/server/terminals/manager', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  terminalManager: fx.terminal,
}));
vi.mock('../../src/server/browser/manager', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  browserManager: fx.browser,
}));

import { startServer } from '../../src/server/app';

// ───────────────────────────── helpers ─────────────────────────────

interface Res<T = any> {
  status: number;
  headers: http.IncomingHttpHeaders;
  body: Buffer;
  json: T;
}

function rawRequest<T = any>(
  port: number,
  method: string,
  pathname: string,
  opts: { headers?: Record<string, string>; body?: unknown } = {},
): Promise<Res<T>> {
  return new Promise((resolve, reject) => {
    const data = opts.body === undefined ? undefined : JSON.stringify(opts.body);
    const headers: Record<string, string> = { ...(opts.headers ?? {}) };
    if (data !== undefined) {
      headers['Content-Type'] = 'application/json';
      headers['Content-Length'] = String(Buffer.byteLength(data));
    }
    const req = http.request({ host: '127.0.0.1', port, method, path: pathname, headers, agent: false }, (res) => {
      const chunks: Buffer[] = [];
      res.on('data', (c: Buffer) => chunks.push(c));
      res.on('end', () => {
        const body = Buffer.concat(chunks);
        let json: any = null;
        try {
          json = JSON.parse(body.toString('utf8'));
        } catch {
          json = null;
        }
        resolve({ status: res.statusCode ?? 0, headers: res.headers, body, json });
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

  send(msg: ClientMessage | Record<string, unknown>): void {
    this.ws.send(JSON.stringify(msg));
  }

  async waitFor<T extends ServerEvent = ServerEvent>(pred: (e: ServerEvent) => boolean, from = 0, timeoutMs = 5000): Promise<T> {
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

  /** Round-trips a ping so every earlier frame and the server's handling of it are done. */
  async settle(): Promise<void> {
    const from = this.events.length;
    this.send({ type: 'ping' });
    await this.waitFor((e) => e.type === 'pong', from);
  }

  since(from: number): ServerEvent[] {
    return this.events.slice(from);
  }

  close(): Promise<void> {
    return new Promise((resolve) => {
      if (this.ws.readyState === WebSocket.CLOSED) return resolve();
      this.ws.once('close', () => resolve());
      this.ws.close();
    });
  }
}

async function waitUntil(pred: () => boolean, timeoutMs = 5000): Promise<void> {
  const start = Date.now();
  while (!pred()) {
    if (Date.now() - start > timeoutMs) throw new Error('condition not met in time');
    await new Promise((r) => setTimeout(r, 10));
  }
}

type Ev<K extends ServerEvent['type']> = Extract<ServerEvent, { type: K }>;

function storedSession(
  id: string,
  workspace: string | null,
  extra: Omit<Partial<Session>, 'origin'> & { origin?: unknown } = {},
): Record<string, unknown> {
  const now = Date.now();
  return {
    id,
    mode: workspace ? 'code' : 'chat',
    title: `Session ${id}`,
    createdAt: now,
    updatedAt: now,
    workspace,
    settings: { model: 'fake:latest', effort: 'medium', contextWindow: 32768, temperature: null, permissionMode: 'default' },
    messages: [],
    todos: [],
    allowRules: [],
    lastUsage: null,
    ...extra,
  };
}

// ───────────────────────────── suite ─────────────────────────────

const UNREACHABLE_OLLAMA = 'http://127.0.0.1:9';
const IMAGE_FILE = 'img_00112233445566aa.png';
const DELETE_IMAGE_FILE = 'img_aabbccddeeff0011.png';
const S_USER = 's_wiring_user';
const S_REINFORCE = 's_wiring_reinforce_child';
const S_COLLECTOR = 's_wiring_collector_child';
const S_BOGUS = 's_wiring_bogus_origin';
const S_DELETE = 's_wiring_delete';

let tmp: string;
let dataDir: string;
let workspace: string;
let port: number;
let closeServer: () => Promise<void>;
const H = { 'X-LocalClaude': '1' };
const api = <T = any>(method: string, pathname: string, body?: unknown) => rawRequest<T>(port, method, pathname, { headers: H, body });

beforeAll(async () => {
  tmp = fs.realpathSync.native(fs.mkdtempSync(path.join(os.tmpdir(), 'lc-wiring-')));
  dataDir = path.join(tmp, 'data');
  workspace = path.join(tmp, 'project');
  fs.mkdirSync(path.join(dataDir, 'sessions'), { recursive: true });
  fs.mkdirSync(path.join(dataDir, 'images'), { recursive: true });
  fs.mkdirSync(workspace, { recursive: true });
  fs.writeFileSync(path.join(dataDir, 'settings.json'), JSON.stringify({ ollamaUrl: UNREACHABLE_OLLAMA }));
  const png = Buffer.from(fx.PNG_BASE64, 'base64');
  fs.writeFileSync(path.join(dataDir, 'images', IMAGE_FILE), png);
  fs.writeFileSync(path.join(dataDir, 'images', DELETE_IMAGE_FILE), png);

  const sessions: Record<string, unknown>[] = [
    storedSession(S_USER, workspace),
    storedSession(S_REINFORCE, workspace, { origin: { kind: 'reinforce', runId: 'run_abc', iteration: 2 } }),
    storedSession(S_COLLECTOR, workspace, { origin: { kind: 'collector', collectorId: 'col_1', datasetId: 'ds_1' } }),
    storedSession(S_BOGUS, null, { origin: { kind: 'somewhere', runId: 'x' } }),
    storedSession(S_DELETE, workspace, {
      messages: [
        {
          id: 'm_1',
          role: 'user',
          content: 'look at this',
          createdAt: 1,
          images: [{ name: 'shot.png', mimeType: 'image/png', dataBase64: '' }],
          imageRefs: [
            {
              id: DELETE_IMAGE_FILE.replace('.png', ''),
              url: `/api/images/${DELETE_IMAGE_FILE}`,
              mimeType: 'image/png',
              width: 1,
              height: 1,
              source: 'user',
              origin: null,
            },
          ],
        },
      ] as never,
    }),
  ];
  for (const s of sessions) fs.writeFileSync(path.join(dataDir, 'sessions', `${s.id}.json`), JSON.stringify(s));

  const server = await startServer({ port: 0, dataDir, staticDir: path.join(tmp, 'no-web-build') });
  port = server.port;
  closeServer = server.close;
});

afterAll(async () => {
  await closeServer?.();
  fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 });
});

describe('sessions: child sessions', () => {
  it('hides sessions with an origin unless includeChildren=1, and still serves them by id', async () => {
    const list = await api<SessionSummary[]>('GET', '/api/sessions');
    expect(list.status).toBe(200);
    const ids = list.json.map((s) => s.id);
    expect(ids).toEqual(expect.arrayContaining([S_USER, S_BOGUS, S_DELETE]));
    expect(ids).not.toContain(S_REINFORCE);
    expect(ids).not.toContain(S_COLLECTOR);

    const all = await api<SessionSummary[]>('GET', '/api/sessions?includeChildren=1');
    const byId = new Map(all.json.map((s) => [s.id, s]));
    expect(byId.get(S_REINFORCE)?.origin).toEqual({ kind: 'reinforce', runId: 'run_abc', iteration: 2 });
    expect(byId.get(S_COLLECTOR)?.origin).toEqual({ kind: 'collector', collectorId: 'col_1', datasetId: 'ds_1' });
    expect(byId.get(S_BOGUS)?.origin).toBeUndefined();

    const child = await api<Session>('GET', `/api/sessions/${S_COLLECTOR}?includeChildren=1`);
    expect(child.status).toBe(200);
    expect(child.json.origin).toEqual({ kind: 'collector', collectorId: 'col_1', datasetId: 'ds_1' });
  });
});

describe('REST: images, about, feature routers', () => {
  it('serves stored images without the client header, with strict names and host/origin checks', async () => {
    const ok = await rawRequest(port, 'GET', `/api/images/${IMAGE_FILE}`);
    expect(ok.status).toBe(200);
    expect(ok.headers['content-type']).toMatch(/^image\/png/);
    expect(ok.headers['cache-control']).toBe('private, max-age=31536000, immutable');
    expect(ok.headers['cross-origin-resource-policy']).toBe('same-origin');
    expect(ok.body.equals(Buffer.from(fx.PNG_BASE64, 'base64'))).toBe(true);

    for (const bad of ['..%2Fsettings.json', 'settings.json', 'img_ffffffffffffffff.png', 'img_0011.png', `${IMAGE_FILE}.txt`, 'img_00112233445566aa.svg']) {
      const res = await rawRequest(port, 'GET', `/api/images/${bad}`);
      expect(res.status, bad).toBe(404);
    }
    expect((await rawRequest(port, 'GET', `/api/images/${IMAGE_FILE}`, { headers: { Host: 'evil.example:80' } })).status).toBe(403);
    expect((await rawRequest(port, 'GET', `/api/images/${IMAGE_FILE}`, { headers: { Origin: 'http://evil.example' } })).status).toBe(403);
    expect((await rawRequest(port, 'GET', `/api/images/${IMAGE_FILE}`, { headers: { Origin: `http://localhost:${port}` } })).status).toBe(200);
    // every other API route still needs the header
    expect((await rawRequest(port, 'GET', '/api/sessions')).status).toBe(403);
  });

  it('answers GET /api/about', async () => {
    const pkg = JSON.parse(fs.readFileSync(path.resolve(__dirname, '../../package.json'), 'utf8')) as { version: string };
    const about = await api('GET', '/api/about');
    expect(about.status).toBe(200);
    expect(about.json).toEqual({
      name: 'Somnus AI DevTool',
      version: pkg.version,
      dataDir,
      platform: process.platform,
      arch: process.arch,
      nodeVersion: process.versions.node,
      electronVersion: null,
    });
  });

  it('mounts the Reinforce and Train routers under /api', async () => {
    const reinforce = await api('GET', '/api/reinforce');
    expect(reinforce.status).toBe(200);
    expect(Array.isArray(reinforce.json)).toBe(true);
    for (const route of ['/api/training/datasets', '/api/training/jobs', '/api/training/collectors']) {
      const res = await api('GET', route);
      expect(res.status, route).toBe(200);
      expect(Array.isArray(res.json), route).toBe(true);
    }
    expect((await api('GET', '/api/training/nope')).status).toBe(404);
  });
});

describe('terminals', () => {
  it('creates, feeds, resizes and closes terminals over WS and serves them over REST', async () => {
    const settings = (await api('GET', '/api/settings')).json as { shell: string };
    const client = await Client.open(port);
    let from = client.events.length;

    client.send({ type: 'terminal_create', sessionId: S_USER, name: '  Dev   server ', cols: 100, rows: 30 });
    const created = await client.waitFor<Ev<'terminals_updated'>>((e) => e.type === 'terminals_updated' && e.terminals.length === 1, from);
    expect(fx.terminal.create).toHaveBeenCalledWith({
      sessionId: S_USER,
      cwd: workspace,
      shell: settings.shell,
      name: 'Dev server',
      cols: 100,
      rows: 30,
      createdBy: 'user',
    });
    const id = created.terminals[0].id;

    from = client.events.length;
    client.send({ type: 'terminal_create', sessionId: 's_missing' });
    const err = await client.waitFor<Ev<'error'>>((e) => e.type === 'error', from);
    expect(err).toEqual({ type: 'error', sessionId: 's_missing', message: 'Session not found.' });

    expect((await api('GET', `/api/terminals?sessionId=${S_USER}`)).json.map((t: { id: string }) => t.id)).toEqual([id]);
    expect((await api('GET', '/api/terminals?sessionId=s_other')).json).toEqual([]);
    expect((await api('GET', `/api/terminals/${id}/buffer`)).json).toEqual({ data: '\u001b[32mPS C:\\project>\u001b[0m ' });
    expect((await api('GET', '/api/terminals/t999/buffer')).status).toBe(404);
    expect((await api('GET', '/api/terminals/..%2Fx/buffer')).status).toBe(404);

    client.send({ type: 'terminal_input', terminalId: id, data: 'npm run dev\r' });
    client.send({ type: 'terminal_resize', terminalId: id, cols: 90, rows: 20 });
    from = client.events.length;
    client.send({ type: 'terminal_resize', terminalId: id, cols: 'wide', rows: 20 });
    await client.settle();
    expect(fx.terminal.write).toHaveBeenCalledWith(id, 'npm run dev\r');
    expect(fx.terminal.resize).toHaveBeenCalledWith(id, 90, 20);
    expect(client.since(from).some((e) => e.type === 'error' && /cols and rows/.test(e.message))).toBe(true);

    // output of this server's terminals is broadcast; terminals of sessions it doesn't know are not
    fx.terminal.terminals.set('t77', { id: 't77', sessionId: 's_foreign_server' });
    from = client.events.length;
    fx.terminal.emitOutput(id, 'ready on :5173');
    fx.terminal.emitOutput('t77', 'not yours');
    await client.settle();
    const outputs = client.since(from).filter((e): e is Ev<'terminal_output'> => e.type === 'terminal_output');
    expect(outputs).toEqual([{ type: 'terminal_output', terminalId: id, data: 'ready on :5173' }]);
    fx.terminal.terminals.delete('t77');

    from = client.events.length;
    client.send({ type: 'terminal_close', terminalId: id });
    await client.waitFor((e) => e.type === 'terminals_updated' && e.terminals.length === 0, from);
    expect(fx.terminal.kill).toHaveBeenCalledWith(id);
    await client.close();
  });
});

describe('browser', () => {
  it('sends screencast frames only to watching connections and unwatches on disconnect', async () => {
    const a = await Client.open(port);
    const b = await Client.open(port);
    a.send({ type: 'browser_watch', sessionId: S_USER, watching: true });
    await a.settle();
    const watchCall = fx.browser.setWatching.mock.calls.find((c) => c[0] === S_USER && c[2] === true);
    expect(watchCall).toBeDefined();
    const clientA = watchCall![1] as string;
    expect(clientA).toMatch(/^c\d+$/);

    let fromA = a.events.length;
    let fromB = b.events.length;
    fx.browser.emitFrame(S_USER, { data: 'AAAA', width: 1280, height: 800 });
    fx.browser.emitState({ ...fx.browser.closedState(S_USER), open: true, url: 'http://localhost:5173/' });
    fx.browser.emitState({ ...fx.browser.closedState('s_foreign_server'), open: true });
    fx.browser.emitConsole(S_USER, { id: 2, level: 'error', text: 'boom', url: null, line: null, timestamp: 2 });
    await a.settle();
    await b.settle();
    expect(a.since(fromA).filter((e) => e.type === 'browser_frame')).toEqual([
      { type: 'browser_frame', sessionId: S_USER, data: 'AAAA', width: 1280, height: 800 },
    ]);
    expect(b.since(fromB).some((e) => e.type === 'browser_frame')).toBe(false);
    for (const c of [a.since(fromA), b.since(fromB)]) {
      const states = c.filter((e): e is Ev<'browser_state'> => e.type === 'browser_state');
      expect(states.map((s) => s.state.sessionId)).toEqual([S_USER]);
      expect(c.filter((e) => e.type === 'browser_console')).toHaveLength(1);
    }

    fromB = b.events.length;
    b.send({ type: 'browser_watch', sessionId: S_USER, watching: 'yes' });
    await b.settle();
    expect(b.since(fromB).some((e) => e.type === 'error' && /watching must be/.test(e.message))).toBe(true);

    await a.close();
    await waitUntil(() => fx.browser.unwatchAll.mock.calls.some((c) => c[0] === clientA));
    fromB = b.events.length;
    fx.browser.emitFrame(S_USER, { data: 'BBBB', width: 1280, height: 800 });
    await b.settle();
    expect(b.since(fromB).some((e) => e.type === 'browser_frame')).toBe(false);
    await b.close();
  });

  it('handles navigate, commands, screenshots and input; serves GET /api/browser/:sessionId', async () => {
    const client = await Client.open(port);
    let from = client.events.length;
    client.send({ type: 'browser_navigate', sessionId: S_USER, url: ' index.html ' });
    await client.settle();
    expect(fx.browser.navigate).toHaveBeenCalledWith(S_USER, 'index.html', { base: workspace });

    fx.browser.navigate.mockRejectedValueOnce(new Error('Could not open http://localhost:1/: connection refused'));
    client.send({ type: 'browser_navigate', sessionId: S_USER, url: 'http://localhost:1/' });
    const navError = await client.waitFor<Ev<'error'>>((e) => e.type === 'error', from);
    expect(navError).toEqual({ type: 'error', sessionId: S_USER, message: 'Could not open http://localhost:1/: connection refused' });

    client.send({ type: 'browser_command', sessionId: S_USER, command: 'reload' });
    await client.settle();
    expect(fx.browser.command).toHaveBeenCalledWith(S_USER, 'reload');

    from = client.events.length;
    client.send({ type: 'browser_command', sessionId: S_USER, command: 'print' });
    await client.waitFor((e) => e.type === 'error' && /command must be/.test(e.message), from);

    from = client.events.length;
    client.send({ type: 'browser_command', sessionId: S_USER, command: 'screenshot' });
    const shot = await client.waitFor<Ev<'browser_screenshot'>>((e) => e.type === 'browser_screenshot', from);
    expect(shot.sessionId).toBe(S_USER);
    expect(shot.image).toMatchObject({ mimeType: 'image/png', width: 1, height: 1, source: 'browser', origin: 'http://localhost:5173/' });
    expect(shot.image.url).toMatch(/^\/api\/images\/img_[a-f0-9]{16}\.png$/);
    expect((await rawRequest(port, 'GET', shot.image.url)).status).toBe(200);

    fx.browser.screenshot.mockRejectedValueOnce(new Error('No page is open in the browser.'));
    from = client.events.length;
    client.send({ type: 'browser_command', sessionId: S_USER, command: 'screenshot' });
    expect(await client.waitFor<Ev<'error'>>((e) => e.type === 'error', from)).toEqual({
      type: 'error',
      sessionId: S_USER,
      message: 'No page is open in the browser.',
    });

    client.send({ type: 'browser_input', sessionId: S_USER, event: { type: 'text', text: 'hello' } });
    await client.settle();
    expect(fx.browser.input).toHaveBeenCalledWith(S_USER, { type: 'text', text: 'hello' });

    from = client.events.length;
    fx.browser.input.mockRejectedValueOnce(new Error('page closed'));
    client.send({ type: 'browser_input', sessionId: S_USER, event: { type: 'mouse', action: 'move', x: 1, y: 1, button: 'left', clickCount: 0 } });
    client.send({ type: 'browser_input', sessionId: S_USER, event: { type: 'teleport' } });
    await client.settle();
    const errors = client.since(from).filter((e): e is Ev<'error'> => e.type === 'error');
    expect(errors.map((e) => e.message)).toEqual(['Invalid "browser_input": event must be a mouse, wheel, key or text event.']);

    const info = await api('GET', `/api/browser/${S_USER}`);
    expect(info.status).toBe(200);
    expect(info.json.state).toMatchObject({ sessionId: S_USER, open: false });
    expect(info.json.console).toHaveLength(1);
    expect(fx.browser.consoleEntries).toHaveBeenLastCalledWith(S_USER, { level: 'all' });
    expect((await api('GET', '/api/browser/..%2F..')).status).toBe(404);
    await client.close();
  });
});

describe('run control and cleanup', () => {
  it('handles force_stop without an error', async () => {
    const client = await Client.open(port);
    const from = client.events.length;
    client.send({ type: 'force_stop', sessionId: S_USER });
    await client.settle();
    expect(client.since(from).filter((e) => e.type === 'error')).toEqual([]);
    await client.close();
  });

  it('deleting a session stops its terminals and browser and removes its stored images', async () => {
    const image = path.join(dataDir, 'images', DELETE_IMAGE_FILE);
    expect(fs.existsSync(image)).toBe(true);
    const res = await api('DELETE', `/api/sessions/${S_DELETE}`);
    expect(res.json).toEqual({ ok: true });
    expect(fx.terminal.killAllForSession).toHaveBeenCalledWith(S_DELETE);
    expect(fx.browser.closeSession).toHaveBeenCalledWith(S_DELETE);
    expect(fs.existsSync(image)).toBe(false);
    expect(fs.existsSync(path.join(dataDir, 'images', IMAGE_FILE))).toBe(true);
  });

  it('closing the last server stops every terminal and browser', async () => {
    fx.terminal.killAll.mockClear();
    fx.browser.closeAll.mockClear();
    await closeServer();
    expect(fx.terminal.killAll).toHaveBeenCalledTimes(1);
    expect(fx.browser.closeAll).toHaveBeenCalledTimes(1);
  });
});
