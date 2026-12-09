import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import WebSocket from 'ws';
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';
import type { ServerEvent } from '../../src/shared/protocol';

vi.mock('../../src/server/agent/loop', () => ({
  runSession: async () => ({ reason: 'completed' }),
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
      throw new Error('not used');
    },
    list: () => [],
    get: () => undefined,
    readOutput: () => '',
    waitFor: async () => 'exited',
    stop: async () => undefined,
    stopAllForSession: async () => {},
    stopAll: async () => {},
    onChange: () => () => {},
  },
}));

import { startServer } from '../../src/server/app';
import { hostnameFromHostHeader, isAllowedHost, isAllowedOrigin, isOwnServerUrl, isSameOriginRequest, registerOwnPort } from '../../src/server/security';

interface RawResponse {
  status: number;
  headers: http.IncomingHttpHeaders;
  text: string;
  json: any;
}

function request(
  port: number,
  opts: { method?: string; path: string; headers?: Record<string, string>; body?: string },
): Promise<RawResponse> {
  return new Promise((resolve, reject) => {
    const headers: Record<string, string> = { ...(opts.headers ?? {}) };
    if (opts.body !== undefined) {
      headers['Content-Type'] ??= 'application/json';
      headers['Content-Length'] = String(Buffer.byteLength(opts.body));
    }
    const req = http.request(
      { host: '127.0.0.1', port, method: opts.method ?? 'GET', path: opts.path, headers, agent: false },
      (res) => {
        const chunks: Buffer[] = [];
        res.on('data', (c: Buffer) => chunks.push(c));
        res.on('end', () => {
          const text = Buffer.concat(chunks).toString('utf8');
          let json: any = null;
          try {
            json = JSON.parse(text);
          } catch {
            json = null;
          }
          resolve({ status: res.statusCode ?? 0, headers: res.headers, text, json });
        });
        res.on('error', reject);
      },
    );
    req.on('error', reject);
    req.end(opts.body);
  });
}

/** Resolves with the HTTP status of a rejected upgrade, or 101 when the connection opened. */
function upgradeStatus(url: string, options: WebSocket.ClientOptions = {}): Promise<number> {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(url, options);
    ws.on('unexpected-response', (req: http.ClientRequest, res: http.IncomingMessage) => {
      resolve(res.statusCode ?? 0);
      res.resume();
      req.destroy();
    });
    ws.on('open', () => {
      resolve(101);
      ws.close();
    });
    ws.on('error', (err) => reject(err));
  });
}

function openClient(url: string, options: WebSocket.ClientOptions = {}): Promise<{ ws: WebSocket; events: ServerEvent[] }> {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(url, options);
    const events: ServerEvent[] = [];
    ws.on('message', (data) => events.push(JSON.parse(String(data)) as ServerEvent));
    ws.once('open', () => resolve({ ws, events }));
    ws.once('error', reject);
  });
}

async function until<T>(fn: () => T | null | undefined | false, timeoutMs = 3000): Promise<T> {
  const start = Date.now();
  for (;;) {
    const value = fn();
    if (value) return value;
    if (Date.now() - start > timeoutMs) throw new Error('condition not met in time');
    await new Promise((r) => setTimeout(r, 5));
  }
}

describe('security helpers', () => {
  it('parses Host headers', () => {
    expect(hostnameFromHostHeader('127.0.0.1:3737')).toBe('127.0.0.1');
    expect(hostnameFromHostHeader('LOCALHOST')).toBe('localhost');
    expect(hostnameFromHostHeader('[::1]:80')).toBe('[::1]');
    expect(hostnameFromHostHeader('[::1]junk')).toBeNull();
    expect(hostnameFromHostHeader('')).toBeNull();
    expect(hostnameFromHostHeader(undefined)).toBeNull();
    expect(hostnameFromHostHeader('user@evil.com')).toBeNull();
  });

  it.each([
    ['127.0.0.1:3737', true],
    ['localhost', true],
    ['localhost:5173', true],
    ['[::1]:3737', true],
    ['evil.com', false],
    ['127.0.0.1.evil.com:3737', false],
    ['localhost.evil.com', false],
    ['0.0.0.0:3737', false],
    ['192.168.1.10:3737', false],
    [undefined, false],
  ])('isAllowedHost(%s) = %s', (host, expected) => {
    expect(isAllowedHost(host)).toBe(expected);
  });

  it.each([
    [undefined, true],
    ['http://127.0.0.1:3737', true],
    ['http://localhost:5173', true],
    ['https://localhost', true],
    ['http://[::1]:3737', true],
    ['null', false],
    ['file://', false],
    ['file:///C:/index.html', false],
    ['http://evil.com', false],
    ['http://localhost.evil.com', false],
    ['chrome-extension://abc', false],
    ['', false],
    ['not a url', false],
  ])('isAllowedOrigin(%s) = %s', (origin, expected) => {
    expect(isAllowedOrigin(origin)).toBe(expected);
  });

  it.each([
    [undefined, '127.0.0.1:3737', true],
    ['http://127.0.0.1:3737', '127.0.0.1:3737', true],
    ['http://localhost:3737', '127.0.0.1:3737', true],
    ['http://localhost:5173', 'localhost:5173', true],
    ['http://localhost', 'localhost:80', true],
    ['http://localhost:5173', '127.0.0.1:3737', false],
    ['http://127.0.0.1:8080', '127.0.0.1:3737', false],
    ['http://evil.com:3737', '127.0.0.1:3737', false],
    ['http://127.0.0.1:3737', 'evil.com:3737', false],
  ])('isSameOriginRequest(%s, %s) = %s', (origin, host, expected) => {
    expect(isSameOriginRequest(origin, host)).toBe(expected);
  });

  it('recognises URLs of the app itself only while that port is served', () => {
    expect(isOwnServerUrl('http://127.0.0.1:4555/api/settings')).toBe(false);
    const unregister = registerOwnPort(4555);
    try {
      for (const u of ['http://127.0.0.1:4555/api/settings', 'http://localhost:4555/', 'http://[::1]:4555/x', 'ws://127.0.0.1:4555/ws', 'http://127.0.0.2:4555/']) {
        expect(isOwnServerUrl(u), u).toBe(true);
      }
      for (const u of ['http://127.0.0.1:4556/', 'http://example.com:4555/', 'file:///C:/x.html', 'not a url']) {
        expect(isOwnServerUrl(u), u).toBe(false);
      }
    } finally {
      unregister();
    }
    expect(isOwnServerUrl('http://127.0.0.1:4555/')).toBe(false);
  });
});

describe('server security', () => {
  let tmp: string;
  let port: number;
  let close: () => Promise<void>;
  let fakeOllama: http.Server;

  beforeAll(async () => {
    fakeOllama = http.createServer((req, res) => {
      res.setHeader('Content-Type', 'application/json');
      if (req.url === '/api/version') res.end(JSON.stringify({ version: '0.34.0' }));
      else if (req.url === '/api/tags') res.end(JSON.stringify({ models: [] }));
      else {
        res.statusCode = 404;
        res.end(JSON.stringify({ error: 'not found' }));
      }
    });
    await new Promise<void>((resolve) => fakeOllama.listen(0, '127.0.0.1', resolve));
    const ollamaPort = (fakeOllama.address() as { port: number }).port;

    tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-sec-'));
    fs.writeFileSync(path.join(tmp, 'settings.json'), JSON.stringify({ ollamaUrl: `http://127.0.0.1:${ollamaPort}` }));
    const server = await startServer({ port: 0, dataDir: tmp, staticDir: path.join(tmp, 'no-web-build') });
    port = server.port;
    close = server.close;
    expect(server.url).toBe(`http://127.0.0.1:${port}`);
  });

  afterAll(async () => {
    await close?.();
    await new Promise<void>((resolve) => fakeOllama.close(() => resolve()));
    fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 });
  });

  it('refuses to bind a non-loopback interface', async () => {
    await expect(startServer({ port: 0, host: '0.0.0.0', dataDir: tmp })).rejects.toThrow(/Refusing/);
  });

  it('rejects requests with a foreign Host header (DNS rebinding)', async () => {
    for (const host of ['evil.com', `evil.com:${port}`, `127.0.0.1.evil.com:${port}`, `192.168.0.5:${port}`]) {
      const status = await request(port, { path: '/api/status', headers: { Host: host } });
      expect(status.status, host).toBe(403);
      const api = await request(port, { path: '/api/sessions', headers: { Host: host, 'X-LocalClaude': '1' } });
      expect(api.status, host).toBe(403);
      const page = await request(port, { path: '/', headers: { Host: host } });
      expect(page.status, host).toBe(403);
    }
  });

  it('accepts loopback Host headers', async () => {
    for (const host of [`127.0.0.1:${port}`, `localhost:${port}`, `[::1]:${port}`, 'localhost']) {
      const res = await request(port, { path: '/api/status', headers: { Host: host } });
      expect(res.status, host).toBe(200);
    }
  });

  it('serves GET /api/status without the client header', async () => {
    const res = await request(port, { path: '/api/status' });
    expect(res.status).toBe(200);
    expect(res.json).toMatchObject({ ok: true, version: '0.34.0', error: null });
    expect(res.headers['access-control-allow-origin']).toBeUndefined();
    expect(res.headers['x-frame-options']).toBe('DENY');
    expect(res.headers['x-powered-by']).toBeUndefined();
  });

  it('requires X-LocalClaude: 1 on every other /api request', async () => {
    const cases: { method: string; path: string; body?: string }[] = [
      { method: 'GET', path: '/api/sessions' },
      { method: 'GET', path: '/api/settings' },
      { method: 'PUT', path: '/api/settings', body: '{"theme":"light"}' },
      { method: 'POST', path: '/api/sessions', body: '{"mode":"chat"}' },
      { method: 'POST', path: '/api/status' },
      { method: 'GET', path: '/api/fs/browse' },
      { method: 'GET', path: '/API/SESSIONS' },
      { method: 'GET', path: '/api/nonexistent' },
    ];
    for (const c of cases) {
      const res = await request(port, c);
      expect(res.status, `${c.method} ${c.path}`).toBe(403);
      expect(res.json?.error).toMatch(/X-LocalClaude/);
    }
    const wrongValue = await request(port, { path: '/api/sessions', headers: { 'X-LocalClaude': '0' } });
    expect(wrongValue.status).toBe(403);
    const ok = await request(port, { path: '/api/sessions', headers: { 'X-LocalClaude': '1' } });
    expect(ok.status).toBe(200);
    expect(ok.json).toEqual([]);
    const settings = await request(port, { path: '/api/settings', headers: { 'X-LocalClaude': '1' } });
    expect(settings.json.theme).toBe('dark');
  });

  it('never approves CORS preflights and rejects foreign origins', async () => {
    const preflight = await request(port, {
      method: 'OPTIONS',
      path: '/api/sessions',
      headers: {
        Origin: 'http://evil.com',
        'Access-Control-Request-Method': 'POST',
        'Access-Control-Request-Headers': 'x-localclaude,content-type',
      },
    });
    expect(preflight.status).toBe(403);
    expect(preflight.headers['access-control-allow-origin']).toBeUndefined();
    expect(preflight.headers['access-control-allow-headers']).toBeUndefined();

    const foreign = await request(port, {
      method: 'POST',
      path: '/api/sessions',
      headers: { Origin: 'http://evil.com', 'X-LocalClaude': '1' },
      body: '{"mode":"chat"}',
    });
    expect(foreign.status).toBe(403);

    const otherLocalPage = await request(port, {
      method: 'POST',
      path: '/api/sessions',
      headers: { Origin: 'http://localhost:5173', 'X-LocalClaude': '1' },
      body: '{"mode":"chat"}',
    });
    expect(otherLocalPage.status).toBe(403);

    const local = await request(port, {
      method: 'POST',
      path: '/api/sessions',
      headers: { Origin: `http://localhost:${port}`, 'X-LocalClaude': '1' },
      body: '{"mode":"chat"}',
    });
    expect(local.status).toBe(200);
    expect(local.json).toMatchObject({ mode: 'chat', title: 'New chat' });
  });

  it('serves Guide videos with range requests, and nothing else from that route', async () => {
    const ok = await request(port, { path: '/api/guide-media/somnus-tour.webm', headers: { Range: 'bytes=0-99' } });
    expect(ok.status).toBe(206);
    expect(ok.headers['content-range']).toMatch(/^bytes 0-99\//);
    expect((await request(port, { path: '/api/guide-media/..%2Fpackage.json' })).status).toBe(404);
    expect((await request(port, { path: '/api/guide-media/missing.webm' })).status).toBe(404);
    const foreign = await request(port, { path: '/api/guide-media/somnus-tour.webm', headers: { Origin: 'http://evil.com', Range: 'bytes=0-9' } });
    expect(foreign.status).toBe(403);
  });

  it('returns JSON errors for malformed bodies', async () => {
    const res = await request(port, {
      method: 'POST',
      path: '/api/sessions',
      headers: { 'X-LocalClaude': '1' },
      body: '{"mode": ',
    });
    expect(res.status).toBe(400);
    expect(res.json).toEqual({ error: 'Invalid JSON in request body.' });
  });

  it('serves a build hint when the web UI is not built', async () => {
    const res = await request(port, { path: '/', headers: { Accept: 'text/html' } });
    expect(res.status).toBe(200);
    expect(res.text).toContain('npm run build');
    const missingAsset = await request(port, { path: '/assets/app.js' });
    expect(missingAsset.status).toBe(404);
  });

  it('rejects WebSocket upgrades with a foreign Origin or Host', async () => {
    const url = `ws://127.0.0.1:${port}/ws`;
    expect(await upgradeStatus(url, { origin: 'http://evil.com' })).toBe(403);
    expect(await upgradeStatus(url, { origin: 'null' })).toBe(403);
    expect(await upgradeStatus(url, { origin: 'file://' })).toBe(403);
    // another local web page (a dev server on another port) is a different origin: no WebSocket, no terminals
    expect(await upgradeStatus(url, { origin: 'http://localhost:5173' })).toBe(403);
    expect(await upgradeStatus(url, { headers: { Host: 'evil.com' } })).toBe(403);
    expect(await upgradeStatus(`ws://127.0.0.1:${port}/other`)).toBe(404);
  });

  it('accepts local WebSocket connections and answers subscribe with session_state', async () => {
    const url = `ws://127.0.0.1:${port}/ws`;
    expect(await upgradeStatus(url, { origin: `http://127.0.0.1:${port}` })).toBe(101);
    const { ws, events } = await openClient(url, { origin: `http://localhost:${port}` });
    await until(() => events.find((e) => e.type === 'processes_updated'));
    ws.send(JSON.stringify({ type: 'subscribe', sessionId: 's_abc' }));
    const state = await until(() => events.find((e) => e.type === 'session_state'));
    expect(state).toEqual({
      type: 'session_state',
      state: {
        sessionId: 's_abc',
        running: false,
        status: 'idle',
        statusDetail: null,
        pendingPermission: null,
        pendingQuestion: null,
        startedAt: null,
      },
    });
    ws.close();
  });
});
