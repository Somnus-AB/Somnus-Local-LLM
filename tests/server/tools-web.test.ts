import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type { GlobalSettings, TodoItem, ToolDisplay } from '../../src/shared/protocol';
import type { ToolContext } from '../../src/server/tools/types';
import { htmlToText, httpRequestTool, isLocalHostname, normalizeRequestUrl } from '../../src/server/tools/web';

const SETTINGS: GlobalSettings = {
  ollamaUrl: 'http://127.0.0.1:11434',
  defaultChatModel: null,
  defaultCodeModel: null,
  defaultEffort: 'medium',
  defaultContextWindow: 32768,
  defaultPermissionMode: 'default',
  keepAlive: '30m',
  maxAgentTurns: 50,
  autoCompact: true,
  compactThreshold: 0.8,
  commandTimeoutMs: 120000,
  theme: 'system',
  recentWorkspaces: [],
  chatSystemPrompt: '',
  codeSystemPrompt: '',
  shell: 'powershell',
  visionModel: null,
  autoVisionRouting: true,
  enableTerminalTools: true,
  enableBrowserTools: true,
  enableVisionTools: true,
  enableMcpTools: true,
  browserChannel: 'auto',
  browserExecutablePath: '',
  browserHeadless: true,
  browserViewport: { width: 1280, height: 800 },
  followAgentPanels: true,
  huggingfaceToken: '',
  huggingfaceTokenSet: false,
  trainingDevice: 'auto',
};

function makeCtx(overrides: Partial<ToolContext> = {}): ToolContext {
  return {
    sessionId: 'sess-web',
    workspace: process.cwd(),
    signal: new AbortController().signal,
    settings: SETTINGS,
    onOutput() {},
    askUser: async () => '',
    setTodos(_todos: TodoItem[]) {},
    maxOutputChars: 20000,
    ...overrides,
  };
}

let server: http.Server;
let base: string;
let port: number;

beforeAll(async () => {
  server = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on('data', (c: Buffer) => chunks.push(c));
    req.on('end', () => {
      const body = Buffer.concat(chunks).toString('utf8');
      switch (req.url) {
        case '/json':
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ a: 1, list: [1, 2], nested: { ok: true } }));
          break;
        case '/html':
          res.setHeader('Content-Type', 'text/html; charset=utf-8');
          res.end(
            '<!doctype html><html><head><title>Test Page</title><style>body{color:red}</style>' +
              '<script>var secret = "hidden-value";</script></head><body><h1>Hello &amp; welcome</h1>' +
              '<p>First   paragraph.</p><ul><li>One</li><li>Two</li></ul><p>caf&eacute; &#169; &#x2713;</p></body></html>',
          );
          break;
        case '/echo':
          res.setHeader('Content-Type', 'application/json');
          res.end(
            JSON.stringify({
              method: req.method,
              contentType: req.headers['content-type'] ?? null,
              custom: req.headers['x-custom'] ?? null,
              body,
            }),
          );
          break;
        case '/missing':
          res.statusCode = 404;
          res.setHeader('Content-Type', 'text/plain');
          res.end('not here');
          break;
        case '/redirect':
          res.statusCode = 302;
          res.setHeader('Location', '/json');
          res.end();
          break;
        case '/binary':
          res.setHeader('Content-Type', 'image/png');
          res.end(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0, 0, 0, 1]));
          break;
        case '/slow':
          // never responds
          break;
        default:
          res.setHeader('Content-Type', 'text/plain');
          res.end('plain text');
      }
    });
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
  port = (server.address() as AddressInfo).port;
  base = `http://127.0.0.1:${port}`;
});

afterAll(async () => {
  server.closeAllConnections();
  await new Promise<void>((resolve) => server.close(() => resolve()));
});

describe('http_request', () => {
  it('pretty-prints JSON and reports status and content type', async () => {
    const r = await httpRequestTool.execute({ url: `${base}/json` }, makeCtx());
    expect(r.isError).toBeFalsy();
    expect(r.content).toMatch(/^HTTP 200 OK\nContent-Type: application\/json/);
    expect(r.content).toContain('{\n  "a": 1,\n  "list": [\n    1,\n    2\n  ]');
    const display = r.display as Extract<ToolDisplay, { kind: 'http' }>;
    expect(display).toMatchObject({ kind: 'http', method: 'GET', status: 200, contentType: 'application/json' });
    expect(display.durationMs).toBeGreaterThanOrEqual(0);
  });

  it('converts HTML to readable text without scripts or styles', async () => {
    const r = await httpRequestTool.execute({ url: `${base}/html` }, makeCtx());
    expect(r.content).toContain('Title: Test Page');
    expect(r.content).toContain('Hello & welcome');
    expect(r.content).toContain('First paragraph.');
    expect(r.content).toContain('- One');
    expect(r.content).toContain('café © ✓');
    expect(r.content).not.toContain('hidden-value');
    expect(r.content).not.toContain('color:red');
    expect(r.content).not.toContain('<p>');
  });

  it('sends JSON bodies and custom headers', async () => {
    const r = await httpRequestTool.execute(
      { url: `${base}/echo`, method: 'post', body: '{"name": "test"}', headers: { 'X-Custom': 'abc' } },
      makeCtx(),
    );
    expect(r.content).toContain('"method": "POST"');
    expect(r.content).toContain('"contentType": "application/json"');
    expect(r.content).toContain('"custom": "abc"');
    expect(r.content).toContain('"body": "{\\"name\\": \\"test\\"}"');
    const objectBody = await httpRequestTool.execute({ url: `${base}/echo`, method: 'PUT', body: { x: 1 } }, makeCtx());
    expect(objectBody.content).toContain('"body": "{\\"x\\":1}"');
  });

  it('returns non-2xx responses as normal results', async () => {
    const r = await httpRequestTool.execute({ url: `${base}/missing` }, makeCtx());
    expect(r.isError).toBeFalsy();
    expect(r.content).toMatch(/^HTTP 404 Not Found/);
    expect(r.content).toContain('not here');
  });

  it('follows redirects and describes binary bodies', async () => {
    const redirected = await httpRequestTool.execute({ url: `${base}/redirect` }, makeCtx());
    expect(redirected.content).toContain('Final URL (after redirects)');
    expect(redirected.content).toContain('"a": 1');
    const binary = await httpRequestTool.execute({ url: `${base}/binary` }, makeCtx());
    expect(binary.content).toContain('(binary body: 8 B, image/png)');
  });

  it('adds http:// to local URLs without a scheme', async () => {
    const r = await httpRequestTool.execute({ url: `127.0.0.1:${port}/plain` }, makeCtx());
    expect(r.content).toContain('plain text');
  });

  it('explains connection refused', async () => {
    const tmp = http.createServer();
    await new Promise<void>((resolve) => tmp.listen(0, '127.0.0.1', () => resolve()));
    const freePort = (tmp.address() as AddressInfo).port;
    await new Promise<void>((resolve) => tmp.close(() => resolve()));
    const r = await httpRequestTool.execute({ url: `http://127.0.0.1:${freePort}/` }, makeCtx());
    expect(r.isError).toBe(true);
    expect(r.content).toContain(`Connection refused: nothing is listening on 127.0.0.1:${freePort}`);
    expect(r.content).toContain('start_process');
  });

  it('times out', async () => {
    const r = await httpRequestTool.execute({ url: `${base}/slow`, timeout_ms: 1000 }, makeCtx());
    expect(r.isError).toBe(true);
    expect(r.content).toContain('timed out after 1s');
  });

  it('rejects with AbortError when the run is aborted', async () => {
    const controller = new AbortController();
    const promise = httpRequestTool.execute({ url: `${base}/slow`, timeout_ms: 20000 }, makeCtx({ signal: controller.signal }));
    setTimeout(() => controller.abort(), 200);
    await expect(promise).rejects.toMatchObject({ name: 'AbortError' });
  });

  it('validates url, method and body', async () => {
    expect((await httpRequestTool.execute({ url: 'ftp://example.com/x' }, makeCtx())).isError).toBe(true);
    expect((await httpRequestTool.execute({ url: '' }, makeCtx())).isError).toBe(true);
    const badMethod = await httpRequestTool.execute({ url: `${base}/json`, method: 'FETCH' }, makeCtx());
    expect(badMethod.content).toContain('unsupported method');
    const getBody = await httpRequestTool.execute({ url: `${base}/json`, body: 'x' }, makeCtx());
    expect(getBody.isError).toBe(true);
    expect(getBody.content).toContain("GET requests can't have a body");
  });
});

describe('web helpers', () => {
  it('normalizes URLs', () => {
    expect(normalizeRequestUrl('localhost:3000/api')?.href).toBe('http://localhost:3000/api');
    expect(normalizeRequestUrl(':5173')?.href).toBe('http://localhost:5173/');
    expect(normalizeRequestUrl('example.com/path')?.href).toBe('https://example.com/path');
    expect(normalizeRequestUrl('192.168.1.5:8080')?.href).toBe('http://192.168.1.5:8080/');
    expect(normalizeRequestUrl('"http://127.0.0.1:1/x"')?.href).toBe('http://127.0.0.1:1/x');
    expect(normalizeRequestUrl('file:///etc/passwd')).toBeNull();
    expect(normalizeRequestUrl('not a url at all')).toBeNull();
  });

  it('recognizes loopback hosts', () => {
    for (const h of ['localhost', 'LOCALHOST', 'app.localhost', '127.0.0.1', '127.1.2.3', '[::1]', '::1', '0.0.0.0']) {
      expect(isLocalHostname(h)).toBe(true);
    }
    for (const h of ['example.com', '10.0.0.1', 'localhost.evil.com', '128.0.0.1']) {
      expect(isLocalHostname(h)).toBe(false);
    }
  });

  it('decodes entities and structure in htmlToText', () => {
    expect(htmlToText('<p>a &lt;b&gt; &quot;c&quot;</p><p>d<br>e</p>')).toBe('a <b> "c"\n\nd\ne');
    expect(htmlToText('&Eacute;cole &amp; &AMP; na&iuml;ve &unknownentity;')).toBe('École & & naïve &unknownentity;');
  });
});
