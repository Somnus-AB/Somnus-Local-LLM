import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';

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

import { resolveStaticDir, startServer } from '../../src/server/app';

function get(
  port: number,
  pathname: string,
  headers: Record<string, string> = {},
): Promise<{ status: number; headers: http.IncomingHttpHeaders; text: string }> {
  return new Promise((resolve, reject) => {
    const req = http.request({ host: '127.0.0.1', port, path: pathname, headers, agent: false }, (res) => {
      const chunks: Buffer[] = [];
      res.on('data', (c: Buffer) => chunks.push(c));
      res.on('end', () =>
        resolve({ status: res.statusCode ?? 0, headers: res.headers, text: Buffer.concat(chunks).toString('utf8') }),
      );
      res.on('error', reject);
    });
    req.on('error', reject);
    req.end();
  });
}

describe('static web UI', () => {
  let dir: string;
  let web: string;
  let server: { port: number; close(): Promise<void> };

  beforeAll(async () => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-static-'));
    web = path.join(dir, 'web');
    fs.mkdirSync(path.join(web, 'assets'), { recursive: true });
    fs.writeFileSync(path.join(web, 'index.html'), '<!doctype html><title>LocalClaude UI</title><div id="root"></div>');
    fs.writeFileSync(path.join(web, 'assets', 'index-abc123.js'), 'console.log("app")');
    server = await startServer({ port: 0, dataDir: path.join(dir, 'data'), staticDir: web });
  });

  afterAll(async () => {
    await server?.close();
    fs.rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 });
  });

  it('serves index.html for the root and client-side routes', async () => {
    const root = await get(server.port, '/', { Accept: 'text/html' });
    expect(root.status).toBe(200);
    expect(root.text).toContain('LocalClaude UI');
    expect(root.headers['cache-control']).toBe('no-cache');
    expect(root.headers['x-frame-options']).toBe('DENY');

    const deep = await get(server.port, '/code/s_123', { Accept: 'text/html' });
    expect(deep.status).toBe(200);
    expect(deep.text).toContain('LocalClaude UI');
  });

  it('serves hashed assets with long-lived caching and 404s for missing files', async () => {
    const asset = await get(server.port, '/assets/index-abc123.js');
    expect(asset.status).toBe(200);
    expect(asset.headers['content-type']).toMatch(/javascript/);
    expect(asset.headers['cache-control']).toContain('immutable');
    expect((await get(server.port, '/assets/missing.js')).status).toBe(404);
    expect((await get(server.port, '/favicon.ico')).status).toBe(404);
  });

  it('still applies the Host check to static files', async () => {
    expect((await get(server.port, '/', { Host: 'evil.com' })).status).toBe(403);
    expect((await get(server.port, '/assets/index-abc123.js', { Host: 'evil.com' })).status).toBe(403);
  });

  it('only accepts real builds as static dirs', () => {
    expect(resolveStaticDir(web)).toBe(path.resolve(web));
    const source = path.join(dir, 'src-web');
    fs.mkdirSync(source);
    fs.writeFileSync(path.join(source, 'index.html'), '<script type="module" src="./main.tsx"></script>');
    fs.writeFileSync(path.join(source, 'main.tsx'), 'export {}');
    expect(resolveStaticDir(source)).toBeNull();
    expect(resolveStaticDir(path.join(dir, 'missing'))).toBeNull();
  });
});
