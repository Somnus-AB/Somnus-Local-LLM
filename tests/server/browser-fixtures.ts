import fs from 'node:fs';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import os from 'node:os';
import path from 'node:path';
import type { GlobalSettings } from '../../src/shared/protocol';
import { defaultSettings } from '../../src/server/config';

/** Shared fixtures for the browser manager / tool tests: a local test site on port 0 and a file:// page. */

export const IS_WIN = process.platform === 'win32';

/** Edge or Chrome must be installed for the real-browser tests (always true on the dev machine). */
export function hasSupportedBrowser(): boolean {
  if (!IS_WIN) return false;
  const candidates = [
    path.join(process.env['ProgramFiles(x86)'] ?? 'C:\\Program Files (x86)', 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
    path.join(process.env.ProgramFiles ?? 'C:\\Program Files', 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
    path.join(process.env.ProgramFiles ?? 'C:\\Program Files', 'Google', 'Chrome', 'Application', 'chrome.exe'),
  ];
  return candidates.some((c) => {
    try {
      return fs.statSync(c).isFile();
    } catch {
      return false;
    }
  });
}

export function testSettings(overrides: Partial<GlobalSettings> = {}): GlobalSettings {
  return {
    ...defaultSettings(),
    browserChannel: 'auto',
    browserExecutablePath: '',
    browserHeadless: true,
    browserViewport: { width: 800, height: 600 },
    ...overrides,
  };
}

const HOME_HTML = `<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Test App</title>
  <style>body { font-family: sans-serif; margin: 20px; } button { margin: 4px; }</style>
</head>
<body>
  <h1>Items</h1>
  <p id="status">Idle</p>
  <button id="add" onclick="document.getElementById('status').textContent = 'Clicked ' + (++window.clicks)">Add</button>
  <form id="form" onsubmit="event.preventDefault(); document.getElementById('greeting').textContent = 'Hello, ' + document.getElementById('name').value + '!'">
    <label for="name">Name</label>
    <input id="name" placeholder="Your name">
    <button type="submit">Save</button>
  </form>
  <p id="greeting"></p>
  <select id="color" aria-label="Color"><option value="r">Red</option><option value="g">Green</option></select>
  <p><a href="/second" target="_blank">Open second in a new tab</a></p>
  <p><a href="/second">Go to second</a></p>
  <script>
    window.clicks = 0;
    console.error('boom-console');
    console.log('hello-log');
    fetch('/missing.json').catch(() => {});
  </script>
</body>
</html>`;

const SECOND_HTML = `<!doctype html><html><head><title>Second</title></head><body><h1>Second page</h1><p>Welcome to the second page.</p></body></html>`;

const ANIM_HTML = `<!doctype html><html><head><title>Anim</title>
<style>#box { width: 80px; height: 80px; background: #36c; animation: spin 0.4s linear infinite; } @keyframes spin { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }</style>
</head><body><div id="box"></div></body></html>`;

const ERROR_HTML = `<!doctype html><html><head><title>Broken</title></head><body><p>Broken page</p>
<script>function addItem() { itemz.push(1); } addItem();</script></body></html>`;

const DIALOG_HTML = `<!doctype html><html><head><title>Dialog</title></head><body>
<button onclick="document.getElementById('answer').textContent = String(confirm('Delete everything?'))">Ask</button>
<p id="answer">none</p></body></html>`;

const DELAYED_HTML = `<!doctype html><html><head><title>Delayed</title></head><body><p id="msg">Loading…</p>
<script>setTimeout(() => { document.getElementById('msg').textContent = 'Ready now'; }, 800);</script></body></html>`;

export interface TestSite {
  base: string;
  port: number;
  close(): Promise<void>;
}

export async function startTestSite(): Promise<TestSite> {
  const pages: Record<string, string> = {
    '/': HOME_HTML,
    '/second': SECOND_HTML,
    '/anim': ANIM_HTML,
    '/error': ERROR_HTML,
    '/dialog': DIALOG_HTML,
    '/delayed': DELAYED_HTML,
  };
  const server = http.createServer((req, res) => {
    const url = new URL(req.url ?? '/', 'http://127.0.0.1');
    const html = pages[url.pathname];
    if (html !== undefined) {
      res.writeHead(200, { 'content-type': 'text/html; charset=utf-8', 'cache-control': 'no-store' });
      res.end(html);
      return;
    }
    if (url.pathname === '/api/data') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ ok: true }));
      return;
    }
    res.writeHead(404, { 'content-type': 'text/plain' });
    res.end('not found');
  });
  server.keepAliveTimeout = 500;
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const port = (server.address() as AddressInfo).port;
  return {
    base: `http://127.0.0.1:${port}`,
    port,
    close: () =>
      new Promise<void>((resolve) => {
        server.closeAllConnections();
        server.close(() => resolve());
      }),
  };
}

/** A port nothing listens on (bound once on port 0, then released). */
export async function freePort(): Promise<number> {
  const server = http.createServer();
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const port = (server.address() as AddressInfo).port;
  await new Promise<void>((resolve) => server.close(() => resolve()));
  return port;
}

export const FILE_PAGE_HTML = `<!doctype html><html><head><title>Local File</title></head><body>
<ul id="list"></ul>
<button onclick="const li = document.createElement('li'); li.textContent = 'item ' + (document.querySelectorAll('#list li').length + 1); document.getElementById('list').appendChild(li)">Add item</button>
</body></html>`;

export function makeFileWorkspace(prefix: string): string {
  const dir = fs.realpathSync.native(fs.mkdtempSync(path.join(os.tmpdir(), prefix)));
  fs.writeFileSync(path.join(dir, 'index.html'), FILE_PAGE_HTML);
  return dir;
}

export function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export async function waitUntil(fn: () => boolean | Promise<boolean>, ms: number, stepMs = 50): Promise<boolean> {
  const end = Date.now() + ms;
  while (Date.now() < end) {
    if (await fn()) return true;
    await sleep(stepMs);
  }
  return fn();
}
