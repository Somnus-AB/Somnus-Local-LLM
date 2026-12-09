import fs from 'node:fs';
import { pathToFileURL } from 'node:url';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type { BrowserState, ConsoleEntry } from '../../src/shared/protocol';
import { BrowserError, BrowserManager, browserLaunchAttempts, pngSize, truncateSnapshot } from '../../src/server/browser/manager';
import {
  freePort,
  hasSupportedBrowser,
  makeFileWorkspace,
  sleep,
  startTestSite,
  testSettings,
  waitUntil,
  type TestSite,
} from './browser-fixtures';

describe('browser manager helpers', () => {
  it('orders launch attempts: explicit path › channel (auto = Edge then Chrome)', () => {
    expect(browserLaunchAttempts({ browserExecutablePath: '', browserChannel: 'auto' }).map((a) => a.options)).toEqual([
      { channel: 'msedge' },
      { channel: 'chrome' },
    ]);
    expect(browserLaunchAttempts({ browserExecutablePath: '', browserChannel: 'chrome' }).map((a) => a.options)).toEqual([{ channel: 'chrome' }]);
    expect(browserLaunchAttempts({ browserExecutablePath: '  C:\\b\\chrome.exe ', browserChannel: 'msedge' })).toEqual([
      { label: 'C:\\b\\chrome.exe', options: { executablePath: 'C:\\b\\chrome.exe' } },
    ]);
  });

  it('reads PNG sizes and truncates snapshots at a line boundary', () => {
    const png = Buffer.alloc(24);
    png.writeUInt32BE(0x89504e47, 0);
    png.writeUInt32BE(0x0d0a1a0a, 4);
    png.writeUInt32BE(640, 16);
    png.writeUInt32BE(480, 20);
    expect(pngSize(png)).toEqual({ width: 640, height: 480 });
    expect(pngSize(Buffer.from('not a png at all, really not'))).toBeNull();

    const text = Array.from({ length: 100 }, (_, i) => `- button "Item ${i}"`).join('\n');
    const cut = truncateSnapshot(text, 500);
    expect(cut.length).toBeLessThan(700);
    expect(cut).toContain('snapshot truncated');
    expect(cut.split('\n')[0]).toBe('- button "Item 0"');
    expect(truncateSnapshot('short', 500)).toBe('short');
  });

  it('reports a missing executable path with a friendly error and never launches', async () => {
    const mgr = new BrowserManager();
    mgr.configure({ getSettings: () => testSettings({ browserExecutablePath: 'C:\\definitely\\missing\\browser.exe' }) });
    await expect(mgr.ensurePage('helper-session')).rejects.toMatchObject({
      name: 'BrowserError',
      code: 'no_browser',
      message: expect.stringContaining('does not exist'),
    });
    await mgr.closeAll();
  });

  it('has no page before anything is opened', async () => {
    const mgr = new BrowserManager();
    mgr.configure({ getSettings: () => testSettings() });
    const state = mgr.getState('nothing-open');
    expect(state).toMatchObject({ sessionId: 'nothing-open', open: false, url: null, tabs: [], viewport: { width: 800, height: 600 } });
    expect(mgr.activePage('nothing-open')).toBeNull();
    await expect(mgr.snapshot('nothing-open')).rejects.toBeInstanceOf(BrowserError);
    await expect(mgr.screenshot('nothing-open')).rejects.toMatchObject({ code: 'no_page' });
    expect(mgr.consoleEntries('nothing-open')).toEqual([]);
    await mgr.closeSession('nothing-open');
    await mgr.closeAll();
  });
});

describe.runIf(hasSupportedBrowser())('browser manager (real Edge, headless)', () => {
  let site: TestSite;
  let mgr: BrowserManager;
  let fileWs: string;
  const states: BrowserState[] = [];
  const consoleEvents: { sessionId: string; entry: ConsoleEntry }[] = [];
  let sessionCounter = 0;
  const newSession = () => `mgr-${++sessionCounter}`;

  beforeAll(async () => {
    site = await startTestSite();
    fileWs = makeFileWorkspace('lc-browser-mgr-');
    mgr = new BrowserManager();
    mgr.configure({ getSettings: () => testSettings() });
    mgr.onState((s) => states.push(s));
    mgr.onConsole((sessionId, entry) => consoleEvents.push({ sessionId, entry }));
  }, 60_000);

  afterAll(async () => {
    await mgr?.closeAll();
    await site?.close();
    if (fileWs) fs.rmSync(fileWs, { recursive: true, force: true });
  }, 60_000);

  it('opens a page and captures console errors, 404 fetches, state and snapshots', async () => {
    const S = newSession();
    const result = await mgr.navigate(S, `${site.base}/`, { byAgent: true });
    expect(result).toEqual({ url: `${site.base}/`, title: 'Test App', status: 200 });

    expect(await waitUntil(() => mgr.consoleEntries(S, { level: 'error' }).some((e) => e.text.includes('/missing.json')), 5000)).toBe(true);
    const errors = mgr.consoleEntries(S, { level: 'error' });
    expect(errors.find((e) => e.level === 'error')).toMatchObject({ text: 'boom-console', url: `${site.base}/` });
    expect(errors.find((e) => e.level === 'network')).toMatchObject({ text: `404 GET ${site.base}/missing.json`, url: `${site.base}/missing.json` });
    const all = mgr.consoleEntries(S, { level: 'all' });
    expect(all.some((e) => e.level === 'log' && e.text === 'hello-log')).toBe(true);
    expect(all.some((e) => e.level === 'info' && e.text === `Navigated to ${site.base}/`)).toBe(true);
    // ids increase
    expect(all.map((e) => e.id)).toEqual([...all.map((e) => e.id)].sort((a, b) => a - b));
    expect(consoleEvents.some((c) => c.sessionId === S && c.entry.text === 'boom-console')).toBe(true);

    // only_new advances the agent's read cursor
    expect(mgr.consoleEntries(S, { onlyNew: true, level: 'error' }).length).toBeGreaterThanOrEqual(2);
    expect(mgr.consoleEntries(S, { onlyNew: true, level: 'error' })).toEqual([]);

    const state = mgr.getState(S);
    expect(state).toMatchObject({ open: true, url: `${site.base}/`, title: 'Test App', loading: false, error: null, viewport: { width: 800, height: 600 } });
    expect(state.consoleErrorCount).toBe(2);
    expect(state.tabs).toEqual([{ index: 0, url: `${site.base}/`, title: 'Test App', active: true }]);
    expect(state.lastAgentActionAt).not.toBeNull();
    expect(await waitUntil(() => states.some((s) => s.sessionId === S && s.open && s.title === 'Test App'), 2000)).toBe(true);

    const snapshot = await mgr.snapshot(S);
    expect(snapshot).toContain('heading "Items"');
    expect(snapshot).toMatch(/button "Add"(?: \[[^\]]+\])* \[ref=e\d+\]/);
    expect(snapshot).toContain('textbox "Name"');
    const plain = await mgr.snapshot(S, 8000, { mode: 'default' });
    expect(plain).toContain('button "Add"');
    expect(plain).not.toContain('[ref=');
    await mgr.closeSession(S);
  });

  it('records uncaught page errors and auto-dismisses dialogs', async () => {
    const S = newSession();
    await mgr.navigate(S, `${site.base}/error`);
    expect(await waitUntil(() => mgr.consoleEntries(S, { level: 'error' }).some((e) => e.level === 'pageerror'), 5000)).toBe(true);
    const pageError = mgr.consoleEntries(S, { level: 'error' }).find((e) => e.level === 'pageerror')!;
    expect(pageError.text).toContain('ReferenceError: itemz is not defined');
    expect(pageError.text).toContain('at addItem');
    expect(mgr.getState(S).consoleErrorCount).toBe(1);

    await mgr.navigate(S, `${site.base}/dialog`);
    expect(mgr.getState(S).consoleErrorCount).toBe(0); // a new document starts from zero
    const page = mgr.activePage(S)!;
    await page.getByRole('button', { name: 'Ask' }).click();
    expect(await waitUntil(async () => (await page.locator('#answer').textContent()) === 'false', 5000)).toBe(true);
    const dialog = mgr.consoleEntries(S, { level: 'warning' }).find((e) => e.text.startsWith('Dialog'));
    expect(dialog).toMatchObject({ level: 'warning', text: 'Dialog (confirm): Delete everything? — dismissed automatically' });
    await mgr.closeSession(S);
  });

  it('takes screenshots with the viewport size (page, full page and element)', async () => {
    const S = newSession();
    await mgr.navigate(S, `${site.base}/`);
    const shot = await mgr.screenshot(S);
    expect(shot.url).toBe(`${site.base}/`);
    expect(pngSize(shot.data)).toEqual({ width: 800, height: 600 });
    expect({ width: shot.width, height: shot.height }).toEqual({ width: 800, height: 600 });

    const element = await mgr.screenshot(S, { selector: '#add' });
    expect(element.width).toBeLessThan(200);
    expect(element.height).toBeLessThan(100);
    await expect(mgr.screenshot(S, { selector: '#does-not-exist' })).rejects.toMatchObject({ code: 'not_found' });
    const full = await mgr.screenshot(S, { fullPage: true });
    expect(full.width).toBe(800);
    expect(full.height).toBeGreaterThanOrEqual(600);
    await mgr.closeSession(S);
  });

  it('evaluates expressions, statements, function bodies, promises and exceptions', async () => {
    const S = newSession();
    await mgr.navigate(S, `${site.base}/`);
    expect(await mgr.evaluate(S, '1 + 2')).toEqual({ ok: true, type: 'number', text: '3' });
    expect(await mgr.evaluate(S, 'document.title')).toEqual({ ok: true, type: 'string', text: 'Test App' });
    expect(await mgr.evaluate(S, 'const n = document.querySelectorAll("button").length; n * 10')).toMatchObject({ ok: true, text: '20' });
    expect(await mgr.evaluate(S, 'return window.clicks + 7')).toMatchObject({ ok: true, text: '7' });
    const json = await mgr.evaluate(S, 'fetch("/api/data").then((r) => r.json())');
    expect(json.ok).toBe(true);
    expect(JSON.parse(json.text)).toEqual({ ok: true });
    expect(await mgr.evaluate(S, '({ a: 1, list: [1, 2], el: document.getElementById("add") })')).toMatchObject({
      ok: true,
      type: 'object',
      text: expect.stringContaining('"el": "<button#add> Add"'),
    });
    expect(await mgr.evaluate(S, 'document.getElementById("add")')).toMatchObject({ type: 'element', text: expect.stringContaining('<button id="add"') });
    const thrown = await mgr.evaluate(S, 'nope.value');
    expect(thrown.ok).toBe(false);
    expect(thrown.text).toContain('ReferenceError: nope is not defined');
    await expect(mgr.evaluate(S, 'new Promise(() => {})', { timeoutMs: 500 })).rejects.toMatchObject({ code: 'timeout' });
    await mgr.closeSession(S);
  });

  it('opens relative and absolute file:// pages and navigates back and forward', async () => {
    const S = newSession();
    const opened = await mgr.navigate(S, 'index.html', { base: fileWs });
    expect(opened.url).toBe(pathToFileURL(path.join(fileWs, 'index.html')).href);
    expect(opened.title).toBe('Local File');
    // Chromium reports 200 for file:// responses (the tool does not show it as an HTTP status)
    expect([200, null]).toContain(opened.status);
    const page = mgr.activePage(S)!;
    await page.getByRole('button', { name: 'Add item' }).click();
    await page.getByRole('button', { name: 'Add item' }).click();
    expect(await page.locator('#list li').count()).toBe(2);

    const direct = await mgr.navigate(S, path.join(fileWs, 'index.html'));
    expect(direct.title).toBe('Local File');

    await mgr.navigate(S, `${site.base}/second`);
    expect(mgr.getState(S).title).toBe('Second');
    await mgr.command(S, 'back');
    expect(mgr.getState(S).url).toMatch(/^file:\/\//);
    await mgr.command(S, 'forward');
    expect(mgr.getState(S)).toMatchObject({ url: `${site.base}/second`, title: 'Second' });
    await mgr.command(S, 'reload');
    expect(mgr.getState(S).title).toBe('Second');

    await expect(mgr.navigate(S, 'missing.html', { base: fileWs })).rejects.toMatchObject({
      code: 'navigation_failed',
      message: expect.stringContaining('File not found'),
    });
    await mgr.closeSession(S);
  });

  it('explains connection-refused and invalid URLs', async () => {
    const S = newSession();
    const port = await freePort();
    await expect(mgr.navigate(S, `localhost:${port}`)).rejects.toMatchObject({
      code: 'navigation_failed',
      message: expect.stringContaining(`Nothing is listening on port ${port}`),
    });
    expect(mgr.getState(S).error).toContain(`Nothing is listening on port ${port}`);
    await expect(mgr.navigate(S, 'javascript:alert(1)')).rejects.toMatchObject({ code: 'invalid_url' });
    await expect(mgr.navigate(S, '')).rejects.toMatchObject({ code: 'invalid_url' });
    await mgr.closeSession(S);
  });

  it('tracks tabs opened by the site and by new_tab, switches and closes them', async () => {
    const S = newSession();
    await mgr.navigate(S, `${site.base}/`);
    const page = mgr.activePage(S)!;
    await page.getByRole('link', { name: 'Open second in a new tab' }).click();
    expect(await waitUntil(() => mgr.listTabs(S).length === 2, 5000)).toBe(true);
    expect(await waitUntil(() => mgr.getState(S).title === 'Second', 5000)).toBe(true);
    expect(mgr.listTabs(S).map((t) => t.active)).toEqual([false, true]);

    await mgr.navigate(S, `${site.base}/delayed`, { newTab: true });
    expect(mgr.listTabs(S).map((t) => t.title)).toEqual(['Test App', 'Second', 'Delayed']);
    expect(mgr.getState(S).tabs[2].active).toBe(true);

    const switched = await mgr.switchTab(S, 0);
    expect(switched.find((t) => t.active)).toMatchObject({ index: 0, title: 'Test App' });
    expect(mgr.getState(S).url).toBe(`${site.base}/`);

    const afterClose = await mgr.closeTab(S, 0);
    expect(afterClose.map((t) => t.title)).toEqual(['Second', 'Delayed']);
    expect(afterClose.filter((t) => t.active)).toHaveLength(1);
    await expect(mgr.switchTab(S, 7)).rejects.toMatchObject({ code: 'not_found', message: expect.stringContaining('Open tabs: 0:') });

    await mgr.closeSession(S);
    expect(mgr.getState(S)).toMatchObject({ open: false, tabs: [], url: null });
  });

  it('streams screencast frames only while a client watches', async () => {
    const S = newSession();
    const frames: { at: number; data: string; width: number; height: number }[] = [];
    const off = mgr.onFrame((sessionId, frame) => {
      if (sessionId === S) frames.push({ at: Date.now(), ...frame });
    });
    try {
      await mgr.navigate(S, `${site.base}/anim`);
      await sleep(700);
      expect(frames).toHaveLength(0);

      mgr.setWatching(S, 'client-a', true);
      mgr.setWatching(S, 'client-b', true);
      expect(mgr.watcherCount(S)).toBe(2);
      expect(await waitUntil(() => frames.length >= 5, 8000)).toBe(true);
      expect(frames[0].data.startsWith('/9j/')).toBe(true); // base64 JPEG
      expect(frames[0]).toMatchObject({ width: 800, height: 600 });

      // throttled to ≤ 12 fps
      const windowStart = Date.now();
      await sleep(1000);
      const inWindow = frames.filter((f) => f.at >= windowStart).length;
      expect(inWindow).toBeGreaterThan(0);
      expect(inWindow).toBeLessThanOrEqual(14);

      mgr.setWatching(S, 'client-a', false);
      const beforeB = frames.length;
      expect(await waitUntil(() => frames.length > beforeB, 3000)).toBe(true); // b still watches

      mgr.unwatchAll('client-b');
      expect(mgr.watcherCount(S)).toBe(0);
      await sleep(400);
      const stopped = frames.length;
      await sleep(1000);
      expect(frames.length).toBe(stopped);
    } finally {
      off();
      mgr.unwatchAll('client-a');
      mgr.unwatchAll('client-b');
      await mgr.closeSession(S);
    }
  });

  it('passes mouse, text and key input through to the page', async () => {
    const S = newSession();
    await mgr.navigate(S, `${site.base}/`);
    const rect = JSON.parse((await mgr.evaluate(S, 'JSON.stringify(document.getElementById("add").getBoundingClientRect())')).text) as {
      x: number;
      y: number;
      width: number;
      height: number;
    };
    const x = rect.x + rect.width / 2;
    const y = rect.y + rect.height / 2;
    await mgr.input(S, { type: 'mouse', action: 'move', x, y, button: 'left', clickCount: 0 });
    await mgr.input(S, { type: 'mouse', action: 'down', x, y, button: 'left', clickCount: 1 });
    await mgr.input(S, { type: 'mouse', action: 'up', x, y, button: 'left', clickCount: 1 });
    expect((await mgr.evaluate(S, 'document.getElementById("status").textContent')).text).toBe('Clicked 1');

    const input = JSON.parse((await mgr.evaluate(S, 'JSON.stringify(document.getElementById("name").getBoundingClientRect())')).text) as {
      x: number;
      y: number;
      width: number;
      height: number;
    };
    const ix = input.x + input.width / 2;
    const iy = input.y + input.height / 2;
    await mgr.input(S, { type: 'mouse', action: 'down', x: ix, y: iy, button: 'left', clickCount: 1 });
    await mgr.input(S, { type: 'mouse', action: 'up', x: ix, y: iy, button: 'left', clickCount: 1 });
    await mgr.input(S, { type: 'text', text: 'Zed' });
    await mgr.input(S, { type: 'key', action: 'down', key: 'Backspace', code: 'Backspace', modifiers: 0 });
    await mgr.input(S, { type: 'key', action: 'up', key: 'Backspace', code: 'Backspace', modifiers: 0 });
    await mgr.input(S, { type: 'key', action: 'down', key: 'x', code: 'KeyX', text: 'x', modifiers: 0 });
    await mgr.input(S, { type: 'key', action: 'up', key: 'x', code: 'KeyX', modifiers: 0 });
    expect((await mgr.evaluate(S, 'document.getElementById("name").value')).text).toBe('Zex');
    await mgr.input(S, { type: 'key', action: 'down', key: 'Enter', code: 'Enter', modifiers: 0 });
    await mgr.input(S, { type: 'key', action: 'up', key: 'Enter', code: 'Enter', modifiers: 0 });
    expect(await waitUntil(async () => (await mgr.evaluate(S, 'document.getElementById("greeting").textContent')).text === 'Hello, Zex!', 3000)).toBe(
      true,
    );

    await mgr.input(S, { type: 'wheel', x: 100, y: 100, deltaX: 0, deltaY: 200 });
    await expect(mgr.input(S, { type: 'mouse', action: 'down', x: Number.NaN, y: 1, button: 'left', clickCount: 1 })).rejects.toMatchObject({
      code: 'invalid_input',
    });
    await expect(mgr.input(S, { type: 'bogus' } as never)).rejects.toMatchObject({ code: 'invalid_input' });
    await mgr.closeSession(S);
    await expect(mgr.input(S, { type: 'text', text: 'x' })).rejects.toMatchObject({ code: 'no_page' });
  });

  it('closes a session context and keeps other sessions isolated', async () => {
    const A = newSession();
    const B = newSession();
    await mgr.navigate(A, `${site.base}/`);
    await mgr.navigate(B, `${site.base}/second`);
    expect(mgr.getState(A).title).toBe('Test App');
    expect(mgr.getState(B).title).toBe('Second');
    await mgr.closeSession(A);
    expect(mgr.getState(A).open).toBe(false);
    expect(mgr.consoleEntries(A)).toEqual([]);
    expect(mgr.getState(B)).toMatchObject({ open: true, title: 'Second' });
    // a closed session can open again
    const again = await mgr.navigate(A, `${site.base}/second`);
    expect(again.title).toBe('Second');
    await mgr.closeSession(A);
    await mgr.closeSession(B);
  });
});
