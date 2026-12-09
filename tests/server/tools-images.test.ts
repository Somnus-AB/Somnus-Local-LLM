import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';
import type { BrowserState, TodoItem } from '../../src/shared/protocol';
import { defaultSettings } from '../../src/server/config';
import type { ToolContext } from '../../src/server/tools/types';
import {
  createTakeScreenshotTool,
  createViewImageTool,
  SCREEN_ALWAYS_ALLOW_LABEL,
  SCREEN_RULE,
  type BrowserScreenshotSource,
  type ImageToolDeps,
} from '../../src/server/tools/images';
import { makeJpeg, makePng } from './vision-fixtures';

let ws: string;
const png = makePng(4, 3);

beforeAll(() => {
  ws = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-imgtools-'));
  fs.mkdirSync(path.join(ws, 'shots'));
  fs.writeFileSync(path.join(ws, 'shots', 'home.png'), png);
  fs.writeFileSync(path.join(ws, 'renamed.dat'), png);
  fs.writeFileSync(path.join(ws, 'fake.png'), 'not really a png');
  fs.writeFileSync(path.join(ws, 'notes.txt'), 'hello');
  fs.writeFileSync(path.join(ws, 'empty.png'), '');
  const big = path.join(ws, 'big.png');
  fs.writeFileSync(big, '');
  fs.truncateSync(big, 21 * 1024 * 1024);
});

afterAll(() => fs.rmSync(ws, { recursive: true, force: true }));

function makeCtx(overrides: Partial<ToolContext> = {}): ToolContext {
  return {
    sessionId: 'sess-img',
    workspace: ws,
    signal: new AbortController().signal,
    settings: defaultSettings(),
    onOutput() {},
    askUser: async () => '',
    setTodos(_todos: TodoItem[]) {},
    maxOutputChars: 20000,
    ...overrides,
  };
}

const state = (patch: Partial<BrowserState> = {}): BrowserState => ({
  sessionId: 'sess-img',
  open: true,
  url: 'http://localhost:5173/',
  title: 'Todo App',
  loading: false,
  tabs: [],
  viewport: { width: 1280, height: 800 },
  consoleErrorCount: 0,
  lastAgentActionAt: null,
  error: null,
  ...patch,
});

function fakeDeps(o: { state?: BrowserState; shot?: Buffer; shotError?: Error; browserError?: Error } = {}) {
  const browser: BrowserScreenshotSource = {
    getState: vi.fn(() => o.state ?? state()),
    screenshot: vi.fn(async () => {
      if (o.shotError) throw o.shotError;
      return { data: o.shot ?? png, width: 1280, height: 800, url: 'http://localhost:5173/items' };
    }),
  };
  const deps: ImageToolDeps = {
    getBrowser: vi.fn(async () => {
      if (o.browserError) throw o.browserError;
      return browser;
    }),
    captureScreen: vi.fn(async () => ({ data: png, width: 1920, height: 1080 })),
  };
  return { deps, browser };
}

describe('view_image', () => {
  const tool = createViewImageTool();

  it('returns the image with its size for the loop to store', async () => {
    const result = await tool.execute({ path: 'shots/home.png', question: 'Is the header blue?' }, makeCtx());
    expect(result.isError).toBeUndefined();
    expect(result.content).toMatch(/^Image shots\/home\.png \(4×3, \d+ B\)\nQuestion: Is the header blue\?$/);
    expect(result.display).toEqual({ kind: 'image', images: [], caption: 'shots/home.png' });
    expect(result.images).toHaveLength(1);
    const [img] = result.images!;
    expect(Buffer.isBuffer(img.data) && img.data.equals(png)).toBe(true);
    expect(img).toMatchObject({ mimeType: 'image/png', source: 'file', origin: path.join(ws, 'shots', 'home.png') });
  });

  it('detects the format from the content, not the extension', async () => {
    const result = await tool.execute({ path: 'renamed.dat' }, makeCtx());
    expect(result.isError).toBeUndefined();
    expect(result.images?.[0].mimeType).toBe('image/png');
  });

  it('explains every failure', async () => {
    const ctx = makeCtx();
    const cases: [string, RegExp][] = [
      ['missing.png', /file not found: missing\.png/],
      ['shots', /is a directory/],
      ['fake.png', /does not contain valid PNG image data/],
      ['notes.txt', /not a supported image/],
      ['empty.png', /is empty/],
      ['big.png', /too large \(21\.0 MB; at most 20 MB\)/],
    ];
    for (const [p, re] of cases) {
      const result = await tool.execute({ path: p }, ctx);
      expect(result.isError, p).toBe(true);
      expect(result.content, p).toMatch(re);
      expect(result.images).toBeUndefined();
    }
    expect((await tool.execute({}, ctx)).content).toMatch(/"path" is required/);
  });

  it('is a read tool allowed in plan mode, targeting the resolved path', () => {
    expect(tool.permission).toBe('read');
    expect(tool.allowedInPlanMode).toBe(true);
    expect(tool.describe({ path: 'shots/home.png' })).toBe('View shots/home.png');
    expect(tool.permissionTarget!({ path: 'shots/home.png' }, { sessionId: 's', workspace: ws })).toEqual({
      cls: 'read',
      path: path.join(ws, 'shots', 'home.png'),
    });
  });
});

describe('take_screenshot', () => {
  it('browser: screenshots the open page with URL, title and console error hint', async () => {
    const { deps, browser } = fakeDeps({ state: state({ consoleErrorCount: 2 }), shot: makeJpeg(1280, 800) });
    const tool = createTakeScreenshotTool(deps);
    const result = await tool.execute({ target: 'browser', full_page: true, question: 'Is the list visible?' }, makeCtx());
    expect(result.isError).toBeUndefined();
    expect(browser.screenshot).toHaveBeenCalledWith('sess-img', { fullPage: true });
    expect(result.content).toBe(
      [
        'Screenshot of http://localhost:5173/items — "Todo App" (1280×800, full page).',
        'The page has 2 console errors — read them with the browser tool (action "console").',
        'Question: Is the list visible?',
      ].join('\n'),
    );
    expect(result.display).toEqual({ kind: 'image', images: [], caption: 'Todo App · http://localhost:5173/items' });
    expect(result.images).toEqual([
      { data: expect.any(Buffer), mimeType: 'image/jpeg', source: 'browser', origin: 'http://localhost:5173/items' },
    ]);
  });

  it('browser: errors when no page is open, the screenshot fails or the browser is unavailable', async () => {
    const closed = fakeDeps({ state: state({ open: false, url: null, title: null }) });
    const r1 = await createTakeScreenshotTool(closed.deps).execute({ target: 'browser' }, makeCtx());
    expect(r1).toMatchObject({ isError: true });
    expect(r1.content).toContain('open a page with the browser tool first');
    expect(closed.browser.screenshot).not.toHaveBeenCalled();

    const failing = fakeDeps({ shotError: new Error('Target page, context or browser has been closed') });
    const r2 = await createTakeScreenshotTool(failing.deps).execute({ target: 'browser' }, makeCtx());
    expect(r2.content).toBe('Error: could not take a screenshot of the page: Target page, context or browser has been closed');

    const missing = fakeDeps({ browserError: new Error('No supported browser found') });
    const r3 = await createTakeScreenshotTool(missing.deps).execute({ target: 'browser' }, makeCtx());
    expect(r3.content).toBe('Error: the browser is not available: No supported browser found');
  });

  it('screen: captures the screen (max 1920 px wide)', async () => {
    const { deps } = fakeDeps();
    const ctx = makeCtx();
    const result = await createTakeScreenshotTool(deps).execute({ target: 'screen' }, ctx);
    expect(deps.captureScreen).toHaveBeenCalledWith({ maxWidth: 1920, signal: ctx.signal });
    expect(result.content).toBe('Screenshot of the screen (1920×1080).');
    expect(result.display).toEqual({ kind: 'image', images: [], caption: 'Screen' });
    expect(result.images).toEqual([{ data: png, mimeType: 'image/png', source: 'screen', origin: null }]);

    const failing: ImageToolDeps = { ...deps, captureScreen: async () => Promise.reject(new Error('Screen capture failed: denied.')) };
    expect((await createTakeScreenshotTool(failing).execute({ target: 'screen' }, ctx)).content).toBe('Error: Screen capture failed: denied.');
  });

  it('rejects an unknown target', async () => {
    const result = await createTakeScreenshotTool(fakeDeps().deps).execute({ target: 'window' }, makeCtx());
    expect(result).toMatchObject({ isError: true });
    expect(result.content).toContain('"target" must be "browser"');
  });

  it('permission targets: browser → read; screen → screen class with its own rule', () => {
    const tool = createTakeScreenshotTool(fakeDeps().deps);
    const ctx = { sessionId: 's', workspace: ws };
    expect(tool.permission).toBe('screen');
    expect(tool.allowedInPlanMode).toBe(true);
    expect(tool.permissionTarget!({ target: 'browser' }, ctx)).toEqual({ cls: 'read' });
    expect(tool.permissionTarget!({ target: 'screen' }, ctx)).toEqual({
      cls: 'screen',
      rule: SCREEN_RULE,
      label: SCREEN_ALWAYS_ALLOW_LABEL,
      description: 'Capture your screen',
    });
    expect(SCREEN_RULE).toBe('screen');
    expect(tool.describe({ target: 'screen' })).toBe('Screenshot of the screen');
    expect(tool.describe({ target: 'browser' })).toBe('Screenshot of the browser page');
  });
});
