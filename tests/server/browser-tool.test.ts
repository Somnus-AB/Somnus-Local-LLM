import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type { BrowserState, ConsoleEntry, TodoItem, ToolDisplay } from '../../src/shared/protocol';
import { BrowserManager, NO_PAGE_MESSAGE, pngSize } from '../../src/server/browser/manager';
import {
  BROWSER_ACTIONS,
  BROWSER_EVAL_LABEL,
  BROWSER_EVAL_RULE,
  browserTool,
  closestSnapshotLines,
  createBrowserTool,
  formatConsoleEntry,
  normalizeBrowserAction,
  PLAN_MODE_BROWSER_REASON,
  textSimilarity,
  type BrowserToolManager,
} from '../../src/server/tools/browser';
import type { ToolContext, ToolDefinition, ToolResult } from '../../src/server/tools/types';
import { freePort, hasSupportedBrowser, makeFileWorkspace, sleep, startTestSite, testSettings, type TestSite } from './browser-fixtures';

type BrowserDisplay = Extract<ToolDisplay, { kind: 'browser' }>;

let counter = 0;

function makeCtx(workspace: string, overrides: Partial<ToolContext> = {}): ToolContext {
  return {
    sessionId: `tool-sess-${++counter}`,
    workspace,
    signal: new AbortController().signal,
    settings: testSettings(),
    onOutput() {},
    askUser: async () => '',
    setTodos(_todos: TodoItem[]) {},
    maxOutputChars: 40_000,
    ...overrides,
  };
}

function closedState(sessionId: string, url: string | null = null): BrowserState {
  return {
    sessionId,
    open: url !== null,
    url,
    title: url ? 'Some page' : null,
    loading: false,
    tabs: [],
    viewport: { width: 800, height: 600 },
    consoleErrorCount: 0,
    lastAgentActionAt: null,
    error: null,
  };
}

/** A manager stub for permission and argument tests (never launches a browser). */
function stubManager(urls: Record<string, string>): BrowserToolManager {
  return {
    getState: (sessionId: string) => closedState(sessionId, urls[sessionId] ?? null),
  } as unknown as BrowserToolManager;
}

function disp(result: ToolResult): BrowserDisplay {
  expect(result.display?.kind).toBe('browser');
  return result.display as BrowserDisplay;
}

describe('browser tool definition', () => {
  it('is a single tool with the spec actions and a compact description', () => {
    expect(browserTool.name).toBe('browser');
    expect(browserTool.parameters.required).toEqual(['action']);
    expect((browserTool.parameters.properties.action as { enum: string[] }).enum).toEqual([
      'open',
      'snapshot',
      'click',
      'type',
      'press',
      'screenshot',
      'console',
      'eval',
      'wait',
      'tabs',
      'close',
    ]);
    expect(BROWSER_ACTIONS).toHaveLength(11);
    expect(browserTool.description).toContain('start_process');
    expect(browserTool.description).toContain('[ref=e5]');
    expect(browserTool.description.length).toBeLessThan(1100);
    expect(browserTool.permission).toBe('network');
    expect(browserTool.allowedInPlanMode).toBe(true);
    expect(typeof browserTool.permissionTarget).toBe('function');
  });

  it('normalizes action names and aliases', () => {
    expect(normalizeBrowserAction('open')).toBe('open');
    expect(normalizeBrowserAction(' Navigate ')).toBe('open');
    expect(normalizeBrowserAction('go-to')).toBe('open');
    expect(normalizeBrowserAction('evaluate')).toBe('eval');
    expect(normalizeBrowserAction('take screenshot')).toBe('screenshot');
    expect(normalizeBrowserAction('refresh')).toBe('reload');
    expect(normalizeBrowserAction('dance')).toBeNull();
    expect(normalizeBrowserAction(undefined)).toBeNull();
  });

  it('declares per-action permission targets (spec matrix)', () => {
    const tool = createBrowserTool(stubManager({ local: 'http://localhost:5173/', remote: 'https://shop.example.com/cart', file: 'file:///C:/site/index.html' }));
    const target = (args: Record<string, unknown>, sessionId = 'none') => tool.permissionTarget!(args, { sessionId, workspace: path.resolve('/tmp/ws') });

    // open: local hosts and files are allowed, other hosts use network rules
    expect(target({ action: 'open', url: 'http://localhost:5173' })).toEqual({ cls: 'read' });
    expect(target({ action: 'open', url: '127.0.0.1:3000/x' })).toEqual({ cls: 'read' });
    expect(target({ action: 'open', url: 'http://[::1]:8080/' })).toEqual({ cls: 'read' });
    expect(target({ action: 'open', url: '0.0.0.0:3000' })).toEqual({ cls: 'read' });
    expect(target({ action: 'open', url: 'file:///C:/site/index.html' })).toEqual({ cls: 'read' });
    expect(target({ action: 'open', url: 'index.html' })).toEqual({ cls: 'read' });
    expect(target({ action: 'open', url: 'https://Example.com/docs?q=1' })).toEqual({
      cls: 'network',
      url: 'https://example.com/docs?q=1',
      rule: 'network:example.com',
      label: 'Always allow opening pages on example.com in this session',
      description: 'Open https://example.com/docs?q=1 in the browser',
    });
    expect(target({ action: 'navigate', url: 'github.com' })).toMatchObject({ cls: 'network', rule: 'network:github.com' });
    expect(target({ action: 'open', url: 'javascript:alert(1)' })).toEqual({ cls: 'read' });
    expect(target({ action: 'open' })).toEqual({ cls: 'read' });

    // eval: execute on non-local pages, read on local ones; never in plan mode
    expect(target({ action: 'eval', script: 'document.cookie' }, 'remote')).toEqual({
      cls: 'execute',
      rule: BROWSER_EVAL_RULE,
      label: BROWSER_EVAL_LABEL,
      description: 'Run JavaScript on shop.example.com: document.cookie',
      planModeDenyReason: PLAN_MODE_BROWSER_REASON,
    });
    expect(BROWSER_EVAL_RULE).toBe('browser-eval');
    expect(target({ action: 'eval', script: '1' }, 'local')).toEqual({ cls: 'read', planModeDenyReason: PLAN_MODE_BROWSER_REASON });
    expect(target({ action: 'eval', script: '1' }, 'file')).toEqual({ cls: 'read', planModeDenyReason: PLAN_MODE_BROWSER_REASON });
    expect(target({ action: 'eval', script: '1' })).toEqual({ cls: 'read', planModeDenyReason: PLAN_MODE_BROWSER_REASON });

    // interactions are read-class (no prompt) but not allowed in plan mode
    for (const action of ['click', 'type', 'press']) {
      expect(target({ action, text: 'Add' }, 'remote')).toEqual({ cls: 'read', planModeDenyReason: PLAN_MODE_BROWSER_REASON });
    }
    // looking is always fine
    for (const action of ['snapshot', 'screenshot', 'console', 'wait', 'tabs', 'close', 'reload', 'back']) {
      expect(target({ action }, 'remote')).toEqual({ cls: 'read' });
    }
    expect(PLAN_MODE_BROWSER_REASON).toContain('Plan mode');
  });

  it('describes calls for the UI and permission prompts', () => {
    const d = (args: Record<string, unknown>) => browserTool.describe(args);
    expect(d({ action: 'open', url: 'http://localhost:5173' })).toBe('Open http://localhost:5173');
    expect(d({ action: 'open', url: 'http://localhost:5173/b', new_tab: true })).toBe('Open http://localhost:5173/b in a new tab');
    expect(d({ action: 'click', text: 'Add' })).toBe('Click "Add"');
    expect(d({ action: 'click', role: 'button', name: 'Save' })).toBe('Click button "Save"');
    expect(d({ action: 'click', ref: '[ref=e12]' })).toBe('Click ref e12');
    expect(d({ action: 'click', x: 10.4, y: 20.6 })).toBe('Click (10, 21)');
    expect(d({ action: 'type', label: 'Email', text: 'ada@example.com' })).toBe('Type "ada@example.com" into field "Email"');
    expect(d({ action: 'press', key: 'ctrl+a' })).toBe('Press Control+a');
    expect(d({ action: 'screenshot' })).toBe('Screenshot of the page');
    expect(d({ action: 'console' })).toBe('Read the browser console');
    expect(d({ action: 'eval', script: 'document.title' })).toBe('Run JavaScript in the page: document.title');
    expect(d({ action: 'wait', text: 'Saved' })).toBe('Wait for "Saved"');
    expect(d({ action: 'wait' })).toBe('Wait for the page to load');
    expect(d({ action: 'tabs', tab_action: 'switch', index: 1 })).toBe('Switch to tab 1');
    expect(d({ action: 'tabs' })).toBe('List browser tabs');
    expect(d({ action: 'close' })).toBe('Close the browser');
    expect(d({ action: '???' })).toBe('Use the browser');
  });

  it('ranks snapshot lines by similarity for "not found" hints', () => {
    expect(textSimilarity('Add', 'Add')).toBe(1);
    expect(textSimilarity('Adde', 'Add')).toBeGreaterThan(0.5);
    expect(textSimilarity('Save', 'Add')).toBeLessThan(0.35);
    const snapshot = [
      '- generic [ref=e1]:',
      '  - heading "Items" [level=1] [ref=e2]',
      '  - paragraph [ref=e3]: Idle',
      '  - button "Add" [ref=e4]',
      '  - textbox "Name" [ref=e5]',
      '  - button "Save" [ref=e6]',
      '  - link "Open second in a new tab" [ref=e7]:',
      '    - /url: /second',
    ].join('\n');
    const lines = closestSnapshotLines(snapshot, 'Adde', 3);
    expect(lines[0]).toBe('- button "Add" [ref=e4]');
    expect(lines).toHaveLength(3);
    expect(lines.every((l) => !l.includes('/url'))).toBe(true);
    expect(closestSnapshotLines(snapshot, 'second tab')[0]).toBe('- link "Open second in a new tab" [ref=e7]');
  });

  it('formats console entries as [level] text (url:line)', () => {
    const base: ConsoleEntry = { id: 1, level: 'error', text: 'boom', url: 'http://localhost:5173/app.js', line: 12, timestamp: 0 };
    expect(formatConsoleEntry(base)).toBe('[error] boom (http://localhost:5173/app.js:12)');
    expect(formatConsoleEntry({ ...base, line: null })).toBe('[error] boom (http://localhost:5173/app.js)');
    expect(formatConsoleEntry({ ...base, level: 'network', text: '404 GET http://localhost:5173/x.json', url: 'http://localhost:5173/x.json' })).toBe(
      '[network] 404 GET http://localhost:5173/x.json',
    );
    expect(formatConsoleEntry({ ...base, level: 'log', url: null })).toBe('[log] boom');
  });

  it('reports invalid calls with actionable errors without launching a browser', async () => {
    const mgr = new BrowserManager();
    mgr.configure({ getSettings: () => testSettings() });
    const tool = createBrowserTool(mgr);
    const ctx = makeCtx(path.resolve('/tmp/ws'));

    const bad = await tool.execute({ action: 'dance' }, ctx);
    expect(bad.isError).toBe(true);
    expect(bad.content).toContain('"action" must be one of open, snapshot, click, type, press, screenshot, console, eval, wait, tabs, close');

    const noUrl = await tool.execute({ action: 'open' }, ctx);
    expect(noUrl.isError).toBe(true);
    expect(noUrl.content).toContain('"url" is required');

    const script = await tool.execute({ action: 'open', url: 'javascript:alert(1)' }, ctx);
    expect(script.isError).toBe(true);
    expect(script.content).toContain("can't be opened");

    for (const action of ['snapshot', 'click', 'screenshot', 'wait', 'reload']) {
      const r = await tool.execute({ action, text: 'x' }, ctx);
      expect(r.isError, action).toBe(true);
      expect(r.content, action).toBe(`Error: ${NO_PAGE_MESSAGE}`);
      expect(disp(r).summary).toBe('No page open');
    }
    const evalNoScript = await tool.execute({ action: 'eval' }, ctx);
    expect(evalNoScript.content).toContain('eval needs "script"');
    const typeNoText = await tool.execute({ action: 'type', label: 'Name' }, ctx);
    expect(typeNoText.content).toContain('type needs "text"');

    const consoleEmpty = await tool.execute({ action: 'console' }, ctx);
    expect(consoleEmpty.isError).toBeFalsy();
    expect(consoleEmpty.content).toBe('No new console errors (no page is open — open one first).');

    const tabs = await tool.execute({ action: 'tabs' }, ctx);
    expect(tabs.content).toContain('No tabs are open');
    const badTabs = await tool.execute({ action: 'tabs', tab_action: 'new' }, ctx);
    expect(badTabs.isError).toBe(true);
    expect(badTabs.content).toContain('new_tab');

    const close = await tool.execute({ action: 'close' }, ctx);
    expect(close.content).toBe('The browser was not open in this session.');
    await mgr.closeAll();
  });
});

describe.runIf(hasSupportedBrowser())('browser tool (real Edge, headless)', () => {
  let site: TestSite;
  let mgr: BrowserManager;
  let tool: ToolDefinition;
  let ws: string;

  beforeAll(async () => {
    site = await startTestSite();
    ws = makeFileWorkspace('lc-browser-tool-');
    mgr = new BrowserManager();
    mgr.configure({ getSettings: () => testSettings() });
    tool = createBrowserTool(mgr);
  }, 60_000);

  afterAll(async () => {
    await mgr?.closeAll();
    await site?.close();
    if (ws) fs.rmSync(ws, { recursive: true, force: true });
  }, 60_000);

  const run = (ctx: ToolContext, args: Record<string, unknown>) => tool.execute(args, ctx);
  const evalText = async (ctx: ToolContext, script: string) => (await mgr.evaluate(ctx.sessionId, script)).text;

  it('opens a page: status, title, console errors so far and a snapshot', async () => {
    const ctx = makeCtx(ws);
    const r = await run(ctx, { action: 'open', url: `${site.base}/` });
    expect(r.isError).toBeFalsy();
    expect(r.content).toContain(`Opened ${site.base}/ — HTTP 200 — "Test App"`);
    expect(r.content).toContain('Console errors so far: 2');
    expect(r.content).toMatch(new RegExp(`\\[error\\] boom-console \\(${site.base.replace(/[.]/g, '\\.')}/:\\d+\\)`));
    expect(r.content).toContain(`[network] 404 GET ${site.base}/missing.json`);
    expect(r.content).toContain('Page snapshot:');
    expect(r.content).toMatch(/button "Add"(?: \[[^\]]+\])* \[ref=e\d+\]/);
    expect(disp(r)).toEqual({
      kind: 'browser',
      action: 'open',
      url: `${site.base}/`,
      title: 'Test App',
      screenshot: null,
      consoleErrors: 2,
      summary: `Opened 127.0.0.1:${site.port} · HTTP 200`,
    });
    expect(mgr.getState(ctx.sessionId).lastAgentActionAt).not.toBeNull();

    const notFound = await run(ctx, { action: 'open', url: `${site.base}/nope` });
    expect(notFound.isError).toBeFalsy();
    expect(notFound.content).toContain('— HTTP 404');
    expect(notFound.content).toContain('Warning: the server answered HTTP 404 (not found');
    await run(ctx, { action: 'close' });
  });

  it('explains that nothing is listening on a local port', async () => {
    const ctx = makeCtx(ws);
    const port = await freePort();
    const r = await run(ctx, { action: 'open', url: `http://localhost:${port}` });
    expect(r.isError).toBe(true);
    expect(r.content).toContain(`Nothing is listening on port ${port}`);
    expect(r.content).toContain('start_process');
    expect(disp(r)).toMatchObject({ action: 'open', summary: `Could not open localhost:${port}` });
    await run(ctx, { action: 'close' });
  });

  it('clicks by text, role + name, selector, ref and coordinates', async () => {
    const ctx = makeCtx(ws);
    const opened = await run(ctx, { action: 'open', url: `${site.base}/` });
    const ref = /button "Add"(?: \[[^\]]+\])* \[ref=(e\d+)\]/.exec(opened.content)?.[1];
    expect(ref).toBeTruthy();

    const byText = await run(ctx, { action: 'click', text: 'Add' });
    expect(byText.isError).toBeFalsy();
    expect(byText.content).toMatch(/^Clicked "Add"\./);
    expect(byText.content).toContain(`Page: ${site.base}/ — "Test App"`);
    expect(byText.content).toContain('No new console errors.');
    expect(byText.content).toContain('Clicked 1');
    expect(disp(byText)).toMatchObject({ action: 'click', summary: 'Clicked "Add"', title: 'Test App' });

    const byRole = await run(ctx, { action: 'click', role: 'button', name: 'Add' });
    expect(byRole.content).toMatch(/^Clicked button "Add"\./);
    const bySelector = await run(ctx, { action: 'click', selector: '#add' });
    expect(bySelector.content).toMatch(/^Clicked selector "#add"\./);
    const byRef = await run(ctx, { action: 'click', ref: `[ref=${ref}]` });
    expect(byRef.isError).toBeFalsy();
    expect(byRef.content).toMatch(new RegExp(`^Clicked ref ${ref}\\.`));
    expect(await evalText(ctx, 'document.getElementById("status").textContent')).toBe('Clicked 4');

    const rect = JSON.parse(await evalText(ctx, 'JSON.stringify(document.getElementById("add").getBoundingClientRect())')) as {
      x: number;
      y: number;
      width: number;
      height: number;
    };
    const byXY = await run(ctx, { action: 'click', x: rect.x + rect.width / 2, y: rect.y + rect.height / 2 });
    expect(byXY.content).toMatch(/^Clicked at \(\d+, \d+\)\./);
    expect(byXY.content).toContain('Clicked 5');

    const ambiguous = await run(ctx, { action: 'click', role: 'button' });
    expect(ambiguous.content).toContain('elements matched; clicked the first visible one');

    const missing = await run(ctx, { action: 'click', text: 'Adde' });
    expect(missing.isError).toBe(true);
    expect(missing.content).toContain(`Error: no element matching "Adde" was found on ${site.base}/.`);
    expect(missing.content).toContain('Closest elements on the page:');
    expect(missing.content).toMatch(/- button "Add"(?: \[[^\]]+\])* \[ref=e\d+\]/);
    expect(missing.content).toMatch(/Target one of them by ref, e\.g\. \{"ref": "e\d+"\}/);

    const staleRef = await run(ctx, { action: 'click', ref: 'e9999' });
    expect(staleRef.isError).toBe(true);
    expect(staleRef.content).toContain('e9999');

    const noTarget = await run(ctx, { action: 'click' });
    expect(noTarget.isError).toBe(true);
    expect(noTarget.content).toContain('click needs a target');
    await run(ctx, { action: 'close' });
  }, 90_000);

  it('reports navigation and new tabs after a click, and manages tabs', async () => {
    const ctx = makeCtx(ws);
    await run(ctx, { action: 'open', url: `${site.base}/` });
    const newTab = await run(ctx, { action: 'click', text: 'Open second in a new tab' });
    expect(newTab.isError).toBeFalsy();
    expect(newTab.content).toContain('A new tab opened (2 tabs); it is now the active tab.');
    expect(newTab.content).toContain('Welcome to the second page.');

    const list = await run(ctx, { action: 'tabs' });
    expect(list.content).toBe(`Tabs (2):\n0: "Test App" ${site.base}/\n1: [active] "Second" ${site.base}/second`);
    expect(disp(list)).toMatchObject({ action: 'tabs', summary: 'Listed 2 tabs' });

    const switched = await run(ctx, { action: 'tabs', tab_action: 'switch', index: 0 });
    expect(switched.content).toContain('Switched to tab 0.');
    expect(switched.content).toContain(`Page: ${site.base}/ — "Test App"`);

    const navigated = await run(ctx, { action: 'click', text: 'Go to second' });
    expect(navigated.content).toContain(`Navigated to ${site.base}/second — "Second"`);

    const back = await run(ctx, { action: 'back' });
    expect(back.content).toContain('Went back.');
    expect(back.content).toContain(`Navigated to ${site.base}/ — "Test App"`);
    const reload = await run(ctx, { action: 'reload' });
    expect(reload.content).toContain('Reloaded the page.');
    expect(disp(reload)).toMatchObject({ action: 'reload', summary: 'Reloaded the page' });

    const closeTab = await run(ctx, { action: 'tabs', tab_action: 'close', index: 1 });
    expect(closeTab.content).toContain(`Closed tab 1 ("Second" ${site.base}/second).`);
    expect(closeTab.content).toContain(`0: [active] "Test App" ${site.base}/`);

    const opened = await run(ctx, { action: 'open', url: `${site.base}/second`, new_tab: true });
    expect(opened.content).toContain('Opened in a new tab (2 tabs open).');
    const badIndex = await run(ctx, { action: 'tabs', tab_action: 'switch', index: 9 });
    expect(badIndex.isError).toBe(true);
    expect(badIndex.content).toContain('There is no tab 9');

    const closed = await run(ctx, { action: 'close' });
    expect(closed.content).toBe('Closed the browser (2 tabs). Open a page again with {"action": "open", "url": "…"}.');
    expect(disp(closed)).toMatchObject({ action: 'close', url: null, title: null, summary: 'Closed the browser' });
    expect(mgr.getState(ctx.sessionId).open).toBe(false);
    const after = await run(ctx, { action: 'snapshot' });
    expect(after.isError).toBe(true);
    expect(after.content).toBe(`Error: ${NO_PAGE_MESSAGE}`);
  }, 90_000);

  it('types into fields by label, placeholder, ref and selects options; press submits', async () => {
    const ctx = makeCtx(ws);
    const opened = await run(ctx, { action: 'open', url: `${site.base}/` });

    const typed = await run(ctx, { action: 'type', label: 'Name', text: 'Ada', submit: true });
    expect(typed.isError).toBeFalsy();
    expect(typed.content).toMatch(/^Typed "Ada" into field "Name" and pressed Enter\./);
    expect(typed.content).toContain('Hello, Ada!');
    expect(disp(typed)).toMatchObject({ action: 'type', summary: 'Typed into "Name" + Enter' });

    const byPlaceholder = await run(ctx, { action: 'type', placeholder: 'Your name', text: 'Bob' });
    expect(byPlaceholder.content).toMatch(/^Typed "Bob" into field with placeholder "Your name"\./);
    expect(await evalText(ctx, 'document.getElementById("name").value')).toBe('Bob');

    const textboxRef = /textbox "Name"(?: \[[^\]]+\])* \[ref=(e\d+)\]/.exec(opened.content)?.[1];
    expect(textboxRef).toBeTruthy();
    const byRef = await run(ctx, { action: 'type', ref: textboxRef, text: 'Cy' });
    expect(byRef.isError).toBeFalsy();
    expect(await evalText(ctx, 'document.getElementById("name").value')).toBe('Cy');

    const select = await run(ctx, { action: 'type', label: 'Color', text: 'Green' });
    expect(select.isError).toBeFalsy();
    expect(await evalText(ctx, 'document.getElementById("color").value')).toBe('g');

    const pressed = await run(ctx, { action: 'press', key: 'enter', selector: '#name' });
    expect(pressed.isError).toBeFalsy();
    expect(pressed.content).toMatch(/^Pressed Enter in selector "#name"\./);
    expect(pressed.content).toContain('Hello, Cy!');
    expect(disp(pressed)).toMatchObject({ action: 'press', summary: 'Pressed Enter' });

    // focused element: the name field still has focus
    const focusedType = await run(ctx, { action: 'type', text: '!' });
    expect(focusedType.content).toMatch(/^Typed "!" into the focused element\./);
    expect(await evalText(ctx, 'document.getElementById("name").value')).toBe('Cy!');
    const selectAll = await run(ctx, { action: 'press', key: 'ctrl+a' });
    expect(selectAll.content).toMatch(/^Pressed Control\+a\./);
    await run(ctx, { action: 'press', key: 'Backspace' });
    expect(await evalText(ctx, 'document.getElementById("name").value')).toBe('');

    const unknownKey = await run(ctx, { action: 'press', key: 'Hyper+Zap' });
    expect(unknownKey.isError).toBe(true);
    expect(unknownKey.content).toContain('unknown key');

    const missingField = await run(ctx, { action: 'type', label: 'Email', text: 'x' });
    expect(missingField.isError).toBe(true);
    expect(missingField.content).toContain('no input field matching field "Email"');
    await run(ctx, { action: 'close' });
  }, 90_000);

  it('takes screenshots as images for the agent loop', async () => {
    const ctx = makeCtx(ws);
    await run(ctx, { action: 'open', url: `${site.base}/` });
    const shot = await run(ctx, { action: 'screenshot', question: 'Is the Add button visible?' });
    expect(shot.isError).toBeFalsy();
    expect(shot.content).toBe(
      `Screenshot of ${site.base}/ — "Test App" (800×600).\nThe page has 2 console errors — read them with {"action": "console"}.\nQuestion: Is the Add button visible?`,
    );
    expect(shot.images).toHaveLength(1);
    const image = shot.images![0];
    expect(image).toMatchObject({ mimeType: 'image/png', source: 'browser', origin: `${site.base}/` });
    expect(Buffer.isBuffer(image.data)).toBe(true);
    expect(pngSize(image.data as Buffer)).toEqual({ width: 800, height: 600 });
    expect(disp(shot)).toEqual({
      kind: 'browser',
      action: 'screenshot',
      url: `${site.base}/`,
      title: 'Test App',
      screenshot: null,
      consoleErrors: 2,
      summary: 'Took a screenshot',
    });

    const element = await run(ctx, { action: 'screenshot', selector: '#add' });
    expect(element.content).toContain('element "#add"');
    expect(pngSize(element.images![0].data as Buffer)!.width).toBeLessThan(200);
    const full = await run(ctx, { action: 'screenshot', full_page: true });
    expect(full.content).toContain(', full page)');
    const missing = await run(ctx, { action: 'screenshot', selector: '#nope' });
    expect(missing.isError).toBe(true);
    expect(missing.images).toBeUndefined();
    await run(ctx, { action: 'close' });
  });

  it('reads console entries: errors by default, only new ones, all levels on request', async () => {
    const ctx = makeCtx(ws);
    await run(ctx, { action: 'open', url: `${site.base}/` });
    const first = await run(ctx, { action: 'console' });
    expect(first.isError).toBeFalsy();
    expect(first.content.split('\n')[0]).toBe(`2 new console errors on ${site.base}/:`);
    expect(first.content).toMatch(/\[error\] boom-console \(http:\/\/127\.0\.0\.1:\d+\/:\d+\)/);
    expect(first.content).toContain(`[network] 404 GET ${site.base}/missing.json`);
    expect(disp(first)).toMatchObject({ action: 'console', consoleErrors: 2, summary: 'Read console · 2 errors' });

    const second = await run(ctx, { action: 'console' });
    expect(second.content).toBe(`No new console errors on ${site.base}/.`);
    expect(disp(second).summary).toBe('Read console · 0 errors');

    const all = await run(ctx, { action: 'console', level: 'all', only_new: false });
    expect(all.content).toContain('console entries');
    expect(all.content).toContain('[log] hello-log');
    expect(all.content).toContain(`[info] Navigated to ${site.base}/`);

    await run(ctx, { action: 'open', url: `${site.base}/error` });
    const pageError = await run(ctx, { action: 'console', level: 'warning' });
    expect(pageError.content).toContain('[pageerror] ReferenceError: itemz is not defined');
    await run(ctx, { action: 'close' });
  });

  it('evaluates scripts and reports exceptions', async () => {
    const ctx = makeCtx(ws);
    await run(ctx, { action: 'open', url: `${site.base}/` });
    const count = await run(ctx, { action: 'eval', script: 'document.querySelectorAll("button").length' });
    expect(count.isError).toBeFalsy();
    expect(count.content).toBe('Result (number):\n2');
    expect(disp(count)).toMatchObject({ action: 'eval', summary: 'Ran a script' });

    const obj = await run(ctx, { action: 'eval', script: 'return { title: document.title, clicks: window.clicks }' });
    expect(obj.content.startsWith('Result (object):')).toBe(true);
    expect(JSON.parse(obj.content.slice('Result (object):\n'.length))).toEqual({ title: 'Test App', clicks: 0 });

    const logged = await run(ctx, { action: 'eval', script: 'console.error("from eval"); "done"' });
    expect(logged.content).toContain('Result (string):\ndone');
    expect(logged.content).toContain('New console errors: 1');
    expect(logged.content).toContain('[error] from eval');

    const long = await run(ctx, { action: 'eval', script: '"x".repeat(20000)' });
    expect(long.content.length).toBeLessThan(4200);

    const thrown = await run(ctx, { action: 'eval', script: 'missingFn()' });
    expect(thrown.isError).toBe(true);
    expect(thrown.content).toContain('The script threw an error:');
    expect(thrown.content).toContain('ReferenceError: missingFn is not defined');
    expect(disp(thrown).summary).toBe('Script threw an error');
    await run(ctx, { action: 'close' });
  });

  it('waits for text, selectors and page load; times out with context', async () => {
    const ctx = makeCtx(ws);
    await run(ctx, { action: 'open', url: `${site.base}/delayed` });
    const waited = await run(ctx, { action: 'wait', text: 'Ready now' });
    expect(waited.isError).toBeFalsy();
    expect(waited.content).toMatch(/^Text "Ready now" appeared after/);
    expect(waited.content).toContain('Ready now');
    expect(disp(waited)).toMatchObject({ action: 'wait', summary: 'Waited for Ready now' });

    const bySelector = await run(ctx, { action: 'wait', selector: '#msg' });
    expect(bySelector.content).toMatch(/^Selector "#msg" appeared after/);
    const settled = await run(ctx, { action: 'wait' });
    expect(settled.content).toMatch(/^The page settled after/);

    const started = Date.now();
    const timeout = await run(ctx, { action: 'wait', text: 'Never shown', timeout_ms: 600 });
    expect(timeout.isError).toBe(true);
    expect(timeout.content).toContain('Error: text "Never shown" did not appear within 0.6s.');
    expect(timeout.content).toContain('Page snapshot (excerpt):');
    expect(Date.now() - started).toBeLessThan(8000);
    await run(ctx, { action: 'close' });
  });

  it('opens a file:// page relative to the workspace and snapshots a selector', async () => {
    const ctx = makeCtx(ws);
    const opened = await run(ctx, { action: 'open', url: 'index.html' });
    const fileUrl = pathToFileURL(path.join(ws, 'index.html')).href;
    expect(opened.isError).toBeFalsy();
    expect(opened.content).toContain(`Opened ${fileUrl} — "Local File"`);
    expect(opened.content).not.toContain('HTTP');
    expect(disp(opened).summary).toBe(`Opened ${path.basename(ws)}/index.html`);

    await run(ctx, { action: 'click', text: 'Add item' });
    const second = await run(ctx, { action: 'click', text: 'Add item' });
    expect(second.content).toContain('item 2');
    const snap = await run(ctx, { action: 'snapshot', selector: '#list' });
    expect(snap.content).toContain('Snapshot of "#list":');
    expect(snap.content).toContain('item 1');
    expect(snap.content).not.toContain('button "Add item"');
    const full = await run(ctx, { action: 'snapshot' });
    expect(full.content).toContain(`Page: ${fileUrl} — "Local File"`);
    expect(full.content).toMatch(/button "Add item"(?: \[[^\]]+\])* \[ref=e\d+\]/);
    expect(disp(full)).toMatchObject({ action: 'snapshot', summary: 'Read the page' });
    const missing = await run(ctx, { action: 'snapshot', selector: '#nope' });
    expect(missing.isError).toBe(true);
    await run(ctx, { action: 'close' });
  });

  it('stops waiting when the run is aborted', async () => {
    const controller = new AbortController();
    const ctx = makeCtx(ws, { signal: controller.signal });
    await run(ctx, { action: 'open', url: `${site.base}/second` });
    const started = Date.now();
    const pending = run(ctx, { action: 'wait', text: 'never-appears', timeout_ms: 60_000 });
    await sleep(400);
    controller.abort();
    await expect(pending).rejects.toMatchObject({ name: 'AbortError' });
    expect(Date.now() - started).toBeLessThan(5000);
    await expect(run(ctx, { action: 'snapshot' })).rejects.toMatchObject({ name: 'AbortError' });
    await mgr.closeSession(ctx.sessionId);
  });
});
