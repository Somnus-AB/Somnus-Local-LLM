import { describe, expect, it } from 'vitest';
import type { ConsoleEntry, ProcessInfo, TerminalInfo } from '../../src/shared/protocol';
import * as L from '../../src/web/state/devtoolsLogic';

const term = (id: string, patch: Partial<TerminalInfo> = {}): TerminalInfo => ({
  id,
  sessionId: 's1',
  name: `Terminal ${id.slice(1)}`,
  cwd: 'C:\\work',
  shell: 'powershell',
  pid: 100,
  status: 'running',
  exitCode: null,
  createdBy: 'user',
  cols: 120,
  rows: 32,
  createdAt: 1,
  ...patch,
});

const proc = (id: string, patch: Partial<ProcessInfo> = {}): ProcessInfo => ({
  id,
  sessionId: 's1',
  name: 'dev',
  command: 'npm run dev',
  cwd: 'C:\\work',
  status: 'running',
  exitCode: null,
  pid: 200,
  startedAt: 1,
  endedAt: null,
  ...patch,
});

const entry = (id: number, timestamp: number, level: ConsoleEntry['level'] = 'log'): ConsoleEntry => ({
  id,
  level,
  text: `message ${id}`,
  url: null,
  line: null,
  timestamp,
});

describe('right panel width', () => {
  it('clamps to 320 px … 70 % of the viewport', () => {
    expect(L.clampPanelWidth(100, 1600)).toBe(320);
    expect(L.clampPanelWidth(5000, 1600)).toBe(1120);
    expect(L.clampPanelWidth(500.4, 1600)).toBe(500);
    expect(L.clampPanelWidth(Number.NaN, 1600)).toBe(L.PANEL_DEFAULT_WIDTH);
    expect(L.clampPanelWidth(400, 300)).toBe(320);
  });

  it('expands to 60 %', () => {
    expect(L.expandedPanelWidth(2000)).toBe(1200);
    expect(L.expandedPanelWidth(400)).toBe(320);
  });
});

describe('terminal helpers', () => {
  it('merges the replay buffer with live chunks without duplicates', () => {
    expect(L.mergeReplay('abc', [])).toBe('abc');
    expect(L.mergeReplay('hello world', ['world', '!'])).toBe('hello world!');
    expect(L.mergeReplay('abc', ['x', 'y'])).toBe('abcxy');
    expect(L.mergeReplay('ab', ['b', 'c'])).toBe('abc');
    expect(L.mergeReplay('', ['a'])).toBe('a');
  });

  it('builds and parses sub-tab keys', () => {
    expect(L.terminalTabKey('terminal', 't1')).toBe('t:t1');
    expect(L.terminalTabKey('process', 'p3')).toBe('p:p3');
    expect(L.parseTerminalTabKey('p:p3')).toEqual({ kind: 'process', id: 'p3' });
    expect(L.parseTerminalTabKey('t:t12')).toEqual({ kind: 'terminal', id: 't12' });
    expect(L.parseTerminalTabKey('x')).toBeNull();
    expect(L.parseTerminalTabKey(null)).toBeNull();
  });

  it('picks the selected tab, else the newest running terminal, else a process', () => {
    const terminals = [term('t1', { createdAt: 1 }), term('t2', { createdAt: 5, status: 'exited', exitCode: 0 })];
    const processes = [proc('p1', { startedAt: 1, status: 'exited', exitCode: 0 }), proc('p2', { startedAt: 0 })];
    expect(L.pickTerminalTab('t:t2', terminals, processes)).toBe('t:t2');
    expect(L.pickTerminalTab('p:p1', terminals, processes)).toBe('p:p1');
    expect(L.pickTerminalTab('t:t9', terminals, processes)).toBe('t:t1');
    expect(L.pickTerminalTab(null, [term('t2', { status: 'exited' })], processes)).toBe('t:t2');
    expect(L.pickTerminalTab(undefined, [], processes)).toBe('p:p2');
    expect(L.pickTerminalTab(null, [], [])).toBeNull();
  });

  it('sorts terminals and processes by creation', () => {
    expect(L.sortTerminals([term('t10', { createdAt: 2 }), term('t2', { createdAt: 2 }), term('t1', { createdAt: 1 })]).map((t) => t.id)).toEqual([
      't1',
      't2',
      't10',
    ]);
    expect(L.sortProcesses([proc('p2', { startedAt: 9 }), proc('p1', { startedAt: 3 })]).map((p) => p.id)).toEqual(['p1', 'p2']);
  });

  it('labels status and counts running items per session', () => {
    expect(L.terminalStatusLabel({ status: 'running', exitCode: null })).toBe('Running');
    expect(L.terminalStatusLabel({ status: 'exited', exitCode: null })).toBe('Exited');
    expect(L.terminalStatusLabel({ status: 'exited', exitCode: 1 })).toBe('Exited (1)');
    const terminals = [term('t1'), term('t2', { status: 'exited' }), term('t3', { sessionId: 's2' })];
    const processes = [proc('p1'), proc('p2', { status: 'killed' })];
    expect(L.countRunning(terminals, processes, 's1')).toBe(2);
    expect(L.countRunning(terminals, processes, 's2')).toBe(1);
    expect(L.countRunning(terminals, processes, null)).toBe(0);
  });

  it('estimates an initial pty size', () => {
    expect(L.estimateTerminalSize(800, 340)).toEqual({ cols: 102, rows: 20 });
    expect(L.estimateTerminalSize(0, 0)).toEqual({ cols: 40, rows: 10 });
    expect(L.estimateTerminalSize(Number.NaN, 100_000)).toEqual({ cols: 40, rows: 200 });
  });
});

describe('browser URL bar', () => {
  it('normalizes what the user typed', () => {
    const ok = (input: string) => {
      const r = L.normalizeBrowserUrl(input);
      return r.ok ? r.url : `ERR: ${r.error}`;
    };
    expect(ok('localhost:5173')).toBe('http://localhost:5173/');
    expect(ok('127.0.0.1:3000/x')).toBe('http://127.0.0.1:3000/x');
    expect(ok('192.168.1.10:8080')).toBe('http://192.168.1.10:8080/');
    expect(ok('myhost:3000')).toBe('http://myhost:3000/');
    expect(ok('example.com')).toBe('https://example.com/');
    expect(ok('"https://a.dev"')).toBe('https://a.dev/');
    expect(ok('C:\\app\\index.html')).toBe('file:///C:/app/index.html');
    expect(ok('about:blank')).toBe('about:blank');
  });

  it('rejects unusable input', () => {
    expect(L.normalizeBrowserUrl('').ok).toBe(false);
    expect(L.normalizeBrowserUrl('javascript:alert(1)').ok).toBe(false);
    expect(L.normalizeBrowserUrl('foo bar').ok).toBe(false);
    expect(L.normalizeBrowserUrl('ftp://files.example.com').ok).toBe(false);
  });

  it('shortens URLs for labels', () => {
    expect(L.shortUrl('http://localhost:5173/')).toBe('localhost:5173');
    expect(L.shortUrl('https://example.com/a/b?q=1')).toBe('example.com/a/b?q=1');
    expect(L.shortUrl('file:///C:/app/index.html')).toBe('C:/app/index.html');
    expect(L.shortUrl(null)).toBe('');
    const long = L.shortUrl(`https://example.com/${'a'.repeat(100)}`, 20);
    expect(long).toHaveLength(20);
    expect(long.endsWith('…')).toBe(true);
  });
});

describe('browser input passthrough', () => {
  it('maps displayed coordinates to viewport CSS pixels', () => {
    const vp = { width: 1280, height: 800 };
    expect(L.mapToViewport(320, 200, 640, 400, vp)).toEqual({ x: 640, y: 400 });
    expect(L.mapToViewport(-10, 900, 640, 400, vp)).toEqual({ x: 0, y: 800 });
    expect(L.mapToViewport(10, 10, 0, 400, vp)).toEqual({ x: 0, y: 0 });
    expect(L.mapToViewport(1, 1, 3, 3, vp)).toEqual({ x: 426.7, y: 266.7 });
  });

  it('translates modifiers, buttons and keys to CDP', () => {
    expect(L.cdpModifiers({ altKey: true, ctrlKey: true, metaKey: false, shiftKey: true })).toBe(11);
    expect(L.cdpModifiers({ altKey: false, ctrlKey: false, metaKey: true, shiftKey: false })).toBe(4);
    expect([0, 1, 2].map(L.mouseButtonName)).toEqual(['left', 'middle', 'right']);
    expect([1, 2, 4, 0].map(L.pressedButtonName)).toEqual(['left', 'right', 'middle', null]);
    const k = (key: string, mods: Partial<{ ctrlKey: boolean; metaKey: boolean; altKey: boolean }> = {}) =>
      L.keyText({ key, ctrlKey: false, metaKey: false, altKey: false, ...mods });
    expect(k('Enter')).toBe('\r');
    expect(k('a')).toBe('a');
    expect(k('a', { ctrlKey: true })).toBeUndefined();
    expect(k('@', { ctrlKey: true, altKey: true })).toBe('@');
    expect(k('ArrowLeft')).toBeUndefined();
    expect(k('c', { metaKey: true })).toBeUndefined();
  });

  it('leaves paste shortcuts and composition keys to the browser', () => {
    const f = (key: string, mods: Partial<{ ctrlKey: boolean; metaKey: boolean; altKey: boolean; shiftKey: boolean }> = {}) =>
      L.shouldForwardKey({ key, ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, ...mods });
    expect(f('v', { ctrlKey: true })).toBe(false);
    expect(f('V', { metaKey: true })).toBe(false);
    expect(f('Insert', { shiftKey: true })).toBe(false);
    expect(f('Dead')).toBe(false);
    expect(f('a')).toBe(true);
    expect(f('v', { ctrlKey: true, altKey: true })).toBe(true);
  });

  it('converts wheel deltas to pixels', () => {
    expect(L.wheelDeltaPixels(0, 3, 1, 800)).toEqual({ deltaX: 0, deltaY: 48 });
    expect(L.wheelDeltaPixels(0, 1, 2, 600)).toEqual({ deltaX: 0, deltaY: 600 });
    expect(L.wheelDeltaPixels(0, 1, 2, 0)).toEqual({ deltaX: 0, deltaY: 800 });
    expect(L.wheelDeltaPixels(5, -7, 0, 800)).toEqual({ deltaX: 5, deltaY: -7 });
  });

  it('shows the agent pill for 3 s after an agent action', () => {
    expect(L.isAgentActive(1000, 2000)).toBe(true);
    expect(L.isAgentActive(1000, 4001)).toBe(false);
    expect(L.isAgentActive(null, 2000)).toBe(false);
    expect(L.isAgentActive(10_000, 2000)).toBe(false);
  });
});

describe('console entries', () => {
  it('counts errors (error, pageerror, network)', () => {
    expect(L.countErrors([entry(1, 1, 'log'), entry(2, 2, 'error'), entry(3, 3, 'pageerror'), entry(4, 4, 'network'), entry(5, 5, 'warning')])).toBe(3);
    expect(L.isErrorEntry({ level: 'warning' })).toBe(false);
  });

  it('merges snapshots and events: dedupe, order, cap and clear', () => {
    const a = entry(1, 10);
    const b = entry(2, 20);
    const existing = [a, b];
    expect(L.mergeConsoleEntries(existing, [b], null)).toBe(existing);
    const merged = L.mergeConsoleEntries(existing, [entry(3, 15)], null);
    expect(merged.map((e) => e.id)).toEqual([1, 3, 2]);
    expect(L.mergeConsoleEntries(existing, [entry(3, 30)], 15).map((e) => e.id)).toEqual([2, 3]);
    const many = Array.from({ length: 10 }, (_, i) => entry(i, i));
    expect(L.mergeConsoleEntries([], many, null, 4).map((e) => e.id)).toEqual([6, 7, 8, 9]);
  });

  it('appends single events quickly and respects the limit and clear time', () => {
    const list = [entry(1, 10), entry(2, 20), entry(3, 30)];
    const next = L.appendConsoleEntry(list, entry(4, 40), null, 3);
    expect(next.map((e) => e.id)).toEqual([2, 3, 4]);
    expect(list).toHaveLength(3);
    expect(L.appendConsoleEntry(list, entry(5, 5), 10)).toBe(list);
    expect(L.appendConsoleEntry(list, entry(0, 15), null).map((e) => e.id)).toEqual([1, 0, 2, 3]);
  });

  it('labels levels and locations', () => {
    expect(L.consoleLevelLabel('warning')).toBe('WARN');
    expect(L.consoleLevelLabel('pageerror')).toBe('PAGE');
    expect(L.consoleLevelLabel('network')).toBe('NET');
    expect(L.consoleLevelLabel('log')).toBe('LOG');
    expect(L.consoleLocation({ url: 'http://localhost:5173/app.js', line: 12 })).toBe('localhost:5173/app.js:12');
    expect(L.consoleLocation({ url: null, line: 3 })).toBe('');
  });
});

describe('follow agent', () => {
  const base: L.FollowAgentInput = {
    enabled: true,
    inCodeSection: true,
    activeSessionId: 's1',
    sessionId: 's1',
    rightPanel: null,
    alreadyFollowed: false,
  };

  it('opens only for the active session in Code, when the panel is closed, once per run', () => {
    expect(L.shouldFollowAgent(base)).toBe(true);
    expect(L.shouldFollowAgent({ ...base, enabled: false })).toBe(false);
    expect(L.shouldFollowAgent({ ...base, inCodeSection: false })).toBe(false);
    expect(L.shouldFollowAgent({ ...base, activeSessionId: 's2' })).toBe(false);
    expect(L.shouldFollowAgent({ ...base, rightPanel: 'tasks' })).toBe(false);
    expect(L.shouldFollowAgent({ ...base, alreadyFollowed: true })).toBe(false);
  });
});
