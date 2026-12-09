import { beforeEach, describe, expect, it, vi, type Mock } from 'vitest';
import type { RightPanelTab } from '../../src/web/state/storeTypes';
import type {
  AssistantMessage,
  BrowserState,
  ConsoleEntry,
  GlobalSettings,
  ImageRef,
  ServerEvent,
  TerminalInfo,
} from '../../src/shared/protocol';

const listeners = vi.hoisted(() => ({
  event: new Set<(e: unknown) => void>(),
  status: new Set<(connected: boolean) => void>(),
}));
const socketMock = vi.hoisted(() => ({
  connect: vi.fn(),
  send: vi.fn(),
  onEvent: vi.fn(),
  onStatus: vi.fn(),
  isConnected: vi.fn(() => true),
}));
const requestMock = vi.hoisted(() => vi.fn());

vi.mock('../../src/web/api/rest', () => {
  class ApiError extends Error {
    status: number;
    constructor(message: string, status: number) {
      super(message);
      this.status = status;
    }
  }
  return { api: {}, request: requestMock, ApiError };
});
vi.mock('../../src/web/api/ws', () => ({ socket: socketMock }));

type DevtoolsModule = typeof import('../../src/web/state/devtoolsStore');
type StoreModule = typeof import('../../src/web/state/store');

const term = (id: string, patch: Partial<TerminalInfo> = {}): TerminalInfo => ({
  id,
  sessionId: 's1',
  name: `Terminal ${id.slice(1)}`,
  cwd: 'C:\\work',
  shell: 'powershell',
  pid: 10,
  status: 'running',
  exitCode: null,
  createdBy: 'agent',
  cols: 120,
  rows: 32,
  createdAt: 1,
  ...patch,
});

const browserState = (sessionId: string, patch: Partial<BrowserState> = {}): BrowserState => ({
  sessionId,
  open: true,
  url: 'http://localhost:5173/',
  title: 'App',
  loading: false,
  tabs: [{ index: 0, url: 'http://localhost:5173/', title: 'App', active: true }],
  viewport: { width: 1280, height: 800 },
  consoleErrorCount: 0,
  lastAgentActionAt: null,
  error: null,
  ...patch,
});

const entry = (id: number, timestamp: number, level: ConsoleEntry['level'] = 'log'): ConsoleEntry => ({
  id,
  level,
  text: `m${id}`,
  url: null,
  line: null,
  timestamp,
});

const image: ImageRef = {
  id: 'img_0123456789abcdef',
  url: '/api/images/img_0123456789abcdef.png',
  mimeType: 'image/png',
  width: 1280,
  height: 800,
  source: 'browser',
  origin: 'http://localhost:5173/',
};

function emit(e: ServerEvent): void {
  for (const cb of [...listeners.event]) cb(e);
}

function flush(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

let dt: DevtoolsModule;
let app: StoreModule;
let setRightPanel: Mock<(tab: RightPanelTab | null) => void>;
let initialTerminals: TerminalInfo[] = [];

function sent(type: string): unknown[] {
  return socketMock.send.mock.calls.map((c) => c[0]).filter((m: { type: string }) => m.type === type);
}

beforeEach(async () => {
  listeners.event.clear();
  listeners.status.clear();
  socketMock.send.mockReset();
  socketMock.isConnected.mockReturnValue(true);
  socketMock.onEvent.mockImplementation((cb: (e: unknown) => void) => {
    listeners.event.add(cb);
    return () => listeners.event.delete(cb);
  });
  socketMock.onStatus.mockImplementation((cb: (connected: boolean) => void) => {
    listeners.status.add(cb);
    return () => listeners.status.delete(cb);
  });
  initialTerminals = [];
  requestMock.mockReset();
  requestMock.mockImplementation((_method: string, path: string) => {
    if (path.startsWith('/api/terminals')) return Promise.resolve(initialTerminals);
    if (path.startsWith('/api/browser/')) {
      return Promise.resolve({ state: browserState('s1', { consoleErrorCount: 1 }), console: [entry(1, 10, 'error')] });
    }
    return Promise.reject(new Error(`unexpected request ${path}`));
  });

  vi.resetModules();
  dt = await import('../../src/web/state/devtoolsStore');
  app = await import('../../src/web/state/store');
  setRightPanel = vi.fn<(tab: RightPanelTab | null) => void>((tab) =>
    app.useApp.setState((s) => ({ ui: { ...s.ui, rightPanel: tab } })),
  );
  app.useApp.setState((s) => ({
    settings: { ...(s.settings ?? {}), followAgentPanels: true } as GlobalSettings,
    activeSessionId: 's1',
    mode: 'code',
    section: 'code',
    ui: { ...s.ui, rightPanel: null },
    runtime: {
      s1: {
        sessionId: 's1',
        running: true,
        status: 'running_tool',
        statusDetail: null,
        pendingPermission: null,
        pendingQuestion: null,
        startedAt: 100,
      },
    },
    setRightPanel,
  }));
  dt.initDevtools();
  await flush();
});

describe('terminals', () => {
  it('loads the list and applies terminals_updated', () => {
    expect(dt.useDevtools.getState().terminalsLoaded).toBe(true);
    emit({ type: 'terminals_updated', terminals: [term('t1', { createdBy: 'user' })] });
    expect(dt.useDevtools.getState().terminals.map((t) => t.id)).toEqual(['t1']);
    const before = dt.useDevtools.getState().terminals;
    emit({ type: 'terminals_updated', terminals: [term('t1', { createdBy: 'user' })] });
    expect(dt.useDevtools.getState().terminals).toBe(before);
  });

  it("opens the Terminal tab for the agent's first terminal of a run and selects new agent terminals", () => {
    emit({ type: 'terminals_updated', terminals: [term('t1')] });
    expect(setRightPanel).toHaveBeenCalledWith('terminal');
    expect(dt.useDevtools.getState().selectedTerminalTab.s1).toBe('t:t1');

    app.useApp.setState((s) => ({ ui: { ...s.ui, rightPanel: null } }));
    setRightPanel.mockClear();
    emit({ type: 'terminals_updated', terminals: [term('t1'), term('t2', { createdAt: 2 })] });
    expect(setRightPanel).not.toHaveBeenCalled();
    expect(dt.useDevtools.getState().selectedTerminalTab.s1).toBe('t:t2');
  });

  it('does not follow when the setting is off, for other sessions, or for the initial list', async () => {
    app.useApp.setState((s) => ({ settings: { ...(s.settings as GlobalSettings), followAgentPanels: false } }));
    emit({ type: 'terminals_updated', terminals: [term('t1')] });
    expect(setRightPanel).not.toHaveBeenCalled();
    expect(dt.useDevtools.getState().selectedTerminalTab.s1).toBeUndefined();

    app.useApp.setState((s) => ({ settings: { ...(s.settings as GlobalSettings), followAgentPanels: true } }));
    emit({ type: 'terminals_updated', terminals: [term('t1'), term('t2', { sessionId: 's2' })] });
    expect(setRightPanel).not.toHaveBeenCalled();

    initialTerminals = [term('t1'), term('t2', { sessionId: 's2' }), term('t5')];
    await dt.useDevtools.getState().loadTerminals();
    expect(dt.useDevtools.getState().terminals.map((t) => t.id)).toEqual(['t1', 't2', 't5']);
    expect(setRightPanel).not.toHaveBeenCalled();
  });

  it('selects the terminal the user just opened', () => {
    dt.useDevtools.getState().createTerminal('s1', { cols: 100.4, rows: 30 });
    expect(socketMock.send).toHaveBeenCalledWith({ type: 'terminal_create', sessionId: 's1', cols: 100, rows: 30 });
    emit({ type: 'terminals_updated', terminals: [term('t3', { createdBy: 'user' })] });
    expect(dt.useDevtools.getState().selectedTerminalTab.s1).toBe('t:t3');
    expect(setRightPanel).not.toHaveBeenCalled();
  });

  it('sends input, resize and close only with valid arguments', () => {
    dt.sendTerminalInput('t1', 'ls\r');
    dt.sendTerminalInput('t1', '');
    dt.resizeTerminal('t1', 80.6, 24);
    dt.resizeTerminal('t1', 0, 24);
    dt.useDevtools.getState().closeTerminal('t1');
    expect(socketMock.send.mock.calls.map((c) => c[0])).toEqual([
      { type: 'terminal_input', terminalId: 't1', data: 'ls\r' },
      { type: 'terminal_resize', terminalId: 't1', cols: 81, rows: 24 },
      { type: 'terminal_close', terminalId: 't1' },
    ]);
  });
});

describe('browser', () => {
  it('applies the REST snapshot', async () => {
    await dt.useDevtools.getState().loadBrowser('s1');
    const st = dt.useDevtools.getState();
    expect(st.browsers.s1?.url).toBe('http://localhost:5173/');
    expect(st.consoleLogs.s1?.map((e) => e.id)).toEqual([1]);
    expect(st.consoleErrors.s1).toBe(1);
  });

  it('merges console events, counts errors and honors Clear', () => {
    emit({ type: 'browser_console', sessionId: 's1', entry: entry(1, 1000) });
    emit({ type: 'browser_console', sessionId: 's1', entry: entry(2, 1001, 'error') });
    expect(dt.useDevtools.getState().consoleLogs.s1.map((e) => e.id)).toEqual([1, 2]);
    expect(dt.useDevtools.getState().consoleErrors.s1).toBe(1);

    const now = vi.spyOn(Date, 'now').mockReturnValue(5000);
    try {
      dt.useDevtools.getState().clearConsole('s1');
    } finally {
      now.mockRestore();
    }
    expect(dt.useDevtools.getState().consoleLogs.s1).toEqual([]);
    emit({ type: 'browser_console', sessionId: 's1', entry: entry(3, 4000, 'error') });
    expect(dt.useDevtools.getState().consoleLogs.s1).toEqual([]);
    emit({ type: 'browser_console', sessionId: 's1', entry: entry(4, 6000, 'network') });
    expect(dt.useDevtools.getState().consoleLogs.s1.map((e) => e.id)).toEqual([4]);
    expect(dt.useDevtools.getState().consoleErrors.s1).toBe(1);
  });

  it('opens the Browser tab when the agent acts, once per run, only for the active session', () => {
    emit({ type: 'browser_state', state: browserState('s2', { lastAgentActionAt: 50 }) });
    expect(setRightPanel).not.toHaveBeenCalled();
    emit({ type: 'browser_state', state: browserState('s1') });
    expect(setRightPanel).not.toHaveBeenCalled();
    emit({ type: 'browser_state', state: browserState('s1', { lastAgentActionAt: 1234 }) });
    expect(setRightPanel).toHaveBeenCalledWith('browser');

    app.useApp.setState((s) => ({ ui: { ...s.ui, rightPanel: null } }));
    setRightPanel.mockClear();
    emit({ type: 'browser_state', state: browserState('s1', { lastAgentActionAt: 1300 }) });
    expect(setRightPanel).not.toHaveBeenCalled();
  });

  it("follows the agent's browser/terminal tool calls in the running session", () => {
    const message = (name: string, action: string): AssistantMessage => ({
      id: `a-${name}-${action}`,
      role: 'assistant',
      createdAt: 1,
      content: '',
      thinking: '',
      toolCalls: [{ id: 'c1', name, arguments: { action } }],
      model: 'm',
      complete: true,
      thinkingMs: null,
      durationMs: null,
      usage: null,
      error: null,
      aborted: false,
    });
    emit({ type: 'message_added', sessionId: 's1', message: message('browser', 'close') });
    expect(setRightPanel).not.toHaveBeenCalled();
    emit({ type: 'message_added', sessionId: 's1', message: message('browser', 'open') });
    expect(setRightPanel).toHaveBeenCalledWith('browser');
    app.useApp.setState((s) => ({ ui: { ...s.ui, rightPanel: null } }));
    emit({ type: 'message_updated', sessionId: 's1', message: message('terminal', 'send') });
    expect(setRightPanel).toHaveBeenLastCalledWith('terminal');
  });

  it('counts watchers and re-registers them after a reconnect', async () => {
    const release1 = dt.watchBrowser('s1');
    const release2 = dt.watchBrowser('s1');
    expect(sent('browser_watch')).toEqual([{ type: 'browser_watch', sessionId: 's1', watching: true }]);

    socketMock.send.mockClear();
    for (const cb of [...listeners.status]) cb(false);
    for (const cb of [...listeners.status]) cb(true);
    expect(sent('browser_watch')).toEqual([{ type: 'browser_watch', sessionId: 's1', watching: true }]);
    await flush();

    socketMock.send.mockClear();
    release1();
    release1();
    expect(sent('browser_watch')).toEqual([]);
    release2();
    expect(sent('browser_watch')).toEqual([{ type: 'browser_watch', sessionId: 's1', watching: false }]);
  });

  it('requests screenshots and resolves with the stored image', async () => {
    const shot = dt.requestBrowserScreenshot('s1');
    expect(socketMock.send).toHaveBeenLastCalledWith({ type: 'browser_command', sessionId: 's1', command: 'screenshot' });
    emit({ type: 'browser_screenshot', sessionId: 's2', image });
    emit({ type: 'browser_screenshot', sessionId: 's1', image });
    await expect(shot).resolves.toEqual(image);

    const failing = dt.requestBrowserScreenshot('s1');
    emit({ type: 'error', sessionId: 's1', message: 'No page is open' });
    await expect(failing).rejects.toThrow('No page is open');

    await expect(dt.requestBrowserScreenshot('s1', 10)).rejects.toThrow(/in time/);
  });

  it('forgets a deleted session', () => {
    emit({ type: 'browser_state', state: browserState('s9') });
    emit({ type: 'browser_console', sessionId: 's9', entry: entry(1, 1) });
    dt.useDevtools.getState().selectTerminalTab('s9', 't:t1');
    emit({ type: 'session_deleted', sessionId: 's9' });
    const st = dt.useDevtools.getState();
    expect(st.browsers.s9).toBeUndefined();
    expect(st.consoleLogs.s9).toBeUndefined();
    expect(st.selectedTerminalTab.s9).toBeUndefined();
  });
});

describe('composer attachments', () => {
  it('hands files to the most recently registered composer', () => {
    const file = new File(['x'], 'shot.png', { type: 'image/png' });
    expect(dt.attachToComposer([file])).toBe(false);
    const first = vi.fn(() => true);
    const second = vi.fn(() => false);
    const offFirst = dt.onComposerAttach(first);
    const offSecond = dt.onComposerAttach(second);
    expect(dt.attachToComposer([file])).toBe(true);
    expect(second).toHaveBeenCalledWith([file]);
    expect(first).toHaveBeenCalledWith([file]);
    offFirst();
    offSecond();
    expect(dt.attachToComposer([file])).toBe(false);
  });
});
