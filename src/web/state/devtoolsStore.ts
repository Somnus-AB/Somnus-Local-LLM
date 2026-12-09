import { useEffect } from 'react';
import { create } from 'zustand';
import { useShallow } from 'zustand/react/shallow';
import type {
  BrowserCommand,
  BrowserInputEvent,
  BrowserState,
  ChatMessage,
  ConsoleEntry,
  ImageRef,
  ServerEvent,
  TerminalInfo,
} from '../../shared/protocol';
import { devtoolsApi } from '../api/devtoolsApi';
import { socket } from '../api/ws';
import {
  appendConsoleEntry,
  countErrors,
  mergeConsoleEntries,
  shouldFollowAgent,
  terminalTabKey,
} from './devtoolsLogic';
import { useApp } from './store';

/**
 * Devtools client state (SPEC-PHASE3 §3, SPEC-PHASE2 §P7): terminals, per-session browser state and console logs.
 * Terminal output and browser frames are NOT stored here — the Terminal/Browser components subscribe to
 * `socket.onEvent` directly (high frequency).
 *
 * Call `initDevtools()` (idempotent; `useDevtoolsInit()` in components) to start listening to server events.
 */

const LS_CONSOLE_OPEN = 'lc-browser-console-open';
/** A user terminal appearing within this window after `createTerminal` gets selected */
const PENDING_CREATE_MS = 15_000;
const SCREENSHOT_TIMEOUT_MS = 30_000;

const EMPTY_TERMINALS: TerminalInfo[] = [];
const EMPTY_CONSOLE: ConsoleEntry[] = [];

export interface DevtoolsState {
  /** All terminals (every session), as last reported by the server */
  terminals: TerminalInfo[];
  /** The first terminal list request finished (successfully or not) */
  terminalsLoaded: boolean;
  /** sessionId → browser state */
  browsers: Record<string, BrowserState>;
  /** sessionId → console entries (newest last, capped at 500) */
  consoleLogs: Record<string, ConsoleEntry[]>;
  /** sessionId → error/pageerror/network entries in consoleLogs */
  consoleErrors: Record<string, number>;
  /** sessionId → time the user cleared the console (older entries stay hidden) */
  consoleClearedAt: Record<string, number>;
  /** sessionId → selected Terminal sub-tab ("t:<terminalId>" | "p:<processId>") */
  selectedTerminalTab: Record<string, string>;
  /** Browser console drawer expanded (persisted) */
  consoleOpen: boolean;

  loadTerminals(): Promise<void>;
  loadBrowser(sessionId: string): Promise<void>;
  /** Opens a user terminal in the session's workspace (server default cwd); it is selected once it appears */
  createTerminal(sessionId: string, opts?: { cwd?: string; name?: string; cols?: number; rows?: number }): void;
  closeTerminal(id: string): void;
  selectTerminalTab(sessionId: string, key: string): void;
  browserNavigate(sessionId: string, url: string): void;
  browserCommand(sessionId: string, command: Exclude<BrowserCommand, 'screenshot'>): void;
  clearConsole(sessionId: string): void;
  setConsoleOpen(open: boolean): void;
}

function lsGet(key: string): string | null {
  if (typeof window === 'undefined') return null;
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function lsSet(key: string, value: string): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(key, value);
  } catch {
    // storage unavailable — the preference just won't persist
  }
}

// ───────────────────────────── module state ─────────────────────────────

let initialized = false;
/** Events that arrive before the first terminal list loaded never trigger follow-agent (they may be old) */
let baselineReady = false;
let terminalEventSeq = 0;
const browserEventSeq = new Map<string, number>();
const pendingUserCreates = new Map<string, number>();
const watchCounts = new Map<string, number>();
const followedRuns = new Set<string>();

type AttachListener = (files: File[]) => boolean;
const attachListeners: AttachListener[] = [];

// ───────────────────────────── store ─────────────────────────────

export const useDevtools = create<DevtoolsState>()((set, get) => ({
  terminals: EMPTY_TERMINALS,
  terminalsLoaded: false,
  browsers: {},
  consoleLogs: {},
  consoleErrors: {},
  consoleClearedAt: {},
  selectedTerminalTab: {},
  consoleOpen: lsGet(LS_CONSOLE_OPEN) === '1',

  async loadTerminals() {
    const seq = terminalEventSeq;
    try {
      const list = await devtoolsApi.listTerminals();
      // A terminals_updated event that arrived meanwhile is newer than this response.
      if (Array.isArray(list) && seq === terminalEventSeq) applyTerminals(list, false);
    } catch {
      // Server offline or without terminal support: keep the current list.
    } finally {
      baselineReady = true;
      if (!get().terminalsLoaded) set({ terminalsLoaded: true });
    }
  },

  async loadBrowser(sessionId) {
    if (!sessionId) return;
    const seq = browserEventSeq.get(sessionId) ?? 0;
    try {
      const info = await devtoolsApi.browserInfo(sessionId);
      if (!info || typeof info !== 'object') return;
      if (info.state && typeof info.state === 'object') {
        const newer = (browserEventSeq.get(sessionId) ?? 0) !== seq && !!get().browsers[sessionId];
        if (!newer) applyBrowserState({ ...info.state, sessionId }, false);
      }
      if (Array.isArray(info.console)) applyConsole(sessionId, info.console, false);
    } catch {
      // No browser for this session yet (or the server is unreachable): the panel shows its empty state.
    }
  },

  createTerminal(sessionId, opts = {}) {
    if (!sessionId) return;
    pendingUserCreates.set(sessionId, Date.now());
    socket.send({
      type: 'terminal_create',
      sessionId,
      ...(opts.cwd ? { cwd: opts.cwd } : {}),
      ...(opts.name ? { name: opts.name } : {}),
      ...(opts.cols ? { cols: Math.round(opts.cols) } : {}),
      ...(opts.rows ? { rows: Math.round(opts.rows) } : {}),
    });
  },

  closeTerminal(id) {
    if (!id) return;
    socket.send({ type: 'terminal_close', terminalId: id });
  },

  selectTerminalTab(sessionId, key) {
    if (!sessionId || get().selectedTerminalTab[sessionId] === key) return;
    set((s) => ({ selectedTerminalTab: { ...s.selectedTerminalTab, [sessionId]: key } }));
  },

  browserNavigate(sessionId, url) {
    if (!sessionId || !url) return;
    socket.send({ type: 'browser_navigate', sessionId, url });
  },

  browserCommand(sessionId, command) {
    if (!sessionId) return;
    socket.send({ type: 'browser_command', sessionId, command });
  },

  clearConsole(sessionId) {
    if (!sessionId) return;
    set((s) => ({
      consoleClearedAt: { ...s.consoleClearedAt, [sessionId]: Date.now() },
      consoleLogs: { ...s.consoleLogs, [sessionId]: EMPTY_CONSOLE },
      consoleErrors: { ...s.consoleErrors, [sessionId]: 0 },
    }));
  },

  setConsoleOpen(open) {
    if (get().consoleOpen === open) return;
    set({ consoleOpen: open });
    lsSet(LS_CONSOLE_OPEN, open ? '1' : '0');
  },
}));

// ───────────────────────────── internals ─────────────────────────────

function sameTerminal(a: TerminalInfo, b: TerminalInfo): boolean {
  return (
    a.id === b.id &&
    a.sessionId === b.sessionId &&
    a.name === b.name &&
    a.cwd === b.cwd &&
    a.shell === b.shell &&
    a.pid === b.pid &&
    a.status === b.status &&
    a.exitCode === b.exitCode &&
    a.createdBy === b.createdBy &&
    a.cols === b.cols &&
    a.rows === b.rows &&
    a.createdAt === b.createdAt
  );
}

function sameBrowserState(a: BrowserState, b: BrowserState): boolean {
  return (
    a.sessionId === b.sessionId &&
    a.open === b.open &&
    a.url === b.url &&
    a.title === b.title &&
    a.loading === b.loading &&
    a.consoleErrorCount === b.consoleErrorCount &&
    a.lastAgentActionAt === b.lastAgentActionAt &&
    a.error === b.error &&
    a.viewport?.width === b.viewport?.width &&
    a.viewport?.height === b.viewport?.height &&
    JSON.stringify(a.tabs ?? []) === JSON.stringify(b.tabs ?? [])
  );
}

function applyTerminals(list: TerminalInfo[], fromEvent: boolean): void {
  const st = useDevtools.getState();
  const valid = list.filter((t) => t && typeof t.id === 'string' && typeof t.sessionId === 'string');
  const prevIds = new Set(st.terminals.map((t) => t.id));
  const now = Date.now();
  const followEnabled = !!useApp.getState().settings?.followAgentPanels;
  let selected = st.selectedTerminalTab;
  const follow: string[] = [];

  for (const t of valid) {
    if (prevIds.has(t.id)) continue;
    const pendingAt = pendingUserCreates.get(t.sessionId);
    if (t.createdBy === 'user' && pendingAt !== undefined && now - pendingAt < PENDING_CREATE_MS) {
      pendingUserCreates.delete(t.sessionId);
      selected = { ...selected, [t.sessionId]: terminalTabKey('terminal', t.id) };
    } else if (fromEvent && baselineReady && t.createdBy === 'agent') {
      if (followEnabled) selected = { ...selected, [t.sessionId]: terminalTabKey('terminal', t.id) };
      follow.push(t.sessionId);
    }
  }

  const unchanged = valid.length === st.terminals.length && valid.every((t, i) => sameTerminal(t, st.terminals[i]));
  const terminals = unchanged ? st.terminals : valid;
  if (terminals !== st.terminals || selected !== st.selectedTerminalTab) {
    useDevtools.setState({ terminals, selectedTerminalTab: selected });
  }
  for (const sessionId of follow) followAgent(sessionId, 'terminal');
}

function applyBrowserState(state: BrowserState, fromEvent: boolean): void {
  if (!state || typeof state.sessionId !== 'string') return;
  const sessionId = state.sessionId;
  const st = useDevtools.getState();
  const prev = st.browsers[sessionId];
  if (fromEvent) browserEventSeq.set(sessionId, (browserEventSeq.get(sessionId) ?? 0) + 1);
  if (!prev || !sameBrowserState(prev, state)) {
    useDevtools.setState({ browsers: { ...st.browsers, [sessionId]: state } });
  }
  if (
    fromEvent &&
    baselineReady &&
    state.lastAgentActionAt != null &&
    state.lastAgentActionAt !== (prev?.lastAgentActionAt ?? null)
  ) {
    followAgent(sessionId, 'browser');
  }
}

function applyConsole(sessionId: string, entries: ConsoleEntry[], single: boolean): void {
  if (!sessionId) return;
  const st = useDevtools.getState();
  const cleared = st.consoleClearedAt[sessionId] ?? null;
  const known = st.consoleLogs[sessionId];
  const existing = known ?? EMPTY_CONSOLE;
  const next =
    single && entries.length === 1
      ? appendConsoleEntry(existing, entries[0], cleared)
      : mergeConsoleEntries(existing, entries, cleared);
  if (next === existing && known !== undefined) return;
  useDevtools.setState({
    consoleLogs: { ...st.consoleLogs, [sessionId]: next },
    consoleErrors: { ...st.consoleErrors, [sessionId]: countErrors(next) },
  });
}

function followAgent(sessionId: string, tab: 'terminal' | 'browser'): void {
  const app = useApp.getState();
  if (app.activeSessionId !== sessionId) return;
  const runKey = `${sessionId}|${app.runtime[sessionId]?.startedAt ?? 0}|${tab}`;
  const open = shouldFollowAgent({
    enabled: !!app.settings?.followAgentPanels,
    inCodeSection: app.mode === 'code' && app.section === 'code',
    activeSessionId: app.activeSessionId,
    sessionId,
    rightPanel: app.ui.rightPanel,
    alreadyFollowed: followedRuns.has(runKey),
  });
  if (followedRuns.size > 1000) followedRuns.clear();
  followedRuns.add(runKey);
  if (open) app.setRightPanel(tab);
}

function followToolCalls(sessionId: string, message: ChatMessage): void {
  if (!message || message.role !== 'assistant' || !Array.isArray(message.toolCalls) || message.toolCalls.length === 0) {
    return;
  }
  const app = useApp.getState();
  if (app.activeSessionId !== sessionId || !app.runtime[sessionId]?.running) return;
  for (const call of message.toolCalls) {
    const action = typeof call.arguments?.action === 'string' ? call.arguments.action.toLowerCase() : '';
    if (call.name === 'terminal' && action !== 'close' && action !== 'list') followAgent(sessionId, 'terminal');
    else if (call.name === 'browser' && action !== 'close') followAgent(sessionId, 'browser');
  }
}

function forgetSession(sessionId: string): void {
  pendingUserCreates.delete(sessionId);
  browserEventSeq.delete(sessionId);
  const st = useDevtools.getState();
  const omit = <T,>(record: Record<string, T>): Record<string, T> => {
    if (!(sessionId in record)) return record;
    const next = { ...record };
    delete next[sessionId];
    return next;
  };
  const patch: Partial<DevtoolsState> = {
    browsers: omit(st.browsers),
    consoleLogs: omit(st.consoleLogs),
    consoleErrors: omit(st.consoleErrors),
    consoleClearedAt: omit(st.consoleClearedAt),
    selectedTerminalTab: omit(st.selectedTerminalTab),
  };
  const changed = (Object.keys(patch) as (keyof DevtoolsState)[]).some((k) => patch[k] !== st[k]);
  if (changed) useDevtools.setState(patch);
}

/** Server events relevant to the devtools (exported for tests; installed by `initDevtools`). */
export function handleDevtoolsEvent(e: ServerEvent): void {
  switch (e.type) {
    case 'terminals_updated':
      terminalEventSeq++;
      if (Array.isArray(e.terminals)) applyTerminals(e.terminals, true);
      return;
    case 'browser_state':
      applyBrowserState(e.state, true);
      return;
    case 'browser_console':
      if (e.entry) applyConsole(e.sessionId, [e.entry], true);
      return;
    case 'message_added':
    case 'message_updated':
      followToolCalls(e.sessionId, e.message);
      return;
    case 'session_deleted':
      forgetSession(e.sessionId);
      return;
    default:
      return;
  }
}

/** After a WebSocket reconnect: reload terminals and browsers, re-register browser watchers (the server dropped them). */
function resyncDevtools(): void {
  const st = useDevtools.getState();
  void st.loadTerminals();
  for (const sessionId of watchCounts.keys()) socket.send({ type: 'browser_watch', sessionId, watching: true });
  const sessions = new Set([...Object.keys(st.browsers), ...watchCounts.keys()]);
  for (const sessionId of sessions) void st.loadBrowser(sessionId);
}

// ───────────────────────────── public API ─────────────────────────────

/** Starts listening to server events and loads the terminal list. Idempotent. */
export function initDevtools(): void {
  if (initialized) return;
  initialized = true;
  socket.onEvent(handleDevtoolsEvent);
  let everConnected = socket.isConnected();
  let connected = everConnected;
  socket.onStatus((isConnected) => {
    if (isConnected && !connected && everConnected) resyncDevtools();
    if (isConnected) everConnected = true;
    connected = isConnected;
  });
  void useDevtools.getState().loadTerminals();
}

/** `initDevtools()` on mount. */
export function useDevtoolsInit(): void {
  useEffect(() => {
    initDevtools();
  }, []);
}

/**
 * Registers interest in a session's live screencast. Frames flow while at least one watcher is registered
 * (`browser_watch` is sent on the first watcher and cleared with the last). Returns the release function.
 */
export function watchBrowser(sessionId: string): () => void {
  initDevtools();
  const count = (watchCounts.get(sessionId) ?? 0) + 1;
  watchCounts.set(sessionId, count);
  if (count === 1) socket.send({ type: 'browser_watch', sessionId, watching: true });
  let released = false;
  return () => {
    if (released) return;
    released = true;
    const left = (watchCounts.get(sessionId) ?? 1) - 1;
    if (left <= 0) {
      watchCounts.delete(sessionId);
      socket.send({ type: 'browser_watch', sessionId, watching: false });
    } else {
      watchCounts.set(sessionId, left);
    }
  };
}

export function sendTerminalInput(terminalId: string, data: string): void {
  if (!terminalId || !data) return;
  socket.send({ type: 'terminal_input', terminalId, data });
}

export function resizeTerminal(terminalId: string, cols: number, rows: number): void {
  if (!terminalId || !(cols > 0) || !(rows > 0)) return;
  socket.send({ type: 'terminal_resize', terminalId, cols: Math.round(cols), rows: Math.round(rows) });
}

export function sendBrowserInput(sessionId: string, event: BrowserInputEvent): void {
  if (!sessionId) return;
  socket.send({ type: 'browser_input', sessionId, event });
}

/**
 * Asks the server for a screenshot of the session's page (`browser_command` screenshot) and resolves with the stored
 * image from the `browser_screenshot` reply. Rejects on a browser error for that session or after 30 s.
 */
export function requestBrowserScreenshot(sessionId: string, timeoutMs = SCREENSHOT_TIMEOUT_MS): Promise<ImageRef> {
  return new Promise<ImageRef>((resolve, reject) => {
    let done = false;
    const finish = () => {
      done = true;
      off();
      clearTimeout(timer);
    };
    const off = socket.onEvent((e) => {
      if (done) return;
      if (e.type === 'browser_screenshot' && e.sessionId === sessionId && e.image) {
        finish();
        resolve(e.image);
      } else if (
        e.type === 'error' &&
        (e.sessionId === sessionId || (e.sessionId === undefined && /screenshot|browser|page/i.test(e.message)))
      ) {
        finish();
        reject(new Error(e.message));
      }
    });
    const timer = setTimeout(() => {
      if (done) return;
      finish();
      reject(new Error('The browser did not return a screenshot in time.'));
    }, timeoutMs);
    socket.send({ type: 'browser_command', sessionId, command: 'screenshot' });
  });
}

/**
 * Lets a conversation composer receive files from elsewhere (e.g. the Browser panel's screenshot button).
 * The listener returns true when it accepted the files. Returns the unsubscribe function.
 */
export function onComposerAttach(listener: AttachListener): () => void {
  attachListeners.push(listener);
  return () => {
    const i = attachListeners.lastIndexOf(listener);
    if (i >= 0) attachListeners.splice(i, 1);
  };
}

/** Hands files to the most recently registered composer. False when no composer accepted them. */
export function attachToComposer(files: File[]): boolean {
  for (let i = attachListeners.length - 1; i >= 0; i--) {
    try {
      if (attachListeners[i](files)) return true;
    } catch {
      // a broken listener must not block the others
    }
  }
  return false;
}

// ───────────────────────────── hooks (stable references) ─────────────────────────────

export function useSessionTerminals(sessionId: string | null): TerminalInfo[] {
  return useDevtools(
    useShallow((s) => (sessionId ? s.terminals.filter((t) => t.sessionId === sessionId) : EMPTY_TERMINALS)),
  );
}

export function useBrowserState(sessionId: string | null): BrowserState | null {
  return useDevtools((s) => (sessionId ? (s.browsers[sessionId] ?? null) : null));
}

export function useConsoleEntries(sessionId: string | null): ConsoleEntry[] {
  return useDevtools((s) => (sessionId ? (s.consoleLogs[sessionId] ?? EMPTY_CONSOLE) : EMPTY_CONSOLE));
}

/** Console errors for badges: the client-side count once entries are known, else the server's count. */
export function useConsoleErrorCount(sessionId: string | null): number {
  return useDevtools((s) => {
    if (!sessionId) return 0;
    if (s.consoleLogs[sessionId] !== undefined) return s.consoleErrors[sessionId] ?? 0;
    return s.browsers[sessionId]?.consoleErrorCount ?? 0;
  });
}

/** Running terminals of a session (processes are counted separately from the main store). */
export function useRunningTerminalCount(sessionId: string | null): number {
  return useDevtools((s) => {
    if (!sessionId) return 0;
    let n = 0;
    for (const t of s.terminals) if (t.sessionId === sessionId && t.status === 'running') n++;
    return n;
  });
}
