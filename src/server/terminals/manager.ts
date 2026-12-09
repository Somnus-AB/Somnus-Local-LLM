import fs from 'node:fs';
import { createRequire } from 'node:module';
import os from 'node:os';
import path from 'node:path';
import * as xtermHeadless from '@xterm/headless';
import type { IDisposable, IMarker, Terminal as HeadlessTerminal } from '@xterm/headless';
import * as nodePty from 'node-pty';
import type { TerminalInfo } from '../../shared/protocol';
import { errorMessage, killProcessTree, killProcessTreeSync } from '../tools/shell';
import {
  compactWhitespace,
  cursorRow,
  logicalLineStart,
  renderAll,
  renderFrom,
  renderTail,
  trimTrailingBlankLines,
} from './render';
import { buildTerminalEnv, resolveTerminalShell, type TerminalShell } from './shells';

/**
 * Interactive terminals (SPEC-PHASE2 §P3): real pseudo terminals (ConPTY on Windows via node-pty) whose output is
 * rendered by @xterm/headless so the agent reads clean text, while the raw stream (ANSI kept) goes to the UI.
 * Process-wide singleton like the process manager.
 */

export const DEFAULT_TERMINAL_COLS = 120;
export const DEFAULT_TERMINAL_ROWS = 32;
const MIN_COLS = 20;
const MAX_COLS = 500;
const MIN_ROWS = 5;
const MAX_ROWS = 300;
/** Rendered lines kept per terminal (what readScreen/readNew can see) */
const SCROLLBACK_LINES = 5000;
/** Raw output kept for xterm replay when a panel opens */
const RAW_BUFFER_MAX = 256 * 1024;
/** Running terminals across all sessions (runaway protection) */
const MAX_RUNNING_TERMINALS = 64;
/** Output events are coalesced per terminal for this long */
const OUTPUT_COALESCE_MS = 8;
const OUTPUT_COALESCE_MAX = 64 * 1024;
const WAIT_TICK_MS = 50;
const KILL_EXIT_TIMEOUT_MS = 5000;

export type TerminalWaitOutcome = 'idle' | 'matched' | 'timeout' | 'exited' | 'aborted';

export interface CreateTerminalOptions {
  sessionId: string;
  cwd: string;
  shell: TerminalShell;
  name?: string;
  cols?: number;
  rows?: number;
  createdBy: 'agent' | 'user';
  /** Extra environment (the session's registered environment, tools/sessionEnv.ts); merged by buildTerminalEnv */
  env?: Record<string, string> | null;
}

export interface WaitForOutputOptions {
  /**
   * Resolve 'idle' once no output arrived for this long. The wait start counts as the last output.
   * Default 800 ms; when `match` is given the default is to not resolve on idle (wait for the match, exit or maxMs).
   */
  idleMs?: number;
  /** Resolve 'timeout' after this long (default 30000) */
  maxMs?: number;
  /** Resolve 'matched' when this text (case-insensitive) or regex appears in the output rendered since the wait began */
  match?: string | RegExp | null;
  signal?: AbortSignal;
  /** 'idle' only after some output arrived since the wait began (default false) */
  requireOutput?: boolean;
  /**
   * Text being typed right now. 'idle' only counts once the screen shows more than the state at the wait start plus
   * this echo — so a slow program isn't mistaken for a finished one just because the shell echoed the input.
   * Pass '' to wait for any visible change (e.g. the first shell prompt).
   */
  ignoreEcho?: string;
}

export interface TerminalManager {
  /** Throws when the working directory doesn't exist or the shell can't be started. */
  create(opts: CreateTerminalOptions): TerminalInfo;
  /** Ignored for unknown or exited terminals. */
  write(id: string, data: string): void;
  resize(id: string, cols: number, rows: number): void;
  /** Clean rendered text: last `lines` lines of scrollback+screen (default 100), trailing blank lines trimmed. */
  readScreen(id: string, lines?: number): string;
  /** Rendered text that changed since the previous readNew() (starting at the line the cursor was on then). */
  readNew(id: string): string;
  /** See WaitForOutputOptions. The starting state is captured synchronously, so call it before writing input. */
  waitForOutput(id: string, opts: WaitForOutputOptions): Promise<TerminalWaitOutcome>;
  /** Resolves once all output received so far has been rendered. */
  drain(id: string): Promise<void>;
  /** Last ≤ 256 KB of raw output (ANSI kept) for xterm replay. */
  getRawBuffer(id: string): string;
  /** True when the program enabled application cursor keys (arrow keys must be sent as ESC O A…). */
  applicationCursorKeys(id: string): boolean;
  /** Kills the shell and its process tree, then removes the terminal from the list. */
  kill(id: string): Promise<void>;
  killAllForSession(sessionId: string): Promise<void>;
  killAll(): Promise<void>;
  list(sessionId?: string): TerminalInfo[];
  get(id: string): TerminalInfo | undefined;
  onOutput(cb: (id: string, data: string) => void): () => void;
  onChange(cb: (terminals: TerminalInfo[]) => void): () => void;
}

// ───────────────────────────── module loading ─────────────────────────────

type TerminalCtor = typeof import('@xterm/headless').Terminal;
type PtySpawn = typeof import('node-pty').spawn;
type Pty = import('node-pty').IPty;

// Both packages are CommonJS; under Node's ESM loader the exports may only be reachable through `default`.
const xtermModule = xtermHeadless as unknown as { Terminal?: TerminalCtor; default?: { Terminal?: TerminalCtor } };
const ptyModule = nodePty as unknown as { spawn?: PtySpawn; default?: { spawn?: PtySpawn } };

function headlessTerminalCtor(): TerminalCtor {
  const ctor = xtermModule.Terminal ?? xtermModule.default?.Terminal;
  if (!ctor) throw new Error('@xterm/headless could not be loaded.');
  return ctor;
}

function ptySpawn(): PtySpawn {
  const spawn = ptyModule.spawn ?? ptyModule.default?.spawn;
  if (!spawn) throw new Error('node-pty could not be loaded.');
  return spawn;
}

const nodeRequire = createRequire(import.meta.url);
let conptyDllCache: boolean | undefined;

/**
 * node-pty ships a newer ConPTY (conpty.dll + OpenConsole.exe) next to its native module. With it, killing a terminal
 * releases the console host immediately; the in-box ConPTY leaks a conhost.exe per terminal and forks a helper that
 * prints "AttachConsole failed" on kill. Use it when it sits next to the native module node-pty loads.
 */
function bundledConptyDllAvailable(): boolean {
  if (conptyDllCache !== undefined) return conptyDllCache;
  conptyDllCache = false;
  if (process.platform !== 'win32') return conptyDllCache;
  try {
    const root = path.dirname(nodeRequire.resolve('node-pty/package.json'));
    // same search order as node-pty's loadNativeModule
    for (const dir of ['build/Release', 'build/Debug', `prebuilds/${process.platform}-${process.arch}`]) {
      const abs = path.join(root, dir);
      if (!fs.existsSync(path.join(abs, 'conpty.node'))) continue;
      conptyDllCache =
        fs.existsSync(path.join(abs, 'conpty', 'conpty.dll')) && fs.existsSync(path.join(abs, 'conpty', 'OpenConsole.exe'));
      break;
    }
  } catch {
    conptyDllCache = false;
  }
  return conptyDllCache;
}

function windowsBuildNumber(): number {
  const n = Number(os.release().split('.')[2]);
  return Number.isFinite(n) ? n : 0;
}

// ───────────────────────────── implementation ─────────────────────────────

interface ManagedTerminal {
  info: TerminalInfo;
  seq: number;
  pty: Pty | null;
  term: HeadlessTerminal;
  disposables: IDisposable[];
  rawChunks: string[];
  rawLength: number;
  /** pty data chunks received */
  received: number;
  /** chunks handed to xterm and not parsed yet */
  pendingParse: number;
  lastOutputAt: number;
  readMarker: IMarker | null;
  /** rendered text from readMarker's row at the previous readNew (normal buffer) */
  readText: string | null;
  /** alternate-screen text at the previous readNew */
  readAltText: string | null;
  wakers: Set<() => void>;
  exitWaiters: Array<() => void>;
  drainWaiters: Array<() => void>;
  pendingEmit: string;
  emitTimer: NodeJS.Timeout | null;
  killing: Promise<void> | null;
  removed: boolean;
}

function clampInt(value: unknown, fallback: number, min: number, max: number): number {
  const n = typeof value === 'number' && Number.isFinite(value) ? Math.trunc(value) : fallback;
  return Math.min(max, Math.max(min, n));
}

function createTerminalManager(): TerminalManager {
  const terminals = new Map<string, ManagedTerminal>();
  const outputListeners = new Set<(id: string, data: string) => void>();
  const changeListeners = new Set<(terminals: TerminalInfo[]) => void>();
  let counter = 0;
  let exitHookInstalled = false;

  const snapshot = (t: ManagedTerminal): TerminalInfo => ({ ...t.info });

  const sorted = (sessionId?: string): ManagedTerminal[] =>
    [...terminals.values()]
      .filter((t) => sessionId === undefined || t.info.sessionId === sessionId)
      .sort((a, b) => a.seq - b.seq);

  const notify = () => {
    if (changeListeners.size === 0) return;
    const all = sorted().map(snapshot);
    for (const cb of [...changeListeners]) {
      try {
        cb(all);
      } catch {
        /* listener errors are not our problem */
      }
    }
  };

  const wake = (t: ManagedTerminal) => {
    for (const w of [...t.wakers]) w();
  };

  const flushEmit = (t: ManagedTerminal) => {
    if (t.emitTimer) {
      clearTimeout(t.emitTimer);
      t.emitTimer = null;
    }
    if (!t.pendingEmit) return;
    const data = t.pendingEmit;
    t.pendingEmit = '';
    for (const cb of [...outputListeners]) {
      try {
        cb(t.info.id, data);
      } catch {
        /* ignore */
      }
    }
  };

  const queueEmit = (t: ManagedTerminal, data: string) => {
    if (outputListeners.size === 0) return;
    t.pendingEmit += data;
    if (t.pendingEmit.length >= OUTPUT_COALESCE_MAX) flushEmit(t);
    else if (!t.emitTimer) t.emitTimer = setTimeout(() => flushEmit(t), OUTPUT_COALESCE_MS);
  };

  const compactRaw = (t: ManagedTerminal) => {
    let joined = t.rawChunks.join('');
    if (joined.length > RAW_BUFFER_MAX) {
      let cut = joined.length - RAW_BUFFER_MAX;
      const nl = joined.indexOf('\n', cut);
      if (nl !== -1 && nl - cut < 4096) cut = nl + 1;
      else if ((joined.charCodeAt(cut) & 0xfc00) === 0xdc00) cut += 1;
      joined = joined.slice(cut);
    }
    t.rawChunks = [joined];
    t.rawLength = joined.length;
  };

  const onData = (t: ManagedTerminal, data: string) => {
    if (t.removed) return;
    t.received++;
    t.lastOutputAt = Date.now();
    t.rawChunks.push(data);
    t.rawLength += data.length;
    if (t.rawLength > RAW_BUFFER_MAX * 1.5) compactRaw(t);
    t.pendingParse++;
    t.term.write(data, () => {
      t.pendingParse = Math.max(0, t.pendingParse - 1);
      if (t.pendingParse === 0) {
        const waiters = t.drainWaiters.splice(0);
        for (const w of waiters) w();
      }
      wake(t);
    });
    queueEmit(t, data);
  };

  const markExited = (t: ManagedTerminal, exitCode: number | null) => {
    if (t.info.status === 'exited') return;
    t.info.status = 'exited';
    t.info.exitCode = exitCode;
    flushEmit(t);
    const waiters = t.exitWaiters.splice(0);
    for (const w of waiters) w();
    wake(t);
    notify();
  };

  const dispose = (t: ManagedTerminal) => {
    if (t.removed) return;
    flushEmit(t);
    t.removed = true;
    for (const d of t.disposables.splice(0)) {
      try {
        d.dispose();
      } catch {
        /* ignore */
      }
    }
    try {
      t.readMarker?.dispose();
    } catch {
      /* ignore */
    }
    t.readMarker = null;
    try {
      t.term.dispose();
    } catch {
      /* ignore */
    }
    for (const w of t.drainWaiters.splice(0)) w();
    for (const w of t.exitWaiters.splice(0)) w();
    wake(t);
  };

  const installExitHook = () => {
    if (exitHookInstalled) return;
    exitHookInstalled = true;
    process.once('exit', () => {
      for (const t of terminals.values()) {
        if (t.info.status === 'running' && t.info.pid) killProcessTreeSync(t.info.pid);
      }
    });
  };

  const nextDefaultName = (sessionId: string): string => {
    const used = new Set<number>();
    for (const t of terminals.values()) {
      if (t.info.sessionId !== sessionId) continue;
      const m = /^Terminal (\d+)$/.exec(t.info.name);
      if (m) used.add(Number(m[1]));
    }
    let n = 1;
    while (used.has(n)) n++;
    return `Terminal ${n}`;
  };

  /** Rendered text from `marker`'s row (or the whole active buffer when the marker is gone / an alt screen is up). */
  const textFrom = (t: ManagedTerminal, marker: IMarker | undefined): string => {
    const buf = t.term.buffer.active;
    if (buf.type === 'alternate' || !marker || marker.isDisposed || marker.line < 0) return renderAll(buf);
    return renderFrom(buf, marker.line);
  };

  const registerCursorLineMarker = (t: ManagedTerminal): IMarker | undefined => {
    const buf = t.term.buffer.active;
    if (buf.type !== 'normal') return undefined;
    const cursor = cursorRow(buf);
    try {
      return t.term.registerMarker(logicalLineStart(buf, cursor) - cursor);
    } catch {
      return undefined;
    }
  };

  const manager: TerminalManager = {
    create(opts) {
      const cwd = path.resolve(opts.cwd);
      let isDir = false;
      try {
        isDir = fs.statSync(cwd).isDirectory();
      } catch {
        isDir = false;
      }
      if (!isDir) throw new Error(`Working directory not found: ${cwd}`);
      const running = [...terminals.values()].filter((t) => t.info.status === 'running').length;
      if (running >= MAX_RUNNING_TERMINALS) {
        throw new Error(`Too many terminals are running (${running}). Close some terminals first.`);
      }

      const spec = resolveTerminalShell(opts.shell);
      const cols = clampInt(opts.cols, DEFAULT_TERMINAL_COLS, MIN_COLS, MAX_COLS);
      const rows = clampInt(opts.rows, DEFAULT_TERMINAL_ROWS, MIN_ROWS, MAX_ROWS);
      const Terminal = headlessTerminalCtor();
      const term = new Terminal({
        cols,
        rows,
        scrollback: SCROLLBACK_LINES,
        allowProposedApi: true,
        logLevel: 'off',
        ...(process.platform === 'win32' ? { windowsPty: { backend: 'conpty' as const, buildNumber: windowsBuildNumber() } } : {}),
      });

      const env = buildTerminalEnv(spec.env, opts.env ?? null);
      const spawnPty = (useConptyDll: boolean): Pty =>
        ptySpawn()(spec.file, spec.args, {
          name: 'xterm-256color',
          cols,
          rows,
          cwd,
          env,
          ...(process.platform === 'win32' ? { useConptyDll } : {}),
        });
      let pty: Pty;
      try {
        const useDll = bundledConptyDllAvailable();
        try {
          pty = spawnPty(useDll);
        } catch (err) {
          if (!useDll) throw err;
          conptyDllCache = false;
          pty = spawnPty(false);
        }
      } catch (err) {
        term.dispose();
        throw new Error(`Could not start ${spec.label} (${spec.file}): ${errorMessage(err)}`);
      }

      const seq = ++counter;
      const name = (opts.name ?? '').replace(/\s+/g, ' ').trim().slice(0, 80) || nextDefaultName(opts.sessionId);
      const t: ManagedTerminal = {
        info: {
          id: `t${seq}`,
          sessionId: opts.sessionId,
          name,
          cwd,
          shell: spec.shell,
          pid: typeof pty.pid === 'number' && pty.pid > 0 ? pty.pid : null,
          status: 'running',
          exitCode: null,
          createdBy: opts.createdBy,
          cols,
          rows,
          createdAt: Date.now(),
        },
        seq,
        pty,
        term,
        disposables: [],
        rawChunks: [],
        rawLength: 0,
        received: 0,
        pendingParse: 0,
        lastOutputAt: 0,
        readMarker: null,
        readText: null,
        readAltText: null,
        wakers: new Set(),
        exitWaiters: [],
        drainWaiters: [],
        pendingEmit: '',
        emitTimer: null,
        killing: null,
        removed: false,
      };
      terminals.set(t.info.id, t);
      t.disposables.push(pty.onData((data) => onData(t, data)));
      t.disposables.push(
        pty.onExit(({ exitCode }) => {
          // let xterm render whatever arrived last before publishing the exit
          if (t.pendingParse > 0) {
            t.drainWaiters.push(() => markExited(t, typeof exitCode === 'number' ? exitCode : null));
          } else {
            markExited(t, typeof exitCode === 'number' ? exitCode : null);
          }
        }),
      );
      installExitHook();
      notify();
      return snapshot(t);
    },

    write(id, data) {
      const t = terminals.get(id);
      if (!t || t.removed || t.killing || t.info.status !== 'running' || !t.pty || typeof data !== 'string' || !data) return;
      try {
        t.pty.write(data);
      } catch {
        /* the pty closed concurrently */
      }
    },

    resize(id, cols, rows) {
      const t = terminals.get(id);
      if (!t || t.removed) return;
      const c = clampInt(cols, t.info.cols, MIN_COLS, MAX_COLS);
      const r = clampInt(rows, t.info.rows, MIN_ROWS, MAX_ROWS);
      if (c === t.info.cols && r === t.info.rows) return;
      if (t.info.status === 'running' && t.pty) {
        try {
          t.pty.resize(c, r);
        } catch {
          /* exited concurrently: resizing the rendered view is still fine */
        }
      }
      try {
        t.term.resize(c, r);
      } catch {
        /* ignore */
      }
      t.info.cols = c;
      t.info.rows = r;
      notify();
    },

    readScreen(id, lines = 100) {
      const t = terminals.get(id);
      if (!t || t.removed) return '';
      const count = clampInt(lines, 100, 1, SCROLLBACK_LINES + MAX_ROWS);
      return trimTrailingBlankLines(renderTail(t.term.buffer.active, count)).join('\n');
    },

    readNew(id) {
      const t = terminals.get(id);
      if (!t || t.removed) return '';
      const buf = t.term.buffer.active;
      if (buf.type === 'alternate') {
        // full-screen programs redraw in place: the whole screen is the news
        const screen = renderAll(buf);
        if (screen === t.readAltText) return '';
        t.readAltText = screen;
        return screen;
      }
      t.readAltText = null;
      const previous = t.readMarker;
      let text: string;
      let prefix = '';
      if (!previous) {
        text = renderAll(buf);
      } else if (previous.isDisposed || previous.line < 0) {
        text = renderAll(buf);
        prefix = '[… earlier output is no longer in the terminal buffer …]\n';
      } else {
        text = renderFrom(buf, previous.line);
      }
      const unchanged = !prefix && previous !== null && t.readText !== null && text === t.readText;
      try {
        previous?.dispose();
      } catch {
        /* ignore */
      }
      t.readMarker = registerCursorLineMarker(t) ?? null;
      t.readText = t.readMarker ? renderFrom(buf, t.readMarker.line) : null;
      return unchanged ? '' : prefix + text;
    },

    waitForOutput(id, opts) {
      const t = terminals.get(id);
      if (!t || t.removed) return Promise.resolve<TerminalWaitOutcome>('exited');
      const match = opts.match ?? null;
      const idleMs = Math.max(0, opts.idleMs ?? (match !== null ? Number.POSITIVE_INFINITY : 800));
      const maxMs = Math.max(0, opts.maxMs ?? 30_000);
      const requireOutput = opts.requireOutput ?? false;
      const needle = typeof match === 'string' ? match.toLowerCase() : '';
      const startedAt = Date.now();
      const startReceived = t.received;
      const marker = registerCursorLineMarker(t);
      const echoGuard = opts.ignoreEcho !== undefined;
      const baseline = echoGuard ? compactWhitespace(textFrom(t, marker)) : '';
      const echo = echoGuard ? compactWhitespace(opts.ignoreEcho ?? '') : '';

      return new Promise<TerminalWaitOutcome>((resolve) => {
        let done = false;
        let lastRenderedAt = -1;
        let lastText = '';
        let interval: NodeJS.Timeout | null = null;
        const signal = opts.signal;

        const currentText = (): string => {
          if (lastRenderedAt !== t.received) {
            lastText = textFrom(t, marker);
            lastRenderedAt = t.received;
          }
          return lastText;
        };

        const finish = (outcome: TerminalWaitOutcome) => {
          if (done) return;
          done = true;
          if (interval) clearInterval(interval);
          t.wakers.delete(check);
          signal?.removeEventListener('abort', onAbort);
          try {
            marker?.dispose();
          } catch {
            /* ignore */
          }
          resolve(outcome);
        };

        function check() {
          if (done) return;
          if (t!.removed) return finish('exited');
          const now = Date.now();
          // let xterm catch up before judging the screen (bounded by maxMs)
          if (t!.pendingParse > 0 && now - startedAt < maxMs) return;
          const gotOutput = t!.received > startReceived;
          if (match !== null && gotOutput) {
            const text = currentText();
            let hit: boolean;
            if (typeof match === 'string') hit = needle === '' || text.toLowerCase().includes(needle);
            else {
              match.lastIndex = 0;
              hit = match.test(text);
            }
            if (hit) return finish('matched');
          }
          if (t!.info.status === 'exited') return finish('exited');
          if (now - startedAt >= maxMs) return finish('timeout');
          if (requireOutput && !gotOutput) return;
          const quietSince = gotOutput ? Math.max(startedAt, t!.lastOutputAt) : startedAt;
          if (now - quietSince < idleMs) return;
          if (echoGuard) {
            const visible = compactWhitespace(currentText());
            if (visible === baseline || visible === baseline + echo) return;
          }
          finish('idle');
        }

        const onAbort = () => finish('aborted');
        if (signal?.aborted) return finish('aborted');
        signal?.addEventListener('abort', onAbort, { once: true });
        t.wakers.add(check);
        interval = setInterval(check, WAIT_TICK_MS);
        check();
      });
    },

    drain(id) {
      const t = terminals.get(id);
      if (!t || t.removed || t.pendingParse === 0) return Promise.resolve();
      return new Promise<void>((resolve) => t.drainWaiters.push(resolve));
    },

    getRawBuffer(id) {
      const t = terminals.get(id);
      if (!t) return '';
      if (t.rawChunks.length > 1 || t.rawLength > RAW_BUFFER_MAX) compactRaw(t);
      return t.rawChunks.join('');
    },

    applicationCursorKeys(id) {
      const t = terminals.get(id);
      if (!t || t.removed) return false;
      try {
        return t.term.modes.applicationCursorKeysMode;
      } catch {
        return false;
      }
    },

    kill(id) {
      const t = terminals.get(id);
      if (!t) return Promise.resolve();
      if (t.killing) return t.killing;
      t.killing = (async () => {
        if (t.info.status === 'running') {
          const exited = new Promise<void>((resolve) => t.exitWaiters.push(resolve));
          // Kill the tree first while the shell is still alive (taskkill /T needs the parent to enumerate children),
          // then close the pseudo console so the console host exits too.
          if (t.info.pid) await killProcessTree(t.info.pid);
          if (t.info.status === 'running') {
            try {
              t.pty?.kill();
            } catch {
              /* already gone */
            }
          }
          let timer: NodeJS.Timeout | null = null;
          await Promise.race([
            exited,
            new Promise<void>((resolve) => {
              timer = setTimeout(resolve, KILL_EXIT_TIMEOUT_MS);
            }),
          ]);
          if (timer) clearTimeout(timer);
          if (t.info.status === 'running') markExited(t, null);
        }
        dispose(t);
        terminals.delete(id);
        notify();
      })();
      return t.killing;
    },

    async killAllForSession(sessionId) {
      await Promise.all(sorted(sessionId).map((t) => manager.kill(t.info.id)));
    },

    async killAll() {
      await Promise.all(sorted().map((t) => manager.kill(t.info.id)));
    },

    list(sessionId) {
      return sorted(sessionId)
        .filter((t) => !t.removed)
        .map(snapshot);
    },

    get(id) {
      const t = terminals.get(id);
      return t && !t.removed ? snapshot(t) : undefined;
    },

    onOutput(cb) {
      outputListeners.add(cb);
      return () => {
        outputListeners.delete(cb);
      };
    },

    onChange(cb) {
      changeListeners.add(cb);
      return () => {
        changeListeners.delete(cb);
      };
    },
  };
  return manager;
}

export const terminalManager: TerminalManager = createTerminalManager();
