import type { ChildProcess } from 'node:child_process';
import type { GlobalSettings, ProcessInfo } from '../../shared/protocol';
import type { PermissionTarget, ToolContext, ToolDefinition, ToolResult } from './types';
import { resolveWorkingDirectory } from './command';
import { checkCommandSafety, cachedProtectedPids, getProtectedPids } from './commandGuard';
import { isInside, toDisplayPath } from './paths';
import { getSessionEnv } from './sessionEnv';
import {
  OutputSanitizer,
  abortError,
  argBool,
  argInt,
  argString,
  collapseCarriageReturns,
  errorMessage,
  formatSeconds,
  killProcessTree,
  killProcessTreeSync,
  oneLine,
  spawnShell,
  truncateMiddle,
} from './shell';

/** Max characters of (ANSI-stripped) output kept per process. */
const MAX_BUFFER_CHARS = 512 * 1024;
/** Finished processes kept for the UI / list_processes. */
const MAX_TRACKED = 200;
const EXIT_GRACE_MS = 2000;

export type WaitOutcome = 'matched' | 'exited' | 'timeout' | 'aborted';
export type QuietOutcome = 'quiet' | 'exited' | 'timeout' | 'aborted';

export interface StartProcessOptions {
  sessionId: string;
  command: string;
  cwd: string;
  name?: string;
  shell: GlobalSettings['shell'];
  /** Extra environment (the calling session's registered environment, tools/sessionEnv.ts); merged by spawnShell */
  env?: Record<string, string> | null;
}

export interface ReadOutputOptions {
  /** Return at most this many trailing lines (default 200; 0 = no limit) */
  tailLines?: number;
  /** Only output produced since the last reading that marked output as read (default false) */
  onlyNew?: boolean;
  /** Advance the "last read" cursor (default: same as onlyNew) */
  markRead?: boolean;
}

export interface ProcessManager {
  start(opts: StartProcessOptions): ProcessInfo;
  list(sessionId?: string): ProcessInfo[];
  get(id: string): ProcessInfo | undefined;
  readOutput(id: string, opts?: ReadOutputOptions): string;
  waitFor(id: string, matcher: string | RegExp | null, ms: number, signal?: AbortSignal): Promise<WaitOutcome>;
  /** Resolve once output has appeared and then stayed quiet for quietMs (or exit / maxMs / abort). */
  waitForQuiet(id: string, quietMs: number, maxMs: number, signal?: AbortSignal): Promise<QuietOutcome>;
  /** Subscribe to live output chunks of one process */
  onOutput(id: string, cb: (chunk: string) => void): () => void;
  stop(id: string): Promise<ProcessInfo | undefined>;
  stopAllForSession(sessionId: string): Promise<void>;
  stopAll(): Promise<void>;
  onChange(cb: (processes: ProcessInfo[]) => void): () => void;
}

interface ManagedProcess {
  info: ProcessInfo;
  seq: number;
  child: ChildProcess | null;
  text: string;
  /** absolute offset of text[0] (grows as old output is discarded) */
  base: number;
  readOffset: number;
  lastOutputAt: number;
  stopping: boolean;
  finalized: boolean;
  exitCode: number | null;
  graceTimer: NodeJS.Timeout | null;
  outDecoder: TextDecoder;
  errDecoder: TextDecoder;
  outSanitizer: OutputSanitizer;
  errSanitizer: OutputSanitizer;
  wakers: Set<() => void>;
  outputListeners: Set<(chunk: string) => void>;
  exitWaiters: Array<() => void>;
}

function defaultProcessName(command: string): string {
  return oneLine(command, 40);
}

function createProcessManager(): ProcessManager {
  const processes = new Map<string, ManagedProcess>();
  const changeListeners = new Set<(processes: ProcessInfo[]) => void>();
  let counter = 0;
  let exitHookInstalled = false;

  const snapshot = (m: ManagedProcess): ProcessInfo => ({ ...m.info });

  const sorted = (sessionId?: string): ManagedProcess[] =>
    [...processes.values()]
      .filter((m) => sessionId === undefined || m.info.sessionId === sessionId)
      .sort((a, b) => a.info.startedAt - b.info.startedAt || a.seq - b.seq);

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

  const wake = (m: ManagedProcess) => {
    for (const w of [...m.wakers]) w();
  };

  const append = (m: ManagedProcess, text: string) => {
    if (!text) return;
    m.text += text;
    m.lastOutputAt = Date.now();
    if (m.text.length > MAX_BUFFER_CHARS) {
      // drop the oldest ~20% at a line boundary so trimming is amortized
      let cut = m.text.length - Math.floor(MAX_BUFFER_CHARS * 0.8);
      const nl = m.text.indexOf('\n', cut);
      if (nl !== -1 && nl - cut < 4096) cut = nl + 1;
      m.text = m.text.slice(cut);
      m.base += cut;
    }
    for (const listener of [...m.outputListeners]) {
      try {
        listener(text);
      } catch {
        /* ignore */
      }
    }
    wake(m);
  };

  const prune = () => {
    if (processes.size <= MAX_TRACKED) return;
    for (const m of sorted()) {
      if (processes.size <= MAX_TRACKED) break;
      if (m.finalized) processes.delete(m.info.id);
    }
  };

  const finalize = (m: ManagedProcess, code: number | null) => {
    if (m.finalized) return;
    m.finalized = true;
    if (m.graceTimer) {
      clearTimeout(m.graceTimer);
      m.graceTimer = null;
    }
    append(m, m.outSanitizer.push(m.outDecoder.decode()) + m.outSanitizer.flush());
    append(m, m.errSanitizer.push(m.errDecoder.decode()) + m.errSanitizer.flush());
    m.info.status = m.stopping ? 'killed' : 'exited';
    m.info.exitCode = m.stopping ? null : code;
    m.info.endedAt = Date.now();
    m.child = null;
    const waiters = m.exitWaiters.splice(0);
    for (const w of waiters) w();
    wake(m);
    m.outputListeners.clear();
    notify();
    prune();
  };

  const installExitHook = () => {
    if (exitHookInstalled) return;
    exitHookInstalled = true;
    process.once('exit', () => {
      for (const m of processes.values()) {
        if (!m.finalized && m.info.pid) killProcessTreeSync(m.info.pid);
      }
    });
  };

  const manager: ProcessManager = {
    start(opts) {
      const seq = ++counter;
      const id = `p${seq}`;
      const m: ManagedProcess = {
        info: {
          id,
          sessionId: opts.sessionId,
          name: (opts.name ?? '').trim() || defaultProcessName(opts.command),
          command: opts.command,
          cwd: opts.cwd,
          status: 'running',
          exitCode: null,
          pid: null,
          startedAt: Date.now(),
          endedAt: null,
        },
        seq,
        child: null,
        text: '',
        base: 0,
        readOffset: 0,
        lastOutputAt: 0,
        stopping: false,
        finalized: false,
        exitCode: null,
        graceTimer: null,
        outDecoder: new TextDecoder('utf-8'),
        errDecoder: new TextDecoder('utf-8'),
        outSanitizer: new OutputSanitizer(),
        errSanitizer: new OutputSanitizer(),
        wakers: new Set(),
        outputListeners: new Set(),
        exitWaiters: [],
      };
      processes.set(id, m);

      let child: ChildProcess;
      try {
        child = spawnShell(opts.command, { cwd: opts.cwd, shell: opts.shell, env: opts.env ?? null });
      } catch (err) {
        append(m, `[failed to start: ${errorMessage(err)}]\n`);
        finalize(m, null);
        return snapshot(m);
      }
      m.child = child;
      m.info.pid = child.pid ?? null;

      child.stdout?.on('data', (chunk: Buffer) =>
        append(m, m.outSanitizer.push(m.outDecoder.decode(chunk, { stream: true }))),
      );
      child.stderr?.on('data', (chunk: Buffer) =>
        append(m, m.errSanitizer.push(m.errDecoder.decode(chunk, { stream: true }))),
      );
      child.on('error', (err) => {
        append(m, `\n[process error: ${err.message}]\n`);
        if (child.pid === undefined) finalize(m, null);
      });
      child.on('exit', (code) => {
        m.exitCode = code;
        if (!m.graceTimer && !m.finalized) {
          m.graceTimer = setTimeout(() => {
            child.stdout?.destroy();
            child.stderr?.destroy();
            finalize(m, m.exitCode);
          }, EXIT_GRACE_MS);
        }
      });
      child.on('close', (code) => finalize(m, code ?? m.exitCode));

      installExitHook();
      notify();
      return snapshot(m);
    },

    list(sessionId) {
      return sorted(sessionId).map(snapshot);
    },

    get(id) {
      const m = processes.get(id);
      return m ? snapshot(m) : undefined;
    },

    readOutput(id, opts = {}) {
      const m = processes.get(id);
      if (!m) return '';
      const onlyNew = opts.onlyNew ?? false;
      const markRead = opts.markRead ?? onlyNew;
      const tailLines =
        opts.tailLines === undefined || opts.tailLines === null || !Number.isFinite(opts.tailLines)
          ? 200
          : Math.max(0, Math.floor(opts.tailLines));
      const end = m.base + m.text.length;
      let start = m.base;
      let prefix = '';
      if (onlyNew) {
        if (m.readOffset < m.base) {
          prefix = `[… ${m.base - m.readOffset} characters of older output were discarded …]\n`;
        }
        start = Math.max(m.readOffset, m.base);
      } else if (m.base > 0) {
        prefix = '[… earlier output was discarded …]\n';
      }
      let text = m.text.slice(start - m.base);
      if (markRead) m.readOffset = end;
      text = collapseCarriageReturns(text);
      if (tailLines > 0 && text) {
        const endsWithNewline = text.endsWith('\n');
        const lines = (endsWithNewline ? text.slice(0, -1) : text).split('\n');
        if (lines.length > tailLines) {
          const omitted = lines.length - tailLines;
          prefix = '';
          text = `[… ${omitted} earlier lines omitted …]\n${lines.slice(-tailLines).join('\n')}${endsWithNewline ? '\n' : ''}`;
        }
      }
      return prefix + text;
    },

    waitFor(id, matcher, ms, signal) {
      const m = processes.get(id);
      if (!m) return Promise.resolve<WaitOutcome>('exited');
      return new Promise<WaitOutcome>((resolve) => {
        let done = false;
        let scanned = m.base;
        const overlap = typeof matcher === 'string' ? Math.max(0, matcher.length - 1) : 4096;
        const needle = typeof matcher === 'string' ? matcher.toLowerCase() : '';
        const test = (segment: string): boolean => {
          if (matcher === null) return false;
          if (typeof matcher === 'string') return needle === '' || segment.toLowerCase().includes(needle);
          matcher.lastIndex = 0;
          return matcher.test(segment);
        };
        let timer: NodeJS.Timeout | null = null;
        const finish = (outcome: WaitOutcome) => {
          if (done) return;
          done = true;
          if (timer) clearTimeout(timer);
          m.wakers.delete(check);
          signal?.removeEventListener('abort', onAbort);
          resolve(outcome);
        };
        const check = () => {
          if (done) return;
          if (matcher !== null) {
            const from = Math.max(m.base, scanned - overlap);
            const segment = m.text.slice(from - m.base);
            if (segment && test(collapseCarriageReturns(segment))) return finish('matched');
            scanned = m.base + m.text.length;
          }
          if (m.finalized) finish('exited');
        };
        const onAbort = () => finish('aborted');
        if (signal?.aborted) return finish('aborted');
        timer = setTimeout(() => finish('timeout'), Math.max(0, ms));
        signal?.addEventListener('abort', onAbort, { once: true });
        m.wakers.add(check);
        check();
      });
    },

    waitForQuiet(id, quietMs, maxMs, signal) {
      const m = processes.get(id);
      if (!m) return Promise.resolve<QuietOutcome>('exited');
      return new Promise<QuietOutcome>((resolve) => {
        let done = false;
        const startedAt = Date.now();
        let interval: NodeJS.Timeout | null = null;
        const finish = (outcome: QuietOutcome) => {
          if (done) return;
          done = true;
          if (interval) clearInterval(interval);
          m.wakers.delete(check);
          signal?.removeEventListener('abort', onAbort);
          resolve(outcome);
        };
        const check = () => {
          if (done) return;
          if (m.finalized) return finish('exited');
          const now = Date.now();
          if (m.lastOutputAt > 0 && now - m.lastOutputAt >= quietMs) return finish('quiet');
          if (now - startedAt >= maxMs) finish('timeout');
        };
        const onAbort = () => finish('aborted');
        if (signal?.aborted) return finish('aborted');
        signal?.addEventListener('abort', onAbort, { once: true });
        m.wakers.add(check);
        interval = setInterval(check, 100);
        check();
      });
    },

    onOutput(id, cb) {
      const m = processes.get(id);
      if (!m || m.finalized) return () => {};
      m.outputListeners.add(cb);
      return () => {
        m.outputListeners.delete(cb);
      };
    },

    async stop(id) {
      const m = processes.get(id);
      if (!m) return undefined;
      if (!m.finalized) {
        m.stopping = true;
        const exited = new Promise<void>((resolve) => m.exitWaiters.push(resolve));
        const pid = m.info.pid;
        if (pid) await killProcessTree(pid);
        else {
          try {
            m.child?.kill();
          } catch {
            /* ignore */
          }
        }
        let timer: NodeJS.Timeout | null = null;
        await Promise.race([
          exited,
          new Promise<void>((resolve) => {
            timer = setTimeout(resolve, 5000);
          }),
        ]);
        if (timer) clearTimeout(timer);
        if (!m.finalized) {
          try {
            m.child?.kill('SIGKILL');
          } catch {
            /* ignore */
          }
          m.child?.stdout?.destroy();
          m.child?.stderr?.destroy();
          finalize(m, null);
        }
      }
      return snapshot(m);
    },

    async stopAllForSession(sessionId) {
      await Promise.all(
        sorted(sessionId)
          .filter((m) => !m.finalized)
          .map((m) => manager.stop(m.info.id)),
      );
    },

    async stopAll() {
      await Promise.all(
        sorted()
          .filter((m) => !m.finalized)
          .map((m) => manager.stop(m.info.id)),
      );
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

export const processManager: ProcessManager = createProcessManager();

// ───────────────────────────── tools ─────────────────────────────

type Args = Record<string, unknown>;

const QUIET_MS = 2000;

function statusText(info: ProcessInfo): string {
  if (info.status === 'running') return `running (pid ${info.pid ?? 'unknown'})`;
  if (info.status === 'killed') return 'stopped (killed)';
  return `exited with code ${info.exitCode ?? 'unknown'}`;
}

function normalizeProcessId(raw: unknown): string {
  const s = (argString(raw) ?? '').trim().toLowerCase();
  return /^\d+$/.test(s) ? `p${s}` : s;
}

function findSessionProcess(ctx: ToolContext, raw: unknown): { info: ProcessInfo } | { error: string } {
  const id = normalizeProcessId(raw);
  if (!id) return { error: 'Error: "process_id" is required, e.g. {"process_id": "p1"}.' };
  const info = processManager.get(id);
  if (!info || info.sessionId !== ctx.sessionId) {
    const mine = processManager.list(ctx.sessionId);
    const known = mine.length
      ? `Processes in this session: ${mine.map((p) => `${p.id} (${p.status})`).join(', ')}.`
      : 'There are no background processes in this session.';
    return { error: `Error: no process "${id}" in this session. ${known}` };
  }
  return { info };
}

function parseWaitFor(raw: unknown): { matcher: string | RegExp | null } | { error: string } {
  if (raw === undefined || raw === null) return { matcher: null };
  const s = argString(raw);
  if (s === undefined) return { error: 'Error: "wait_for" must be a string (text to wait for, or /regex/).' };
  const trimmed = s.trim();
  if (!trimmed) return { matcher: null };
  const re = /^\/([\s\S]+)\/([a-z]*)$/.exec(trimmed);
  if (re) {
    try {
      return { matcher: new RegExp(re[1], re[2].replace(/[gy]/g, '')) };
    } catch (err) {
      return { error: `Error: invalid wait_for regular expression ${trimmed}: ${errorMessage(err)}` };
    }
  }
  return { matcher: s };
}

function processDisplay(info: ProcessInfo, output: string) {
  return {
    kind: 'process' as const,
    processId: info.id,
    name: info.name,
    command: info.command,
    status: info.status,
    exitCode: info.exitCode,
    output: truncateMiddle(output, 50_000, 0.2),
  };
}

export const startProcessTool: ToolDefinition<Args> = {
  name: 'start_process',
  description:
    'Start a long-running command in the background: dev servers, watchers, `npm run dev`, `python -m http.server`. ' +
    'Returns once the output contains `wait_for`, the process exits, or `wait_ms` passes (without wait_for: once output has been quiet for ~2s). ' +
    'The process keeps running: check new output with read_process_output, test servers with http_request, and call stop_process when done. ' +
    'Example: {"command": "npm run dev", "wait_for": "Local:"}.',
  parameters: {
    type: 'object',
    properties: {
      command: { type: 'string', description: 'The command line to start, e.g. "npm run dev".' },
      cwd: { type: 'string', description: 'Working directory relative to the project root (default: the project root).' },
      name: { type: 'string', description: 'Optional short label for the process, e.g. "web server".' },
      wait_for: {
        type: 'string',
        description:
          'Text to wait for in the output (case-insensitive), or a regex written as /pattern/. Examples: "listening on", "/ready in \\d+/".',
      },
      wait_ms: { type: 'integer', description: 'Maximum time to wait in milliseconds (default 8000, max 60000).' },
    },
    required: ['command'],
  },
  permission: 'execute',
  allowedInPlanMode: false,
  describe: (args) => `Start ${oneLine(args?.command)}`,
  permissionTarget: (args): PermissionTarget => {
    const command = (argString(args?.command) ?? '').trim();
    void getProtectedPids();
    if (command) {
      const shell: GlobalSettings['shell'] = process.platform === 'win32' ? 'powershell' : 'bash';
      const guard = checkCommandSafety(command, { shell, protectedPids: cachedProtectedPids() });
      if (!guard.ok) return { cls: 'read', description: `Blocked command: ${oneLine(command, 200)}` };
    }
    return { cls: 'execute', command, description: command };
  },
  async execute(args, ctx): Promise<ToolResult> {
    const command = (argString(args.command) ?? '').trim();
    if (!command) return { content: 'Error: "command" is required, e.g. {"command": "npm run dev"}.', isError: true };
    const guard = checkCommandSafety(command, { shell: ctx.settings?.shell ?? 'powershell', protectedPids: await getProtectedPids() });
    if (!guard.ok) return { content: guard.reason, isError: true };
    const cwdResult = resolveWorkingDirectory(ctx, args.cwd);
    if ('error' in cwdResult) return { content: cwdResult.error, isError: true };
    const cwd = cwdResult.cwd;
    const wait = parseWaitFor(args.wait_for);
    if ('error' in wait) return { content: wait.error, isError: true };
    const waitMs = argInt(args.wait_ms, 8000, 0, 60_000);

    const duplicate = processManager
      .list(ctx.sessionId)
      .find((p) => p.status === 'running' && p.command === command && isInside(p.cwd, cwd) && isInside(cwd, p.cwd));

    const started = processManager.start({
      sessionId: ctx.sessionId,
      command,
      cwd,
      name: argString(args.name),
      shell: ctx.settings?.shell ?? 'powershell',
      // §21.7: a builder session's registered environment (order guard) reaches every process it starts
      env: getSessionEnv(ctx.sessionId),
    });
    const unsubscribe = processManager.onOutput(started.id, (chunk) => ctx.onOutput(chunk));
    const waitStart = Date.now();
    let outcome: WaitOutcome | QuietOutcome;
    try {
      outcome =
        wait.matcher !== null
          ? await processManager.waitFor(started.id, wait.matcher, waitMs, ctx.signal)
          : await processManager.waitForQuiet(started.id, QUIET_MS, waitMs, ctx.signal);
    } finally {
      unsubscribe();
    }
    if (outcome === 'aborted') {
      await processManager.stop(started.id);
      throw abortError();
    }
    const waited = Date.now() - waitStart;
    const info = processManager.get(started.id) ?? started;
    const output = processManager.readOutput(started.id, { tailLines: 80, onlyNew: false, markRead: true });

    const lines: string[] = [];
    lines.push(`Started background process ${info.id} (pid ${info.pid ?? 'unknown'}): ${command}`);
    const displayCwd = toDisplayPath(ctx.workspace, cwd);
    if (displayCwd !== '.') lines.push(`cwd: ${displayCwd}`);
    const waitForText = JSON.stringify(argString(args.wait_for) ?? '');
    if (info.status === 'running') {
      if (outcome === 'matched') lines.push(`Status: running — the output matched wait_for ${waitForText} after ${formatSeconds(waited)}.`);
      else if (outcome === 'timeout' && wait.matcher !== null)
        lines.push(
          `Status: running — wait_for ${waitForText} did not appear within ${formatSeconds(waitMs)}. The process is still running; check read_process_output.`,
        );
      else if (outcome === 'quiet') lines.push(`Status: running (output settled after ${formatSeconds(waited)}).`);
      else lines.push(`Status: running (waited ${formatSeconds(waited)}).`);
    } else if (info.status === 'exited') {
      const ran = (info.endedAt ?? Date.now()) - info.startedAt;
      lines.push(`Status: exited with code ${info.exitCode ?? 'unknown'} after ${formatSeconds(ran)}.`);
    } else {
      lines.push('Status: killed.');
    }
    if (duplicate) {
      lines.push(
        `Note: ${duplicate.id} was already running the same command. Stop it with stop_process if you meant to restart (e.g. to free its port).`,
      );
    }
    lines.push('', 'Output so far:', output.trim() ? output.replace(/\s+$/, '') : '(no output yet)');
    if (info.status === 'running') {
      lines.push(
        '',
        `The process keeps running in the background. Use read_process_output with process_id "${info.id}" for new output, http_request to test it, and stop_process when finished.`,
      );
    } else if (info.status === 'exited' && info.exitCode === 0) {
      lines.push('', 'The process already exited. For one-shot commands use run_command instead.');
    } else if (info.status === 'exited') {
      lines.push('', 'The process failed. Read the output above, fix the problem, then start it again.');
    }
    const content = truncateMiddle(lines.join('\n'), ctx.maxOutputChars || 40_000, 0.3);
    return {
      content,
      isError: info.status === 'exited' && info.exitCode !== 0,
      display: processDisplay(info, output),
    };
  },
};

export const readProcessOutputTool: ToolDefinition<Args> = {
  name: 'read_process_output',
  description:
    'Read the output of a background process started with start_process. By default returns only the output produced since your last read, together with the process status and exit code.',
  parameters: {
    type: 'object',
    properties: {
      process_id: { type: 'string', description: 'Process id returned by start_process, e.g. "p1".' },
      tail_lines: { type: 'integer', description: 'Return at most this many of the latest lines (default 100).' },
      only_new: {
        type: 'boolean',
        description: 'true (default): only output since the last read. false: the latest tail_lines lines.',
      },
    },
    required: ['process_id'],
  },
  permission: 'read',
  allowedInPlanMode: true,
  describe: (args) => `Read output of ${normalizeProcessId(args?.process_id) || 'process'}`,
  async execute(args, ctx): Promise<ToolResult> {
    const found = findSessionProcess(ctx, args.process_id);
    if ('error' in found) return { content: found.error, isError: true };
    const { info } = found;
    const tailLines = argInt(args.tail_lines, 100, 1, 10_000);
    const onlyNew = argBool(args.only_new, true);
    const output = processManager.readOutput(info.id, { tailLines, onlyNew, markRead: true });
    const current = processManager.get(info.id) ?? info;
    const header = `Process ${current.id} (${current.command}) — ${statusText(current)}`;
    const body = onlyNew
      ? output.trim()
        ? `New output since the last read:\n${output.replace(/\s+$/, '')}`
        : '(no new output since the last read)'
      : output.trim()
        ? `Latest output:\n${output.replace(/\s+$/, '')}`
        : '(no output yet)';
    return {
      content: truncateMiddle(`${header}\n\n${body}`, ctx.maxOutputChars || 40_000, 0.2),
      display: processDisplay(current, output),
    };
  },
};

export const stopProcessTool: ToolDefinition<Args> = {
  name: 'stop_process',
  description: 'Stop a background process started with start_process (kills its whole process tree) and return its final output.',
  parameters: {
    type: 'object',
    properties: {
      process_id: { type: 'string', description: 'Process id returned by start_process, e.g. "p1".' },
    },
    required: ['process_id'],
  },
  permission: 'read',
  allowedInPlanMode: true,
  describe: (args) => `Stop ${normalizeProcessId(args?.process_id) || 'process'}`,
  async execute(args, ctx): Promise<ToolResult> {
    const found = findSessionProcess(ctx, args.process_id);
    if ('error' in found) return { content: found.error, isError: true };
    const wasRunning = found.info.status === 'running';
    const after = (await processManager.stop(found.info.id)) ?? found.info;
    const tail = processManager.readOutput(after.id, { tailLines: 40, onlyNew: false, markRead: true });
    const headline = wasRunning
      ? `Stopped process ${after.id} (${after.command}); its process tree was killed.`
      : `Process ${after.id} (${after.command}) was not running: ${statusText(after)}.`;
    return {
      content: truncateMiddle(
        `${headline}\n\nFinal output (last 40 lines):\n${tail.trim() ? tail.replace(/\s+$/, '') : '(no output)'}`,
        ctx.maxOutputChars || 40_000,
        0.2,
      ),
      display: processDisplay(after, tail),
    };
  },
};

function formatAgo(ms: number): string {
  return `${formatSeconds(Math.max(0, Date.now() - ms))} ago`;
}

export const listProcessesTool: ToolDefinition<Args> = {
  name: 'list_processes',
  description: 'List the background processes started in this session (id, status, command).',
  parameters: { type: 'object', properties: {} },
  permission: 'read',
  allowedInPlanMode: true,
  describe: () => 'List background processes',
  async execute(_args, ctx): Promise<ToolResult> {
    const list = processManager.list(ctx.sessionId);
    if (!list.length) {
      const text = 'No background processes in this session. Start one with start_process.';
      return { content: text, display: { kind: 'text', text } };
    }
    const lines = list.map((p) => {
      const cwd = toDisplayPath(ctx.workspace, p.cwd);
      const when = p.status === 'running' ? `started ${formatAgo(p.startedAt)}` : `ended ${formatAgo(p.endedAt ?? p.startedAt)}`;
      return `${p.id}  ${statusText(p)}  ${p.command}${cwd !== '.' ? `  (cwd: ${cwd})` : ''}  — ${when}`;
    });
    const text = lines.join('\n');
    return { content: text, display: { kind: 'text', text } };
  },
};
