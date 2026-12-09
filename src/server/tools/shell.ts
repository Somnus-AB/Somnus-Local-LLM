import { spawn, spawnSync, type ChildProcess } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import type { GlobalSettings } from '../../shared/protocol';
import { mergeSessionEnv } from './sessionEnv';

export type ShellKind = GlobalSettings['shell'];

export interface ShellInvocation {
  file: string;
  args: string[];
  windowsVerbatimArguments?: boolean;
}

// ───────────────────────────── shell selection ─────────────────────────────

/**
 * PowerShell 5.1 wrapper. The user command sits on its own line(s) so trailing comments can't swallow the suffix.
 * Exit code: last native command's non-zero $LASTEXITCODE wins; otherwise a failed last statement ($? false, e.g. a
 * cmdlet error) exits 1. PS 5.1 flips $? to false when a native command merely writes to stderr under `2>&1`
 * (NativeCommandError) — in that case the real exit code (0) is kept.
 */
const PS_PREFIX =
  "$ProgressPreference='SilentlyContinue'; [Console]::OutputEncoding=[System.Text.Encoding]::UTF8; $global:LASTEXITCODE=$null";
const PS_SUFFIX =
  "$lcOk=$?; $lcCode=$global:LASTEXITCODE; if ($lcCode -ne $null -and $lcCode -ne 0) { exit $lcCode }; " +
  "if (-not $lcOk) { if ($lcCode -eq 0 -and $Error.Count -gt 0 -and \"$($Error[0].FullyQualifiedErrorId)\" -like 'NativeCommandError*') { exit 0 }; exit 1 }; exit 0";

let gitBashCache: string | null | undefined;

/** Locate Git for Windows' bash.exe. Never returns the WSL launcher (C:\Windows\System32\bash.exe). */
export function findGitBash(): string | null {
  if (gitBashCache !== undefined) return gitBashCache;
  const env = process.env;
  const candidates: string[] = [];
  const bases = [
    env.ProgramFiles,
    env.ProgramW6432,
    env['ProgramFiles(x86)'],
    env.LOCALAPPDATA ? path.win32.join(env.LOCALAPPDATA, 'Programs') : undefined,
  ];
  for (const base of bases) if (base) candidates.push(path.win32.join(base, 'Git', 'bin', 'bash.exe'));
  const pathVar = env.PATH ?? env.Path ?? '';
  for (const rawDir of pathVar.split(';')) {
    const dir = rawDir.trim().replace(/^"|"$/g, '').replace(/[\\/]+$/, '');
    if (!dir) continue;
    try {
      if (!fs.existsSync(path.win32.join(dir, 'git.exe'))) continue;
    } catch {
      continue;
    }
    // <root>\cmd\git.exe, <root>\bin\git.exe or <root>\mingw64\bin\git.exe
    let root = path.win32.dirname(dir);
    if (path.win32.basename(dir).toLowerCase() === 'bin' && path.win32.basename(root).toLowerCase() === 'mingw64') {
      root = path.win32.dirname(root);
    }
    candidates.push(path.win32.join(root, 'bin', 'bash.exe'), path.win32.join(root, 'usr', 'bin', 'bash.exe'));
  }
  candidates.push('C:\\Program Files\\Git\\bin\\bash.exe');
  for (const c of candidates) {
    if (/\\system32\\|\\windowsapps\\|\\sysnative\\/i.test(c)) continue;
    try {
      if (fs.statSync(c).isFile()) return (gitBashCache = c);
    } catch {
      /* not there */
    }
  }
  return (gitBashCache = null);
}

function windowsSystemBinary(relative: string, fallback: string): string {
  const root = process.env.SystemRoot ?? process.env.windir;
  if (root) {
    const candidate = path.win32.join(root, 'System32', relative);
    try {
      if (fs.existsSync(candidate)) return candidate;
    } catch {
      /* ignore */
    }
  }
  return fallback;
}

export function buildShellInvocation(
  command: string,
  shell: GlobalSettings['shell'],
  platform: NodeJS.Platform = process.platform,
): ShellInvocation {
  if (platform === 'win32') {
    if (shell === 'cmd') {
      const cmd = process.platform === 'win32' ? process.env.ComSpec || windowsSystemBinary('cmd.exe', 'cmd.exe') : 'cmd.exe';
      return { file: cmd, args: ['/d', '/s', '/c', `"${command}"`], windowsVerbatimArguments: true };
    }
    if (shell === 'bash') {
      const bash = process.platform === 'win32' ? findGitBash() : null;
      if (bash) return { file: bash, args: ['-lc', command], windowsVerbatimArguments: false };
    }
    const powershell =
      process.platform === 'win32'
        ? windowsSystemBinary('WindowsPowerShell\\v1.0\\powershell.exe', 'powershell.exe')
        : 'powershell.exe';
    return {
      file: powershell,
      args: [
        '-NoLogo',
        '-NoProfile',
        '-NonInteractive',
        '-ExecutionPolicy',
        'Bypass',
        '-Command',
        `${PS_PREFIX}\n${command}\n${PS_SUFFIX}`,
      ],
      windowsVerbatimArguments: false,
    };
  }
  let bashPath = '/bin/bash';
  try {
    if (!fs.existsSync(bashPath)) bashPath = '';
  } catch {
    bashPath = '';
  }
  if (bashPath) return { file: bashPath, args: ['-lc', command] };
  return { file: '/bin/sh', args: ['-c', command] };
}

/**
 * Environment for spawned commands: non-interactive, no colors, no pagers, unbuffered UTF-8 Python. `sessionEnv` (the
 * calling session's registered environment, tools/sessionEnv.ts) is merged after process.env and before the
 * tool-specific variables; PYTHONPATH / NODE_OPTIONS are joined with an existing value instead of replacing it.
 */
export function buildShellEnv(sessionEnv: Record<string, string> | null = null): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = {
    ...mergeSessionEnv({ ...process.env }, sessionEnv),
    CI: '1',
    FORCE_COLOR: '0',
    NO_COLOR: '1',
    TERM: 'dumb',
    PAGER: 'cat',
    GIT_PAGER: 'cat',
    npm_config_yes: 'true',
    PYTHONUNBUFFERED: '1',
    PYTHONIOENCODING: 'utf-8',
  };
  // Git Bash login shells keep the working directory when this is set.
  if (process.platform === 'win32') env.CHERE_INVOKING = '1';
  return env;
}

/**
 * Spawn a command through the configured shell with piped stdout/stderr. May throw synchronously (e.g. bad cwd).
 * `env`: the calling session's registered environment (getSessionEnv), merged by buildShellEnv.
 */
export function spawnShell(command: string, opts: { cwd: string; shell: ShellKind; env?: Record<string, string> | null }): ChildProcess {
  const inv = buildShellInvocation(command, opts.shell);
  return spawn(inv.file, inv.args, {
    cwd: opts.cwd,
    env: buildShellEnv(opts.env ?? null),
    stdio: ['ignore', 'pipe', 'pipe'],
    windowsHide: true,
    windowsVerbatimArguments: inv.windowsVerbatimArguments ?? false,
    // posix: own process group so the whole tree can be killed with process.kill(-pid)
    detached: process.platform !== 'win32',
  });
}

// ───────────────────────────── killing ─────────────────────────────

function isAlive(pid: number, group: boolean): boolean {
  try {
    process.kill(group ? -pid : pid, 0);
    return true;
  } catch (err) {
    return (err as NodeJS.ErrnoException).code === 'EPERM';
  }
}

/** Kill a process and all of its descendants. Resolves when done (never rejects). */
export function killProcessTree(pid: number): Promise<void> {
  if (!Number.isInteger(pid) || pid <= 0) return Promise.resolve();
  if (process.platform === 'win32') {
    return new Promise<void>((resolve) => {
      let settled = false;
      const finish = () => {
        if (settled) return;
        settled = true;
        resolve();
      };
      try {
        const tk = spawn(windowsSystemBinary('taskkill.exe', 'taskkill.exe'), ['/pid', String(pid), '/T', '/F'], {
          stdio: 'ignore',
          windowsHide: true,
        });
        tk.on('error', () => {
          try {
            process.kill(pid);
          } catch {
            /* already gone */
          }
          finish();
        });
        tk.on('exit', finish);
        setTimeout(finish, 15000).unref();
      } catch {
        try {
          process.kill(pid);
        } catch {
          /* already gone */
        }
        finish();
      }
    });
  }
  return new Promise<void>((resolve) => {
    const send = (signal: NodeJS.Signals): boolean => {
      try {
        process.kill(-pid, signal);
        return true;
      } catch {
        try {
          process.kill(pid, signal);
          return true;
        } catch {
          return false;
        }
      }
    };
    if (!send('SIGTERM')) {
      resolve();
      return;
    }
    const started = Date.now();
    const check = () => {
      if (!isAlive(pid, true) && !isAlive(pid, false)) return resolve();
      if (Date.now() - started > 2000) {
        send('SIGKILL');
        return resolve();
      }
      setTimeout(check, 50);
    };
    setTimeout(check, 50);
  });
}

/** Synchronous best-effort tree kill, for `process.on('exit')` handlers. */
export function killProcessTreeSync(pid: number): void {
  if (!Number.isInteger(pid) || pid <= 0) return;
  try {
    if (process.platform === 'win32') {
      spawnSync(windowsSystemBinary('taskkill.exe', 'taskkill.exe'), ['/pid', String(pid), '/T', '/F'], {
        stdio: 'ignore',
        windowsHide: true,
        timeout: 5000,
      });
    } else {
      try {
        process.kill(-pid, 'SIGKILL');
      } catch {
        process.kill(pid, 'SIGKILL');
      }
    }
  } catch {
    /* best effort */
  }
}

// ───────────────────────────── text helpers ─────────────────────────────

// OSC (…BEL / …ESC\), CSI (7-bit and 8-bit), DCS/SOS/PM/APC strings, and remaining 2-byte escapes.
const ANSI_PATTERN =
  /\u001b\][\s\S]*?(?:\u0007|\u001b\\)|(?:\u001b\[|\u009b)[0-?]*[ -/]*[@-~]|\u001b[PX^_][\s\S]*?\u001b\\|\u001b[ -/]*[0-~]/g;
// C0 controls except \t \n \r (after escape sequences were removed; also drops stray ESC)
const CONTROL_PATTERN = /[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/g;

export function stripAnsi(text: string): string {
  if (!text) return text;
  return text.replace(ANSI_PATTERN, '').replace(CONTROL_PATTERN, '');
}

/** Resolve carriage-return progress output (`10%\r20%\r100%`) to what a terminal would finally show per line. */
export function collapseCarriageReturns(text: string): string {
  if (!text.includes('\r')) return text;
  return text
    .replace(/\r\n/g, '\n')
    .split('\n')
    .map((line) => {
      if (!line.includes('\r')) return line;
      const parts = line.split('\r');
      for (let i = parts.length - 1; i >= 0; i--) if (parts[i] !== '') return parts[i];
      return '';
    })
    .join('\n');
}

/**
 * Streaming sanitizer for process output: strips ANSI escapes that may be split across chunks and normalizes CRLF.
 * Lone `\r` (progress bars) is kept; use collapseCarriageReturns on the final text.
 */
export class OutputSanitizer {
  private held = '';

  push(chunk: string): string {
    let text = this.held + chunk;
    this.held = '';
    // hold back a trailing, possibly incomplete escape sequence
    const esc = text.lastIndexOf('\u001b');
    if (esc !== -1 && text.length - esc <= 2048) {
      const tail = text.slice(esc);
      if (/^\u001b(?:\[[0-?]*[ -/]*|\][^\u0007\u001b]*|\][^\u0007]*\u001b|[PX^_][^\u001b]*|[PX^_][^\u001b]*\u001b|[ -/]*)$/.test(tail)) {
        this.held = tail;
        text = text.slice(0, esc);
      }
    }
    // hold back a trailing \r that may be the first half of \r\n
    if (text.endsWith('\r')) {
      this.held = '\r' + this.held;
      text = text.slice(0, -1);
    }
    return stripAnsi(text.replace(/\r\n/g, '\n'));
  }

  flush(): string {
    const rest = this.held;
    this.held = '';
    return stripAnsi(rest.replace(/\r\n/g, '\n'));
  }
}

function omissionMarker(omitted: number): string {
  return `\n[… ${omitted} characters omitted …]\n`;
}

function safeCut(text: string, index: number): number {
  // don't split a surrogate pair
  if (index > 0 && index < text.length) {
    const code = text.charCodeAt(index);
    if (code >= 0xdc00 && code <= 0xdfff) return index - 1;
  }
  return index;
}

/** Keep the head (headRatio) and tail of `text` so the result is at most maxChars long. */
export function truncateMiddle(text: string, maxChars: number, headRatio = 0.3): string {
  if (typeof text !== 'string') text = String(text ?? '');
  const max = Math.floor(maxChars);
  if (!(max > 0)) return '';
  if (text.length <= max) return text;
  const ratio = Math.min(1, Math.max(0, Number.isFinite(headRatio) ? headRatio : 0.3));
  const markerLen = omissionMarker(text.length).length;
  if (max <= markerLen + 2) return text.slice(0, safeCut(text, max));
  const budget = max - markerLen;
  const headLen = safeCut(text, Math.floor(budget * ratio));
  const tailStart = text.length - (budget - Math.floor(budget * ratio));
  const tailIdx = tailStart < text.length && (text.charCodeAt(tailStart) & 0xfc00) === 0xdc00 ? tailStart + 1 : tailStart;
  const omitted = tailIdx - headLen;
  return text.slice(0, headLen) + omissionMarker(omitted) + text.slice(tailIdx);
}

// ───────────────────────────── misc helpers shared by tools ─────────────────────────────

/** Tool args arrive as loosely-typed JSON from the model; these coerce defensively. */
export function argString(value: unknown): string | undefined {
  if (typeof value === 'string') return value;
  if (typeof value === 'number' || typeof value === 'boolean') return String(value);
  return undefined;
}

export function argInt(value: unknown, fallback: number, min: number, max: number): number {
  const n =
    typeof value === 'number' ? value : typeof value === 'string' && value.trim() !== '' ? Number(value.trim()) : Number.NaN;
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, Math.trunc(n)));
}

export function argBool(value: unknown, fallback: boolean): boolean {
  if (typeof value === 'boolean') return value;
  if (typeof value === 'number') return value !== 0;
  if (typeof value === 'string') {
    const v = value.trim().toLowerCase();
    if (v === 'true' || v === 'yes' || v === '1') return true;
    if (v === 'false' || v === 'no' || v === '0') return false;
  }
  return fallback;
}

export function errorMessage(err: unknown): string {
  if (err instanceof Error) return err.message;
  return String(err);
}

export function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

/** Collapse whitespace and cap length (for describe() labels). */
export function oneLine(text: unknown, max = 120): string {
  const s = String(text ?? '')
    .replace(/\s+/g, ' ')
    .trim();
  return s.length > max ? s.slice(0, max - 1) + '…' : s;
}

export function abortError(): DOMException {
  return new DOMException('Aborted', 'AbortError');
}

export function throwIfAborted(signal: AbortSignal | undefined): void {
  if (signal?.aborted) throw abortError();
}

export function formatSeconds(ms: number): string {
  const s = ms / 1000;
  if (s < 10) return `${Math.round(s * 10) / 10}s`;
  if (s < 120) return `${Math.round(s)}s`;
  const m = Math.floor(s / 60);
  return `${m}m ${Math.round(s - m * 60)}s`;
}

/** Bounded text accumulator keeping the first `headCap` and last `tailCap` characters. */
export class HeadTailBuffer {
  private head = '';
  private tailParts: string[] = [];
  private tailLen = 0;
  private omitted = 0;

  constructor(
    private readonly headCap = 256 * 1024,
    private readonly tailCap = 768 * 1024,
  ) {}

  push(text: string): void {
    if (!text) return;
    if (this.head.length < this.headCap) {
      const room = this.headCap - this.head.length;
      this.head += text.slice(0, room);
      text = text.slice(room);
      if (!text) return;
    }
    this.tailParts.push(text);
    this.tailLen += text.length;
    if (this.tailLen > this.tailCap * 1.5) this.compact();
  }

  private compact(): void {
    let joined = this.tailParts.join('');
    if (joined.length > this.tailCap) {
      const cut = joined.length - this.tailCap;
      this.omitted += cut;
      joined = joined.slice(cut);
    }
    this.tailParts = [joined];
    this.tailLen = joined.length;
  }

  toString(): string {
    this.compact();
    const tail = this.tailParts.join('');
    return this.omitted > 0 ? this.head + omissionMarker(this.omitted) + tail : this.head + tail;
  }

  get length(): number {
    return this.head.length + this.tailLen + this.omitted;
  }
}
