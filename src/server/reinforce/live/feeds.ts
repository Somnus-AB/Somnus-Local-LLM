import { spawn, type ChildProcess } from 'node:child_process';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import type { GlobalSettings } from '../../../shared/protocol';
import type { LiveFeedSource, LiveFeedTestResult } from '../../../shared/reinforce';
import { HttpError } from '../../security';
import { resolveWorkspaceDir } from '../../sessions/store';
import { buildShellEnv, buildShellInvocation, killProcessTree, stripAnsi } from '../../tools/shell';
import { normalizeFeedSource } from './config';
import { previewJson } from './metrics';
import { harnessEnv, liveLayout, resolveInterpreter, type LiveRuntime } from './paths';

/**
 * Observation sources of LIVE runs (SPEC-PHASE3.md §9.1): a streaming program, a command or URL polled every interval,
 * a tailed file, a replay of recorded data, or the agent-built adapter `.localclaude/live/feed.*`. Every source hands
 * one observation at a time to the engine (awaiting it — so fast sources get back-pressure) and reports its status.
 * Errors are retried with a growing back-off (2 s → 60 s).
 */

export type FeedStatus = 'starting' | 'running' | 'error' | 'idle';

export interface FeedHandlers {
  observation(value: unknown): Promise<void> | void;
  status(status: FeedStatus, error: string | null): void;
  /** finite sources (replay) finished */
  ended?(detail: string): void;
}

export interface FeedOptions {
  workspace: string;
  intervalSeconds: number;
  runtime: LiveRuntime;
  shell: GlobalSettings['shell'];
  env?: Record<string, string | undefined>;
  backoffMinMs?: number;
  backoffMaxMs?: number;
  /** file feeds: also deliver rows that existed before the start (default: only new rows) */
  fileFromStart?: boolean;
  /** replay feeds: use this speed instead of the configured one */
  replaySpeed?: number;
  requestTimeoutMs?: number;
}

export interface LiveFeed {
  start(): void;
  stop(): Promise<void>;
}

const MAX_QUEUED_LINES = 10_000;
const MAX_POLL_OUTPUT = 4 * 1024 * 1024;

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function clip(text: string, max = 300): string {
  const t = text.replace(/\s+/g, ' ').trim();
  return t.length > max ? `${t.slice(0, max - 1)}…` : t;
}

/** `a.b[0].c` / `a.b.0.c` → value, or undefined when a segment is missing. */
export function pickJsonPath(value: unknown, jsonPath: string | null): unknown {
  if (!jsonPath) return value;
  const segments = jsonPath
    .replace(/\[(\d+)\]/g, '.$1')
    .split('.')
    .map((s) => s.trim())
    .filter(Boolean);
  let current: unknown = value;
  for (const seg of segments) {
    if (current === null || current === undefined) return undefined;
    if (Array.isArray(current) && /^\d+$/.test(seg)) current = current[Number(seg)];
    else if (typeof current === 'object') current = (current as Record<string, unknown>)[seg];
    else return undefined;
  }
  return current;
}

/** Minimal RFC 4180 CSV line parser (quotes and escaped quotes). */
export function parseCsvLine(line: string): string[] {
  const out: string[] = [];
  let cur = '';
  let quoted = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (quoted) {
      if (ch === '"' && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else if (ch === '"') quoted = false;
      else cur += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ',') {
      out.push(cur);
      cur = '';
    } else cur += ch;
  }
  out.push(cur);
  return out;
}

function convertCell(text: string): unknown {
  const v = text.trim();
  if (v === '') return null;
  if (/^(true|false)$/i.test(v)) return v.toLowerCase() === 'true';
  const n = Number(v);
  return Number.isFinite(n) ? n : v;
}

export function csvRow(header: readonly string[], line: string): Record<string, unknown> {
  const cells = parseCsvLine(line);
  const row: Record<string, unknown> = {};
  header.forEach((h, i) => {
    if (h) row[h] = convertCell(cells[i] ?? '');
  });
  return row;
}

/** An observations.jsonl row `{seq, at, observation}` is unwrapped; anything else is the observation itself. */
export function unwrapRecorded(value: unknown): unknown {
  if (value && typeof value === 'object' && !Array.isArray(value)) {
    const v = value as Record<string, unknown>;
    if ('observation' in v && typeof v.seq === 'number') return v.observation;
  }
  return value;
}

/** Output of a poll command: the whole stdout as JSON, else its last non-empty line. */
export function parseCommandOutput(stdout: string): unknown {
  const text = stripAnsi(stdout).replace(/^﻿/, '').trim();
  if (!text) throw new Error('the command printed nothing (expected one JSON observation)');
  try {
    return JSON.parse(text);
  } catch {
    const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    const last = lines[lines.length - 1] ?? '';
    try {
      return JSON.parse(last);
    } catch {
      throw new Error(`the output is not JSON: ${clip(last)}`);
    }
  }
}

export function resolveFeedPath(workspace: string, p: string): string {
  return path.isAbsolute(p) ? p : path.resolve(workspace, p);
}

abstract class FeedBase implements LiveFeed {
  protected stopped = false;
  private backoff = 0;
  private sleepTimer: NodeJS.Timeout | null = null;
  private wake: (() => void) | null = null;
  protected lastStatus: FeedStatus | null = null;
  private lastError: string | null = null;
  private running: Promise<void> | null = null;

  constructor(
    protected readonly opts: FeedOptions,
    protected readonly handlers: FeedHandlers,
  ) {}

  start(): void {
    if (this.running || this.stopped) return;
    this.running = this.run().catch((err) => {
      if (!this.stopped) this.setStatus('error', `Feed crashed: ${errorText(err)}`);
    });
  }

  async stop(): Promise<void> {
    this.stopped = true;
    if (this.sleepTimer) clearTimeout(this.sleepTimer);
    this.wake?.();
    await this.onStop();
    await this.running;
  }

  protected abstract run(): Promise<void>;

  protected async onStop(): Promise<void> {
    /* subclasses release resources */
  }

  protected get intervalMs(): number {
    return Math.max(10, this.opts.intervalSeconds * 1000);
  }

  /** Reports a status change (a repeated identical error is reported once). */
  protected setStatus(status: FeedStatus, error: string | null): void {
    if (this.stopped) return;
    if (status === this.lastStatus && (status !== 'error' || error === this.lastError)) return;
    this.lastStatus = status;
    this.lastError = error;
    this.handlers.status(status, error);
  }

  protected nextBackoff(): number {
    const min = this.opts.backoffMinMs ?? 2000;
    const max = this.opts.backoffMaxMs ?? 60_000;
    this.backoff = this.backoff ? Math.min(max, this.backoff * 2) : min;
    return this.backoff;
  }

  /** Delivers one observation (awaits the engine). */
  protected async emit(value: unknown): Promise<void> {
    if (this.stopped) return;
    this.backoff = 0;
    this.setStatus('running', null);
    await this.handlers.observation(value);
  }

  /** Cancellable sleep; resolves false when the feed was stopped. */
  protected sleep(ms: number): Promise<boolean> {
    if (this.stopped) return Promise.resolve(false);
    if (ms <= 0) return new Promise((resolve) => setImmediate(() => resolve(!this.stopped)));
    return new Promise((resolve) => {
      this.wake = () => {
        this.wake = null;
        if (this.sleepTimer) clearTimeout(this.sleepTimer);
        this.sleepTimer = null;
        resolve(false);
      };
      this.sleepTimer = setTimeout(() => {
        this.sleepTimer = null;
        this.wake = null;
        resolve(!this.stopped);
      }, ms);
    });
  }
}

// ───────────────────────────── streaming process ─────────────────────────────

type Launch = () => Promise<ChildProcess>;

class StreamProcessFeed extends FeedBase {
  private child: ChildProcess | null = null;
  private queue: string[] = [];
  private draining: Promise<void> | null = null;
  private dropped = 0;

  constructor(
    opts: FeedOptions,
    handlers: FeedHandlers,
    private readonly launch: Launch,
    private readonly what: string,
  ) {
    super(opts, handlers);
  }

  protected async run(): Promise<void> {
    while (!this.stopped) {
      this.setStatus('starting', null);
      let child: ChildProcess;
      try {
        child = await this.launch();
      } catch (err) {
        this.setStatus('error', `${this.what} could not start: ${errorText(err)}`);
        if (!(await this.sleep(this.nextBackoff()))) break;
        continue;
      }
      if (this.stopped) {
        if (child.pid) await killProcessTree(child.pid);
        break;
      }
      this.child = child;
      const stderr: string[] = [];
      const exit = await new Promise<{ code: number | null; error: string | null }>((resolve) => {
        const decoder = new TextDecoder('utf-8');
        const errDecoder = new TextDecoder('utf-8');
        let buffer = '';
        let errBuffer = '';
        child.stdout?.on('data', (d: Buffer) => {
          buffer += decoder.decode(d, { stream: true });
          let nl = buffer.indexOf('\n');
          while (nl >= 0) {
            this.enqueue(buffer.slice(0, nl));
            buffer = buffer.slice(nl + 1);
            nl = buffer.indexOf('\n');
          }
          if (buffer.length > MAX_POLL_OUTPUT) {
            this.enqueue(buffer);
            buffer = '';
          }
        });
        child.stderr?.on('data', (d: Buffer) => {
          errBuffer += errDecoder.decode(d, { stream: true });
          const lines = errBuffer.split(/\r?\n/);
          errBuffer = lines.pop() ?? '';
          for (const l of lines) {
            if (!l.trim()) continue;
            stderr.push(stripAnsi(l));
            if (stderr.length > 20) stderr.shift();
          }
        });
        child.on('error', (err) => resolve({ code: null, error: err.message }));
        child.on('close', (code) => {
          if (buffer.trim()) this.enqueue(buffer);
          if (errBuffer.trim()) stderr.push(stripAnsi(errBuffer));
          resolve({ code, error: null });
        });
      });
      this.child = null;
      await this.draining;
      if (this.stopped) break;
      const tail = stderr.slice(-6).join('\n').trim();
      const reason = exit.error ? `could not run (${exit.error})` : `exited with code ${exit.code ?? 'unknown'}`;
      this.setStatus('error', `${this.what} ${reason}${tail ? `: ${tail}` : ''} — restarting.`);
      if (!(await this.sleep(this.nextBackoff()))) break;
    }
  }

  private enqueue(rawLine: string): void {
    const line = rawLine.replace(/\r$/, '').trim();
    if (!line || this.stopped) return;
    this.queue.push(line);
    if (this.queue.length > MAX_QUEUED_LINES) {
      this.queue.shift();
      this.dropped++;
    }
    if (!this.draining) {
      this.draining = this.drain().finally(() => {
        this.draining = null;
      });
    }
  }

  private async drain(): Promise<void> {
    while (this.queue.length && !this.stopped) {
      const line = this.queue.shift()!;
      let value: unknown;
      try {
        value = JSON.parse(line);
      } catch {
        this.setStatus('error', `${this.what} printed a line that is not JSON: ${clip(stripAnsi(line))}`);
        continue;
      }
      if (this.dropped) {
        this.setStatus('error', `${this.dropped} observations were dropped because processing fell behind.`);
        this.dropped = 0;
      }
      await this.emit(value);
    }
  }

  protected async onStop(): Promise<void> {
    this.queue = [];
    const child = this.child;
    if (child?.pid) await killProcessTree(child.pid);
  }
}

function launchShellCommand(command: string, opts: FeedOptions): Launch {
  return async () => {
    const inv = buildShellInvocation(command, opts.shell);
    return spawn(inv.file, inv.args, {
      cwd: opts.workspace,
      env: { ...buildShellEnv(), LOCALCLAUDE_INTERVAL_SECONDS: String(opts.intervalSeconds), ...definedEnv(opts.env) },
      stdio: ['ignore', 'pipe', 'pipe'],
      windowsHide: true,
      windowsVerbatimArguments: inv.windowsVerbatimArguments ?? false,
      detached: process.platform !== 'win32',
    });
  };
}

function definedEnv(env: Record<string, string | undefined> | undefined): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(env ?? {})) if (v !== undefined) out[k] = v;
  return out;
}

/** The agent-built adapter for the run's runtime (falls back to the other runtime's file when only that exists). */
export function agentFeedFile(workspace: string, runtime: LiveRuntime): { file: string; runtime: LiveRuntime } | null {
  const own = liveLayout(workspace, runtime).feed;
  if (fs.existsSync(own)) return { file: own, runtime };
  const otherRuntime: LiveRuntime = runtime === 'node' ? 'python' : 'node';
  const other = liveLayout(workspace, otherRuntime).feed;
  if (fs.existsSync(other)) return { file: other, runtime: otherRuntime };
  return null;
}

function launchAgentFeed(opts: FeedOptions): Launch {
  return async () => {
    const found = agentFeedFile(opts.workspace, opts.runtime);
    if (!found) {
      throw new Error(`${liveLayout(opts.workspace, opts.runtime).feed} does not exist yet (the setup builder writes it).`);
    }
    const interpreter = await resolveInterpreter(found.runtime, opts.workspace);
    return spawn(interpreter.file, [...interpreter.args, found.file], {
      cwd: opts.workspace,
      env: harnessEnv(interpreter, {
        LOCALCLAUDE_INTERVAL_SECONDS: String(opts.intervalSeconds),
        LOCALCLAUDE_WORKSPACE: opts.workspace,
        ...opts.env,
      }),
      stdio: ['ignore', 'pipe', 'pipe'],
      windowsHide: true,
      detached: process.platform !== 'win32',
    });
  };
}

// ───────────────────────────── polling ─────────────────────────────

class PollCommandFeed extends FeedBase {
  private child: ChildProcess | null = null;

  constructor(
    opts: FeedOptions,
    handlers: FeedHandlers,
    private readonly command: string,
  ) {
    super(opts, handlers);
  }

  private runOnce(): Promise<{ code: number | null; stdout: string; stderr: string; timedOut: boolean }> {
    return new Promise((resolve, reject) => {
      const inv = buildShellInvocation(this.command, this.opts.shell);
      let child: ChildProcess;
      try {
        child = spawn(inv.file, inv.args, {
          cwd: this.opts.workspace,
          env: { ...buildShellEnv(), LOCALCLAUDE_INTERVAL_SECONDS: String(this.opts.intervalSeconds), ...definedEnv(this.opts.env) },
          stdio: ['ignore', 'pipe', 'pipe'],
          windowsHide: true,
          windowsVerbatimArguments: inv.windowsVerbatimArguments ?? false,
          detached: process.platform !== 'win32',
        });
      } catch (err) {
        reject(err);
        return;
      }
      this.child = child;
      let stdout = '';
      let stderr = '';
      let timedOut = false;
      const timer = setTimeout(() => {
        timedOut = true;
        if (child.pid) void killProcessTree(child.pid);
      }, Math.max(30_000, this.intervalMs * 3));
      child.stdout?.on('data', (d: Buffer) => {
        if (stdout.length < MAX_POLL_OUTPUT) stdout += d.toString('utf8');
      });
      child.stderr?.on('data', (d: Buffer) => {
        stderr = (stderr + d.toString('utf8')).slice(-8000);
      });
      child.on('error', (err) => {
        clearTimeout(timer);
        this.child = null;
        reject(err);
      });
      child.on('close', (code) => {
        clearTimeout(timer);
        this.child = null;
        resolve({ code, stdout, stderr, timedOut });
      });
    });
  }

  protected async run(): Promise<void> {
    this.setStatus('starting', null);
    while (!this.stopped) {
      const started = Date.now();
      try {
        const res = await this.runOnce();
        if (this.stopped) break;
        if (res.timedOut) throw new Error('the command did not finish in time');
        if (res.code !== 0) {
          const tail = clip(stripAnsi(res.stderr || res.stdout), 500);
          throw new Error(`the command exited with code ${res.code}${tail ? `: ${tail}` : ''}`);
        }
        await this.emit(parseCommandOutput(res.stdout));
        if (!(await this.sleep(this.intervalMs - (Date.now() - started)))) break;
      } catch (err) {
        if (this.stopped) break;
        this.setStatus('error', `Feed command failed: ${errorText(err)}`);
        if (!(await this.sleep(Math.max(this.intervalMs, this.nextBackoff())))) break;
      }
    }
  }

  protected async onStop(): Promise<void> {
    if (this.child?.pid) await killProcessTree(this.child.pid);
  }
}

class HttpFeed extends FeedBase {
  private controller: AbortController | null = null;

  constructor(
    opts: FeedOptions,
    handlers: FeedHandlers,
    private readonly source: Extract<LiveFeedSource, { kind: 'http' }>,
  ) {
    super(opts, handlers);
  }

  protected async run(): Promise<void> {
    this.setStatus('starting', null);
    while (!this.stopped) {
      const started = Date.now();
      try {
        this.controller = new AbortController();
        const timeout = setTimeout(() => this.controller?.abort(), this.opts.requestTimeoutMs ?? 30_000);
        let text: string;
        let status: number;
        try {
          const res = await fetch(this.source.url, {
            method: this.source.method,
            headers: { Accept: 'application/json', ...this.source.headers },
            body: this.source.method === 'POST' && this.source.body !== null ? this.source.body : undefined,
            signal: this.controller.signal,
          });
          status = res.status;
          text = await res.text();
        } finally {
          clearTimeout(timeout);
          this.controller = null;
        }
        if (this.stopped) break;
        if (status < 200 || status >= 300) throw new Error(`HTTP ${status}${text.trim() ? `: ${clip(text, 300)}` : ''}`);
        let body: unknown;
        try {
          body = JSON.parse(text);
        } catch {
          throw new Error(`the response is not JSON: ${clip(text, 200)}`);
        }
        const value = pickJsonPath(body, this.source.jsonPath);
        if (value === undefined) throw new Error(`"${this.source.jsonPath}" was not found in the response`);
        await this.emit(value);
        if (!(await this.sleep(this.intervalMs - (Date.now() - started)))) break;
      } catch (err) {
        if (this.stopped) break;
        const message = (err as Error)?.name === 'AbortError' ? 'the request timed out' : errorText(err);
        this.setStatus('error', `Request to ${this.source.url} failed: ${message}`);
        if (!(await this.sleep(Math.max(this.intervalMs, this.nextBackoff())))) break;
      }
    }
  }

  protected async onStop(): Promise<void> {
    this.controller?.abort();
  }
}

// ───────────────────────────── files ─────────────────────────────

/** First complete line of a file (BOM and CR stripped) and the byte offset right after its line break. */
async function readFirstLine(file: string): Promise<{ line: string; end: number } | null> {
  const handle = await fsp.open(file, 'r');
  try {
    const buf = Buffer.alloc(64 * 1024);
    const { bytesRead } = await handle.read(buf, 0, buf.length, 0);
    const nl = buf.subarray(0, bytesRead).indexOf(10);
    if (nl < 0) return null;
    const line = buf.toString('utf8', 0, nl).replace(/^﻿/, '').replace(/\r$/, '');
    return { line, end: nl + 1 };
  } finally {
    await handle.close();
  }
}

class FileTailFeed extends FeedBase {
  constructor(
    opts: FeedOptions,
    handlers: FeedHandlers,
    private readonly source: Extract<LiveFeedSource, { kind: 'file' }>,
  ) {
    super(opts, handlers);
  }

  protected async run(): Promise<void> {
    const file = resolveFeedPath(this.opts.workspace, this.source.path);
    let position: number | null = null;
    let header: string[] | null = null;
    let remainder = '';
    let decoder = new TextDecoder('utf-8');
    let missing = false;
    this.setStatus('starting', null);
    while (!this.stopped) {
      const pollMs = Math.max(50, Math.min(1000, this.intervalMs / 2));
      let size: number;
      try {
        size = (await fsp.stat(file)).size;
      } catch {
        missing = true;
        this.setStatus('error', `File not found: ${file}`);
        // a file that appears later is new data from its first row
        position = 0;
        header = null;
        remainder = '';
        decoder = new TextDecoder('utf-8');
        if (!(await this.sleep(Math.max(pollMs, 1000)))) break;
        continue;
      }
      if (position === null) position = this.opts.fileFromStart ? 0 : size;
      if (size < position) {
        // truncated or replaced — start over
        position = 0;
        header = null;
        remainder = '';
        decoder = new TextDecoder('utf-8');
      }
      if (this.source.format === 'csv' && header === null) {
        const first = await readFirstLine(file).catch(() => null);
        if (first) {
          header = parseCsvLine(first.line).map((h) => h.trim());
          if (position < first.end) {
            position = first.end;
            remainder = '';
            decoder = new TextDecoder('utf-8');
          }
        }
      }
      if (missing || this.lastStatus === 'starting') {
        missing = false;
        this.setStatus('running', null);
      }
      if (size > position) {
        const len = Math.min(size - position, 4 * 1024 * 1024);
        const buf = Buffer.alloc(len);
        const handle = await fsp.open(file, 'r');
        let bytesRead = 0;
        try {
          ({ bytesRead } = await handle.read(buf, 0, len, position));
        } finally {
          await handle.close();
        }
        position += bytesRead;
        const text = remainder + decoder.decode(buf.subarray(0, bytesRead), { stream: true });
        const lines = text.split('\n');
        remainder = lines.pop() ?? '';
        for (const raw of lines) {
          if (this.stopped) break;
          const line = raw.replace(/\r$/, '').replace(/^﻿/, '');
          if (!line.trim()) continue;
          if (this.source.format === 'csv') {
            if (!header) {
              header = parseCsvLine(line).map((h) => h.trim());
              continue;
            }
            await this.emit(csvRow(header, line));
          } else {
            let value: unknown;
            try {
              value = JSON.parse(line);
            } catch {
              this.setStatus('error', `A line of ${path.basename(file)} is not JSON: ${clip(line)}`);
              continue;
            }
            await this.emit(unwrapRecorded(value));
          }
        }
        if (size > position) continue; // more to read right away
      }
      if (!(await this.sleep(pollMs))) break;
    }
  }
}

class ReplayFeed extends FeedBase {
  constructor(
    opts: FeedOptions,
    handlers: FeedHandlers,
    private readonly source: Extract<LiveFeedSource, { kind: 'replay' }>,
  ) {
    super(opts, handlers);
  }

  protected async run(): Promise<void> {
    const file = resolveFeedPath(this.opts.workspace, this.source.path);
    this.setStatus('starting', null);
    let rows: unknown[];
    try {
      rows = await readRecordedRows(file, this.source.format);
    } catch (err) {
      this.setStatus('error', `Could not read ${file}: ${errorText(err)}`);
      return;
    }
    if (!rows.length) {
      this.setStatus('error', `${file} has no rows to replay.`);
      return;
    }
    const speed = this.opts.replaySpeed ?? this.source.speed;
    const stepMs = speed > 0 ? 1000 / speed : 0;
    const started = Date.now();
    for (let i = 0; i < rows.length && !this.stopped; i++) {
      await this.emit(rows[i]);
      if (stepMs > 0) {
        if (!(await this.sleep(started + (i + 1) * stepMs - Date.now()))) break;
      } else if (i % 100 === 99 && !(await this.sleep(0))) break;
    }
    if (!this.stopped) {
      this.handlers.ended?.(`Replay finished — ${rows.length} observations.`);
      this.setStatus('idle', null);
    }
  }
}

/** All rows of a recorded JSONL / CSV file (observations.jsonl rows are unwrapped). */
export async function readRecordedRows(file: string, format: 'jsonl' | 'csv'): Promise<unknown[]> {
  const text = (await fsp.readFile(file, 'utf8')).replace(/^﻿/, '');
  const lines = text.split(/\r?\n/);
  if (format === 'csv') {
    const header = lines.length ? parseCsvLine(lines[0]).map((h) => h.trim()) : [];
    return lines.slice(1).filter((l) => l.trim()).map((l) => csvRow(header, l));
  }
  const rows: unknown[] = [];
  for (const line of lines) {
    const t = line.trim();
    if (!t) continue;
    try {
      rows.push(unwrapRecorded(JSON.parse(t)));
    } catch {
      /* skip unparseable lines */
    }
  }
  return rows;
}

export function createFeed(source: LiveFeedSource, opts: FeedOptions, handlers: FeedHandlers): LiveFeed {
  switch (source.kind) {
    case 'stream_command':
      return new StreamProcessFeed(opts, handlers, launchShellCommand(source.command, opts), 'The feed program');
    case 'agent_built':
      return new StreamProcessFeed(opts, handlers, launchAgentFeed(opts), 'The feed adapter');
    case 'poll_command':
      return new PollCommandFeed(opts, handlers, source.command);
    case 'http':
      return new HttpFeed(opts, handlers, source);
    case 'file':
      return new FileTailFeed(opts, handlers, source);
    case 'replay':
      return new ReplayFeed(opts, handlers, source);
  }
}

// ───────────────────────────── sampling / test feed ─────────────────────────────

/** Runs a source until `max` observations arrived, it ended, or `timeoutMs` passed. */
export async function collectObservations(
  source: LiveFeedSource,
  opts: FeedOptions,
  max: number,
  timeoutMs: number,
): Promise<{ observations: unknown[]; error: string | null; elapsedMs: number }> {
  const started = Date.now();
  const observations: unknown[] = [];
  let lastError: string | null = null;
  let finish!: () => void;
  const done = new Promise<void>((resolve) => {
    finish = resolve;
  });
  const feed = createFeed(source, opts, {
    observation(value) {
      if (observations.length < max) observations.push(value);
      if (observations.length >= max) finish();
    },
    status(status, error) {
      if (status === 'error' && error) lastError = error;
    },
    ended() {
      finish();
    },
  });
  const timer = setTimeout(finish, timeoutMs);
  timer.unref?.();
  feed.start();
  await done;
  clearTimeout(timer);
  await feed.stop();
  return { observations, error: observations.length ? null : lastError, elapsedMs: Date.now() - started };
}

export const TEST_FEED_TIMEOUT_MS = 20_000;
export const TEST_FEED_MAX_OBSERVATIONS = 3;

/** POST /api/reinforce/live/test-feed — runs a source briefly (≤ 20 s, ≤ 3 observations). HttpError 400 on bad input. */
export async function testFeed(
  req: unknown,
  opts: { shell: GlobalSettings['shell']; runtime?: LiveRuntime; timeoutMs?: number; intervalSeconds?: number },
): Promise<LiveFeedTestResult> {
  if (!req || typeof req !== 'object' || Array.isArray(req)) throw new HttpError(400, 'Request body must be a JSON object.');
  const body = req as Record<string, unknown>;
  const feed = normalizeFeedSource(body.feed);
  const workspace = resolveWorkspaceDir(body.workspace);
  const started = Date.now();
  let runtime: LiveRuntime = opts.runtime ?? (body.runtime === 'node' ? 'node' : 'python');
  if (feed.kind === 'agent_built') {
    const found = agentFeedFile(workspace, runtime);
    if (!found) {
      return {
        ok: false,
        observations: [],
        error: 'The agent writes this feed adapter (.localclaude/live/feed.py or feed.mjs) during the run setup — it can be tested once it exists.',
        elapsedMs: Date.now() - started,
      };
    }
    runtime = found.runtime;
  }
  const result = await collectObservations(
    feed,
    {
      workspace,
      intervalSeconds: Math.min(opts.intervalSeconds ?? 2, 2),
      runtime,
      shell: opts.shell,
      fileFromStart: true,
      replaySpeed: 0,
      backoffMinMs: 1000,
      backoffMaxMs: 4000,
      requestTimeoutMs: 15_000,
    },
    TEST_FEED_MAX_OBSERVATIONS,
    opts.timeoutMs ?? TEST_FEED_TIMEOUT_MS,
  );
  return {
    ok: result.observations.length > 0,
    observations: result.observations.map((o) => previewJson(o)),
    error: result.observations.length
      ? null
      : (result.error ?? `No observation arrived within ${Math.round((opts.timeoutMs ?? TEST_FEED_TIMEOUT_MS) / 1000)} s.`),
    elapsedMs: Date.now() - started,
  };
}
