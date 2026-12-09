import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { killProcessTree, stripAnsi } from '../tools/shell';

/**
 * Running Python (SPEC-PHASE3.md §5.2 "python.ts"): spawns the training venv's interpreter with PYTHONUNBUFFERED,
 * HF_HOME and HF_TOKEN, parses the JSON-line protocol of python/localclaude_train/*.py
 * (`{"type":"metric"|"phase"|"log"|"progress"|"result"|"error", ...}`) and kills the whole process tree on abort.
 */

// ───────────────────────────── protocol ─────────────────────────────

export interface PyMetricEvent {
  type: 'metric';
  step: number;
  max_steps?: number;
  epoch?: number;
  loss: number | null;
  eval_loss: number | null;
  learning_rate: number | null;
  grad_norm?: number | null;
  elapsed?: number;
  extra?: Record<string, number | null>;
}
export interface PyProgressEvent {
  type: 'progress';
  step: number;
  max_steps: number;
  epoch?: number;
  /** 'steps' (default) or 'bytes' (downloads) */
  unit?: string;
}
export interface PyPhaseEvent {
  type: 'phase';
  phase: string;
  detail: string | null;
}
export interface PyLogEvent {
  type: 'log';
  level?: string;
  message: string;
  [key: string]: unknown;
}
export interface PyResultEvent {
  type: 'result';
  [key: string]: unknown;
}
export interface PyErrorEvent {
  type: 'error';
  message: string;
  kind?: string;
  hint?: string | null;
  traceback?: string;
}
export type PyEvent = PyMetricEvent | PyProgressEvent | PyPhaseEvent | PyLogEvent | PyResultEvent | PyErrorEvent;

const EVENT_TYPES = new Set(['metric', 'progress', 'phase', 'log', 'result', 'error']);

function numOrNull(v: unknown): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

/** Parses one stdout line; null when it isn't a protocol line (plain library output). */
export function parsePyLine(line: string): PyEvent | null {
  const text = line.trim();
  if (!text.startsWith('{') || !text.endsWith('}')) return null;
  let obj: unknown;
  try {
    obj = JSON.parse(text);
  } catch {
    return null;
  }
  if (!obj || typeof obj !== 'object' || Array.isArray(obj)) return null;
  const rec = obj as Record<string, unknown>;
  if (typeof rec.type !== 'string' || !EVENT_TYPES.has(rec.type)) return null;
  switch (rec.type) {
    case 'metric':
      return {
        ...(rec as object),
        type: 'metric',
        step: numOrNull(rec.step) ?? 0,
        loss: numOrNull(rec.loss),
        eval_loss: numOrNull(rec.eval_loss),
        learning_rate: numOrNull(rec.learning_rate),
      } as PyMetricEvent;
    case 'progress':
      return {
        type: 'progress',
        step: numOrNull(rec.step) ?? 0,
        max_steps: numOrNull(rec.max_steps) ?? 0,
        epoch: numOrNull(rec.epoch) ?? 0,
        ...(typeof rec.unit === 'string' ? { unit: rec.unit } : {}),
      };
    case 'phase':
      return { type: 'phase', phase: String(rec.phase ?? ''), detail: typeof rec.detail === 'string' ? rec.detail : null };
    case 'log':
      return { ...(rec as object), type: 'log', message: String(rec.message ?? '') } as PyLogEvent;
    case 'error':
      return {
        type: 'error',
        message: String(rec.message ?? 'Unknown error'),
        kind: typeof rec.kind === 'string' ? rec.kind : undefined,
        hint: typeof rec.hint === 'string' ? rec.hint : null,
        traceback: typeof rec.traceback === 'string' ? rec.traceback : undefined,
      };
    default:
      return rec as PyResultEvent;
  }
}

/** Streaming line splitter for process output: handles chunks split mid-line, CRLF and `\r` progress redraws. */
export class LineSplitter {
  private buffer = '';
  private readonly decoder = new TextDecoder('utf-8');

  constructor(private readonly onLine: (line: string) => void) {}

  push(chunk: Buffer | string): void {
    this.buffer += typeof chunk === 'string' ? chunk : this.decoder.decode(chunk, { stream: true });
    let idx: number;
    while ((idx = this.buffer.search(/[\r\n]/)) >= 0) {
      const line = this.buffer.slice(0, idx);
      const sep = this.buffer[idx];
      this.buffer = this.buffer.slice(idx + (sep === '\r' && this.buffer[idx + 1] === '\n' ? 2 : 1));
      if (line.trim()) this.onLine(line);
    }
    // Guard against a runaway line without newlines (e.g. a huge progress bar).
    if (this.buffer.length > 1024 * 1024) {
      const line = this.buffer;
      this.buffer = '';
      this.onLine(line);
    }
  }

  flush(): void {
    this.buffer += this.decoder.decode();
    const rest = this.buffer;
    this.buffer = '';
    if (rest.trim()) this.onLine(rest);
  }
}

// ───────────────────────────── generic process runner ─────────────────────────────

export interface ProcessRunOptions {
  cwd?: string;
  env?: NodeJS.ProcessEnv;
  signal?: AbortSignal;
  /** kill the tree after this long (0 = no limit) */
  timeoutMs?: number;
  /** each stdout line */
  onStdout?(line: string): void;
  /** each stderr line */
  onStderr?(line: string): void;
}

export interface ProcessRunResult {
  exitCode: number | null;
  aborted: boolean;
  timedOut: boolean;
  /** spawn error (e.g. executable not found) */
  spawnError: string | null;
  /** last ~60 output lines (both streams, ANSI stripped) */
  tail: string[];
}

/** Spawns a process (no shell), streams its lines, kills the whole tree on abort/timeout. Never rejects. */
export function runProcess(file: string, args: string[], opts: ProcessRunOptions = {}): Promise<ProcessRunResult> {
  return new Promise((resolve) => {
    const tail: string[] = [];
    const remember = (line: string) => {
      tail.push(line);
      if (tail.length > 60) tail.shift();
    };
    if (opts.signal?.aborted) {
      resolve({ exitCode: null, aborted: true, timedOut: false, spawnError: null, tail });
      return;
    }
    let child: ReturnType<typeof spawn>;
    try {
      child = spawn(file, args, {
        cwd: opts.cwd,
        env: opts.env ?? process.env,
        stdio: ['ignore', 'pipe', 'pipe'],
        windowsHide: true,
        detached: process.platform !== 'win32',
      });
    } catch (err) {
      resolve({ exitCode: null, aborted: false, timedOut: false, spawnError: (err as Error).message, tail });
      return;
    }
    let aborted = false;
    let timedOut = false;
    let spawnError: string | null = null;
    let settled = false;
    const kill = () => {
      if (child.pid) void killProcessTree(child.pid);
      else child.kill();
    };
    const onAbort = () => {
      aborted = true;
      kill();
    };
    opts.signal?.addEventListener('abort', onAbort, { once: true });
    const timer =
      opts.timeoutMs && opts.timeoutMs > 0
        ? setTimeout(() => {
            timedOut = true;
            kill();
          }, opts.timeoutMs)
        : null;
    timer?.unref?.();

    const out = new LineSplitter((line) => {
      remember(stripAnsi(line));
      opts.onStdout?.(line);
    });
    const err = new LineSplitter((line) => {
      const clean = stripAnsi(line);
      remember(clean);
      opts.onStderr?.(clean);
    });
    child.stdout?.on('data', (d: Buffer) => out.push(d));
    child.stderr?.on('data', (d: Buffer) => err.push(d));
    const finish = (code: number | null) => {
      if (settled) return;
      settled = true;
      out.flush();
      err.flush();
      if (timer) clearTimeout(timer);
      opts.signal?.removeEventListener('abort', onAbort);
      resolve({ exitCode: code, aborted, timedOut, spawnError, tail });
    };
    child.on('error', (e) => {
      spawnError = e.message;
      finish(null);
    });
    child.on('close', (code) => finish(code));
  });
}

// ───────────────────────────── python ─────────────────────────────

export interface PythonRunRequest {
  /** module inside localclaude_train, e.g. 'sft' → `python -m localclaude_train.sft` */
  module?: string;
  /** or an arbitrary script path (e.g. llama.cpp's convert_hf_to_gguf.py) */
  script?: string;
  args: string[];
  cwd?: string;
  signal?: AbortSignal;
  timeoutMs?: number;
  /** protocol events (module scripts) */
  onEvent?(event: PyEvent): void;
  /** every non-protocol output line (stdout + stderr), ANSI stripped */
  onLog?(line: string): void;
}

export interface PythonRunResult {
  exitCode: number | null;
  /** the `result` event, when one was emitted */
  result: Record<string, unknown> | null;
  /** the `error` event, or a synthesized error for crashes without one */
  error: { message: string; kind: string | null; hint: string | null } | null;
  aborted: boolean;
  /** last output lines, for error messages */
  tail: string[];
}

export type PythonRunner = (req: PythonRunRequest) => Promise<PythonRunResult>;

/** Lines Python libraries print that aren't worth showing in the job log. */
const NOISE = [/huggingface_hub.*symlinks/i, /To support symlinks on Windows/i, /warnings\.warn\(/, /^\s*$/];

export interface PythonRunnerOptions {
  /** absolute interpreter path (the venv python) */
  python(): string;
  /** folder containing localclaude_train/ */
  pythonDir: string;
  /** complete environment for the child (see buildPythonEnv: PYTHONPATH, HF_HOME, HF_TOKEN, no foreign venv) */
  env(): NodeJS.ProcessEnv;
}

export function buildPythonEnv(opts: { pythonDir: string; hfHome: string; hfToken: string | null; extra?: Record<string, string> }): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = { ...process.env };
  // Never inherit a foreign virtualenv / PYTHONHOME: it would break the venv interpreter.
  delete env.PYTHONHOME;
  delete env.VIRTUAL_ENV;
  const existing = env.PYTHONPATH;
  env.PYTHONPATH = existing ? `${opts.pythonDir}${path.delimiter}${existing}` : opts.pythonDir;
  env.PYTHONUNBUFFERED = '1';
  env.PYTHONIOENCODING = 'utf-8';
  env.PYTHONUTF8 = '1';
  // Long runs on the 20 GB AMD card fragment GPU memory and die with "HIP out of memory" while memory is still free.
  env.PYTORCH_CUDA_ALLOC_CONF = env.PYTORCH_CUDA_ALLOC_CONF ?? 'expandable_segments:True';
  env.HF_HOME = opts.hfHome;
  env.HF_HUB_DISABLE_SYMLINKS_WARNING = '1';
  env.HF_HUB_DISABLE_TELEMETRY = '1';
  env.HF_HUB_DISABLE_PROGRESS_BARS = '1';
  env.HF_DATASETS_DISABLE_PROGRESS_BARS = '1';
  env.TRANSFORMERS_NO_ADVISORY_WARNINGS = '1';
  env.TOKENIZERS_PARALLELISM = 'false';
  env.TQDM_DISABLE = '1';
  if (opts.hfToken) env.HF_TOKEN = opts.hfToken;
  else delete env.HF_TOKEN;
  Object.assign(env, opts.extra ?? {});
  return env;
}

export function createPythonRunner(options: PythonRunnerOptions): PythonRunner {
  return async (req) => {
    const python = options.python();
    const args = req.module ? ['-u', '-m', `localclaude_train.${req.module}`, ...req.args] : ['-u', req.script ?? '', ...req.args];
    let result: Record<string, unknown> | null = null;
    let error: PythonRunResult['error'] = null;
    const handleLine = (line: string) => {
      const event = req.module ? parsePyLine(line) : null;
      if (event) {
        if (event.type === 'result') result = event as Record<string, unknown>;
        if (event.type === 'error') error = { message: event.message, kind: event.kind ?? null, hint: event.hint ?? null };
        req.onEvent?.(event);
        return;
      }
      const clean = stripAnsi(line);
      if (NOISE.some((re) => re.test(clean))) return;
      req.onLog?.(clean);
    };
    const run = await runProcess(python, args, {
      cwd: req.cwd,
      env: options.env(),
      signal: req.signal,
      timeoutMs: req.timeoutMs,
      onStdout: handleLine,
      onStderr: (line) => {
        if (NOISE.some((re) => re.test(line))) return;
        req.onLog?.(line);
      },
    });
    if (run.spawnError && !error) {
      error = { message: `Could not start Python (${python}): ${run.spawnError}`, kind: 'spawn', hint: 'Set up the training environment first.' };
    } else if (!run.aborted && run.exitCode !== 0 && !error) {
      const last = run.tail.filter((l) => l.trim()).slice(-8).join('\n');
      error = {
        message: run.timedOut ? 'The Python process timed out and was stopped.' : `Python exited with code ${run.exitCode}${last ? `:\n${last}` : ''}`,
        kind: run.timedOut ? 'timeout' : null,
        hint: null,
      };
    }
    return { exitCode: run.exitCode, result, error, aborted: run.aborted, tail: run.tail };
  };
}

/** "message — hint" for errors from a python run. */
export function describePythonError(res: PythonRunResult, what: string): string {
  if (res.aborted) return `${what} was stopped.`;
  const e = res.error;
  if (!e) return `${what} failed (exit code ${res.exitCode}).`;
  return e.hint ? `${what} failed: ${e.message}\n${e.hint}` : `${what} failed: ${e.message}`;
}

// ───────────────────────────── locating things ─────────────────────────────

/**
 * Finds the repository's `python/` folder by walking up from this module (source or bundle) and then from the cwd,
 * until `python/localclaude_train` exists.
 */
export function resolvePythonDir(startDirs?: string[]): string | null {
  const starts: string[] = [];
  if (startDirs) starts.push(...startDirs);
  else {
    try {
      starts.push(path.dirname(fileURLToPath(import.meta.url)));
    } catch {
      /* non-file module URL */
    }
    starts.push(process.cwd());
  }
  for (const start of starts) {
    let dir = path.resolve(start);
    for (;;) {
      const candidate = path.join(dir, 'python');
      if (fs.existsSync(path.join(candidate, 'localclaude_train', '__init__.py'))) return candidate;
      const parent = path.dirname(dir);
      if (parent === dir) break;
      dir = parent;
    }
  }
  return null;
}

/** venv interpreter path for a venv folder. */
export function venvPython(venvDir: string, platform: NodeJS.Platform = process.platform): string {
  return platform === 'win32' ? path.join(venvDir, 'Scripts', 'python.exe') : path.join(venvDir, 'bin', 'python');
}

/** Quick synchronous `<exe> <args>` returning trimmed stdout+stderr, or null when it can't run. */
export function probeCommand(file: string, args: string[], timeoutMs = 10000): { code: number | null; output: string } | null {
  try {
    const res = spawnSync(file, args, { encoding: 'utf8', timeout: timeoutMs, windowsHide: true });
    if (res.error) return null;
    return { code: res.status, output: `${res.stdout ?? ''}${res.stderr ?? ''}`.trim() };
  } catch {
    return null;
  }
}
