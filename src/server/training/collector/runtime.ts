import { createHash } from 'node:crypto';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import { runProcess, type ProcessRunResult } from '../python';
import type { CommandSpec } from './types';

/**
 * Running a collector program (SPEC-PHASE3.md §10.2 step 3): interpreter resolution (Python via `<folder>/.venv`
 * created with uv when requirements.txt lists packages, else a system Python ≥ 3.10; Node via this process's Node),
 * the JSON-line progress protocol and process execution (whole tree killed on stop / timeout).
 */

export const USER_AGENT = 'SomnusAIDevTool-Collector/1.0';
const MIN_PYTHON: [number, number] = [3, 10];

// ───────────────────────────── protocol ─────────────────────────────

export type CollectorEvent =
  | { type: 'progress'; items: number; source: string | null }
  | { type: 'log'; message: string }
  | { type: 'error'; message: string; source: string | null };

/** One stdout line of a collector → event, or null for anything else. */
export function parseCollectorLine(line: string): CollectorEvent | null {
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
  const source = typeof rec.source === 'string' && rec.source ? rec.source : null;
  switch (rec.type) {
    case 'progress': {
      const items = typeof rec.items === 'number' && Number.isFinite(rec.items) ? Math.max(0, Math.floor(rec.items)) : null;
      return items === null ? null : { type: 'progress', items, source };
    }
    case 'log':
      return { type: 'log', message: String(rec.message ?? rec.text ?? '') };
    case 'error':
      return { type: 'error', message: String(rec.message ?? 'Unknown error'), source };
    default:
      return null;
  }
}

// ───────────────────────────── interpreters ─────────────────────────────

export function venvPythonPath(venvDir: string, platform: NodeJS.Platform = process.platform): string {
  return platform === 'win32' ? path.join(venvDir, 'Scripts', 'python.exe') : path.join(venvDir, 'bin', 'python');
}

/** Relative venv interpreter as written in prompts (".venv\Scripts\python.exe"). */
export function relativeVenvPython(platform: NodeJS.Platform = process.platform): string {
  return platform === 'win32' ? '.venv\\Scripts\\python.exe' : '.venv/bin/python';
}

async function captureOutput(file: string, args: string[], timeoutMs: number): Promise<{ code: number | null; lines: string[] }> {
  const lines: string[] = [];
  const res = await runProcess(file, args, {
    timeoutMs,
    onStdout: (l) => lines.push(l.trim()),
    onStderr: (l) => lines.push(l.trim()),
  });
  return { code: res.spawnError ? null : res.exitCode, lines };
}

function versionAtLeast(version: string, min: [number, number]): boolean {
  const [major, minor] = version.split('.').map(Number);
  return major > min[0] || (major === min[0] && minor >= min[1]);
}

let pythonProbe: Promise<CommandSpec | null> | null = null;

async function probePython(): Promise<CommandSpec | null> {
  const candidates: [string, string[]][] =
    process.platform === 'win32' ? [['py', ['-3']], ['python', []], ['python3', []]] : [['python3', []], ['python', []]];
  for (const [file, args] of candidates) {
    const res = await captureOutput(file, [...args, '-c', 'import sys;print(sys.executable);print("%d.%d.%d" % sys.version_info[:3])'], 15_000);
    if (res.code !== 0) continue;
    const [exe, version] = res.lines.filter(Boolean);
    if (!exe || !version || /windowsapps/i.test(exe) || !/^\d+\.\d+\.\d+$/.test(version)) continue;
    if (!versionAtLeast(version, MIN_PYTHON)) continue;
    return { file, args, env: {}, description: `Python ${version}` };
  }
  return null;
}

/** A system Python ≥ 3.10 (cached once found; searched again after a miss). */
export async function findSystemPython(): Promise<CommandSpec | null> {
  pythonProbe ??= probePython();
  const found = await pythonProbe;
  if (!found) pythonProbe = null;
  return found;
}

/** Node for collector.mjs: this process's Node (Electron runs as Node via ELECTRON_RUN_AS_NODE). */
export function systemNode(): CommandSpec {
  const env: Record<string, string> = {};
  if (process.versions.electron) env.ELECTRON_RUN_AS_NODE = '1';
  return { file: process.execPath, args: [], env, description: `Node ${process.versions.node}` };
}

/** `uv` on PATH, else `<python> -m uv`; null when neither works. */
export async function findUv(python: CommandSpec | null): Promise<CommandSpec | null> {
  const onPath = await captureOutput('uv', ['--version'], 20_000);
  if (onPath.code === 0) return { file: 'uv', args: [], env: {}, description: onPath.lines[0] || 'uv' };
  if (python) {
    const viaModule = await captureOutput(python.file, [...python.args, '-m', 'uv', '--version'], 20_000);
    if (viaModule.code === 0) return { file: python.file, args: [...python.args, '-m', 'uv'], env: {}, description: viaModule.lines[0] || 'uv' };
  }
  return null;
}

/** Package lines of a requirements.txt (comments, blank lines and pip options removed). */
export function requirementsPackages(text: string): string[] {
  return text
    .replace(/^﻿/, '')
    .split(/\r?\n/)
    .map((l) => l.replace(/\s+#.*$/, '').trim())
    .filter((l) => l && !l.startsWith('#') && !l.startsWith('-'));
}

export function readRequirements(folder: string): string[] {
  try {
    return requirementsPackages(fs.readFileSync(path.join(folder, 'requirements.txt'), 'utf8'));
  } catch {
    return [];
  }
}

/** Environment for collector processes and installs (foreign virtualenvs and tokens removed). */
export function collectorEnv(command: CommandSpec, extra: Record<string, string> = {}): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = { ...process.env };
  for (const key of ['VIRTUAL_ENV', 'PYTHONHOME', 'PYTHONPATH', 'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'NODE_OPTIONS']) delete env[key];
  Object.assign(env, {
    PYTHONUNBUFFERED: '1',
    PYTHONIOENCODING: 'utf-8',
    PYTHONUTF8: '1',
    PYTHONDONTWRITEBYTECODE: '1',
    NO_COLOR: '1',
    FORCE_COLOR: '0',
    SOMNUS_COLLECTOR_USER_AGENT: USER_AGENT,
    ...command.env,
    ...extra,
  });
  return env;
}

export class CollectorRuntimeError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'CollectorRuntimeError';
  }
}

export interface PrepareOptions {
  folder: string;
  runtime: 'python' | 'node';
  signal: AbortSignal;
  installTimeoutMs: number;
  python(): Promise<CommandSpec | null>;
  node(): CommandSpec;
  uv(python: CommandSpec | null): Promise<CommandSpec | null>;
  onStep(detail: string): void;
  onLog(line: string): void;
}

const MARKER = '.somnus-requirements';

async function runStep(file: string, args: string[], what: string, opts: PrepareOptions): Promise<void> {
  opts.onLog(`$ ${[file, ...args].join(' ')}`);
  const res = await runProcess(file, args, {
    cwd: opts.folder,
    env: collectorEnv({ file, args, env: {}, description: '' }),
    signal: opts.signal,
    timeoutMs: opts.installTimeoutMs,
    onStdout: opts.onLog,
    onStderr: opts.onLog,
  });
  if (res.aborted) throw new CollectorRuntimeError(`${what} was stopped.`);
  if (res.spawnError) throw new CollectorRuntimeError(`${what} failed: ${res.spawnError}`);
  if (res.timedOut) throw new CollectorRuntimeError(`${what} took too long and was stopped.`);
  if (res.exitCode !== 0) {
    const last = res.tail.filter((l) => l.trim()).slice(-6).join('\n');
    throw new CollectorRuntimeError(`${what} failed (exit code ${res.exitCode})${last ? `:\n${last}` : '.'}`);
  }
}

/**
 * The interpreter for a collector. Python: requirements.txt with packages → `<folder>/.venv` (created with uv, or
 * `python -m venv` when uv is missing) with the requirements installed whenever they change; an existing `.venv` is
 * used as is; otherwise the system Python.
 */
export async function prepareInterpreter(opts: PrepareOptions): Promise<CommandSpec> {
  if (opts.runtime === 'node') return opts.node();
  const venvDir = path.join(opts.folder, '.venv');
  const venvPy = venvPythonPath(venvDir);
  const packages = readRequirements(opts.folder);
  if (packages.length === 0) {
    if (fs.existsSync(venvPy)) return { file: venvPy, args: [], env: {}, description: 'Python (.venv)' };
    const python = await opts.python();
    if (!python) {
      throw new CollectorRuntimeError('Python 3.10 or newer was not found. Install Python (https://www.python.org/downloads/) or use the Node runtime.');
    }
    return python;
  }
  const hash = createHash('sha1').update(packages.join('\n')).digest('hex');
  const markerFile = path.join(venvDir, MARKER);
  let marker: string | null = null;
  try {
    marker = (await fsp.readFile(markerFile, 'utf8')).trim();
  } catch {
    marker = null;
  }
  if (fs.existsSync(venvPy) && marker === hash) return { file: venvPy, args: [], env: {}, description: 'Python (.venv)' };

  const python = await opts.python();
  const uv = await opts.uv(python);
  if (!fs.existsSync(venvPy)) {
    opts.onStep('Creating the Python environment (.venv)');
    if (uv) await runStep(uv.file, [...uv.args, 'venv', venvDir, ...(python ? [] : ['--python', '3.12'])], 'Creating .venv with uv', opts);
    else if (python) await runStep(python.file, [...python.args, '-m', 'venv', venvDir], 'Creating .venv', opts);
    else throw new CollectorRuntimeError('Python 3.10 or newer (or uv) was not found, so the collector environment cannot be created.');
    if (!fs.existsSync(venvPy)) throw new CollectorRuntimeError(`The virtual environment was created but ${venvPy} is missing.`);
  }
  opts.onStep(`Installing requirements (${packages.length} package${packages.length === 1 ? '' : 's'})`);
  const reqFile = path.join(opts.folder, 'requirements.txt');
  if (uv) await runStep(uv.file, [...uv.args, 'pip', 'install', '--python', venvPy, '-r', reqFile], 'Installing requirements with uv', opts);
  else await runStep(venvPy, ['-m', 'pip', 'install', '--disable-pip-version-check', '-r', reqFile], 'Installing requirements with pip', opts);
  await fsp.writeFile(markerFile, `${hash}\n`, 'utf8');
  return { file: venvPy, args: [], env: {}, description: 'Python (.venv)' };
}

export interface RunCollectorOptions {
  command: CommandSpec;
  folder: string;
  entrypoint: string;
  args: string[];
  signal: AbortSignal;
  timeoutMs: number;
  onEvent(event: CollectorEvent): void;
  /** every output line that isn't a protocol event (stdout + stderr) */
  onLine(line: string): void;
}

export function runCollector(opts: RunCollectorOptions): Promise<ProcessRunResult> {
  return runProcess(opts.command.file, [...opts.command.args, opts.entrypoint, ...opts.args], {
    cwd: opts.folder,
    env: collectorEnv(opts.command),
    signal: opts.signal,
    timeoutMs: opts.timeoutMs,
    onStdout: (line) => {
      const event = parseCollectorLine(line);
      if (event) opts.onEvent(event);
      else opts.onLine(line);
    },
    onStderr: (line) => opts.onLine(line),
  });
}

// ───────────────────────────── command lines for prompts ─────────────────────────────

function quoteArg(arg: string, shell: 'powershell' | 'cmd' | 'bash'): string {
  if (/^[A-Za-z0-9_\-./:\\=,]+$/.test(arg)) return arg;
  if (shell === 'powershell') return `'${arg.replace(/'/g, "''")}'`;
  if (shell === 'bash') return `'${arg.replace(/'/g, `'\\''`)}'`;
  return `"${arg.replace(/"/g, '""')}"`;
}

/** A copy-pasteable command line in the user's shell. */
export function renderCommandLine(command: Pick<CommandSpec, 'file' | 'args' | 'env'>, args: readonly string[], shell: 'powershell' | 'cmd' | 'bash'): string {
  const exe = quoteArg(command.file, shell);
  const line = [exe, ...command.args.map((a) => quoteArg(a, shell)), ...args.map((a) => quoteArg(a, shell))].join(' ');
  const env = Object.entries(command.env);
  if (shell === 'powershell') return `${env.map(([k, v]) => `$env:${k}='${v}'; `).join('')}${exe.startsWith("'") ? '& ' : ''}${line}`;
  if (shell === 'bash') return `${env.map(([k, v]) => `${k}=${v} `).join('')}${line}`;
  return `${env.map(([k, v]) => `set ${k}=${v}&& `).join('')}${line}`;
}
