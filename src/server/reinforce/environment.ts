import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import type { GlobalSettings, ProcessInfo } from '../../shared/protocol';
import type { EnvironmentProcessSpec, EnvironmentProcessState, ReinforceRun } from '../../shared/reinforce';
import { checkCommandSafety, getProtectedPids } from '../tools/commandGuard';
import { isInside } from '../tools/paths';
import { Git } from './git';
import { defaultGuardShell, normalizeEnvironment } from './validate';

/**
 * Managed environment processes of a Reinforce run (SPEC-PHASE3.md §11.2): long-lived programs the run needs (e.g. the
 * environment server started with `npm start`). They are started through the shared processManager under the run's
 * operator session (so their consoles are visible like any background process), supervised while the run is active
 * (restart with back-off on exit) and stopped by PID tree only — never by image name.
 *
 * §14.2 rebuild awareness: every owned process remembers when it started and which folder its code lives in;
 * {@link EnvironmentManager.codeChangedSince} lists the files changed under that folder since then (git diff + new
 * files when the workspace is a repository, else an mtime walk) and {@link EnvironmentManager.rebuildIfChanged} runs
 * the declared `buildCommand` and restarts the process for them — external processes only get a note, `hotReload`
 * processes are left alone. Builders declare build steps in `.localclaude/environment.json`
 * ({@link mergeEnvironmentFile}).
 */

export type EnvironmentEventKind = 'started' | 'ready' | 'crashed' | 'restarted' | 'failed' | 'stopped' | 'external' | 'rebuilt' | 'build_failed';

export interface EnvironmentEvent {
  processId: string;
  kind: EnvironmentEventKind;
  text: string;
}

/** Files changed under a process's code root since it started (§14.2). */
export interface CodeChangeReport {
  /** code-root-relative, forward slashes, at most {@link CODE_CHANGE_MAX_FILES} (the count says how many really changed) */
  files: string[];
  count: number;
  /** when the process started (null = it never started here) */
  since: number | null;
  method: 'git' | 'mtime' | 'none';
}

export interface RebuildReport {
  processId: string;
  name: string;
  /** what happened: nothing changed, rebuilt (+ restarted), restarted (no build command), left alone (hotReload / external / not running), or the build failed */
  action: 'unchanged' | 'rebuilt' | 'restarted' | 'hot_reload' | 'external' | 'build_failed' | 'not_running';
  changedFiles: string[];
  changedCount: number;
  /** true / false when a build command ran, null when the process has none */
  built: boolean | null;
  error: string | null;
  /** tail of the build output (failures) */
  outputTail: string;
}

export interface RebuildOptions {
  /** why (thread text), e.g. "after the builder session of v3" */
  reason: string;
  /** only this process */
  processId?: string | null;
  /** extra workspace-relative folders / files to ignore (e.g. the live policy folder) */
  exclude?: readonly string[];
}

/** Folders never counted as code (§14.2). */
export const CODE_CHANGE_EXCLUDED_DIRS: ReadonlySet<string> = new Set([
  '.localclaude',
  '.git',
  'node_modules',
  '.venv',
  'venv',
  '__pycache__',
  'data',
  'logs',
  'log',
  'tmp',
  'temp',
  '.cache',
  '.pytest_cache',
  '.mypy_cache',
  'coverage',
]);
/** File extensions never counted as code (logs and data the process itself writes). */
export const CODE_CHANGE_EXCLUDED_EXTENSIONS: ReadonlySet<string> = new Set(['.jsonl', '.log', '.db', '.sqlite', '.sqlite3', '.pid']);
/** Files never counted as code: tunables read at runtime (§14.2 params.json) and the build declaration itself. */
export const CODE_CHANGE_EXCLUDED_FILES: ReadonlySet<string> = new Set(['params.json']);
export const CODE_CHANGE_MAX_FILES = 200;
const CODE_CHANGE_MAX_VISITED = 50_000;
const DEFAULT_BUILD_TIMEOUT_MS = 10 * 60_000;
export const ENVIRONMENT_FILE_REL = '.localclaude/environment.json';

/** True when a workspace-relative path lies in an excluded folder / has an excluded name or extension. */
export function isExcludedCodePath(rel: string, extra: readonly string[] = []): boolean {
  const normalized = rel.replace(/\\/g, '/').replace(/^\.\//, '').replace(/^\/+/, '');
  const segments = normalized.split('/').filter(Boolean);
  if (!segments.length) return false;
  if (segments.some((s) => CODE_CHANGE_EXCLUDED_DIRS.has(s.toLowerCase()))) return true;
  const name = segments[segments.length - 1];
  if (CODE_CHANGE_EXCLUDED_FILES.has(name.toLowerCase())) return true;
  if (CODE_CHANGE_EXCLUDED_EXTENSIONS.has(path.posix.extname(name).toLowerCase())) return true;
  for (const raw of extra) {
    const prefix = raw.replace(/\\/g, '/').replace(/^\.\//, '').replace(/\/+$/, '');
    if (!prefix) continue;
    if (normalized === prefix || normalized.startsWith(`${prefix}/`)) return true;
  }
  return false;
}

/** Files under `root` whose mtime is newer than `since` (workspace-relative exclusions applied), bounded. */
export async function walkChangedFiles(root: string, since: number, workspace: string, extra: readonly string[] = []): Promise<{ files: string[]; count: number }> {
  const files: string[] = [];
  let count = 0;
  let visited = 0;
  const queue: string[] = [root];
  while (queue.length && visited < CODE_CHANGE_MAX_VISITED) {
    const dir = queue.shift()!;
    let entries: fs.Dirent[];
    try {
      entries = await fsp.readdir(dir, { withFileTypes: true });
    } catch {
      continue;
    }
    for (const e of entries) {
      const abs = path.join(dir, e.name);
      const rel = path.relative(workspace, abs).split(path.sep).join('/');
      if (isExcludedCodePath(rel, extra)) continue;
      if (e.isDirectory()) {
        queue.push(abs);
        continue;
      }
      if (!e.isFile()) continue;
      visited++;
      let mtime: number;
      try {
        mtime = (await fsp.stat(abs)).mtimeMs;
      } catch {
        continue;
      }
      if (mtime > since) {
        count++;
        if (files.length < CODE_CHANGE_MAX_FILES) files.push(path.relative(root, abs).split(path.sep).join('/'));
      }
      if (visited >= CODE_CHANGE_MAX_VISITED) break;
    }
  }
  return { files, count };
}

/** `.localclaude/environment.json`: `{ "<processId>": { "buildCommand": "npm run build", "hotReload": false } }` (§14.2). */
export interface EnvironmentFileEntry {
  buildCommand?: string | null;
  hotReload?: boolean;
}

/** Parses the environment file text (no validation of the commands — {@link applyEnvironmentFile} does that). */
export function parseEnvironmentFile(text: string): { entries: Record<string, EnvironmentFileEntry>; problems: string[] } {
  const problems: string[] = [];
  const entries: Record<string, EnvironmentFileEntry> = {};
  let raw: unknown;
  try {
    raw = JSON.parse(text.replace(/^﻿/, ''));
  } catch (err) {
    return { entries, problems: [`${ENVIRONMENT_FILE_REL} is not valid JSON: ${errorText(err)}`] };
  }
  const root = raw && typeof raw === 'object' && !Array.isArray(raw) ? (raw as Record<string, unknown>) : null;
  if (!root) return { entries, problems: [`${ENVIRONMENT_FILE_REL} must be an object keyed by process id.`] };
  // both { "<id>": {...} } and { "processes": { "<id>": {...} } } are accepted
  const source = root.processes && typeof root.processes === 'object' && !Array.isArray(root.processes) ? (root.processes as Record<string, unknown>) : root;
  for (const [id, value] of Object.entries(source)) {
    if (!value || typeof value !== 'object' || Array.isArray(value)) {
      problems.push(`${ENVIRONMENT_FILE_REL}: "${id}" must be an object with buildCommand and/or hotReload.`);
      continue;
    }
    const v = value as Record<string, unknown>;
    const entry: EnvironmentFileEntry = {};
    if (v.buildCommand !== undefined) {
      if (v.buildCommand === null || v.buildCommand === '') entry.buildCommand = null;
      else if (typeof v.buildCommand === 'string') entry.buildCommand = v.buildCommand.trim();
      else problems.push(`${ENVIRONMENT_FILE_REL}: "${id}".buildCommand must be a string.`);
    }
    if (v.hotReload !== undefined) {
      if (typeof v.hotReload === 'boolean') entry.hotReload = v.hotReload;
      else problems.push(`${ENVIRONMENT_FILE_REL}: "${id}".hotReload must be true or false.`);
    }
    entries[id] = entry;
  }
  return { entries, problems };
}

/**
 * Applies the file's entries to the run's environment specs with the same validation as `run_environment define`.
 * Unknown process ids are reported, not added. Returns the new spec list (null when nothing changed) and plain-text
 * descriptions of the changes.
 */
export function applyEnvironmentFile(
  specs: readonly EnvironmentProcessSpec[],
  entries: Record<string, EnvironmentFileEntry>,
  workspace: string,
  shell: GlobalSettings['shell'] = defaultGuardShell(),
): { specs: EnvironmentProcessSpec[] | null; changes: string[]; problems: string[] } {
  const problems: string[] = [];
  const changes: string[] = [];
  const next = specs.map((s) => ({ ...s }));
  for (const [id, entry] of Object.entries(entries)) {
    const spec = next.find((s) => s.id === id);
    if (!spec) {
      problems.push(`${ENVIRONMENT_FILE_REL} names a process "${id}" that is not defined (known: ${specs.map((s) => s.id).join(', ') || 'none'}).`);
      continue;
    }
    if (entry.buildCommand !== undefined && (entry.buildCommand ?? null) !== (spec.buildCommand ?? null)) {
      spec.buildCommand = entry.buildCommand ?? null;
      changes.push(`${spec.name}: build command → ${entry.buildCommand ? `\`${entry.buildCommand}\`` : 'none'}`);
    }
    if (entry.hotReload !== undefined && entry.hotReload !== (spec.hotReload ?? false)) {
      spec.hotReload = entry.hotReload;
      changes.push(`${spec.name}: hot reload → ${entry.hotReload ? 'on (never restarted for code changes)' : 'off'}`);
    }
  }
  if (!changes.length) return { specs: null, changes, problems };
  try {
    return { specs: normalizeEnvironment(next, workspace, ENVIRONMENT_FILE_REL, { shell }), changes, problems };
  } catch (err) {
    problems.push(errorText(err));
    return { specs: null, changes: [], problems };
  }
}

/**
 * Merges `.localclaude/environment.json` into `run.config.environment` (§14.2; called after builder sessions).
 * Mutates the run when something changed and returns the change descriptions + problems; never throws.
 */
export async function mergeEnvironmentFile(run: ReinforceRun, shell: GlobalSettings['shell'] = defaultGuardShell()): Promise<{ changes: string[]; problems: string[] }> {
  const workspace = (run.config.workspace ?? '').trim();
  if (!workspace) return { changes: [], problems: [] };
  let text: string;
  try {
    text = await fsp.readFile(path.join(workspace, ...ENVIRONMENT_FILE_REL.split('/')), 'utf8');
  } catch {
    return { changes: [], problems: [] };
  }
  const parsed = parseEnvironmentFile(text);
  const applied = applyEnvironmentFile(run.config.environment ?? [], parsed.entries, workspace, shell);
  if (applied.specs) run.config.environment = applied.specs;
  return { changes: applied.changes, problems: [...parsed.problems, ...applied.problems] };
}

/** Timing knobs (tests shorten them). */
export interface EnvironmentTimings {
  /** delays before the 1st, 2nd, … restart after an exit (default 2 s, 5 s, 15 s, 30 s; the last repeats) */
  restartBackoffMs?: number[];
  /** readyUrl poll interval (default 500 ms) */
  pollMs?: number;
  /** one readyUrl probe (default 1.5 s) */
  probeTimeoutMs?: number;
  /** restarts allowed inside restartWindowMs before the process is marked failed (default 5) */
  maxRestarts?: number;
  /** default 10 min */
  restartWindowMs?: number;
  /** a spec without readyUrl / readyPattern is ready once it kept running this long (default 2 s) */
  settleMs?: number;
  /**
   * how often a process that runs outside the app (external, ready) is probed at its readyUrl while the run is active;
   * one that stopped answering is started here (default 30 s; 0 = never)
   */
  externalProbeMs?: number;
  /** §14.2: a buildCommand may take this long (default 10 min) */
  buildTimeoutMs?: number;
}

export interface EnvironmentManagerDeps {
  processManager: typeof import('../tools/processes').processManager;
  getSettings(): GlobalSettings;
  /** session id that owns the run's environment processes (the run's operator session; created on demand by the service) */
  sessionIdFor(run: ReinforceRun): string;
  /** every state change: the service persists run.environment, emits reinforce_updated, adds a thread event when `event` is set */
  onChange(runId: string, states: EnvironmentProcessState[], event: EnvironmentEvent | null): void;
  fetch?: typeof fetch;
  now?: () => number;
  /** optional timing overrides (tests) */
  timings?: EnvironmentTimings;
  /** git helper for §14.2 change detection (tests isolate git config); default: a plain Git() */
  git?: Git;
}

export interface EnvironmentManager {
  ensure(run: ReinforceRun): Promise<EnvironmentProcessState[]>;
  start(run: ReinforceRun, processId?: string): Promise<void>;
  stop(runId: string, opts?: { includeKeepRunning?: boolean; processId?: string }): Promise<void>;
  restart(run: ReinforceRun, processId?: string): Promise<void>;
  status(runId: string): EnvironmentProcessState[];
  logs(runId: string, processId: string, tailLines: number): string;
  /** restart-on-exit only happens while the run is active */
  setActive(runId: string, active: boolean): void;
  shutdown(): Promise<void>;
  /**
   * §14.2: files under the process's code root (spec cwd → workspace) changed since it started — git diff + new files
   * when the workspace is a repository, else an mtime walk; `.localclaude/`, `.git/`, `node_modules/`, log / data
   * folders and `exclude` are ignored. A process that never started here reports nothing.
   */
  codeChangedSince(run: ReinforceRun, spec: EnvironmentProcessSpec, opts?: { exclude?: readonly string[] }): Promise<CodeChangeReport>;
  /**
   * §14.2: for every owned process whose code changed (skipping `hotReload: true`): run its `buildCommand` (a failure
   * keeps the old process running and emits a `build_failed` event with the output tail) then restart it (`rebuilt`
   * event). External processes only get a note that they may run old code.
   */
  rebuildIfChanged(run: ReinforceRun, opts: RebuildOptions): Promise<RebuildReport[]>;
}

const DEFAULT_BACKOFF_MS = [2000, 5000, 15_000, 30_000];
const FAILURE_TAIL_LINES = 30;

interface Tracked {
  spec: EnvironmentProcessSpec;
  state: EnvironmentProcessState;
  /** the command / cwd the owned process was started with */
  startedCommand: string | null;
  startedCwd: string | null;
  /** §14.2: wall-clock start of the running process (external: when it was found running) and its code root */
  startedAt: number | null;
  codeRoot: string | null;
  /** git HEAD at start when the code root lies in a repository (else null) */
  startCommit: string | null;
  restartTimes: number[];
  restartTimer: NodeJS.Timeout | null;
  /** a start (incl. waiting for readiness) is in progress */
  starting: Promise<StartOutcome> | null;
  startAbort: AbortController | null;
  /** our own stop is in progress (its exit is not a crash) */
  stopping: boolean;
}

interface RunEnv {
  runId: string;
  /** the latest run object passed in (null when only setActive was called so far) */
  run: ReinforceRun | null;
  active: boolean;
  tracked: Map<string, Tracked>;
  /** incremented by stop(): an ensure that started before a stop does not start further processes */
  epoch: number;
  lock: Promise<unknown>;
}

type StartOutcome = 'ready' | 'failed' | 'exited' | 'aborted';

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal?.aborted) return resolve();
    const timer = setTimeout(done, Math.max(0, ms));
    function done() {
      clearTimeout(timer);
      signal?.removeEventListener('abort', done);
      resolve();
    }
    signal?.addEventListener('abort', done, { once: true });
  });
}

/** "READY" → case-insensitive text; "/listening on \\d+/i" → RegExp. */
export function parseReadyPattern(pattern: string | null): string | RegExp | null {
  const trimmed = (pattern ?? '').trim();
  if (!trimmed) return null;
  const re = /^\/([\s\S]+)\/([a-z]*)$/.exec(trimmed);
  if (re) {
    try {
      return new RegExp(re[1], re[2].replace(/[gy]/g, ''));
    } catch {
      return trimmed;
    }
  }
  return trimmed;
}

function label(spec: EnvironmentProcessSpec): string {
  const name = spec.name.trim() || spec.id;
  return spec.command.trim() && spec.command.trim() !== name ? `${name} (${spec.command.trim()})` : name;
}

function initialState(spec: EnvironmentProcessSpec): EnvironmentProcessState {
  return {
    id: spec.id,
    processId: null,
    pid: null,
    status: 'stopped',
    restarts: 0,
    lastStartedAt: null,
    lastExitCode: null,
    error: null,
    external: false,
  };
}

function specsOf(run: ReinforceRun | null): EnvironmentProcessSpec[] {
  const list = run?.config.environment;
  return Array.isArray(list) ? list.filter((s) => s && typeof s.id === 'string' && typeof s.command === 'string') : [];
}

export function createEnvironmentManager(deps: EnvironmentManagerDeps): EnvironmentManager {
  const pm = deps.processManager;
  const now = () => (deps.now ? deps.now() : Date.now());
  const doFetch = deps.fetch ?? fetch;
  const t = deps.timings ?? {};
  const backoff = t.restartBackoffMs?.length ? t.restartBackoffMs : DEFAULT_BACKOFF_MS;
  const pollMs = t.pollMs ?? 500;
  const probeTimeoutMs = t.probeTimeoutMs ?? 1500;
  const maxRestarts = t.maxRestarts ?? 5;
  const restartWindowMs = t.restartWindowMs ?? 10 * 60_000;
  const settleMs = t.settleMs ?? 2000;
  const externalProbeMs = t.externalProbeMs ?? 30_000;
  const buildTimeoutMs = t.buildTimeoutMs ?? DEFAULT_BUILD_TIMEOUT_MS;
  const git = deps.git ?? new Git();

  const runs = new Map<string, RunEnv>();
  let unsubscribe: (() => void) | null = null;
  let closed = false;
  let externalTimer: NodeJS.Timeout | null = null;
  let externalProbeRunning = false;

  const runEnv = (run: ReinforceRun): RunEnv => {
    let env = runs.get(run.id);
    if (!env) {
      env = { runId: run.id, run, active: false, tracked: new Map(), epoch: 0, lock: Promise.resolve() };
      runs.set(run.id, env);
    }
    env.run = run;
    return env;
  };

  const withLock = <T>(env: RunEnv, fn: () => Promise<T>): Promise<T> => {
    const next = env.lock.catch(() => undefined).then(fn);
    env.lock = next.catch(() => undefined);
    return next;
  };

  const snapshot = (env: RunEnv): EnvironmentProcessState[] => {
    const order = specsOf(env.run).map((s) => s.id);
    const list = [...env.tracked.values()];
    list.sort((a, b) => {
      const ia = order.indexOf(a.spec.id);
      const ib = order.indexOf(b.spec.id);
      return (ia < 0 ? Number.MAX_SAFE_INTEGER : ia) - (ib < 0 ? Number.MAX_SAFE_INTEGER : ib);
    });
    return list.map((x) => ({ ...x.state }));
  };

  const emit = (env: RunEnv, event: EnvironmentEvent | null) => {
    try {
      deps.onChange(env.runId, snapshot(env), event);
    } catch (err) {
      console.error(`[localclaude] environment update of run ${env.runId} failed: ${errorText(err)}`);
    }
  };

  const outputTail = (processId: string | null, lines = FAILURE_TAIL_LINES): string => {
    if (!processId) return '';
    try {
      return pm.readOutput(processId, { tailLines: lines, onlyNew: false, markRead: false }).trim();
    } catch {
      return '';
    }
  };

  const ownedRunning = (x: Tracked): ProcessInfo | null => {
    if (!x.state.processId || x.state.external) return null;
    const info = pm.get(x.state.processId);
    return info && info.status === 'running' ? info : null;
  };

  /** HTTP < 500 within the probe timeout. */
  const probe = async (url: string | null): Promise<boolean> => {
    if (!url) return false;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), probeTimeoutMs);
    timer.unref?.();
    try {
      const res = await doFetch(url, { method: 'GET', redirect: 'manual', signal: controller.signal });
      try {
        await res.body?.cancel();
      } catch {
        /* the body is not needed */
      }
      return res.status < 500;
    } catch {
      return false;
    } finally {
      clearTimeout(timer);
    }
  };

  const findTracked = (env: RunEnv, id: string): Tracked | undefined => {
    const direct = env.tracked.get(id);
    if (direct) return direct;
    return [...env.tracked.values()].find((x) => x.state.processId === id);
  };

  const ensureSubscribed = () => {
    if (unsubscribe || closed) return;
    unsubscribe = pm.onChange((processes) => onProcessesChanged(processes));
  };

  const clearRestartTimer = (x: Tracked) => {
    if (x.restartTimer) {
      clearTimeout(x.restartTimer);
      x.restartTimer = null;
    }
  };

  /** git HEAD of the repository containing `dir` (null: not a repository, no commits, or git unavailable). */
  const headCommitOf = async (dir: string): Promise<string | null> => {
    try {
      const top = await git.topLevel(dir);
      if (!top) return null;
      return await git.headSha(dir);
    } catch {
      return null;
    }
  };

  const resolveCwd = (env: RunEnv, spec: EnvironmentProcessSpec): { cwd: string } | { error: string } => {
    if (!env.run) return { error: 'The run is not known to the environment manager.' };
    const workspace = path.resolve(env.run.config.workspace);
    const raw = (spec.cwd ?? '').trim();
    const cwd = raw ? path.resolve(workspace, raw) : workspace;
    if (!isInside(workspace, cwd)) return { error: `The working directory "${raw}" is outside the project folder.` };
    try {
      if (!fs.statSync(cwd).isDirectory()) return { error: `The working directory "${raw}" is not a folder.` };
    } catch {
      return { error: `The working directory "${raw || workspace}" does not exist.` };
    }
    return { cwd };
  };

  const fail = (env: RunEnv, x: Tracked, error: string, text: string) => {
    x.state.status = 'failed';
    x.state.error = error;
    x.state.pid = null;
    emit(env, { processId: x.spec.id, kind: 'failed', text });
  };

  /**
   * Starts the spec's command and waits until it is ready. `kind` = 'started' (ensure / manual start) or 'restarted'
   * (supervision after an exit, manual restart). Serialized per tracked process through `x.starting`.
   */
  const startProcess = (env: RunEnv, x: Tracked, kind: 'started' | 'restarted'): Promise<StartOutcome> => {
    if (x.starting) return x.starting;
    const abort = new AbortController();
    x.startAbort = abort;
    const task = (async (): Promise<StartOutcome> => {
      const spec = x.spec;
      const settings = deps.getSettings();
      const guard = checkCommandSafety(spec.command, { shell: settings.shell, protectedPids: await getProtectedPids() });
      if (abort.signal.aborted) return 'aborted';
      if (!guard.ok) {
        fail(env, x, guard.reason, `${label(spec)} was not started: ${guard.reason}`);
        return 'failed';
      }
      if (!spec.command.trim()) {
        fail(env, x, 'The command is empty.', `${label(spec)} was not started: its command is empty.`);
        return 'failed';
      }
      const cwd = resolveCwd(env, spec);
      if ('error' in cwd) {
        fail(env, x, cwd.error, `${label(spec)} was not started: ${cwd.error}`);
        return 'failed';
      }
      let sessionId: string;
      try {
        if (!env.run) throw new Error('the run is not known');
        sessionId = deps.sessionIdFor(env.run);
      } catch (err) {
        fail(env, x, `No session for the environment: ${errorText(err)}`, `${label(spec)} was not started: ${errorText(err)}`);
        return 'failed';
      }
      ensureSubscribed();
      // §14.2: remember where the code lives and what it looked like when this process started
      const startCommit = await headCommitOf(cwd.cwd);
      if (abort.signal.aborted) return 'aborted';
      const info = pm.start({ sessionId, command: spec.command, cwd: cwd.cwd, name: spec.name || spec.id, shell: settings.shell });
      x.startedCommand = spec.command;
      x.startedCwd = cwd.cwd;
      x.startedAt = Date.now();
      x.codeRoot = cwd.cwd;
      x.startCommit = startCommit;
      x.state.processId = info.id;
      x.state.pid = info.pid;
      x.state.external = false;
      x.state.error = null;
      x.state.lastStartedAt = now();
      x.state.lastExitCode = null;
      x.state.codeChanged = false;
      x.state.changedFiles = 0;
      if (info.status !== 'running') {
        const tail = outputTail(info.id);
        fail(env, x, `Could not start the command.${tail ? `\n${tail}` : ''}`, `${label(spec)} could not be started.`);
        return 'failed';
      }
      x.state.status = 'starting';
      emit(env, {
        processId: spec.id,
        kind,
        text: `${label(spec)} ${kind === 'restarted' ? 're' : ''}started (pid ${info.pid ?? 'unknown'}${kind === 'restarted' ? `, restart ${x.state.restarts}` : ''}).`,
      });

      const timeoutMs = Math.max(1, spec.readyTimeoutSeconds > 0 ? spec.readyTimeoutSeconds : 60) * 1000;
      const waitStartedAt = Date.now();
      const deadline = waitStartedAt + timeoutMs;
      const matcher = parseReadyPattern(spec.readyPattern);
      let matched = false;
      const waitAbort = new AbortController();
      const onOuterAbort = () => waitAbort.abort();
      abort.signal.addEventListener('abort', onOuterAbort, { once: true });
      const patternWait = matcher !== null
        ? pm.waitFor(info.id, matcher, timeoutMs, waitAbort.signal).then((o) => {
            if (o === 'matched') matched = true;
          })
        : Promise.resolve();
      try {
        for (;;) {
          if (abort.signal.aborted) return 'aborted';
          if (matched) break;
          const current = pm.get(info.id);
          if (!current || current.status !== 'running') {
            if (matched) break;
            const tail = outputTail(info.id);
            x.state.lastExitCode = current?.exitCode ?? null;
            x.state.pid = null;
            if (current?.status === 'killed') return 'aborted';
            if (kind === 'restarted' && env.active && !closed) {
              // supervised restart: the caller treats this as another crash (restart limit + back-off)
              return 'exited';
            }
            const exitText = `exited${current?.exitCode !== null && current?.exitCode !== undefined ? ` with code ${current.exitCode}` : ''}`;
            fail(env, x, `The process ${exitText} before it was ready.${tail ? `\n${tail}` : ''}`, `${label(spec)} ${exitText} before it was ready.`);
            return 'exited';
          }
          if (spec.readyUrl && (await probe(spec.readyUrl))) break;
          if (!spec.readyUrl && matcher === null && Date.now() - waitStartedAt >= Math.min(settleMs, timeoutMs)) break;
          if (Date.now() >= deadline) {
            const tail = outputTail(info.id);
            const what = spec.readyUrl ? `${spec.readyUrl} did not answer` : `the output did not contain "${spec.readyPattern}"`;
            x.stopping = true;
            try {
              await pm.stop(info.id);
            } finally {
              x.stopping = false;
            }
            x.state.pid = null;
            fail(
              env,
              x,
              `Not ready after ${Math.round(timeoutMs / 1000)} s: ${what}.${tail ? `\nLast output:\n${tail}` : ''}`,
              `${label(spec)} was not ready after ${Math.round(timeoutMs / 1000)} s (${what}) and was stopped.`,
            );
            return 'failed';
          }
          await Promise.race([sleep(pollMs, abort.signal), patternWait]);
        }
      } finally {
        waitAbort.abort();
        abort.signal.removeEventListener('abort', onOuterAbort);
        await patternWait.catch(() => undefined);
      }
      x.state.status = 'ready';
      x.state.error = null;
      emit(env, {
        processId: spec.id,
        kind: 'ready',
        text: spec.readyUrl
          ? `${label(spec)} is ready at ${spec.readyUrl}.`
          : matcher !== null
            ? `${label(spec)} is ready (its output shows "${spec.readyPattern}").`
            : `${label(spec)} is running.`,
      });
      return 'ready';
    })();
    x.starting = task;
    const clear = () => {
      if (x.starting !== task) return;
      x.starting = null;
      x.startAbort = null;
      // an exit that happened right after the process became ready (while `starting` was still set) was skipped
      if (x.state.status === 'ready' && !x.state.external && x.state.processId && !x.stopping) {
        const info = pm.get(x.state.processId);
        if (info && info.status !== 'running') handleExit(env, x, info);
      }
    };
    task.then(clear, clear);
    return task;
  };

  /** An owned process exited on its own while it was ready. */
  const handleExit = (env: RunEnv, x: Tracked, info: ProcessInfo) => {
    const spec = x.spec;
    x.state.pid = null;
    x.state.lastExitCode = info.exitCode;
    const exitText = `exited${info.exitCode !== null ? ` with code ${info.exitCode}` : ''}`;
    if (info.status === 'killed') {
      // stopped by someone else (e.g. stop_process in the operator session): respect it, no restart
      x.state.status = 'stopped';
      emit(env, { processId: spec.id, kind: 'stopped', text: `${label(spec)} was stopped.` });
      return;
    }
    const tail = outputTail(info.id, 10);
    x.state.error = `The process ${exitText}.${tail ? `\n${tail}` : ''}`;
    if (!env.active || !spec.restartOnExit || closed) {
      x.state.status = 'crashed';
      emit(env, { processId: spec.id, kind: 'crashed', text: `${label(spec)} ${exitText}.` });
      return;
    }
    const at = now();
    x.restartTimes = x.restartTimes.filter((time) => at - time < restartWindowMs);
    if (x.restartTimes.length >= maxRestarts) {
      x.state.status = 'crashed';
      emit(env, { processId: spec.id, kind: 'crashed', text: `${label(spec)} ${exitText}.` });
      fail(
        env,
        x,
        `Restarted ${x.restartTimes.length} times within ${Math.round(restartWindowMs / 60_000)} min and exited again.${tail ? `\n${tail}` : ''}`,
        `${label(spec)} keeps crashing (${x.restartTimes.length} restarts within ${Math.round(restartWindowMs / 60_000)} min) — not restarting it again.`,
      );
      return;
    }
    const delay = backoff[Math.min(x.restartTimes.length, backoff.length - 1)];
    x.state.status = 'crashed';
    emit(env, { processId: spec.id, kind: 'crashed', text: `${label(spec)} ${exitText} — restarting in ${Math.round(delay / 100) / 10} s.` });
    x.state.status = 'restarting';
    emit(env, null);
    clearRestartTimer(x);
    x.restartTimer = setTimeout(() => {
      x.restartTimer = null;
      if (closed || !env.active || x.state.status !== 'restarting') return;
      x.restartTimes.push(now());
      x.state.restarts++;
      void startProcess(env, x, 'restarted').then((outcome) => {
        if (outcome !== 'exited' || x.state.status === 'failed') return;
        const current = x.state.processId ? pm.get(x.state.processId) : undefined;
        if (current && current.status !== 'running') handleExit(env, x, current); // exiting during startup = another crash
      });
    }, delay);
    x.restartTimer.unref?.();
  };

  const onProcessesChanged = (processes: ProcessInfo[]) => {
    const byId = new Map(processes.map((p) => [p.id, p]));
    for (const env of runs.values()) {
      for (const x of env.tracked.values()) {
        if (x.state.external || !x.state.processId || x.stopping || x.starting) continue;
        if (x.state.status !== 'ready') continue;
        const info = byId.get(x.state.processId);
        if (!info || info.status === 'running') continue;
        handleExit(env, x, info);
      }
    }
  };

  const stopTracked = async (env: RunEnv, x: Tracked): Promise<boolean> => {
    clearRestartTimer(x);
    if (x.state.external) return false;
    const wasActive = x.state.status === 'starting' || x.state.status === 'ready' || x.state.status === 'restarting';
    x.stopping = true;
    try {
      if (x.starting) {
        x.startAbort?.abort();
        await x.starting.catch(() => undefined);
      }
      const processId = x.state.processId;
      if (processId) {
        const info = pm.get(processId);
        if (info && info.status === 'running') await pm.stop(processId);
      }
    } finally {
      x.stopping = false;
    }
    const changed = wasActive || x.state.pid !== null;
    x.state.status = 'stopped';
    x.state.pid = null;
    x.state.error = null;
    return changed;
  };

  /** Brings one spec to ready (external detection, start). Returns false when the run was stopped meanwhile. */
  const ensureOne = async (env: RunEnv, spec: EnvironmentProcessSpec, epoch: number): Promise<void> => {
    let x = env.tracked.get(spec.id);
    if (!x) {
      x = {
        spec,
        state: initialState(spec),
        startedCommand: null,
        startedCwd: null,
        startedAt: null,
        codeRoot: null,
        startCommit: null,
        restartTimes: [],
        restartTimer: null,
        starting: null,
        startAbort: null,
        stopping: false,
      };
      env.tracked.set(spec.id, x);
    }
    const previousSpec = x.spec;
    x.spec = spec;
    if (x.starting) await x.starting.catch(() => undefined);
    if (env.epoch !== epoch || closed) return;
    const running = ownedRunning(x);
    if (running) {
      const cwd = resolveCwd(env, spec);
      const changed = x.startedCommand !== spec.command || ('cwd' in cwd && x.startedCwd !== null && path.resolve(x.startedCwd) !== path.resolve(cwd.cwd));
      if (!changed && x.state.status === 'ready') return;
      if (changed) {
        await stopTracked(env, x);
        emit(env, { processId: spec.id, kind: 'stopped', text: `${label(previousSpec)} was stopped because its command changed.` });
      } else if (x.state.status === 'restarting') {
        clearRestartTimer(x);
      }
    }
    if (env.epoch !== epoch || closed) return;
    if (x.state.status === 'restarting') clearRestartTimer(x);
    if (!ownedRunning(x) && spec.readyUrl && (await probe(spec.readyUrl))) {
      const wasExternal = x.state.external && x.state.status === 'ready';
      x.state = { ...x.state, processId: null, pid: null, status: 'ready', error: null, external: true };
      if (!wasExternal) {
        // §14.2: an external process's start is unknown — changes are counted from when it was found running
        const cwd = resolveCwd(env, spec);
        x.startedAt = Date.now();
        x.codeRoot = 'cwd' in cwd ? cwd.cwd : null;
        x.startCommit = x.codeRoot ? await headCommitOf(x.codeRoot) : null;
        x.state.codeChanged = false;
        x.state.changedFiles = 0;
        emit(env, {
          processId: spec.id,
          kind: 'external',
          text: `${label(spec)} is already running outside Somnus AI DevTool (${spec.readyUrl} answers) — using it as is.`,
        });
      }
      return;
    }
    if (env.epoch !== epoch || closed) return;
    if (x.state.external) {
      x.state.external = false;
      x.state.status = 'stopped';
    }
    const running2 = ownedRunning(x);
    if (running2 && x.state.status === 'starting') return;
    await startProcess(env, x, 'started');
  };

  /**
   * A process that was found running outside the app (external, ready) is not supervised by the process manager, so
   * its death would only show up when something else fails. While the run is active its readyUrl is probed every
   * externalProbeMs; one that stopped answering is reported as crashed and started here (ensureOne turns a dead
   * external entry into an owned start — or finds it answering again).
   */
  const probeExternal = async (): Promise<void> => {
    if (closed || externalProbeRunning) return;
    externalProbeRunning = true;
    try {
      for (const env of runs.values()) {
        if (closed || !env.active || !env.run) continue;
        for (const x of [...env.tracked.values()]) {
          if (!x.state.external || x.state.status !== 'ready' || !x.spec.readyUrl || x.starting) continue;
          if (await probe(x.spec.readyUrl)) continue;
          if (closed || !env.active || !x.state.external || x.state.status !== 'ready') continue;
          x.state.status = 'crashed';
          x.state.error = `${x.spec.readyUrl} stopped answering.`;
          emit(env, {
            processId: x.spec.id,
            kind: 'crashed',
            text: `${label(x.spec)} stopped answering at ${x.spec.readyUrl} (it was running outside Somnus AI DevTool) — starting it here.`,
          });
          const run = env.run;
          const id = x.spec.id;
          await withLock(env, async () => {
            if (closed || !env.active) return;
            const spec = specsOf(run).find((s) => s.id === id);
            if (spec) await ensureOne(env, spec, env.epoch);
          }).catch((err: unknown) => {
            console.error(`[localclaude] environment of run ${env.runId}: could not start ${id} after it stopped answering: ${errorText(err)}`);
          });
        }
      }
    } finally {
      externalProbeRunning = false;
    }
  };

  const ensureExternalWatch = () => {
    if (externalTimer || closed || !(externalProbeMs > 0)) return;
    externalTimer = setInterval(() => void probeExternal(), externalProbeMs);
    externalTimer.unref?.();
  };

  // ───────────────────────────── §14.2 rebuild awareness ─────────────────────────────

  /** Files under the tracked process's code root changed since it started (git when possible, else mtimes). */
  const changesOf = async (env: RunEnv, x: Tracked, exclude: readonly string[]): Promise<CodeChangeReport> => {
    const since = x.startedAt;
    const root = x.codeRoot;
    if (since === null || !root || !env.run) return { files: [], count: 0, since, method: 'none' };
    const workspace = path.resolve(env.run.config.workspace);
    let report: CodeChangeReport | null = null;
    if (x.startCommit) {
      try {
        const tracked = await git.run(root, ['diff', '--name-only', '-z', '--relative', x.startCommit, '--', '.'], { allowFail: true });
        const untracked = await git.run(root, ['ls-files', '--others', '--exclude-standard', '-z'], { allowFail: true });
        if (tracked.code === 0 && untracked.code === 0) {
          const candidates = [...new Set([...tracked.stdout.split('\0'), ...untracked.stdout.split('\0')].filter(Boolean))];
          const files: string[] = [];
          let count = 0;
          for (const rel of candidates) {
            const abs = path.resolve(root, rel);
            if (isExcludedCodePath(path.relative(workspace, abs).split(path.sep).join('/'), exclude)) continue;
            let changedAfterStart = true;
            try {
              changedAfterStart = (await fsp.stat(abs)).mtimeMs > since;
            } catch {
              changedAfterStart = true; // deleted since the start
            }
            if (!changedAfterStart) continue;
            count++;
            if (files.length < CODE_CHANGE_MAX_FILES) files.push(rel.split(path.sep).join('/'));
          }
          report = { files, count, since, method: 'git' };
        }
      } catch {
        report = null;
      }
    }
    if (!report) {
      const walked = await walkChangedFiles(root, since, workspace, exclude);
      report = { files: walked.files, count: walked.count, since, method: 'mtime' };
    }
    const flag = report.count > 0;
    if (x.state.codeChanged !== flag || (x.state.changedFiles ?? 0) !== report.count) {
      x.state.codeChanged = flag;
      x.state.changedFiles = report.count;
      emit(env, null);
    }
    return report;
  };

  /** Runs the spec's buildCommand in the code root (visible console); ok when it exits with code 0 in time. */
  const runBuild = async (env: RunEnv, x: Tracked): Promise<{ ok: boolean; error: string | null; tail: string }> => {
    const spec = x.spec;
    const command = (spec.buildCommand ?? '').trim();
    if (!command) return { ok: true, error: null, tail: '' };
    const settings = deps.getSettings();
    const guard = checkCommandSafety(command, { shell: settings.shell, protectedPids: await getProtectedPids() });
    if (!guard.ok) return { ok: false, error: `The build command was refused: ${guard.reason}`, tail: '' };
    if (!x.codeRoot || !env.run) return { ok: false, error: 'The process has no code folder to build in.', tail: '' };
    let sessionId: string;
    try {
      sessionId = deps.sessionIdFor(env.run);
    } catch (err) {
      return { ok: false, error: `No session for the build: ${errorText(err)}`, tail: '' };
    }
    const info = pm.start({ sessionId, command, cwd: x.codeRoot, name: `${spec.name || spec.id} build`, shell: settings.shell });
    if (info.status === 'running') {
      const outcome = await pm.waitFor(info.id, null, buildTimeoutMs);
      if (outcome === 'timeout') {
        try {
          await pm.stop(info.id);
        } catch {
          /* best effort */
        }
        return { ok: false, error: `The build did not finish within ${Math.round(buildTimeoutMs / 60_000)} min and was stopped.`, tail: outputTail(info.id) };
      }
    }
    const final = pm.get(info.id);
    const code = final?.exitCode ?? null;
    const tail = outputTail(info.id);
    if (code === 0) return { ok: true, error: null, tail };
    return { ok: false, error: `The build command exited with code ${code ?? 'unknown'}.`, tail };
  };

  const changedNames = (report: CodeChangeReport): string => {
    const shown = report.files.slice(0, 3).map((f) => path.posix.basename(f));
    const more = report.count - shown.length;
    return `${report.count} changed file${report.count === 1 ? '' : 's'} (${shown.join(', ')}${more > 0 ? `, …` : ''})`;
  };

  const manager: EnvironmentManager = {
    ensure(run) {
      const env = runEnv(run);
      ensureExternalWatch();
      return withLock(env, async () => {
        if (closed) return snapshot(env);
        const specs = specsOf(run);
        const ids = new Set(specs.map((s) => s.id));
        for (const [id, x] of [...env.tracked]) {
          if (ids.has(id)) continue;
          // removed from the config: stop the owned process and forget it
          const changed = await stopTracked(env, x);
          env.tracked.delete(id);
          if (changed) emit(env, { processId: id, kind: 'stopped', text: `${label(x.spec)} was stopped (removed from the environment).` });
          else emit(env, null);
        }
        const epoch = env.epoch;
        for (const spec of specs) {
          if (env.epoch !== epoch || closed) break;
          await ensureOne(env, spec, epoch);
        }
        return snapshot(env);
      });
    },

    start(run, processId) {
      const env = runEnv(run);
      return withLock(env, async () => {
        if (closed) return;
        const specs = specsOf(run).filter((s) => !processId || s.id === processId || env.tracked.get(s.id)?.state.processId === processId);
        if (processId && !specs.length) throw new Error(`No environment process "${processId}" in this run.`);
        const epoch = env.epoch;
        for (const spec of specs) {
          const x = env.tracked.get(spec.id);
          if (x) {
            x.restartTimes = [];
            if (x.state.status === 'failed') x.state.error = null;
          }
          await ensureOne(env, spec, epoch);
        }
      });
    },

    async stop(runId, opts = {}) {
      const env = runs.get(runId);
      if (!env) return;
      env.epoch++;
      const targets = [...env.tracked.values()].filter((x) => {
        if (opts.processId) return x.spec.id === opts.processId || x.state.processId === opts.processId;
        return opts.includeKeepRunning === true || !x.spec.keepRunningWhenPaused;
      });
      if (opts.processId && !targets.length) throw new Error(`No environment process "${opts.processId}" in this run.`);
      await Promise.all(
        targets.map(async (x) => {
          if (x.state.external) return;
          const changed = await stopTracked(env, x);
          if (changed) emit(env, { processId: x.spec.id, kind: 'stopped', text: `${label(x.spec)} was stopped.` });
        }),
      );
    },

    restart(run, processId) {
      const env = runEnv(run);
      env.epoch++;
      return withLock(env, async () => {
        if (closed) return;
        const specs = specsOf(run).filter((s) => !processId || s.id === processId || env.tracked.get(s.id)?.state.processId === processId);
        if (processId && !specs.length) throw new Error(`No environment process "${processId}" in this run.`);
        for (const spec of specs) {
          let x = env.tracked.get(spec.id);
          if (x?.state.external) {
            if (processId) throw new Error(`${label(spec)} runs outside Somnus AI DevTool — restart it where it was started.`);
            continue;
          }
          if (x) {
            x.spec = spec;
            await stopTracked(env, x);
            x.restartTimes = [];
            x.state.restarts++;
          }
          const epoch = env.epoch;
          x = env.tracked.get(spec.id);
          if (!x) {
            await ensureOne(env, spec, epoch);
            continue;
          }
          if (spec.readyUrl && (await probe(spec.readyUrl))) {
            // something else still answers on the URL (e.g. a copy that did not exit): don't start a second one
            await ensureOne(env, spec, epoch);
            continue;
          }
          await startProcess(env, x, 'restarted');
        }
      });
    },

    async codeChangedSince(run, spec, opts = {}) {
      const env = runEnv(run);
      const x = env.tracked.get(spec.id);
      if (!x) return { files: [], count: 0, since: null, method: 'none' };
      return changesOf(env, x, opts.exclude ?? []);
    },

    rebuildIfChanged(run, opts) {
      const env = runEnv(run);
      return withLock(env, async () => {
        const reports: RebuildReport[] = [];
        if (closed) return reports;
        const exclude = opts.exclude ?? [];
        const specs = specsOf(run).filter((s) => !opts.processId || s.id === opts.processId);
        if (opts.processId && !specs.length) throw new Error(`No environment process "${opts.processId}" in this run.`);
        for (const spec of specs) {
          if (closed) break;
          const x = env.tracked.get(spec.id);
          const base = { processId: spec.id, name: spec.name || spec.id, built: null as boolean | null, error: null as string | null, outputTail: '' };
          if (!x || (!ownedRunning(x) && !x.state.external)) {
            reports.push({ ...base, action: 'not_running', changedFiles: [], changedCount: 0 });
            continue;
          }
          x.spec = spec; // a buildCommand / hotReload declared meanwhile applies now
          const change = await changesOf(env, x, exclude);
          if (!change.count) {
            reports.push({ ...base, action: 'unchanged', changedFiles: [], changedCount: 0 });
            continue;
          }
          const files = change.files;
          if (x.state.external) {
            emit(env, {
              processId: spec.id,
              kind: 'external',
              text: `${label(spec)} runs outside Somnus AI DevTool and may be running old code — ${changedNames(change)} since it was found (${opts.reason}). Restart it where it was started.`,
            });
            reports.push({ ...base, action: 'external', changedFiles: files, changedCount: change.count });
            continue;
          }
          if (spec.hotReload) {
            reports.push({ ...base, action: 'hot_reload', changedFiles: files, changedCount: change.count });
            continue;
          }
          let built: boolean | null = null;
          if ((spec.buildCommand ?? '').trim()) {
            x.state.status = x.state.status === 'ready' ? 'ready' : x.state.status;
            emit(env, null);
            const build = await runBuild(env, x);
            built = build.ok;
            if (!build.ok) {
              emit(env, {
                processId: spec.id,
                kind: 'build_failed',
                text: `${label(spec)}: the build (\`${spec.buildCommand}\`) failed after ${changedNames(change)} — ${build.error ?? 'unknown error'} The process keeps running on the old code.${build.tail ? `\n${build.tail}` : ''}`,
              });
              reports.push({ ...base, action: 'build_failed', changedFiles: files, changedCount: change.count, built: false, error: build.error, outputTail: build.tail });
              continue;
            }
          }
          if (closed) break;
          env.epoch++;
          await stopTracked(env, x);
          x.restartTimes = [];
          x.state.restarts++;
          const epoch = env.epoch;
          if (spec.readyUrl && (await probe(spec.readyUrl))) {
            await ensureOne(env, spec, epoch); // something else still answers on the URL — never start a second copy
          } else {
            await startProcess(env, x, 'restarted');
          }
          const restarted = x.state.status === 'ready' || x.state.status === 'starting';
          emit(env, {
            processId: spec.id,
            kind: 'rebuilt',
            text: `${built ? 'Rebuilt and restarted' : 'Restarted'} ${spec.name || spec.id} to load ${changedNames(change)}${built ? ` (\`${spec.buildCommand}\`)` : ''} — ${opts.reason}.${restarted ? '' : ` It is ${x.state.status}${x.state.error ? `: ${x.state.error.split('\n')[0]}` : ''}.`}`,
          });
          reports.push({ ...base, action: built ? 'rebuilt' : 'restarted', changedFiles: files, changedCount: change.count, built, error: restarted ? null : (x.state.error ?? null) });
        }
        return reports;
      });
    },

    status(runId) {
      const env = runs.get(runId);
      return env ? snapshot(env) : [];
    },

    logs(runId, processId, tailLines) {
      const env = runs.get(runId);
      if (!env) return '';
      const x = findTracked(env, processId);
      if (!x) return '';
      if (x.state.external) return `(${label(x.spec)} runs outside Somnus AI DevTool — its console output is not available here.)`;
      const lines = Number.isFinite(tailLines) && tailLines > 0 ? Math.floor(tailLines) : 100;
      return x.state.processId ? pm.readOutput(x.state.processId, { tailLines: lines, onlyNew: false, markRead: false }) : '';
    },

    setActive(runId, active) {
      let env = runs.get(runId);
      if (active) ensureExternalWatch();
      if (!env) {
        if (!active) return;
        env = { runId, run: null, active, tracked: new Map(), epoch: 0, lock: Promise.resolve() };
        runs.set(runId, env);
        return;
      }
      env.active = active;
      if (!active) {
        for (const x of env.tracked.values()) {
          if (x.restartTimer) {
            clearRestartTimer(x);
            if (x.state.status === 'restarting') {
              x.state.status = 'crashed';
              emit(env, null);
            }
          }
        }
      }
    },

    async shutdown() {
      closed = true;
      if (externalTimer) {
        clearInterval(externalTimer);
        externalTimer = null;
      }
      for (const env of runs.values()) {
        env.active = false;
        env.epoch++;
      }
      await Promise.allSettled(
        [...runs.values()].flatMap((env) => [...env.tracked.values()].map((x) => stopTracked(env, x))),
      );
      unsubscribe?.();
      unsubscribe = null;
    },
  };
  return manager;
}
