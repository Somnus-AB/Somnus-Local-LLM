import { execFile } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { LiveConfig } from '../../../shared/reinforce';

/**
 * Workspace layout of LIVE runs and location of the harness (python/localclaude_live, resources/live-node) and of the
 * interpreters that host policies (SPEC-PHASE3.md §9.1).
 */

export type LiveRuntime = LiveConfig['runtime'];
export type HarnessTool = 'runner' | 'rewarder' | 'replay' | 'reward_test' | 'dryrun' | 'env_call' | 'evidence' | 'history_replay';

/** Engine-owned files shipped with the harness and copied into the live folder / rendered into reward files (§21.2). */
export type HarnessAsset = 'lc_calibration' | 'lc_features' | 'reward_from_adapter' | 'reward_test_from_adapter';

export class LiveHarnessError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'LiveHarnessError';
  }
}

/** Workspace-relative folder of all live files (forward slashes). */
export const LIVE_REL = '.localclaude/live';

/** Default folder with one sub-folder per policy version (LiveConfig.policyDir). */
export const DEFAULT_POLICY_DIR = `${LIVE_REL}/policies`;

/** Default LiveConfig.sourceTagTemplate. */
export const DEFAULT_SOURCE_TAG_TEMPLATE = 'rl-v{version}';

export function extensionOf(runtime: LiveRuntime): 'py' | 'mjs' {
  return runtime === 'node' ? 'mjs' : 'py';
}

/**
 * Cleans LiveConfig.policyDir: workspace-relative, forward slashes, no leading "./" or trailing "/"; null / empty →
 * {@link DEFAULT_POLICY_DIR}. Throws LiveHarnessError when it is absolute, leaves the workspace or points into .git.
 */
export function normalizePolicyDir(value: string | null | undefined): string {
  const raw = typeof value === 'string' ? value.trim() : '';
  if (!raw) return DEFAULT_POLICY_DIR;
  const slashed = raw.replace(/\\/g, '/');
  if (path.isAbsolute(raw) || slashed.startsWith('/') || /^[A-Za-z]:/.test(slashed) || slashed.startsWith('~')) {
    throw new LiveHarnessError(`The policy folder must be relative to the project folder (e.g. "rl/models"), not "${raw}".`);
  }
  const normalized = path.posix.normalize(slashed).replace(/^(\.\/)+/, '').replace(/\/+$/, '');
  if (!normalized || normalized === '.' || normalized === '..' || normalized.startsWith('../')) {
    throw new LiveHarnessError(`The policy folder must stay inside the project folder, not "${raw}".`);
  }
  if (normalized === '.git' || normalized.startsWith('.git/')) {
    throw new LiveHarnessError('The policy folder cannot be inside .git.');
  }
  if (normalized === LIVE_REL || normalized === `${LIVE_REL}/state` || normalized.startsWith(`${LIVE_REL}/state/`)) {
    throw new LiveHarnessError(`The policy folder cannot be ${LIVE_REL} itself or its state folder.`);
  }
  return normalized;
}

/** Why a policyDir is not usable, or null. */
export function policyDirProblem(value: string | null | undefined): string | null {
  try {
    normalizePolicyDir(value);
    return null;
  } catch (err) {
    return err instanceof Error ? err.message : String(err);
  }
}

/** LOCALCLAUDE_SOURCE_TAG of a version: the template (default "rl-v{version}") with {version} replaced. */
export function sourceTagFor(template: string | null | undefined, version: number): string {
  const t = typeof template === 'string' && template.trim() ? template.trim() : DEFAULT_SOURCE_TAG_TEMPLATE;
  return t.replace(/\{version\}/g, String(version));
}

/** Workspace-relative paths (forward slashes) — used in prompts and in LiveRunState. */
export function liveRelPaths(runtime: LiveRuntime, policyDir?: string | null) {
  const ext = extensionOf(runtime);
  const policies = normalizePolicyDir(policyDir);
  return {
    root: LIVE_REL,
    observations: `${LIVE_REL}/observations.jsonl`,
    steps: `${LIVE_REL}/steps.jsonl`,
    // §22.1: the champion's current decision + checklist, for the environment's own UI
    decision: `${LIVE_REL}/decision.json`,
    rules: `${LIVE_REL}/rules.json`,
    reward: `${LIVE_REL}/reward.${ext}`,
    rewardTest: `${LIVE_REL}/reward_test.${ext}`,
    feed: `${LIVE_REL}/feed.${ext}`,
    samples: `${LIVE_REL}/sample_observations.jsonl`,
    // §15.1: the environment interface built in setup stage 0
    envClient: `${LIVE_REL}/env_client.${ext}`,
    envSmoke: `${LIVE_REL}/env_smoke.${ext}`,
    envNotes: `${LIVE_REL}/ENVIRONMENT.md`,
    // §21.2: history & evidence — the builder's adapter, the measured evidence, and the engine-owned helper modules
    historyAdapter: `${LIVE_REL}/history_adapter.${ext}`,
    evidenceReport: `${LIVE_REL}/evidence.md`,
    calibration: `${LIVE_REL}/calibration.json`,
    // §21.6: the table fitted on the first part of the history only — what history replays judge policies with
    calibrationTrain: `${LIVE_REL}/calibration-train.json`,
    calibrationLib: `${LIVE_REL}/lc_calibration.${ext}`,
    featuresLib: `${LIVE_REL}/lc_features.${ext}`,
    policies,
    state: `${LIVE_REL}/state`,
    trainObservations: `${LIVE_REL}/train/observations.jsonl`,
    venv: `${LIVE_REL}/.venv`,
    notes: (version: number) => `${policies}/v${version}/NOTES.md`,
    policyDir: (version: number) => `${policies}/v${version}`,
    policyEntry: (version: number) => `${policies}/v${version}/policy.${ext}`,
  };
}

/** Absolute paths inside a workspace (throws LiveHarnessError when policyDir would leave the workspace). */
export function liveLayout(workspace: string, runtime: LiveRuntime, policyDir?: string | null) {
  const rel = liveRelPaths(runtime, policyDir);
  const abs = (p: string) => path.join(workspace, ...p.split('/'));
  const policiesAbs = path.resolve(abs(rel.policies));
  const root = path.resolve(workspace);
  if (policiesAbs === root || !policiesAbs.startsWith(root.endsWith(path.sep) ? root : root + path.sep)) {
    throw new LiveHarnessError(`The policy folder must stay inside the project folder, not "${policyDir}".`);
  }
  return {
    root: abs(rel.root),
    observations: abs(rel.observations),
    steps: abs(rel.steps),
    decision: abs(rel.decision),
    rules: abs(rel.rules),
    generatedRules: abs(`${LIVE_REL}/reward_rules.generated.json`),
    reward: abs(rel.reward),
    rewardTest: abs(rel.rewardTest),
    feed: abs(rel.feed),
    samples: abs(rel.samples),
    envClient: abs(rel.envClient),
    envSmoke: abs(rel.envSmoke),
    envNotes: abs(rel.envNotes),
    historyAdapter: abs(rel.historyAdapter),
    evidenceReport: abs(rel.evidenceReport),
    calibration: abs(rel.calibration),
    calibrationTrain: abs(rel.calibrationTrain),
    calibrationLib: abs(rel.calibrationLib),
    featuresLib: abs(rel.featuresLib),
    policies: abs(rel.policies),
    state: abs(rel.state),
    train: abs(`${LIVE_REL}/train`),
    trainObservations: abs(rel.trainObservations),
    evals: abs(`${LIVE_REL}/evals`),
    venv: abs(rel.venv),
    policyDir: (version: number) => abs(rel.policyDir(version)),
    policyEntry: (version: number) => abs(rel.policyEntry(version)),
    notes: (version: number) => abs(rel.notes(version)),
    stateDir: (version: number) => path.join(abs(rel.state), `v${version}`),
  };
}

export type LiveLayout = ReturnType<typeof liveLayout>;

/** Highest `<policyDir>/v<N>` folder that exists (0 when none). */
export function highestPolicyFolder(workspace: string, policyDir?: string | null): number {
  const dir = path.join(workspace, ...normalizePolicyDir(policyDir).split('/'));
  let max = 0;
  try {
    for (const name of fs.readdirSync(dir)) {
      const m = /^v(\d{1,6})$/.exec(name);
      if (m) max = Math.max(max, Number(m[1]));
    }
  } catch {
    /* no policies yet */
  }
  return max;
}

// ───────────────────────────── harness location ─────────────────────────────

const harnessDirCache = new Map<LiveRuntime, string | null>();

function moduleDir(): string | null {
  try {
    return path.dirname(fileURLToPath(import.meta.url));
  } catch {
    return null;
  }
}

/**
 * Folder with the harness scripts: `<repo>/python/localclaude_live` (python) or `<repo>/resources/live-node` (node),
 * found by walking up from this module (source or bundle) and from the working directory.
 */
export function resolveHarnessDir(runtime: LiveRuntime, startDirs?: readonly string[]): string | null {
  if (!startDirs && harnessDirCache.has(runtime)) return harnessDirCache.get(runtime) ?? null;
  const starts = startDirs ? [...startDirs] : [moduleDir(), process.cwd()].filter((d): d is string => !!d);
  const rel = runtime === 'node' ? ['resources', 'live-node'] : ['python', 'localclaude_live'];
  const marker = runtime === 'node' ? 'runner.mjs' : 'runner.py';
  let found: string | null = null;
  for (const start of starts) {
    let dir = path.resolve(start);
    for (;;) {
      const candidate = path.join(dir, ...rel);
      if (fs.existsSync(path.join(candidate, marker))) {
        found = candidate;
        break;
      }
      const parent = path.dirname(dir);
      if (parent === dir) break;
      dir = parent;
    }
    if (found) break;
  }
  if (!startDirs) harnessDirCache.set(runtime, found);
  return found;
}

export function harnessScript(runtime: LiveRuntime, tool: HarnessTool): string {
  const dir = resolveHarnessDir(runtime);
  if (!dir) {
    throw new LiveHarnessError(
      runtime === 'node'
        ? 'The Node live harness (resources/live-node) was not found next to Somnus AI DevTool.'
        : 'The Python live harness (python/localclaude_live) was not found next to Somnus AI DevTool.',
    );
  }
  return path.join(dir, `${tool}.${runtime === 'node' ? 'mjs' : 'py'}`);
}

/** Absolute path of an engine-owned harness asset (helper module or reward template) for a runtime. */
export function harnessAsset(runtime: LiveRuntime, asset: HarnessAsset): string {
  const dir = resolveHarnessDir(runtime);
  if (!dir) {
    throw new LiveHarnessError(
      runtime === 'node'
        ? 'The Node live harness (resources/live-node) was not found next to Somnus AI DevTool.'
        : 'The Python live harness (python/localclaude_live) was not found next to Somnus AI DevTool.',
    );
  }
  return path.join(dir, `${asset}.${runtime === 'node' ? 'mjs' : 'py'}`);
}

// ───────────────────────────── interpreters ─────────────────────────────

export interface Interpreter {
  runtime: LiveRuntime;
  file: string;
  /** arguments before the script path (e.g. ["-3.11"] for the py launcher) */
  args: string[];
  /** e.g. "Python 3.11.9 (workspace venv)" */
  description: string;
  /** extra environment for this interpreter */
  env: Record<string, string>;
}

const MIN_PYTHON: [number, number] = [3, 10];
let systemPython: Promise<Interpreter | null> | null = null;

function probeVersion(file: string, args: string[]): Promise<string | null> {
  return new Promise((resolve) => {
    try {
      execFile(
        file,
        [...args, '-c', 'import sys;print("%d.%d.%d" % sys.version_info[:3])'],
        { windowsHide: true, timeout: 15_000, encoding: 'utf8' },
        (err, stdout) => {
          if (err) return resolve(null);
          const m = /(\d+)\.(\d+)\.(\d+)/.exec(String(stdout));
          resolve(m ? m[0] : null);
        },
      );
    } catch {
      resolve(null);
    }
  });
}

function versionOk(version: string | null): boolean {
  if (!version) return false;
  const [major, minor] = version.split('.').map(Number);
  return major > MIN_PYTHON[0] || (major === MIN_PYTHON[0] && minor >= MIN_PYTHON[1]);
}

async function findSystemPython(): Promise<Interpreter | null> {
  const candidates: { file: string; args: string[] }[] = [];
  const override = process.env.LOCALCLAUDE_LIVE_PYTHON?.trim();
  if (override) candidates.push({ file: override, args: [] });
  if (process.platform === 'win32') {
    candidates.push({ file: 'py', args: ['-3'] });
    for (const v of ['3.13', '3.12', '3.11', '3.10']) candidates.push({ file: 'py', args: [`-${v}`] });
    candidates.push({ file: 'python', args: [] }, { file: 'python3', args: [] });
  } else {
    candidates.push({ file: 'python3', args: [] }, { file: 'python', args: [] });
  }
  for (const c of candidates) {
    const version = await probeVersion(c.file, c.args);
    if (versionOk(version)) {
      return { runtime: 'python', file: c.file, args: c.args, description: `Python ${version}`, env: {} };
    }
  }
  return null;
}

export function venvPythonPath(venvDir: string): string {
  return process.platform === 'win32' ? path.join(venvDir, 'Scripts', 'python.exe') : path.join(venvDir, 'bin', 'python');
}

/**
 * The interpreter for a runtime: Python → the workspace venv (`.localclaude/live/.venv`) when it exists, else a system
 * Python ≥ 3.10 (cached); Node → this process's Node (Electron runs as Node via ELECTRON_RUN_AS_NODE).
 */
export async function resolveInterpreter(runtime: LiveRuntime, workspace: string): Promise<Interpreter> {
  if (runtime === 'node') {
    const override = process.env.LOCALCLAUDE_LIVE_NODE?.trim();
    const env: Record<string, string> = {};
    if (!override && process.versions.electron) env.ELECTRON_RUN_AS_NODE = '1';
    return { runtime, file: override || process.execPath, args: [], description: `Node ${process.versions.node}`, env };
  }
  const venvPython = venvPythonPath(liveLayout(workspace, 'python').venv);
  if (fs.existsSync(venvPython)) {
    return { runtime, file: venvPython, args: [], description: 'Python (workspace venv .localclaude/live/.venv)', env: {} };
  }
  systemPython ??= findSystemPython();
  const found = await systemPython;
  if (!found) {
    systemPython = null; // look again next time (the user may install Python meanwhile)
    throw new LiveHarnessError(
      'Python 3.10 or newer was not found. Install Python (https://www.python.org/downloads/) or switch the run to the Node runtime.',
    );
  }
  return found;
}

/** Environment for harness processes. */
export function harnessEnv(interpreter: Interpreter, extra: Record<string, string | undefined> = {}): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = {
    ...process.env,
    ...interpreter.env,
    PYTHONUNBUFFERED: '1',
    PYTHONIOENCODING: 'utf-8',
    PYTHONDONTWRITEBYTECODE: '1',
    NO_COLOR: '1',
    FORCE_COLOR: '0',
  };
  if (interpreter.runtime === 'python') {
    const harness = resolveHarnessDir('python');
    if (harness) {
      const root = path.dirname(harness);
      const existing = process.env.PYTHONPATH;
      env.PYTHONPATH = existing ? `${root}${path.delimiter}${existing}` : root;
    }
  }
  for (const [k, v] of Object.entries(extra)) {
    if (v === undefined) delete env[k];
    else env[k] = v;
  }
  return env;
}

function quoteArg(arg: string, shell: 'powershell' | 'cmd' | 'bash'): string {
  if (/^[A-Za-z0-9_\-./:\\=,]+$/.test(arg)) return arg;
  if (shell === 'powershell') return `'${arg.replace(/'/g, "''")}'`;
  if (shell === 'bash') return `'${arg.replace(/'/g, `'\\''`)}'`;
  return `"${arg.replace(/"/g, '""')}"`;
}

/** A copy-pasteable command line for the agent (in the user's configured shell). */
export function renderCommand(interpreter: Interpreter, script: string, args: readonly string[], shell: 'powershell' | 'cmd' | 'bash'): string {
  const exe = quoteArg(interpreter.file, shell);
  const parts = [exe, ...interpreter.args.map((a) => quoteArg(a, shell)), quoteArg(script, shell), ...args.map((a) => quoteArg(a, shell))];
  const line = parts.join(' ');
  const envPrefix = Object.entries(interpreter.env);
  if (shell === 'powershell') {
    const prefix = envPrefix.map(([k, v]) => `$env:${k}='${v}'; `).join('');
    return `${prefix}${exe.startsWith("'") ? '& ' : ''}${line}`;
  }
  if (shell === 'bash') return `${envPrefix.map(([k, v]) => `${k}=${v} `).join('')}${line}`;
  return `${envPrefix.map(([k, v]) => `set ${k}=${v}&& `).join('')}${line}`;
}
