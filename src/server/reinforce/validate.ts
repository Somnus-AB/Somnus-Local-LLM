import os from 'node:os';
import path from 'node:path';
import type { Effort, GlobalSettings, ReinforceCheck, ReinforceConfig } from '../../shared/protocol';
import type { EnvironmentProcessSpec, LiveConfig, LiveFeedSource, ReinforceKind, RewardRule } from '../../shared/reinforce';
import { EFFORTS, MAX_CONTEXT_WINDOW, MIN_CONTEXT_WINDOW, pathKey } from '../config';
import { HttpError } from '../security';
import { resolveWorkspaceDir } from '../sessions/store';
import { cachedProtectedPids, checkCommandSafety } from '../tools/commandGuard';
import { isInside } from '../tools/paths';
import { sanitizeBaseFacts } from './live/base';
import { dataSourcesProblem, historySourcesProblem, sanitizeDataSources, sanitizeHistorySources } from './live/dataSources';

/** Validation & defaults for Reinforce configs (REST input and stored runs), goal and LIVE (SPEC-PHASE3 §9.1). */

/**
 * `autopilot` (SPEC-PHASE3.md §13) has no fixed default: it follows `yolo` — true when YOLO is on, for goal and live
 * runs alike (chat drafts, the wizards and stored runs written before the field existed all resolve this way), and it
 * is only ever effective together with YOLO: §13.1.1 relies on bypass builder / operator sessions (no permission
 * prompts, `ask_user` answered automatically), so `autopilot: true` with `yolo: false` normalizes to autopilot off —
 * the same rule the web client applies (`autopilot === true && yolo`).
 * `maxMinutes` (and the live `maxPolicyVersions`) default to null so an autopilot run has no silent stop condition.
 */
export const REINFORCE_DEFAULTS = {
  maxIterations: 8,
  maxMinutes: null as number | null,
  targetScore: 90,
  patience: 3,
  stepsPerIteration: 40,
  yolo: true,
  keepBest: true,
  /** §13.1.6: use the reward delay declared by the reward module */
  rewardDelayAuto: true,
  /** reset the paper budget whenever a new policy version takes over */
  resetBudgetOnNewChampion: true,
  /** §19: only the user changes the base; the run records proposals */
  baseLocked: true,
} as const;

export const REINFORCE_LIMITS = {
  maxChecks: 30,
  maxIterations: 100,
  maxMinutes: 7 * 24 * 60,
  maxPatience: 50,
  maxSteps: 1000,
  maxTextChars: 20_000,
  maxLabelChars: 200,
  maxCommandChars: 4000,
  maxModelChars: 300,
} as const;

export const LIVE_DEFAULTS = {
  intervalSeconds: 5,
  rewardMode: 'code' as LiveConfig['rewardMode'],
  rewardDelaySteps: 1,
  actionMode: 'shadow' as LiveConfig['actionMode'],
  policyKind: 'auto' as LiveConfig['policyKind'],
  runtime: 'python' as LiveConfig['runtime'],
  learnEveryObservations: 200 as number | null,
  learnEveryMinutes: 30 as number | null,
  evaluationWindow: 500,
  promoteMarginPct: 5,
  shadowChallenger: true,
  shadowObservations: 50,
  maxPolicyVersions: null as number | null,
  decisionTimeoutSeconds: 5,
  replaySpeed: 10,
} as const;

/** Kept in line with the live engine's own limits (reinforce/live/config.ts). */
export const LIVE_LIMITS = {
  minIntervalSeconds: 0.05,
  maxIntervalSeconds: 24 * 60 * 60,
  maxRules: 20,
  maxRuleChars: 1000,
  maxRewardDelaySteps: 1000,
  maxLearnEveryObservations: 10_000_000,
  maxLearnEveryMinutes: 7 * 24 * 60,
  minEvaluationWindow: 20,
  maxEvaluationWindow: 200_000,
  maxPromoteMarginPct: 1000,
  maxShadowObservations: 1_000_000,
  maxPolicyVersions: 10_000,
  maxDecisionTimeoutSeconds: 600,
  maxReplaySpeed: 1_000_000,
  maxHeaders: 50,
  maxMissionChars: 4000,
} as const;

export const CHECK_ID_RE = /^[A-Za-z0-9_-]{1,40}$/;
export const CHECK_KINDS: readonly ReinforceCheck['kind'][] = ['command', 'http', 'browser', 'judge'];
export const DEFAULT_JUDGE_RUBRIC = 'How well the result meets the goal and the success criteria.';
export const DEFAULT_BROWSER_RUBRIC = 'The page renders correctly without errors, looks polished and matches the goal.';

const FEED_KINDS: readonly LiveFeedSource['kind'][] = ['stream_command', 'poll_command', 'http', 'file', 'replay', 'agent_built'];
const REWARD_MODES: readonly LiveConfig['rewardMode'][] = ['code', 'judge', 'hybrid'];
const ACTION_MODES: readonly LiveConfig['actionMode'][] = ['shadow', 'live'];
const POLICY_KINDS: readonly LiveConfig['policyKind'][] = ['auto', 'code', 'ml', 'llm'];
const RUNTIMES: readonly LiveConfig['runtime'][] = ['python', 'node'];
const DATA_FORMATS = ['jsonl', 'csv'] as const;
const JSON_PATH_RE = /^[A-Za-z0-9_$-]+(?:\[\d+\])*(?:\.[A-Za-z0-9_$-]+(?:\[\d+\])*)*$/;
const HEADER_NAME_RE = /^[!#$%&'*+.^_`|~0-9A-Za-z-]{1,100}$/;

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function fail(message: string): never {
  throw new HttpError(400, message);
}

/** Refuses folders where `git init` + `git add -A` would be destructive or absurd (drive roots, home, Windows). */
export function assertSafeWorkspace(dir: string): void {
  const resolved = path.resolve(dir);
  if (path.parse(resolved).root === resolved) {
    fail(`Choose a project folder, not the drive root (${resolved}).`);
  }
  if (pathKey(resolved) === pathKey(os.homedir())) {
    fail('Choose a project folder, not your whole user folder.');
  }
  const systemRoot = process.platform === 'win32' ? process.env.SystemRoot || process.env.windir : null;
  if (systemRoot) {
    const key = pathKey(resolved);
    const sys = pathKey(systemRoot);
    if (key === sys || key.startsWith(sys + path.sep)) fail('Choose a project folder outside the Windows folder.');
  }
}

function text(value: unknown, field: string, maxChars: number = REINFORCE_LIMITS.maxTextChars): string {
  if (value === undefined || value === null) return '';
  if (typeof value !== 'string') fail(`${field} must be a string.`);
  const t = value.trim();
  if (t.length > maxChars) fail(`${field} is too long (at most ${maxChars} characters).`);
  return t;
}

function optionalText(value: unknown, field: string, maxChars: number): string | null {
  const t = text(value, field, maxChars);
  return t ? t : null;
}

function int(value: unknown, field: string, min: number, max: number, fallback: number): number {
  if (value === undefined || value === null || value === '') return fallback;
  const n = typeof value === 'string' ? Number(value) : value;
  if (typeof n !== 'number' || !Number.isFinite(n) || !Number.isInteger(n) || n < min || n > max) {
    fail(`${field} must be a whole number between ${min} and ${max}.`);
  }
  return n;
}

function optionalInt(value: unknown, field: string, min: number, max: number, fallback: number | null): number | null {
  if (value === undefined) return fallback;
  if (value === null || value === '') return null;
  return int(value, field, min, max, 0);
}

function number(value: unknown, field: string, min: number, max: number, fallback: number): number {
  if (value === undefined || value === null || value === '') return fallback;
  const n = typeof value === 'string' ? Number(value) : value;
  if (typeof n !== 'number' || !Number.isFinite(n) || n < min || n > max) fail(`${field} must be a number between ${min} and ${max}.`);
  return n;
}

function optionalNumber(value: unknown, field: string, min: number, max: number, fallback: number | null): number | null {
  if (value === undefined) return fallback;
  if (value === null || value === '') return null;
  return number(value, field, min, max, 0);
}

/** A finite number > 0 (with `integer`: a whole number ≥ 1) or null; null / undefined / '' → null. */
function positiveOrNull(value: unknown, field: string, integer = false): number | null {
  if (value === undefined || value === null || value === '') return null;
  const n = typeof value === 'string' ? Number(value) : value;
  if (typeof n !== 'number' || !Number.isFinite(n) || n <= 0 || (integer && !Number.isInteger(n))) {
    fail(`${field} must be ${integer ? 'a whole number of at least 1' : 'a number greater than 0'} (or empty).`);
  }
  return n;
}

/** §19 base facts: null / undefined → null (none yet); a list keeps its usable entries (invalid ones are dropped). */
function baseFactsValue(value: unknown, field: string): LiveConfig['baseFacts'] {
  if (value === undefined || value === null) return null;
  if (!Array.isArray(value)) fail(`${field} must be a list of facts, e.g. [{"text": "One round lasts 300 s.", "source": "you"}].`);
  return sanitizeBaseFacts(value);
}

/** §21.1 data sources: null / undefined → null; a list is checked strictly, then stored in its canonical shape. */
function dataSourcesValue(value: unknown, field: string): LiveConfig['dataSources'] {
  if (value === undefined || value === null) return null;
  const problem = dataSourcesProblem(value);
  if (problem) fail(`${field}: ${problem}`);
  return sanitizeDataSources(value);
}

/** §21.2 old data: null / undefined → null; paths are not checked for existence here. */
function historyValue(value: unknown, field: string): LiveConfig['history'] {
  if (value === undefined || value === null) return null;
  const problem = historySourcesProblem(value);
  if (problem) fail(`${field}: ${problem}`);
  return sanitizeHistorySources(value);
}

function bool(value: unknown, field: string, fallback: boolean): boolean {
  if (value === undefined || value === null) return fallback;
  if (typeof value !== 'boolean') fail(`${field} must be true or false.`);
  return value;
}

function oneOf<T extends string>(value: unknown, field: string, allowed: readonly T[], fallback: T): T {
  if (value === undefined || value === null || value === '') return fallback;
  if (typeof value !== 'string' || !(allowed as readonly string[]).includes(value)) fail(`${field} must be one of ${allowed.join(', ')}.`);
  return value as T;
}

/** http(s) URL, file: URL, or a URL containing the `{appUrl}` placeholder. */
function checkUrl(value: string, field: string): string {
  const probe = value.replace(/\{appUrl\}/g, 'http://localhost');
  let parsed: URL;
  try {
    parsed = new URL(probe);
  } catch {
    return fail(`${field} must be a URL such as "{appUrl}/" or "http://localhost:5173".`);
  }
  if (!['http:', 'https:', 'file:'].includes(parsed.protocol)) fail(`${field} must be an http(s) or file URL.`);
  return value;
}

function regexPattern(value: string | null, field: string): string | null {
  if (!value) return null;
  const m = /^\/([\s\S]+)\/([a-z]*)$/.exec(value);
  if (m) {
    try {
      new RegExp(m[1], m[2].replace(/[gy]/g, ''));
    } catch (err) {
      fail(`${field} is not a valid regular expression: ${(err as Error).message}`);
    }
  }
  return value;
}

function uniqueId(wanted: unknown, index: number, used: Set<string>, prefix = 'c'): string {
  let id = typeof wanted === 'string' && CHECK_ID_RE.test(wanted.trim()) ? wanted.trim() : `${prefix}${index + 1}`;
  if (used.has(id)) {
    let n = 2;
    while (used.has(`${id}-${n}`)) n++;
    id = `${id}-${n}`;
  }
  used.add(id);
  return id;
}

/** Validates a checks list (HttpError 400). Ids are kept when valid & unique, otherwise generated. */
export function normalizeChecks(input: unknown): ReinforceCheck[] {
  if (input === undefined || input === null) return [];
  if (!Array.isArray(input)) fail('config.checks must be a list.');
  if (input.length > REINFORCE_LIMITS.maxChecks) fail(`At most ${REINFORCE_LIMITS.maxChecks} checks are allowed.`);
  const used = new Set<string>();
  return input.map((raw, i) => {
    const f = `config.checks[${i}]`;
    if (!isPlainObject(raw)) fail(`${f} must be an object.`);
    const kind = raw.kind;
    if (typeof kind !== 'string' || !(CHECK_KINDS as readonly string[]).includes(kind)) {
      fail(`${f}.kind must be one of ${CHECK_KINDS.join(', ')}.`);
    }
    const k = kind as ReinforceCheck['kind'];
    let weight = 1;
    if (raw.weight !== undefined && raw.weight !== null && raw.weight !== '') {
      const w = typeof raw.weight === 'string' ? Number(raw.weight) : raw.weight;
      if (typeof w !== 'number' || !Number.isFinite(w) || w < 0 || w > 100) fail(`${f}.weight must be a number between 0 and 100.`);
      weight = w;
    }
    const check: ReinforceCheck = { id: uniqueId(raw.id, i, used), kind: k, label: '', weight };
    if (k === 'command') {
      const command = text(raw.command, `${f}.command`, REINFORCE_LIMITS.maxCommandChars);
      if (!command) fail(`${f}.command is required for a command check (e.g. "npm test").`);
      check.command = command;
    }
    if (k === 'http' || k === 'browser') {
      const url = text(raw.url, `${f}.url`, 4000);
      if (!url) fail(`${f}.url is required for ${k === 'http' ? 'an http' : 'a browser'} check (e.g. "{appUrl}/").`);
      check.url = checkUrl(url, `${f}.url`);
    }
    if (k === 'http') check.expectStatus = int(raw.expectStatus, `${f}.expectStatus`, 100, 599, 200);
    if (k === 'judge' || k === 'browser') {
      const rubric = text(raw.rubric, `${f}.rubric`);
      check.rubric = rubric || (k === 'judge' ? DEFAULT_JUDGE_RUBRIC : DEFAULT_BROWSER_RUBRIC);
    }
    const label = text(raw.label, `${f}.label`, REINFORCE_LIMITS.maxLabelChars);
    check.label =
      label ||
      (k === 'command'
        ? check.command!.slice(0, REINFORCE_LIMITS.maxLabelChars)
        : k === 'http'
          ? `GET ${check.url}`.slice(0, REINFORCE_LIMITS.maxLabelChars)
          : k === 'browser'
            ? `Looks right at ${check.url}`.slice(0, REINFORCE_LIMITS.maxLabelChars)
            : 'Meets the goal');
    return check;
  });
}

/** Keeps only the checks that validate (used for model suggestions, where one bad check must not discard the rest). */
export function normalizeChecksLenient(input: unknown): ReinforceCheck[] {
  if (!Array.isArray(input)) return [];
  const valid: unknown[] = [];
  for (const raw of input.slice(0, REINFORCE_LIMITS.maxChecks)) {
    try {
      normalizeChecks([raw]);
      valid.push(raw);
    } catch {
      /* drop the invalid check */
    }
  }
  return normalizeChecks(valid);
}

// ───────────────────────────── managed environment (strict, SPEC-PHASE3 §11.2) ─────────────────────────────

export const ENVIRONMENT_LIMITS = {
  maxProcesses: 10,
  minReadyTimeoutSeconds: 5,
  maxReadyTimeoutSeconds: 600,
  defaultReadyTimeoutSeconds: 60,
  maxNameChars: 100,
} as const;

const LOOPBACK_HOSTS = new Set(['127.0.0.1', 'localhost', '[::1]', '::1']);

/** True for http(s) URLs on this machine (127.x.x.x, localhost, ::1). */
export function isLoopbackHttpUrl(value: string): boolean {
  let parsed: URL;
  try {
    parsed = new URL(value);
  } catch {
    return false;
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return false;
  const host = parsed.hostname.toLowerCase();
  return LOOPBACK_HOSTS.has(host) || /^127(?:\.\d{1,3}){3}$/.test(host);
}

function slugId(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 40);
}

/**
 * Workspace-relative working directory (forward slashes, null = the workspace root). Absolute paths are accepted when
 * they lie inside the workspace. Without a workspace (a draft) only relative paths that stay inside are accepted.
 */
function environmentCwd(value: unknown, field: string, workspace: string): string | null {
  const raw = text(value, field, 1000);
  if (!raw || raw === '.' || raw === './') return null;
  if (workspace) {
    const abs = path.resolve(workspace, raw);
    if (!isInside(workspace, abs)) fail(`${field} must be a folder inside the project folder.`);
    const rel = path.relative(path.resolve(workspace), abs).split(path.sep).join('/');
    return rel === '' ? null : rel;
  }
  if (path.isAbsolute(raw) || path.win32.isAbsolute(raw)) fail(`${field} must be relative to the project folder.`);
  const normalized = path.posix.normalize(raw.replace(/\\/g, '/'));
  if (normalized === '..' || normalized.startsWith('../')) fail(`${field} must be a folder inside the project folder.`);
  return normalized === '.' ? null : normalized.replace(/\/+$/, '');
}

/** The shell the command guard parses environment commands with when the caller gives none. */
export function defaultGuardShell(): GlobalSettings['shell'] {
  return process.platform === 'win32' ? 'powershell' : 'bash';
}

export interface EnvironmentValidationOptions {
  /** shell for the command guard of buildCommand (default: the platform shell) */
  shell?: GlobalSettings['shell'];
}

/**
 * Validates the managed environment processes (HttpError 400): unique ids (derived from the name when missing),
 * non-empty names and commands, cwd inside the workspace, loopback http(s) ready URLs, ready timeouts of 5–600 s,
 * and (§14.2) an optional single-line `buildCommand` that passes the command guard plus the `hotReload` flag.
 */
export function normalizeEnvironment(
  input: unknown,
  workspace: string,
  field = 'config.environment',
  opts: EnvironmentValidationOptions = {},
): EnvironmentProcessSpec[] {
  if (input === undefined || input === null) return [];
  if (!Array.isArray(input)) fail(`${field} must be a list of processes.`);
  if (input.length > ENVIRONMENT_LIMITS.maxProcesses) fail(`At most ${ENVIRONMENT_LIMITS.maxProcesses} environment processes are allowed.`);
  const used = new Set<string>();
  const shell = opts.shell ?? defaultGuardShell();
  return input.map((raw, i) => {
    const f = `${field}[${i}]`;
    if (!isPlainObject(raw)) fail(`${f} must be an object.`);
    const command = text(raw.command, `${f}.command`, REINFORCE_LIMITS.maxCommandChars);
    if (!command) fail(`${f}.command is required (e.g. "npm start").`);
    if (/[\r\n]/.test(command)) fail(`${f}.command must be a single line.`);
    const buildCommand = optionalText(raw.buildCommand, `${f}.buildCommand`, REINFORCE_LIMITS.maxCommandChars);
    if (buildCommand) {
      if (/[\r\n]/.test(buildCommand)) fail(`${f}.buildCommand must be a single line.`);
      const guard = checkCommandSafety(buildCommand, { shell, protectedPids: cachedProtectedPids() });
      if (!guard.ok) fail(`${f}.buildCommand was refused: ${guard.reason}`);
    }
    const name = text(raw.name, `${f}.name`, ENVIRONMENT_LIMITS.maxNameChars).replace(/\s+/g, ' ');
    if (!name) fail(`${f}.name is required (e.g. "desk").`);
    let id: string;
    if (raw.id !== undefined && raw.id !== null && raw.id !== '') {
      if (typeof raw.id !== 'string' || !CHECK_ID_RE.test(raw.id.trim())) fail(`${f}.id must use letters, digits, - or _ (at most 40 characters).`);
      id = raw.id.trim();
      if (used.has(id)) fail(`${f}.id "${id}" is used twice — every process needs its own id.`);
    } else {
      id = slugId(name) || `p${i + 1}`;
      if (used.has(id)) {
        let n = 2;
        while (used.has(`${id}-${n}`)) n++;
        id = `${id}-${n}`;
      }
    }
    used.add(id);
    const readyUrl = optionalText(raw.readyUrl, `${f}.readyUrl`, 2000);
    if (readyUrl && !isLoopbackHttpUrl(readyUrl)) {
      fail(`${f}.readyUrl must be an http(s) URL on this machine, e.g. "http://127.0.0.1:8787/".`);
    }
    return {
      id,
      name,
      command,
      cwd: environmentCwd(raw.cwd, `${f}.cwd`, workspace),
      readyUrl,
      readyPattern: regexPattern(optionalText(raw.readyPattern, `${f}.readyPattern`, 500), `${f}.readyPattern`),
      readyTimeoutSeconds: int(
        raw.readyTimeoutSeconds,
        `${f}.readyTimeoutSeconds`,
        ENVIRONMENT_LIMITS.minReadyTimeoutSeconds,
        ENVIRONMENT_LIMITS.maxReadyTimeoutSeconds,
        ENVIRONMENT_LIMITS.defaultReadyTimeoutSeconds,
      ),
      restartOnExit: bool(raw.restartOnExit, `${f}.restartOnExit`, true),
      keepRunningWhenPaused: bool(raw.keepRunningWhenPaused, `${f}.keepRunningWhenPaused`, true),
      buildCommand,
      hotReload: bool(raw.hotReload, `${f}.hotReload`, false),
    };
  });
}

/** Stored environment specs: every entry that still validates is kept (no throws); an unsafe buildCommand is dropped. */
export function sanitizeStoredEnvironment(raw: unknown, workspace: string): EnvironmentProcessSpec[] {
  if (!Array.isArray(raw)) return [];
  const kept: unknown[] = [];
  for (const item of raw.slice(0, ENVIRONMENT_LIMITS.maxProcesses)) {
    try {
      normalizeEnvironment([...kept, item], workspace);
      kept.push(item);
    } catch {
      if (isPlainObject(item) && item.buildCommand) {
        try {
          const withoutBuild = { ...item, buildCommand: null };
          normalizeEnvironment([...kept, withoutBuild], workspace);
          kept.push(withoutBuild);
        } catch {
          /* drop the invalid entry */
        }
      }
    }
  }
  try {
    return normalizeEnvironment(kept, workspace);
  } catch {
    return [];
  }
}

/** Workspace-relative policy folder (forward slashes), or null for the default. */
function policyDirValue(value: unknown, field: string): string | null {
  const raw = optionalText(value, field, 500);
  if (!raw) return null;
  if (path.isAbsolute(raw) || path.win32.isAbsolute(raw)) fail(`${field} must be relative to the project folder (e.g. "rl/models").`);
  const normalized = path.posix.normalize(raw.replace(/\\/g, '/')).replace(/\/+$/, '');
  if (!normalized || normalized === '.' || normalized === '..' || normalized.startsWith('../')) fail(`${field} must be a folder inside the project folder.`);
  return normalized;
}

function sourceTagTemplateValue(value: unknown, field: string): string | null {
  const raw = optionalText(value, field, 200);
  if (!raw) return null;
  if (/[\r\n]/.test(raw)) fail(`${field} must be a single line.`);
  return raw;
}

// ───────────────────────────── LIVE (strict) ─────────────────────────────

/**
 * §14.1: who wrote a rule. Rules the run derived keep `source: 'derived'` only while their sign, description and
 * definition are unchanged (a weight tweak keeps the DERIVED badge); anything new or edited is the user's — input
 * never gets to claim 'derived' by itself, that only the engine sets.
 */
function ruleSourceOf(next: Pick<RewardRule, 'sign' | 'description' | 'definition'>, previous: RewardRule | undefined): 'user' | 'derived' {
  if (!previous || previous.source !== 'derived') return 'user';
  const same = previous.sign === next.sign && previous.description === next.description && (previous.definition ?? null) === (next.definition ?? null);
  return same ? 'derived' : 'user';
}

/**
 * Validates reward rules (HttpError 400). Ids are kept when valid & unique, otherwise generated (r1, r2, …). An empty
 * list is valid (§14.1: the run derives its rules). `previous` (the rules in force before a PATCH) decides the
 * `source` of every rule (see {@link ruleSourceOf}).
 */
export function normalizeRewardRules(input: unknown, field = 'config.live.rewardRules', previous: readonly RewardRule[] | null = null): RewardRule[] {
  if (input === undefined || input === null) return [];
  if (!Array.isArray(input)) fail(`${field} must be a list.`);
  if (input.length > LIVE_LIMITS.maxRules) fail(`At most ${LIVE_LIMITS.maxRules} reward rules are allowed.`);
  const used = new Set<string>();
  return input.map((raw, i) => {
    const f = `${field}[${i}]`;
    if (!isPlainObject(raw)) fail(`${f} must be an object.`);
    if (raw.sign !== '+' && raw.sign !== '-') fail(`${f}.sign must be "+" or "-".`);
    const description = text(raw.description, `${f}.description`, LIVE_LIMITS.maxRuleChars);
    if (!description) fail(`${f}.description is required (e.g. "the predicted direction was right").`);
    const definition = optionalText(raw.definition, `${f}.definition`, LIVE_LIMITS.maxRuleChars);
    const id = uniqueId(raw.id, i, used, 'r');
    const rule: RewardRule = {
      id,
      sign: raw.sign,
      description,
      weight: number(raw.weight, `${f}.weight`, 0, 100, 1),
      definition,
      source: 'user',
    };
    rule.source = ruleSourceOf(rule, previous?.find((p) => p.id === id));
    return rule;
  });
}

function formatField(value: unknown, field: string): 'jsonl' | 'csv' {
  return oneOf(value, field, DATA_FORMATS, 'jsonl');
}

/** Validates a LIVE feed source (HttpError 400). */
export function normalizeFeedSource(input: unknown, field = 'config.live.feed'): LiveFeedSource {
  if (!isPlainObject(input)) fail(`${field} must be an object.`);
  const kind = input.kind;
  if (typeof kind !== 'string' || !(FEED_KINDS as readonly string[]).includes(kind)) {
    fail(`${field}.kind must be one of ${FEED_KINDS.join(', ')}.`);
  }
  switch (kind as LiveFeedSource['kind']) {
    case 'stream_command':
    case 'poll_command': {
      const command = text(input.command, `${field}.command`, REINFORCE_LIMITS.maxCommandChars);
      if (!command) fail(`${field}.command is required (e.g. "python feed.py").`);
      return { kind: kind as 'stream_command' | 'poll_command', command };
    }
    case 'http': {
      const url = text(input.url, `${field}.url`, 4000);
      let parsed: URL | null = null;
      try {
        parsed = new URL(url);
      } catch {
        parsed = null;
      }
      if (!parsed || (parsed.protocol !== 'http:' && parsed.protocol !== 'https:')) fail(`${field}.url must be an http(s) URL.`);
      const method = oneOf(input.method, `${field}.method`, ['GET', 'POST'] as const, 'GET');
      const headers: Record<string, string> = {};
      if (input.headers !== undefined && input.headers !== null) {
        if (!isPlainObject(input.headers)) fail(`${field}.headers must be an object of header names to values.`);
        const entries = Object.entries(input.headers);
        if (entries.length > LIVE_LIMITS.maxHeaders) fail(`${field}.headers: at most ${LIVE_LIMITS.maxHeaders} headers.`);
        for (const [name, value] of entries) {
          if (!HEADER_NAME_RE.test(name)) fail(`${field}.headers: "${name}" is not a valid header name.`);
          if (typeof value !== 'string' || value.length > 8000 || /[\r\n]/.test(value)) {
            fail(`${field}.headers["${name}"] must be a single-line string.`);
          }
          headers[name] = value;
        }
      }
      const body = input.body === undefined || input.body === null ? null : text(input.body, `${field}.body`, 100_000) || null;
      const jsonPath = optionalText(input.jsonPath, `${field}.jsonPath`, 500);
      if (jsonPath && !JSON_PATH_RE.test(jsonPath)) fail(`${field}.jsonPath must be a dot path such as "data.price" or "items[0].value".`);
      return { kind: 'http', url, method, headers, body: method === 'GET' ? null : body, jsonPath };
    }
    case 'file': {
      const p = text(input.path, `${field}.path`, 4000);
      if (!p) fail(`${field}.path is required.`);
      return { kind: 'file', path: p, format: formatField(input.format, `${field}.format`) };
    }
    case 'replay': {
      const p = text(input.path, `${field}.path`, 4000);
      if (!p) fail(`${field}.path is required.`);
      return {
        kind: 'replay',
        path: p,
        format: formatField(input.format, `${field}.format`),
        speed: number(input.speed, `${field}.speed`, 0, LIVE_LIMITS.maxReplaySpeed, LIVE_DEFAULTS.replaySpeed),
      };
    }
    default: {
      const description = text(input.description, `${field}.description`);
      if (!description) fail(`${field}.description is required: describe where the data comes from.`);
      return { kind: 'agent_built', description };
    }
  }
}

/** Validates a LIVE config (merged over `base` for PATCH). Throws HttpError(400). */
export function normalizeLiveConfig(input: unknown, base: LiveConfig | null = null, fallbackObjective = ''): LiveConfig {
  if (input !== undefined && input !== null && !isPlainObject(input)) fail('config.live must be an object.');
  const raw: Record<string, unknown> = { ...(base ?? {}), ...((input as Record<string, unknown> | null | undefined) ?? {}) };
  const objective = text(raw.objective, 'config.live.objective') || fallbackObjective.trim();
  if (!objective) fail('Describe what the run should learn to do best (config.live.objective).');
  if (raw.feed === undefined || raw.feed === null) fail('Choose where the data comes from (config.live.feed).');
  const f = 'config.live';
  const policyDir = policyDirValue(raw.policyDir, `${f}.policyDir`);
  const sourceTagTemplate = sourceTagTemplateValue(raw.sourceTagTemplate, `${f}.sourceTagTemplate`);
  const live: LiveConfig = {
    objective,
    feed: normalizeFeedSource(raw.feed),
    intervalSeconds: number(raw.intervalSeconds, `${f}.intervalSeconds`, LIVE_LIMITS.minIntervalSeconds, LIVE_LIMITS.maxIntervalSeconds, LIVE_DEFAULTS.intervalSeconds),
    rewardRules: normalizeRewardRules(raw.rewardRules, `${f}.rewardRules`, base?.rewardRules ?? null),
    rewardMode: oneOf(raw.rewardMode, `${f}.rewardMode`, REWARD_MODES, LIVE_DEFAULTS.rewardMode),
    rewardDelaySteps: int(raw.rewardDelaySteps, `${f}.rewardDelaySteps`, 0, LIVE_LIMITS.maxRewardDelaySteps, LIVE_DEFAULTS.rewardDelaySteps),
    actionMode: oneOf(raw.actionMode, `${f}.actionMode`, ACTION_MODES, LIVE_DEFAULTS.actionMode),
    policyKind: oneOf(raw.policyKind, `${f}.policyKind`, POLICY_KINDS, LIVE_DEFAULTS.policyKind),
    policyModel: optionalText(raw.policyModel, `${f}.policyModel`, REINFORCE_LIMITS.maxModelChars),
    runtime: oneOf(raw.runtime, `${f}.runtime`, RUNTIMES, LIVE_DEFAULTS.runtime),
    learnEveryObservations: optionalInt(raw.learnEveryObservations, `${f}.learnEveryObservations`, 1, LIVE_LIMITS.maxLearnEveryObservations, LIVE_DEFAULTS.learnEveryObservations),
    learnEveryMinutes: optionalNumber(raw.learnEveryMinutes, `${f}.learnEveryMinutes`, 0.1, LIVE_LIMITS.maxLearnEveryMinutes, LIVE_DEFAULTS.learnEveryMinutes),
    // §22.2: reviews after N settled bets / market checks every M bets (absent = default by objective, null = off)
    ...tradeCounts(raw, f, true),
    evaluationWindow: int(raw.evaluationWindow, `${f}.evaluationWindow`, LIVE_LIMITS.minEvaluationWindow, LIVE_LIMITS.maxEvaluationWindow, LIVE_DEFAULTS.evaluationWindow),
    promoteMarginPct: number(raw.promoteMarginPct, `${f}.promoteMarginPct`, 0, LIVE_LIMITS.maxPromoteMarginPct, LIVE_DEFAULTS.promoteMarginPct),
    shadowChallenger: bool(raw.shadowChallenger, `${f}.shadowChallenger`, LIVE_DEFAULTS.shadowChallenger),
    shadowObservations: int(raw.shadowObservations, `${f}.shadowObservations`, 1, LIVE_LIMITS.maxShadowObservations, LIVE_DEFAULTS.shadowObservations),
    maxPolicyVersions: optionalInt(raw.maxPolicyVersions, `${f}.maxPolicyVersions`, 1, LIVE_LIMITS.maxPolicyVersions, LIVE_DEFAULTS.maxPolicyVersions),
    decisionTimeoutSeconds: number(raw.decisionTimeoutSeconds, `${f}.decisionTimeoutSeconds`, 0.1, LIVE_LIMITS.maxDecisionTimeoutSeconds, LIVE_DEFAULTS.decisionTimeoutSeconds),
    rewardDelayAuto: bool(raw.rewardDelayAuto, `${f}.rewardDelayAuto`, REINFORCE_DEFAULTS.rewardDelayAuto),
    mission: optionalText(raw.mission, `${f}.mission`, LIVE_LIMITS.maxMissionChars),
    episodeSeconds: positiveOrNull(raw.episodeSeconds, `${f}.episodeSeconds`),
    maxEntriesPerEpisode: positiveOrNull(raw.maxEntriesPerEpisode, `${f}.maxEntriesPerEpisode`, true),
    resetBudgetOnNewChampion: bool(raw.resetBudgetOnNewChampion, `${f}.resetBudgetOnNewChampion`, REINFORCE_DEFAULTS.resetBudgetOnNewChampion),
    budgetCash: positiveOrNull(raw.budgetCash, `${f}.budgetCash`),
    // §19: the run's base facts (invalid entries are dropped) and whether only the user changes the base
    baseFacts: baseFactsValue(raw.baseFacts, `${f}.baseFacts`),
    baseLocked: bool(raw.baseLocked, `${f}.baseLocked`, REINFORCE_DEFAULTS.baseLocked),
    // §21: extra data sources the engine polls and old data the run measures its evidence from
    dataSources: dataSourcesValue(raw.dataSources, `${f}.dataSources`),
    history: historyValue(raw.history, `${f}.history`),
  };
  if (policyDir) live.policyDir = policyDir;
  if (sourceTagTemplate) live.sourceTagTemplate = sourceTagTemplate;
  return live;
}

export function kindOf(config: Pick<ReinforceConfig, 'kind'>): ReinforceKind {
  return config.kind === 'live' ? 'live' : 'goal';
}

// ───────────────────────────── config (strict) ─────────────────────────────

/**
 * Validates a full config (merged over `base` for PATCH). Throws HttpError(400). The workspace must exist and be a
 * safe project folder. builderModel may be '' (a draft); {@link startProblem} reports it before a start.
 * LIVE configs (`kind: 'live'`) require `live`; `goal` mirrors `live.objective`.
 */
export function normalizeReinforceConfig(
  input: unknown,
  settings: GlobalSettings,
  base: ReinforceConfig | null = null,
  opts: { allowEmptyWorkspace?: boolean } = {},
): ReinforceConfig {
  if (!isPlainObject(input)) fail('config must be an object.');
  const raw: Record<string, unknown> = base ? { ...base, ...input } : input;
  const kind = oneOf(raw.kind, 'config.kind', ['goal', 'live'] as const, 'goal');
  if (base && kindOf(base) !== kind) fail('The kind of a run (goal or live) cannot be changed. Create a new run instead.');

  let live: LiveConfig | null = null;
  let goal = text(raw.goal, 'config.goal');
  if (kind === 'live') {
    const liveInput = base && isPlainObject(input) && input.live !== undefined ? input.live : raw.live;
    // An explicit new goal (without a new objective) renames the objective too.
    const objectiveFromGoal = isPlainObject(input) && typeof input.goal === 'string' && !(isPlainObject(input.live) && input.live.objective !== undefined)
      ? text(input.goal, 'config.goal')
      : '';
    const liveRaw = objectiveFromGoal && isPlainObject(liveInput) ? { ...liveInput, objective: objectiveFromGoal } : liveInput;
    live = normalizeLiveConfig(liveRaw, base?.live ?? null, goal);
    goal = live.objective;
  }
  if (!goal) fail('Describe the goal of the run (config.goal).');
  // Chat-drafted runs may not have a folder yet (SPEC-PHASE3 §10.1); startProblem reports it before a start.
  const noWorkspace = raw.workspace === undefined || raw.workspace === null || (typeof raw.workspace === 'string' && !raw.workspace.trim());
  let workspace = '';
  if (!(opts.allowEmptyWorkspace && noWorkspace)) {
    workspace = resolveWorkspaceDir(raw.workspace);
    assertSafeWorkspace(workspace);
  }

  const appUrl = optionalText(raw.appUrl, 'config.appUrl', 2000);
  if (appUrl) {
    let parsed: URL | null = null;
    try {
      parsed = new URL(appUrl);
    } catch {
      parsed = null;
    }
    if (!parsed || (parsed.protocol !== 'http:' && parsed.protocol !== 'https:')) {
      fail('config.appUrl must be an http(s) URL such as "http://localhost:5173".');
    }
  }

  const effort = raw.effort === undefined || raw.effort === null ? settings.defaultEffort : raw.effort;
  if (typeof effort !== 'string' || !(EFFORTS as readonly string[]).includes(effort)) {
    fail(`config.effort must be one of ${EFFORTS.join(', ')}.`);
  }

  let maxMinutes: number | null = null;
  if (raw.maxMinutes !== undefined && raw.maxMinutes !== null && raw.maxMinutes !== '') {
    const m = typeof raw.maxMinutes === 'string' ? Number(raw.maxMinutes) : raw.maxMinutes;
    if (typeof m !== 'number' || !Number.isFinite(m) || m <= 0 || m > REINFORCE_LIMITS.maxMinutes) {
      fail(`config.maxMinutes must be empty or a number of minutes between 1 and ${REINFORCE_LIMITS.maxMinutes}.`);
    }
    maxMinutes = Math.max(1, Math.round(m));
  }

  let targetScore: number = REINFORCE_DEFAULTS.targetScore;
  if (raw.targetScore !== undefined && raw.targetScore !== null && raw.targetScore !== '') {
    const t = typeof raw.targetScore === 'string' ? Number(raw.targetScore) : raw.targetScore;
    if (typeof t !== 'number' || !Number.isFinite(t) || t < 0 || t > 100) fail('config.targetScore must be between 0 and 100.');
    targetScore = Math.round(t * 10) / 10;
  }

  const builderModel = text(raw.builderModel, 'config.builderModel', REINFORCE_LIMITS.maxModelChars) || settings.defaultCodeModel || '';
  const yolo = bool(raw.yolo, 'config.yolo', REINFORCE_DEFAULTS.yolo);

  const config: ReinforceConfig = {
    kind,
    goal,
    workspace,
    successCriteria: text(raw.successCriteria, 'config.successCriteria'),
    checks: normalizeChecks(raw.checks),
    appStartCommand: optionalText(raw.appStartCommand, 'config.appStartCommand', REINFORCE_LIMITS.maxCommandChars),
    appUrl,
    appReadyPattern: regexPattern(optionalText(raw.appReadyPattern, 'config.appReadyPattern', 500), 'config.appReadyPattern'),
    builderModel,
    judgeModel: optionalText(raw.judgeModel, 'config.judgeModel', REINFORCE_LIMITS.maxModelChars),
    effort: effort as Effort,
    contextWindow: int(raw.contextWindow, 'config.contextWindow', MIN_CONTEXT_WINDOW, MAX_CONTEXT_WINDOW, settings.defaultContextWindow),
    maxIterations: int(raw.maxIterations, 'config.maxIterations', 1, REINFORCE_LIMITS.maxIterations, REINFORCE_DEFAULTS.maxIterations),
    maxMinutes,
    targetScore,
    patience: int(raw.patience, 'config.patience', 1, REINFORCE_LIMITS.maxPatience, REINFORCE_DEFAULTS.patience),
    stepsPerIteration: int(raw.stepsPerIteration, 'config.stepsPerIteration', 1, REINFORCE_LIMITS.maxSteps, REINFORCE_DEFAULTS.stepsPerIteration),
    yolo,
    keepBest: bool(raw.keepBest, 'config.keepBest', REINFORCE_DEFAULTS.keepBest),
    // §13: autopilot follows YOLO unless set explicitly (a hot field, both kinds) and is never on without YOLO —
    // §13.1.1 needs bypass sessions (no permission prompts, ask_user auto-answered), otherwise the run would still wait.
    autopilot: bool(raw.autopilot, 'config.autopilot', yolo) && yolo,
  };
  if (live) config.live = live;
  if (raw.libraryIds !== undefined && raw.libraryIds !== null) {
    const ids = raw.libraryIds;
    if (!Array.isArray(ids) || ids.length > 10 || ids.some((x) => typeof x !== 'string' || !x || x.length > 100)) {
      fail('config.libraryIds must be a list of at most 10 Library collection ids.');
    }
    if (ids.length) config.libraryIds = [...new Set(ids as string[])];
  }
  const environment = normalizeEnvironment(raw.environment, workspace, 'config.environment', { shell: settings.shell });
  if (environment.length) config.environment = environment;
  return config;
}

/** Why a run with this config can't start yet, or null. */
export function startProblem(config: ReinforceConfig): string | null {
  if (!config.goal.trim()) return 'Describe the goal of the run first.';
  if (!config.workspace.trim()) return 'Choose the project folder first.';
  if (!config.builderModel.trim()) return 'Choose a builder model first.';
  if (kindOf(config) === 'live') {
    if (!config.live) return 'Configure the live data feed first.';
    // §14.1: no rules is fine — the run derives them from the objective and the project at draft time or setup start
    if (config.live.policyKind === 'llm' && !(config.live.policyModel ?? '').trim()) return 'Choose the model the LLM policy should use.';
    return null;
  }
  if (!config.checks.length) return 'Add at least one check that scores the result (use Suggest checks).';
  return null;
}

/** The judge model (falls back to the builder model). */
export function judgeModelOf(config: ReinforceConfig): string {
  return (config.judgeModel ?? '').trim() || config.builderModel;
}

// ───────────────────────────── lenient (stored runs) ─────────────────────────────

const str = (v: unknown, d = ''): string => (typeof v === 'string' ? v : d);
const numIn = (v: unknown, min: number, max: number, d: number): number =>
  typeof v === 'number' && Number.isFinite(v) && v >= min && v <= max ? v : d;
const numInOrNull = (v: unknown, min: number, max: number, d: number | null): number | null =>
  v === null ? null : typeof v === 'number' && Number.isFinite(v) && v >= min && v <= max ? v : d;
const pick = <T extends string>(v: unknown, allowed: readonly T[], d: T): T =>
  typeof v === 'string' && (allowed as readonly string[]).includes(v) ? (v as T) : d;
/** A stored finite number > 0 (integer ≥ 1 with `integer`), else null. */
const positiveStored = (v: unknown, integer = false): number | null =>
  typeof v === 'number' && Number.isFinite(v) && v > 0 && (!integer || Number.isInteger(v)) ? v : null;

function sanitizeStoredFeed(raw: unknown): LiveFeedSource {
  try {
    return normalizeFeedSource(raw);
  } catch {
    const description = isPlainObject(raw) && typeof raw.description === 'string' && raw.description.trim() ? raw.description : 'Data feed (the stored feed settings were invalid — edit the run to fix them).';
    return { kind: 'agent_built', description };
  }
}

/** Best-effort LIVE config from a stored run file (no throws). */
export function sanitizeStoredLiveConfig(raw: unknown, fallbackObjective: string): LiveConfig {
  const r = isPlainObject(raw) ? raw : {};
  const used = new Set<string>();
  const rewardRules: RewardRule[] = Array.isArray(r.rewardRules)
    ? r.rewardRules
        .filter((x): x is Record<string, unknown> => isPlainObject(x) && (x.sign === '+' || x.sign === '-') && typeof x.description === 'string')
        .slice(0, LIVE_LIMITS.maxRules)
        .map((x, i) => ({
          id: uniqueId(x.id, i, used, 'r'),
          sign: x.sign as '+' | '-',
          description: x.description as string,
          weight: numIn(x.weight, 0, 100, 1),
          definition: typeof x.definition === 'string' && x.definition.trim() ? x.definition.trim().slice(0, LIVE_LIMITS.maxRuleChars) : null,
          source: x.source === 'derived' ? ('derived' as const) : ('user' as const),
        }))
    : [];
  return {
    objective: str(r.objective).trim() || fallbackObjective,
    feed: sanitizeStoredFeed(r.feed),
    intervalSeconds: numIn(r.intervalSeconds, LIVE_LIMITS.minIntervalSeconds, LIVE_LIMITS.maxIntervalSeconds, LIVE_DEFAULTS.intervalSeconds),
    rewardRules,
    rewardMode: pick(r.rewardMode, REWARD_MODES, LIVE_DEFAULTS.rewardMode),
    rewardDelaySteps: Math.floor(numIn(r.rewardDelaySteps, 0, LIVE_LIMITS.maxRewardDelaySteps, LIVE_DEFAULTS.rewardDelaySteps)),
    actionMode: pick(r.actionMode, ACTION_MODES, LIVE_DEFAULTS.actionMode),
    policyKind: pick(r.policyKind, POLICY_KINDS, LIVE_DEFAULTS.policyKind),
    policyModel: typeof r.policyModel === 'string' && r.policyModel ? r.policyModel : null,
    runtime: pick(r.runtime, RUNTIMES, LIVE_DEFAULTS.runtime),
    learnEveryObservations: numInOrNull(r.learnEveryObservations, 1, LIVE_LIMITS.maxLearnEveryObservations, LIVE_DEFAULTS.learnEveryObservations),
    learnEveryMinutes: numInOrNull(r.learnEveryMinutes, 0.1, LIVE_LIMITS.maxLearnEveryMinutes, LIVE_DEFAULTS.learnEveryMinutes),
    ...tradeCounts(r, 'live', false),
    evaluationWindow: Math.floor(numIn(r.evaluationWindow, LIVE_LIMITS.minEvaluationWindow, LIVE_LIMITS.maxEvaluationWindow, LIVE_DEFAULTS.evaluationWindow)),
    promoteMarginPct: numIn(r.promoteMarginPct, 0, LIVE_LIMITS.maxPromoteMarginPct, LIVE_DEFAULTS.promoteMarginPct),
    shadowChallenger: typeof r.shadowChallenger === 'boolean' ? r.shadowChallenger : LIVE_DEFAULTS.shadowChallenger,
    shadowObservations: Math.floor(numIn(r.shadowObservations, 1, LIVE_LIMITS.maxShadowObservations, LIVE_DEFAULTS.shadowObservations)),
    maxPolicyVersions: numInOrNull(r.maxPolicyVersions, 1, LIVE_LIMITS.maxPolicyVersions, LIVE_DEFAULTS.maxPolicyVersions),
    decisionTimeoutSeconds: numIn(r.decisionTimeoutSeconds, 0.1, LIVE_LIMITS.maxDecisionTimeoutSeconds, LIVE_DEFAULTS.decisionTimeoutSeconds),
    rewardDelayAuto: typeof r.rewardDelayAuto === 'boolean' ? r.rewardDelayAuto : REINFORCE_DEFAULTS.rewardDelayAuto,
    // a stored mission that is too long is clipped rather than lost
    mission: typeof r.mission === 'string' ? r.mission.trim().slice(0, LIVE_LIMITS.maxMissionChars) || null : null,
    episodeSeconds: positiveStored(r.episodeSeconds),
    maxEntriesPerEpisode: positiveStored(r.maxEntriesPerEpisode, true),
    resetBudgetOnNewChampion:
      typeof r.resetBudgetOnNewChampion === 'boolean' ? r.resetBudgetOnNewChampion : REINFORCE_DEFAULTS.resetBudgetOnNewChampion,
    budgetCash: positiveStored(r.budgetCash),
    baseFacts: sanitizeBaseFacts(r.baseFacts),
    baseLocked: typeof r.baseLocked === 'boolean' ? r.baseLocked : REINFORCE_DEFAULTS.baseLocked,
    dataSources: sanitizeDataSources(r.dataSources),
    history: sanitizeHistorySources(r.history),
    ...lenientLiveExtras(r),
  };
}

/** §22.2 learnEveryTrades / marketCheckEveryTrades: absent stays absent, null = off, else a whole number 1–1000 (strict: refused; stored: dropped) */
function tradeCounts(raw: Record<string, unknown>, f: string, strict: boolean): Pick<LiveConfig, 'learnEveryTrades' | 'marketCheckEveryTrades'> {
  const out: Pick<LiveConfig, 'learnEveryTrades' | 'marketCheckEveryTrades'> = {};
  for (const key of ['learnEveryTrades', 'marketCheckEveryTrades'] as const) {
    const v = raw[key];
    if (v === undefined) continue;
    if (v === null) {
      out[key] = null;
      continue;
    }
    const n = typeof v === 'string' && v.trim() ? Number(v) : v;
    if (typeof n === 'number' && Number.isInteger(n) && n >= 1 && n <= 1000) out[key] = n;
    else if (strict) fail(`${f}.${key} must be a whole number of bets from 1 to 1000, or null (off).`);
  }
  return out;
}

function lenientLiveExtras(r: Record<string, unknown>): Pick<LiveConfig, 'policyDir' | 'sourceTagTemplate'> {
  const out: Pick<LiveConfig, 'policyDir' | 'sourceTagTemplate'> = {};
  try {
    const dir = policyDirValue(r.policyDir, 'policyDir');
    if (dir) out.policyDir = dir;
  } catch {
    /* invalid stored value: default folder */
  }
  try {
    const tag = sourceTagTemplateValue(r.sourceTagTemplate, 'sourceTagTemplate');
    if (tag) out.sourceTagTemplate = tag;
  } catch {
    /* invalid stored value: default tag */
  }
  return out;
}

/**
 * Best-effort config from a stored run file (no file system checks). Null when goal/workspace are missing; an empty
 * workspace is kept (chat-drafted runs before a folder was chosen).
 */
export function sanitizeStoredConfig(raw: unknown): ReinforceConfig | null {
  if (!isPlainObject(raw) || typeof raw.workspace !== 'string' || typeof raw.goal !== 'string') return null;
  let checks: ReinforceCheck[] = [];
  if (Array.isArray(raw.checks)) {
    const used = new Set<string>();
    checks = raw.checks
      .filter((c): c is Record<string, unknown> => isPlainObject(c) && (CHECK_KINDS as readonly unknown[]).includes(c.kind))
      .map((c, i) => {
        const check: ReinforceCheck = {
          id: uniqueId(c.id, i, used),
          kind: c.kind as ReinforceCheck['kind'],
          label: str(c.label, `Check ${i + 1}`),
          weight: numIn(c.weight, 0, 100, 1),
        };
        if (typeof c.command === 'string') check.command = c.command;
        if (typeof c.url === 'string') check.url = c.url;
        if (typeof c.expectStatus === 'number') check.expectStatus = c.expectStatus;
        if (typeof c.rubric === 'string') check.rubric = c.rubric;
        return check;
      });
  }
  const nullableStr = (v: unknown): string | null => (typeof v === 'string' && v ? v : null);
  const kind: ReinforceKind = raw.kind === 'live' ? 'live' : 'goal';
  const config: ReinforceConfig = {
    kind,
    goal: raw.goal,
    workspace: raw.workspace,
    successCriteria: str(raw.successCriteria),
    checks,
    appStartCommand: nullableStr(raw.appStartCommand),
    appUrl: nullableStr(raw.appUrl),
    appReadyPattern: nullableStr(raw.appReadyPattern),
    builderModel: str(raw.builderModel),
    judgeModel: nullableStr(raw.judgeModel),
    effort: (EFFORTS as readonly unknown[]).includes(raw.effort) ? (raw.effort as Effort) : 'medium',
    contextWindow: Math.floor(numIn(raw.contextWindow, MIN_CONTEXT_WINDOW, MAX_CONTEXT_WINDOW, 32768)),
    maxIterations: Math.floor(numIn(raw.maxIterations, 1, REINFORCE_LIMITS.maxIterations, REINFORCE_DEFAULTS.maxIterations)),
    maxMinutes: typeof raw.maxMinutes === 'number' && raw.maxMinutes > 0 ? raw.maxMinutes : null,
    targetScore: numIn(raw.targetScore, 0, 100, REINFORCE_DEFAULTS.targetScore),
    patience: Math.floor(numIn(raw.patience, 1, REINFORCE_LIMITS.maxPatience, REINFORCE_DEFAULTS.patience)),
    stepsPerIteration: Math.floor(numIn(raw.stepsPerIteration, 1, REINFORCE_LIMITS.maxSteps, REINFORCE_DEFAULTS.stepsPerIteration)),
    yolo: typeof raw.yolo === 'boolean' ? raw.yolo : REINFORCE_DEFAULTS.yolo,
    keepBest: typeof raw.keepBest === 'boolean' ? raw.keepBest : REINFORCE_DEFAULTS.keepBest,
  };
  // Runs stored before §13 existed: autopilot only when YOLO was on (an explicit stored value wins, but autopilot is
  // never effective without YOLO — same rule as normalizeReinforceConfig).
  config.autopilot = (typeof raw.autopilot === 'boolean' ? raw.autopilot : config.yolo) && config.yolo;
  if (kind === 'live') config.live = sanitizeStoredLiveConfig(raw.live, raw.goal);
  if (Array.isArray(raw.libraryIds)) {
    const ids = [...new Set(raw.libraryIds.filter((x): x is string => typeof x === 'string' && !!x))].slice(0, 10);
    if (ids.length) config.libraryIds = ids;
  }
  const environment = sanitizeStoredEnvironment(raw.environment, '');
  if (environment.length) config.environment = environment;
  return config;
}
