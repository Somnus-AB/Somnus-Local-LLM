import type {
  LiveConfig,
  LiveFeedSource,
  LiveMetrics,
  LiveOutcomeLag,
  LivePolicyStatus,
  LivePolicyVersion,
  LiveRunState,
  LiveStep,
  ReinforceConfig,
  ReinforceRun,
  RewardRule,
  SignalSummaryEntry,
} from '../../../shared/reinforce';
import { HttpError } from '../../security';
import { sanitizeBaseFacts, sanitizeBaseLog, sanitizeBaseProposals } from './base';
import { dataSourcesProblem, historySourcesProblem, sanitizeDataSourceStates, sanitizeDataSources, sanitizeHistorySources } from './dataSources';
import { DEFAULT_POLICY_DIR, normalizePolicyDir, policyDirProblem } from './paths';
import { sanitizeBets, sanitizeMarketChecks } from './bets';

/**
 * LIVE reinforcement config validation, defaults and lenient normalization of stored state (SPEC-PHASE3.md §9.1).
 * `normalizeLiveConfig` is strict (HttpError 400, for REST input); the `sanitizeStored*` variants never throw.
 */

export const LIVE_DEFAULTS = {
  intervalSeconds: 5,
  rewardMode: 'code',
  rewardDelaySteps: 1,
  actionMode: 'shadow',
  policyKind: 'auto',
  runtime: 'python',
  learnEveryObservations: 200,
  learnEveryMinutes: 30,
  evaluationWindow: 500,
  promoteMarginPct: 5,
  shadowChallenger: true,
  shadowObservations: 50,
  maxPolicyVersions: null,
  decisionTimeoutSeconds: 5,
  replaySpeed: 10,
  httpMethod: 'GET',
  /** §13.1.6: use the reward delay the reward module declares (REWARD_DELAY_STEPS) */
  rewardDelayAuto: true,
  /** reset the paper budget whenever a new policy version takes over */
  resetBudgetOnNewChampion: true,
  /** §19: only the user changes the base; the run records proposals */
  baseLocked: true,
} as const;

export const LIVE_LIMITS = {
  maxRules: 20,
  minIntervalSeconds: 0.05,
  maxIntervalSeconds: 24 * 60 * 60,
  maxDelaySteps: 1000,
  minEvaluationWindow: 20,
  maxEvaluationWindow: 200_000,
  maxLearnEveryObservations: 10_000_000,
  maxLearnEveryMinutes: 7 * 24 * 60,
  maxShadowObservations: 1_000_000,
  maxPolicyVersions: 10_000,
  minDecisionTimeoutSeconds: 0.1,
  maxDecisionTimeoutSeconds: 600,
  maxPromoteMarginPct: 1000,
  maxReplaySpeed: 1_000_000,
  maxTextChars: 8000,
  maxCommandChars: 4000,
  maxHeaders: 50,
  maxMissionChars: 4000,
} as const;

/** An improvement cycle needs at least this many rewarded steps. */
export const MIN_REWARDED_STEPS_FOR_LEARNING = 30;
/**
 * §11.3 exploration budget: builder steps of the first setup / improvement call before the engine checks whether the
 * required files exist. A builder that only explored by then is reminded right away (the deliverable reminders)
 * instead of after all stepsPerIteration steps — with a slow local model that is minutes instead of hours of nothing
 * written; a builder that wrote them continues in the same session with its remaining steps.
 */
export const EXPLORATION_TURNS = 12;
export const RECENT_STEPS_MAX = 200;
export const REWARD_SERIES_MAX = 2000;
export const ROLLING_WINDOW = 100;
export const RULE_ID_RE = /^[A-Za-z0-9_-]{1,40}$/;

const FEED_KINDS: readonly LiveFeedSource['kind'][] = ['stream_command', 'poll_command', 'http', 'file', 'replay', 'agent_built'];
const POLICY_STATUSES = new Set<LivePolicyStatus>(['building', 'candidate', 'shadow', 'champion', 'retired', 'rejected', 'failed']);

type Mode = 'strict' | 'lenient';

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

class Invalid extends Error {}

function fail(mode: Mode, message: string): never {
  if (mode === 'strict') throw new HttpError(400, message);
  throw new Invalid(message);
}

/** Runs `fn`; in lenient mode a validation problem yields `fallback`. */
function lenient<T>(mode: Mode, fallback: T, fn: () => T): T {
  if (mode === 'strict') return fn();
  try {
    return fn();
  } catch (err) {
    if (err instanceof Invalid || err instanceof HttpError) return fallback;
    throw err;
  }
}

function text(mode: Mode, value: unknown, field: string, maxChars: number): string {
  if (value === undefined || value === null) return '';
  if (typeof value !== 'string') fail(mode, `${field} must be a string.`);
  const t = value.trim();
  if (t.length > maxChars) fail(mode, `${field} is too long (at most ${maxChars} characters).`);
  return t;
}

function numberIn(
  mode: Mode,
  value: unknown,
  field: string,
  min: number,
  max: number,
  fallback: number,
  integer = false,
): number {
  if (value === undefined || value === null || value === '') return fallback;
  const n = typeof value === 'string' ? Number(value) : value;
  if (typeof n !== 'number' || !Number.isFinite(n) || n < min || n > max || (integer && !Number.isInteger(n))) {
    return fail(mode, `${field} must be ${integer ? 'a whole number' : 'a number'} between ${min} and ${max}.`);
  }
  return n;
}

function nullableNumber(
  mode: Mode,
  value: unknown,
  field: string,
  min: number,
  max: number,
  fallback: number | null,
  integer = false,
): number | null {
  if (value === null) return null;
  if (value === undefined || value === '') return fallback;
  return numberIn(mode, value, field, min, max, fallback ?? min, integer);
}

/** A finite number > 0 (with `integer`: a whole number ≥ 1) or null; null / undefined / '' → null. */
function positiveOrNull(mode: Mode, value: unknown, field: string, integer = false): number | null {
  if (value === undefined || value === null || value === '') return null;
  const n = typeof value === 'string' ? Number(value) : value;
  if (typeof n !== 'number' || !Number.isFinite(n) || n <= 0 || (integer && !Number.isInteger(n))) {
    return fail(mode, `${field} must be ${integer ? 'a whole number of at least 1' : 'a number greater than 0'} (or empty).`);
  }
  return n;
}

function bool(mode: Mode, value: unknown, field: string, fallback: boolean): boolean {
  if (value === undefined || value === null) return fallback;
  if (typeof value !== 'boolean') fail(mode, `${field} must be true or false.`);
  return value;
}

function oneOf<T extends string>(mode: Mode, value: unknown, field: string, allowed: readonly T[], fallback: T): T {
  if (value === undefined || value === null || value === '') return fallback;
  if (typeof value !== 'string' || !(allowed as readonly string[]).includes(value)) {
    return fail(mode, `${field} must be one of ${allowed.join(', ')}.`);
  }
  return value as T;
}

export function normalizeSign(value: unknown): '+' | '-' {
  if (value === '-' || value === '−' || value === 'minus' || value === 'negative') return '-';
  return '+';
}

function normalizeRules(mode: Mode, input: unknown): RewardRule[] {
  if (!Array.isArray(input)) fail(mode, 'live.rewardRules must be a list.');
  if (input.length > LIVE_LIMITS.maxRules) fail(mode, `At most ${LIVE_LIMITS.maxRules} reward rules are allowed.`);
  const used = new Set<string>();
  const rules: RewardRule[] = [];
  input.forEach((raw, i) => {
    const f = `live.rewardRules[${i}]`;
    if (!isPlainObject(raw)) {
      if (mode === 'strict') fail(mode, `${f} must be an object.`);
      return;
    }
    const description = text(mode, raw.description, `${f}.description`, 1000);
    if (!description) {
      if (mode === 'strict') fail(mode, `${f}.description is required — say what earns (+) or costs (−) reward.`);
      return;
    }
    if (raw.sign !== undefined && !['+', '-', '−'].includes(String(raw.sign)) && mode === 'strict') {
      fail(mode, `${f}.sign must be "+" or "-".`);
    }
    let id = typeof raw.id === 'string' && RULE_ID_RE.test(raw.id.trim()) ? raw.id.trim() : `r${i + 1}`;
    if (used.has(id)) {
      let n = 2;
      while (used.has(`${id}-${n}`)) n++;
      id = `${id}-${n}`;
    }
    used.add(id);
    const definition = lenient(mode, null, () => text(mode, raw.definition, `${f}.definition`, 1000) || null);
    rules.push({
      id,
      sign: normalizeSign(raw.sign),
      description,
      weight: lenient(mode, 1, () => numberIn(mode, raw.weight, `${f}.weight`, 0, 1000, 1)),
      definition,
      // §14.1: the service decides who wrote a rule (validate.ts); this side keeps what it is given
      source: raw.source === 'derived' ? 'derived' : 'user',
    });
  });
  return rules;
}

/**
 * Validates reward rules (HttpError 400). Ids are kept when valid and unique, otherwise generated (r1, r2, …). An
 * empty list is valid (§14.1: the engine derives rules when there are none).
 */
export function normalizeRewardRules(input: unknown): RewardRule[] {
  return normalizeRules('strict', input);
}

function headers(mode: Mode, value: unknown, field: string): Record<string, string> {
  if (value === undefined || value === null) return {};
  if (!isPlainObject(value)) return fail(mode, `${field} must be an object of header names to values.`);
  const entries = Object.entries(value);
  if (entries.length > LIVE_LIMITS.maxHeaders) fail(mode, `${field} has too many headers.`);
  const out: Record<string, string> = {};
  for (const [k, v] of entries) {
    const name = k.trim();
    if (!name) continue;
    if (!/^[!#$%&'*+.^_`|~0-9A-Za-z-]+$/.test(name)) fail(mode, `${field}: "${name}" is not a valid header name.`);
    if (typeof v !== 'string' && typeof v !== 'number') fail(mode, `${field}.${name} must be a string.`);
    out[name] = String(v);
  }
  return out;
}

function feedFormat(mode: Mode, value: unknown, field: string, filePath: string): 'jsonl' | 'csv' {
  const byExtension = /\.csv$/i.test(filePath) ? 'csv' : 'jsonl';
  return oneOf(mode, value, field, ['jsonl', 'csv'] as const, byExtension);
}

function normalizeFeed(mode: Mode, input: unknown): LiveFeedSource {
  if (!isPlainObject(input)) return fail(mode, 'live.feed must be an object describing the data source.');
  const kind = input.kind;
  if (typeof kind !== 'string' || !(FEED_KINDS as readonly string[]).includes(kind)) {
    return fail(mode, `live.feed.kind must be one of ${FEED_KINDS.join(', ')}.`);
  }
  switch (kind as LiveFeedSource['kind']) {
    case 'stream_command':
    case 'poll_command': {
      const command = text(mode, input.command, 'live.feed.command', LIVE_LIMITS.maxCommandChars);
      if (!command) fail(mode, 'live.feed.command is required (e.g. "python feed.py").');
      return { kind: kind as 'stream_command' | 'poll_command', command };
    }
    case 'http': {
      const url = text(mode, input.url, 'live.feed.url', 4000);
      let parsed: URL | null = null;
      try {
        parsed = new URL(url);
      } catch {
        parsed = null;
      }
      if (!parsed || (parsed.protocol !== 'http:' && parsed.protocol !== 'https:')) {
        fail(mode, 'live.feed.url must be an http(s) URL.');
      }
      const method = oneOf(mode, input.method, 'live.feed.method', ['GET', 'POST'] as const, LIVE_DEFAULTS.httpMethod);
      const body = input.body === undefined || input.body === null ? null : text(mode, input.body, 'live.feed.body', 100_000) || null;
      const jsonPath = text(mode, input.jsonPath, 'live.feed.jsonPath', 500) || null;
      return { kind: 'http', url, method, headers: lenient(mode, {}, () => headers(mode, input.headers, 'live.feed.headers')), body, jsonPath };
    }
    case 'file':
    case 'replay': {
      const filePath = text(mode, input.path, 'live.feed.path', 4000);
      if (!filePath) fail(mode, 'live.feed.path is required (a .jsonl or .csv file).');
      const format = feedFormat(mode, input.format, 'live.feed.format', filePath);
      if (kind === 'file') return { kind: 'file', path: filePath, format };
      const speed = lenient(mode, LIVE_DEFAULTS.replaySpeed, () =>
        numberIn(mode, input.speed, 'live.feed.speed', 0, LIVE_LIMITS.maxReplaySpeed, LIVE_DEFAULTS.replaySpeed),
      );
      return { kind: 'replay', path: filePath, format, speed };
    }
    default: {
      const description = text(mode, input.description, 'live.feed.description', LIVE_LIMITS.maxTextChars);
      if (!description) fail(mode, 'live.feed.description is required — describe where the data comes from.');
      return { kind: 'agent_built', description };
    }
  }
}

/** Validates a feed source (HttpError 400). */
export function normalizeFeedSource(input: unknown): LiveFeedSource {
  return normalizeFeed('strict', input);
}

function buildConfig(mode: Mode, raw: Record<string, unknown>): LiveConfig {
  const objective = text(mode, raw.objective, 'live.objective', LIVE_LIMITS.maxTextChars);
  if (!objective) fail(mode, 'Describe what to learn (live.objective), e.g. "predict whether the price goes up or down".');
  const feed = normalizeFeed(mode, raw.feed);
  // §14.1: no rules yet is valid — they are derived at draft time or when setup starts
  const rules = normalizeRules(mode, raw.rewardRules ?? []);
  const policyKind = lenient(mode, LIVE_DEFAULTS.policyKind, () =>
    oneOf(mode, raw.policyKind, 'live.policyKind', ['auto', 'code', 'ml', 'llm'] as const, LIVE_DEFAULTS.policyKind),
  );
  const policyModel = lenient(mode, null, () => text(mode, raw.policyModel, 'live.policyModel', 300) || null);
  if (policyKind === 'llm' && !policyModel) fail(mode, 'Choose the model an LLM policy calls (live.policyModel).');
  const num = (key: keyof LiveConfig, min: number, max: number, fallback: number, integer = false) =>
    lenient(mode, fallback, () => numberIn(mode, raw[key], `live.${key}`, min, max, fallback, integer));
  const nullableNum = (key: keyof LiveConfig, min: number, max: number, fallback: number | null, integer = false) =>
    lenient(mode, fallback, () => nullableNumber(mode, raw[key], `live.${key}`, min, max, fallback, integer));
  const learnEveryObservations = nullableNum('learnEveryObservations', 1, LIVE_LIMITS.maxLearnEveryObservations, LIVE_DEFAULTS.learnEveryObservations, true);
  const learnEveryMinutes = nullableNum('learnEveryMinutes', 0.1, LIVE_LIMITS.maxLearnEveryMinutes, LIVE_DEFAULTS.learnEveryMinutes);
  // §22.2: bet-count cadence — absent = the default by objective, null = off, else a whole number 1–1000
  const tradeCount = (key: 'learnEveryTrades' | 'marketCheckEveryTrades'): number | null | undefined => {
    const v = raw[key];
    if (v === undefined) return undefined;
    if (v === null) return null;
    return lenient(mode, undefined, () => {
      const n = typeof v === 'string' && v.trim() ? Number(v) : v;
      if (typeof n !== 'number' || !Number.isInteger(n) || n < 1 || n > 1000) fail(mode, `live.${key} must be a whole number of bets from 1 to 1000, or null (off).`);
      return n as number;
    });
  };
  const learnEveryTrades = tradeCount('learnEveryTrades');
  const marketCheckEveryTrades = tradeCount('marketCheckEveryTrades');
  const policyDir = lenient(mode, null, () => {
    const value = text(mode, raw.policyDir, 'live.policyDir', 500);
    if (!value) return null;
    const problem = policyDirProblem(value);
    if (problem) fail(mode, `live.policyDir: ${problem}`);
    const normalized = normalizePolicyDir(value);
    return normalized === DEFAULT_POLICY_DIR ? null : normalized;
  });
  const sourceTagTemplate = lenient(mode, null, () => {
    const value = text(mode, raw.sourceTagTemplate, 'live.sourceTagTemplate', 200);
    if (value && !/^[\w.:{}\-/@+]+$/.test(value)) {
      fail(mode, 'live.sourceTagTemplate may only contain letters, digits, _ . : - / @ + and {version}.');
    }
    return value || null;
  });
  const rewardDelayAuto = lenient(mode, LIVE_DEFAULTS.rewardDelayAuto, () => bool(mode, raw.rewardDelayAuto, 'live.rewardDelayAuto', LIVE_DEFAULTS.rewardDelayAuto));
  // A stored mission that is too long is clipped rather than lost.
  const mission = lenient(mode, typeof raw.mission === 'string' ? raw.mission.trim().slice(0, LIVE_LIMITS.maxMissionChars) || null : null, () =>
    text(mode, raw.mission, 'live.mission', LIVE_LIMITS.maxMissionChars) || null,
  );
  const positive = (key: keyof LiveConfig, integer = false) => lenient(mode, null, () => positiveOrNull(mode, raw[key], `live.${key}`, integer));
  const resetBudgetOnNewChampion = lenient(mode, LIVE_DEFAULTS.resetBudgetOnNewChampion, () =>
    bool(mode, raw.resetBudgetOnNewChampion, 'live.resetBudgetOnNewChampion', LIVE_DEFAULTS.resetBudgetOnNewChampion),
  );
  // §19: base facts keep their usable entries (invalid ones are dropped); a value that is no list is refused (strict)
  const baseFacts = lenient(mode, sanitizeBaseFacts(raw.baseFacts), () => {
    if (raw.baseFacts !== undefined && raw.baseFacts !== null && !Array.isArray(raw.baseFacts)) fail(mode, 'live.baseFacts must be a list of facts.');
    return sanitizeBaseFacts(raw.baseFacts);
  });
  const baseLocked = lenient(mode, LIVE_DEFAULTS.baseLocked, () => bool(mode, raw.baseLocked, 'live.baseLocked', LIVE_DEFAULTS.baseLocked));
  // §21: data sources and old data — strict mode refuses a broken list, lenient mode keeps the usable rows
  const dataSources = lenient(mode, sanitizeDataSources(raw.dataSources), () => {
    const problem = raw.dataSources === undefined || raw.dataSources === null ? null : dataSourcesProblem(raw.dataSources);
    if (problem) fail(mode, `live.dataSources: ${problem}`);
    return sanitizeDataSources(raw.dataSources);
  });
  const history = lenient(mode, sanitizeHistorySources(raw.history), () => {
    const problem = raw.history === undefined || raw.history === null ? null : historySourcesProblem(raw.history);
    if (problem) fail(mode, `live.history: ${problem}`);
    return sanitizeHistorySources(raw.history);
  });
  return {
    objective,
    feed,
    intervalSeconds: num('intervalSeconds', LIVE_LIMITS.minIntervalSeconds, LIVE_LIMITS.maxIntervalSeconds, LIVE_DEFAULTS.intervalSeconds),
    rewardRules: rules,
    rewardMode: lenient(mode, LIVE_DEFAULTS.rewardMode, () =>
      oneOf(mode, raw.rewardMode, 'live.rewardMode', ['code', 'judge', 'hybrid'] as const, LIVE_DEFAULTS.rewardMode),
    ),
    rewardDelaySteps: num('rewardDelaySteps', 0, LIVE_LIMITS.maxDelaySteps, LIVE_DEFAULTS.rewardDelaySteps, true),
    // Never enabled implicitly: only the exact value 'live' turns on side effects.
    actionMode: raw.actionMode === 'live' ? 'live' : 'shadow',
    policyKind,
    policyModel,
    runtime: lenient(mode, LIVE_DEFAULTS.runtime, () => oneOf(mode, raw.runtime, 'live.runtime', ['python', 'node'] as const, LIVE_DEFAULTS.runtime)),
    learnEveryObservations,
    learnEveryMinutes,
    ...(learnEveryTrades !== undefined ? { learnEveryTrades } : {}),
    ...(marketCheckEveryTrades !== undefined ? { marketCheckEveryTrades } : {}),
    evaluationWindow: num('evaluationWindow', LIVE_LIMITS.minEvaluationWindow, LIVE_LIMITS.maxEvaluationWindow, LIVE_DEFAULTS.evaluationWindow, true),
    promoteMarginPct: num('promoteMarginPct', 0, LIVE_LIMITS.maxPromoteMarginPct, LIVE_DEFAULTS.promoteMarginPct),
    shadowChallenger: lenient(mode, LIVE_DEFAULTS.shadowChallenger, () => bool(mode, raw.shadowChallenger, 'live.shadowChallenger', LIVE_DEFAULTS.shadowChallenger)),
    shadowObservations: num('shadowObservations', 1, LIVE_LIMITS.maxShadowObservations, LIVE_DEFAULTS.shadowObservations, true),
    maxPolicyVersions: nullableNum('maxPolicyVersions', 1, LIVE_LIMITS.maxPolicyVersions, LIVE_DEFAULTS.maxPolicyVersions, true),
    decisionTimeoutSeconds: num(
      'decisionTimeoutSeconds',
      LIVE_LIMITS.minDecisionTimeoutSeconds,
      LIVE_LIMITS.maxDecisionTimeoutSeconds,
      LIVE_DEFAULTS.decisionTimeoutSeconds,
    ),
    policyDir,
    sourceTagTemplate,
    rewardDelayAuto,
    mission,
    episodeSeconds: positive('episodeSeconds'),
    maxEntriesPerEpisode: positive('maxEntriesPerEpisode', true),
    resetBudgetOnNewChampion,
    budgetCash: positive('budgetCash'),
    baseFacts,
    baseLocked,
    dataSources,
    history,
  };
}

/**
 * Validates a LiveConfig (HttpError 400), merged over `base` for PATCH. A new `feed` or `rewardRules` replaces the old
 * one as a whole. `actionMode` is 'live' only when explicitly requested.
 */
export function normalizeLiveConfig(input: unknown, base: LiveConfig | null = null): LiveConfig {
  if (!isPlainObject(input)) throw new HttpError(400, 'config.live must be an object.');
  const raw: Record<string, unknown> = base ? { ...base, ...input } : { ...input };
  return buildConfig('strict', raw);
}

/** Best-effort LiveConfig from stored data (defaults for invalid fields); null when objective/feed/rules are unusable. */
export function sanitizeStoredLiveConfig(raw: unknown): LiveConfig | null {
  if (!isPlainObject(raw)) return null;
  try {
    return buildConfig('lenient', raw);
  } catch (err) {
    if (err instanceof Invalid || err instanceof HttpError) {
      // An LLM policy without a model degrades to 'auto' instead of losing the run.
      if (raw.policyKind === 'llm') return sanitizeStoredLiveConfig({ ...raw, policyKind: 'auto' });
      return null;
    }
    throw err;
  }
}

/** The defaults the wizard starts from (objective, feed and rules still need to be filled in). */
export function defaultLiveConfig(): Omit<LiveConfig, 'objective' | 'feed' | 'rewardRules'> {
  return {
    intervalSeconds: LIVE_DEFAULTS.intervalSeconds,
    rewardMode: LIVE_DEFAULTS.rewardMode,
    rewardDelaySteps: LIVE_DEFAULTS.rewardDelaySteps,
    actionMode: LIVE_DEFAULTS.actionMode,
    policyKind: LIVE_DEFAULTS.policyKind,
    policyModel: null,
    runtime: LIVE_DEFAULTS.runtime,
    learnEveryObservations: LIVE_DEFAULTS.learnEveryObservations,
    learnEveryMinutes: LIVE_DEFAULTS.learnEveryMinutes,
    evaluationWindow: LIVE_DEFAULTS.evaluationWindow,
    promoteMarginPct: LIVE_DEFAULTS.promoteMarginPct,
    shadowChallenger: LIVE_DEFAULTS.shadowChallenger,
    shadowObservations: LIVE_DEFAULTS.shadowObservations,
    maxPolicyVersions: LIVE_DEFAULTS.maxPolicyVersions,
    decisionTimeoutSeconds: LIVE_DEFAULTS.decisionTimeoutSeconds,
    rewardDelayAuto: LIVE_DEFAULTS.rewardDelayAuto,
    mission: null,
    episodeSeconds: null,
    maxEntriesPerEpisode: null,
    resetBudgetOnNewChampion: LIVE_DEFAULTS.resetBudgetOnNewChampion,
    budgetCash: null,
    baseFacts: null,
    baseLocked: LIVE_DEFAULTS.baseLocked,
    dataSources: null,
    history: null,
  };
}

export function isLiveConfig(config: ReinforceConfig | null | undefined): boolean {
  return !!config && config.kind === 'live';
}

export function isLiveRun(run: ReinforceRun | null | undefined): boolean {
  return !!run && run.config.kind === 'live';
}

/** Why a live run can't start yet, or null. */
export function liveStartProblem(config: ReinforceConfig): string | null {
  if (config.kind !== 'live' || !config.live) return 'This run has no live configuration.';
  if (!config.live.objective.trim()) return 'Describe what to learn first.';
  if (!config.builderModel.trim()) return 'Choose a builder model first.';
  if (config.live.policyKind === 'llm' && !config.live.policyModel) return 'Choose the model the LLM policy calls.';
  const policyDir = policyDirProblem(config.live.policyDir);
  if (policyDir) return policyDir;
  return null;
}

// ───────────────────────────── run state ─────────────────────────────

export function initialLiveMetrics(): LiveMetrics {
  return {
    steps: 0,
    totalReward: 0,
    meanReward: null,
    rollingReward: null,
    positiveRate: null,
    lastObservationAt: null,
    feedStatus: 'idle',
    feedError: null,
  };
}

export function initialLiveRunState(): LiveRunState {
  return {
    championVersion: null,
    challengerVersion: null,
    versions: [],
    metrics: initialLiveMetrics(),
    recentSteps: [],
    rewardSeries: [],
    rewardFunctionPath: null,
    rewardFunctionApproved: false,
    lastLearnAt: null,
    nextLearnAt: null,
    learning: false,
  };
}

const numOrNull = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const num = (v: unknown, d: number): number => (typeof v === 'number' && Number.isFinite(v) ? v : d);
const strOrNull = (v: unknown): string | null => (typeof v === 'string' && v ? v : null);
const str = (v: unknown, d = ''): string => (typeof v === 'string' ? v : d);
const strList = (v: unknown): string[] => (Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string') : []);

/** §12.2 signal summary of a stored version (entries without a name are dropped; null when none). */
export function sanitizeSignalSummary(raw: unknown): SignalSummaryEntry[] | null {
  if (!Array.isArray(raw)) return null;
  const out: SignalSummaryEntry[] = [];
  for (const item of raw) {
    if (!isPlainObject(item) || typeof item.name !== 'string' || !item.name.trim()) continue;
    out.push({ name: item.name.trim().slice(0, 120), role: str(item.role).trim().slice(0, 400), weight: numOrNull(item.weight) });
  }
  return out.length ? out : null;
}

/** §12.1 signals a policy reported for one step (numbers, strings and booleans only; null when none). */
export function sanitizeStepSignals(raw: unknown): Record<string, number | string | boolean> | null {
  if (!isPlainObject(raw)) return null;
  const out: Record<string, number | string | boolean> = {};
  let count = 0;
  for (const [key, value] of Object.entries(raw)) {
    if (!key || count >= 64) continue;
    if ((typeof value === 'number' && Number.isFinite(value)) || typeof value === 'boolean') out[key] = value;
    else if (typeof value === 'string') out[key] = value.length > 200 ? `${value.slice(0, 199)}…` : value;
    else continue;
    count++;
  }
  return count ? out : null;
}

/** §21.6: a stored history replay summary (lenient: any object with numbers; null otherwise). */
function sanitizeHistoryReplay(raw: unknown): LivePolicyVersion['historyReplay'] {
  if (!isPlainObject(raw)) return null;
  return {
    episodes: Math.max(0, Math.floor(num(raw.episodes, 0))),
    trades: Math.max(0, Math.floor(num(raw.trades, 0))),
    winPct: numOrNull(raw.winPct),
    returnPerDollar: numOrNull(raw.returnPerDollar),
    returnPerEpisode: numOrNull(raw.returnPerEpisode),
  };
}

function sanitizeVersion(v: unknown): LivePolicyVersion | null {
  if (!isPlainObject(v) || typeof v.version !== 'number' || !Number.isInteger(v.version) || v.version < 1) return null;
  const signalSummary = sanitizeSignalSummary(v.signalSummary);
  const historyReplay = sanitizeHistoryReplay(v.historyReplay);
  return {
    ...(signalSummary ? { signalSummary } : {}),
    ...(historyReplay ? { historyReplay } : {}),
    version: v.version,
    createdAt: num(v.createdAt, 0),
    status: typeof v.status === 'string' && POLICY_STATUSES.has(v.status as LivePolicyStatus) ? (v.status as LivePolicyStatus) : 'failed',
    path: str(v.path, `.localclaude/live/policies/v${v.version}`),
    sessionId: strOrNull(v.sessionId),
    commit: strOrNull(v.commit),
    approach: str(v.approach),
    summary: str(v.summary),
    replayReward: numOrNull(v.replayReward),
    baselineReplayReward: numOrNull(v.baselineReplayReward),
    shadowReward: numOrNull(v.shadowReward),
    shadowSteps: Math.max(0, Math.floor(num(v.shadowSteps, 0))),
    liveReward: numOrNull(v.liveReward),
    liveSteps: Math.max(0, Math.floor(num(v.liveSteps, 0))),
    learnings: strList(v.learnings),
    error: strOrNull(v.error),
  };
}

function sanitizeStep(v: unknown): LiveStep | null {
  if (!isPlainObject(v) || typeof v.seq !== 'number') return null;
  const shadow = isPlainObject(v.shadow) && typeof v.shadow.version === 'number'
    ? { version: v.shadow.version, action: v.shadow.action ?? null, reward: numOrNull(v.shadow.reward) }
    : null;
  const reasoning = strOrNull(v.reasoning);
  const signals = sanitizeStepSignals(v.signals);
  return {
    seq: v.seq,
    at: num(v.at, 0),
    observation: v.observation ?? null,
    action: v.action ?? null,
    reward: numOrNull(v.reward),
    breakdown: Array.isArray(v.breakdown)
      ? v.breakdown
          .filter((b): b is Record<string, unknown> => isPlainObject(b) && typeof b.ruleId === 'string')
          .map((b) => ({ ruleId: b.ruleId as string, value: num(b.value, 0) }))
      : [],
    policyVersion: Math.floor(num(v.policyVersion, 0)),
    shadow,
    error: strOrNull(v.error),
    // §12.1: older logs have neither field — they stay plain steps
    ...(reasoning !== null ? { reasoning: reasoning.length > 600 ? `${reasoning.slice(0, 599)}…` : reasoning } : {}),
    ...(signals ? { signals } : {}),
  };
}

const FEED_STATUSES = new Set<LiveMetrics['feedStatus']>(['idle', 'starting', 'running', 'stalled', 'error']);
const AUDIT_VERDICTS = new Set(['aligned', 'degenerate', 'unknown']);

/** §14.1: how the rules were derived (null when the user wrote them or the stored value is unusable). */
export function sanitizeDerivedRules(raw: unknown): LiveRunState['derivedRules'] {
  if (!isPlainObject(raw) || typeof raw.explanation !== 'string') return null;
  return {
    at: num(raw.at, 0),
    explanation: raw.explanation.slice(0, 4000),
    sources: strList(raw.sources).slice(0, 50).map((s) => s.slice(0, 300)),
    model: str(raw.model),
  };
}

/** §14.1: the last reward-alignment audit (null when none or unusable). */
export function sanitizeRewardAudit(raw: unknown): LiveRunState['rewardAudit'] {
  if (!isPlainObject(raw) || typeof raw.verdict !== 'string' || !AUDIT_VERDICTS.has(raw.verdict)) return null;
  return {
    at: num(raw.at, 0),
    verdict: raw.verdict as 'aligned' | 'degenerate' | 'unknown',
    note: str(raw.note).slice(0, 2000),
    rebaselined: raw.rebaselined === true,
  };
}

/** §15.1: the environment interface built in setup stage 0 (null when none or unusable). */
export function sanitizeEnvironmentInterface(raw: unknown): LiveRunState['environmentInterface'] {
  if (!isPlainObject(raw) || typeof raw.clientPath !== 'string' || !raw.clientPath) return null;
  return {
    at: num(raw.at, 0),
    clientPath: raw.clientPath.slice(0, 300),
    notesPath: str(raw.notesPath).slice(0, 300),
    smokeOk: raw.smokeOk === true,
    smokeDetail: str(raw.smokeDetail).slice(0, 2000),
    summary: str(raw.summary).slice(0, 1000),
  };
}

/** Best-effort LiveRunState from stored data (never throws). */
export function sanitizeStoredLiveState(raw: unknown): LiveRunState {
  const base = initialLiveRunState();
  if (!isPlainObject(raw)) return base;
  const derivedRules = sanitizeDerivedRules(raw.derivedRules);
  const rewardAudit = sanitizeRewardAudit(raw.rewardAudit);
  const environmentInterface = sanitizeEnvironmentInterface(raw.environmentInterface);
  const versions = (Array.isArray(raw.versions) ? raw.versions : [])
    .map(sanitizeVersion)
    .filter((v): v is LivePolicyVersion => v !== null)
    .sort((a, b) => a.version - b.version);
  const has = (n: number | null) => n !== null && versions.some((v) => v.version === n);
  const m = isPlainObject(raw.metrics) ? raw.metrics : {};
  const metrics: LiveMetrics = {
    steps: Math.max(0, Math.floor(num(m.steps, 0))),
    totalReward: num(m.totalReward, 0),
    meanReward: numOrNull(m.meanReward),
    rollingReward: numOrNull(m.rollingReward),
    positiveRate: numOrNull(m.positiveRate),
    lastObservationAt: numOrNull(m.lastObservationAt),
    feedStatus: typeof m.feedStatus === 'string' && FEED_STATUSES.has(m.feedStatus as LiveMetrics['feedStatus']) ? (m.feedStatus as LiveMetrics['feedStatus']) : 'idle',
    feedError: strOrNull(m.feedError),
  };
  const championVersion = numOrNull(raw.championVersion);
  const challengerVersion = numOrNull(raw.challengerVersion);
  // set by the engine: the champion version the paper budget was last reset for (absent in older state)
  const budgetResetVersion =
    typeof raw.budgetResetVersion === 'number' && Number.isInteger(raw.budgetResetVersion) ? raw.budgetResetVersion : raw.budgetResetVersion === null ? null : undefined;
  // §19: proposed base changes and the change log (absent in older state)
  const baseProposals = sanitizeBaseProposals(raw.baseProposals);
  const baseLog = sanitizeBaseLog(raw.baseLog);
  // §21: the last state of every data source and the measured evidence (absent in older state)
  const dataSourceStates = sanitizeDataSourceStates(raw.dataSourceStates);
  const evidence = sanitizeEvidence(raw.evidence);
  // §22.2: the champion's bets, the market checks and the bet counters (absent in older state)
  const bets = sanitizeBets(raw.bets);
  const marketChecks = sanitizeMarketChecks(raw.marketChecks);
  const count = (v: unknown) => (typeof v === 'number' && Number.isInteger(v) && v >= 0 ? v : undefined);
  const tradesSinceReview = count(raw.tradesSinceReview);
  const tradesSinceCheck = count(raw.tradesSinceCheck);
  return {
    championVersion: has(championVersion) ? championVersion : null,
    challengerVersion: has(challengerVersion) ? challengerVersion : null,
    versions,
    metrics,
    recentSteps: (Array.isArray(raw.recentSteps) ? raw.recentSteps : [])
      .map(sanitizeStep)
      .filter((s): s is LiveStep => s !== null)
      .slice(-RECENT_STEPS_MAX),
    rewardSeries: (Array.isArray(raw.rewardSeries) ? raw.rewardSeries : [])
      .filter((p): p is Record<string, unknown> => isPlainObject(p))
      .map((p) => ({ at: num(p.at, 0), seq: num(p.seq, 0), reward: num(p.reward, 0), rolling: num(p.rolling, 0), version: num(p.version, 0) }))
      .slice(-REWARD_SERIES_MAX),
    rewardFunctionPath: strOrNull(raw.rewardFunctionPath),
    rewardFunctionApproved: raw.rewardFunctionApproved === true,
    lastLearnAt: numOrNull(raw.lastLearnAt),
    nextLearnAt: numOrNull(raw.nextLearnAt),
    learning: raw.learning === true,
    // §14.1: older state has neither field — they stay absent
    ...(derivedRules ? { derivedRules } : {}),
    ...(rewardAudit ? { rewardAudit } : {}),
    // §15.1
    ...(environmentInterface ? { environmentInterface } : {}),
    ...(budgetResetVersion !== undefined ? { budgetResetVersion } : {}),
    ...(baseProposals ? { baseProposals } : {}),
    ...(baseLog ? { baseLog } : {}),
    ...(dataSourceStates ? { dataSourceStates } : {}),
    ...(evidence ? { evidence } : {}),
    ...(bets ? { bets } : {}),
    ...(marketChecks ? { marketChecks } : {}),
    ...(tradesSinceReview !== undefined ? { tradesSinceReview } : {}),
    ...(tradesSinceCheck !== undefined ? { tradesSinceCheck } : {}),
  };
}

/** §21.2 stored evidence: kept when it has the expected shape (texts clipped), otherwise dropped. */
export function sanitizeEvidence(raw: unknown): LiveRunState['evidence'] {
  if (!isPlainObject(raw) || typeof raw.at !== 'number' || typeof raw.reportPath !== 'string' || typeof raw.calibrationPath !== 'string') return null;
  const clipLine = (s: unknown, max: number) => (typeof s === 'string' ? s.replace(/\s+/g, ' ').trim().slice(0, max) : '');
  return {
    at: raw.at,
    sources: (Array.isArray(raw.sources) ? raw.sources : [])
      .filter((s): s is Record<string, unknown> => isPlainObject(s) && typeof s.id === 'string')
      .map((s) => ({ id: s.id as string, episodes: Math.max(0, Math.floor(num(s.episodes, 0))), rows: Math.max(0, Math.floor(num(s.rows, 0))) })),
    findings: (Array.isArray(raw.findings) ? raw.findings : [])
      .map((f) => clipLine(f, 300))
      .filter(Boolean)
      .slice(0, 12),
    reportPath: raw.reportPath,
    calibrationPath: raw.calibrationPath,
    signals: (Array.isArray(raw.signals) ? raw.signals : [])
      .filter((s): s is Record<string, unknown> => isPlainObject(s) && typeof s.name === 'string' && typeof s.lift === 'number')
      .map((s) => ({ name: s.name as string, lift: s.lift as number })),
    adapterOk: raw.adapterOk === true,
    adapterDetail: clipLine(raw.adapterDetail, 1000),
    ...(raw.outcomeLag !== undefined ? { outcomeLag: sanitizeOutcomeLag(raw.outcomeLag) } : {}),
  };
}

/** §21.8 measured outcome lag: {p50, p95, max, n} with finite non-negative seconds and n ≥ 1, otherwise null. */
export function sanitizeOutcomeLag(raw: unknown): LiveOutcomeLag | null {
  if (!isPlainObject(raw)) return null;
  const sec = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : null);
  const p50 = sec(raw.p50);
  const p95 = sec(raw.p95);
  const max = sec(raw.max);
  const n = typeof raw.n === 'number' && Number.isInteger(raw.n) && raw.n >= 1 ? raw.n : null;
  if (p50 === null || p95 === null || max === null || n === null) return null;
  return { p50, p95, max, n };
}
