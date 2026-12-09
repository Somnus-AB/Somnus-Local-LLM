/**
 * Pure helpers for the LIVE reinforcement UI (SPEC-PHASE3.md §9.1): wizard defaults, validation and request building,
 * step / metrics / reward-series merging for the live store, reward chart geometry, formatting, policy version
 * actions and reconstruction of generated files from builder transcripts. No React, DOM or store dependencies.
 */
import type {
  CreateReinforceRunRequest,
  Effort,
  ModelInfo,
  ReinforceConfig,
  ReinforcePhase,
  ReinforceRun,
  ReinforceStatus,
  Session,
  ToolResultMessage,
  UpdateReinforceRunRequest,
} from '../../../../shared/protocol';
import type {
  LiveConfig,
  LiveFeedSource,
  LiveMetrics,
  LivePolicyStatus,
  LivePolicyVersion,
  LiveRunState,
  LiveStep,
  RewardRule,
} from '../../../../shared/reinforce';
import { basename } from '../../../lib/format';
import { dataSourcesProblem, historySourcesProblem, sanitizeDataSources, sanitizeHistorySources } from '../../../../shared/liveDataSources';
import { sanitizeBaseFacts } from './baseLogic';
import { markEditedRules, ruleDefinition } from './rulesLogic';

export type FeedKind = LiveFeedSource['kind'];
export type FeedOf<K extends FeedKind> = Extract<LiveFeedSource, { kind: K }>;
export type FeedDrafts = { [K in FeedKind]: FeedOf<K> };
export type RewardPoint = LiveRunState['rewardSeries'][number];

const MINUS = '−';

// ───────────────────────────── limits & defaults ─────────────────────────────

export const LIVE_LIMITS = {
  objectiveChars: 20_000,
  commandChars: 4000,
  intervalSeconds: { min: 0.2, max: 86_400 },
  rewardDelaySteps: { min: 0, max: 1000 },
  weight: { min: 0.1, max: 100 },
  weightSlider: { min: 0.1, max: 10, step: 0.1 },
  maxRules: 20,
  ruleChars: 500,
  replaySpeed: { min: 0, max: 10_000 },
  evaluationWindow: { min: 50, max: 100_000 },
  promoteMarginPct: { min: 0, max: 100 },
  shadowObservations: { min: 10, max: 10_000 },
  maxPolicyVersions: { min: 1, max: 1000 },
  learnEveryObservations: { min: 30, max: 1_000_000 },
  learnEveryMinutes: { min: 1, max: 10_080 },
  decisionTimeoutSeconds: { min: 1, max: 300 },
  stepsPerIteration: { min: 1, max: 500 },
  maxMinutes: { min: 1, max: 10_080 },
  missionChars: 4000,
  /** one round / episode of the market (the server accepts any number > 0) */
  episodeSeconds: { min: 1, max: 31_536_000 },
  maxEntriesPerEpisode: { min: 1, max: 1_000_000 },
  budgetCash: { min: 0.01, max: 1_000_000_000_000 },
} as const;

export const LIVE_DEFAULTS = {
  intervalSeconds: 5,
  rewardDelaySteps: 1,
  rewardMode: 'code',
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
  stepsPerIteration: 40,
  replaySpeed: 20,
  /** §13.1.6: the reward module declares REWARD_DELAY_STEPS; the engine uses it instead of rewardDelaySteps */
  rewardDelayAuto: true,
  /** every new champion starts from the same paper bankroll */
  resetBudgetOnNewChampion: true,
  /** §19: only the user changes the base; the run proposes changes */
  baseLocked: true,
  /** §13: runs created in the wizards run alone (retries, self-heals, resumes after restarts) */
  autopilot: true,
} as const;

/** The engine only starts an improvement cycle with at least this many rewarded steps. */
export const MIN_REWARDED_STEPS_TO_LEARN = 30;
/** Steps kept per run in the live store. */
export const LIVE_STEP_CAP = 500;
/** Reward points kept per run (server series ≤ 2000 + live extension). */
export const LIVE_SERIES_CAP = 2500;
/** Rolling mean window (matches the engine: mean of the last 100 rewarded steps). */
export const ROLLING_WINDOW = 100;

export const LIVE_WIZARD_STEPS = [
  { id: 'objective', n: '01', title: 'Objective', hint: 'What should the policy learn to do best?' },
  { id: 'data', n: '02', title: 'Data', hint: 'Where observations come from, and how often.' },
  { id: 'rewards', n: '03', title: 'Rewards', hint: 'You decide what counts as + and what counts as −.' },
  { id: 'policy', n: '04', title: 'Policy', hint: 'What kind of decision-maker the builder may create.' },
  { id: 'learning', n: '05', title: 'Learning', hint: 'When it tries to improve, and how a challenger wins.' },
  { id: 'workspace', n: '06', title: 'Workspace & models', hint: 'Where it works, which models build it, and safety.' },
] as const;

export type LiveWizardStepId = (typeof LIVE_WIZARD_STEPS)[number]['id'];

export const FEED_KINDS: readonly FeedKind[] = ['stream_command', 'poll_command', 'http', 'file', 'replay', 'agent_built'];

export const FEED_KIND_INFO: Record<
  FeedKind,
  { label: string; description: string; intervalLabel: string; intervalHint: string; testable: boolean }
> = {
  stream_command: {
    label: 'Program that streams',
    description: 'A long-running command prints one JSON observation per line.',
    intervalLabel: 'Expected cadence (s)',
    intervalHint: 'Used to detect a stalled stream (no observation for 3 × this).',
    testable: true,
  },
  poll_command: {
    label: 'Command every X s',
    description: 'A command runs on an interval; its output is one JSON observation.',
    intervalLabel: 'Run every (s)',
    intervalHint: 'Seconds between two runs of the command.',
    testable: true,
  },
  http: {
    label: 'URL every X s',
    description: 'Fetch a JSON endpoint on an interval, optionally narrowed with a path.',
    intervalLabel: 'Fetch every (s)',
    intervalHint: 'Seconds between two requests.',
    testable: true,
  },
  file: {
    label: 'File',
    description: 'Follow new rows appended to a JSONL or CSV file.',
    intervalLabel: 'Expected cadence (s)',
    intervalHint: 'Used to detect a stalled file (no new row for 3 × this).',
    testable: true,
  },
  replay: {
    label: 'Recorded data replay',
    description: 'Replay recorded data — backtest a policy or learn fast.',
    intervalLabel: 'Stall timeout base (s)',
    intervalHint: 'Replay speed sets the pace; this only detects a stuck replay.',
    testable: true,
  },
  agent_built: {
    label: 'Let the agent build it',
    description: 'Describe the data. The builder writes the feed adapter during setup.',
    intervalLabel: 'Expected cadence (s)',
    intervalHint: 'How often the adapter should produce an observation.',
    testable: false,
  },
};

export const POLICY_KIND_INFO: Record<LiveConfig['policyKind'], { label: string; description: string }> = {
  auto: { label: 'Auto', description: 'The builder picks the approach that fits the data and keeps what wins.' },
  code: { label: 'Code', description: 'Heuristic program: rules, thresholds, moving averages. Fast and explainable.' },
  ml: { label: 'ML', description: 'Learned model or RL over replayed experience (bandits, Q-learning, boosting).' },
  llm: { label: 'LLM', description: 'An Ollama model decides every step, within a strict per-decision timeout.' },
};

export const REWARD_MODE_INFO: Record<LiveConfig['rewardMode'], { label: string; description: string }> = {
  code: { label: 'Code', description: 'A generated reward function scores every step. Fast and deterministic.' },
  judge: { label: 'Judge', description: 'The judge model scores every step. Flexible, slower.' },
  hybrid: { label: 'Hybrid', description: 'Code for measurable rules, the judge for fuzzy ones.' },
};

export const RUNTIME_INFO: Record<LiveConfig['runtime'], { label: string; description: string }> = {
  python: { label: 'Python', description: 'Workspace venv (.localclaude/live/.venv). Best for ML libraries.' },
  node: { label: 'Node', description: 'ES modules. Best when the program or feed is JavaScript.' },
};

export function defaultFeedDrafts(): FeedDrafts {
  return {
    stream_command: { kind: 'stream_command', command: '' },
    poll_command: { kind: 'poll_command', command: '' },
    http: { kind: 'http', url: '', method: 'GET', headers: {}, body: null, jsonPath: null },
    file: { kind: 'file', path: '', format: 'jsonl' },
    replay: { kind: 'replay', path: '', format: 'jsonl', speed: LIVE_DEFAULTS.replaySpeed },
    agent_built: { kind: 'agent_built', description: '' },
  };
}

/** §14.1: a new run starts without rules — "let the run work them out" — and the user adds their own if they want. */
export function defaultRewardRules(): RewardRule[] {
  return [];
}

export interface LiveWizardDraft {
  /** Current wizard step (index into LIVE_WIZARD_STEPS) */
  step: number;
  title: string;
  live: LiveConfig;
  /** Inputs per feed kind, so switching the source keeps what was typed */
  feeds: FeedDrafts;
  /** HTTP feed headers as "Name: value" lines */
  httpHeadersText: string;
  workspace: string;
  builderModel: string;
  judgeModel: string | null;
  effort: Effort;
  contextWindow: number;
  yolo: boolean;
  /** §13: never waits, retries, self-heals, resumes after restarts (implies YOLO) */
  autopilot: boolean;
  maxMinutes: number | null;
  stepsPerIteration: number;
  /** Explicit confirmation required for actionMode 'live' */
  liveAcknowledged: boolean;
}

export interface LiveDraftInit {
  workspace: string;
  builderModel: string;
  effort: Effort;
  contextWindow: number;
}

export function defaultLiveConfig(): LiveConfig {
  return {
    objective: '',
    feed: defaultFeedDrafts().poll_command,
    intervalSeconds: LIVE_DEFAULTS.intervalSeconds,
    rewardRules: defaultRewardRules(),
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

export function defaultLiveDraft(init: LiveDraftInit): LiveWizardDraft {
  const live = defaultLiveConfig();
  const feeds = defaultFeedDrafts();
  return {
    step: 0,
    title: '',
    live: { ...live, feed: feeds.poll_command },
    feeds,
    httpHeadersText: '',
    workspace: init.workspace,
    builderModel: init.builderModel,
    judgeModel: null,
    effort: init.effort,
    contextWindow: init.contextWindow,
    yolo: true,
    autopilot: LIVE_DEFAULTS.autopilot,
    maxMinutes: null,
    stepsPerIteration: LIVE_DEFAULTS.stepsPerIteration,
    liveAcknowledged: false,
  };
}

/** YOLO / autopilot changes keep each other consistent: autopilot needs YOLO, no YOLO means no autopilot (§13.1). */
export function patchAutonomy(draft: LiveWizardDraft, patch: { yolo?: boolean; autopilot?: boolean }): LiveWizardDraft {
  let yolo = patch.yolo ?? draft.yolo;
  let autopilot = patch.autopilot ?? draft.autopilot;
  if (patch.autopilot === true) yolo = true;
  if (patch.yolo === false) autopilot = false;
  return yolo === draft.yolo && autopilot === draft.autopilot ? draft : { ...draft, yolo, autopilot };
}

// ───────────────────────────── draft updates ─────────────────────────────

export function patchLive(draft: LiveWizardDraft, patch: Partial<LiveConfig>): LiveWizardDraft {
  const live = { ...draft.live, ...patch };
  // Leaving live mode withdraws the acknowledgement; it must be given again consciously.
  const liveAcknowledged = live.actionMode === 'live' ? draft.liveAcknowledged : false;
  return { ...draft, live, liveAcknowledged };
}

export function selectFeedKind(draft: LiveWizardDraft, kind: FeedKind): LiveWizardDraft {
  if (draft.live.feed.kind === kind) return draft;
  const current = draft.live.feed;
  const feeds = { ...draft.feeds, [current.kind]: current } as FeedDrafts;
  return { ...draft, feeds, live: { ...draft.live, feed: feeds[kind] } };
}

export function patchFeed<K extends FeedKind>(
  draft: LiveWizardDraft,
  kind: K,
  patch: Partial<Omit<FeedOf<K>, 'kind'>>,
): LiveWizardDraft {
  const base = (draft.live.feed.kind === kind ? draft.live.feed : draft.feeds[kind]) as FeedOf<K>;
  const next = { ...base, ...patch, kind } as FeedOf<K>;
  const feeds = { ...draft.feeds, [kind]: next } as FeedDrafts;
  const live = draft.live.feed.kind === kind ? { ...draft.live, feed: next as LiveFeedSource } : draft.live;
  return { ...draft, feeds, live };
}

// ───────────────────────────── reward rules ─────────────────────────────

const RULE_ID_RE = /^[A-Za-z][A-Za-z0-9_]{0,39}$/;

/** Next free rule id ("r1", "r2", …) — ids become reward term names in generated code. */
export function nextRuleId(rules: readonly RewardRule[]): string {
  const used = new Set(rules.map((r) => r.id));
  let max = 0;
  for (const r of rules) {
    const m = /^r(\d+)$/.exec(r.id);
    if (m) max = Math.max(max, Number(m[1]));
  }
  let n = max + 1;
  while (used.has(`r${n}`)) n++;
  return `r${n}`;
}

export function addRule(rules: readonly RewardRule[], sign: RewardRule['sign']): RewardRule[] {
  return [...rules, { id: nextRuleId(rules), sign, description: '', weight: 1 }];
}

export function updateRule(rules: readonly RewardRule[], id: string, patch: Partial<Omit<RewardRule, 'id'>>): RewardRule[] {
  return rules.map((r) => (r.id === id ? { ...r, ...patch } : r));
}

export function removeRule(rules: readonly RewardRule[], id: string): RewardRule[] {
  return rules.filter((r) => r.id !== id);
}

export function clampWeight(weight: number): number {
  const w = Number.isFinite(weight) ? weight : 1;
  return Math.round(Math.min(LIVE_LIMITS.weight.max, Math.max(LIVE_LIMITS.weight.min, w)) * 10) / 10;
}

/**
 * Trimmed descriptions and definitions, clamped weights, valid and unique ids (invalid ones are regenerated). The
 * §14.1 fields are kept: `definition` when it has text, `source` when it is 'user' or 'derived'.
 */
export function sanitizeRules(rules: readonly RewardRule[]): RewardRule[] {
  const out: RewardRule[] = [];
  const used = new Set<string>();
  // Ids that some rule legitimately carries; regenerated ids must not steal them.
  const taken = new Set(rules.map((r) => (typeof r.id === 'string' ? r.id.trim() : '')).filter((id) => RULE_ID_RE.test(id)));
  let counter = 0;
  const freshId = (): string => {
    let id: string;
    do {
      counter++;
      id = `r${counter}`;
    } while (used.has(id) || taken.has(id));
    return id;
  };
  for (const r of rules) {
    let id = typeof r.id === 'string' ? r.id.trim() : '';
    if (!RULE_ID_RE.test(id) || used.has(id)) id = freshId();
    used.add(id);
    const rule: RewardRule = {
      id,
      sign: r.sign === '-' ? '-' : '+',
      description: (r.description ?? '').replace(/\s+/g, ' ').trim().slice(0, LIVE_LIMITS.ruleChars),
      weight: clampWeight(r.weight),
    };
    const definition = ruleDefinition(r);
    if (definition !== null) rule.definition = definition.slice(0, LIVE_LIMITS.ruleChars);
    if (r.source === 'derived' || r.source === 'user') rule.source = r.source;
    out.push(rule);
  }
  return out;
}

export function formatWeight(weight: number): string {
  if (!Number.isFinite(weight)) return '—';
  return String(Math.round(weight * 100) / 100);
}

/** "reward = +2 × r1 − 1 × r2" */
export function rulesFormula(rules: readonly RewardRule[]): string {
  if (rules.length === 0) return 'reward = 0';
  const terms = rules.map((r, i) => {
    const sign = r.sign === '-' ? MINUS : '+';
    const lead = i === 0 ? (r.sign === '-' ? MINUS : '') : ` ${sign} `;
    return `${lead}${formatWeight(r.weight)} × ${r.id}`;
  });
  return `reward = ${terms.join('')}`;
}

/** Plain-text rule list (stored as the run's success criteria); a rule's definition follows its description. */
export function describeRewardRules(rules: readonly RewardRule[]): string {
  return rules
    .map((r) => {
      const definition = ruleDefinition(r);
      return `${r.sign === '-' ? '−' : '+'} [${r.id} × ${formatWeight(r.weight)}] ${r.description}${definition ? ` (measured as: ${definition})` : ''}`;
    })
    .join('\n');
}

export type RulesChange = 'none' | 'weights' | 'structure';

/**
 * 'weights' = only weights changed (applies immediately); 'structure' = rules added/removed/reworded/re-signed or
 * measured differently (a changed definition regenerates the reward function too).
 */
export function rulesChange(before: readonly RewardRule[], after: readonly RewardRule[]): RulesChange {
  const a = sanitizeRules(before);
  const b = sanitizeRules(after);
  if (a.length !== b.length) return 'structure';
  let weights = false;
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    const y = b.find((r) => r.id === x.id);
    if (!y || y.sign !== x.sign || y.description !== x.description) return 'structure';
    if ((ruleDefinition(y) ?? '') !== (ruleDefinition(x) ?? '')) return 'structure';
    if (y.weight !== x.weight) weights = true;
  }
  return weights ? 'weights' : 'none';
}

/**
 * Problems of a rule list (fields: 'rules', `rule:<id>`, `ruleWeight:<id>`). An empty list is fine (§14.1: the run
 * works the rules out itself); existing rules must be well-formed.
 */
export function validateRules(rules: readonly RewardRule[]): { field: string; message: string }[] {
  const out: { field: string; message: string }[] = [];
  if (rules.length > LIVE_LIMITS.maxRules) out.push({ field: 'rules', message: `At most ${LIVE_LIMITS.maxRules} rules are allowed.` });
  for (const rule of rules) {
    const text = rule.description.trim();
    if (!text) out.push({ field: `rule:${rule.id}`, message: 'Describe every rule, or remove the empty one.' });
    else if (text.length > LIVE_LIMITS.ruleChars) {
      out.push({ field: `rule:${rule.id}`, message: `Rule descriptions are limited to ${LIVE_LIMITS.ruleChars} characters.` });
    }
    if (!Number.isFinite(rule.weight) || rule.weight < LIVE_LIMITS.weight.min || rule.weight > LIVE_LIMITS.weight.max) {
      out.push({ field: `ruleWeight:${rule.id}`, message: `Weights must be between ${LIVE_LIMITS.weight.min} and ${LIVE_LIMITS.weight.max}.` });
    }
  }
  return out;
}

export function findRule(rules: readonly RewardRule[] | undefined, ruleId: string): RewardRule | null {
  return rules?.find((r) => r.id === ruleId) ?? null;
}

// ───────────────────────────── feed helpers ─────────────────────────────

const HEADER_NAME_RE = /^[!#$%&'*+.^_`|~0-9A-Za-z-]+$/;

/** Parses "Name: value" lines. Empty lines are ignored. */
export function parseHeaders(text: string): { headers: Record<string, string>; errors: string[] } {
  const headers: Record<string, string> = {};
  const errors: string[] = [];
  text.split(/\r?\n/).forEach((line, i) => {
    const trimmed = line.trim();
    if (!trimmed) return;
    const idx = trimmed.indexOf(':');
    const name = idx > 0 ? trimmed.slice(0, idx).trim() : '';
    if (!name || !HEADER_NAME_RE.test(name)) {
      errors.push(`Header line ${i + 1}: use "Name: value".`);
      return;
    }
    headers[name] = trimmed.slice(idx + 1).trim();
  });
  return { headers, errors };
}

export function headersToText(headers: Record<string, string> | null | undefined): string {
  return Object.entries(headers ?? {})
    .map(([k, v]) => `${k}: ${v}`)
    .join('\n');
}

function isHttpUrl(value: string): boolean {
  try {
    const u = new URL(value);
    return u.protocol === 'http:' || u.protocol === 'https:';
  } catch {
    return false;
  }
}

function trimOrNull(value: string | null | undefined): string | null {
  const v = (value ?? '').trim();
  return v ? v : null;
}

/** Trimmed feed source; HTTP headers come from the "Name: value" text. */
export function normalizeFeed(feed: LiveFeedSource, httpHeadersText: string): LiveFeedSource {
  switch (feed.kind) {
    case 'stream_command':
    case 'poll_command':
      return { kind: feed.kind, command: feed.command.trim() };
    case 'http': {
      const body = feed.method === 'POST' ? trimOrNull(feed.body) : null;
      return {
        kind: 'http',
        url: feed.url.trim(),
        method: feed.method === 'POST' ? 'POST' : 'GET',
        headers: parseHeaders(httpHeadersText).headers,
        body,
        jsonPath: trimOrNull(feed.jsonPath),
      };
    }
    case 'file':
      return { kind: 'file', path: stripQuotes(feed.path), format: feed.format === 'csv' ? 'csv' : 'jsonl' };
    case 'replay':
      return {
        kind: 'replay',
        path: stripQuotes(feed.path),
        format: feed.format === 'csv' ? 'csv' : 'jsonl',
        speed: clampNumber(feed.speed, LIVE_LIMITS.replaySpeed.min, LIVE_LIMITS.replaySpeed.max, LIVE_DEFAULTS.replaySpeed),
      };
    case 'agent_built':
      return { kind: 'agent_built', description: feed.description.trim() };
    default:
      return feed;
  }
}

function stripQuotes(p: string): string {
  return p.trim().replace(/^"(.*)"$/, '$1');
}

/** One-line description of a feed source for summaries. */
export function describeFeed(feed: LiveFeedSource): string {
  switch (feed.kind) {
    case 'stream_command':
    case 'poll_command':
      return feed.command.trim() || 'No command yet';
    case 'http':
      return feed.url.trim() ? `${feed.method} ${feed.url.trim()}${feed.jsonPath ? ` → ${feed.jsonPath}` : ''}` : 'No URL yet';
    case 'file':
      return feed.path.trim() ? `${basename(feed.path.trim())} (${feed.format.toUpperCase()})` : 'No file yet';
    case 'replay':
      return feed.path.trim()
        ? `${basename(feed.path.trim())} · ${feed.speed === 0 ? 'max speed' : `${feed.speed}/s`}`
        : 'No recording yet';
    case 'agent_built':
      return feed.description.trim() || 'No description yet';
    default:
      return '';
  }
}

export interface ObservationField {
  key: string;
  type: string;
  sample: string;
}

function typeLabel(value: unknown): string {
  if (value === null) return 'null';
  if (Array.isArray(value)) return `array(${value.length})`;
  return typeof value;
}

/** Top-level fields of an observation (helps writing reward rules). */
export function observationFields(observation: unknown, max = 24): ObservationField[] {
  if (observation && typeof observation === 'object' && !Array.isArray(observation)) {
    return Object.entries(observation as Record<string, unknown>)
      .slice(0, max)
      .map(([key, value]) => ({ key, type: typeLabel(value), sample: previewJson(value, 40) }));
  }
  return [{ key: 'value', type: typeLabel(observation), sample: previewJson(observation, 40) }];
}

// ───────────────────────────── validation ─────────────────────────────

export interface LiveIssue {
  /** Wizard step index */
  step: number;
  /** Field name (see liveFieldId) */
  field: string;
  message: string;
}

export function liveFieldId(field: string): string {
  return `lc-rl-f-${field.replace(/[^A-Za-z0-9_-]/g, '-')}`;
}

function inRange(n: number, r: { min: number; max: number }): boolean {
  return Number.isFinite(n) && n >= r.min && n <= r.max;
}

function isIntInRange(n: number, r: { min: number; max: number }): boolean {
  return Number.isInteger(n) && inRange(n, r);
}

function clampNumber(value: unknown, min: number, max: number, fallback: number): number {
  const n = typeof value === 'number' ? value : typeof value === 'string' && value.trim() ? Number(value) : NaN;
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, n));
}

function clampInt(value: unknown, r: { min: number; max: number }, fallback: number): number {
  return Math.round(clampNumber(value, r.min, r.max, fallback));
}

function modelIssue(name: string, models: readonly ModelInfo[]): string | null {
  if (models.length === 0 || !name) return null;
  return models.some((m) => m.name === name) ? null : `${name} is not installed.`;
}

/** All problems of a draft. An empty list means the run can be created and started. */
export function validateLiveDraft(draft: LiveWizardDraft, models: readonly ModelInfo[] = []): LiveIssue[] {
  const issues: LiveIssue[] = [];
  const add = (step: number, field: string, message: string) => issues.push({ step, field, message });
  const L = LIVE_LIMITS;
  const live = draft.live;

  // 01 objective
  const objective = live.objective.trim();
  if (!objective) add(0, 'objective', 'Describe what the policy should learn to do best.');
  else if (objective.length > L.objectiveChars) add(0, 'objective', `The objective is too long (at most ${L.objectiveChars} characters).`);
  if ((live.mission ?? '').trim().length > L.missionChars) add(0, 'mission', `The mission is too long (at most ${L.missionChars} characters).`);
  if (live.episodeSeconds != null && !inRange(live.episodeSeconds, L.episodeSeconds)) {
    add(0, 'episodeSeconds', `The round length must be empty (none) or ${L.episodeSeconds.min}–${L.episodeSeconds.max} seconds.`);
  }
  if (live.maxEntriesPerEpisode != null && !isIntInRange(live.maxEntriesPerEpisode, L.maxEntriesPerEpisode)) {
    add(0, 'maxEntriesPerEpisode', `Max entries per round must be empty (no limit) or a whole number of at least ${L.maxEntriesPerEpisode.min}.`);
  }

  // 02 data
  const feed = live.feed;
  switch (feed.kind) {
    case 'stream_command':
    case 'poll_command':
      if (!feed.command.trim()) add(1, 'feed.command', 'Enter the command that prints observations.');
      else if (feed.command.length > L.commandChars) add(1, 'feed.command', 'The command is too long.');
      break;
    case 'http': {
      const url = feed.url.trim();
      if (!url) add(1, 'feed.url', 'Enter the URL to fetch.');
      else if (!isHttpUrl(url)) add(1, 'feed.url', 'The URL must start with http:// or https://.');
      const { errors } = parseHeaders(draft.httpHeadersText);
      if (errors.length > 0) add(1, 'feed.headers', errors[0]);
      if (feed.jsonPath && /\s/.test(feed.jsonPath.trim())) add(1, 'feed.jsonPath', 'The JSON path must not contain spaces (e.g. data.price).');
      break;
    }
    case 'file':
      if (!feed.path.trim()) add(1, 'feed.path', 'Enter the file to follow.');
      break;
    case 'replay':
      if (!feed.path.trim()) add(1, 'feed.path', 'Enter the recorded data file.');
      if (!inRange(feed.speed, L.replaySpeed)) add(1, 'feed.speed', `Speed must be between ${L.replaySpeed.min} and ${L.replaySpeed.max} observations per second.`);
      break;
    case 'agent_built':
      if (!feed.description.trim()) add(1, 'feed.description', 'Describe the data the agent should fetch.');
      break;
    default:
      break;
  }
  if (!inRange(live.intervalSeconds, L.intervalSeconds)) {
    add(1, 'intervalSeconds', `The interval must be between ${L.intervalSeconds.min} and ${L.intervalSeconds.max} seconds.`);
  }
  // §21: extra data sources and old data (rows the user is still filling in are reported, empty lists are fine)
  const dataSourceProblem = dataSourcesProblem(live.dataSources ?? null);
  if (dataSourceProblem) add(1, 'dataSources', dataSourceProblem);
  const historyProblem = historySourcesProblem(live.history ?? null);
  if (historyProblem) add(1, 'history', historyProblem);

  // 03 rewards — an empty list is valid: the run derives the rules at draft / start (§14.1)
  if (live.rewardRules.length > L.maxRules) add(2, 'rules', `At most ${L.maxRules} rules are allowed.`);
  for (const rule of live.rewardRules) {
    if (!rule.description.trim()) add(2, `rule:${rule.id}`, 'Describe every rule, or remove the empty one.');
    else if (rule.description.trim().length > L.ruleChars) add(2, `rule:${rule.id}`, `Rule descriptions are limited to ${L.ruleChars} characters.`);
    if (!inRange(rule.weight, L.weight)) add(2, `ruleWeight:${rule.id}`, `Weights must be between ${L.weight.min} and ${L.weight.max}.`);
  }
  if (!isIntInRange(live.rewardDelaySteps, L.rewardDelaySteps)) {
    add(2, 'rewardDelaySteps', `The reward delay must be a whole number of steps between ${L.rewardDelaySteps.min} and ${L.rewardDelaySteps.max}.`);
  }
  if (live.budgetCash != null && !inRange(live.budgetCash, L.budgetCash)) {
    add(2, 'budgetCash', 'The reset budget must be empty (the environment default) or an amount greater than 0.');
  }

  // 04 policy
  if (live.policyKind === 'llm') {
    if (!trimOrNull(live.policyModel)) add(3, 'policyModel', 'Choose the model that decides each step.');
    else {
      const problem = modelIssue(live.policyModel!.trim(), models);
      if (problem) add(3, 'policyModel', problem);
    }
  }
  if (!inRange(live.decisionTimeoutSeconds, L.decisionTimeoutSeconds)) {
    add(3, 'decisionTimeoutSeconds', `The decision timeout must be between ${L.decisionTimeoutSeconds.min} and ${L.decisionTimeoutSeconds.max} seconds.`);
  }

  // 05 learning
  if (live.learnEveryObservations !== null && !isIntInRange(live.learnEveryObservations, L.learnEveryObservations)) {
    add(4, 'learnEveryObservations', `Learn every ${L.learnEveryObservations.min}–${L.learnEveryObservations.max} observations (improvement needs at least ${MIN_REWARDED_STEPS_TO_LEARN} rewarded steps).`);
  }
  if (live.learnEveryMinutes !== null && !isIntInRange(live.learnEveryMinutes, L.learnEveryMinutes)) {
    add(4, 'learnEveryMinutes', `Learn every ${L.learnEveryMinutes.min}–${L.learnEveryMinutes.max} minutes.`);
  }
  if (!isIntInRange(live.evaluationWindow, L.evaluationWindow)) {
    add(4, 'evaluationWindow', `The evaluation window must be ${L.evaluationWindow.min}–${L.evaluationWindow.max} observations.`);
  }
  if (!inRange(live.promoteMarginPct, L.promoteMarginPct)) {
    add(4, 'promoteMarginPct', `The promote margin must be between ${L.promoteMarginPct.min} and ${L.promoteMarginPct.max} %.`);
  }
  if (live.shadowChallenger && !isIntInRange(live.shadowObservations, L.shadowObservations)) {
    add(4, 'shadowObservations', `A shadow run needs ${L.shadowObservations.min}–${L.shadowObservations.max} observations.`);
  }
  if (live.maxPolicyVersions !== null && !isIntInRange(live.maxPolicyVersions, L.maxPolicyVersions)) {
    add(4, 'maxPolicyVersions', `Max versions must be empty (unlimited) or ${L.maxPolicyVersions.min}–${L.maxPolicyVersions.max}.`);
  }
  if (!isIntInRange(draft.stepsPerIteration, L.stepsPerIteration)) {
    add(4, 'stepsPerIteration', `Builder steps per cycle must be ${L.stepsPerIteration.min}–${L.stepsPerIteration.max}.`);
  }
  if (draft.maxMinutes !== null && !isIntInRange(draft.maxMinutes, L.maxMinutes)) {
    add(4, 'maxMinutes', `The time budget must be empty (no limit) or ${L.maxMinutes.min}–${L.maxMinutes.max} minutes.`);
  }

  // 06 workspace & models
  if (!draft.workspace.trim()) add(5, 'workspace', 'Choose a folder: an existing program, or an empty folder to build it fully.');
  if (!draft.builderModel.trim()) add(5, 'builderModel', 'Choose the builder model.');
  else {
    const problem = modelIssue(draft.builderModel.trim(), models);
    if (problem) add(5, 'builderModel', problem);
  }
  if (draft.judgeModel) {
    const problem = modelIssue(draft.judgeModel.trim(), models);
    if (problem) add(5, 'judgeModel', problem);
  }
  if (live.actionMode === 'live' && !draft.liveAcknowledged) {
    add(5, 'liveAcknowledged', 'Confirm that you are responsible for what the policy does in live mode, or switch back to shadow.');
  }
  return issues;
}

export function issuesForStep(issues: readonly LiveIssue[], step: number): LiveIssue[] {
  return issues.filter((i) => i.step === step);
}

// ───────────────────────────── request building ─────────────────────────────

export function deriveLiveTitle(objective: string, max = 60): string {
  const firstLine = objective.split(/\r?\n/).find((l) => l.trim()) ?? '';
  const text = firstLine
    .replace(/\s+/g, ' ')
    .trim()
    .replace(/^learn (how )?to\s+/i, '')
    .replace(/[.!?]+$/, '');
  if (!text) return '';
  const cap = text.charAt(0).toUpperCase() + text.slice(1);
  if (cap.length <= max) return cap;
  const cut = cap.slice(0, max - 1);
  const space = cut.lastIndexOf(' ');
  return `${(space > max * 0.5 ? cut.slice(0, space) : cut).trimEnd()}…`;
}

/** Normalized LiveConfig from the draft (numbers clamped, live mode only with the acknowledgement). */
export function buildLiveConfig(draft: LiveWizardDraft): LiveConfig {
  const L = LIVE_LIMITS;
  const D = LIVE_DEFAULTS;
  const live = draft.live;
  const policyModel = live.policyKind === 'llm' || live.policyKind === 'auto' ? trimOrNull(live.policyModel) : null;
  return {
    objective: live.objective.trim(),
    feed: normalizeFeed(live.feed, draft.httpHeadersText),
    intervalSeconds: Math.round(clampNumber(live.intervalSeconds, L.intervalSeconds.min, L.intervalSeconds.max, D.intervalSeconds) * 100) / 100,
    rewardRules: sanitizeRules(live.rewardRules),
    rewardMode: live.rewardMode,
    rewardDelaySteps: clampInt(live.rewardDelaySteps, L.rewardDelaySteps, D.rewardDelaySteps),
    actionMode: live.actionMode === 'live' && draft.liveAcknowledged ? 'live' : 'shadow',
    policyKind: live.policyKind,
    policyModel,
    runtime: live.runtime === 'node' ? 'node' : 'python',
    learnEveryObservations:
      live.learnEveryObservations === null ? null : clampInt(live.learnEveryObservations, L.learnEveryObservations, D.learnEveryObservations),
    learnEveryMinutes: live.learnEveryMinutes === null ? null : clampInt(live.learnEveryMinutes, L.learnEveryMinutes, D.learnEveryMinutes),
    evaluationWindow: clampInt(live.evaluationWindow, L.evaluationWindow, D.evaluationWindow),
    promoteMarginPct: Math.round(clampNumber(live.promoteMarginPct, L.promoteMarginPct.min, L.promoteMarginPct.max, D.promoteMarginPct) * 10) / 10,
    shadowChallenger: live.shadowChallenger,
    shadowObservations: clampInt(live.shadowObservations, L.shadowObservations, D.shadowObservations),
    maxPolicyVersions: live.maxPolicyVersions === null ? null : clampInt(live.maxPolicyVersions, L.maxPolicyVersions, 10),
    decisionTimeoutSeconds: Math.round(clampNumber(live.decisionTimeoutSeconds, L.decisionTimeoutSeconds.min, L.decisionTimeoutSeconds.max, D.decisionTimeoutSeconds) * 10) / 10,
    ...(live.policyDir !== undefined ? { policyDir: trimOrNull(live.policyDir)?.replace(/[\\/]+$/, '') || null } : {}),
    ...(live.sourceTagTemplate !== undefined ? { sourceTagTemplate: trimOrNull(live.sourceTagTemplate) } : {}),
    rewardDelayAuto: live.rewardDelayAuto !== false,
    mission: trimOrNull(live.mission)?.slice(0, L.missionChars) ?? null,
    episodeSeconds: optionalPositive(live.episodeSeconds, L.episodeSeconds, 100),
    maxEntriesPerEpisode: optionalPositive(live.maxEntriesPerEpisode, L.maxEntriesPerEpisode, 1),
    resetBudgetOnNewChampion: live.resetBudgetOnNewChampion !== false,
    budgetCash: optionalPositive(live.budgetCash, L.budgetCash, 100),
    // §19: empty rows are dropped; no facts = null
    baseFacts: sanitizeBaseFacts(live.baseFacts),
    baseLocked: live.baseLocked !== false,
    // §21: canonical shape (unusable rows dropped); no entries = null
    dataSources: sanitizeDataSources(live.dataSources),
    history: sanitizeHistorySources(live.history),
  };
}

/** null for empty / invalid values (off), otherwise clamped and rounded to `1 / scale` (scale 1 = whole numbers). */
function optionalPositive(value: number | null | undefined, r: { min: number; max: number }, scale: number): number | null {
  if (value === null || value === undefined || !Number.isFinite(value) || value <= 0) return null;
  return Math.round(Math.min(r.max, Math.max(r.min, value)) * scale) / scale;
}

/** Full Reinforce config for a LIVE run (goal-run fields get neutral values). */
export function buildLiveReinforceConfig(draft: LiveWizardDraft): ReinforceConfig {
  const live = buildLiveConfig(draft);
  return {
    kind: 'live',
    goal: live.objective,
    workspace: stripQuotes(draft.workspace),
    successCriteria: describeRewardRules(live.rewardRules),
    checks: [],
    appStartCommand: null,
    appUrl: null,
    appReadyPattern: null,
    builderModel: draft.builderModel.trim(),
    judgeModel: trimOrNull(draft.judgeModel),
    effort: draft.effort,
    contextWindow: draft.contextWindow,
    // Goal-run limit (1–100); live runs are bounded by live.maxPolicyVersions.
    maxIterations: Math.min(100, Math.max(1, live.maxPolicyVersions ?? 100)),
    maxMinutes: draft.maxMinutes === null ? null : clampInt(draft.maxMinutes, LIVE_LIMITS.maxMinutes, 60),
    targetScore: 90,
    patience: 3,
    stepsPerIteration: clampInt(draft.stepsPerIteration, LIVE_LIMITS.stepsPerIteration, LIVE_DEFAULTS.stepsPerIteration),
    yolo: draft.yolo,
    keepBest: true,
    live,
    // Autopilot never waits for the user, which needs YOLO (§13.1).
    autopilot: draft.autopilot && draft.yolo,
  };
}

export function buildCreateLiveRunRequest(draft: LiveWizardDraft, start: boolean): CreateReinforceRunRequest {
  const config = buildLiveReinforceConfig(draft);
  const title = cleanTitle(draft.title) || deriveLiveTitle(config.goal) || 'Live run';
  return { config, title, start };
}

function cleanTitle(title: string): string {
  return title.replace(/\s+/g, ' ').trim().slice(0, 200);
}

// ───────────────────────────── prefilled configs & editing a run ─────────────────────────────

/** A feed source from a stored / coordinator-drafted config, completed with the defaults of its kind. */
function completeFeed(feed: LiveFeedSource | null | undefined): LiveFeedSource {
  const defaults = defaultFeedDrafts();
  const kind = feed && typeof feed === 'object' ? (feed as { kind?: unknown }).kind : undefined;
  if (typeof kind !== 'string' || !(FEED_KINDS as readonly string[]).includes(kind)) return defaults.poll_command;
  const f = feed as LiveFeedSource;
  if (f.kind === 'http') return { ...defaults.http, ...f, kind: 'http', headers: { ...(f.headers ?? {}) } };
  return { ...defaults[f.kind], ...f } as LiveFeedSource;
}

export interface DraftFromConfigOptions {
  /** Title field value ('' = derived from the objective) */
  title?: string;
  /** Live action mode was already confirmed (editing a run that acts live) */
  acknowledged?: boolean;
  step?: number;
}

/**
 * Wizard draft for an existing config — a run being edited, or a prefilled new run (e.g. a coordinator draft). The
 * inverse of `buildLiveReinforceConfig`: missing values fall back to the defaults, explicit nulls (off / unlimited)
 * are kept, the feed's inputs are placed under its kind.
 */
export function draftFromConfig(config: ReinforceConfig, init: LiveDraftInit, opts: DraftFromConfigOptions = {}): LiveWizardDraft {
  const defaults = defaultLiveConfig();
  const src = config.live ?? null;
  const feed = completeFeed(src?.feed);
  const live: LiveConfig = {
    ...defaults,
    ...(src ?? {}),
    objective: src?.objective || config.goal || '',
    feed,
    rewardRules: Array.isArray(src?.rewardRules) && src.rewardRules.length > 0 ? src.rewardRules.map((r) => ({ ...r })) : defaultRewardRules(),
  };
  for (const key of Object.keys(defaults) as (keyof LiveConfig)[]) {
    if (live[key] === undefined) (live as unknown as Record<string, unknown>)[key] = defaults[key];
  }
  const feeds = { ...defaultFeedDrafts(), [feed.kind]: feed } as FeedDrafts;
  return {
    step: Math.min(LIVE_WIZARD_STEPS.length - 1, Math.max(0, Math.floor(opts.step ?? 0))),
    title: opts.title ?? '',
    live,
    feeds,
    httpHeadersText: feed.kind === 'http' ? headersToText(feed.headers) : '',
    workspace: config.workspace ?? '',
    builderModel: config.builderModel || init.builderModel,
    judgeModel: config.judgeModel ?? null,
    effort: config.effort ?? init.effort,
    contextWindow: config.contextWindow > 0 ? config.contextWindow : init.contextWindow,
    yolo: config.yolo ?? true,
    // Autopilot is only on when the config says so (§13.1: `autopilot === true`); a config without the field is off.
    autopilot: config.autopilot === true && (config.yolo ?? true),
    maxMinutes: config.maxMinutes ?? null,
    stepsPerIteration: config.stepsPerIteration > 0 ? config.stepsPerIteration : LIVE_DEFAULTS.stepsPerIteration,
    liveAcknowledged: live.actionMode === 'live' && opts.acknowledged === true,
  };
}

/** Identity of a run's saved settings (detects changes made elsewhere while a form is open). */
export function configKey(config: ReinforceConfig, title = ''): string {
  return JSON.stringify([title, config]);
}

/** An edit form of an existing run, kept in the live store so it survives closing the settings panel. */
export interface LiveEditDraft {
  draft: LiveWizardDraft;
  /** The form as seeded from the run: the baseline of the diff sent with PATCH */
  base: LiveWizardDraft;
  /** configKey of the run settings the form was seeded from */
  baseKey: string;
}

/** Settings that can be locked for an existing run. */
export type LiveLockGroup =
  | 'workspace'
  | 'feed'
  | 'runtime'
  | 'rewardMode'
  | 'rewardDelaySteps'
  | 'actionMode'
  | 'policyKind'
  | 'policyDir'
  | 'sourceTagTemplate';
export type LiveLocks = Partial<Record<LiveLockGroup, string>>;

export const LOCK_REASON_SETUP = 'Fixed once setup has run — start a new run to change it.';
export const LOCK_REASON_RUNNING = "Can't change while the run is running — pause it first.";

/**
 * Settings that can't change for a run in `status` (null = a new run). Mirrors the server (SPEC-PHASE3 §10.1):
 * drafts accept everything; after setup the workspace, feed and runtime need a new run; while running only the HOT
 * fields (HOT_CONFIG_FIELDS / HOT_LIVE_FIELDS) may change.
 */
export function liveEditLocks(status: ReinforceStatus | null): LiveLocks {
  if (status === null || status === 'draft') return {};
  const locks: LiveLocks = { workspace: LOCK_REASON_SETUP, feed: LOCK_REASON_SETUP, runtime: LOCK_REASON_SETUP };
  if (status === 'running') {
    locks.rewardMode = LOCK_REASON_RUNNING;
    locks.rewardDelaySteps = LOCK_REASON_RUNNING;
    locks.actionMode = LOCK_REASON_RUNNING;
    locks.policyKind = LOCK_REASON_RUNNING;
    locks.policyDir = LOCK_REASON_RUNNING;
    locks.sourceTagTemplate = LOCK_REASON_RUNNING;
  }
  return locks;
}

/** Lock group of a validation field (see validateLiveDraft), null when it is never locked. */
export function lockGroupOf(field: string): LiveLockGroup | null {
  if (field === 'workspace') return 'workspace';
  if (field.startsWith('feed.')) return 'feed';
  if (field === 'rewardDelaySteps') return 'rewardDelaySteps';
  if (field === 'liveAcknowledged') return 'actionMode';
  return null;
}

export const LIVE_CONFIG_LABELS: Record<keyof LiveConfig, string> = {
  objective: 'Objective',
  feed: 'Data source',
  intervalSeconds: 'Interval',
  rewardRules: 'Reward rules',
  rewardMode: 'Reward mode',
  rewardDelaySteps: 'Reward delay',
  actionMode: 'Action mode',
  policyKind: 'Policy kind',
  policyModel: 'Policy model',
  runtime: 'Runtime',
  learnEveryObservations: 'Learn every N observations',
  learnEveryMinutes: 'Learn every M minutes',
  learnEveryTrades: 'Review every N settled bets',
  marketCheckEveryTrades: 'Market check every N settled bets',
  evaluationWindow: 'Evaluation window',
  promoteMarginPct: 'Promote margin',
  shadowChallenger: 'Shadow challenger',
  shadowObservations: 'Shadow observations',
  maxPolicyVersions: 'Max policy versions',
  decisionTimeoutSeconds: 'Decision timeout',
  policyDir: 'Policy folder',
  sourceTagTemplate: 'Source tag',
  rewardDelayAuto: 'Reward delay from reward module',
  mission: 'Mission',
  episodeSeconds: 'Round length (s)',
  maxEntriesPerEpisode: 'Max entries per round',
  resetBudgetOnNewChampion: 'Reset the paper budget when a new version takes over',
  budgetCash: 'Reset budget to ($)',
  baseFacts: 'Base facts',
  baseLocked: 'Base locked',
  dataSources: 'Data sources',
  history: 'Old data',
};

const LIVE_KEY_LOCKS: Partial<Record<keyof LiveConfig, LiveLockGroup>> = {
  feed: 'feed',
  runtime: 'runtime',
  rewardMode: 'rewardMode',
  rewardDelaySteps: 'rewardDelaySteps',
  actionMode: 'actionMode',
  policyKind: 'policyKind',
  policyDir: 'policyDir',
  sourceTagTemplate: 'sourceTagTemplate',
};

type EditableTopField =
  | 'workspace'
  | 'builderModel'
  | 'judgeModel'
  | 'effort'
  | 'contextWindow'
  | 'yolo'
  | 'autopilot'
  | 'maxMinutes'
  | 'stepsPerIteration';

const TOP_FIELDS: readonly { key: EditableTopField; label: string; lock: LiveLockGroup | null }[] = [
  { key: 'workspace', label: 'Workspace', lock: 'workspace' },
  { key: 'builderModel', label: 'Builder model', lock: null },
  { key: 'judgeModel', label: 'Judge model', lock: null },
  { key: 'effort', label: 'Effort', lock: null },
  { key: 'contextWindow', label: 'Context window', lock: null },
  { key: 'yolo', label: 'YOLO mode', lock: null },
  { key: 'autopilot', label: 'Autopilot', lock: null },
  { key: 'maxMinutes', label: 'Time budget', lock: null },
  { key: 'stepsPerIteration', label: 'Builder steps per cycle', lock: null },
];

function sameValue(a: unknown, b: unknown): boolean {
  return a === b || JSON.stringify(a) === JSON.stringify(b);
}

export interface LivePatchResult {
  /** PATCH /api/reinforce/:id body: only what the user changed (`config.live` is partial — merged by the server) */
  request: UpdateReinforceRunRequest;
  /** Labels of the settings that will be saved */
  changed: string[];
  /** Labels of changed settings that can't be saved in the run's current status (left out of the request) */
  refused: string[];
}

/**
 * Diff of an edit form against the form it was seeded from. Both sides go through the same normalization, so values
 * the user didn't touch are never sent (even when outside the wizard's limits), and changes made elsewhere in the
 * meantime (e.g. by the coordinator) are not reverted. Derived fields travel with their source: goal with the
 * objective, successCriteria with the rules, maxIterations with maxPolicyVersions.
 */
export function buildLivePatch(base: LiveWizardDraft, draft: LiveWizardDraft, locks: LiveLocks = {}): LivePatchResult {
  const a = buildLiveReinforceConfig(base);
  const b = buildLiveReinforceConfig(draft);
  const config: Partial<ReinforceConfig> = {};
  const live: Partial<LiveConfig> = {};
  const changed: string[] = [];
  const refused: string[] = [];

  const title = cleanTitle(draft.title);
  if (title && title !== cleanTitle(base.title)) changed.push('Title');

  for (const f of TOP_FIELDS) {
    if (sameValue(a[f.key], b[f.key])) continue;
    if (f.lock && locks[f.lock]) {
      refused.push(f.label);
      continue;
    }
    (config as Record<string, unknown>)[f.key] = b[f.key];
    changed.push(f.label);
  }
  const la = a.live as LiveConfig;
  const lb = b.live as LiveConfig;
  for (const key of Object.keys(LIVE_CONFIG_LABELS) as (keyof LiveConfig)[]) {
    if (sameValue(la[key], lb[key])) continue;
    const lock = LIVE_KEY_LOCKS[key];
    if (lock && locks[lock]) {
      refused.push(LIVE_CONFIG_LABELS[key]);
      continue;
    }
    (live as Record<string, unknown>)[key] = lb[key];
    changed.push(LIVE_CONFIG_LABELS[key]);
  }
  // §14.1: derived rules the user reworded become their own.
  if (live.rewardRules) live.rewardRules = markEditedRules(la.rewardRules, live.rewardRules);
  if (Object.keys(live).length > 0) {
    // Partial on purpose: the server merges `live` over the run's current live config.
    config.live = live as LiveConfig;
    if ('objective' in live) config.goal = lb.objective;
    if ('rewardRules' in live) config.successCriteria = b.successCriteria;
    if ('maxPolicyVersions' in live) config.maxIterations = b.maxIterations;
  }

  const request: UpdateReinforceRunRequest = {};
  if (title && title !== cleanTitle(base.title)) request.title = title;
  if (Object.keys(config).length > 0) request.config = config;
  return { request, changed, refused };
}

const UNKNOWN_FIELD = Symbol('unknown-field');

function fieldValue(field: string, d: LiveWizardDraft): unknown {
  if (field.startsWith('feed.')) return [d.live.feed, d.live.feed.kind === 'http' ? d.httpHeadersText : ''];
  if (field === 'rules' || field.startsWith('rule:') || field.startsWith('ruleWeight:')) return d.live.rewardRules;
  switch (field) {
    case 'policyModel':
      return [d.live.policyKind, d.live.policyModel];
    case 'shadowObservations':
      return [d.live.shadowChallenger, d.live.shadowObservations];
    case 'liveAcknowledged':
      return [d.live.actionMode, d.liveAcknowledged];
    case 'dataSources':
      return d.live.dataSources ?? null;
    case 'history':
      return d.live.history ?? null;
    case 'workspace':
    case 'builderModel':
    case 'judgeModel':
    case 'stepsPerIteration':
    case 'maxMinutes':
    case 'autopilot':
      return d[field];
    default:
      return field in d.live ? (d.live as unknown as Record<string, unknown>)[field] : UNKNOWN_FIELD;
  }
}

/**
 * Validation of an edit form. `all` = every problem of editable fields (shown, and blocking a start); `blocking` = the
 * problems of fields the user changed (they block saving — untouched values were already accepted by the server).
 */
export function validateLiveEdit(
  draft: LiveWizardDraft,
  base: LiveWizardDraft,
  models: readonly ModelInfo[] = [],
  locks: LiveLocks = {},
): { all: LiveIssue[]; blocking: LiveIssue[] } {
  const all = validateLiveDraft(draft, models).filter((i) => {
    const group = lockGroupOf(i.field);
    return !(group && locks[group]);
  });
  const blocking = all.filter((i) => {
    const now = fieldValue(i.field, draft);
    return now === UNKNOWN_FIELD || !sameValue(now, fieldValue(i.field, base));
  });
  return { all, blocking };
}

/** Short summary per wizard step for the step rail. */
export function stepSummary(draft: LiveWizardDraft, step: number): string {
  const live = draft.live;
  switch (step) {
    case 0:
      return deriveLiveTitle(live.objective, 42) || 'Not set';
    case 1:
      return `${FEED_KIND_INFO[live.feed.kind].label} · ${formatSeconds(live.intervalSeconds)}`;
    case 2: {
      if (live.rewardRules.length === 0) return `Worked out at start · ${REWARD_MODE_INFO[live.rewardMode].label}`;
      const plus = live.rewardRules.filter((r) => r.sign === '+').length;
      const minus = live.rewardRules.length - plus;
      return `${plus} + · ${minus} ${MINUS} · ${REWARD_MODE_INFO[live.rewardMode].label}`;
    }
    case 3:
      return `${POLICY_KIND_INFO[live.policyKind].label} · ${RUNTIME_INFO[live.runtime].label}`;
    case 4:
      return learnTriggerText(live, true);
    case 5:
      return draft.workspace.trim() ? `${basename(draft.workspace.trim())} · ${live.actionMode === 'live' ? 'LIVE' : 'Shadow'}` : 'Not set';
    default:
      return '';
  }
}

export function formatSeconds(seconds: number): string {
  if (!Number.isFinite(seconds)) return '—';
  if (seconds < 60) return `${Math.round(seconds * 100) / 100} s`;
  if (seconds < 3600) return `${Math.round((seconds / 60) * 10) / 10} min`;
  return `${Math.round((seconds / 3600) * 10) / 10} h`;
}

export function learnTriggerText(live: Pick<LiveConfig, 'learnEveryObservations' | 'learnEveryMinutes'> & Partial<Pick<LiveConfig, 'learnEveryTrades'>>, short = false): string {
  const parts: string[] = [];
  // §22.2: a bet count replaces the observation count
  if (typeof live.learnEveryTrades === 'number') parts.push(`${live.learnEveryTrades} settled bets`);
  else if (live.learnEveryObservations !== null) parts.push(`${live.learnEveryObservations} obs`);
  if (live.learnEveryMinutes !== null) parts.push(`${live.learnEveryMinutes} min`);
  if (parts.length === 0) return short ? 'Manual only' : 'Only when you press Learn now';
  return short ? `Every ${parts.join(' / ')}` : `Every ${parts.join(' or ')}, whichever comes first`;
}

// ───────────────────────────── step / metrics / series merging ─────────────────────────────

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function numOrNull(v: unknown): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

/** Signals a policy reports with a decision (§12.1): named numbers, strings and booleans; null when there are none. */
export const MAX_SIGNALS = 64;

export type StepSignals = NonNullable<LiveStep['signals']>;

export function toSignals(raw: unknown): StepSignals | null {
  if (!isRecord(raw)) return null;
  const out: StepSignals = {};
  let n = 0;
  for (const [key, value] of Object.entries(raw)) {
    if (n >= MAX_SIGNALS) break;
    if (typeof value === 'boolean' || (typeof value === 'number' && Number.isFinite(value))) out[key] = value;
    else if (typeof value === 'string') out[key] = value.length > 200 ? `${value.slice(0, 199)}…` : value;
    else continue;
    n++;
  }
  return n > 0 ? out : null;
}

/** Validates a step from the wire; null when unusable. */
export function toLiveStep(raw: unknown): LiveStep | null {
  if (!isRecord(raw) || typeof raw.seq !== 'number' || !Number.isFinite(raw.seq)) return null;
  const breakdown = Array.isArray(raw.breakdown)
    ? raw.breakdown.filter(
        (b): b is { ruleId: string; value: number } => isRecord(b) && typeof b.ruleId === 'string' && typeof b.value === 'number',
      )
    : [];
  const shadow = isRecord(raw.shadow) && typeof raw.shadow.version === 'number'
    ? { version: raw.shadow.version, action: raw.shadow.action, reward: numOrNull(raw.shadow.reward) }
    : null;
  const reasoning = typeof raw.reasoning === 'string' && raw.reasoning.trim() ? raw.reasoning.replace(/\s+/g, ' ').trim() : null;
  const signals = toSignals(raw.signals);
  return {
    seq: raw.seq,
    at: typeof raw.at === 'number' && Number.isFinite(raw.at) ? raw.at : 0,
    observation: raw.observation,
    action: raw.action,
    reward: numOrNull(raw.reward),
    breakdown,
    policyVersion: typeof raw.policyVersion === 'number' ? raw.policyVersion : 0,
    shadow,
    error: typeof raw.error === 'string' && raw.error ? raw.error : null,
    // Older logs have neither field (§12.4): they stay plain steps.
    ...(reasoning !== null ? { reasoning } : {}),
    ...(signals !== null ? { signals } : {}),
  };
}

function sameSignals(a: StepSignals | null | undefined, b: StepSignals | null | undefined): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  const ka = Object.keys(a);
  if (ka.length !== Object.keys(b).length) return false;
  return ka.every((k) => a[k] === b[k]);
}

function sameStep(a: LiveStep, b: LiveStep): boolean {
  if (
    a.at !== b.at ||
    a.reward !== b.reward ||
    a.error !== b.error ||
    a.policyVersion !== b.policyVersion ||
    a.breakdown.length !== b.breakdown.length ||
    (a.shadow?.version ?? null) !== (b.shadow?.version ?? null) ||
    (a.shadow?.reward ?? null) !== (b.shadow?.reward ?? null) ||
    (a.reasoning ?? null) !== (b.reasoning ?? null) ||
    !sameSignals(a.signals ?? null, b.signals ?? null)
  ) {
    return false;
  }
  return a.breakdown.every((x, i) => x.ruleId === b.breakdown[i].ruleId && x.value === b.breakdown[i].value);
}

/** Newer copy of a step wins, but a known reward never reverts to "pending" and an explanation is never lost. */
function combineStep(existing: LiveStep, incoming: LiveStep): LiveStep {
  let next = incoming;
  if (incoming.reward === null && existing.reward !== null) {
    next = { ...next, reward: existing.reward, breakdown: existing.breakdown };
  }
  if (!incoming.reasoning && existing.reasoning) next = { ...next, reasoning: existing.reasoning };
  if (!incoming.signals && existing.signals) next = { ...next, signals: existing.signals };
  if (existing.shadow && existing.shadow.reward !== null && (!next.shadow || next.shadow.reward === null)) {
    next = {
      ...next,
      shadow: next.shadow && next.shadow.version === existing.shadow.version ? { ...next.shadow, reward: existing.shadow.reward } : (next.shadow ?? existing.shadow),
    };
  }
  return next;
}

/**
 * Merges steps (ascending by seq, capped to the newest `cap`). Returns `existing` unchanged (same reference) when
 * nothing changed, so zustand selectors stay stable.
 */
export function mergeSteps(existing: LiveStep[], incoming: readonly unknown[], cap: number = LIVE_STEP_CAP): LiveStep[] {
  if (!incoming || incoming.length === 0) return existing;
  const index = new Map<number, number>();
  existing.forEach((s, i) => index.set(s.seq, i));
  let updated: LiveStep[] | null = null;
  const appended: LiveStep[] = [];
  const appendedIndex = new Map<number, number>();
  for (const raw of incoming) {
    const step = toLiveStep(raw);
    if (!step) continue;
    const i = index.get(step.seq);
    if (i !== undefined) {
      const base = (updated ?? existing)[i];
      const combined = combineStep(base, step);
      if (!sameStep(base, combined)) {
        updated ??= existing.slice();
        updated[i] = combined;
      }
      continue;
    }
    const j = appendedIndex.get(step.seq);
    if (j !== undefined) {
      appended[j] = combineStep(appended[j], step);
      continue;
    }
    appendedIndex.set(step.seq, appended.length);
    appended.push(step);
  }
  if (appended.length === 0) return updated ?? existing;
  let merged = [...(updated ?? existing), ...appended];
  const lastHeld = existing.length > 0 ? existing[existing.length - 1].seq : -Infinity;
  let sorted = appended[0].seq > lastHeld;
  for (let k = 1; sorted && k < appended.length; k++) sorted = appended[k].seq > appended[k - 1].seq;
  if (!sorted) merged.sort((a, b) => a.seq - b.seq);
  if (merged.length > cap) merged = merged.slice(merged.length - cap);
  return merged;
}

const FEED_STATUSES: readonly LiveMetrics['feedStatus'][] = ['idle', 'starting', 'running', 'stalled', 'error'];

export function toLiveMetrics(raw: unknown): LiveMetrics | null {
  if (!isRecord(raw) || typeof raw.steps !== 'number' || !Number.isFinite(raw.steps)) return null;
  return {
    steps: raw.steps,
    totalReward: typeof raw.totalReward === 'number' && Number.isFinite(raw.totalReward) ? raw.totalReward : 0,
    meanReward: numOrNull(raw.meanReward),
    rollingReward: numOrNull(raw.rollingReward),
    positiveRate: numOrNull(raw.positiveRate),
    lastObservationAt: numOrNull(raw.lastObservationAt),
    feedStatus: (FEED_STATUSES as readonly unknown[]).includes(raw.feedStatus) ? (raw.feedStatus as LiveMetrics['feedStatus']) : 'idle',
    feedError: typeof raw.feedError === 'string' && raw.feedError ? raw.feedError : null,
  };
}

function sameMetrics(a: LiveMetrics, b: LiveMetrics): boolean {
  return (
    a.steps === b.steps &&
    a.totalReward === b.totalReward &&
    a.meanReward === b.meanReward &&
    a.rollingReward === b.rollingReward &&
    a.positiveRate === b.positiveRate &&
    a.lastObservationAt === b.lastObservationAt &&
    a.feedStatus === b.feedStatus &&
    a.feedError === b.feedError
  );
}

/** Metrics snapshots arrive from two channels; a snapshot with fewer steps is stale, otherwise the latest arrival wins. */
export function newerMetrics(current: LiveMetrics | null, incoming: LiveMetrics): LiveMetrics {
  if (!current) return incoming;
  if (incoming.steps < current.steps) return current;
  return sameMetrics(current, incoming) ? current : incoming;
}

export function sameSeries(a: readonly RewardPoint[], b: readonly RewardPoint[]): boolean {
  if (a === b) return true;
  if (a.length !== b.length) return false;
  if (a.length === 0) return true;
  const la = a[a.length - 1];
  const lb = b[b.length - 1];
  return a[0].seq === b[0].seq && la.seq === lb.seq && la.reward === lb.reward && la.rolling === lb.rolling && la.version === lb.version;
}

export function toRewardSeries(raw: unknown): RewardPoint[] {
  if (!Array.isArray(raw)) return [];
  const out: RewardPoint[] = [];
  for (const p of raw) {
    if (!isRecord(p) || typeof p.seq !== 'number' || typeof p.reward !== 'number' || !Number.isFinite(p.reward)) continue;
    out.push({
      at: typeof p.at === 'number' ? p.at : 0,
      seq: p.seq,
      reward: p.reward,
      rolling: typeof p.rolling === 'number' && Number.isFinite(p.rolling) ? p.rolling : p.reward,
      version: typeof p.version === 'number' ? p.version : 0,
    });
  }
  return out;
}

/**
 * Appends rewarded steps newer than the series' last point (live extension between throttled run snapshots). The
 * rolling mean is computed over the latest known rewards; the final point snaps to `rollingHint` (the engine's exact
 * rolling reward at the end of the batch) when given. Returns `base` when nothing is appended.
 */
export function extendSeries(base: RewardPoint[], steps: readonly LiveStep[], rollingHint: number | null): RewardPoint[] {
  const lastSeq = base.length > 0 ? base[base.length - 1].seq : -Infinity;
  const fresh = steps.filter((s) => s.reward !== null && s.seq > lastSeq);
  if (fresh.length === 0) return base;
  const known = steps.filter((s) => s.reward !== null && s.seq <= lastSeq);
  const firstKnownSeq = known.length > 0 ? known[0].seq : Infinity;
  const fromSeries: number[] = [];
  for (let i = base.length - 1; i >= 0 && fromSeries.length + known.length < ROLLING_WINDOW; i--) {
    if (base[i].seq < firstKnownSeq) fromSeries.push(base[i].reward);
  }
  fromSeries.reverse();
  const window = [...fromSeries, ...known.map((s) => s.reward as number)].slice(-ROLLING_WINDOW);
  let sum = window.reduce((a, b) => a + b, 0);
  const out = base.slice();
  fresh.forEach((s, i) => {
    const reward = s.reward as number;
    window.push(reward);
    sum += reward;
    if (window.length > ROLLING_WINDOW) sum -= window.shift() as number;
    const last = i === fresh.length - 1;
    const rolling = last && rollingHint !== null ? rollingHint : sum / window.length;
    out.push({ at: s.at, seq: s.seq, reward, rolling, version: s.policyVersion });
  });
  return out.length > LIVE_SERIES_CAP ? out.slice(out.length - LIVE_SERIES_CAP) : out;
}

// ───────────────────────────── reward chart geometry ─────────────────────────────

export interface ChartTick {
  value: number;
  pos: number;
  label: string;
}

export interface RewardBar {
  x: number;
  width: number;
  /** top of the + bar (null when the bucket has no positive reward) */
  posY: number | null;
  /** bottom of the − bar */
  negY: number | null;
}

export interface RewardHoverPoint {
  x: number;
  y: number;
  seqFrom: number;
  seqTo: number;
  at: number;
  /** last reward of the bucket */
  reward: number;
  maxReward: number;
  minReward: number;
  rolling: number;
  version: number;
  count: number;
  shadowRolling: number | null;
}

export interface VersionMarker {
  x: number;
  version: number;
  seq: number;
}

export interface RewardChartModel {
  width: number;
  height: number;
  plot: { left: number; right: number; top: number; bottom: number };
  zeroY: number;
  bars: RewardBar[];
  rollingPath: string;
  shadowPath: string | null;
  shadowVersion: number | null;
  markers: VersionMarker[];
  yTicks: ChartTick[];
  xTicks: ChartTick[];
  points: RewardHoverPoint[];
  /** number of reward points in view */
  count: number;
}

export const REWARD_CHART_PADDING = { left: 52, right: 18, top: 20, bottom: 26 } as const;

function niceStep(raw: number): number {
  if (!Number.isFinite(raw) || raw <= 0) return 1;
  const exp = Math.floor(Math.log10(raw));
  const base = 10 ** exp;
  const f = raw / base;
  const nf = f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10;
  return nf * base;
}

function decimalsFor(step: number): number {
  if (step >= 1 && Number.isInteger(step)) return 0;
  const s = step.toString();
  const dot = s.indexOf('.');
  if (s.includes('e')) return Math.min(6, Math.max(0, -Math.floor(Math.log10(step)) + 1));
  return dot < 0 ? 0 : Math.min(6, s.length - dot - 1);
}

export function niceTicks(min: number, max: number, count = 4): { values: number[]; step: number } {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return { values: [], step: 1 };
  if (min === max) return { values: [min], step: 1 };
  const step = niceStep((max - min) / Math.max(1, count));
  const start = Math.ceil(min / step - 1e-9) * step;
  const values: number[] = [];
  for (let v = start; v <= max + step * 1e-9 && values.length < 50; v += step) {
    values.push(Math.abs(v) < step * 1e-9 ? 0 : Number(v.toFixed(10)));
  }
  return { values, step };
}

export function formatAxisNumber(value: number, step: number): string {
  const abs = Math.abs(value);
  let text: string;
  if (abs >= 1_000_000) text = `${trimZeros((abs / 1_000_000).toFixed(1))}M`;
  else if (abs >= 10_000) text = `${trimZeros((abs / 1000).toFixed(1))}k`;
  else text = abs.toFixed(decimalsFor(step));
  return value < 0 && Number(text.replace(/[kM]/, '')) !== 0 ? `${MINUS}${text}` : text;
}

function trimZeros(s: string): string {
  return s.includes('.') ? s.replace(/\.?0+$/, '') : s;
}

/** Rolling mean (window ROLLING_WINDOW, cumulative until full) of shadow rewards for the latest shadow version. */
function shadowRollingPoints(steps: readonly LiveStep[], seqFrom: number, seqTo: number): { version: number | null; points: { seq: number; value: number }[] } {
  let version: number | null = null;
  for (let i = steps.length - 1; i >= 0; i--) {
    const s = steps[i];
    if (s.seq < seqFrom) break;
    if (s.seq <= seqTo && s.shadow && s.shadow.reward !== null) {
      version = s.shadow.version;
      break;
    }
  }
  if (version === null) return { version: null, points: [] };
  const points: { seq: number; value: number }[] = [];
  const window: number[] = [];
  let sum = 0;
  for (const s of steps) {
    if (s.seq < seqFrom || s.seq > seqTo || !s.shadow || s.shadow.version !== version || s.shadow.reward === null) continue;
    window.push(s.shadow.reward);
    sum += s.shadow.reward;
    if (window.length > ROLLING_WINDOW) sum -= window.shift() as number;
    points.push({ seq: s.seq, value: sum / window.length });
  }
  return { version, points };
}

export interface RewardChartOptions {
  width: number;
  height: number;
  /** show only the last N reward points; null = all */
  window: number | null;
}

export function buildRewardChart(series: readonly RewardPoint[], steps: readonly LiveStep[], opts: RewardChartOptions): RewardChartModel {
  const P = REWARD_CHART_PADDING;
  const width = Math.max(120, Math.round(opts.width));
  const height = Math.max(80, Math.round(opts.height));
  const plot = { left: P.left, right: width - P.right, top: P.top, bottom: height - P.bottom };
  const plotW = Math.max(1, plot.right - plot.left);
  const visible = opts.window && series.length > opts.window ? series.slice(series.length - opts.window) : series;

  if (visible.length === 0) {
    const zeroY = (plot.top + plot.bottom) / 2;
    return {
      width,
      height,
      plot,
      zeroY,
      bars: [],
      rollingPath: '',
      shadowPath: null,
      shadowVersion: null,
      markers: [],
      yTicks: [{ value: 0, pos: zeroY, label: '0' }],
      xTicks: [],
      points: [],
      count: 0,
    };
  }

  const seqFrom = visible[0].seq;
  const seqTo = visible[visible.length - 1].seq;
  const shadow = shadowRollingPoints(steps, seqFrom, seqTo);

  let yMin = 0;
  let yMax = 0;
  for (const p of visible) {
    yMin = Math.min(yMin, p.reward, p.rolling);
    yMax = Math.max(yMax, p.reward, p.rolling);
  }
  for (const s of shadow.points) {
    yMin = Math.min(yMin, s.value);
    yMax = Math.max(yMax, s.value);
  }
  if (yMin === yMax) {
    yMin -= 1;
    yMax += 1;
  }
  const pad = (yMax - yMin) * 0.08;
  const lo = yMin < 0 ? yMin - pad : 0;
  const hi = yMax > 0 ? yMax + pad : 0;
  const y = (v: number) => plot.bottom - ((v - lo) / (hi - lo || 1)) * (plot.bottom - plot.top);
  const x = (seq: number) => (seqTo === seqFrom ? plot.left + plotW / 2 : plot.left + ((seq - seqFrom) / (seqTo - seqFrom)) * plotW);
  const zeroY = y(0);

  const maxBuckets = Math.max(1, Math.floor(plotW / 3));
  const size = Math.max(1, Math.ceil(visible.length / maxBuckets));
  const bucketCount = Math.ceil(visible.length / size);
  const barWidth = Math.max(1, Math.min(10, (plotW / bucketCount) * 0.68));

  const bars: RewardBar[] = [];
  const points: RewardHoverPoint[] = [];
  const shadowFirstSeq = shadow.points.length > 0 ? shadow.points[0].seq : Infinity;
  const shadowLastSeq = shadow.points.length > 0 ? shadow.points[shadow.points.length - 1].seq : -Infinity;
  let lastShadow: number | null = null;
  let shadowCursor = 0;
  for (let b = 0; b < bucketCount; b++) {
    const bucket = visible.slice(b * size, (b + 1) * size);
    const first = bucket[0];
    const last = bucket[bucket.length - 1];
    let maxReward = -Infinity;
    let minReward = Infinity;
    for (const p of bucket) {
      maxReward = Math.max(maxReward, p.reward);
      minReward = Math.min(minReward, p.reward);
    }
    const cx = x((first.seq + last.seq) / 2);
    bars.push({
      x: cx - barWidth / 2,
      width: barWidth,
      posY: maxReward > 0 ? y(maxReward) : null,
      negY: minReward < 0 ? y(minReward) : null,
    });
    while (shadowCursor < shadow.points.length && shadow.points[shadowCursor].seq <= last.seq) {
      lastShadow = shadow.points[shadowCursor].value;
      shadowCursor++;
    }
    points.push({
      x: cx,
      y: y(last.rolling),
      seqFrom: first.seq,
      seqTo: last.seq,
      at: last.at,
      reward: last.reward,
      maxReward,
      minReward,
      rolling: last.rolling,
      version: last.version,
      count: bucket.length,
      shadowRolling: last.seq >= shadowFirstSeq && first.seq <= shadowLastSeq ? lastShadow : null,
    });
  }

  const f = (n: number) => (Math.round(n * 10) / 10).toString();
  const rollingPath = points.map((p, i) => `${i === 0 ? 'M' : 'L'}${f(p.x)} ${f(p.y)}`).join(' ');

  let shadowPath: string | null = null;
  if (shadow.points.length > 0) {
    const stride = Math.max(1, Math.ceil(shadow.points.length / maxBuckets));
    const pts = shadow.points.filter((_, i) => i % stride === 0 || i === shadow.points.length - 1);
    shadowPath = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${f(x(p.seq))} ${f(y(p.value))}`).join(' ');
    if (pts.length === 1) shadowPath += ` L${f(x(pts[0].seq) + 1)} ${f(y(pts[0].value))}`;
  }

  const markers: VersionMarker[] = [];
  for (let i = 1; i < visible.length; i++) {
    if (visible[i].version !== visible[i - 1].version) {
      markers.push({ x: x(visible[i].seq), version: visible[i].version, seq: visible[i].seq });
    }
  }

  const yt = niceTicks(lo, hi, 4);
  const yTicks = yt.values.map((value) => ({ value, pos: y(value), label: formatAxisNumber(value, yt.step) }));
  let xValues: number[];
  if (seqTo === seqFrom) {
    xValues = [seqFrom];
  } else {
    const xt = niceTicks(seqFrom, seqTo, Math.max(2, Math.min(6, Math.floor(plotW / 110))));
    if (xt.step >= 1) {
      xValues = xt.values;
    } else {
      xValues = [];
      for (let v = Math.ceil(seqFrom); v <= seqTo; v++) xValues.push(v);
    }
  }
  const xTicks = xValues.map((value) => ({ value, pos: x(value), label: formatCompact(Math.round(value)) }));

  return {
    width,
    height,
    plot,
    zeroY,
    bars,
    rollingPath,
    shadowPath,
    shadowVersion: shadow.version,
    markers,
    yTicks,
    xTicks,
    points,
    count: visible.length,
  };
}

// ───────────────────────────── formatting ─────────────────────────────

/** "+0.52", "−3.1", "+120", "0.00"; '—' for null. */
export function formatReward(value: number | null | undefined, signed = true): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  const abs = Math.abs(value);
  let text: string;
  if (abs >= 100_000) text = formatCompact(abs);
  else if (abs >= 100) text = abs.toFixed(0);
  else if (abs >= 10) text = abs.toFixed(1);
  else text = abs.toFixed(2);
  if (Number(text.replace(/[kM]/, '')) === 0) return abs === 0 ? '0.00' : text;
  if (value < 0) return `${MINUS}${text}`;
  return signed ? `+${text}` : text;
}

/** "950", "12.3k", "4.1M" */
export function formatCompact(n: number): string {
  if (!Number.isFinite(n)) return '—';
  const abs = Math.abs(n);
  const sign = n < 0 ? MINUS : '';
  if (abs < 1000) return `${sign}${Math.round(abs)}`;
  if (abs < 1_000_000) return `${sign}${trimZeros((abs / 1000).toFixed(abs < 10_000 ? 1 : 0))}k`;
  return `${sign}${trimZeros((abs / 1_000_000).toFixed(1))}M`;
}

/** 0.634 → "63%" */
export function formatRate(rate: number | null | undefined): string {
  if (rate === null || rate === undefined || !Number.isFinite(rate)) return '—';
  return `${Math.round(rate * 100)}%`;
}

/** "3 s ago", "2 min ago", "1 h ago", "2 d ago"; "never" for null. */
export function formatAgo(at: number | null | undefined, now: number): string {
  if (at === null || at === undefined || !Number.isFinite(at)) return 'never';
  const diff = Math.max(0, now - at);
  const s = Math.floor(diff / 1000);
  if (s < 60) return `${s} s ago`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m} min ago`;
  const h = Math.floor(m / 60);
  if (h < 48) return `${h} h ago`;
  return `${Math.floor(h / 24)} d ago`;
}

/** "in 12 s", "in 4 min 10 s", "in 2 h 5 min"; "now" when due. */
export function formatIn(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 1000) return 'now';
  const s = Math.ceil(ms / 1000);
  if (s < 60) return `in ${s} s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `in ${m} min${s % 60 ? ` ${s % 60} s` : ''}`;
  const h = Math.floor(m / 60);
  return `in ${h} h${m % 60 ? ` ${m % 60} min` : ''}`;
}

/** Local "HH:MM:SS". */
export function formatClock(at: number): string {
  if (!Number.isFinite(at) || at <= 0) return '--:--:--';
  const d = new Date(at);
  const p = (n: number) => String(n).padStart(2, '0');
  return `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
}

/** Compact one-line JSON, truncated with "…". Strings are shown as-is. */
export function previewJson(value: unknown, max = 120): string {
  let text: string;
  if (value === undefined) text = '—';
  else if (typeof value === 'string') text = value;
  else {
    try {
      text = JSON.stringify(value) ?? String(value);
    } catch {
      text = String(value);
    }
  }
  text = text.replace(/\s+/g, ' ');
  return text.length > max ? `${text.slice(0, Math.max(1, max - 1))}…` : text;
}

export function prettyJson(value: unknown): string {
  if (value === undefined) return '—';
  if (typeof value === 'string') return value;
  try {
    return JSON.stringify(value, null, 2) ?? String(value);
  } catch {
    return String(value);
  }
}

// ───────────────────────────── run state helpers ─────────────────────────────

export function isLiveConfig(config: ReinforceConfig | null | undefined): boolean {
  return !!config && config.kind === 'live' && !!config.live;
}

const LIVE_PHASE_LABELS: Partial<Record<ReinforcePhase, string>> = {
  setup: 'Setting up',
  live: 'Acting on live data',
  improving: 'Building a challenger',
  evaluating: 'Replay evaluation',
  shadowing: 'Shadow run',
  learning: 'Reflecting',
  paused: 'Paused',
  done: 'Done',
};

export function livePhaseLabel(phase: ReinforcePhase): string {
  return LIVE_PHASE_LABELS[phase] ?? phase.charAt(0).toUpperCase() + phase.slice(1);
}

export const FEED_STATUS_LABELS: Record<LiveMetrics['feedStatus'], string> = {
  idle: 'Idle',
  starting: 'Starting',
  running: 'Receiving',
  stalled: 'Stalled',
  error: 'Error',
};

export const VERSION_STATUS_LABELS: Record<LivePolicyStatus, string> = {
  building: 'Building',
  candidate: 'Candidate',
  shadow: 'Shadow',
  champion: 'Champion',
  retired: 'Retired',
  rejected: 'Rejected',
  failed: 'Failed',
};

export function sortVersionsDesc(versions: readonly LivePolicyVersion[]): LivePolicyVersion[] {
  return [...versions].sort((a, b) => b.version - a.version);
}

export function findVersion(run: ReinforceRun, version: number | null | undefined): LivePolicyVersion | null {
  if (version === null || version === undefined || !run.live) return null;
  return run.live.versions.find((v) => v.version === version) ?? null;
}

const MANAGEABLE_RUN_STATUSES: readonly ReinforceStatus[] = ['running', 'paused'];

/** PROMOTE for a newer non-champion version, ROLLBACK for an older one, null when neither applies. */
export function versionAction(run: ReinforceRun, v: LivePolicyVersion): 'promote' | 'rollback' | null {
  const live = run.live;
  if (!live || !MANAGEABLE_RUN_STATUSES.includes(run.status)) return null;
  if (v.version === live.championVersion) return null;
  if (v.status === 'building' || v.status === 'failed' || v.status === 'champion') return null;
  if (live.championVersion !== null && v.version < live.championVersion) return 'rollback';
  return 'promote';
}

/** Replay reward vs the champion's on the same holdout window. */
export function versionReplayDelta(v: LivePolicyVersion): { abs: number; pct: number | null } | null {
  if (v.replayReward === null || v.baselineReplayReward === null) return null;
  const abs = v.replayReward - v.baselineReplayReward;
  const pct = v.baselineReplayReward !== 0 ? (abs / Math.abs(v.baselineReplayReward)) * 100 : null;
  return { abs, pct };
}

export function formatPct(pct: number | null | undefined): string {
  if (pct === null || pct === undefined || !Number.isFinite(pct)) return '';
  const rounded = Math.round(pct * 10) / 10;
  if (rounded === 0) return '±0%';
  return `${rounded > 0 ? '+' : MINUS}${Math.abs(rounded)}%`;
}

/** Builder session working right now (setup or an improvement cycle), if any. */
export function activeBuilder(run: ReinforceRun): { sessionId: string; version: number } | null {
  const live = run.live;
  if (!live || run.status !== 'running') return null;
  const building = sortVersionsDesc(live.versions).find((v) => v.status === 'building' && v.sessionId);
  if (building?.sessionId) return { sessionId: building.sessionId, version: building.version };
  return null;
}

/** Builder session ids, oldest version first (reward code may be written in setup and regenerated later). */
export function builderSessionIds(run: ReinforceRun): { sessionId: string; version: number }[] {
  const seen = new Set<string>();
  const out: { sessionId: string; version: number }[] = [];
  for (const v of [...(run.live?.versions ?? [])].sort((a, b) => a.version - b.version)) {
    if (v.sessionId && !seen.has(v.sessionId)) {
      seen.add(v.sessionId);
      out.push({ sessionId: v.sessionId, version: v.version });
    }
  }
  return out;
}

const ENDED: readonly ReinforceStatus[] = ['completed', 'stopped', 'failed'];

/** The generated reward function waits for the user's approval before the policy may act. */
export function needsRewardApproval(run: ReinforceRun): boolean {
  const live = run.live;
  return !!live && !!live.rewardFunctionPath && !live.rewardFunctionApproved && !run.config.yolo && !ENDED.includes(run.status);
}

export function canLearnNow(run: ReinforceRun): { ok: boolean; reason: string | null } {
  const live = run.live;
  if (!live) return { ok: false, reason: 'Not a live run.' };
  if (run.status !== 'running') return { ok: false, reason: 'The run must be running.' };
  if (live.learning || run.phase === 'improving' || run.phase === 'evaluating' || run.phase === 'learning') {
    return { ok: false, reason: 'An improvement cycle is already in progress.' };
  }
  if (run.phase === 'setup') return { ok: false, reason: 'Setup is still in progress.' };
  if (run.phase === 'shadowing') return { ok: false, reason: 'A challenger is running in shadow.' };
  if (needsRewardApproval(run)) return { ok: false, reason: 'Approve the reward function first.' };
  return { ok: true, reason: null };
}

export type LivePipelineId = 'setup' | 'live' | 'improving' | 'evaluating' | 'shadowing' | 'learning';
export type LivePipelineState = 'active' | 'done' | 'idle';

export const LIVE_PIPELINE: readonly { id: LivePipelineId; label: string }[] = [
  { id: 'setup', label: 'Setup' },
  { id: 'live', label: 'Act' },
  { id: 'improving', label: 'Improve' },
  { id: 'evaluating', label: 'Evaluate' },
  { id: 'shadowing', label: 'Shadow' },
  { id: 'learning', label: 'Learn' },
];

export function livePipeline(run: ReinforceRun): { id: LivePipelineId; label: string; state: LivePipelineState }[] {
  const setupDone = run.status !== 'draft' && ((run.live?.versions.length ?? 0) > 0 || run.phase !== 'setup');
  return LIVE_PIPELINE.map((s) => {
    let state: LivePipelineState = 'idle';
    if (run.status === 'running' && run.phase === s.id) state = 'active';
    else if (s.id === 'setup' && setupDone) state = 'done';
    return { ...s, state };
  });
}

export type StepOutcome = 'positive' | 'negative' | 'neutral' | 'pending' | 'error';

export function stepOutcome(step: LiveStep): StepOutcome {
  if (step.error) return 'error';
  if (step.reward === null) return 'pending';
  if (step.reward > 0) return 'positive';
  if (step.reward < 0) return 'negative';
  return 'neutral';
}

export type StepFilter = 'all' | 'positive' | 'negative' | 'errors' | 'trades';

/** Policies set `traded: true` on the action object when they actually sent an order (§12.3 / harness protocol). */
export function stepTraded(step: Pick<LiveStep, 'action'>): boolean {
  return isRecord(step.action) && step.action.traded === true;
}

export function filterSteps(steps: readonly LiveStep[], filter: StepFilter): LiveStep[] {
  if (filter === 'all') return steps.slice();
  if (filter === 'trades') return steps.filter(stepTraded);
  return steps.filter((s) => {
    const o = stepOutcome(s);
    return filter === 'errors' ? o === 'error' : o === filter;
  });
}

// ───────────────────────────── decision signals (§12.1) ─────────────────────────────

export interface SignalRow {
  key: string;
  /** Display value: numbers formatted, booleans as ✓ / ✗ */
  value: string;
  kind: 'number' | 'string' | 'boolean';
  /** The value crossed a threshold reported next to it (e.g. edge_pct 4.2 vs threshold_pct 3) */
  crossed: boolean;
  /** Key of the threshold it was compared with */
  thresholdKey: string | null;
}

const THRESHOLD_WORDS: ReadonlySet<string> = new Set(['threshold', 'thresh', 'thr', 'limit', 'min', 'max', 'cutoff', 'trigger']);
const UPPER_BOUND_WORDS: ReadonlySet<string> = new Set(['max', 'limit', 'cutoff']);

function keyTokens(key: string): string[] {
  return key
    .replace(/([a-z0-9])([A-Z])/g, '$1_$2')
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter(Boolean);
}

/** Numbers: integers grouped, small values with up to 3 significant decimals; booleans ✓ / ✗; strings as-is. */
export function formatSignalValue(value: number | string | boolean): string {
  if (typeof value === 'boolean') return value ? '✓' : '✗';
  if (typeof value === 'string') return value.length > 80 ? `${value.slice(0, 79)}…` : value;
  if (!Number.isFinite(value)) return '—';
  const abs = Math.abs(value);
  if (Number.isInteger(value)) return value.toLocaleString('en-US');
  let text: string;
  if (abs >= 1000) text = value.toLocaleString('en-US', { maximumFractionDigits: 0 });
  else if (abs >= 100) text = value.toFixed(1);
  else if (abs >= 1) text = value.toFixed(2);
  else text = Number(value.toPrecision(3)).toString();
  if (text.includes('.') && !text.includes('e')) text = text.replace(/\.?0+$/, '');
  return text.replace(/^-/, MINUS);
}

/**
 * Key/value rows of a step's signals with threshold crossings marked: a numeric signal is compared with a threshold
 * signal whose name shares its other tokens (`edge_pct` ↔ `threshold_pct`, `momentum` ↔ `momentum_min`) or with a
 * bare `threshold`; "max" / "limit" thresholds mark values above them, the others values at or above them.
 */
export function signalRows(signals: StepSignals | null | undefined): SignalRow[] {
  if (!signals) return [];
  const entries = Object.entries(signals).filter(
    ([, v]) => typeof v === 'boolean' || typeof v === 'string' || (typeof v === 'number' && Number.isFinite(v)),
  );
  const thresholds = entries
    .filter(([k, v]) => typeof v === 'number' && keyTokens(k).some((t) => THRESHOLD_WORDS.has(t)))
    .map(([k, v]) => {
      const tokens = keyTokens(k);
      return {
        key: k,
        value: v as number,
        rest: tokens.filter((t) => !THRESHOLD_WORDS.has(t)),
        upper: tokens.some((t) => UPPER_BOUND_WORDS.has(t)),
      };
    });
  const thresholdKeys = new Set(thresholds.map((t) => t.key));
  return entries.map(([key, value]) => {
    const kind: SignalRow['kind'] = typeof value === 'boolean' ? 'boolean' : typeof value === 'string' ? 'string' : 'number';
    let crossed = false;
    let thresholdKey: string | null = null;
    if (kind === 'number' && !thresholdKeys.has(key)) {
      const tokens = keyTokens(key);
      let best: (typeof thresholds)[number] | null = null;
      for (const t of thresholds) {
        if (!t.rest.every((r) => tokens.includes(r))) continue;
        if (!best || t.rest.length > best.rest.length) best = t;
      }
      if (best) {
        thresholdKey = best.key;
        const abs = Math.abs(value as number);
        crossed = best.upper ? abs > best.value : abs >= best.value;
      }
    }
    return { key, value: formatSignalValue(value), kind, crossed, thresholdKey };
  });
}

/** Share of the absolute reward per rule of a step's breakdown (0–1) for small bars. */
export function breakdownShares(step: LiveStep): { ruleId: string; value: number; share: number }[] {
  const total = step.breakdown.reduce((a, b) => a + Math.abs(b.value), 0);
  return step.breakdown.map((b) => ({ ...b, share: total > 0 ? Math.abs(b.value) / total : 0 }));
}

// ───────────────────────────── generated files from transcripts ─────────────────────────────

export interface ReconstructedFile {
  /** Workspace-relative display path */
  path: string;
  content: string;
  /** false when an edit couldn't be applied or the original content is not in the transcripts */
  complete: boolean;
}

export function normalizeRelPath(p: string): string {
  return p.trim().replace(/\\/g, '/').replace(/^\.\//, '');
}

/** ".localclaude/live/reward.py" from absolute or relative spellings. */
export function displaySourcePath(p: string): string {
  const n = normalizeRelPath(p);
  const i = n.toLowerCase().lastIndexOf('.localclaude/');
  return i >= 0 ? n.slice(i) : n;
}

export function isRewardSourcePath(p: string, rewardFunctionPath: string | null | undefined): boolean {
  const n = normalizeRelPath(p).toLowerCase();
  if (rewardFunctionPath) {
    const t = normalizeRelPath(rewardFunctionPath).toLowerCase();
    if (n === t || n.endsWith(`/${t}`)) return true;
  }
  return /(^|\/)\.localclaude\/live\/(reward|reward_test|test_reward|reward\.test)\.(py|mjs|js|cjs)$/.test(n);
}

/**
 * Rebuilds files from successful write_file / edit_file tool calls in builder transcripts (in order). Used to show
 * the generated reward function and its tests for review when the server can't serve them directly.
 */
export function reconstructFiles(sessions: readonly Session[], match: (path: string) => boolean): ReconstructedFile[] {
  const files = new Map<string, ReconstructedFile>();
  for (const session of sessions) {
    const status = new Map<string, ToolResultMessage['status']>();
    for (const m of session.messages) {
      if (m.role === 'tool') status.set(m.toolCallId, m.status);
    }
    for (const m of session.messages) {
      if (m.role !== 'assistant') continue;
      for (const call of m.toolCalls ?? []) {
        if (status.get(call.id) !== 'ok') continue;
        const rawPath = call.arguments?.path;
        if (typeof rawPath !== 'string' || !match(rawPath)) continue;
        const key = displaySourcePath(rawPath);
        const mapKey = key.toLowerCase();
        if (call.name === 'write_file' && typeof call.arguments.content === 'string') {
          files.set(mapKey, { path: key, content: call.arguments.content, complete: true });
        } else if (call.name === 'edit_file') {
          const oldText = call.arguments.old_string;
          const newText = call.arguments.new_string;
          const existing = files.get(mapKey);
          if (!existing || !existing.complete || typeof oldText !== 'string' || typeof newText !== 'string' || !oldText) {
            files.set(mapKey, { path: key, content: existing?.content ?? '', complete: false });
            continue;
          }
          if (call.arguments.replace_all === true) {
            if (!existing.content.includes(oldText)) {
              files.set(mapKey, { ...existing, complete: false });
            } else {
              files.set(mapKey, { ...existing, content: existing.content.split(oldText).join(newText) });
            }
          } else {
            const idx = existing.content.indexOf(oldText);
            if (idx < 0) files.set(mapKey, { ...existing, complete: false });
            else {
              files.set(mapKey, {
                ...existing,
                content: existing.content.slice(0, idx) + newText + existing.content.slice(idx + oldText.length),
              });
            }
          }
        }
      }
    }
  }
  const isTest = (p: string) => /(_test|test_|\.test)/i.test(basename(p));
  return [...files.values()].sort((a, b) => Number(isTest(a.path)) - Number(isTest(b.path)) || a.path.localeCompare(b.path));
}
