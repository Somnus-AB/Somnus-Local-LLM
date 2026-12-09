/**
 * Pure helpers for Reinforce run chats (SPEC-PHASE3.md §10.1): thread → render items, user-message and patch states,
 * config diffs for SETTINGS and proposed patches, hot-field rules, run controls, metrics and the live activity line.
 * No React / DOM dependencies.
 */
import type {
  ModelInfo,
  ReinforceConfig,
  ReinforceIteration,
  ReinforceRun,
  ReinforceStatus,
  SessionRuntimeState,
} from '../../../../shared/protocol';
import type {
  BaseFact,
  EnvironmentProcessSpec,
  LiveConfig,
  LivePolicyStatus,
  LivePolicyVersion,
  ReinforceKind,
  RewardRule,
} from '../../../../shared/reinforce';
import {
  HOT_CONFIG_FIELDS,
  HOT_LIVE_FIELDS,
  type RunThreadEntry,
  type RunThreadEvent,
} from '../../../../shared/reinforceThread';
import { shortModelName } from '../../../lib/format';
import { statusText } from '../../messages/statusText';
import { dataSourcesProblem, historySourcesProblem, sanitizeDataSources, sanitizeHistorySources } from '../../../../shared/liveDataSources';
import { sanitizeBaseFacts } from '../live/baseLogic';
import { describeDataSources, describeHistory } from '../live/dataSourcesLogic';
import { LIVE_LIMITS, activeBuilder, describeFeed, formatRate, validateRules } from '../live/liveLogic';
import { markEditedRules } from '../live/rulesLogic';
import { describeEnvironment, normalizeEnvironmentSpecs, validateEnvironmentSpecs } from './environmentLogic';
import {
  activeIteration,
  checkKindLabel,
  formatDelta,
  formatReward,
  formatScore,
  normalizeConfig,
  phaseLabel,
  runKind,
  runWorkingTimeMs,
  validateConfig,
} from '../reinforceLogic';

export type UserEntry = Extract<RunThreadEntry, { kind: 'user' }>;
export type OperatorTurnEntry = Extract<RunThreadEntry, { kind: 'operator_turn' }>;
export type CoordinatorEntry = Extract<RunThreadEntry, { kind: 'coordinator' }>;
export type EventEntry = Extract<RunThreadEntry, { kind: 'event' }>;

// ───────────────────────────── outbox (optimistic messages) ─────────────────────────────

/** A message typed in the run chat that the server has not confirmed yet (or that failed to send). */
export interface OutboxMessage {
  id: string;
  text: string;
  at: number;
  status: 'sending' | 'failed';
  error: string | null;
}

/** Client and server clocks may differ a little (the server can run on another machine). */
export const OUTBOX_CLOCK_SKEW_MS = 10 * 60_000;

function normalizeText(text: string): string {
  return text.replace(/\s+/g, ' ').trim();
}

/** Outbox messages that are not (yet) visible as user entries in the thread. Each thread entry confirms at most one. */
export function unconfirmedOutbox(outbox: readonly OutboxMessage[], thread: readonly RunThreadEntry[]): OutboxMessage[] {
  if (outbox.length === 0) return [];
  const used = new Set<string>();
  const out: OutboxMessage[] = [];
  for (const message of outbox) {
    const text = normalizeText(message.text);
    const match = thread.find(
      (e) =>
        e.kind === 'user' &&
        !used.has(e.id) &&
        e.at >= message.at - OUTBOX_CLOCK_SKEW_MS &&
        normalizeText(e.text) === text,
    );
    if (match && message.status === 'sending') used.add(match.id);
    else out.push(message);
  }
  return out;
}

// ───────────────────────────── thread ─────────────────────────────

const ENTRY_KINDS: ReadonlySet<string> = new Set([
  'user',
  'coordinator',
  'event',
  'iteration',
  'policy',
  'learnings',
  'operator_turn',
]);

function isThreadEntry(value: unknown): value is RunThreadEntry {
  if (!value || typeof value !== 'object') return false;
  const e = value as { id?: unknown; at?: unknown; kind?: unknown };
  return typeof e.id === 'string' && typeof e.at === 'number' && typeof e.kind === 'string' && ENTRY_KINDS.has(e.kind);
}

/**
 * The run's conversation, oldest first. Runs created before run chats existed have no thread: their history is
 * reconstructed from iterations / policy versions so the chat never opens empty.
 */
export function effectiveThread(run: ReinforceRun): RunThreadEntry[] {
  const entries = Array.isArray(run.thread) ? run.thread.filter(isThreadEntry) : [];
  return entries.length > 0 ? entries : synthesizeThread(run);
}

export function synthesizeThread(run: ReinforceRun): RunThreadEntry[] {
  const out: RunThreadEntry[] = [
    { id: 'syn:created', at: run.createdAt, kind: 'event', event: 'created', text: 'Run created' },
  ];
  if (runKind(run) === 'live') {
    for (const v of [...(run.live?.versions ?? [])].sort((a, b) => a.version - b.version)) {
      out.push({
        id: `syn:policy:${v.version}`,
        at: v.createdAt,
        kind: 'policy',
        version: v.version,
        status: v.status,
        text: `Policy v${v.version}: ${v.status}`,
      });
    }
  } else {
    for (const it of [...run.iterations].sort((a, b) => a.index - b.index)) {
      out.push({ id: `syn:it:${it.index}:started`, at: it.startedAt, kind: 'iteration', index: it.index, stage: 'started' });
      if (it.endedAt !== null) {
        out.push({ id: `syn:it:${it.index}:finished`, at: it.endedAt, kind: 'iteration', index: it.index, stage: 'finished' });
        if (it.learnings.length > 0) {
          out.push({ id: `syn:it:${it.index}:learnings`, at: it.endedAt, kind: 'learnings', items: it.learnings });
        }
      }
    }
  }
  if (run.status === 'completed' || run.status === 'stopped' || run.status === 'failed') {
    out.push({
      id: 'syn:end',
      at: run.updatedAt,
      kind: 'event',
      event: run.status,
      text: run.stopReason ?? `Run ${run.status}`,
    });
  }
  return out.sort((a, b) => a.at - b.at);
}

export type EventTone = 'default' | 'success' | 'warning' | 'danger';

export const EVENT_LABELS: Record<RunThreadEvent, string> = {
  created: 'Created',
  started: 'Started',
  paused: 'Paused',
  resumed: 'Resumed',
  stopped: 'Stopped',
  completed: 'Completed',
  failed: 'Failed',
  phase: 'Phase',
  config_changed: 'Settings changed',
  reward_approved: 'Reward approved',
  error: 'Error',
  auto_resumed: 'Resumed after restart',
  retry: 'Retry',
  self_heal: 'Self-healed',
  rules_derived: 'Rules derived',
  rules_changed: 'Rules changed',
  rebuilt: 'Rebuilt & restarted',
};

export function eventTone(event: RunThreadEvent): EventTone {
  switch (event) {
    case 'completed':
    case 'reward_approved':
      return 'success';
    case 'paused':
    case 'stopped':
    case 'retry':
    case 'self_heal':
      return 'warning';
    case 'auto_resumed':
      return 'success';
    case 'failed':
    case 'error':
      return 'danger';
    default:
      return 'default';
  }
}

export type UserEntryState = 'applied' | 'pending' | null;

export type ChatItem =
  | { kind: 'user'; key: string; entry: UserEntry; state: UserEntryState }
  | { kind: 'coordinator'; key: string; entry: CoordinatorEntry }
  | { kind: 'event'; key: string; at: number; event: RunThreadEvent | null; label: string | null; text: string; tone: EventTone }
  | { kind: 'iteration'; key: string; at: number; index: number; iteration: ReinforceIteration | null }
  | {
      kind: 'policy';
      key: string;
      at: number;
      version: number;
      status: LivePolicyStatus;
      text: string;
      policy: LivePolicyVersion | null;
    }
  | { kind: 'learnings'; key: string; at: number; items: string[] }
  /** one turn of the run operator agent, rendered from the operator session's messages (§11.4) */
  | { kind: 'operator'; key: string; entry: OperatorTurnEntry }
  | { kind: 'outbox'; key: string; message: OutboxMessage };

/**
 * Whether a user message is still waiting for the engine: applied (the engine picked it up), pending (listed in
 * `pendingInstructions` or the coordinator is still answering) or neither (a question that was answered).
 */
export function userEntryState(entry: UserEntry, run: ReinforceRun, reply: CoordinatorEntry | null): UserEntryState {
  if (entry.appliedAt !== null) return 'applied';
  if (reply?.pending) return 'pending';
  const pending = Array.isArray(run.pendingInstructions) ? run.pendingInstructions : [];
  const text = normalizeText(entry.text);
  if (pending.some((p) => p.id === entry.id || p.at === entry.at || normalizeText(p.text) === text)) return 'pending';
  return null;
}

function firstLine(text: string): string {
  return text.trim().split(/\r?\n/)[0]?.trim() ?? '';
}

/**
 * Render items for a run chat. Each iteration gets one full card — at its `finished` entry when there is one, else at
 * its `started` entry (a live, in-progress card); other entries of the same iteration become thin event rows. Each
 * policy version gets one card at its latest status entry; earlier status changes become event rows.
 */
export function buildChatItems(run: ReinforceRun, outbox: readonly OutboxMessage[] = []): ChatItem[] {
  const thread = effectiveThread(run);
  const iterationCardAt = new Map<number, number>();
  const policyCardAt = new Map<number, number>();
  const replies = new Map<string, CoordinatorEntry>();

  thread.forEach((e, i) => {
    if (e.kind === 'iteration') {
      const current = iterationCardAt.get(e.index);
      if (e.stage === 'finished') iterationCardAt.set(e.index, i);
      else if (current === undefined) iterationCardAt.set(e.index, i);
    } else if (e.kind === 'policy') {
      policyCardAt.set(e.version, i);
    } else if (e.kind === 'coordinator' && e.replyTo) {
      replies.set(e.replyTo, e);
    }
  });

  const iterations = new Map(run.iterations.map((it) => [it.index, it] as const));
  const versions = new Map((run.live?.versions ?? []).map((v) => [v.version, v] as const));
  const items: ChatItem[] = [];

  thread.forEach((e, i) => {
    switch (e.kind) {
      case 'user':
        items.push({ kind: 'user', key: e.id, entry: e, state: userEntryState(e, run, replies.get(e.id) ?? null) });
        return;
      case 'coordinator':
        items.push({ kind: 'coordinator', key: e.id, entry: e });
        return;
      case 'event':
        items.push({
          kind: 'event',
          key: e.id,
          at: e.at,
          event: e.event,
          label: e.event === 'phase' ? null : (EVENT_LABELS[e.event] ?? null),
          text: e.text,
          tone: eventTone(e.event),
        });
        return;
      case 'iteration': {
        const it = iterations.get(e.index) ?? null;
        if (iterationCardAt.get(e.index) === i) {
          items.push({ kind: 'iteration', key: e.id, at: e.at, index: e.index, iteration: it });
        } else if (e.stage === 'started') {
          const name = e.index === 0 ? 'Baseline evaluation' : `Iteration #${e.index}`;
          const plan = it ? firstLine(it.plan) : '';
          items.push({
            kind: 'event',
            key: e.id,
            at: e.at,
            event: null,
            label: null,
            text: plan ? `${name} started · ${plan}` : `${name} started`,
            tone: 'default',
          });
        }
        return;
      }
      case 'policy': {
        if (policyCardAt.get(e.version) === i) {
          items.push({
            kind: 'policy',
            key: e.id,
            at: e.at,
            version: e.version,
            status: e.status,
            text: e.text,
            policy: versions.get(e.version) ?? null,
          });
        } else {
          items.push({
            kind: 'event',
            key: e.id,
            at: e.at,
            event: null,
            label: null,
            text: e.text || `Policy v${e.version}: ${e.status}`,
            tone: e.status === 'failed' ? 'danger' : 'default',
          });
        }
        return;
      }
      case 'learnings':
        if (Array.isArray(e.items) && e.items.length > 0) items.push({ kind: 'learnings', key: e.id, at: e.at, items: e.items });
        return;
      case 'operator_turn':
        if (typeof e.sessionId === 'string' && typeof e.userMessageId === 'string') {
          items.push({ kind: 'operator', key: e.id, entry: e });
        }
        return;
      default:
        return;
    }
  });

  for (const message of unconfirmedOutbox(outbox, thread)) {
    items.push({ kind: 'outbox', key: `outbox:${message.id}`, message });
  }
  return items;
}

/** Items shown by default; "Show earlier" reveals more in steps of this size. */
export const THREAD_PAGE = 250;

// ───────────────────────────── config fields ─────────────────────────────

const TOP_LABELS: Record<string, string> = {
  kind: 'Run kind',
  goal: 'Goal',
  workspace: 'Project folder',
  successCriteria: 'Success criteria',
  checks: 'Checks',
  appStartCommand: 'App start command',
  appUrl: 'App URL',
  appReadyPattern: 'App ready pattern',
  builderModel: 'Builder model',
  judgeModel: 'Judge model',
  effort: 'Effort',
  contextWindow: 'Context window',
  maxIterations: 'Max iterations',
  maxMinutes: 'Time budget',
  targetScore: 'Target score',
  patience: 'Patience',
  stepsPerIteration: 'Steps per iteration',
  yolo: 'YOLO mode',
  keepBest: 'Keep best',
  environment: 'Environment',
  autopilot: 'Autopilot',
  libraryIds: 'Library collections',
};

const LIVE_LABELS: Record<keyof LiveConfig, string> = {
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

/** Human label for a config key (`live.<field>` for LIVE fields). */
export function fieldLabel(key: string): string {
  if (key.startsWith('live.')) return LIVE_LABELS[key.slice(5) as keyof LiveConfig] ?? key.slice(5);
  return TOP_LABELS[key] ?? key;
}

function truncate(text: string, max: number): string {
  const line = text.replace(/\s+/g, ' ').trim();
  return line.length <= max ? line : `${line.slice(0, max - 1).trimEnd()}…`;
}

function describeRules(rules: readonly RewardRule[]): string {
  if (rules.length === 0) return 'none';
  return rules.map((r) => `${r.sign === '-' ? '−' : '+'} ${truncate(r.description, 40)} ×${r.weight}`).join(' · ');
}

/** Compact display value of a config field. */
export function formatFieldValue(key: string, value: unknown): string {
  switch (key) {
    case 'maxMinutes':
      return value === null || value === undefined ? 'no limit' : `${String(value)} min`;
    case 'judgeModel':
      return value ? shortModelName(String(value)) : 'same as builder';
    case 'builderModel':
      return value ? shortModelName(String(value)) : 'none';
    case 'contextWindow':
      return typeof value === 'number' ? `${Math.round(value / 1024)}k tokens` : String(value);
    case 'checks': {
      const checks = Array.isArray(value) ? (value as ReinforceConfig['checks']) : [];
      if (checks.length === 0) return 'no checks';
      return `${checks.length} · ${checks.map((c) => `${checkKindLabel(c.kind)} “${truncate(c.label, 28)}”`).join(', ')}`;
    }
    case 'live.feed':
      return value && typeof value === 'object' ? truncate(describeFeed(value as LiveConfig['feed']), 80) : '—';
    case 'live.rewardRules':
      return Array.isArray(value) ? truncate(describeRules(value as RewardRule[]), 140) : '—';
    case 'live.intervalSeconds':
    case 'live.decisionTimeoutSeconds':
      return typeof value === 'number' ? `${value} s` : '—';
    case 'live.rewardDelaySteps':
      return typeof value === 'number' ? `${value} ${value === 1 ? 'step' : 'steps'}` : '—';
    case 'live.promoteMarginPct':
      return typeof value === 'number' ? `${value}%` : '—';
    case 'live.learnEveryObservations':
    case 'live.learnEveryMinutes':
      return value === null || value === undefined ? 'off' : String(value);
    case 'live.maxPolicyVersions':
      return value === null || value === undefined ? 'unlimited' : String(value);
    case 'live.policyModel':
      return value ? shortModelName(String(value)) : 'none';
    case 'environment':
      return describeEnvironment(value as EnvironmentProcessSpec[] | null | undefined);
    case 'live.policyDir':
      return value ? String(value) : 'default (.localclaude/live/policies)';
    case 'live.sourceTagTemplate':
      return value ? String(value) : 'default (rl-v{version})';
    case 'live.mission':
      return typeof value === 'string' && value.trim() ? truncate(value, 120) : 'none';
    case 'live.episodeSeconds':
      return typeof value === 'number' ? `${value} s` : 'none';
    case 'live.maxEntriesPerEpisode':
      return typeof value === 'number' ? String(value) : 'no limit';
    case 'live.resetBudgetOnNewChampion':
      return value === false ? 'off' : 'on';
    case 'live.budgetCash':
      return typeof value === 'number' ? `$${value}` : 'environment default';
    case 'live.baseFacts': {
      const facts = Array.isArray(value) ? (value as BaseFact[]).filter((f) => f && typeof f.text === 'string' && f.text.trim()) : [];
      if (facts.length === 0) return 'none';
      return `${facts.length} · ${truncate(facts.map((f) => f.text).join(' · '), 120)}`;
    }
    case 'live.dataSources':
      return truncate(describeDataSources(value as LiveConfig['dataSources']), 140);
    case 'live.history':
      return truncate(describeHistory(value as LiveConfig['history']), 140);
    case 'live.baseLocked':
      return value === false ? 'unlocked' : 'locked';
    default:
      break;
  }
  if (value === null || value === undefined || value === '') return 'none';
  if (typeof value === 'boolean') return value ? 'on' : 'off';
  if (typeof value === 'number') return Number.isFinite(value) ? String(value) : '—';
  if (typeof value === 'string') return truncate(value, 120);
  try {
    return truncate(JSON.stringify(value), 120);
  } catch {
    return String(value);
  }
}

export function deepEqual(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) return true;
  if (typeof a !== 'object' || typeof b !== 'object' || a === null || b === null) return false;
  if (Array.isArray(a) || Array.isArray(b)) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
    return a.every((x, i) => deepEqual(x, b[i]));
  }
  const ra = a as Record<string, unknown>;
  const rb = b as Record<string, unknown>;
  const ka = Object.keys(ra).filter((k) => ra[k] !== undefined);
  const kb = Object.keys(rb).filter((k) => rb[k] !== undefined);
  if (ka.length !== kb.length) return false;
  return ka.every((k) => deepEqual(ra[k], rb[k]));
}

export interface PatchFieldView {
  key: string;
  label: string;
  /** Current value (only for proposals, where the patch hasn't been applied yet) */
  from: string | null;
  to: string;
  /** The proposal equals what is already configured */
  unchanged: boolean;
}

/** Field list of a coordinator configPatch; `withFrom` compares against the current config (for proposals). */
export function describePatch(
  patch: Partial<ReinforceConfig> | null | undefined,
  config: ReinforceConfig,
  withFrom: boolean,
): PatchFieldView[] {
  if (!patch || typeof patch !== 'object') return [];
  const out: PatchFieldView[] = [];
  const cfg = config as unknown as Record<string, unknown>;
  for (const [key, value] of Object.entries(patch)) {
    if (value === undefined) continue;
    if (key === 'live') {
      if (!value || typeof value !== 'object') continue;
      const current = (config.live ?? {}) as Record<string, unknown>;
      const entries = Object.entries(value as unknown as Record<string, unknown>).filter(([, v]) => v !== undefined);
      // A whole LIVE config in the patch lists only the fields that differ from the current one.
      const wholeConfig = entries.length > 3;
      for (const [liveKey, liveValue] of entries) {
        const key = `live.${liveKey}`;
        const same = deepEqual(current[liveKey], liveValue);
        if (same && wholeConfig) continue;
        out.push({
          key,
          label: fieldLabel(key),
          from: withFrom ? formatFieldValue(key, current[liveKey]) : null,
          to: formatFieldValue(key, liveValue),
          unchanged: withFrom && same,
        });
      }
      continue;
    }
    // `goal` mirrors live.objective on LIVE runs; don't list it twice.
    if (key === 'goal' && config.kind === 'live' && patch.live && 'objective' in patch.live) continue;
    out.push({
      key,
      label: fieldLabel(key),
      from: withFrom ? formatFieldValue(key, cfg[key]) : null,
      to: formatFieldValue(key, value),
      // Applied or dismissed patches are compared with a config they already changed (or never touched): no marker.
      unchanged: withFrom && deepEqual(cfg[key], value),
    });
  }
  return out;
}

/** True when applying the patch would turn on real side effects of a LIVE policy. */
export function patchEnablesLiveActions(patch: Partial<ReinforceConfig> | null | undefined, config: ReinforceConfig): boolean {
  const next = patch?.live?.actionMode;
  return next === 'live' && config.live?.actionMode !== 'live';
}

/** Config keys a patch touches (`live.<field>` for LIVE fields). */
export function patchKeys(patch: Partial<ReinforceConfig> | null | undefined, config?: ReinforceConfig): string[] {
  if (!patch || typeof patch !== 'object') return [];
  const keys: string[] = [];
  for (const [key, value] of Object.entries(patch)) {
    if (value === undefined) continue;
    if (key === 'live' && value && typeof value === 'object') {
      const current = (config?.live ?? {}) as Record<string, unknown>;
      for (const [liveKey, liveValue] of Object.entries(value as unknown as Record<string, unknown>)) {
        if (liveValue === undefined) continue;
        if (config && deepEqual(current[liveKey], liveValue)) continue;
        keys.push(`live.${liveKey}`);
      }
    } else if (key !== 'live') {
      if (config && deepEqual((config as unknown as Record<string, unknown>)[key], value)) continue;
      keys.push(key);
    }
  }
  return keys;
}

const HOT_TOP: ReadonlySet<string> = new Set<string>(HOT_CONFIG_FIELDS);
const HOT_LIVE: ReadonlySet<string> = new Set<string>(HOT_LIVE_FIELDS);
/** Changing these always needs a new run (§10.1). */
const NEW_RUN_KEYS: ReadonlySet<string> = new Set(['kind', 'workspace', 'live.feed', 'live.runtime']);

export function isHotField(key: string): boolean {
  return key.startsWith('live.') ? HOT_LIVE.has(key.slice(5)) : HOT_TOP.has(key);
}

export interface FieldAvailability {
  disabled: boolean;
  /** Why the field is locked */
  reason: string | null;
}

const OPEN: FieldAvailability = { disabled: false, reason: null };

/** Whether a SETTINGS field may be edited in the run's current status. */
export function fieldAvailability(status: ReinforceStatus, key: string): FieldAvailability {
  if (status === 'draft') return OPEN;
  if (NEW_RUN_KEYS.has(key)) return { disabled: true, reason: 'Needs a new run' };
  if (status === 'running' && !isHotField(key)) return { disabled: true, reason: 'Pause the run to change this' };
  return OPEN;
}

/** Keys the server would refuse in the run's current status. */
export function refusedKeys(status: ReinforceStatus, keys: readonly string[]): string[] {
  return keys.filter((k) => fieldAvailability(status, k).disabled);
}

// ───────────────────────────── SETTINGS edits ─────────────────────────────

/** Unsaved SETTINGS changes of a run: top-level config fields and LIVE fields. */
export interface ConfigEdits {
  config: Partial<Omit<ReinforceConfig, 'live'>>;
  live: Partial<LiveConfig>;
}

/** The config the SETTINGS form shows: the run's config with the unsaved edits on top. */
export function applyEdits(config: ReinforceConfig, edits: ConfigEdits | null | undefined): ReinforceConfig {
  if (!edits) return config;
  const next: ReinforceConfig = { ...config, ...edits.config };
  if (config.live && Object.keys(edits.live).length > 0) next.live = { ...config.live, ...edits.live };
  return next;
}

/** Edits that turn `base` into `next`; null when they are equal. */
export function diffEdits(base: ReinforceConfig, next: ReinforceConfig): ConfigEdits | null {
  const edits: ConfigEdits = { config: {}, live: {} };
  const b = base as unknown as Record<string, unknown>;
  const n = next as unknown as Record<string, unknown>;
  let changed = false;
  for (const key of new Set([...Object.keys(b), ...Object.keys(n)])) {
    if (key === 'live') continue;
    // An optional field that was never set (undefined) and one cleared in the form (null) are the same setting.
    if (!deepEqual(b[key] ?? null, n[key] ?? null)) {
      (edits.config as Record<string, unknown>)[key] = n[key];
      changed = true;
    }
  }
  if (base.live && next.live) {
    const bl = base.live as unknown as Record<string, unknown>;
    const nl = next.live as unknown as Record<string, unknown>;
    for (const key of Object.keys(nl)) {
      if (!deepEqual(bl[key] ?? null, nl[key] ?? null)) {
        (edits.live as Record<string, unknown>)[key] = nl[key];
        changed = true;
      }
    }
  }
  return changed ? edits : null;
}

/** Keys that differ between the run's config and the edited one. */
export function editedKeys(base: ReinforceConfig, edits: ConfigEdits | null | undefined): string[] {
  if (!edits) return [];
  const diff = diffEdits(base, applyEdits(base, edits));
  if (!diff) return [];
  return [...Object.keys(diff.config), ...Object.keys(diff.live).map((k) => `live.${k}`)];
}

/**
 * PATCH body for the edited keys. LIVE changes send the whole merged LIVE config (the server merges `config` shallowly)
 * and mirror the objective into `goal`. Values are taken from `effective`, which the caller may have normalized.
 */
export function buildConfigPatch(
  base: ReinforceConfig,
  effective: ReinforceConfig,
  keys: readonly string[],
): Partial<ReinforceConfig> {
  const patch: Record<string, unknown> = {};
  const eff = effective as unknown as Record<string, unknown>;
  const liveKeys: string[] = [];
  for (const key of keys) {
    if (key.startsWith('live.')) liveKeys.push(key.slice(5));
    else if (key !== 'live') patch[key] = eff[key];
  }
  if (liveKeys.length > 0 && base.live && effective.live) {
    const merged: Record<string, unknown> = { ...base.live };
    for (const k of liveKeys) merged[k] = (effective.live as unknown as Record<string, unknown>)[k];
    // §14.1: derived rules the user reworded become their own.
    if (liveKeys.includes('rewardRules') && Array.isArray(merged.rewardRules)) {
      merged.rewardRules = markEditedRules(base.live.rewardRules ?? [], merged.rewardRules as RewardRule[]);
    }
    patch.live = merged;
    if (liveKeys.includes('objective')) patch.goal = merged.objective;
  }
  return patch as Partial<ReinforceConfig>;
}

/** Normalizes what the user typed (trimmed text, clamped numbers, sanitized checks and rules). */
export function normalizeEditedConfig(config: ReinforceConfig): ReinforceConfig {
  const normalized: ReinforceConfig = normalizeConfig(config);
  // normalizeConfig lists its fields explicitly; keep the managed environment (§11.2).
  if (Array.isArray(config.environment)) normalized.environment = normalizeEnvironmentSpecs(config.environment);
  if (!config.live) return normalized;
  const live = config.live;
  const nextLive: LiveConfig = {
    ...live,
    objective: live.objective.trim(),
    rewardRules: live.rewardRules.map((r) => ({ ...r, description: r.description.trim() })),
  };
  if (live.policyDir !== undefined) nextLive.policyDir = live.policyDir?.trim().replace(/[\\/]+$/, '') || null;
  if (live.sourceTagTemplate !== undefined) nextLive.sourceTagTemplate = live.sourceTagTemplate?.trim() || null;
  if (live.mission !== undefined) nextLive.mission = live.mission?.trim() || null;
  // §19: empty fact rows are dropped (no facts = null)
  if (live.baseFacts !== undefined) nextLive.baseFacts = sanitizeBaseFacts(live.baseFacts);
  // §21: rows without a URL / path are dropped; no entries = null
  if (live.dataSources !== undefined) nextLive.dataSources = sanitizeDataSources(live.dataSources);
  if (live.history !== undefined) nextLive.history = sanitizeHistorySources(live.history);
  return { ...normalized, live: nextLive };
}

/** Problems in the edited fields that block SAVE (messages only for the keys that changed). */
export function editIssues(config: ReinforceConfig, keys: readonly string[], models: ModelInfo[]): string[] {
  const touched = new Set(keys.map((k) => (k.startsWith('check') ? 'checks' : k)));
  const issues: string[] = [];
  for (const issue of validateConfig(normalizeConfig(config), models)) {
    const field = issue.field.startsWith('check:') ? 'checks' : issue.field;
    if (touched.has(field) && !(config.kind === 'live' && field === 'checks')) issues.push(issue.message);
  }
  if (config.live) {
    if (touched.has('live.objective') && !config.live.objective.trim()) issues.push('Describe the objective.');
    if (touched.has('live.rewardRules')) for (const i of validateRules(config.live.rewardRules)) issues.push(i.message);
    if (touched.has('live.mission') && (config.live.mission ?? '').trim().length > LIVE_LIMITS.missionChars) {
      issues.push(`The mission is too long (at most ${LIVE_LIMITS.missionChars} characters).`);
    }
    const positive = (key: 'episodeSeconds' | 'maxEntriesPerEpisode' | 'budgetCash', message: string, integer = false) => {
      const v = config.live?.[key];
      if (touched.has(`live.${key}`) && v !== null && v !== undefined && !(Number.isFinite(v) && v > 0 && (!integer || Number.isInteger(v)))) {
        issues.push(message);
      }
    };
    positive('episodeSeconds', 'The round length must be empty (none) or a number of seconds greater than 0.');
    positive('maxEntriesPerEpisode', 'Max entries per round must be empty (no limit) or a whole number of at least 1.', true);
    positive('budgetCash', 'The reset budget must be empty (the environment default) or an amount greater than 0.');
    if (touched.has('live.dataSources')) {
      const problem = dataSourcesProblem(config.live.dataSources ?? null);
      if (problem) issues.push(problem);
    }
    if (touched.has('live.history')) {
      const problem = historySourcesProblem(config.live.history ?? null);
      if (problem) issues.push(problem);
    }
    if (touched.has('live.policyDir')) {
      const dir = config.live.policyDir?.trim() ?? '';
      if (dir && (/^(?:[a-zA-Z]:[\\/]|[\\/]|~)/.test(dir) || dir.split(/[\\/]/).includes('..'))) {
        issues.push('The policy folder must be a folder inside the project, e.g. rl/models.');
      }
    }
  }
  if (touched.has('environment') && Array.isArray(config.environment)) {
    for (const i of validateEnvironmentSpecs(config.environment)) issues.push(i.message);
  }
  return [...new Set(issues)];
}

/** Everything a draft still needs before START (empty = ready). */
export function draftIssues(config: ReinforceConfig, models: ModelInfo[]): string[] {
  if (config.kind !== 'live') return validateConfig(normalizeConfig(config), models).map((i) => i.message);
  const issues: string[] = [];
  const live = config.live;
  if (!live) return ['This LIVE run has no live configuration.'];
  if (!live.objective.trim()) issues.push('Describe the objective.');
  if (!config.workspace.trim()) issues.push('Choose a project folder.');
  if (!config.builderModel.trim()) issues.push('Choose a builder model.');
  else if (models.length > 0 && !models.some((m) => m.name === config.builderModel)) {
    issues.push(`${config.builderModel} isn't installed in Ollama.`);
  }
  for (const i of validateRules(live.rewardRules)) issues.push(i.message);
  if (/^No .* yet$/.test(describeFeed(live.feed))) issues.push('Describe where the data comes from.');
  return [...new Set(issues)];
}

// ───────────────────────────── controls ─────────────────────────────

export type StopButtonState = 'stop' | 'stopping' | 'force';

export interface ChatControls {
  start: boolean;
  pause: boolean;
  pausing: boolean;
  resume: boolean;
  /** Stop button state (null = no stop button) */
  stop: StopButtonState | null;
  startAgain: boolean;
  /** Force stop offered in the menu while running */
  forceStop: boolean;
  remove: boolean;
}

/** After STOP, FORCE STOP is offered once this much time has passed without the run ending. */
export const STOP_GRACE_MS = 3000;

export function chatControls(
  status: ReinforceStatus,
  request: { action: 'pause' | 'stop'; at: number } | null | undefined,
  now: number,
): ChatControls {
  const running = status === 'running';
  const stopping = running && request?.action === 'stop';
  return {
    start: status === 'draft',
    pause: running && !stopping,
    pausing: running && request?.action === 'pause',
    resume: status === 'paused',
    stop: running || status === 'paused' ? (stopping ? (now - request!.at >= STOP_GRACE_MS ? 'force' : 'stopping') : 'stop') : null,
    startAgain: status === 'completed' || status === 'stopped' || status === 'failed',
    forceStop: running,
    remove: !running,
  };
}

// ───────────────────────────── metrics & time ─────────────────────────────

export interface GoalMetricsView {
  best: string;
  bestSub: string;
  last: string;
  lastDelta: string;
  lastTone: 'up' | 'down' | null;
  iteration: number;
  maxIterations: number;
  target: string;
  reached: boolean;
}

export function goalMetrics(run: ReinforceRun): GoalMetricsView {
  const scored = run.iterations.filter((it) => it.score && Number.isFinite(it.score.total)).sort((a, b) => a.index - b.index);
  const last = scored[scored.length - 1] ?? null;
  const delta = last && last.index > 0 ? last.delta : null;
  const highest = run.iterations.reduce((m, it) => Math.max(m, it.index), 0);
  return {
    best: formatScore(run.bestScore),
    bestSub: run.bestIteration === null ? 'not scored' : run.bestIteration === 0 ? 'baseline' : `#${run.bestIteration}`,
    last: formatScore(last?.score?.total ?? null),
    lastDelta: formatDelta(delta),
    lastTone: delta === null || Math.round(delta * 10) === 0 ? null : delta > 0 ? 'up' : 'down',
    iteration: highest,
    maxIterations: run.config.maxIterations,
    target: formatScore(run.config.targetScore),
    reached: run.bestScore !== null && run.bestScore >= run.config.targetScore,
  };
}

/** SVG path of a sparkline through `values` (downsampled to ≤ `maxPoints`), plus the y of zero when it is in range. */
export function sparkline(
  values: readonly number[],
  width: number,
  height: number,
  maxPoints = 120,
): { path: string; zeroY: number | null } {
  const finite = values.filter((v) => Number.isFinite(v));
  if (finite.length < 2 || width <= 0 || height <= 0) return { path: '', zeroY: null };
  const step = Math.max(1, Math.ceil(finite.length / maxPoints));
  const sampled: number[] = [];
  for (let i = 0; i < finite.length; i += step) sampled.push(finite[i]);
  if (sampled[sampled.length - 1] !== finite[finite.length - 1]) sampled.push(finite[finite.length - 1]);
  let min = Math.min(...sampled);
  let max = Math.max(...sampled);
  if (min === max) {
    min -= 1;
    max += 1;
  }
  const pad = 1;
  const x = (i: number) => Math.round((pad + (i / (sampled.length - 1)) * (width - 2 * pad)) * 100) / 100;
  const y = (v: number) => Math.round((pad + (1 - (v - min) / (max - min)) * (height - 2 * pad)) * 100) / 100;
  const path = sampled.map((v, i) => `${i === 0 ? 'M' : 'L'}${x(i)} ${y(v)}`).join(' ');
  return { path, zeroY: min <= 0 && max >= 0 ? y(0) : null };
}

/** Time the run has been working: goal runs sum iteration durations; LIVE runs sum started/resumed → ended spans. */
export function runElapsedMs(run: ReinforceRun, now: number): number {
  if (runKind(run) === 'goal' && run.iterations.length > 0) return runWorkingTimeMs(run, now);
  let total = 0;
  let since: number | null = null;
  let sawEvent = false;
  for (const e of effectiveThread(run)) {
    if (e.kind !== 'event') continue;
    if (e.event === 'started' || e.event === 'resumed') {
      sawEvent = true;
      if (since === null) since = e.at;
    } else if (e.event === 'paused' || e.event === 'stopped' || e.event === 'completed' || e.event === 'failed') {
      if (since !== null) total += Math.max(0, e.at - since);
      since = null;
    }
  }
  if (since !== null) total += Math.max(0, (run.status === 'running' ? now : run.updatedAt) - since);
  if (!sawEvent && run.status === 'running') return Math.max(0, now - run.createdAt);
  return total;
}

// ───────────────────────────── activity ─────────────────────────────

export interface ActivityView {
  /** e.g. "Building iteration 5" */
  title: string;
  /** e.g. "Running npm test…" */
  detail: string | null;
  /** Child session to open with OPEN LIVE VIEW */
  sessionId: string | null;
  /** The child session waits for the user's approval or answer */
  waiting: boolean;
  label: string;
}

function iterationPhaseTitle(run: ReinforceRun): { title: string; sessionId: string | null; label: string } {
  const current = activeIteration(run);
  const n = current?.index ?? null;
  const label = n === null ? 'Run' : n === 0 ? 'Baseline' : `Iteration #${n}`;
  const sessionId = current?.sessionId ?? null;
  switch (run.phase) {
    case 'setup':
      return { title: 'Setting up the workspace', sessionId, label };
    case 'baseline':
      return { title: 'Evaluating the baseline', sessionId, label };
    case 'planning':
      return { title: n ? `Planning iteration ${n}` : 'Planning', sessionId, label };
    case 'building':
      return { title: n ? `Building iteration ${n}` : 'Building', sessionId, label };
    case 'evaluating':
      return { title: n ? `Evaluating iteration ${n}` : 'Evaluating', sessionId, label };
    case 'learning':
      return { title: n ? `Learning from iteration ${n}` : 'Learning', sessionId, label };
    default:
      return { title: phaseLabel(run.phase), sessionId, label };
  }
}

function livePhaseTitle(run: ReinforceRun): { title: string; sessionId: string | null; label: string } {
  const live = run.live ?? null;
  const builder = activeBuilder(run);
  const sessionId = builder?.sessionId ?? null;
  const label = builder ? `Policy v${builder.version}` : 'Live run';
  switch (run.phase) {
    case 'setup':
      return { title: 'Setting up the reward function, feed and baseline policy', sessionId, label };
    case 'live':
      return { title: live?.championVersion ? `Live · champion v${live.championVersion}` : 'Live', sessionId, label };
    case 'improving':
      return { title: builder ? `Improving · building policy v${builder.version}` : 'Improving the policy', sessionId, label };
    case 'evaluating':
      return { title: 'Replaying the challenger on held-out data', sessionId, label };
    case 'shadowing':
      return {
        title: live?.challengerVersion ? `Shadowing challenger v${live.challengerVersion}` : 'Shadowing the challenger',
        sessionId,
        label,
      };
    case 'learning':
      return { title: 'Reflecting on the improvement cycle', sessionId, label };
    default:
      return { title: phaseLabel(run.phase), sessionId, label };
  }
}

/** What the running run is doing right now (null unless it is running). */
export function activityView(run: ReinforceRun, runtime: SessionRuntimeState | null | undefined): ActivityView | null {
  if (run.status !== 'running') return null;
  const base = runKind(run) === 'live' ? livePhaseTitle(run) : iterationPhaseTitle(run);
  const waiting = !!runtime && (!!runtime.pendingPermission || !!runtime.pendingQuestion);
  let detail: string | null = null;
  if (waiting) detail = runtime?.pendingPermission ? 'Waiting for your approval' : 'Waiting for your answer';
  else if (runtime?.running) detail = statusText(runtime.status, runtime.statusDetail, 0);
  else if (run.phaseDetail) detail = run.phaseDetail;
  return { title: base.title, detail, sessionId: base.sessionId, waiting, label: base.label };
}

/** One-line LIVE metrics for the activity row while the policy is acting. */
export function liveMetricsLine(metrics: {
  steps: number;
  rollingReward: number | null;
  positiveRate: number | null;
  feedStatus: string;
}): string {
  return `${metrics.steps.toLocaleString('en-US')} steps · rolling ${formatReward(metrics.rollingReward)} · + rate ${formatRate(metrics.positiveRate)} · feed ${metrics.feedStatus}`;
}

// ───────────────────────────── time ─────────────────────────────

/** "14:02" today, "Sep 12 14:02" on other days (viewer's locale). */
export function clockTime(at: number, now: number = Date.now()): string {
  if (!Number.isFinite(at)) return '';
  const d = new Date(at);
  const time = d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  if (d.toDateString() === new Date(now).toDateString()) return time;
  return `${d.toLocaleDateString([], { month: 'short', day: 'numeric' })} ${time}`;
}

export function fullDateTime(at: number): string {
  return Number.isFinite(at) ? new Date(at).toLocaleString() : '';
}

// ───────────────────────────── home composer ─────────────────────────────

export type DraftKindChoice = 'auto' | ReinforceKind;

const LIVE_HINT =
  /\bevery\s+\d+(?:[.,]\d+)?\s*(?:s|secs?|seconds?|mins?|minutes?|h|hours?)\b|\b(?:stream(?:ing)?|live data|data feed|feed|rewards?|policy|observations?)\b|(?:^|\s)[+−-]\s*(?:for|when|if)\b/i;

/** What AUTO will most likely pick: data every X seconds / + and − rewards → live, otherwise goal. */
export function guessKind(text: string): ReinforceKind {
  return LIVE_HINT.test(text) ? 'live' : 'goal';
}

export const DRAFT_EXAMPLES: readonly { kind: ReinforceKind; label: string; text: string }[] = [
  {
    kind: 'goal',
    label: 'Todo app until the tests pass',
    text: 'Build a todo app with add, complete and delete, saved in localStorage, with keyboard shortcuts and tests. Keep going until every test passes and it looks polished.',
  },
  {
    kind: 'goal',
    label: 'Faster, accessible landing page',
    text: 'Make the landing page in this project load faster and fix every accessibility problem the browser shows. Score it on Lighthouse-style checks.',
  },
  {
    kind: 'live',
    label: 'Predict a price every 10 s',
    text: 'Every 10 seconds read the BTC-USD price from a public API and learn to predict whether the next price goes up or down. + when the prediction is right, − when it is wrong.',
  },
  {
    kind: 'live',
    label: 'Route support tickets',
    text: 'Learn to route incoming support tickets from tickets.jsonl to the right team. + when the team keeps the ticket, − when it is reassigned.',
  },
];
