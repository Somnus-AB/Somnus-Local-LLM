import { randomBytes } from 'node:crypto';
import { libraryService } from '../library/service';
import type {
  LiveFeedSource,
  LivePolicyStatus,
  LivePolicyVersion,
  ReinforceConfig,
  ReinforcePhase,
  ReinforceRun,
  ReinforceStatus,
  RewardRule,
} from '../../shared/reinforce';
import type { PendingInstruction, RunThreadEntry, RunThreadEvent } from '../../shared/reinforceThread';
import { pathKey } from '../config';
import { lessonKey } from './learnings';

/**
 * Reinforce run threads (SPEC-PHASE3.md §10.1): every run is a chat. This module owns the thread entries — appending
 * with trimming, pending user instructions, and {@link syncThread}, which turns changes of the run state (status,
 * meaningful phases, goal iterations, LIVE policy versions, learnings, feed errors, reward approval) into thread
 * entries. `ReinforceStore.save/put` calls it for every persisted change, so every engine and service path — including
 * force stops, shutdown and restart recovery — keeps its thread in step without explicit bookkeeping.
 *
 * Instruction semantics shared with the UI: a user entry is "pending" while its id is in `run.pendingInstructions`
 * (PendingInstruction.id === the user entry id); `appliedAt`/`appliedIn` are set when an engine consumed it; a message
 * the coordinator answered as a pure question leaves both null and is no longer pending.
 */

export const THREAD_MAX_ENTRIES = 1000;
/** Hard cap when more than THREAD_MAX_ENTRIES recent conversation entries exist (never reached in practice). */
export const THREAD_HARD_MAX_ENTRIES = 2000;
/** User / coordinator entries younger than this are never trimmed below the hard cap. */
export const CONVERSATION_KEEP_MS = 30 * 24 * 60 * 60 * 1000;
export const MAX_PENDING_INSTRUCTIONS = 50;
export const MAX_MESSAGE_CHARS = 20_000;
export const THREAD_ENTRY_ID_RE = /^[A-Za-z0-9_-]{1,100}$/;

const MAX_ENTRY_TEXT_CHARS = 40_000;
const MAX_EVENT_TEXT_CHARS = 4000;
const MAX_LEARNING_ITEMS = 20;
const MAX_LEARNING_CHARS = 1000;

type DistributiveOmit<T, K extends PropertyKey> = T extends unknown ? Omit<T, K> : never;
/** A thread entry before it gets its id / timestamp (both optional). */
export type NewThreadEntry = DistributiveOmit<RunThreadEntry, 'id' | 'at'> & { id?: string; at?: number };
export type ThreadEntryOf<K extends RunThreadEntry['kind']> = Extract<RunThreadEntry, { kind: K }>;

const THREAD_EVENTS: ReadonlySet<string> = new Set<RunThreadEvent>([
  'created',
  'started',
  'paused',
  'resumed',
  'stopped',
  'completed',
  'failed',
  'phase',
  'config_changed',
  'reward_approved',
  'error',
  // §13 autopilot
  'auto_resumed',
  'retry',
  'self_heal',
  // §14 (without them, events reported through the LIVE hook and stored ones were dropped by normalizeThreadEntry)
  'rules_derived',
  'rules_changed',
  'rebuilt',
]);
const POLICY_STATUSES: ReadonlySet<string> = new Set<LivePolicyStatus>(['building', 'candidate', 'shadow', 'champion', 'retired', 'rejected', 'failed']);
/** Policy statuses that get a thread entry (building is covered by the improving phase, retired by the new champion). */
const REPORTED_POLICY_STATUSES: ReadonlySet<LivePolicyStatus> = new Set<LivePolicyStatus>(['candidate', 'shadow', 'champion', 'rejected', 'failed']);
const RUN_STATUSES: ReadonlySet<string> = new Set<ReinforceStatus>(['draft', 'running', 'paused', 'completed', 'stopped', 'failed']);
const RUN_PHASES: ReadonlySet<string> = new Set<ReinforcePhase>([
  'setup',
  'baseline',
  'planning',
  'building',
  'evaluating',
  'learning',
  'paused',
  'done',
  'live',
  'improving',
  'shadowing',
]);
const FINISHED_STATUSES: ReadonlySet<ReinforceStatus> = new Set<ReinforceStatus>(['completed', 'stopped', 'failed']);
const GOAL_PHASE_LABELS: Partial<Record<ReinforcePhase, string>> = {
  planning: 'Planning',
  building: 'Building',
  evaluating: 'Evaluating',
  learning: 'Learning from',
};

export const INTERRUPTED_COORDINATOR_TEXT =
  'The coordinator was interrupted when Somnus AI DevTool closed. Your message was kept — send it again if you still need an answer.';

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

export function clipText(text: string, max: number): string {
  return text.length > max ? `${text.slice(0, Math.max(0, max - 1))}…` : text;
}

export function newThreadEntryId(): string {
  return `te_${Date.now().toString(36)}${randomBytes(5).toString('hex')}`;
}

export function isConversationEntry(entry: RunThreadEntry): boolean {
  return entry.kind === 'user' || entry.kind === 'coordinator' || entry.kind === 'operator_turn';
}

export function isFinishedStatus(status: ReinforceStatus): boolean {
  return FINISHED_STATUSES.has(status);
}

/** The run's thread array (created when missing). */
export function threadOf(run: ReinforceRun): RunThreadEntry[] {
  if (!Array.isArray(run.thread)) run.thread = [];
  return run.thread;
}

/** The run's pending instructions (created when missing). */
export function pendingOf(run: ReinforceRun): PendingInstruction[] {
  if (!Array.isArray(run.pendingInstructions)) run.pendingInstructions = [];
  return run.pendingInstructions;
}

export function findThreadEntry<K extends RunThreadEntry['kind']>(run: ReinforceRun, id: string, kind: K): ThreadEntryOf<K> | undefined {
  const entry = (run.thread ?? []).find((e) => e.id === id);
  return entry && entry.kind === kind ? (entry as ThreadEntryOf<K>) : undefined;
}

/** Entries trimming must keep: coordinator replies in progress, proposals waiting for the user, unconsumed instructions. */
export function protectedEntryIds(run: ReinforceRun): Set<string> {
  const ids = new Set<string>();
  for (const p of run.pendingInstructions ?? []) ids.add(p.id);
  for (const e of run.thread ?? []) {
    if (e.kind === 'coordinator' && (e.pending === true || e.patchState === 'proposed')) {
      ids.add(e.id);
      if (e.replyTo) ids.add(e.replyTo);
    }
    if (e.kind === 'operator_turn' && e.status === 'running') ids.add(e.id);
  }
  return ids;
}

/**
 * Keeps ≤ {@link THREAD_MAX_ENTRIES}: drops the oldest non-conversation entries first, then user/coordinator entries
 * older than 30 days; recent conversation is only dropped beyond {@link THREAD_HARD_MAX_ENTRIES}. `keep` ids are never
 * dropped. Returns the same array when nothing is dropped.
 */
export function trimThread(entries: RunThreadEntry[], now: number, keep: ReadonlySet<string> = new Set()): RunThreadEntry[] {
  if (entries.length <= THREAD_MAX_ENTRIES) return entries;
  let excess = entries.length - THREAD_MAX_ENTRIES;
  const drop = new Set<number>();
  for (let i = 0; i < entries.length && excess > 0; i++) {
    const e = entries[i];
    if (isConversationEntry(e) || keep.has(e.id)) continue;
    drop.add(i);
    excess--;
  }
  for (let i = 0; i < entries.length && excess > 0; i++) {
    const e = entries[i];
    if (drop.has(i) || !isConversationEntry(e) || keep.has(e.id) || now - e.at < CONVERSATION_KEEP_MS) continue;
    drop.add(i);
    excess--;
  }
  let hardExcess = entries.length - drop.size - THREAD_HARD_MAX_ENTRIES;
  for (let i = 0; i < entries.length && hardExcess > 0; i++) {
    if (drop.has(i) || keep.has(entries[i].id)) continue;
    drop.add(i);
    hardExcess--;
  }
  return drop.size ? entries.filter((_, i) => !drop.has(i)) : entries;
}

/** Appends an entry (fresh unique id unless a valid unused one is given; `at` defaults to now) and trims the thread. */
export function appendThreadEntry(run: ReinforceRun, input: NewThreadEntry, now: number = Date.now()): RunThreadEntry {
  const thread = threadOf(run);
  const wanted = typeof input.id === 'string' && THREAD_ENTRY_ID_RE.test(input.id) ? input.id : null;
  const id = wanted && !thread.some((e) => e.id === wanted) ? wanted : newThreadEntryId();
  const at = typeof input.at === 'number' && Number.isFinite(input.at) ? input.at : now;
  const entry = { ...input, id, at } as RunThreadEntry;
  thread.push(entry);
  if (thread.length > THREAD_MAX_ENTRIES) {
    const keep = protectedEntryIds(run);
    keep.add(entry.id); // never trim what is being added
    run.thread = trimThread(thread, now, keep);
  }
  return entry;
}

export function appendEvent(run: ReinforceRun, event: RunThreadEvent, text: string, now: number = Date.now()): RunThreadEntry {
  return appendThreadEntry(run, { kind: 'event', event, text: clipText(text.trim(), MAX_EVENT_TEXT_CHARS) }, now);
}

// ───────────────────────────── pending instructions ─────────────────────────────

/** Adds a pending instruction whose id is the user entry's id. */
export function addPendingInstruction(run: ReinforceRun, instruction: PendingInstruction): void {
  const pending = pendingOf(run);
  if (!pending.some((p) => p.id === instruction.id)) pending.push({ ...instruction });
}

/**
 * Consumes pending instructions (all when `ids` is null): removes them from `pendingInstructions`, marks their user
 * entries applied (`appliedAt`, `appliedIn`) and returns them (current texts, oldest first).
 */
export function consumeInstructions(run: ReinforceRun, ids: readonly string[] | null, appliedIn: string, now: number): PendingInstruction[] {
  const pending = pendingOf(run);
  const wanted = ids === null ? null : new Set(ids);
  const taken = pending.filter((p) => wanted === null || wanted.has(p.id));
  if (!taken.length) return [];
  const takenIds = new Set(taken.map((p) => p.id));
  run.pendingInstructions = pending.filter((p) => !takenIds.has(p.id));
  for (const e of run.thread ?? []) {
    if (e.kind === 'user' && takenIds.has(e.id) && e.appliedAt === null) {
      e.appliedAt = now;
      e.appliedIn = appliedIn;
    }
  }
  return taken.map((p) => ({ ...p })).sort((a, b) => a.at - b.at);
}

/** Puts consumed instructions back (their work was discarded): pending again, user entries no longer applied. */
export function restoreInstructions(run: ReinforceRun, items: readonly PendingInstruction[]): void {
  if (!items.length) return;
  const pending = pendingOf(run);
  const existing = new Set(pending.map((p) => p.id));
  const back = items.filter((p) => !existing.has(p.id)).map((p) => ({ ...p }));
  run.pendingInstructions = [...back, ...pending].sort((a, b) => a.at - b.at);
  const ids = new Set(back.map((p) => p.id));
  for (const e of run.thread ?? []) {
    if (e.kind === 'user' && ids.has(e.id)) {
      e.appliedAt = null;
      e.appliedIn = null;
    }
  }
}

const QUESTION_OPENERS = new Set([
  'what',
  'which',
  'why',
  'how',
  'when',
  'where',
  'who',
  'whom',
  'whose',
  'is',
  'are',
  'was',
  'were',
  'am',
  'does',
  'do',
  'did',
  'has',
  'have',
  'had',
  'can',
  'could',
  'will',
  'would',
  'should',
  'shall',
  'may',
  'might',
]);

/**
 * A conservative test for a chat message that only asks something ("What signals does the policy use?"): it ends
 * with a question mark and starts with an interrogative or auxiliary word. Such a message is answered by the
 * operator but not queued as a builder instruction — an instruction phrased as a question ("Could you trade less
 * often?") also starts that way, so the operator can still hand it to the builder explicitly, and a message that
 * mixes an instruction with a trailing question ("Trade less often. OK?") is not affected.
 */
export function looksLikeQuestion(text: string): boolean {
  const t = (text ?? '').trim();
  if (!t.endsWith('?')) return false;
  if (/[.!:;]\s+\S/.test(t)) return false; // more than one sentence: keep it as an instruction
  const first = /^[^\p{L}]*(\p{L}+)/u.exec(t)?.[1]?.toLowerCase() ?? '';
  return QUESTION_OPENERS.has(first);
}

/** Removes a pending instruction without marking it applied (e.g. a message answered as a question). */
export function dropPendingInstruction(run: ReinforceRun, id: string, sync?: ThreadSyncState): boolean {
  const pending = pendingOf(run);
  const next = pending.filter((p) => p.id !== id);
  if (sync) sync.pendingIds = sync.pendingIds.filter((x) => x !== id);
  if (next.length === pending.length) return false;
  run.pendingInstructions = next;
  return true;
}

// ───────────────────────────── config changes ─────────────────────────────

export const CONFIG_KEYS = [
  'kind',
  'goal',
  'workspace',
  'successCriteria',
  'checks',
  'appStartCommand',
  'appUrl',
  'appReadyPattern',
  'builderModel',
  'judgeModel',
  'effort',
  'contextWindow',
  'maxIterations',
  'maxMinutes',
  'targetScore',
  'patience',
  'stepsPerIteration',
  'yolo',
  'keepBest',
  'environment',
  'autopilot',
  'libraryIds',
] as const satisfies readonly (keyof ReinforceConfig)[];

export const LIVE_KEYS = [
  'objective',
  'feed',
  'intervalSeconds',
  'rewardRules',
  'rewardMode',
  'rewardDelaySteps',
  'actionMode',
  'policyKind',
  'policyModel',
  'runtime',
  'learnEveryObservations',
  'learnEveryMinutes',
  // §22.2: reviews after N settled bets, market checks every M bets
  'learnEveryTrades',
  'marketCheckEveryTrades',
  'evaluationWindow',
  'promoteMarginPct',
  'shadowChallenger',
  'shadowObservations',
  'maxPolicyVersions',
  'decisionTimeoutSeconds',
  'policyDir',
  'sourceTagTemplate',
  'rewardDelayAuto',
  'mission',
  'episodeSeconds',
  'maxEntriesPerEpisode',
  'resetBudgetOnNewChampion',
  'budgetCash',
  'baseFacts',
  'baseLocked',
  'dataSources',
  'history',
] as const satisfies readonly (keyof NonNullable<ReinforceConfig['live']>)[];

export const CONFIG_FIELD_LABELS: Readonly<Record<string, string>> = {
  kind: 'Kind',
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
  maxMinutes: 'Time budget (minutes)',
  targetScore: 'Target score',
  patience: 'Patience',
  stepsPerIteration: 'Steps per iteration',
  yolo: 'YOLO',
  keepBest: 'Keep best',
  environment: 'Environment',
  autopilot: 'Autopilot',
  libraryIds: 'Library collections',
  'live.rewardDelayAuto': 'Reward delay from the reward module',
  'live.policyDir': 'Policy folder',
  'live.sourceTagTemplate': 'Source tag template',
  'live.objective': 'Objective',
  'live.feed': 'Data feed',
  'live.intervalSeconds': 'Interval (seconds)',
  'live.rewardRules': 'Reward rules',
  'live.rewardMode': 'Reward mode',
  'live.rewardDelaySteps': 'Reward delay (steps)',
  'live.actionMode': 'Action mode',
  'live.policyKind': 'Policy kind',
  'live.policyModel': 'Policy model',
  'live.runtime': 'Runtime',
  'live.learnEveryObservations': 'Learn every N observations',
  'live.learnEveryMinutes': 'Learn every N minutes',
  'live.evaluationWindow': 'Evaluation window',
  'live.promoteMarginPct': 'Promote margin (%)',
  'live.shadowChallenger': 'Shadow challenger',
  'live.shadowObservations': 'Shadow observations',
  'live.maxPolicyVersions': 'Max policy versions',
  'live.decisionTimeoutSeconds': 'Decision timeout (seconds)',
  'live.mission': 'Mission',
  'live.episodeSeconds': 'Round length (s)',
  'live.maxEntriesPerEpisode': 'Max entries per round',
  'live.resetBudgetOnNewChampion': 'Reset the paper budget when a new version takes over',
  'live.budgetCash': 'Reset budget to ($)',
  'live.baseFacts': 'Base facts',
  'live.baseLocked': 'Base locked',
  'live.dataSources': 'Data sources',
  'live.history': 'Old data',
};

/** Structural equality for JSON-like values (key order ignored; undefined and null are equal). */
export function deepEqual(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (a === undefined || a === null || b === undefined || b === null) return (a ?? null) === (b ?? null);
  if (Array.isArray(a) || Array.isArray(b)) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
    return a.every((x, i) => deepEqual(x, b[i]));
  }
  if (isPlainObject(a) && isPlainObject(b)) {
    for (const k of new Set([...Object.keys(a), ...Object.keys(b)])) if (!deepEqual(a[k], b[k])) return false;
    return true;
  }
  return false;
}

export function sameWorkspace(a: string, b: string): boolean {
  if (!a || !b) return a === b;
  return pathKey(a) === pathKey(b);
}

function kindValue(config: Pick<ReinforceConfig, 'kind'>): 'goal' | 'live' {
  return config.kind === 'live' ? 'live' : 'goal';
}

/** Value of a field path ('maxIterations', 'live.intervalSeconds') in a config. */
export function configFieldValue(config: ReinforceConfig, field: string): unknown {
  if (field === 'kind') return kindValue(config);
  if (field.startsWith('live.')) return (config.live as unknown as Record<string, unknown> | null | undefined)?.[field.slice(5)];
  return (config as unknown as Record<string, unknown>)[field];
}

/** Field paths that differ between two configs ('goal' of LIVE runs is reported as 'live.objective'). */
export function changedConfigFields(before: ReinforceConfig, after: ReinforceConfig): string[] {
  const fields: string[] = [];
  const beforeKind = kindValue(before);
  const afterKind = kindValue(after);
  for (const key of CONFIG_KEYS) {
    if (key === 'kind') {
      if (beforeKind !== afterKind) fields.push('kind');
      continue;
    }
    if (key === 'workspace') {
      if (!sameWorkspace(before.workspace, after.workspace)) fields.push('workspace');
      continue;
    }
    if (key === 'goal' && beforeKind === 'live' && afterKind === 'live') continue;
    if (!deepEqual(before[key], after[key])) fields.push(key);
  }
  if (beforeKind === 'live' || afterKind === 'live') {
    for (const key of LIVE_KEYS) {
      if (!deepEqual(before.live?.[key], after.live?.[key])) fields.push(`live.${key}`);
    }
  }
  return fields;
}

export function feedLabel(feed: LiveFeedSource): string {
  switch (feed.kind) {
    case 'stream_command':
      return `stream from \`${clipText(feed.command, 80)}\``;
    case 'poll_command':
      return `run \`${clipText(feed.command, 80)}\``;
    case 'http':
      return `${feed.method} ${clipText(feed.url, 80)}`;
    case 'file':
      return `tail ${clipText(feed.path, 80)}`;
    case 'replay':
      return `replay ${clipText(feed.path, 80)}`;
    default:
      return `agent-built feed ("${clipText(feed.description.replace(/\s+/g, ' ').trim(), 60)}")`;
  }
}

function formatConfigValue(field: string, value: unknown): string {
  if (value === null || value === undefined || value === '') return 'none';
  if (typeof value === 'boolean') return value ? 'on' : 'off';
  if (typeof value === 'number') return String(Math.round(value * 1000) / 1000);
  if (typeof value === 'string') return field === 'kind' || field === 'effort' ? value : `"${clipText(value.replace(/\s+/g, ' ').trim(), 60)}"`;
  if (field === 'checks' && Array.isArray(value)) return `${value.length} check${value.length === 1 ? '' : 's'}`;
  if (field === 'libraryIds' && Array.isArray(value)) {
    if (!value.length) return 'none';
    let known: { id: string; name: string }[] = [];
    try {
      known = libraryService()?.list() ?? [];
    } catch {
      /* the Library is not available: show how many */
    }
    const names = value.map((id) => known.find((c) => c.id === id)?.name ?? 'a removed collection');
    return clipText(names.join(', '), 80);
  }
  if (field === 'environment' && Array.isArray(value)) {
    if (!value.length) return 'none';
    const names = value.map((p) => (isPlainObject(p) && typeof p.name === 'string' ? p.name : '?'));
    return `${value.length} process${value.length === 1 ? '' : 'es'} (${clipText(names.join(', '), 60)})`;
  }
  if (field === 'live.rewardRules' && Array.isArray(value)) {
    const rules = value as RewardRule[];
    const plus = rules.filter((r) => r.sign === '+').length;
    return `${rules.length} rule${rules.length === 1 ? '' : 's'} (+${plus} / −${rules.length - plus})`;
  }
  if (field === 'live.feed' && isPlainObject(value) && typeof value.kind === 'string') return feedLabel(value as unknown as LiveFeedSource);
  if (field === 'live.baseFacts' && Array.isArray(value)) return value.length ? `${value.length} fact${value.length === 1 ? '' : 's'}` : 'none';
  if (field === 'live.dataSources' && Array.isArray(value)) {
    if (!value.length) return 'none';
    const ids = value.map((s) => (isPlainObject(s) && typeof s.id === 'string' ? s.id : '?'));
    return `${value.length} source${value.length === 1 ? '' : 's'} (${clipText(ids.join(', '), 60)})`;
  }
  if (field === 'live.history' && Array.isArray(value)) {
    if (!value.length) return 'none';
    const ids = value.map((s) => (isPlainObject(s) && typeof s.id === 'string' ? s.id : '?'));
    return `${value.length} old-data ${value.length === 1 ? 'entry' : 'entries'} (${clipText(ids.join(', '), 60)})`;
  }
  try {
    return clipText(JSON.stringify(value), 80);
  } catch {
    return String(value);
  }
}

/**
 * Both sides of a text change, whitespace-collapsed and clipped to `max` characters. When the first difference lies
 * beyond the clip (e.g. a sentence appended to a long goal), both sides start just before it ("…single HTML file.
 * Also include a dark mode…") so the change stays visible instead of two identical prefixes.
 */
export function clipChangedText(before: string, after: string, max: number): [string, string] {
  const a = before.replace(/\s+/g, ' ').trim();
  const b = after.replace(/\s+/g, ' ').trim();
  const limit = Math.min(a.length, b.length);
  let prefix = 0;
  while (prefix < limit && a[prefix] === b[prefix]) prefix++;
  const lead = Math.min(20, Math.floor(max / 3));
  const start = prefix > max - lead && (a.length > max || b.length > max) ? prefix - lead : 0;
  const view = (s: string) => (start === 0 ? clipText(s, max) : `…${clipText(s.slice(start).trimStart(), max - 1)}`);
  return [view(a), view(b)];
}

export function describeFieldChange(field: string, before: ReinforceConfig, after: ReinforceConfig): string {
  const label = CONFIG_FIELD_LABELS[field] ?? field;
  const a = configFieldValue(before, field);
  const b = configFieldValue(after, field);
  if (typeof a === 'string' && typeof b === 'string' && a.trim() && b.trim() && field !== 'kind' && field !== 'effort') {
    const [ca, cb] = clipChangedText(a, b, 60);
    return `${label}: "${ca}" → "${cb}"`;
  }
  return `${label}: ${formatConfigValue(field, a)} → ${formatConfigValue(field, b)}`;
}

/** "Max iterations: 8 → 12 · Target score: 90 → 95" (empty string when nothing changed). */
export function describeConfigChanges(before: ReinforceConfig, after: ReinforceConfig, fields: readonly string[] = changedConfigFields(before, after)): string {
  return fields.map((f) => describeFieldChange(f, before, after)).join(' · ');
}

// ───────────────────────────── state → thread sync ─────────────────────────────

/** What {@link syncThread} already reported (persisted in the run file's engine section). */
export interface ThreadSyncState {
  status: ReinforceStatus;
  phase: ReinforcePhase;
  /** highest goal iteration index with a `started` entry (-1 = none) */
  iterationStarted: number;
  /** highest goal iteration index with a `finished` entry (-1 = none) */
  iterationFinished: number;
  /** LIVE policy version → last seen status */
  policy: Record<string, LivePolicyStatus>;
  /** lessonKey of every learning already shown */
  learnings: string[];
  feedError: boolean;
  rewardApproved: boolean;
  /** pending instruction ids at the last sync (consumption fallback) */
  pendingIds: string[];
}

const learningKeyCache = new WeakMap<readonly string[], { length: number; keys: string[] }>();

function learningKeys(list: readonly string[]): string[] {
  const cached = learningKeyCache.get(list);
  if (cached && cached.length === list.length) return cached.keys;
  const keys = list.map((l) => lessonKey(l));
  learningKeyCache.set(list, { length: list.length, keys });
  return keys;
}

/** Sync state that treats everything currently in the run as already reported. */
export function initialThreadSync(run?: ReinforceRun | null): ThreadSyncState {
  const state: ThreadSyncState = {
    status: 'draft',
    phase: 'setup',
    iterationStarted: -1,
    iterationFinished: -1,
    policy: {},
    learnings: [],
    feedError: false,
    rewardApproved: false,
    pendingIds: [],
  };
  if (!run) return state;
  state.status = run.status;
  state.phase = run.phase;
  for (const it of run.iterations) {
    state.iterationStarted = Math.max(state.iterationStarted, it.index);
    if (it.phase === 'done') state.iterationFinished = Math.max(state.iterationFinished, it.index);
  }
  for (const v of run.live?.versions ?? []) state.policy[String(v.version)] = v.status;
  state.learnings = [...learningKeys(run.learnings)];
  state.feedError = run.live?.metrics.feedStatus === 'error';
  state.rewardApproved = run.live?.rewardFunctionApproved === true;
  state.pendingIds = (run.pendingInstructions ?? []).map((p) => p.id);
  return state;
}

/** Lenient sync state from a run file (missing parts are seeded from the run). */
export function normalizeThreadSync(raw: unknown, run: ReinforceRun): ThreadSyncState {
  const seeded = initialThreadSync(run);
  if (!isPlainObject(raw)) return seeded;
  const int = (v: unknown, d: number) => (typeof v === 'number' && Number.isInteger(v) && v >= -1 ? v : d);
  const policy: Record<string, LivePolicyStatus> = { ...seeded.policy };
  if (isPlainObject(raw.policy)) {
    for (const [k, v] of Object.entries(raw.policy)) if (/^\d+$/.test(k) && typeof v === 'string' && POLICY_STATUSES.has(v)) policy[k] = v as LivePolicyStatus;
  }
  return {
    status: typeof raw.status === 'string' && RUN_STATUSES.has(raw.status) ? (raw.status as ReinforceStatus) : seeded.status,
    phase: typeof raw.phase === 'string' && RUN_PHASES.has(raw.phase) ? (raw.phase as ReinforcePhase) : seeded.phase,
    iterationStarted: int(raw.iterationStarted, seeded.iterationStarted),
    iterationFinished: int(raw.iterationFinished, seeded.iterationFinished),
    policy,
    learnings: Array.isArray(raw.learnings) ? raw.learnings.filter((x): x is string => typeof x === 'string').slice(-500) : seeded.learnings,
    feedError: typeof raw.feedError === 'boolean' ? raw.feedError : seeded.feedError,
    rewardApproved: typeof raw.rewardApproved === 'boolean' ? raw.rewardApproved : seeded.rewardApproved,
    pendingIds: Array.isArray(raw.pendingIds) ? raw.pendingIds.filter((x): x is string => typeof x === 'string').slice(0, 500) : seeded.pendingIds,
  };
}

function formatReward(n: number): string {
  return Number.isInteger(n) ? String(n) : n.toPrecision(4).replace(/\.?0+$/, '');
}

export function policyEntryText(v: LivePolicyVersion): string {
  const approach = v.approach.trim() ? ` — ${clipText(v.approach.trim(), 120)}` : '';
  const replay =
    v.replayReward !== null && v.baselineReplayReward !== null
      ? ` (replay ${formatReward(v.replayReward)} vs ${formatReward(v.baselineReplayReward)})`
      : v.replayReward !== null
        ? ` (replay ${formatReward(v.replayReward)})`
        : '';
  switch (v.status) {
    case 'candidate':
      return `v${v.version} is ready for evaluation${approach}`;
    case 'shadow':
      return `v${v.version} runs in shadow next to the champion${replay}${approach}`;
    case 'champion':
      return `v${v.version} is the champion${replay}${approach}`;
    case 'rejected':
      return `v${v.version} was rejected${replay}${v.error ? `: ${clipText(v.error, 300)}` : ''}`;
    case 'failed':
      return `v${v.version} failed${v.error ? `: ${clipText(v.error, 300)}` : ''}`;
    default:
      return `v${v.version} is ${v.status}`;
  }
}

function statusEvent(run: ReinforceRun, previous: ReinforceStatus): { event: RunThreadEvent; text: string } | null {
  const live = run.config.kind === 'live';
  switch (run.status) {
    case 'running': {
      if (previous === 'paused') return { event: 'resumed', text: 'Resumed.' };
      if (!FINISHED_STATUSES.has(previous)) return { event: 'started', text: 'Run started.' };
      if (!live && run.bestIteration !== null) {
        const score = run.bestScore !== null ? `, score ${run.bestScore}` : '';
        return { event: 'started', text: `Started again — continuing from the best version (iteration #${run.bestIteration}${score}).` };
      }
      const champion = run.live?.championVersion ?? null;
      return { event: 'started', text: live && champion !== null ? `Started again with policy v${champion}.` : 'Started again.' };
    }
    case 'paused':
      return { event: 'paused', text: run.phaseDetail?.trim() || 'Paused.' };
    case 'stopped':
      return { event: 'stopped', text: run.stopReason?.trim() || 'Stopped.' };
    case 'completed':
      return { event: 'completed', text: run.stopReason?.trim() || 'Completed.' };
    case 'failed':
      return { event: 'failed', text: run.stopReason?.trim() || 'The run failed.' };
    default:
      return null;
  }
}

function phaseText(run: ReinforceRun): string | null {
  if (run.config.kind === 'live') {
    const detail = run.phaseDetail?.trim() ? ` — ${clipText(run.phaseDetail.trim(), 200)}` : '';
    switch (run.phase) {
      case 'live': {
        const champion = run.live?.championVersion ?? null;
        return `Acting on live data${champion !== null ? ` with policy v${champion}` : ''}`;
      }
      case 'improving':
        return `Improving the policy${detail}`;
      case 'shadowing': {
        const challenger = run.live?.challengerVersion ?? null;
        return challenger !== null ? `Shadow-testing v${challenger} next to the champion` : 'Shadow-testing a challenger next to the champion';
      }
      default:
        return null;
    }
  }
  const label = GOAL_PHASE_LABELS[run.phase];
  if (!label) return null;
  const last = run.iterations[run.iterations.length - 1];
  return last ? `${label} iteration #${last.index}` : label;
}

function consumedLabel(run: ReinforceRun): string {
  if (run.config.kind === 'live') {
    const inProgress = (run.live?.versions ?? [])
      .filter((v) => v.status === 'building' || v.status === 'candidate' || v.status === 'shadow')
      .map((v) => v.version);
    return inProgress.length ? `Improvement cycle → v${Math.max(...inProgress)}` : 'Improvement cycle';
  }
  const last = run.iterations[run.iterations.length - 1];
  return last ? `Iteration ${last.index}` : 'Run setup';
}

/** Learning keys kept in a sync state (a learning is shown once, also when reported before it reaches run.learnings). */
const MAX_SYNC_LEARNING_KEYS = 500;
/** The learnings array (and its length) each sync state looked at last — unchanged lists are skipped on hot save paths. */
const learningsSeen = new WeakMap<ThreadSyncState, { list: readonly string[]; length: number }>();

/**
 * Appends thread entries for everything that changed since `sync` (and updates it): goal iterations started /
 * finished (a popped, never-built iteration's entry is removed), LIVE policy status changes, new learnings (goal:
 * after the iteration card), reward approval, feed errors, instructions consumed without being marked (fallback label),
 * status events and meaningful phase changes.
 */
export function syncThread(run: ReinforceRun, sync: ThreadSyncState, now: number = Date.now()): void {
  const live = run.config.kind === 'live';

  if (!live) {
    const maxIndex = run.iterations.reduce((m, it) => Math.max(m, it.index), -1);
    if (sync.iterationStarted > maxIndex) {
      const gone = sync.iterationStarted;
      run.thread = threadOf(run).filter((e) => !(e.kind === 'iteration' && e.index > maxIndex && e.index <= gone));
      sync.iterationStarted = maxIndex;
      sync.iterationFinished = Math.min(sync.iterationFinished, maxIndex);
    }
    for (const it of run.iterations) {
      if (it.index > sync.iterationStarted) {
        appendThreadEntry(run, { kind: 'iteration', index: it.index, stage: 'started' }, now);
        sync.iterationStarted = it.index;
      }
      if (it.phase === 'done' && it.index > sync.iterationFinished) {
        appendThreadEntry(run, { kind: 'iteration', index: it.index, stage: 'finished' }, now);
        sync.iterationFinished = it.index;
      }
    }
  } else {
    for (const v of run.live?.versions ?? []) {
      const key = String(v.version);
      if (sync.policy[key] === v.status) continue;
      sync.policy[key] = v.status;
      if (REPORTED_POLICY_STATUSES.has(v.status)) {
        appendThreadEntry(run, { kind: 'policy', version: v.version, status: v.status, text: policyEntryText(v) }, now);
      }
    }
  }

  const last = run.iterations[run.iterations.length - 1];
  const deferLearnings = !live && last !== undefined && last.phase === 'learning';
  const seen = learningsSeen.get(sync);
  if (!deferLearnings && !(seen && seen.list === run.learnings && seen.length === run.learnings.length)) {
    const keys = learningKeys(run.learnings);
    const known = new Set(sync.learnings);
    const fresh = keys.map((k, i) => (k && !known.has(k) ? i : -1)).filter((i) => i >= 0);
    if (fresh.length) {
      // Earlier keys stay: a learning reported through the live engine's hook is not shown again when it lands here.
      sync.learnings = [...sync.learnings, ...fresh.map((i) => keys[i])].slice(-MAX_SYNC_LEARNING_KEYS);
      appendThreadEntry(
        run,
        { kind: 'learnings', items: fresh.slice(0, MAX_LEARNING_ITEMS).map((i) => clipText(run.learnings[i], MAX_LEARNING_CHARS)) },
        now,
      );
    }
    learningsSeen.set(sync, { list: run.learnings, length: run.learnings.length });
  }

  if (live) {
    const approved = run.live?.rewardFunctionApproved === true;
    if (approved !== sync.rewardApproved) {
      sync.rewardApproved = approved;
      if (approved) appendEvent(run, 'reward_approved', 'The reward function is approved — the policy may act on the data.', now);
    }
    const feedError = run.live?.metrics.feedStatus === 'error';
    if (feedError !== sync.feedError) {
      sync.feedError = feedError;
      if (feedError) appendEvent(run, 'error', `Data feed error: ${run.live?.metrics.feedError?.trim() || 'unknown error'} — retrying.`, now);
    }
  }

  const pendingIds = (run.pendingInstructions ?? []).map((p) => p.id);
  if (sync.pendingIds.length) {
    const still = new Set(pendingIds);
    const gone = new Set(sync.pendingIds.filter((id) => !still.has(id)));
    if (gone.size) {
      const label = consumedLabel(run);
      for (const e of run.thread ?? []) {
        if (e.kind === 'user' && gone.has(e.id) && e.appliedAt === null) {
          e.appliedAt = now;
          e.appliedIn = label;
        }
      }
    }
  }
  sync.pendingIds = pendingIds;

  if (run.status !== sync.status) {
    const previous = sync.status;
    sync.status = run.status;
    const ev = statusEvent(run, previous);
    if (ev) appendEvent(run, ev.event, ev.text, now);
  }

  if (run.phase !== sync.phase) {
    sync.phase = run.phase;
    if (run.status === 'running') {
      const text = phaseText(run);
      if (text) appendEvent(run, 'phase', text, now);
    }
  }
}

// ───────────────────────────── load-time normalization ─────────────────────────────

const strOrNull = (v: unknown): string | null => (typeof v === 'string' && v ? v : null);
const numOrNull = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);

/** One stored thread entry, or null when unusable. */
export function normalizeThreadEntry(raw: unknown, fallbackAt: number = Date.now()): RunThreadEntry | null {
  if (!isPlainObject(raw)) return null;
  const id = typeof raw.id === 'string' && THREAD_ENTRY_ID_RE.test(raw.id) ? raw.id : newThreadEntryId();
  const at = numOrNull(raw.at) ?? fallbackAt;
  const text = typeof raw.text === 'string' ? clipText(raw.text, MAX_ENTRY_TEXT_CHARS) : null;
  switch (raw.kind) {
    case 'user':
      if (text === null) return null;
      return { id, at, kind: 'user', text, appliedAt: numOrNull(raw.appliedAt), appliedIn: strOrNull(raw.appliedIn) };
    case 'coordinator': {
      if (text === null) return null;
      const patchState = raw.patchState === 'applied' || raw.patchState === 'proposed' || raw.patchState === 'dismissed' ? raw.patchState : null;
      const configPatch = isPlainObject(raw.configPatch) ? (raw.configPatch as Partial<ReinforceConfig>) : null;
      const entry: ThreadEntryOf<'coordinator'> = {
        id,
        at,
        kind: 'coordinator',
        text,
        replyTo: strOrNull(raw.replyTo),
        configPatch,
        patchState: configPatch ? patchState : null,
      };
      if (raw.pending === true) entry.pending = true;
      return entry;
    }
    case 'event':
      if (text === null || typeof raw.event !== 'string' || !THREAD_EVENTS.has(raw.event)) return null;
      return { id, at, kind: 'event', event: raw.event as RunThreadEvent, text: clipText(text, MAX_EVENT_TEXT_CHARS) };
    case 'iteration':
      if (typeof raw.index !== 'number' || !Number.isInteger(raw.index) || raw.index < 0) return null;
      if (raw.stage !== 'started' && raw.stage !== 'finished') return null;
      return { id, at, kind: 'iteration', index: raw.index, stage: raw.stage };
    case 'policy':
      if (typeof raw.version !== 'number' || !Number.isInteger(raw.version) || raw.version < 1) return null;
      if (typeof raw.status !== 'string' || !POLICY_STATUSES.has(raw.status)) return null;
      return { id, at, kind: 'policy', version: raw.version, status: raw.status as LivePolicyStatus, text: text ?? '' };
    case 'learnings': {
      const items = Array.isArray(raw.items)
        ? raw.items.filter((x): x is string => typeof x === 'string' && x.trim() !== '').slice(0, MAX_LEARNING_ITEMS).map((x) => clipText(x, MAX_LEARNING_CHARS))
        : [];
      return items.length ? { id, at, kind: 'learnings', items } : null;
    }
    case 'operator_turn': {
      if (typeof raw.sessionId !== 'string' || !raw.sessionId) return null;
      const status = raw.status === 'running' || raw.status === 'done' || raw.status === 'error' || raw.status === 'aborted' ? raw.status : 'aborted';
      return { id, at, kind: 'operator_turn', sessionId: raw.sessionId, userMessageId: typeof raw.userMessageId === 'string' ? raw.userMessageId : '', status };
    }
    default:
      return null;
  }
}

/** Stored thread (invalid entries dropped, duplicate ids renamed, hard cap applied). */
export function normalizeThread(raw: unknown, fallbackAt: number = Date.now()): RunThreadEntry[] {
  if (!Array.isArray(raw)) return [];
  const seen = new Set<string>();
  const out: RunThreadEntry[] = [];
  for (const item of raw.slice(-THREAD_HARD_MAX_ENTRIES)) {
    const entry = normalizeThreadEntry(item, fallbackAt);
    if (!entry) continue;
    if (seen.has(entry.id)) entry.id = newThreadEntryId();
    seen.add(entry.id);
    out.push(entry);
  }
  return out;
}

export function normalizePendingInstructions(raw: unknown, fallbackAt: number = Date.now()): PendingInstruction[] {
  if (!Array.isArray(raw)) return [];
  const seen = new Set<string>();
  const out: PendingInstruction[] = [];
  for (const item of raw) {
    if (!isPlainObject(item) || typeof item.id !== 'string' || !THREAD_ENTRY_ID_RE.test(item.id) || typeof item.text !== 'string') continue;
    const text = item.text.trim();
    if (!text || seen.has(item.id)) continue;
    seen.add(item.id);
    out.push({ id: item.id, text: clipText(text, MAX_MESSAGE_CHARS), at: numOrNull(item.at) ?? fallbackAt });
    if (out.length >= MAX_PENDING_INSTRUCTIONS) break;
  }
  return out;
}

/**
 * Coordinator replies still marked pending in a stored run (the server stopped mid-call) become a notice; operator
 * turns still marked running become aborted (their session run ended with the server).
 */
export function settleInterruptedCoordinatorEntries(run: ReinforceRun): boolean {
  let changed = false;
  for (const e of run.thread ?? []) {
    if (e.kind === 'coordinator' && e.pending === true) {
      delete e.pending;
      if (!e.text.trim()) e.text = INTERRUPTED_COORDINATOR_TEXT;
      changed = true;
    } else if (e.kind === 'operator_turn' && e.status === 'running') {
      e.status = 'aborted';
      changed = true;
    }
  }
  return changed;
}

/** Thread for a run stored before threads existed: created, iterations / policy versions and the final status. */
export function backfillThread(run: ReinforceRun): RunThreadEntry[] {
  const entries: RunThreadEntry[] = [];
  const push = (input: NewThreadEntry, at: number) => entries.push({ ...input, id: newThreadEntryId(), at } as RunThreadEntry);
  push({ kind: 'event', event: 'created', text: 'Run created.' }, run.createdAt);
  if (run.config.kind === 'live') {
    for (const v of run.live?.versions ?? []) {
      if (REPORTED_POLICY_STATUSES.has(v.status)) push({ kind: 'policy', version: v.version, status: v.status, text: policyEntryText(v) }, v.createdAt || run.createdAt);
    }
  } else {
    for (const it of run.iterations) {
      const started = it.startedAt || run.createdAt;
      push({ kind: 'iteration', index: it.index, stage: 'started' }, started);
      if (it.phase === 'done') push({ kind: 'iteration', index: it.index, stage: 'finished' }, it.endedAt ?? started);
    }
  }
  const status = statusEvent(run, run.status === 'running' ? 'draft' : 'running');
  if (status && run.status !== 'running') push({ kind: 'event', event: status.event, text: status.text }, run.updatedAt);
  entries.sort((a, b) => a.at - b.at);
  return trimThread(entries, Date.now());
}
