import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import { randomBytes } from 'node:crypto';
import type {
  ImageRef,
  ReinforceCheckResult,
  ReinforceIteration,
  ReinforcePhase,
  ReinforceRun,
  ReinforceRunSummary,
  ReinforceScore,
  ReinforceStatus,
} from '../../shared/protocol';
import type {
  EnvironmentProcessState,
  LiveMetrics,
  LivePolicyStatus,
  LivePolicyVersion,
  LiveRunState,
  LiveStep,
} from '../../shared/reinforce';
import type { PendingInstruction } from '../../shared/reinforceThread';
import { quarantineFileSync, withFsRetry, writeFileAtomic } from '../config';
import { sanitizeIterationAudit, sanitizeProjectRunPlan, sanitizeRunRequirements } from './auditPersist';
import { sanitizeStoredAppliedInstructions, sanitizeStoredAutopilotState, sanitizeStoredInstructionImpact } from './autopilot';
import { sanitizeDerivedRules, sanitizeRewardAudit, sanitizeSignalSummary, sanitizeStepSignals } from './live/config';
import { sanitizeBaseLog, sanitizeBaseProposals } from './live/base';
import {
  backfillThread,
  initialThreadSync,
  normalizePendingInstructions,
  normalizeThread,
  normalizeThreadSync,
  settleInterruptedCoordinatorEntries,
  syncThread,
  type ThreadSyncState,
} from './thread';
import { kindOf, sanitizeStoredConfig } from './validate';

/**
 * Reinforce run persistence (SPEC-PHASE3.md §4.2): `<dataDir>/reinforce/<id>.json` holding the public ReinforceRun
 * plus the engine's private bookkeeping (commits, counters). Writes are debounced and atomic; the previous version is
 * kept as `<id>.json.bak` and used when the main file is corrupt. Runs that were `running` when the server stopped
 * load as `paused` with their half-finished iteration marked as interrupted (the service resumes the AUTOPILOT ones
 * right after loading, SPEC-PHASE3.md §13.1.4 — see `RunLoadReport.recoveredIds`). LIVE runs are recovered through a
 * hook (the live controller's `recover`) when one is given.
 */

export const RUN_ID_RE = /^[a-f0-9]{16}$/;
export const DEFAULT_RUN_SAVE_DEBOUNCE_MS = 400;
const RETRY_FAILED_SAVE_MS = 2000;
const FILE_VERSION = 1;

export const INTERRUPTED_BY_RESTART = 'Interrupted when Somnus AI DevTool closed.';
export const INTERRUPTED_BY_STOP = 'Stopped before this iteration finished.';
export const INTERRUPTED_BY_SHUTDOWN = INTERRUPTED_BY_RESTART;
export const PAUSED_BY_RESTART_DETAIL = 'Paused because Somnus AI DevTool closed while the run was active.';

const LIVE_RECENT_STEPS_MAX = 200;
const LIVE_SERIES_MAX = 2000;

export function newRunId(): string {
  return randomBytes(8).toString('hex');
}

/** First 8 characters of the id (branch/tag names). */
export function shortRunId(id: string): string {
  return id.slice(0, 8);
}

export interface EngineState {
  /** Commit the run started from (after setup) */
  baseCommit: string | null;
  /** Commit of the best version (reset target after regressions) */
  bestCommit: string | null;
  /** Commit the next iteration builds on */
  headCommit: string | null;
  /** Iteration whose code is at headCommit */
  headIteration: number | null;
  /** Running time in ms (excluding pauses) */
  activeMs: number;
  /** Consecutive iterations without a new best */
  noImprovement: number;
  /** Patience bookkeeping: 'pending' → the next iteration tries a different approach; 'used' → it did */
  differentApproach: 'none' | 'pending' | 'used';
  consecutiveFailures: number;
  /** What the run's chat thread already shows (thread.ts syncThread) */
  thread: ThreadSyncState;
  /** User instructions taken for an iteration (planning → building prompt); restored when that iteration's work is lost */
  instructions: { iteration: number; items: PendingInstruction[] } | null;
  /** START AGAIN: "target reached" only ends the run after an iteration newer than this index */
  continueAfter: number | null;
  /** START AGAIN: reset the workspace to the best checkpoint when the loop prepares */
  restartFromBest: boolean;
}

export interface StoredRun {
  run: ReinforceRun;
  engine: EngineState;
}

export function initialEngineState(): EngineState {
  return {
    baseCommit: null,
    bestCommit: null,
    headCommit: null,
    headIteration: null,
    activeMs: 0,
    noImprovement: 0,
    differentApproach: 'none',
    consecutiveFailures: 0,
    thread: initialThreadSync(),
    instructions: null,
    continueAfter: null,
    restartFromBest: false,
  };
}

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

/** Empty LIVE state of a newly created live run. */
export function initialLiveState(): LiveRunState {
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

export function isInterruptedIteration(it: ReinforceIteration): boolean {
  return it.error === INTERRUPTED_BY_RESTART || it.error === INTERRUPTED_BY_STOP;
}

/**
 * Closes the unfinished last iteration after a stop/restart. The baseline is simply re-evaluated later; planning (or
 * building that has not created its session yet) has changed nothing and continues as is; anything later is marked
 * interrupted (its work is discarded to the last checkpoint when the run continues). Returns true when it changed.
 */
export function interruptUnfinishedIteration(run: ReinforceRun, reason: string, now: number): boolean {
  const it = run.iterations[run.iterations.length - 1];
  if (!it || it.phase === 'done') return false;
  if (it.index === 0) {
    it.phase = 'baseline';
    it.score = null;
    it.screenshots = [];
    it.error = null;
    it.endedAt = null;
    return true;
  }
  if (it.phase === 'planning' || (it.phase === 'building' && !it.sessionId)) return false;
  if (it.phase === 'learning' && it.commit) {
    // The checkpoint is already saved (kept or reverted); only the reflection was cut short.
    it.phase = 'done';
    it.endedAt = now;
    return true;
  }
  it.phase = 'done';
  it.endedAt = now;
  it.kept = false;
  it.error = reason;
  return true;
}

/**
 * True for a run the engines paused because Somnus AI DevTool was closing (clean shutdown) — it was active when the
 * app went down exactly like a run whose file still says `running` after a crash, so the autopilot resumes it on
 * the next boot (SPEC-PHASE3.md §13.1.4). A pause by the user carries another detail and is never resumed.
 */
export function pausedByShutdown(run: Pick<ReinforceRun, 'status' | 'phaseDetail'>): boolean {
  return run.status === 'paused' && run.phaseDetail === PAUSED_BY_RESTART_DETAIL;
}

/**
 * running → paused after a server restart (goal runs; LIVE runs only get the generic status change here). A run the
 * previous instance paused for its own shutdown counts as recovered too (it stays paused with the same detail).
 */
export function recoverAfterRestart(entry: StoredRun, now: number): boolean {
  const run = entry.run;
  if (run.status !== 'running') return pausedByShutdown(run);
  if (kindOf(run.config) === 'goal') interruptUnfinishedIteration(run, INTERRUPTED_BY_RESTART, now);
  else if (run.live) run.live.learning = false;
  run.status = 'paused';
  run.phase = 'paused';
  run.phaseDetail = PAUSED_BY_RESTART_DETAIL;
  run.updatedAt = now;
  return true;
}

export function toRunSummary(run: ReinforceRun): ReinforceRunSummary {
  const kind = kindOf(run.config);
  const summary: ReinforceRunSummary = {
    id: run.id,
    title: run.title,
    status: run.status,
    phase: run.phase,
    workspace: run.config.workspace,
    iterations: kind === 'live' ? (run.live?.versions.length ?? 0) : run.iterations.filter((it) => it.index >= 1).length,
    bestScore: run.bestScore,
    updatedAt: run.updatedAt,
    kind,
  };
  if (kind === 'live') {
    summary.liveReward = run.live?.metrics.rollingReward ?? null;
    summary.championVersion = run.live?.championVersion ?? null;
  }
  return summary;
}

// ───────────────────────────── lenient load-time normalization ─────────────────────────────

const STATUSES = new Set<ReinforceStatus>(['draft', 'running', 'paused', 'completed', 'stopped', 'failed']);
const PHASES = new Set<ReinforcePhase>([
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
const POLICY_STATUSES = new Set<LivePolicyStatus>(['building', 'candidate', 'shadow', 'champion', 'retired', 'rejected', 'failed']);
const FEED_STATUSES = new Set<LiveMetrics['feedStatus']>(['idle', 'starting', 'running', 'stalled', 'error']);

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}
const str = (v: unknown, d = ''): string => (typeof v === 'string' ? v : d);
const strOrNull = (v: unknown): string | null => (typeof v === 'string' && v ? v : null);
const num = (v: unknown, d: number): number => (typeof v === 'number' && Number.isFinite(v) ? v : d);
const numOrNull = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const boolOrNull = (v: unknown): boolean | null => (typeof v === 'boolean' ? v : null);
const strList = (v: unknown): string[] => (Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string') : []);

function isImageRef(v: unknown): v is ImageRef {
  return isPlainObject(v) && typeof v.id === 'string' && typeof v.url === 'string' && typeof v.mimeType === 'string';
}

function normalizeScore(v: unknown): ReinforceScore | null {
  if (!isPlainObject(v)) return null;
  const results: ReinforceCheckResult[] = Array.isArray(v.results)
    ? v.results.filter(isPlainObject).map((r) => ({
        checkId: str(r.checkId),
        label: str(r.label),
        passed: boolOrNull(r.passed),
        score: num(r.score, 0),
        detail: str(r.detail),
      }))
    : [];
  return { total: num(v.total, 0), results, judgeSummary: str(v.judgeSummary), issues: strList(v.issues) };
}

function normalizeIteration(v: unknown, fallbackIndex: number): ReinforceIteration | null {
  if (!isPlainObject(v)) return null;
  const phase = typeof v.phase === 'string' && PHASES.has(v.phase as ReinforcePhase) ? (v.phase as ReinforcePhase) : 'done';
  // §20: the engine's audit of the builder's work survives a restart
  const audit = sanitizeIterationAudit(v.audit);
  return {
    ...(audit ? { audit } : {}),
    index: Math.max(0, Math.floor(num(v.index, fallbackIndex))),
    startedAt: num(v.startedAt, 0),
    endedAt: numOrNull(v.endedAt),
    phase,
    plan: str(v.plan),
    sessionId: strOrNull(v.sessionId),
    builderReport: str(v.builderReport),
    score: normalizeScore(v.score),
    delta: numOrNull(v.delta),
    kept: boolOrNull(v.kept),
    commit: strOrNull(v.commit),
    learnings: strList(v.learnings),
    screenshots: Array.isArray(v.screenshots) ? v.screenshots.filter(isImageRef) : [],
    error: strOrNull(v.error),
  };
}

function normalizeLiveVersion(v: unknown): LivePolicyVersion | null {
  if (!isPlainObject(v) || typeof v.version !== 'number' || !Number.isFinite(v.version)) return null;
  const signalSummary = sanitizeSignalSummary(v.signalSummary);
  return {
    ...(signalSummary ? { signalSummary } : {}),
    version: Math.floor(v.version),
    createdAt: num(v.createdAt, 0),
    status: typeof v.status === 'string' && POLICY_STATUSES.has(v.status as LivePolicyStatus) ? (v.status as LivePolicyStatus) : 'failed',
    path: str(v.path),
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

function normalizeLiveStep(v: unknown): LiveStep | null {
  if (!isPlainObject(v) || typeof v.seq !== 'number' || !Number.isFinite(v.seq)) return null;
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
          .filter((b): b is Record<string, unknown> => isPlainObject(b) && typeof b.ruleId === 'string' && typeof b.value === 'number' && Number.isFinite(b.value))
          .map((b) => ({ ruleId: b.ruleId as string, value: b.value as number }))
      : [],
    policyVersion: num(v.policyVersion, 0),
    shadow,
    error: strOrNull(v.error),
    ...(reasoning !== null ? { reasoning } : {}),
    ...(signals ? { signals } : {}),
  };
}

/** Lenient LIVE state from a stored run file (missing parts get their defaults). */
export function normalizeLiveState(v: unknown): LiveRunState {
  const state = initialLiveState();
  if (!isPlainObject(v)) return state;
  const m = isPlainObject(v.metrics) ? v.metrics : {};
  state.metrics = {
    steps: Math.max(0, Math.floor(num(m.steps, 0))),
    totalReward: num(m.totalReward, 0),
    meanReward: numOrNull(m.meanReward),
    rollingReward: numOrNull(m.rollingReward),
    positiveRate: numOrNull(m.positiveRate),
    lastObservationAt: numOrNull(m.lastObservationAt),
    feedStatus: typeof m.feedStatus === 'string' && FEED_STATUSES.has(m.feedStatus as LiveMetrics['feedStatus']) ? (m.feedStatus as LiveMetrics['feedStatus']) : 'idle',
    feedError: strOrNull(m.feedError),
  };
  state.versions = Array.isArray(v.versions) ? v.versions.map(normalizeLiveVersion).filter((x): x is LivePolicyVersion => x !== null) : [];
  const versionNumbers = new Set(state.versions.map((x) => x.version));
  const champion = numOrNull(v.championVersion);
  const challenger = numOrNull(v.challengerVersion);
  state.championVersion = champion !== null && versionNumbers.has(champion) ? champion : null;
  state.challengerVersion = challenger !== null && versionNumbers.has(challenger) ? challenger : null;
  state.recentSteps = Array.isArray(v.recentSteps)
    ? v.recentSteps.map(normalizeLiveStep).filter((x): x is LiveStep => x !== null).slice(-LIVE_RECENT_STEPS_MAX)
    : [];
  state.rewardSeries = Array.isArray(v.rewardSeries)
    ? v.rewardSeries
        .filter(
          (p): p is Record<string, number> =>
            isPlainObject(p) && [p.at, p.seq, p.reward, p.rolling, p.version].every((x) => typeof x === 'number' && Number.isFinite(x)),
        )
        .map((p) => ({ at: p.at, seq: p.seq, reward: p.reward, rolling: p.rolling, version: p.version }))
        .slice(-LIVE_SERIES_MAX)
    : [];
  state.rewardFunctionPath = strOrNull(v.rewardFunctionPath);
  state.rewardFunctionApproved = v.rewardFunctionApproved === true;
  state.lastLearnAt = numOrNull(v.lastLearnAt);
  state.nextLearnAt = numOrNull(v.nextLearnAt);
  state.learning = v.learning === true;
  // §14.1: derived-rule provenance and the last reward audit survive a restart
  const derivedRules = sanitizeDerivedRules(v.derivedRules);
  if (derivedRules) state.derivedRules = derivedRules;
  const rewardAudit = sanitizeRewardAudit(v.rewardAudit);
  if (rewardAudit) state.rewardAudit = rewardAudit;
  // the champion version the paper budget was last reset for (set by the engine) survives a restart
  if (typeof v.budgetResetVersion === 'number' && Number.isInteger(v.budgetResetVersion)) state.budgetResetVersion = v.budgetResetVersion;
  else if (v.budgetResetVersion === null) state.budgetResetVersion = null;
  // §19: proposed base changes and the base change log survive a restart
  const baseProposals = sanitizeBaseProposals(v.baseProposals);
  if (baseProposals) state.baseProposals = baseProposals;
  const baseLog = sanitizeBaseLog(v.baseLog);
  if (baseLog) state.baseLog = baseLog;
  return state;
}

function normalizeEngine(v: unknown, run: ReinforceRun, threadStored: boolean): EngineState {
  const base = initialEngineState();
  // Without a stored thread the thread was backfilled: seed the sync state from the run so nothing is repeated.
  base.thread = initialThreadSync(run);
  if (!isPlainObject(v)) return base;
  let instructions: EngineState['instructions'] = null;
  if (isPlainObject(v.instructions) && typeof v.instructions.iteration === 'number' && Number.isInteger(v.instructions.iteration)) {
    const items = normalizePendingInstructions(v.instructions.items, run.updatedAt);
    if (items.length) instructions = { iteration: v.instructions.iteration, items };
  }
  const continueAfter = numOrNull(v.continueAfter);
  return {
    thread: threadStored ? normalizeThreadSync(v.thread, run) : base.thread,
    instructions,
    continueAfter: continueAfter === null ? null : Math.floor(continueAfter),
    restartFromBest: v.restartFromBest === true,
    baseCommit: strOrNull(v.baseCommit),
    bestCommit: strOrNull(v.bestCommit),
    headCommit: strOrNull(v.headCommit),
    headIteration: numOrNull(v.headIteration),
    activeMs: Math.max(0, num(v.activeMs, 0)),
    noImprovement: Math.max(0, Math.floor(num(v.noImprovement, 0))),
    differentApproach: v.differentApproach === 'pending' || v.differentApproach === 'used' ? v.differentApproach : 'none',
    consecutiveFailures: Math.max(0, Math.floor(num(v.consecutiveFailures, 0))),
  };
}

/**
 * Environment process states from a run file. The processes ended with the previous server, so every state comes back
 * `stopped` without process id / pid (restarts, last start, exit code and error are kept for the CONSOLES tab).
 */
export function normalizeStoredEnvironmentStates(v: unknown): EnvironmentProcessState[] {
  if (!Array.isArray(v)) return [];
  const seen = new Set<string>();
  const out: EnvironmentProcessState[] = [];
  for (const s of v) {
    if (!isPlainObject(s) || typeof s.id !== 'string' || !s.id || seen.has(s.id)) continue;
    seen.add(s.id);
    out.push({
      id: s.id,
      processId: null,
      pid: null,
      status: 'stopped',
      restarts: Math.max(0, Math.floor(num(s.restarts, 0))),
      lastStartedAt: numOrNull(s.lastStartedAt),
      lastExitCode: numOrNull(s.lastExitCode),
      error: strOrNull(s.error),
      external: false,
    });
  }
  return out;
}

/** Parses a stored run file (`{version, run, engine}` or a bare ReinforceRun). Throws when unusable. */
export function normalizeStoredRun(raw: unknown, id: string, fallbackTime: number): StoredRun {
  if (!isPlainObject(raw)) throw new Error('not an object');
  const runRaw = isPlainObject(raw.run) ? raw.run : raw;
  const config = sanitizeStoredConfig(runRaw.config);
  if (!config) throw new Error('missing config');
  const iterations = (Array.isArray(runRaw.iterations) ? runRaw.iterations : [])
    .map((it, i) => normalizeIteration(it, i))
    .filter((it): it is ReinforceIteration => it !== null);
  const createdAt = num(runRaw.createdAt, fallbackTime);
  const status = typeof runRaw.status === 'string' && STATUSES.has(runRaw.status as ReinforceStatus) ? (runRaw.status as ReinforceStatus) : 'paused';
  const phase = typeof runRaw.phase === 'string' && PHASES.has(runRaw.phase as ReinforcePhase) ? (runRaw.phase as ReinforcePhase) : 'setup';
  const bestIteration = numOrNull(runRaw.bestIteration);
  const run: ReinforceRun = {
    id,
    title: str(runRaw.title).trim() || 'Reinforce run',
    createdAt,
    updatedAt: num(runRaw.updatedAt, createdAt),
    config,
    status,
    phase,
    phaseDetail: strOrNull(runRaw.phaseDetail),
    branch: strOrNull(runRaw.branch),
    iterations,
    bestIteration: bestIteration !== null && iterations.some((it) => it.index === bestIteration) ? bestIteration : null,
    bestScore: numOrNull(runRaw.bestScore),
    learnings: strList(runRaw.learnings),
    stopReason: strOrNull(runRaw.stopReason),
  };
  if (kindOf(config) === 'live') run.live = normalizeLiveState(runRaw.live);
  run.pendingInstructions = normalizePendingInstructions(runRaw.pendingInstructions, run.updatedAt);
  const environment = normalizeStoredEnvironmentStates(runRaw.environment);
  if (environment.length) run.environment = environment;
  if (typeof runRaw.operatorSessionId === 'string' && runRaw.operatorSessionId) run.operatorSessionId = runRaw.operatorSessionId;
  // §12.3 / §13 bookkeeping
  const autopilotState = sanitizeStoredAutopilotState(runRaw.autopilotState);
  if (autopilotState) run.autopilotState = autopilotState;
  // §20: the requirements derived from the goal and the detected "how to run" plan
  const requirements = sanitizeRunRequirements(runRaw.requirements);
  if (requirements) run.requirements = requirements;
  const runPlan = sanitizeProjectRunPlan(runRaw.runPlan);
  if (runPlan) run.runPlan = runPlan;
  const applied = sanitizeStoredAppliedInstructions(runRaw.appliedInstructions, run.updatedAt);
  if (applied.length) {
    run.appliedInstructions = applied;
    if (kindOf(config) === 'live') run.instructionImpact = sanitizeStoredInstructionImpact(runRaw.instructionImpact, applied);
  }
  const threadStored = Array.isArray(runRaw.thread);
  run.thread = threadStored ? normalizeThread(runRaw.thread, run.updatedAt) : backfillThread(run);
  const settled = settleInterruptedCoordinatorEntries(run);
  const entry: StoredRun = { run, engine: normalizeEngine(isPlainObject(raw.run) ? raw.engine : null, run, threadStored) };
  if (!threadStored || settled) migratedEntries.add(entry);
  return entry;
}

/** Entries whose file predates run threads or had interrupted coordinator replies (saved right after loading). */
const migratedEntries = new WeakSet<StoredRun>();

// ───────────────────────────── store ─────────────────────────────

export interface RunLoadReport {
  loaded: number;
  /** Files renamed to *.corrupt */
  corrupt: string[];
  /** Runs switched from running to paused, plus runs the previous instance paused for its own shutdown */
  recovered: number;
  /** Ids of those runs (the service resumes the autopilot ones, SPEC-PHASE3.md §13.1.4) */
  recoveredIds: string[];
}

export interface RunLoadOptions {
  /**
   * Recovers a LIVE run that was `running` when the server stopped (the live controller's `recover`). Returns the
   * recovered run (may be the same object). Without it, LIVE runs get the generic running → paused change.
   */
  recoverLive?(run: ReinforceRun): ReinforceRun;
}

export class ReinforceStore {
  readonly dir: string;
  private readonly debounceMs: number;
  private readonly entries = new Map<string, StoredRun>();
  private readonly timers = new Map<string, NodeJS.Timeout>();
  private readonly dirty = new Set<string>();
  private readonly writes = new Map<string, Promise<void>>();
  private closed = false;

  constructor(dataDir: string, opts: { debounceMs?: number } = {}) {
    this.dir = path.join(dataDir, 'reinforce');
    this.debounceMs = opts.debounceMs ?? DEFAULT_RUN_SAVE_DEBOUNCE_MS;
  }

  private fileFor(id: string): string {
    return path.join(this.dir, `${id}.json`);
  }

  private readFile(file: string, id: string): StoredRun {
    const stat = fs.statSync(file);
    const text = fs.readFileSync(file, 'utf8').replace(/^﻿/, '');
    return normalizeStoredRun(JSON.parse(text), id, stat.mtimeMs);
  }

  /** Loads every run file; corrupt files are quarantined (falling back to the .bak copy); running → paused. */
  load(now: number = Date.now(), opts: RunLoadOptions = {}): RunLoadReport {
    const report: RunLoadReport = { loaded: 0, corrupt: [], recovered: 0, recoveredIds: [] };
    fs.mkdirSync(this.dir, { recursive: true });
    let names: string[];
    try {
      names = fs.readdirSync(this.dir);
    } catch (err) {
      console.error(`[localclaude] could not list ${this.dir}:`, (err as Error).message);
      return report;
    }
    const ids = new Set<string>();
    for (const name of names) {
      const full = path.join(this.dir, name);
      if (name.endsWith('.tmp')) {
        try {
          fs.rmSync(full, { force: true });
        } catch {
          /* ignore */
        }
        continue;
      }
      const m = /^([a-f0-9]{16})\.json(?:\.bak)?$/.exec(name);
      if (m) ids.add(m[1]);
    }
    for (const id of ids) {
      const file = this.fileFor(id);
      const bak = `${file}.bak`;
      let entry: StoredRun | null = null;
      let fromBackup = false;
      if (fs.existsSync(file)) {
        try {
          entry = this.readFile(file, id);
        } catch (err) {
          const moved = quarantineFileSync(file);
          console.error(`[localclaude] skipped corrupt reinforce run ${file}: ${(err as Error).message}`);
          if (moved) report.corrupt.push(moved);
        }
      }
      if (!entry && fs.existsSync(bak)) {
        try {
          entry = this.readFile(bak, id);
          fromBackup = true;
        } catch {
          entry = null;
        }
      }
      if (!entry) continue;
      this.entries.set(id, entry);
      report.loaded++;
      let recovered = false;
      const wasRunning = entry.run.status === 'running';
      if ((wasRunning || pausedByShutdown(entry.run)) && kindOf(entry.run.config) === 'live' && opts.recoverLive) {
        try {
          const next = opts.recoverLive(entry.run);
          entry.run = next;
          if (next.status === 'running') recoverAfterRestart(entry, now);
          recovered = wasRunning || pausedByShutdown(next);
        } catch (err) {
          console.error(`[localclaude] could not recover live run ${id}:`, (err as Error).message);
          recovered = recoverAfterRestart(entry, now);
        }
      } else {
        recovered = recoverAfterRestart(entry, now);
      }
      if (recovered) {
        report.recovered++;
        report.recoveredIds.push(id);
      }
      if ((recovered && wasRunning) || fromBackup || migratedEntries.has(entry)) this.save(entry);
    }
    return report;
  }

  get(id: string): StoredRun | undefined {
    return this.entries.get(id);
  }

  has(id: string): boolean {
    return this.entries.has(id);
  }

  all(): StoredRun[] {
    return [...this.entries.values()];
  }

  summaries(): ReinforceRunSummary[] {
    return this.all()
      .map((e) => toRunSummary(e.run))
      .sort((a, b) => b.updatedAt - a.updatedAt);
  }

  /** Adds (or replaces, e.g. with a detached copy after a force stop) the stored object for an id and saves it. */
  put(entry: StoredRun): void {
    this.entries.set(entry.run.id, entry);
    this.updateThread(entry);
    this.dirty.add(entry.run.id);
    this.schedule(entry.run.id, this.debounceMs);
  }

  /** Debounced save. Ignored when `entry` is no longer the stored object (deleted or detached). */
  save(entry: StoredRun): void {
    if (this.entries.get(entry.run.id) !== entry) return;
    this.updateThread(entry);
    this.dirty.add(entry.run.id);
    this.schedule(entry.run.id, this.debounceMs);
  }

  /** Keeps the run's chat thread in step with its state — every persisted change passes through put/save. */
  private updateThread(entry: StoredRun): void {
    try {
      entry.engine.thread ??= initialThreadSync(entry.run);
      syncThread(entry.run, entry.engine.thread, Date.now());
    } catch (err) {
      console.error(`[localclaude] could not update the thread of reinforce run ${entry.run.id}:`, (err as Error).message);
    }
  }

  isCurrent(entry: StoredRun): boolean {
    return this.entries.get(entry.run.id) === entry;
  }

  private schedule(id: string, delayMs: number): void {
    if (this.timers.has(id)) return;
    const timer = setTimeout(() => {
      this.timers.delete(id);
      void this.flush(id);
    }, delayMs);
    timer.unref?.();
    this.timers.set(id, timer);
  }

  flush(id: string): Promise<void> {
    const timer = this.timers.get(id);
    if (timer) {
      clearTimeout(timer);
      this.timers.delete(id);
    }
    const previous = this.writes.get(id) ?? Promise.resolve();
    if (!this.dirty.has(id)) return previous;
    this.dirty.delete(id);
    const chain = previous.then(() => this.writeNow(id));
    this.writes.set(id, chain);
    void chain.finally(() => {
      if (this.writes.get(id) === chain) this.writes.delete(id);
    });
    return chain;
  }

  private async writeNow(id: string): Promise<void> {
    const entry = this.entries.get(id);
    if (!entry) return;
    let json: string;
    try {
      json = JSON.stringify({ version: FILE_VERSION, run: entry.run, engine: entry.engine });
    } catch (err) {
      console.error(`[localclaude] could not serialize reinforce run ${id}:`, (err as Error).message);
      return;
    }
    const file = this.fileFor(id);
    try {
      await fsp.mkdir(this.dir, { recursive: true });
      if (fs.existsSync(file)) {
        await withFsRetry(() => fsp.copyFile(file, `${file}.bak`)).catch(() => undefined);
      }
      await writeFileAtomic(file, json);
    } catch (err) {
      console.error(`[localclaude] failed to save reinforce run ${id}:`, (err as Error).message);
      if (!this.closed && this.entries.has(id)) {
        this.dirty.add(id);
        this.schedule(id, RETRY_FAILED_SAVE_MS);
      }
    }
  }

  async flushAll(): Promise<void> {
    const ids = new Set([...this.dirty, ...this.timers.keys(), ...this.writes.keys()]);
    await Promise.allSettled([...ids].map((id) => this.flush(id)));
  }

  async close(): Promise<void> {
    this.closed = true;
    await this.flushAll();
    for (const t of this.timers.values()) clearTimeout(t);
    this.timers.clear();
  }

  /** Removes a run from memory and disk (including its backup). */
  async delete(id: string): Promise<boolean> {
    if (!this.entries.has(id)) return false;
    this.entries.delete(id);
    this.dirty.delete(id);
    const timer = this.timers.get(id);
    if (timer) {
      clearTimeout(timer);
      this.timers.delete(id);
    }
    await (this.writes.get(id) ?? Promise.resolve()).catch(() => undefined);
    const file = this.fileFor(id);
    for (const f of [file, `${file}.bak`]) {
      try {
        await withFsRetry(() => fsp.rm(f, { force: true }));
      } catch (err) {
        console.error(`[localclaude] could not delete ${f}:`, (err as Error).message);
      }
    }
    return true;
  }
}
