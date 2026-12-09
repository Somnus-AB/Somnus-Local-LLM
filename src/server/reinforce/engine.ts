import fs from 'node:fs';
import type {
  CreateSessionRequest,
  GlobalSettings,
  PermissionMode,
  ReinforceIteration,
  ReinforcePhase,
  ReinforceRun,
  ServerEvent,
  Session,
  SessionRuntimeState,
  SessionSummary,
} from '../../shared/protocol';
import type { AuditFinding, IterationAudit, RunRequirements } from '../../shared/reinforce';
import type { RunInput, RunOutcome } from '../agent/types';
import type { OllamaClient } from '../ollama/types';
import { auditWork, deriveRequirements, requirementsBasis, type AuditInput } from './audit';
import { HttpError, errorMessage } from '../security';
import type { ProcessManager } from '../tools/processes';
import {
  EMPTY_REPLIES_NOTE,
  MODEL_FAILURES_BEFORE_FALLBACK,
  RETRY_BACKOFF_MS,
  autopilotEnabled,
  autopilotStateOf,
  classifyModelFailure,
  clipTail,
  formatDelay,
  recordAppliedInstructions,
  retryDelayMs,
  retryDetail,
  fallbackSwitchNote,
  selectFallbackModel,
} from './autopilot';
import { mergeEnvironmentFile, type EnvironmentManager } from './environment';
import { builderGuardEnv, runEnvironmentUrl } from './builderGuard';
import { previousAttemptBlock } from './live/prompts';
import { setSessionEnv } from '../tools/sessionEnv';
import { oneLine, truncateMiddle } from '../tools/shell';
import {
  commandChecksPass,
  evaluateWorkspace,
  type EvaluationEnv,
  type EvaluationResult,
  type ReinforceBrowser,
  type ReinforceProcesses,
  type ReinforceVision,
} from './checks';
import { GitError, type Git } from './git';
import {
  RUN_LESSONS_MAX,
  cleanLesson,
  mergeLessons,
  projectLearningsFile,
  readLessons,
  recordLessons,
  type LessonInput,
} from './learnings';
import { ModelJsonError, abortError, asObject, asText, asTextList, callModelJson, isAbortLike } from './llm';
import {
  PLAN_SCHEMA,
  REFLECTION_SCHEMA,
  buildBuilderPrompt,
  buildPlanningPrompt,
  buildReflectionPrompt,
  composePlanText,
} from './prompts';
import type { PendingInstruction } from '../../shared/reinforceThread';
import type { ReinforceConfig } from '../../shared/protocol';
import {
  INTERRUPTED_BY_SHUTDOWN,
  INTERRUPTED_BY_STOP,
  PAUSED_BY_RESTART_DETAIL,
  interruptUnfinishedIteration,
  isInterruptedIteration,
  shortRunId,
  type ReinforceStore,
  type StoredRun,
} from './store';
import { appendEvent, consumeInstructions, describeConfigChanges, restoreInstructions } from './thread';
import { detectProject } from './project';
import { REINFORCE_LIMITS, assertSafeWorkspace, judgeModelOf, kindOf, startProblem } from './validate';

/**
 * GOAL engine (SPEC-PHASE3.md §4.2): setup (git checkpoints on a run branch) → baseline → iterations of planning →
 * building (child Code session via RunManager.runAndWait) → evaluating (checks.ts) → learning (keep best / reset,
 * reflection into the learnings memory) until a stop condition. Pause finishes the current phase; stop aborts the
 * builder and started processes; force stop detaches the loop and marks the run stopped instantly. Every change is
 * persisted (debounced) and broadcast as `reinforce_updated` (≤ 2/s per run).
 *
 * AUTOPILOT (SPEC-PHASE3.md §13, `config.autopilot`): a failed iteration or a crashed loop never fails the run — it
 * waits with back-off (1 → 3 → 8 → 15 min, then every 15 min) and continues; the next builder prompt starts with what
 * went wrong, and after repeated model-caused failures the builder switches to a fallback model. The stop rules
 * (target score, max iterations, time budget, patience) stay as they are.
 */

export const MAX_CONSECUTIVE_FAILURES = 3;
/** A new best needs total ≥ best + this. */
export const IMPROVEMENT_THRESHOLD = 0.5;
/** With keepBest, a result below best − this is reset to the best checkpoint. */
export const REGRESSION_TOLERANCE = 2;
export const STOPPED_BY_USER = 'Stopped by you.';
export const FORCE_STOPPED_BY_USER = 'Force-stopped by you.';
export const WAITING_FOR_APPROVAL = 'Waiting for approval';

const DEFAULT_BROADCAST_INTERVAL_MS = 500;
const DEFAULT_STOP_WAIT_MS = 8000;
const DEFAULT_PERMISSION_POLL_MS = 1000;
const SHUTDOWN_WAIT_MS = 6000;
const WINDING_DOWN_WAIT_MS = 15_000;
const REPORT_MAX_CHARS = 8000;
const LOCALCLAUDE_EXCLUDE = '.localclaude/';

// ───────────────────────────── collaborator contracts ─────────────────────────────

/** The parts of SessionStore (sessions/store.ts) the engine needs. */
export interface ReinforceSessionStore {
  create(req: CreateSessionRequest, settings: GlobalSettings): Session;
  get(id: string): Session | undefined;
  save(session: Session, opts?: { touch?: boolean }): void;
  flush(id: string): Promise<void>;
  summary(session: Session): SessionSummary;
}

/** The parts of RunManager (runs.ts, SPEC-PHASE3 §1.2) the engine needs. */
export interface ReinforceRunManager {
  runAndWait(sessionId: string, input: RunInput, opts?: { maxAgentTurns?: number; permissionMode?: PermissionMode }): Promise<RunOutcome>;
  abort(sessionId: string): boolean;
  forceStop(sessionId: string): boolean;
  isRunning(sessionId: string): boolean;
  getState(sessionId: string): SessionRuntimeState;
}

export type ReinforceProcessControl = ReinforceProcesses & Pick<ProcessManager, 'stopAllForSession'>;

export interface ReinforceEngineDeps {
  store: ReinforceStore;
  sessions: ReinforceSessionStore;
  runs: ReinforceRunManager;
  getOllama(): OllamaClient;
  getSettings(): GlobalSettings;
  broadcast(event: ServerEvent): void;
  /** `<dataDir>` (global learnings file) */
  dataDir: string;
  git: Git;
  processes: ReinforceProcessControl;
  /** Used for browser checks when settings.enableBrowserTools is on */
  browser: ReinforceBrowser | null;
  vision: ReinforceVision | null;
  /** Returns a reason when a command must not run (tools/commandGuard.ts) */
  guardCommand?(command: string): Promise<string | null>;
  /**
   * Managed environment processes (SPEC-PHASE3.md §11.2): ensured at run start and before each evaluation, stopped at
   * the end of the run (pause keeps the keep-running ones). Omitted → no managed environment.
   */
  environment?: EnvironmentManager;
  /** Waits between environment ensure attempts when a process is not ready (default 2, 5, 15, 30, 60 s) */
  environmentRetryMs?: number[];
  /** §13.1.2 autopilot: back-off after a failed iteration (default 1, 3, 8, 15 min; the last repeats) */
  retryBackoffMs?: number[];
  /** §13.1.2: VRAM the fallback builder model must fit (training environment); null / omitted → 20 GB */
  gpuMemoryGb?(): Promise<number | null>;
  /** Minimum time between reinforce_updated events of one run (default 500 ms) */
  broadcastIntervalMs?: number;
  /** How long `stop` waits for the loop before force-stopping (default 8 s) */
  stopWaitMs?: number;
  /** How often the builder's runtime state is polled for pending approvals (default 1 s) */
  permissionPollMs?: number;
  /** Evaluation timing overrides (tests) */
  evaluation?: Partial<Pick<EvaluationEnv, 'commandTimeoutMs' | 'appReadyTimeoutMs' | 'settleMs'>>;
  /** §20: audits the builder's work after each evaluation (default: audit/auditWork) */
  audit?: (input: AuditInput) => Promise<IterationAudit>;
  /** §20: works out the testable requirements of the goal (default: audit/deriveRequirements) */
  deriveRequirements?: typeof deriveRequirements;
  now?(): number;
}

/** A failure that ends the run with status `failed` and this message as stop reason. */
export class RunFailure extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'RunFailure';
  }
}

export function runBranchName(runId: string): string {
  return `reinforce/${shortRunId(runId)}`;
}

/** Session id used for the baseline's app process / browser context (iterations use their child session id). */
export function evalSessionId(runId: string): string {
  return `rf_${runId}_eval`;
}

function round1(n: number): number {
  return Math.round(n * 10) / 10;
}

// ───────────────────────────── §20 audit helpers ─────────────────────────────

/** Audit findings copied into the score's issues (block first). */
export const AUDIT_ISSUES_MAX = 5;
const SEVERITY_RANK: Record<AuditFinding['severity'], number> = { block: 0, warn: 1, info: 2 };

/** "path/file.py:12 — message" */
export function describeFinding(f: AuditFinding): string {
  const where = f.file ? `${f.file}${f.line ? `:${f.line}` : ''} — ` : '';
  return `${where}${f.message}`;
}

/** The block / warn findings of an audit as score issues ("Audit: …"), block first, at most `max`. */
export function auditIssueLines(audit: IterationAudit, max = AUDIT_ISSUES_MAX): string[] {
  return audit.findings
    .map((f, i) => ({ f, i }))
    .filter(({ f }) => f.severity === 'block' || f.severity === 'warn')
    .sort((a, b) => SEVERITY_RANK[a.f.severity] - SEVERITY_RANK[b.f.severity] || a.i - b.i)
    .slice(0, max)
    .map(({ f }) => `Audit: ${oneLine(describeFinding(f), 400)}`);
}

/** Why a blocking audit blocked: its first block-level finding. */
export function blockReason(audit: IterationAudit): string {
  const f = audit.findings.find((x) => x.severity === 'block');
  return f ? oneLine(describeFinding(f), 400) : 'the audit found a proven problem';
}

/** Requirements the reviewer rated 'unmet' (null when the iteration has no audit or no reviewer ran). */
export function unmetRequirements(it: ReinforceIteration | null | undefined): string[] | null {
  const audit = it?.audit;
  if (!audit || !audit.reviewer) return null;
  return audit.requirements.filter((r) => r.status === 'unmet').map((r) => r.text);
}

/** Resolves true when `promise` settles within `ms`, false otherwise. */
function settlesWithin(promise: Promise<unknown>, ms: number): Promise<boolean> {
  return new Promise<boolean>((resolve) => {
    const timer = setTimeout(() => resolve(false), ms);
    timer.unref?.();
    promise.then(
      () => {
        clearTimeout(timer);
        resolve(true);
      },
      () => {
        clearTimeout(timer);
        resolve(true);
      },
    );
  });
}

/** The builder's last non-empty assistant text since message index `from`. */
export function finalAssistantText(session: Session | undefined, from = 0): string {
  if (!session) return '';
  for (let i = session.messages.length - 1; i >= Math.max(0, from); i--) {
    const m = session.messages[i];
    if (m.role === 'assistant' && m.content.trim()) return truncateMiddle(m.content.trim(), REPORT_MAX_CHARS, 0.3);
  }
  return '';
}

/**
 * True when the builder session answered with nothing usable: it has assistant messages from index `from` on, and
 * none of them carries text or a tool call (SPEC-PHASE3.md §13.1.2 "repeated empty replies" — a model failure).
 */
export function builderRepliedNothing(session: Session | undefined, from = 0): boolean {
  if (!session) return false;
  let replies = 0;
  for (let i = Math.max(0, from); i < session.messages.length; i++) {
    const m = session.messages[i];
    if (m.role !== 'assistant') continue;
    replies++;
    if (m.content.trim() || (Array.isArray(m.toolCalls) && m.toolCalls.length)) return false;
  }
  return replies > 0;
}

// ───────────────────────────── throttled broadcasts ─────────────────────────────

/** Emits `reinforce_updated` at most once per interval per run (leading + trailing), always with the current run. */
export class RunBroadcaster {
  private readonly last = new Map<string, number>();
  private readonly timers = new Map<string, NodeJS.Timeout>();
  private closed = false;

  constructor(
    private readonly lookup: (runId: string) => ReinforceRun | undefined,
    private readonly send: (event: ServerEvent) => void,
    private readonly intervalMs: number = DEFAULT_BROADCAST_INTERVAL_MS,
  ) {}

  schedule(runId: string): void {
    if (this.closed || this.timers.has(runId)) return;
    const wait = this.intervalMs - (Date.now() - (this.last.get(runId) ?? 0));
    if (wait <= 0) {
      this.emit(runId);
      return;
    }
    const timer = setTimeout(() => {
      this.timers.delete(runId);
      this.emit(runId);
    }, wait);
    timer.unref?.();
    this.timers.set(runId, timer);
  }

  private emit(runId: string): void {
    const run = this.lookup(runId);
    if (!run) return;
    this.last.set(runId, Date.now());
    try {
      this.send({ type: 'reinforce_updated', run });
    } catch (err) {
      console.error('[localclaude] could not broadcast a reinforce update:', errorMessage(err));
    }
  }

  forget(runId: string): void {
    const timer = this.timers.get(runId);
    if (timer) clearTimeout(timer);
    this.timers.delete(runId);
    this.last.delete(runId);
  }

  /** Sends every pending trailing update now. */
  flush(): void {
    for (const [runId, timer] of [...this.timers]) {
      clearTimeout(timer);
      this.timers.delete(runId);
      this.emit(runId);
    }
  }

  close(): void {
    this.flush();
    this.closed = true;
  }
}

// ───────────────────────────── engine ─────────────────────────────

interface ActiveRun {
  id: string;
  entry: StoredRun;
  controller: AbortController;
  pauseRequested: boolean;
  stopRequested: boolean;
  shutdownRequested: boolean;
  /** Force-stopped/shut down: the loop's late writes are ignored */
  detached: boolean;
  childSessionId: string | null;
  appProcessId: string | null;
  segmentStart: number;
  activeMsAtStart: number;
  done: Promise<void>;
  // ── §13 autopilot (in memory; the persisted part is run.autopilotState) ──
  /** a failed iteration waits for its retry before the next one starts */
  retryPending: Failure | null;
  /** what the previous attempt did wrong — starts the next builder prompt */
  lastFailure: Failure | null;
  /** consecutive failures caused by the model itself */
  modelFailures: number;
  /** §14.2: the last environment rebuild that failed — the next builder prompt starts with it */
  buildFailure: string | null;
  /** §20: the best iteration whose "target reached, but requirements unmet" notice was already posted */
  unmetNoticeFor: number | null;
}

/** Why an attempt failed and the failing output tail (§13.1.2). */
interface Failure {
  reason: string;
  tail: string;
}

type StopDecision = { status: 'completed' | 'failed'; reason: string };

export class ReinforceEngine {
  readonly broadcaster: RunBroadcaster;
  private readonly active = new Map<string, ActiveRun>();
  private readonly windingDown = new Map<string, Promise<void>>();
  private readonly locks = new Map<string, Promise<unknown>>();

  constructor(private readonly deps: ReinforceEngineDeps) {
    this.broadcaster = new RunBroadcaster((id) => deps.store.get(id)?.run, (e) => deps.broadcast(e), deps.broadcastIntervalMs);
  }

  private now(): number {
    return this.deps.now ? this.deps.now() : Date.now();
  }

  isActive(runId: string): boolean {
    return this.active.has(runId);
  }

  activeRunIds(): string[] {
    return [...this.active.keys()];
  }

  /** Resolves once the run's loop has ended (immediately when it is not active). */
  async waitForIdle(runId: string, timeoutMs = 10_000): Promise<boolean> {
    const a = this.active.get(runId);
    const pending = [a?.done, this.windingDown.get(runId)].filter((p): p is Promise<void> => Boolean(p));
    if (!pending.length) return true;
    return settlesWithin(Promise.all(pending), timeoutMs);
  }

  private requireEntry(runId: string): StoredRun {
    const entry = this.deps.store.get(runId);
    if (!entry) throw new HttpError(404, 'Run not found.');
    return entry;
  }

  private withLock<T>(runId: string, fn: () => Promise<T>): Promise<T> {
    const previous = this.locks.get(runId) ?? Promise.resolve();
    const next = previous.catch(() => undefined).then(fn);
    this.locks.set(runId, next);
    void next
      .finally(() => {
        if (this.locks.get(runId) === next) this.locks.delete(runId);
      })
      .catch(() => undefined);
    return next;
  }

  /** Persists and (throttled) broadcasts a run that is not driven by an active loop. */
  publish(entry: StoredRun): void {
    if (!this.deps.store.isCurrent(entry)) return;
    entry.run.updatedAt = this.now();
    this.deps.store.save(entry);
    this.broadcaster.schedule(entry.run.id);
  }

  private syncActiveTime(a: ActiveRun): void {
    a.entry.engine.activeMs = a.activeMsAtStart + Math.max(0, this.now() - a.segmentStart);
  }

  private touch(a: ActiveRun): void {
    if (a.detached || !this.deps.store.isCurrent(a.entry)) return;
    this.syncActiveTime(a);
    a.entry.run.updatedAt = this.now();
    this.deps.store.save(a.entry);
    this.broadcaster.schedule(a.id);
  }

  private setDetail(a: ActiveRun, detail: string | null): void {
    const run = a.entry.run;
    const next = detail && a.pauseRequested && !a.stopRequested ? `${detail} — pausing after this phase` : detail;
    if (run.phaseDetail === next) return;
    run.phaseDetail = next;
    this.touch(a);
  }

  private setPhase(a: ActiveRun, phase: ReinforcePhase, detail: string | null): void {
    a.entry.run.phase = phase;
    a.entry.run.phaseDetail = null;
    this.setDetail(a, detail);
    this.touch(a);
  }

  private throwIfStopping(a: ActiveRun): void {
    if (a.stopRequested || a.shutdownRequested || a.detached) throw abortError();
  }

  private isStopError(a: ActiveRun, err: unknown): boolean {
    return a.stopRequested || a.shutdownRequested || a.detached || (isAbortLike(err) && a.controller.signal.aborted);
  }

  // ───────── child sessions ─────────

  /**
   * Creates a hidden child Code session for a run (Session.origin set, persisted, summary broadcast). With a fallback
   * builder model (§13.1.2, `run.autopilotState.fallbackBuilderModel`) the session uses that model.
   */
  createChildSession(run: ReinforceRun, opts: { title: string; iteration: number }): Session {
    const settings = this.deps.getSettings();
    const cfg = run.config;
    const session = this.deps.sessions.create(
      {
        mode: 'code',
        workspace: cfg.workspace,
        title: opts.title,
        settings: {
          model: run.autopilotState?.fallbackBuilderModel?.trim() || cfg.builderModel,
          effort: cfg.effort,
          contextWindow: cfg.contextWindow,
          permissionMode: cfg.yolo ? 'bypass' : 'acceptEdits',
          ...(cfg.libraryIds?.length ? { libraryIds: cfg.libraryIds } : {}),
        },
      },
      settings,
    );
    session.origin = { kind: 'reinforce', runId: run.id, iteration: opts.iteration };
    // §21.7: nothing a builder session runs can place orders — its tool processes get the order-guard environment
    setSessionEnv(session.id, builderGuardEnv({ ollamaUrl: settings.ollamaUrl, envUrl: runEnvironmentUrl(run) }));
    this.deps.sessions.save(session, { touch: false });
    void this.deps.sessions.flush(session.id).catch(() => undefined);
    try {
      this.deps.broadcast({ type: 'session_updated', summary: this.deps.sessions.summary(session) });
    } catch {
      /* ignore */
    }
    return session;
  }

  // ───────── lifecycle ─────────

  /**
   * Starts a draft run, or continues a paused/stopped/completed/failed one. Calling it while a pause is pending
   * cancels the pause. Throws HttpError 400 when the config can't start.
   */
  start(runId: string): Promise<ReinforceRun> {
    return this.withLock(runId, async () => {
      const current = this.active.get(runId);
      if (current) {
        if (current.pauseRequested && !current.stopRequested) {
          current.pauseRequested = false;
          const detail = current.entry.run.phaseDetail?.replace(/ — pausing after this phase$/, '') ?? null;
          current.entry.run.phaseDetail = detail;
          this.touch(current);
        }
        return current.entry.run;
      }
      const winding = this.windingDown.get(runId);
      if (winding) await settlesWithin(winding, WINDING_DOWN_WAIT_MS);
      const entry = this.requireEntry(runId);
      const run = entry.run;
      if (kindOf(run.config) !== 'goal') throw new HttpError(400, 'Live runs are started by the live engine.');
      const problem = startProblem(run.config);
      if (problem) throw new HttpError(400, problem);
      let isDir = false;
      try {
        isDir = fs.statSync(run.config.workspace).isDirectory();
      } catch {
        isDir = false;
      }
      if (!isDir) throw new HttpError(400, `The project folder no longer exists: ${run.config.workspace}`);

      const previous = run.status;
      let extension: { before: ReinforceConfig; after: ReinforceConfig } | null = null;
      if (previous === 'completed' || previous === 'stopped' || previous === 'failed') {
        // START AGAIN (SPEC-PHASE3 §10.1): continue from the best checkpoint with fresh patience and enough budget.
        extension = this.budgetForContinuing(entry);
        entry.engine.noImprovement = 0;
        entry.engine.differentApproach = 'none';
        const lastIteration = run.iterations[run.iterations.length - 1];
        entry.engine.continueAfter = lastIteration ? lastIteration.index : null;
        entry.engine.restartFromBest = Boolean(entry.engine.bestCommit && entry.engine.bestCommit !== entry.engine.headCommit);
      }
      entry.engine.consecutiveFailures = 0;
      // §13.1.2: a retry that was pending when the run paused is not waited for again — the next iteration starts now
      if (run.autopilotState?.nextRetryAt) run.autopilotState.nextRetryAt = null;
      run.status = 'running';
      run.stopReason = null;
      run.phase = 'setup';
      run.phaseDetail = previous === 'draft' ? 'Preparing the project folder' : 'Resuming';
      const a: ActiveRun = {
        id: runId,
        entry,
        controller: new AbortController(),
        pauseRequested: false,
        stopRequested: false,
        shutdownRequested: false,
        detached: false,
        childSessionId: null,
        appProcessId: null,
        segmentStart: this.now(),
        activeMsAtStart: entry.engine.activeMs,
        done: Promise.resolve(),
        retryPending: null,
        lastFailure: null,
        modelFailures: 0,
        buildFailure: null,
        unmetNoticeFor: null,
      };
      this.active.set(runId, a);
      this.touch(a);
      if (extension) {
        run.config = extension.after;
        appendEvent(run, 'config_changed', `${describeConfigChanges(extension.before, extension.after)} — extended so the run can continue.`, this.now());
        this.touch(a);
      }
      a.done = this.drive(a);
      return run;
    });
  }

  /** START AGAIN: an exhausted iteration / time budget grows by its own size again (409 at the hard limits). */
  private budgetForContinuing(entry: StoredRun): { before: ReinforceConfig; after: ReinforceConfig } | null {
    const { run, engine } = entry;
    const cfg = run.config;
    let next = cfg;
    const used = run.iterations.filter((it) => it.index >= 1).length;
    if (used >= cfg.maxIterations) {
      const max = Math.min(REINFORCE_LIMITS.maxIterations, used + cfg.maxIterations);
      if (max <= used) {
        throw new HttpError(409, `This run already used the maximum of ${REINFORCE_LIMITS.maxIterations} iterations. Start a new run to continue.`);
      }
      next = { ...next, maxIterations: max };
    }
    if (cfg.maxMinutes !== null && engine.activeMs >= cfg.maxMinutes * 60_000) {
      const usedMinutes = Math.ceil(engine.activeMs / 60_000);
      const max = Math.min(REINFORCE_LIMITS.maxMinutes, usedMinutes + cfg.maxMinutes);
      if (max <= usedMinutes) throw new HttpError(409, 'This run already used the maximum time budget. Start a new run to continue.');
      next = { ...next, maxMinutes: max };
    }
    return next === cfg ? null : { before: cfg, after: next };
  }

  /** Pause = finish the current phase, then pause. */
  pause(runId: string): ReinforceRun {
    const entry = this.requireEntry(runId);
    const a = this.active.get(runId);
    if (!a) {
      if (entry.run.status === 'paused') return entry.run;
      throw new HttpError(409, 'The run is not running.');
    }
    if (a.stopRequested || a.pauseRequested) return entry.run;
    a.pauseRequested = true;
    this.setDetail(a, entry.run.phaseDetail ?? 'Working');
    return entry.run;
  }

  /** Stop = abort the builder (RunManager watchdog) and stop started processes; waits for the loop (bounded). */
  async stop(runId: string): Promise<ReinforceRun> {
    const entry = this.requireEntry(runId);
    const a = this.active.get(runId);
    if (!a) return this.stopInactive(entry, STOPPED_BY_USER);
    if (!a.stopRequested) {
      a.stopRequested = true;
      a.entry.run.phaseDetail = 'Stopping…';
      this.touch(a);
      this.interrupt(a, false);
    }
    const settled = await settlesWithin(a.done, this.deps.stopWaitMs ?? DEFAULT_STOP_WAIT_MS);
    if (!settled && this.active.get(runId) === a) return this.forceStop(runId);
    return this.requireEntry(runId).run;
  }

  /** Force stop = RunManager.forceStop on the builder, detach the loop, mark stopped instantly. */
  forceStop(runId: string): ReinforceRun {
    const entry = this.requireEntry(runId);
    const a = this.active.get(runId);
    if (!a) return this.stopInactive(entry, FORCE_STOPPED_BY_USER);
    a.stopRequested = true;
    this.syncActiveTime(a);
    this.interrupt(a, true);
    void this.stopEnvironment(runId, true);
    const copy = this.detach(a);
    const now = this.now();
    interruptUnfinishedIteration(copy.run, INTERRUPTED_BY_STOP, now);
    copy.run.status = 'stopped';
    copy.run.phase = 'done';
    copy.run.phaseDetail = null;
    copy.run.stopReason = FORCE_STOPPED_BY_USER;
    copy.run.updatedAt = now;
    this.deps.store.put(copy);
    this.broadcaster.schedule(runId);
    void this.deps.store.flush(runId).catch(() => undefined);
    return copy.run;
  }

  /** Detaches an active loop and returns a copy of its stored run that replaces it in the store. */
  private detach(a: ActiveRun): StoredRun {
    const copy = structuredClone(a.entry);
    a.detached = true;
    if (this.active.get(a.id) === a) this.active.delete(a.id);
    const winding = a.done.catch(() => undefined);
    this.windingDown.set(a.id, winding);
    void winding.finally(() => {
      if (this.windingDown.get(a.id) === winding) this.windingDown.delete(a.id);
    });
    return copy;
  }

  private stopInactive(entry: StoredRun, reason: string): ReinforceRun {
    const run = entry.run;
    if (run.status === 'draft') throw new HttpError(409, 'The run has not started yet.');
    if (run.status !== 'paused' && run.status !== 'running') return run;
    interruptUnfinishedIteration(run, INTERRUPTED_BY_STOP, this.now());
    run.status = 'stopped';
    run.phase = 'done';
    run.phaseDetail = null;
    run.stopReason = reason;
    this.publish(entry);
    void this.stopEnvironment(run.id, true);
    return run;
  }

  private interrupt(a: ActiveRun, force: boolean): void {
    if (!a.controller.signal.aborted) a.controller.abort(abortError());
    const child = a.childSessionId;
    if (child) {
      try {
        if (force) this.deps.runs.forceStop(child);
        else this.deps.runs.abort(child);
      } catch (err) {
        console.error(`[localclaude] could not stop the builder of reinforce run ${a.id}:`, errorMessage(err));
      }
    }
    void this.stopRunProcesses(a);
  }

  private async stopRunProcesses(a: ActiveRun): Promise<void> {
    const sessionIds = new Set<string>([evalSessionId(a.id)]);
    if (a.childSessionId) sessionIds.add(a.childSessionId);
    const last = a.entry.run.iterations[a.entry.run.iterations.length - 1];
    if (last?.sessionId) sessionIds.add(last.sessionId);
    const tasks: Promise<unknown>[] = [...sessionIds].map((sid) => this.deps.processes.stopAllForSession(sid));
    if (a.appProcessId) tasks.push(this.deps.processes.stop(a.appProcessId));
    await Promise.allSettled(tasks);
  }

  private async stopSessionProcesses(sessionId: string): Promise<void> {
    try {
      await this.deps.processes.stopAllForSession(sessionId);
    } catch (err) {
      console.error(`[localclaude] could not stop processes of ${sessionId}:`, errorMessage(err));
    }
  }

  /** git reset --hard to the checkpoint of an iteration on the run branch (refused while running). */
  restore(runId: string, iteration: number): Promise<ReinforceRun> {
    return this.withLock(runId, async () => {
      const entry = this.requireEntry(runId);
      const { run, engine } = entry;
      if (kindOf(run.config) !== 'goal') throw new HttpError(400, 'Live runs switch versions with promote / rollback.');
      if (this.active.has(runId) || this.windingDown.has(runId) || run.status === 'running') {
        throw new HttpError(409, 'Pause or stop the run before restoring a version.');
      }
      const it = run.iterations.find((x) => x.index === iteration);
      if (!it) throw new HttpError(404, `Iteration #${iteration} does not exist.`);
      if (!it.commit) throw new HttpError(400, `Iteration #${iteration} has no saved version.`);
      const ws = run.config.workspace;
      const git = this.deps.git;
      const short = shortRunId(run.id);
      try {
        if (!(await git.topLevel(ws))) throw new HttpError(409, `The project folder is no longer a Git repository: ${ws}`);
        if (!(await git.commitExists(ws, it.commit))) {
          throw new HttpError(409, `The saved version of iteration #${iteration} no longer exists in the Git repository.`);
        }
        if (await git.isDirty(ws)) {
          const { sha } = await git.commitAll(ws, 'reinforce: snapshot before restore');
          await git.tag(ws, `reinforce/${short}/snapshot-${this.now()}`, sha);
        }
        const branch = run.branch ?? runBranchName(run.id);
        if ((await git.currentBranch(ws)) !== branch) await git.switchBranch(ws, branch);
        await git.resetHard(ws, it.commit);
      } catch (err) {
        if (err instanceof HttpError) throw err;
        throw new HttpError(500, `Could not restore iteration #${iteration}: ${errorMessage(err)}`);
      }
      run.branch = run.branch ?? runBranchName(run.id);
      engine.headCommit = it.commit;
      engine.headIteration = iteration;
      run.phaseDetail = `Restored the version of iteration #${iteration}.`;
      this.publish(entry);
      await this.deps.store.flush(runId);
      return run;
    });
  }

  /** Forgets engine state of a deleted run. */
  forget(runId: string): void {
    this.broadcaster.forget(runId);
  }

  /** Server shutdown: active runs become paused (their half-finished iteration is discarded on resume). */
  async shutdown(): Promise<void> {
    const list = [...this.active.values()];
    for (const a of list) {
      a.shutdownRequested = true;
      this.interrupt(a, false);
      void this.stopEnvironment(a.id, false);
    }
    if (list.length) await settlesWithin(Promise.allSettled(list.map((a) => a.done)), SHUTDOWN_WAIT_MS);
    for (const a of list) {
      if (this.active.get(a.id) !== a) continue;
      this.syncActiveTime(a);
      this.interrupt(a, true);
      const copy = this.detach(a);
      const now = this.now();
      interruptUnfinishedIteration(copy.run, INTERRUPTED_BY_SHUTDOWN, now);
      copy.run.status = 'paused';
      copy.run.phase = 'paused';
      copy.run.phaseDetail = PAUSED_BY_RESTART_DETAIL;
      copy.run.updatedAt = now;
      this.deps.store.put(copy);
    }
    this.broadcaster.close();
  }

  // ───────── the loop ─────────

  private async drive(a: ActiveRun): Promise<void> {
    try {
      for (;;) {
        try {
          await this.loop(a);
          return;
        } catch (err) {
          if (!this.canRetry(a, err)) {
            this.handleFailure(a, err);
            return;
          }
          // §13.1.2: the loop crashed (builder session, git, evaluation, model call …) — wait with back-off and go on
          const failure = this.noteLoopFailure(a, err);
          if (!(await this.waitForRetry(a, failure))) return;
        }
      }
    } finally {
      this.release(a);
      const status = this.deps.store.get(a.id)?.run.status;
      if (!this.active.has(a.id)) await this.stopEnvironment(a.id, status !== 'paused');
    }
  }

  /** Setup / resume preparation, then the iteration loop until a stop condition, a pause or an error. */
  private async loop(a: ActiveRun): Promise<void> {
    const run = a.entry.run;
    await this.prepare(a);
    await this.ensureEnvironment(a);
    for (;;) {
      this.throwIfStopping(a);
      if (a.pauseRequested) {
        this.pauseNow(a);
        return;
      }
      const last = run.iterations[run.iterations.length - 1];
      if (!last) {
        this.addIteration(a, 0);
        continue;
      }
      if (last.phase !== 'done') {
        if (last.index >= 1 && this.timeIsUp(a) && (last.phase === 'planning' || (last.phase === 'building' && !last.sessionId))) {
          run.iterations.pop();
          const taken = a.entry.engine.instructions;
          if (taken?.iteration === last.index) {
            // never built: the user's instructions wait for a later run again
            restoreInstructions(run, taken.items);
            a.entry.engine.instructions = null;
          }
          this.touch(a);
          continue;
        }
        await this.runPhase(a, last);
        continue;
      }
      const stop = this.stopCondition(a);
      if (stop) {
        await this.complete(a, stop);
        return;
      }
      if (a.retryPending) {
        // §13.1.2: a failed iteration → the next one starts after the back-off (the phase detail counts down)
        const failure = a.retryPending;
        a.retryPending = null;
        if (!(await this.waitForRetry(a, failure))) return;
        this.throwIfStopping(a);
      }
      this.addIteration(a, last.index + 1);
    }
  }

  // ───────── autopilot (SPEC-PHASE3.md §13) ─────────

  private autopilot(a: ActiveRun): boolean {
    return autopilotEnabled(a.entry.run.config);
  }

  /** An unexpected loop error is retried when autopilot is on and the run is not being stopped / shut down. */
  private canRetry(a: ActiveRun, err: unknown): boolean {
    return this.autopilot(a) && !a.detached && !a.stopRequested && !a.shutdownRequested && !this.isStopError(a, err);
  }

  /** Bookkeeping of a crashed loop: the unfinished iteration ends with the error, the run stays `running`. */
  private noteLoopFailure(a: ActiveRun, err: unknown): Failure {
    const run = a.entry.run;
    const now = this.now();
    const known = err instanceof RunFailure || err instanceof GitError || err instanceof ModelJsonError || err instanceof HttpError;
    const message = known ? (err as Error).message : `Unexpected error: ${errorMessage(err)}`;
    if (!(err instanceof RunFailure)) console.error(`[localclaude] reinforce run ${run.id}: ${message} (autopilot will retry)`);
    const last = run.iterations[run.iterations.length - 1];
    if (last && last.phase !== 'done') {
      last.phase = 'done';
      last.endedAt = now;
      last.error = last.error ? `${last.error}\n${message}` : message;
      if (last.index >= 1 && last.commit === null) last.kept = false;
    }
    appendEvent(run, 'error', message, now);
    this.touch(a);
    return { reason: message, tail: this.failureTail(a) };
  }

  /**
   * The builder's last reply of the current / last iteration (the failing output tail of the next prompt). A session
   * that answered with neither text nor tool calls yields the "repeated empty replies" note instead, so the failure
   * counts as a model failure (§13.1.2) and the fallback builder model kicks in after the second one.
   */
  private failureTail(a: ActiveRun): string {
    const run = a.entry.run;
    const last = run.iterations[run.iterations.length - 1];
    const sessionId = a.childSessionId ?? last?.sessionId ?? null;
    const session = sessionId ? this.deps.sessions.get(sessionId) : undefined;
    const tail = finalAssistantText(session) || last?.builderReport || '';
    if (!tail.trim() && builderRepliedNothing(session)) return `(${EMPTY_REPLIES_NOTE})`;
    return clipTail(tail);
  }

  /**
   * §13.1.2: records the failure (retry counter, next retry time / reason, `retry` thread event, fallback builder
   * model after repeated model failures) and waits with back-off. False when a pause / stop / shutdown interrupted
   * the wait (the caller pauses or ends the run).
   */
  private async waitForRetry(a: ActiveRun, failure: Failure): Promise<boolean> {
    const run = a.entry.run;
    const state = autopilotStateOf(run);
    const failures = (state.retries.iteration ?? 0) + 1;
    state.retries.iteration = failures;
    const delay = retryDelayMs(failures, this.deps.retryBackoffMs ?? RETRY_BACKOFF_MS);
    const now = this.now();
    state.nextRetryAt = now + delay;
    state.nextRetryReason = `The iteration failed: ${failure.reason}`;
    a.lastFailure = failure;
    let fallbackNote = '';
    if (classifyModelFailure(`${failure.reason}\n${failure.tail}`)) {
      a.modelFailures++;
      if (a.modelFailures >= MODEL_FAILURES_BEFORE_FALLBACK) fallbackNote = await this.switchBuilderModel(a);
    } else {
      a.modelFailures = 0;
    }
    this.setDetail(a, retryDetail('iteration', delay, failures + 1));
    appendEvent(
      run,
      'retry',
      `The iteration failed (attempt ${failures}): ${oneLine(failure.reason, 600)} — retrying in ${formatDelay(delay)} (attempt ${failures + 1}).${fallbackNote}`,
      now,
    );
    this.touch(a);
    const until = now + delay;
    while (this.now() < until && !a.pauseRequested && !a.stopRequested && !a.shutdownRequested && !a.detached) {
      await new Promise<void>((resolve) => {
        const timer = setTimeout(resolve, Math.min(250, Math.max(0, until - this.now())));
        timer.unref?.();
      });
    }
    if (a.detached) return false;
    if (a.stopRequested || a.shutdownRequested) {
      this.handleFailure(a, abortError());
      return false;
    }
    if (a.pauseRequested) {
      // the pending retry stays in autopilotState — resume re-arms it (the next iteration starts right away)
      this.pauseNow(a);
      return false;
    }
    state.nextRetryAt = null;
    this.touch(a);
    return true;
  }

  /** An iteration got a score: the retry counter, the pending retry and the model-failure streak are cleared. */
  private noteIterationSuccess(a: ActiveRun): void {
    const state = a.entry.run.autopilotState;
    a.lastFailure = null;
    a.retryPending = null;
    a.modelFailures = 0;
    if (!state) return;
    if (state.retries.iteration || state.nextRetryAt !== null || state.nextRetryReason !== null) {
      delete state.retries.iteration;
      state.nextRetryAt = null;
      state.nextRetryReason = null;
      this.touch(a);
    }
  }

  /** After repeated model-caused failures: the largest installed tool-capable local model that fits the GPU. */
  private async switchBuilderModel(a: ActiveRun): Promise<string> {
    const run = a.entry.run;
    const state = autopilotStateOf(run);
    const failed = [run.config.builderModel, ...(state.fallbackBuilderModel ? [state.fallbackBuilderModel] : [])];
    let gpuMemoryGb: number | null = null;
    try {
      gpuMemoryGb = (await this.deps.gpuMemoryGb?.()) ?? null;
    } catch {
      gpuMemoryGb = null;
    }
    let candidate: ReturnType<typeof selectFallbackModel> = null;
    try {
      candidate = selectFallbackModel(await this.deps.getOllama().listModels(), { exclude: failed, gpuMemoryGb, contextWindow: run.config.contextWindow });
    } catch (err) {
      console.error(`[localclaude] reinforce run ${run.id}: could not list models for a fallback builder: ${errorMessage(err)}`);
    }
    a.modelFailures = 0;
    const previous = state.fallbackBuilderModel ?? run.config.builderModel;
    if (candidate) state.fallbackBuilderModel = candidate.model.name;
    return fallbackSwitchNote(candidate, previous);
  }

  /** The "# Previous attempt failed" block for the next builder prompt (plus a §14.2 build failure), or ''. */
  private attemptPrefix(a: ActiveRun): string {
    const parts: string[] = [];
    if (a.buildFailure) {
      parts.push(
        `# Build failure (fix this first)\nThe last rebuild of an environment process failed, so it is still running the OLD code:\n${a.buildFailure.replace(/```/g, "'''").slice(0, 3000)}\nFix the build (or declare the right buildCommand in .localclaude/environment.json), then continue.`,
      );
    }
    if (this.autopilot(a)) {
      if (a.lastFailure) parts.push(previousAttemptBlock(a.lastFailure.reason, a.lastFailure.tail));
      else {
        const state = a.entry.run.autopilotState;
        if (state && (state.retries.iteration ?? 0) > 0 && state.nextRetryReason) parts.push(previousAttemptBlock(state.nextRetryReason, ''));
      }
    }
    return parts.filter(Boolean).join('\n\n');
  }

  /** §14.2: a build failure is a self-heal notice under autopilot (the run keeps going), else a plain error event. */
  private noteSelfHeal(a: ActiveRun, text: string): void {
    const run = a.entry.run;
    if (this.autopilot(a)) {
      const state = autopilotStateOf(run);
      state.lastSelfHealAt = this.now();
      state.lastSelfHealText = text;
      appendEvent(run, 'self_heal', text, this.now());
    } else {
      appendEvent(run, 'error', text, this.now());
    }
    this.touch(a);
  }

  // ───────── managed environment (SPEC-PHASE3.md §11.2) ─────────

  /**
   * Ensures the run's environment processes are ready. While one is not ready the detail explains why and the ensure
   * is retried with back-off. Returns false when a pause was requested meanwhile (the phase is repeated on resume);
   * throws when the run is stopping.
   */
  private async ensureEnvironment(a: ActiveRun): Promise<boolean> {
    const env = this.deps.environment;
    const run = a.entry.run;
    if (!env || !run.config.environment?.length) return true;
    env.setActive(a.id, true);
    const delays = this.deps.environmentRetryMs?.length ? this.deps.environmentRetryMs : [2000, 5000, 15_000, 30_000, 60_000];
    for (let attempt = 0; ; attempt++) {
      this.throwIfStopping(a);
      let problem: string;
      try {
        const notReady = (await env.ensure(a.entry.run)).filter((s) => s.status !== 'ready');
        if (!notReady.length) return true;
        problem = notReady
          .map((s) => {
            const name = a.entry.run.config.environment?.find((spec) => spec.id === s.id)?.name || s.id;
            const why = (s.error ?? '').split('\n')[0].trim();
            return `${name} is ${s.status}${why ? ` (${why})` : ''}`;
          })
          .join(' · ');
      } catch (err) {
        problem = errorMessage(err);
      }
      this.throwIfStopping(a);
      if (a.pauseRequested) return false;
      const delay = delays[Math.min(attempt, delays.length - 1)];
      this.setDetail(a, `Waiting for the environment — ${problem} (next try in ${Math.max(1, Math.round(delay / 1000))} s)`);
      const until = Date.now() + delay;
      while (Date.now() < until && !a.pauseRequested && !a.stopRequested && !a.shutdownRequested && !a.detached) {
        await new Promise<void>((resolve) => {
          const timer = setTimeout(resolve, Math.min(250, Math.max(0, until - Date.now())));
          timer.unref?.();
        });
      }
    }
  }

  /**
   * §14.2: merges `.localclaude/environment.json` (build steps the builder declared) into the config and rebuilds /
   * restarts every owned environment process whose code changed. Never throws; the manager reports `rebuilt` /
   * `build_failed` events, a failed build is noted in the thread and the process keeps running on the old code.
   */
  private async rebuildEnvironment(a: ActiveRun, reason: string): Promise<void> {
    const env = this.deps.environment;
    const run = a.entry.run;
    if (!env || a.detached) return;
    try {
      const merged = await mergeEnvironmentFile(run, this.deps.getSettings().shell);
      if (merged.changes.length) {
        appendEvent(run, 'config_changed', `Environment (from .localclaude/environment.json): ${merged.changes.join(' · ')}`, this.now());
        this.touch(a);
      }
      if (merged.problems.length) appendEvent(run, 'error', `.localclaude/environment.json: ${merged.problems.join(' · ')}`, this.now());
    } catch (err) {
      console.error(`[localclaude] reinforce run ${run.id}: environment.json merge failed: ${errorMessage(err)}`);
    }
    if (!run.config.environment?.length) return;
    try {
      const reports = await env.rebuildIfChanged(run, { reason, exclude: [LOCALCLAUDE_EXCLUDE] });
      const failed = reports.filter((r) => r.action === 'build_failed');
      if (failed.length) {
        const text = failed.map((r) => `${r.name}: ${r.error ?? 'the build failed'}`).join(' · ');
        this.noteSelfHeal(a, `The build of ${failed.map((r) => r.name).join(', ')} failed after the code changed (${text}) — the process keeps running on the old code; the next iteration is asked to fix the build.`);
        a.buildFailure = failed.map((r) => `${r.name}: ${r.error ?? 'the build failed'}${r.outputTail ? `\n${r.outputTail}` : ''}`).join('\n\n');
      } else if (reports.some((r) => r.action === 'rebuilt' || r.action === 'restarted')) {
        a.buildFailure = null;
      }
    } catch (err) {
      if (!this.isStopError(a, err)) console.error(`[localclaude] reinforce run ${run.id}: rebuild check failed: ${errorMessage(err)}`);
    }
  }

  /** Paused runs keep the processes with keepRunningWhenPaused; finished runs stop every owned process. */
  private async stopEnvironment(runId: string, final: boolean): Promise<void> {
    const env = this.deps.environment;
    if (!env) return;
    try {
      env.setActive(runId, false);
      await env.stop(runId, final ? { includeKeepRunning: true } : {});
    } catch (err) {
      console.error(`[localclaude] could not stop the environment of reinforce run ${runId}:`, errorMessage(err));
    }
  }

  /** The builder changed the project (uncommitted changes or new commits since the last checkpoint). */
  private async workspaceChanged(workspace: string, headCommit: string | null): Promise<boolean> {
    const git = this.deps.git;
    try {
      if (await git.isDirty(workspace)) return true;
      return headCommit !== null && (await git.headSha(workspace)) !== headCommit;
    } catch {
      return true; // unknown → don't nudge
    }
  }

  private release(a: ActiveRun): void {
    if (this.active.get(a.id) === a) this.active.delete(a.id);
    if (a.detached) return;
    this.touch(a);
    void this.deps.store.flush(a.id).catch(() => undefined);
  }

  private pauseNow(a: ActiveRun): void {
    const run = a.entry.run;
    run.status = 'paused';
    run.phase = 'paused';
    run.phaseDetail = 'Paused by you.';
    this.touch(a);
  }

  private handleFailure(a: ActiveRun, err: unknown): void {
    if (a.detached) return;
    const run = a.entry.run;
    const now = this.now();
    if (a.shutdownRequested) {
      interruptUnfinishedIteration(run, INTERRUPTED_BY_SHUTDOWN, now);
      run.status = 'paused';
      run.phase = 'paused';
      run.phaseDetail = PAUSED_BY_RESTART_DETAIL;
      this.touch(a);
      return;
    }
    if (a.stopRequested) {
      interruptUnfinishedIteration(run, INTERRUPTED_BY_STOP, now);
      run.status = 'stopped';
      run.phase = 'done';
      run.phaseDetail = null;
      run.stopReason = STOPPED_BY_USER;
      this.touch(a);
      return;
    }
    const known = err instanceof RunFailure || err instanceof GitError || err instanceof ModelJsonError || err instanceof HttpError;
    const message = known ? (err as Error).message : `Unexpected error: ${errorMessage(err)}`;
    if (!(err instanceof RunFailure)) console.error(`[localclaude] reinforce run ${run.id} failed:`, err);
    const last = run.iterations[run.iterations.length - 1];
    if (last && last.phase !== 'done') {
      last.phase = 'done';
      last.endedAt = now;
      last.error = last.error ? `${last.error}\n${message}` : message;
      if (last.index >= 1 && last.commit === null) last.kept = false;
    }
    run.status = 'failed';
    run.phase = 'done';
    run.phaseDetail = null;
    run.stopReason = message;
    this.touch(a);
  }

  private noteFailure(a: ActiveRun, message: string): void {
    const engine = a.entry.engine;
    engine.consecutiveFailures++;
    this.touch(a);
    if (this.autopilot(a)) {
      // §13.1.2: never fail the run — the next iteration waits for the back-off instead
      a.retryPending = { reason: message, tail: this.failureTail(a) };
      return;
    }
    if (engine.consecutiveFailures >= MAX_CONSECUTIVE_FAILURES) {
      throw new RunFailure(`Stopped after ${engine.consecutiveFailures} failed iterations in a row. Last error: ${message}`);
    }
  }

  private timeIsUp(a: ActiveRun): boolean {
    const minutes = a.entry.run.config.maxMinutes;
    if (minutes === null) return false;
    this.syncActiveTime(a);
    return a.entry.engine.activeMs >= minutes * 60_000;
  }

  private stopCondition(a: ActiveRun): StopDecision | null {
    const { run, engine } = a.entry;
    const cfg = run.config;
    const bestText = run.bestScore === null ? 'no score yet' : `best score ${run.bestScore}`;
    const best = run.bestIteration === null ? null : run.iterations.find((it) => it.index === run.bestIteration) ?? null;
    // After START AGAIN the target only ends the run once a new iteration has been done.
    const lastIndex = run.iterations[run.iterations.length - 1]?.index ?? -1;
    const mayFinish = engine.continueAfter === null || lastIndex > engine.continueAfter;
    if (mayFinish && run.bestScore !== null && run.bestScore >= cfg.targetScore && commandChecksPass(best?.score ?? null, cfg.checks)) {
      // §20: the target also needs every requirement the reviewer checked to be met in the best version
      const unmet = unmetRequirements(best) ?? [];
      if (!unmet.length) {
        const commands = cfg.checks.some((c) => c.kind === 'command') ? ' and every command check passes' : '';
        const requirements = best?.audit?.reviewer && best.audit.requirements.length ? ' and no requirement is unmet' : '';
        return { status: 'completed', reason: `Target reached: best score ${run.bestScore} ≥ ${cfg.targetScore}${commands}${requirements}.` };
      }
      if (best && a.unmetNoticeFor !== best.index) {
        a.unmetNoticeFor = best.index;
        appendEvent(
          run,
          'phase',
          `The score target is reached, but ${unmet.length} requirement${unmet.length === 1 ? ' is' : 's are'} still unmet — continuing: ${unmet.map((t) => oneLine(t, 200)).join('; ')}`,
          this.now(),
        );
        this.touch(a);
      }
    }
    const iterations = run.iterations.filter((it) => it.index >= 1).length;
    if (iterations >= cfg.maxIterations) {
      return { status: 'completed', reason: `Reached the limit of ${cfg.maxIterations} iteration${cfg.maxIterations === 1 ? '' : 's'} (${bestText}).` };
    }
    if (this.timeIsUp(a)) {
      return { status: 'completed', reason: `Used the time budget of ${cfg.maxMinutes} minute${cfg.maxMinutes === 1 ? '' : 's'} (${bestText}).` };
    }
    if (engine.noImprovement >= cfg.patience) {
      if (engine.differentApproach === 'used') {
        return {
          status: 'completed',
          reason: `No improvement in the last ${engine.noImprovement} iterations, also after trying a different approach (${bestText}).`,
        };
      }
      if (engine.differentApproach === 'none') {
        engine.differentApproach = 'pending';
        this.touch(a);
      }
    }
    return null;
  }

  private async complete(a: ActiveRun, decision: StopDecision): Promise<void> {
    const { run, engine } = a.entry;
    let reason = decision.reason;
    if (decision.status === 'completed' && run.config.keepBest && engine.bestCommit && run.bestIteration !== null && engine.headCommit !== engine.bestCommit) {
      const ws = run.config.workspace;
      const git = this.deps.git;
      try {
        this.throwIfStopping(a);
        if (await git.isDirty(ws)) {
          const { sha } = await git.commitAll(ws, 'reinforce: snapshot before checking out the best version');
          await git.tag(ws, `reinforce/${shortRunId(run.id)}/snapshot-${this.now()}`, sha);
        }
        await git.resetHard(ws, engine.bestCommit);
        engine.headCommit = engine.bestCommit;
        engine.headIteration = run.bestIteration;
        reason += ` The best version (iteration #${run.bestIteration}) is checked out.`;
      } catch (err) {
        if (this.isStopError(a, err)) throw err;
        reason += ` (Could not check out the best version: ${errorMessage(err)})`;
      }
    }
    engine.continueAfter = null;
    run.status = decision.status;
    run.phase = 'done';
    run.phaseDetail = null;
    run.stopReason = reason;
    this.touch(a);
  }

  private addIteration(a: ActiveRun, index: number): void {
    const it: ReinforceIteration = {
      index,
      startedAt: this.now(),
      endedAt: null,
      phase: index === 0 ? 'baseline' : 'planning',
      plan: '',
      sessionId: null,
      builderReport: '',
      score: null,
      delta: null,
      kept: null,
      commit: null,
      learnings: [],
      screenshots: [],
      error: null,
    };
    const { run, engine } = a.entry;
    const taken = engine.instructions;
    if (taken && taken.iteration !== index) {
      // The iteration that took these instructions lost its work (interrupted, or failed before a checkpoint) → hand them on.
      const previous = run.iterations.find((x) => x.index === taken.iteration);
      if (previous && (isInterruptedIteration(previous) || (previous.error !== null && previous.commit === null))) {
        restoreInstructions(run, taken.items);
      }
      engine.instructions = null;
    }
    run.iterations.push(it);
    this.touch(a);
  }

  private runPhase(a: ActiveRun, it: ReinforceIteration): Promise<void> {
    if (it.index === 0) return this.runBaseline(a, it);
    switch (it.phase) {
      case 'planning':
        return this.runPlanning(a, it);
      case 'building':
        return this.runBuilding(a, it);
      case 'evaluating':
        return this.runEvaluating(a, it);
      case 'learning':
        return this.runLearning(a, it);
      default:
        it.phase = it.plan.trim() ? 'building' : 'planning';
        this.touch(a);
        return Promise.resolve();
    }
  }

  private assertSafeRepo(top: string, workspace: string): void {
    try {
      assertSafeWorkspace(top);
    } catch {
      throw new RunFailure(
        `The project folder ${workspace} is inside a Git repository rooted at ${top}, which is too broad for automatic checkpoints. Choose a folder with its own repository.`,
      );
    }
  }

  /** Setup (fresh run) or resume preparation (branch, discarding an interrupted iteration's leftovers). */
  private async prepare(a: ActiveRun): Promise<void> {
    const { run, engine } = a.entry;
    const ws = run.config.workspace;
    const git = this.deps.git;
    const short = shortRunId(run.id);
    this.setPhase(a, 'setup', engine.baseCommit ? 'Resuming' : 'Preparing Git checkpoints');
    let isDir = false;
    try {
      isDir = fs.statSync(ws).isDirectory();
    } catch {
      isDir = false;
    }
    if (!isDir) throw new RunFailure(`The project folder no longer exists: ${ws}`);
    const branch = run.branch ?? runBranchName(run.id);
    const top = await git.topLevel(ws);
    if (top) this.assertSafeRepo(top, ws);

    if (!engine.baseCommit) {
      if (!top) {
        await git.init(ws);
        await git.ensureGitignore(ws);
      }
      await git.ensureIdentity(ws);
      await git.ensureExcluded(ws, LOCALCLAUDE_EXCLUDE);
      if (!(await git.hasCommits(ws))) {
        await git.ensureGitignore(ws);
        await git.commitAll(ws, 'reinforce: baseline', { allowEmpty: true });
      } else if (await git.isDirty(ws)) {
        await git.commitAll(ws, 'reinforce: snapshot before run');
      }
      if ((await git.currentBranch(ws)) !== branch) await git.switchBranch(ws, branch);
      const sha = await git.headSha(ws);
      run.branch = branch;
      engine.baseCommit = sha;
      engine.headCommit = sha;
      engine.headIteration = null;
      engine.bestCommit = null;
      this.touch(a);
      await this.deps.store.flush(run.id);
      return;
    }

    if (!top) {
      throw new RunFailure(`The project folder is no longer a Git repository, so the run's checkpoints are gone: ${ws}. Start a new run.`);
    }
    await git.ensureIdentity(ws);
    await git.ensureExcluded(ws, LOCALCLAUDE_EXCLUDE);
    if ((await git.currentBranch(ws)) !== branch) {
      if (await git.isDirty(ws)) {
        const { sha } = await git.commitAll(ws, `reinforce: snapshot before resuming run ${short}`);
        await git.tag(ws, `reinforce/${short}/snapshot-${this.now()}`, sha);
      }
      const { created } = await git.switchBranch(ws, branch);
      if (created && engine.headCommit && (await git.commitExists(ws, engine.headCommit))) await git.resetHard(ws, engine.headCommit);
    }
    run.branch = branch;
    if (engine.headCommit && !(await git.commitExists(ws, engine.headCommit))) engine.headCommit = await git.headSha(ws);

    const last = run.iterations[run.iterations.length - 1];
    if (last && last.phase === 'done') {
      const unfinished = last.index >= 1 && last.commit === null && last.kept === false;
      if (await git.isDirty(ws)) {
        if (unfinished) {
          // Keep the half-finished work reachable (tag), then continue from the last checkpoint.
          const { sha } = await git.commitAll(ws, `reinforce: #${last.index} interrupted`);
          await git.tag(ws, `reinforce/${short}/iter-${last.index}`, sha);
          last.commit = sha;
          if (engine.headCommit) await git.resetHard(ws, engine.headCommit);
        } else {
          await git.commitAll(ws, 'reinforce: changes made while the run was not running');
        }
      }
      engine.headCommit = await git.headSha(ws);
    }
    if (engine.restartFromBest) {
      // START AGAIN continues from the best checkpoint; what is checked out now stays reachable through a tag.
      const best = engine.bestCommit;
      if (best && engine.headCommit !== best && (await git.commitExists(ws, best))) {
        const tagName = `reinforce/${short}/snapshot-${this.now()}`;
        if (await git.isDirty(ws)) {
          const { sha } = await git.commitAll(ws, `reinforce: snapshot before continuing run ${short}`);
          await git.tag(ws, tagName, sha);
        } else {
          await git.tag(ws, tagName, await git.headSha(ws));
        }
        await git.resetHard(ws, best);
        engine.headCommit = best;
        engine.headIteration = run.bestIteration;
      }
      engine.restartFromBest = false;
    }
    this.touch(a);
    await this.deps.store.flush(run.id);
  }

  private currentIteration(a: ActiveRun): ReinforceIteration | null {
    const { run, engine } = a.entry;
    const head = run.iterations.find((x) => x.index === engine.headIteration && x.phase === 'done');
    if (head?.score) return head;
    return run.iterations.find((x) => x.index === run.bestIteration) ?? head ?? run.iterations.find((x) => x.index === 0) ?? null;
  }

  private async collectLessons(run: ReinforceRun): Promise<string[]> {
    const project = await readLessons(projectLearningsFile(run.config.workspace));
    return mergeLessons(project, run.learnings, RUN_LESSONS_MAX + 40).lessons;
  }

  private evaluate(a: ActiveRun, sessionId: string): Promise<EvaluationResult> {
    const { run, engine } = a.entry;
    const settings = this.deps.getSettings();
    const ollama = this.deps.getOllama();
    const signal = a.controller.signal;
    const guard = this.deps.guardCommand;
    const env: EvaluationEnv = {
      config: run.config,
      settings,
      ollama,
      judgeModel: judgeModelOf(run.config),
      git: this.deps.git,
      baseCommit: engine.baseCommit,
      processes: this.deps.processes,
      browser: settings.enableBrowserTools ? this.deps.browser : null,
      vision: this.deps.vision,
      sessionId,
      signal,
      visionContext: () => ({ ollama, settings, signal }),
      ...(guard ? { guardCommand: (command: string) => guard(command) } : {}),
      onProgress: (detail) => this.setDetail(a, detail),
      onAppProcess: (id) => {
        a.appProcessId = id;
      },
      ...this.deps.evaluation,
    };
    return evaluateWorkspace(env);
  }

  private async runBaseline(a: ActiveRun, it: ReinforceIteration): Promise<void> {
    const { run, engine } = a.entry;
    it.phase = 'baseline';
    this.setPhase(a, 'baseline', 'Scoring the starting point');
    if (!(await this.ensureEnvironment(a))) return;
    await this.rebuildEnvironment(a, 'before scoring the starting point');
    this.throwIfStopping(a);
    const sid = evalSessionId(run.id);
    await this.stopSessionProcesses(sid);
    let result: EvaluationResult | null = null;
    let failure: string | null = null;
    try {
      result = await this.evaluate(a, sid);
    } catch (err) {
      if (this.isStopError(a, err)) throw err;
      failure = `Evaluation failed: ${errorMessage(err)}`;
      appendEvent(run, 'error', `Scoring the starting point failed: ${errorMessage(err)}`, this.now());
    }
    this.throwIfStopping(a);
    it.commit = engine.baseCommit;
    it.kept = true;
    engine.headCommit = engine.headCommit ?? engine.baseCommit;
    engine.headIteration = 0;
    if (result) {
      it.score = result.score;
      it.screenshots = result.screenshots;
      run.bestIteration = 0;
      run.bestScore = result.score.total;
      engine.bestCommit = engine.baseCommit;
      engine.consecutiveFailures = 0;
      this.noteIterationSuccess(a);
    } else {
      it.error = failure;
    }
    it.phase = 'done';
    it.endedAt = this.now();
    this.touch(a);
    if (failure) this.noteFailure(a, failure);
  }

  /**
   * §20: works out the testable requirements of the goal before the first planning, and again whenever the goal or
   * the success criteria changed (`requirementsBasis`). Never fails the run: on an error the requirements stay unset
   * (stale ones of an older goal are dropped) and the next planning tries again.
   */
  private async ensureRequirements(a: ActiveRun): Promise<void> {
    const run = a.entry.run;
    const cfg = run.config;
    const basis = requirementsBasis(cfg.goal, cfg.successCriteria);
    const previous = run.requirements ?? null;
    if (previous && previous.basis === basis) return;
    this.setDetail(a, 'Working out the requirements of the goal');
    const derive = this.deps.deriveRequirements ?? deriveRequirements;
    let derived: RunRequirements | null = null;
    try {
      derived = await derive({
        goal: cfg.goal,
        successCriteria: cfg.successCriteria,
        ollama: this.deps.getOllama(),
        model: judgeModelOf(cfg),
        keepAlive: this.deps.getSettings().keepAlive,
        signal: a.controller.signal,
        now: () => this.now(),
      });
    } catch (err) {
      if (this.isStopError(a, err)) throw err;
      console.warn(`[localclaude] reinforce run ${run.id}: could not work out the requirements (${errorMessage(err)}).`);
    }
    this.throwIfStopping(a);
    const items = (derived?.items ?? []).filter((r) => r && typeof r.text === 'string' && r.text.trim()).slice(0, 20);
    if (!derived) {
      if (previous) {
        run.requirements = null;
        this.touch(a);
      }
      return;
    }
    run.requirements = { basis, items, at: derived.at ?? this.now(), model: derived.model ?? null };
    if (items.length) {
      const list = items.map((r, i) => `(${i + 1}) ${oneLine(r.text, 240)}`).join(' ');
      const count = `${items.length} requirement${items.length === 1 ? '' : 's'}`;
      appendEvent(run, 'phase', previous ? `The goal changed — worked out ${count} again: ${list}` : `Worked out ${count} from the goal: ${list}`, this.now());
    }
    this.touch(a);
  }

  private async runPlanning(a: ActiveRun, it: ReinforceIteration): Promise<void> {
    const { run, engine } = a.entry;
    const cfg = run.config;
    this.setPhase(a, 'planning', `Planning iteration #${it.index}`);
    await this.ensureRequirements(a);
    this.setDetail(a, `Planning iteration #${it.index}`);
    const current = this.currentIteration(a);
    const lessons = await this.collectLessons(run);
    const settings = this.deps.getSettings();
    const requested = (run.pendingInstructions ?? []).map((p) => ({ ...p }));
    const prompt = buildPlanningPrompt({
      run,
      iterationIndex: it.index,
      current,
      lessons,
      differentApproach: engine.differentApproach === 'pending',
      instructions: requested.map((p) => p.text),
    });
    let usedFallback = false;
    try {
      const plan = await callModelJson({
        ollama: this.deps.getOllama(),
        model: judgeModelOf(cfg),
        system: prompt.system,
        user: prompt.user,
        schema: PLAN_SCHEMA as unknown as Record<string, unknown>,
        keepAlive: settings.keepAlive,
        numCtx: Math.max(16384, cfg.contextWindow),
        signal: a.controller.signal,
        validate: (value) => {
          const o = asObject(value);
          const text = asText(o.plan, 12_000);
          if (!text) throw new Error('"plan" must describe the steps for this iteration');
          return { plan: text, focus: asText(o.focus, 2000), avoid: asText(o.avoid, 2000) };
        },
      });
      it.plan = composePlanText(plan.plan, plan.focus, plan.avoid);
    } catch (err) {
      if (this.isStopError(a, err)) throw err;
      console.warn(`[localclaude] reinforce run ${run.id}: planning failed (${errorMessage(err)}); using the default plan.`);
      it.plan = fallbackPlan(current);
      usedFallback = true;
      appendEvent(run, 'error', `Planning iteration #${it.index} failed (${errorMessage(err)}) — using the default plan.`, this.now());
    }
    this.throwIfStopping(a);
    // The user's instructions now belong to this iteration (its builder prompt repeats them).
    const taken = this.takeInstructions(a, it, requested.map((p) => p.id));
    if (usedFallback && taken.length) {
      it.plan = `${it.plan}\n\nThe user asked:\n${taken.map((t) => `- ${t.text}`).join('\n')}`;
    }
    it.phase = 'building';
    this.touch(a);
  }

  /** Marks pending instructions (all when `ids` is null) applied in this iteration and keeps them for its builder prompt. */
  private takeInstructions(a: ActiveRun, it: ReinforceIteration, ids: readonly string[] | null): PendingInstruction[] {
    const { run, engine } = a.entry;
    const now = this.now();
    const taken = consumeInstructions(run, ids, `Iteration ${it.index}`, now);
    if (!taken.length) return [];
    const prior = engine.instructions?.iteration === it.index ? engine.instructions.items : [];
    engine.instructions = { iteration: it.index, items: [...prior, ...taken] };
    recordAppliedInstructions(run, taken, `Iteration ${it.index}`, null, now); // §12.3 (goal runs count no trades)
    return taken;
  }

  private pollChild(a: ActiveRun, sessionId: string): void {
    if (a.detached || a.entry.run.phase !== 'building') return;
    let state: SessionRuntimeState;
    try {
      state = this.deps.runs.getState(sessionId);
    } catch {
      return;
    }
    const detail = state.pendingPermission
      ? WAITING_FOR_APPROVAL
      : state.pendingQuestion
        ? 'Waiting for an answer'
        : state.statusDetail
          ? `Building — ${oneLine(state.statusDetail, 100)}`
          : 'Building';
    this.setDetail(a, detail);
  }

  private async runBuilding(a: ActiveRun, it: ReinforceIteration): Promise<void> {
    const { run, engine } = a.entry;
    const cfg = run.config;
    const settings = this.deps.getSettings();
    this.setPhase(a, 'building', 'Starting the builder');
    let session = it.sessionId ? this.deps.sessions.get(it.sessionId) : undefined;
    if (!session) {
      try {
        session = this.createChildSession(run, { title: `Reinforce · ${run.title} · #${it.index}`, iteration: it.index });
      } catch (err) {
        throw new RunFailure(`Could not create the builder session: ${errorMessage(err)}`);
      }
      it.sessionId = session.id;
      this.touch(a);
      await this.deps.store.flush(run.id);
    }
    const sessionId = session.id;
    const differentApproach = engine.differentApproach === 'pending';
    this.takeInstructions(a, it, null); // messages that arrived after planning also go to this builder
    const instructions = engine.instructions?.iteration === it.index ? engine.instructions.items.map((i) => i.text) : [];
    const body = buildBuilderPrompt({ run, iteration: it, current: this.currentIteration(a), settings, differentApproach, instructions });
    const prefix = this.attemptPrefix(a);
    const prompt = prefix ? `${prefix.trim()}\n\n${body}` : body;
    const permissionMode: PermissionMode = cfg.yolo ? 'bypass' : 'acceptEdits';
    const messagesBefore = session.messages.length;
    this.setDetail(a, 'Building');
    const runChild = async (text: string): Promise<RunOutcome> => {
      a.childSessionId = sessionId;
      const poll = setInterval(() => this.pollChild(a, sessionId), this.deps.permissionPollMs ?? DEFAULT_PERMISSION_POLL_MS);
      poll.unref?.();
      try {
        return await this.deps.runs.runAndWait(sessionId, { text }, { maxAgentTurns: cfg.stepsPerIteration, permissionMode });
      } catch (err) {
        return { reason: 'error', error: errorMessage(err) };
      } finally {
        clearInterval(poll);
        a.childSessionId = null;
      }
    };
    let outcome = await runChild(prompt);
    this.throwIfStopping(a);
    if ((outcome.reason === 'completed' || outcome.reason === 'max_turns') && !(await this.workspaceChanged(cfg.workspace, engine.headCommit))) {
      // §11.3: the builder ended without changing the project (e.g. it only announced the work) → one reminder
      this.setDetail(a, 'The builder has not changed anything yet — reminding it to make the planned changes');
      outcome = await runChild(buildNoChangesNudge(cfg));
      this.throwIfStopping(a);
    }
    await this.stopSessionProcesses(sessionId);
    // §20.4: what the builder made may now run differently (a new folder got its first entry point) — the next prompt
    // and the RUN button show the fresh plan
    try {
      run.runPlan = await detectProject(cfg.workspace);
    } catch {
      /* keep the previous plan */
    }

    let report = finalAssistantText(this.deps.sessions.get(sessionId) ?? session, messagesBefore);
    if (outcome.reason === 'max_turns') {
      report = report
        ? `${report}\n\n(The builder used all ${cfg.stepsPerIteration} steps.)`
        : `The builder used all ${cfg.stepsPerIteration} steps without writing a final report.`;
    }
    it.builderReport = report;
    if (outcome.reason === 'aborted') it.error = 'The builder was stopped before it finished.';
    if (outcome.reason === 'error') {
      const message = `The builder stopped with an error: ${outcome.error ?? 'unknown error'}`;
      it.error = message;
      appendEvent(run, 'error', `Iteration #${it.index}: ${message}`, this.now());
      const changed = await this.deps.git.isDirty(cfg.workspace).catch(() => false);
      if (!changed) {
        it.phase = 'done';
        it.kept = false;
        it.endedAt = this.now();
        // §13.1.5: under autopilot a failed (unscored) iteration is retried, not counted as "no improvement"
        if (!this.autopilot(a)) {
          engine.noImprovement++;
          if (differentApproach) engine.differentApproach = 'used';
        }
        this.touch(a);
        this.noteFailure(a, message);
        return;
      }
    }
    it.phase = 'evaluating';
    this.touch(a);
  }

  private async runEvaluating(a: ActiveRun, it: ReinforceIteration): Promise<void> {
    const { run } = a.entry;
    this.setPhase(a, 'evaluating', `Evaluating iteration #${it.index}`);
    if (!(await this.ensureEnvironment(a))) return;
    // §14.2: the builder's changes to environment code are built / restarted before they are scored
    await this.rebuildEnvironment(a, `after the builder session of iteration #${it.index}`);
    this.throwIfStopping(a);
    const sid = it.sessionId ?? evalSessionId(run.id);
    try {
      const result = await this.evaluate(a, sid);
      it.score = result.score;
      it.screenshots = result.screenshots;
    } catch (err) {
      if (this.isStopError(a, err)) throw err;
      const message = `Evaluation failed: ${errorMessage(err)}`;
      appendEvent(run, 'error', `Iteration #${it.index}: ${message}`, this.now());
      it.score = null;
      it.error = it.error ? `${it.error}\n${message}` : message;
    }
    this.throwIfStopping(a);
    await this.auditIteration(a, it);
    this.throwIfStopping(a);
    it.phase = 'learning';
    this.touch(a);
  }

  /**
   * §20: the engine checks the builder's work itself (files changed since the commit the iteration started from —
   * `engine.headCommit` is only moved in the learning phase, so it still is that commit here). The penalty lowers the
   * total, block / warn findings become score issues. An audit failure (not a stop) is noted and never fails the
   * iteration — it is then scored without an audit.
   */
  private async auditIteration(a: ActiveRun, it: ReinforceIteration): Promise<void> {
    const { run, engine } = a.entry;
    const cfg = run.config;
    this.setDetail(a, "Auditing the builder's work");
    const audit = this.deps.audit ?? auditWork;
    let result: IterationAudit;
    try {
      result = await audit({
        workspace: cfg.workspace,
        git: this.deps.git,
        fromCommit: engine.headCommit,
        builderReport: it.builderReport,
        goal: cfg.goal,
        successCriteria: cfg.successCriteria,
        requirements: run.requirements?.items ?? [],
        checks: cfg.checks,
        results: it.score?.results ?? [],
        reviewer: { ollama: this.deps.getOllama(), model: judgeModelOf(cfg), keepAlive: this.deps.getSettings().keepAlive },
        signal: a.controller.signal,
        mode: 'goal',
        now: () => this.now(),
      });
    } catch (err) {
      if (this.isStopError(a, err)) throw err;
      console.warn(`[localclaude] reinforce run ${run.id}: the audit of iteration #${it.index} failed (${errorMessage(err)}).`);
      it.audit = null;
      appendEvent(run, 'error', `Iteration #${it.index}: the audit of the builder's work failed (${oneLine(errorMessage(err), 300)}) — scored without it.`, this.now());
      this.touch(a);
      return;
    }
    this.throwIfStopping(a);
    const penalty = Number.isFinite(result.penalty) ? Math.max(0, result.penalty) : 0;
    it.audit = { ...result, penalty, scoreBefore: it.score?.total ?? null };
    if (it.score) {
      it.score.total = round1(Math.max(0, it.score.total - penalty));
      const lines = auditIssueLines(result);
      if (lines.length) it.score.issues = [...lines, ...it.score.issues.filter((i) => !i.startsWith('Audit: '))];
    }
    this.touch(a);
  }

  private async runLearning(a: ActiveRun, it: ReinforceIteration): Promise<void> {
    const { run, engine } = a.entry;
    const cfg = run.config;
    const ws = cfg.workspace;
    const git = this.deps.git;
    const short = shortRunId(run.id);
    this.setPhase(a, 'learning', 'Saving a checkpoint');
    const bestBefore = run.bestScore;
    const score = it.score;
    const differentApproach = engine.differentApproach === 'pending';
    let improved = false;
    let reverted = false;
    // §20: a proven problem (block-level audit finding) is never kept as a new best and keepBest reverts it
    const blocking = it.audit?.blocking === true;

    if (it.commit === null) {
      this.throwIfStopping(a);
      if (score) {
        it.delta = bestBefore === null ? null : round1(score.total - bestBefore);
        improved = !blocking && (bestBefore === null || score.total >= bestBefore + IMPROVEMENT_THRESHOLD || this.meetsMoreRequirements(run, it, score.total, bestBefore));
      }
      if (improved && score) {
        const { sha } = await git.commitAll(ws, `reinforce: #${it.index} score ${score.total}`, { allowEmpty: true });
        it.commit = sha;
        it.kept = true;
        run.bestIteration = it.index;
        run.bestScore = score.total;
        engine.bestCommit = sha;
        engine.headCommit = sha;
        engine.headIteration = it.index;
        engine.noImprovement = 0;
        engine.differentApproach = 'none';
      } else {
        const label = `${score ? `score ${score.total}` : 'not scored'}${blocking ? ', blocked by the audit' : ''}`;
        const { sha } = await git.commitAll(ws, `reinforce: #${it.index} attempt (${label})`, { allowEmpty: true });
        await git.tag(ws, `reinforce/${short}/iter-${it.index}`, sha);
        it.commit = sha;
        const regression = score !== null && bestBefore !== null && score.total < bestBefore - REGRESSION_TOLERANCE;
        if (cfg.keepBest && engine.bestCommit && (regression || blocking)) {
          await git.resetHard(ws, engine.bestCommit);
          it.kept = false;
          reverted = true;
          engine.headCommit = engine.bestCommit;
          engine.headIteration = run.bestIteration;
        } else {
          it.kept = true;
          engine.headCommit = sha;
          engine.headIteration = it.index;
        }
        if (blocking && it.audit) {
          const why = blockReason(it.audit);
          appendEvent(run, 'phase', reverted ? `Iteration #${it.index} was reverted: ${why}` : `Iteration #${it.index} was not kept as the new best: ${why}`, this.now());
        }
        // §13.1.5: patience counts scored iterations that did not improve; an autopilot run retries unscored ones
        if (score || !this.autopilot(a)) {
          engine.noImprovement++;
          if (differentApproach) engine.differentApproach = 'used';
        }
      }
      if (score) {
        engine.consecutiveFailures = 0;
        this.noteIterationSuccess(a);
      }
      this.touch(a);
      await this.deps.store.flush(run.id);
      if (!score) this.noteFailure(a, it.error ?? 'The iteration could not be scored.');
    } else {
      improved = it.kept === true && run.bestIteration === it.index;
      reverted = it.kept === false;
    }

    this.setDetail(a, 'Learning from this iteration');
    await this.reflect(a, it, bestBefore, improved, reverted);
    this.throwIfStopping(a);
    it.phase = 'done';
    it.endedAt = this.now();
    this.touch(a);
  }

  /**
   * §20: an iteration that meets more of the goal's requirements than the best version (both rated by the reviewer)
   * becomes the new best even when its score is up to the regression tolerance below — otherwise a best version with
   * an unmet requirement could never be replaced by noise-level score differences and the run could not complete.
   */
  private meetsMoreRequirements(run: ReinforceRun, it: ReinforceIteration, total: number, bestBefore: number): boolean {
    if (total < bestBefore - REGRESSION_TOLERANCE) return false;
    const best = run.bestIteration === null ? null : run.iterations.find((x) => x.index === run.bestIteration) ?? null;
    const before = unmetRequirements(best);
    const now = unmetRequirements(it);
    return before !== null && now !== null && now.length < before.length;
  }

  private async reflect(a: ActiveRun, it: ReinforceIteration, bestBefore: number | null, improved: boolean, reverted: boolean): Promise<void> {
    const { run } = a.entry;
    const cfg = run.config;
    const settings = this.deps.getSettings();
    try {
      const known = await this.collectLessons(run);
      const prompt = buildReflectionPrompt({ run, iteration: it, bestBefore, improved, reverted, lessons: known });
      const lessons = await callModelJson({
        ollama: this.deps.getOllama(),
        model: judgeModelOf(cfg),
        system: prompt.system,
        user: prompt.user,
        schema: REFLECTION_SCHEMA as unknown as Record<string, unknown>,
        keepAlive: settings.keepAlive,
        numCtx: 16384,
        signal: a.controller.signal,
        validate: (value) => {
          const o = asObject(value);
          const texts = asTextList(o.learnings, 5, 300);
          const general = Array.isArray(o.general) ? o.general : [];
          return texts.map((text, i) => ({ text, general: general[i] === true }));
        },
      });
      const cleaned: LessonInput[] = [];
      for (const l of lessons) {
        const text = cleanLesson(l.text);
        if (text) cleaned.push({ text, general: l.general });
      }
      it.learnings = cleaned.map((l) => l.text);
      if (cleaned.length) {
        run.learnings = mergeLessons(run.learnings, it.learnings, RUN_LESSONS_MAX).lessons;
        this.touch(a);
        await recordLessons({ workspace: cfg.workspace, dataDir: this.deps.dataDir, lessons: cleaned });
      }
    } catch (err) {
      if (this.isStopError(a, err)) throw err;
      console.warn(`[localclaude] reinforce run ${run.id}: reflection failed (${errorMessage(err)}).`);
    }
  }
}

/** Follow-up message when a goal builder ended without changing any file (SPEC-PHASE3.md §11.3). */
export function buildNoChangesNudge(cfg: ReinforceConfig): string {
  const commands = cfg.checks.filter((c) => c.kind === 'command' && c.command?.trim()).map((c) => `\`${c.command!.trim()}\``);
  const verify = commands.length ? `run ${commands.join(' and ')}` : 'verify the result';
  return `You have not changed any files yet. Stop exploring and make the changes of the plan now with write_file / edit_file, then ${verify}. Finish with a short report of what you changed.`;
}

/** Plan used when the planning call fails: fix what the checks report. */
export function fallbackPlan(current: ReinforceIteration | null): string {
  const issues = current?.score?.issues.slice(0, 8) ?? [];
  const failing = (current?.score?.results ?? []).filter((r) => r.passed === false).map((r) => r.label);
  const lines = ['Fix the failing checks and the known issues, then verify the result yourself.'];
  if (failing.length) lines.push(`Failing checks: ${failing.join(', ')}.`);
  if (issues.length) lines.push(`Known issues:\n${issues.map((i) => `- ${i}`).join('\n')}`);
  if (!current?.score) lines.push('Nothing has been scored yet: build the first working version of the goal.');
  return lines.join('\n\n');
}
