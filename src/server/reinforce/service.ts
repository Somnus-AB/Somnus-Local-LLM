import type {
  GlobalSettings,
  ReinforceConfig,
  ReinforceRun,
  ReinforceRunSummary,
  ReinforceSuggestion,
  ServerEvent,
  Session,
  SessionSummary,
} from '../../shared/protocol';
import type {
  BaseProposal,
  EnvironmentProcessSpec,
  EnvironmentProcessState,
  LiveBudgetResetResult,
  LiveFeedTestResult,
  LiveStepsPage,
  ProjectRunPlan,
  ProjectRunResult,
  ReinforceKind,
} from '../../shared/reinforce';
import type { RunThreadEntry, RunThreadEvent } from '../../shared/reinforceThread';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import type { RunInput, RunOutcome } from '../agent/types';
import { browserManager } from '../browser/manager';
import { pathKey } from '../config';
import type { OllamaClient } from '../ollama/types';
import { HttpError, errorMessage } from '../security';
import { resolveWorkspaceDir } from '../sessions/store';
import { execShellCommand } from '../tools/command';
import { checkCommandSafety, getProtectedPids } from '../tools/commandGuard';
import { isInside } from '../tools/paths';
import { processManager } from '../tools/processes';
import { saveImage } from '../vision/images';
import { describeImages } from '../vision/router';
import { BOOT_LOG_FILE, CRASH_LOOP_WINDOW_MS, autopilotEnabled, autopilotStateOf, formatDelay, recordBoot, recordCleanShutdown, selectFallbackModel } from './autopilot';
import { PREFERRED_BUILDER_CONTEXT_WINDOW, preferredBuilderContextWindow, type RankedModel } from '../../shared/modelFit';
import { tailText, type ReinforceBrowser, type ReinforceVision } from './checks';
import {
  callCoordinator,
  coordinatorModelOf,
  detectEnvironment,
  draftRun,
  environmentSummary,
  evaluateConfigPatch,
  isPlaceholderCheckList,
  missingEssentials,
  refusalMessage,
  type CoordinatorDecision,
  type PatchMode,
} from './coordinator';
import {
  ReinforceEngine,
  builderRepliedNothing,
  finalAssistantText,
  type ReinforceEngineDeps,
  type ReinforceProcessControl,
  type ReinforceRunManager,
  type ReinforceSessionStore,
} from './engine';
import { createEnvironmentManager, type EnvironmentEvent, type EnvironmentManager, type EnvironmentManagerDeps, type RebuildReport } from './environment';
import { Git } from './git';
import { lessonKey } from './learnings';
import type { LiveController, LiveDeps } from './live';
import {
  BASE_FIELDS,
  BASE_FIELD_LABELS,
  BaseProposalError,
  baseChangesBetween,
  baseValue,
  describeBaseValue,
  isBaseLocked,
  logBaseChanges,
  proposeBaseChange,
} from './live/base';
import { deriveRewardRules, describeDerivedRules, type DerivedRewardRules } from './live/ruleDerivation';
import { liveLayout } from './live/paths';
import { scanLines } from './live/jsonl';
import { RunOperator, buildRunBrief } from './operator';
import {
  HOT_RELOAD_STACKS,
  detectProject,
  emptyPlan,
  folderSlug,
  goalFolderSlug,
  localUrlIn,
  looksLikeServerCommand,
  portFromCommand,
  samePlan,
} from './project';
import {
  BASE_LOCKED_NOTICE,
  registerRunControlTools,
  type RunControlAction,
  type RunControlHost,
  type RunControlResult,
  type RunEnvironmentAction,
  type RunEnvironmentArgs,
} from './runControlTools';
import { ReinforceStore, initialEngineState, initialLiveState, newRunId, type RunLoadReport, type StoredRun } from './store';
import { suggestChecks } from './suggest';
import {
  INTERRUPTED_COORDINATOR_TEXT,
  MAX_MESSAGE_CHARS,
  MAX_PENDING_INSTRUCTIONS,
  addPendingInstruction,
  appendEvent,
  appendThreadEntry,
  changedConfigFields,
  describeConfigChanges,
  describeFieldChange,
  dropPendingInstruction,
  findThreadEntry,
  isFinishedStatus,
  looksLikeQuestion,
  normalizeThreadEntry,
  policyEntryText,
  sameWorkspace,
  settleInterruptedCoordinatorEntries,
  threadOf,
} from './thread';
import {
  REINFORCE_LIMITS,
  assertSafeWorkspace,
  judgeModelOf,
  kindOf,
  normalizeEnvironment,
  normalizeFeedSource,
  normalizeLiveConfig,
  normalizeReinforceConfig,
  normalizeRewardRules,
  startProblem,
} from './validate';

/**
 * Reinforce service (SPEC-PHASE3.md §4 + §9.1 + §10.1): owns the run store, the GOAL engine, the LIVE controller
 * (created from ./live with {@link LiveDeps} implemented here) and the run chats — messages, the coordinator, proposed
 * setting changes, chat-first drafts. Methods throw HttpError for client mistakes; the router maps them to REST.
 */

/**
 * Dependencies from src/server/services.ts:
 *  - `dataDir`          services.dataDir
 *  - `sessions`         services.store (SessionStore: create/get/save/flush/summary, optionally list)
 *  - `runs`             services.runs (RunManager incl. runAndWait/forceStop, SPEC-PHASE3 §1.2)
 *  - `getOllama`        () => services.getOllama()
 *  - `getSettings`      () => services.getSettings()
 *  - `broadcast`        (event) => services.hub.broadcast(event)
 *  - `deleteSession`    (id) => services.deleteSession(id) — removes child sessions of deleted runs
 * Everything else is optional and defaults to the process-wide singletons (tests inject fakes).
 */
export interface ReinforceServiceDeps {
  dataDir: string;
  sessions: ReinforceSessionStore & { list?(): SessionSummary[] };
  /** RunManager; `start` runs operator turns (runAndWait is used when a fake has no `start`) */
  runs: ReinforceRunManager & { start?(sessionId: string, input: RunInput): Promise<RunOutcome> };
  getOllama(): OllamaClient;
  getSettings(): GlobalSettings;
  broadcast(event: ServerEvent): void;
  deleteSession?(sessionId: string): Promise<boolean>;
  /** default: tools/processes processManager */
  processes?: ReinforceProcessControl;
  /** default: browser/manager browserManager (only used when settings.enableBrowserTools) */
  browser?: ReinforceBrowser | null;
  /** default: vision/images saveImage + vision/router describeImages */
  vision?: ReinforceVision | null;
  /** default: new Git() */
  git?: Git;
  /** default: tools/commandGuard checkCommandSafety with getProtectedPids */
  guardCommand?(command: string): Promise<string | null>;
  /** default: ./live createLiveController */
  createLiveController?(deps: LiveDeps): LiveController;
  saveDebounceMs?: number;
  broadcastIntervalMs?: number;
  stopWaitMs?: number;
  permissionPollMs?: number;
  evaluation?: ReinforceEngineDeps['evaluation'];
  /** Max time of one coordinator reply (default 3 min) */
  coordinatorTimeoutMs?: number;
  /** Max time of the model part of a chat-first draft (default 2.5 min) */
  draftTimeoutMs?: number;
  /** Max time of a check suggestion for a draft (default 90 s; the detected defaults are used after that) */
  suggestTimeoutMs?: number;
  /** default: ./environment createEnvironmentManager (§11.2) */
  createEnvironmentManager?(deps: EnvironmentManagerDeps): EnvironmentManager;
  /** Offer the run_* tools to this service's operator sessions (default true) */
  registerTools?: boolean;
  /** How often a running operator turn looks for its user message id (default 100 ms) */
  operatorPollMs?: number;
  /** Max wait for the operator model's capabilities (default 10 s) */
  operatorModelLookupTimeoutMs?: number;
  /** §13.1.2: VRAM a fallback builder model must fit (the training environment's gpuMemoryGb); omitted → 20 GB */
  gpuMemoryGb?(): Promise<number | null>;
  /** §13.1.2: retry back-off of the GOAL engine (tests shrink it; default 1, 3, 8, 15 min) */
  retryBackoffMs?: number[];
  /** §13.1.4 crash-loop guard window (default 10 min) */
  crashLoopWindowMs?: number;
  /** §20 NEW FOLDER: where new project folders are created (default `<home>/Somnus Projects`) */
  projectsRoot?: string;
  /** §20 run-project "once": max run time of the command (default 120 s) */
  projectRunTimeoutMs?: number;
  /** §20 run-project: max time of the dependency install that runs first when node_modules is missing (default 10 min) */
  projectInstallTimeoutMs?: number;
  /** §20 run-project "background": readiness timeout of the started app (default 90 s) */
  projectReadyTimeoutSeconds?: number;
}

/** §20: how run-project runs the command — auto = background for a server, once for a program that exits. */
export type ProjectRunMode = 'auto' | 'background' | 'once';
const PROJECT_RUN_MODES: readonly ProjectRunMode[] = ['auto', 'background', 'once'];
/** Environment process id of the app started with RUN ▶ / run_project (`project-app` when `app` is taken). */
export const PROJECT_APP_PROCESS_ID = 'app';
const PROJECT_APP_FALLBACK_ID = 'project-app';
const PROJECT_APP_NAME = 'App';
const PROJECT_RUN_TIMEOUT_MS = 120_000;
const PROJECT_INSTALL_TIMEOUT_MS = 10 * 60_000;
const PROJECT_READY_TIMEOUT_SECONDS = 90;
const PROJECT_OUTPUT_BYTES = 4000;
/** after a pattern / settle readiness: how long the app's URL may take to answer */
const PROJECT_URL_WAIT_MS = 15_000;
/** a server without a known URL: how long to look for the URL it prints */
const PROJECT_URL_LOG_WAIT_MS = 5000;
const NO_FOLDER_PLAN_SUMMARY = 'No project folder is chosen yet — nothing to run.';

/** The environment process RUN ▶ added (never a process the user or the draft defined). */
export function isProjectAppSpec(spec: Pick<EnvironmentProcessSpec, 'id' | 'name' | 'restartOnExit'>): boolean {
  return (spec.id === PROJECT_APP_PROCESS_ID || spec.id === PROJECT_APP_FALLBACK_ID) && spec.name === PROJECT_APP_NAME && spec.restartOnExit === false;
}

function sameCommandText(a: string, b: string): boolean {
  return a.trim().replace(/\s+/g, ' ').toLowerCase() === b.trim().replace(/\s+/g, ' ').toLowerCase();
}

function urlPort(url: string): string | null {
  try {
    const u = new URL(url);
    return u.port || (u.protocol === 'https:' ? '443' : '80');
  } catch {
    return null;
  }
}

function lastLine(text: string): string {
  const lines = text
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l && l !== '…');
  const line = lines[lines.length - 1] ?? '';
  return line.length > 200 ? `${line.slice(0, 199)}…` : line;
}

function firstLine(text: string | null | undefined): string {
  const line = (text ?? '').split(/\r?\n/).map((l) => l.trim()).find(Boolean) ?? '';
  return line.length > 300 ? `${line.slice(0, 299)}…` : line;
}

/** HTTP (any status) within the deadline. */
async function urlAnswers(url: string, timeoutMs: number): Promise<boolean> {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    try {
      const res = await fetch(url, { redirect: 'manual', signal: AbortSignal.timeout(1500) });
      await res.body?.cancel().catch(() => undefined);
      return true;
    } catch {
      /* not yet */
    }
    if (Date.now() >= deadline) return false;
    await new Promise<void>((resolve) => setTimeout(resolve, 300));
  }
}

/** Fields the operator agent may not change through run_config: they widen what the agent or the policy may do. */
function operatorForbiddenChanges(current: ReinforceConfig, patch: Record<string, unknown>): { strip: string[]; reasons: string[] } {
  const strip: string[] = [];
  const reasons: string[] = [];
  if (patch.yolo === true && !current.yolo) {
    strip.push('yolo');
    reasons.push('Turning YOLO on auto-approves every action — only the user can do that (SETTINGS).');
  }
  if (isPlainObject(patch.live) && patch.live.actionMode === 'live' && current.live?.actionMode !== 'live') {
    strip.push('live.actionMode');
    reasons.push('Live action mode lets the policy cause real side effects — only the user can enable it (SETTINGS).');
  }
  if (patch.kind !== undefined && patch.kind !== null && patch.kind !== kindOf(current)) {
    strip.push('kind');
    reasons.push('The kind of a run cannot change — create a new run for that.');
  }
  // §19: the run itself may lock its base, never unlock it
  if (isPlainObject(patch.live) && patch.live.baseLocked === false && current.live?.baseLocked !== false) {
    strip.push('live.baseLocked');
    reasons.push('Only the user can unlock the base (SETTINGS → Base) — propose base changes instead; they wait for the user.');
  }
  return { strip, reasons };
}

/** §19: who changed the base, for the change log. */
export const BASE_BY_USER = 'you';
export const BASE_BY_RUN_CHAT = 'you (run chat)';
export const BASE_BY_DRAFT = 'run (draft)';
export const BASE_BY_OPERATOR = 'run operator';

const ENVIRONMENT_ACTIONS = new Set(['start', 'stop', 'restart', 'rebuild']);

/** §14.1: the run chat message the UI's DERIVE AGAIN button sends — re-runs the rule derivation instead of queuing builder work. */
export const DERIVE_AGAIN_MESSAGE = 'Work out the reward rules again from the objective and the project.';

export function isDeriveAgainMessage(text: string): boolean {
  const t = text.trim().replace(/\s+/g, ' ').replace(/[.!]+$/, '').toLowerCase();
  return t === DERIVE_AGAIN_MESSAGE.replace(/[.!]+$/, '').toLowerCase();
}
/**
 * Events the LIVE engine reports itself (the rest is derived from the run state by the thread sync). `phase` covers
 * the engine's own notices such as a skipped improvement cycle — the state sync only sees phase changes.
 */
const LIVE_HOOK_EVENTS: ReadonlySet<RunThreadEvent> = new Set<RunThreadEvent>([
  'error',
  'config_changed',
  'auto_resumed',
  'retry',
  'self_heal',
  'phase',
  // §14
  'rules_derived',
  'rules_changed',
  'rebuilt',
]);

/** The `onThreadEvent` hook the LIVE engine may call (SPEC-PHASE3 §10.1; optional member of LiveDeps). */
export type LiveThreadEventHook = (runId: string, entry: RunThreadEntry) => void;

/** A config change refused in the run's current state → 409 `{ error, refused }`. */
export class ConfigRefusedError extends HttpError {
  constructor(
    message: string,
    readonly refused: string[],
  ) {
    super(409, message);
    this.name = 'ConfigRefusedError';
  }
}

const DEFAULT_COORDINATOR_TIMEOUT_MS = 180_000;
const DEFAULT_DRAFT_TIMEOUT_MS = 150_000;
const DEFAULT_SUGGEST_TIMEOUT_MS = 90_000;
const SHUTDOWN_COORDINATOR_WAIT_MS = 3000;

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

const MAX_TITLE_CHARS = 200;

export function normalizeRunTitle(input: unknown): string {
  if (typeof input !== 'string') throw new HttpError(400, 'title must be a string.');
  const t = input.replace(/\s+/g, ' ').trim();
  if (!t) throw new HttpError(400, 'title cannot be empty.');
  return t.length > MAX_TITLE_CHARS ? `${t.slice(0, MAX_TITLE_CHARS - 1)}…` : t;
}

/** First line of the goal, ≤ 60 characters. */
export function deriveRunTitle(goal: string): string {
  const line = goal.split(/\r?\n/).map((l) => l.trim()).find(Boolean) ?? '';
  if (!line) return 'Reinforce run';
  return line.length > 60 ? `${line.slice(0, 59).trimEnd()}…` : line;
}

function positiveVersion(body: unknown): number {
  const v = isPlainObject(body) ? body.version : undefined;
  if (typeof v !== 'number' || !Number.isInteger(v) || v < 1) throw new HttpError(400, 'version must be a policy version number (1 or higher).');
  return v;
}

function messageText(value: unknown, field: string): string {
  if (typeof value !== 'string') throw new HttpError(400, `${field} must be a string.`);
  const t = value.trim();
  if (!t) throw new HttpError(400, 'Write a message first.');
  if (t.length > MAX_MESSAGE_CHARS) throw new HttpError(400, `The message is too long (at most ${MAX_MESSAGE_CHARS} characters).`);
  return t;
}

function nextWorkLabel(run: ReinforceRun): string {
  return kindOf(run.config) === 'live' ? 'next improvement cycle' : 'next iteration';
}

async function defaultGuardCommand(command: string, settings: GlobalSettings): Promise<string | null> {
  let protectedPids: number[] = [];
  try {
    protectedPids = await getProtectedPids();
  } catch {
    protectedPids = [];
  }
  const verdict = checkCommandSafety(command, { shell: settings.shell, protectedPids });
  return verdict.ok ? null : verdict.reason;
}

export class ReinforceService implements RunControlHost {
  readonly store: ReinforceStore;
  readonly engine: ReinforceEngine;
  readonly live: LiveController;
  /** managed environment processes of every run (§11.2) */
  readonly environment: EnvironmentManager;
  /** run operator agents answering the run chats (§11.1) */
  readonly operator: RunOperator;
  /** resolves once the run_* tools are registered (tools/index.ts is loaded lazily) */
  readonly toolsReady: Promise<void>;
  private unregisterTools: () => void = () => undefined;
  private closing: Promise<void> | null = null;
  private readonly shutdownController = new AbortController();
  private readonly coordinatorQueues = new Map<string, Promise<void>>();
  private readonly coordinatorControllers = new Map<string, Set<AbortController>>();
  /** resolves once the autopilot runs found running at load time were resumed (or failed to) — §13.1.4 */
  bootResumed: Promise<void> = Promise.resolve();
  /** §20: runs whose project is being started right now (one run-project call per run at a time) */
  private readonly projectRunsBusy = new Set<string>();

  /**
   * @param defaultCreateLiveController the live controller factory (index.ts passes ./live createLiveController);
   *        `deps.createLiveController` overrides it.
   */
  constructor(
    private readonly deps: ReinforceServiceDeps,
    defaultCreateLiveController: (deps: LiveDeps) => LiveController,
  ) {
    this.store = new ReinforceStore(deps.dataDir, { debounceMs: deps.saveDebounceMs });
    const vision: ReinforceVision | null =
      deps.vision !== undefined
        ? deps.vision
        : {
            saveImage: (img) => saveImage(img),
            describeImages: (ctx, images, opts) => describeImages(ctx, images, opts),
          };
    // The callbacks below run only after construction (this.operator / this.engine are set by then).
    this.environment = (deps.createEnvironmentManager ?? createEnvironmentManager)({
      processManager,
      getSettings: () => deps.getSettings(),
      sessionIdFor: (run) => {
        if (!this.store.get(run.id)) throw new Error('Run not found.');
        return this.operator.ensureSession(run).id;
      },
      onChange: (runId, states, event) => this.onEnvironmentChange(runId, states, event),
    });
    const engineDeps: ReinforceEngineDeps & { environment: EnvironmentManager } = {
      environment: this.environment,
      store: this.store,
      sessions: deps.sessions,
      runs: deps.runs,
      getOllama: () => deps.getOllama(),
      getSettings: () => deps.getSettings(),
      broadcast: (event) => deps.broadcast(event),
      dataDir: deps.dataDir,
      git: deps.git ?? new Git(),
      processes: deps.processes ?? processManager,
      browser: deps.browser !== undefined ? deps.browser : browserManager,
      vision,
      guardCommand: deps.guardCommand ?? ((command) => defaultGuardCommand(command, deps.getSettings())),
      broadcastIntervalMs: deps.broadcastIntervalMs,
      stopWaitMs: deps.stopWaitMs,
      permissionPollMs: deps.permissionPollMs,
      evaluation: deps.evaluation,
      ...(deps.retryBackoffMs?.length ? { retryBackoffMs: deps.retryBackoffMs } : {}),
      ...(deps.gpuMemoryGb ? { gpuMemoryGb: () => deps.gpuMemoryGb!() } : {}),
    };
    this.engine = new ReinforceEngine(engineDeps);
    const liveDeps: LiveDeps & { onThreadEvent: LiveThreadEventHook; environment: EnvironmentManager } = {
      environment: this.environment,
      getRun: (runId: string) => this.store.get(runId)?.run,
      saveRun: (run: ReinforceRun) => this.saveLiveRun(run),
      broadcast: (event: ServerEvent) => deps.broadcast(event),
      runs: {
        runAndWait: (...args: Parameters<ReinforceRunManager['runAndWait']>) => deps.runs.runAndWait(...args),
        abort: (sessionId: string) => deps.runs.abort(sessionId),
        forceStop: (sessionId: string) => deps.runs.forceStop(sessionId),
      },
      createChildSession: (run: ReinforceRun, opts: { title: string; iteration: number }) => this.engine.createChildSession(run, opts),
      getOllama: () => deps.getOllama(),
      getSettings: () => deps.getSettings(),
      dataDir: () => deps.dataDir,
      onThreadEvent: (runId: string, entry: RunThreadEntry) => this.onLiveThreadEvent(runId, entry),
      sessionTail: (sessionId: string) => finalAssistantText(deps.sessions.get(sessionId)),
      builderSilent: (sessionId: string) => builderRepliedNothing(deps.sessions.get(sessionId)),
      ...(deps.gpuMemoryGb ? { gpuMemoryGb: () => deps.gpuMemoryGb!() } : {}),
    };
    this.live = (deps.createLiveController ?? defaultCreateLiveController)(liveDeps);
    const runs = deps.runs;
    this.operator = new RunOperator({
      getEntry: (runId) => this.store.get(runId),
      publish: (entry) => this.engine.publish(entry),
      sessions: deps.sessions,
      runs: {
        start: (sessionId, input) => (runs.start ? runs.start(sessionId, input) : runs.runAndWait(sessionId, input)),
        abort: (sessionId) => runs.abort(sessionId),
        isRunning: (sessionId) => runs.isRunning(sessionId),
      },
      getSettings: () => deps.getSettings(),
      getOllama: () => deps.getOllama(),
      broadcast: (event) => deps.broadcast(event),
      brief: (run, excludePending) => buildRunBrief(run, { states: this.environmentStates(run), excludePending }),
      fallback: (runId, userEntryId, notice) => this.answerWithCoordinator(runId, userEntryId, notice),
      pollMs: deps.operatorPollMs,
      modelLookupTimeoutMs: deps.operatorModelLookupTimeoutMs,
    });
    this.toolsReady =
      deps.registerTools === false
        ? Promise.resolve()
        : import('../tools/index')
            .then((tools) => {
              if (this.closing) return;
              this.unregisterTools = registerRunControlTools(this, tools.registerSessionToolProvider);
            })
            .catch((err) => {
              console.error('[localclaude] could not register the Reinforce run tools:', errorMessage(err));
            });
  }

  /**
   * Loads stored runs (running → paused; LIVE runs through the live controller's recover). §13.1.4: runs with
   * autopilot that were running come back running (`bootResumed` settles when that is done) — unless the server
   * restarted 3 times within 10 minutes, in which case they stay paused with a notice (crash-loop guard).
   */
  load(): RunLoadReport {
    const now = Date.now();
    const report = this.store.load(now, { recoverLive: (run) => this.live.recover(run) });
    const boot = recordBoot(path.join(this.store.dir, BOOT_LOG_FILE), now, { windowMs: this.deps.crashLoopWindowMs ?? CRASH_LOOP_WINDOW_MS });
    const resume: string[] = [];
    for (const id of report.recoveredIds) {
      const entry = this.store.get(id);
      if (!entry || !autopilotEnabled(entry.run.config) || entry.run.status !== 'paused') continue;
      if (boot.crashLoop) {
        const window = formatDelay(this.deps.crashLoopWindowMs ?? CRASH_LOOP_WINDOW_MS);
        entry.run.phaseDetail = `Not resumed automatically: Somnus AI DevTool started ${boot.boots.length} times within ${window} — press START to continue.`;
        appendEvent(
          entry.run,
          'error',
          `Autopilot did not resume the run: Somnus AI DevTool started ${boot.boots.length} times within ${window} (crash-loop guard). Check what keeps restarting it, then press START to continue.`,
          now,
        );
        this.store.save(entry);
        continue;
      }
      resume.push(id);
    }
    this.bootResumed = resume.length ? this.resumeOnBoot(resume) : Promise.resolve();
    return report;
  }

  /** Resumes the autopilot runs one after another; a run that can't start stays paused with the reason in its thread. */
  private async resumeOnBoot(ids: readonly string[]): Promise<void> {
    for (const id of ids) {
      const entry = this.store.get(id);
      if (!entry || this.closing || entry.run.status !== 'paused') continue;
      const run = entry.run;
      const now = Date.now();
      autopilotStateOf(run).resumedOnBootAt = now;
      appendEvent(run, 'auto_resumed', 'Resumed automatically after Somnus AI DevTool restarted (autopilot) — the interrupted work is discarded like after a pause.', now);
      // the start switches the status to running; the thread sync must not add a second "Resumed." event for it
      entry.engine.thread.status = 'running';
      try {
        await this.start(id);
      } catch (err) {
        const current = this.store.get(id);
        if (!current) continue;
        current.engine.thread.status = current.run.status;
        current.run.phaseDetail = `Could not resume automatically: ${errorMessage(err)} — press START to continue.`;
        appendEvent(current.run, 'error', `Autopilot could not resume the run: ${errorMessage(err)} Press START to continue.`);
        this.engine.publish(current);
      }
    }
  }

  private saveLiveRun(run: ReinforceRun): void {
    const entry = this.store.get(run.id);
    if (!entry) return;
    if (entry.run !== run) entry.run = run;
    this.engine.publish(entry);
  }

  private requireEntry(runId: string): StoredRun {
    const entry = this.store.get(runId);
    if (!entry) throw new HttpError(404, 'Run not found.');
    return entry;
  }

  private kind(entry: StoredRun): ReinforceKind {
    return kindOf(entry.run.config);
  }

  private requireLive(runId: string): StoredRun {
    const entry = this.requireEntry(runId);
    if (this.kind(entry) !== 'live') throw new HttpError(400, 'This is not a live run.');
    return entry;
  }

  private liveActive(runId: string): boolean {
    try {
      return typeof this.live.isActive === 'function' && this.live.isActive(runId);
    } catch {
      return false;
    }
  }

  isRunning(entry: StoredRun): boolean {
    return entry.run.status === 'running' || this.engine.isActive(entry.run.id);
  }

  /** What may change in the run's state: running → HOT fields; draft → everything; otherwise all but structural fields. */
  patchMode(entry: StoredRun): PatchMode {
    const run = entry.run;
    if (this.isRunning(entry) || (this.kind(entry) === 'live' && this.liveActive(run.id))) return 'running';
    return run.status === 'draft' ? 'draft' : 'stopped';
  }

  private tryOllama(): OllamaClient | null {
    try {
      return this.deps.getOllama();
    } catch {
      return null;
    }
  }

  private assertWorkspaceFree(run: Pick<ReinforceRun, 'id' | 'config'>): void {
    if (!run.config.workspace) return;
    const key = pathKey(run.config.workspace);
    for (const other of this.store.all()) {
      if (other.run.id === run.id || !other.run.config.workspace || !this.isRunning(other)) continue;
      if (pathKey(other.run.config.workspace) === key) {
        throw new HttpError(409, `Another run ("${other.run.title}") is already running in this folder. Pause or stop it first.`);
      }
    }
  }

  // ───────── CRUD ─────────

  list(): ReinforceRunSummary[] {
    return this.store.summaries();
  }

  get(runId: string): ReinforceRun {
    return this.requireEntry(runId).run;
  }

  async create(body: unknown): Promise<ReinforceRun> {
    if (!isPlainObject(body)) throw new HttpError(400, 'Request body must be a JSON object.');
    const config = normalizeReinforceConfig(body.config, this.deps.getSettings());
    const title = body.title === undefined || body.title === null || body.title === '' ? deriveRunTitle(config.goal) : normalizeRunTitle(body.title);
    const start = body.start === true;
    const id = newRunId();
    if (start) {
      const problem = startProblem(config);
      if (problem) throw new HttpError(400, problem);
      this.assertWorkspaceFree({ id, config });
    }
    const now = Date.now();
    const run: ReinforceRun = {
      id,
      title,
      createdAt: now,
      updatedAt: now,
      config,
      status: 'draft',
      phase: 'setup',
      phaseDetail: null,
      branch: null,
      iterations: [],
      bestIteration: null,
      bestScore: null,
      learnings: [],
      stopReason: null,
      thread: [],
      pendingInstructions: [],
    };
    if (kindOf(config) === 'live') run.live = initialLiveState();
    appendEvent(run, 'created', 'Run created.', now);
    const entry: StoredRun = { run, engine: initialEngineState() };
    this.store.put(entry);
    this.engine.broadcaster.schedule(id);
    if (start) return this.start(id);
    await this.refreshRunPlan(id);
    return this.store.get(id)?.run ?? run;
  }

  /**
   * POST /draft — chat-first creation (SPEC-PHASE3 §10.1): the coordinator turns `{ text, workspace?, kind? }` into a
   * draft run whose thread is [created, user, coordinator] explaining the setup and what is still missing.
   */
  async draft(body: unknown): Promise<ReinforceRun> {
    if (!isPlainObject(body)) throw new HttpError(400, 'Request body must be a JSON object.');
    const text = messageText(body.text, 'text');
    if (text.length > REINFORCE_LIMITS.maxTextChars) throw new HttpError(400, `The description is too long (at most ${REINFORCE_LIMITS.maxTextChars} characters).`);
    let workspace = '';
    if (typeof body.workspace === 'string' ? body.workspace.trim() !== '' : body.workspace !== undefined && body.workspace !== null) {
      workspace = resolveWorkspaceDir(body.workspace);
      assertSafeWorkspace(workspace);
    }
    let kind: ReinforceKind | null = null;
    if (body.kind !== undefined && body.kind !== null && body.kind !== '' && body.kind !== 'auto') {
      if (body.kind !== 'goal' && body.kind !== 'live') throw new HttpError(400, 'kind must be "goal", "live" or null (decide automatically).');
      kind = body.kind;
    }
    const settings = this.deps.getSettings();
    // no default code model chosen yet → the largest installed tool-capable local model that fits the GPU drafts and
    // builds, with a ≥ 64K window when it supports one (§13: the run must be able to start alone; the user can still
    // change the model in SETTINGS)
    const configured = (settings.defaultCodeModel ?? '').trim();
    const auto = configured ? null : await this.autoModel(Math.max(settings.defaultContextWindow, PREFERRED_BUILDER_CONTEXT_WINDOW));
    const model = configured || auto?.model.name || '';
    const result = await draftRun({
      text,
      workspace,
      kind,
      settings: auto
        ? { ...settings, defaultCodeModel: auto.model.name, defaultContextWindow: preferredBuilderContextWindow(auto.model, settings.defaultContextWindow) }
        : settings,
      ollama: this.tryOllama(),
      model,
      signal: AbortSignal.any([this.shutdownController.signal, AbortSignal.timeout(this.deps.draftTimeoutMs ?? DEFAULT_DRAFT_TIMEOUT_MS)]),
      suggest: (goal) => this.suggestFor(workspace, goal, model),
    });
    const id = newRunId();
    const now = Date.now();
    const run: ReinforceRun = {
      id,
      title: result.title.trim() ? normalizeRunTitle(result.title) : deriveRunTitle(result.config.goal),
      createdAt: now,
      updatedAt: now,
      config: result.config,
      status: 'draft',
      phase: 'setup',
      phaseDetail: null,
      branch: null,
      iterations: [],
      bestIteration: null,
      bestScore: null,
      learnings: [],
      stopReason: null,
      thread: [],
      pendingInstructions: [],
    };
    if (kindOf(result.config) === 'live') run.live = initialLiveState();
    appendEvent(run, 'created', 'Run drafted from your description.', now);
    const user = appendThreadEntry(run, { kind: 'user', text, appliedAt: now, appliedIn: 'Run setup' }, now);
    appendThreadEntry(run, { kind: 'coordinator', text: result.reply, replyTo: user.id, configPatch: null, patchState: null }, now);
    const entry: StoredRun = { run, engine: initialEngineState() };
    this.store.put(entry);
    // §14.1: rules derived at draft time (a folder was known) are explained in the thread before START
    if (result.derived && run.live) this.applyDerivedRules(entry, result.derived, null);
    this.engine.broadcaster.schedule(id);
    await this.refreshRunPlan(id);
    return this.store.get(id)?.run ?? run;
  }

  /**
   * The largest installed tool-capable local model that fits the GPU at `contextWindow` (the smallest one when
   * nothing fits); null when Ollama is unreachable or no such model is installed.
   */
  private async autoModel(contextWindow: number): Promise<RankedModel | null> {
    const ollama = this.tryOllama();
    if (!ollama) return null;
    try {
      const models = await ollama.listModels();
      let gpuMemoryGb: number | null = null;
      try {
        gpuMemoryGb = (await this.deps.gpuMemoryGb?.()) ?? null;
      } catch {
        gpuMemoryGb = null;
      }
      return selectFallbackModel(models, { exclude: [], gpuMemoryGb, contextWindow });
    } catch {
      return null;
    }
  }

  /** Check suggestions for a folder; the detected defaults when the model is slow or unavailable. */
  private async suggestFor(workspace: string, goal: string, model: string | null): Promise<ReinforceSuggestion | null> {
    if (!workspace) return null;
    const settings = this.deps.getSettings();
    const signal = AbortSignal.any([this.shutdownController.signal, AbortSignal.timeout(this.deps.suggestTimeoutMs ?? DEFAULT_SUGGEST_TIMEOUT_MS)]);
    try {
      return await suggestChecks({ workspace, goal, ollama: this.tryOllama(), model: model?.trim() || null, settings, signal });
    } catch {
      try {
        return await suggestChecks({ workspace, goal, ollama: null, model: null, settings });
      } catch {
        return null;
      }
    }
  }

  /** PATCH: title + config. Running runs accept only HOT fields; started runs never change workspace / kind / feed / runtime. */
  async update(runId: string, body: unknown): Promise<ReinforceRun> {
    const entry = this.requireEntry(runId);
    if (!isPlainObject(body)) throw new HttpError(400, 'Request body must be a JSON object.');
    const title = body.title !== undefined ? normalizeRunTitle(body.title) : undefined;
    let change: { next: ReinforceConfig; fields: string[]; mode: PatchMode } | null = null;
    if (body.config !== undefined && body.config !== null) {
      const mode = this.patchMode(entry);
      const evaluation = evaluateConfigPatch(entry.run.config, body.config, { mode, settings: this.deps.getSettings() });
      if (evaluation.error) throw new HttpError(400, evaluation.error);
      if (evaluation.refused.length) throw new ConfigRefusedError(refusalMessage(evaluation.refused, mode), evaluation.refused);
      if (evaluation.next && evaluation.fields.length) change = { next: evaluation.next, fields: evaluation.fields, mode };
    }
    if (title !== undefined) entry.run.title = title;
    if (change) {
      this.applyConfigChange(entry, change.next, change.fields, change.mode, BASE_BY_USER);
      await this.afterConfigChange(runId, change.fields);
    } else {
      this.engine.publish(entry);
    }
    return this.requireEntry(runId).run;
  }

  /**
   * Sets a validated config, records a `config_changed` entry and publishes. `by` names who made the change for the
   * LIVE base change log (§19): "you" (SETTINGS / REST), "you (run chat)", "run operator", "run (draft)".
   */
  private applyConfigChange(entry: StoredRun, next: ReinforceConfig, fields: readonly string[], mode: PatchMode, by: string): void {
    const run = entry.run;
    const before = run.config;
    run.config = next;
    // §13: turning autopilot on for a started run makes its state visible right away
    if (run.status !== 'draft' && autopilotEnabled(next)) autopilotStateOf(run);
    if (kindOf(next) === 'live' && !run.live) run.live = initialLiveState();
    if (kindOf(next) === 'goal' && run.live) delete run.live;
    // §19: every applied change of the base (mission, rounds, base facts, reward rules) lands in the change log
    if (kindOf(next) === 'live' && before.live && next.live) logBaseChanges(run, baseChangesBetween(before.live, next.live, by), Date.now());
    // §13.1.2: a builder model chosen by the user replaces the fallback the engine switched to
    if (fields.includes('builderModel') && run.autopilotState?.fallbackBuilderModel) run.autopilotState.fallbackBuilderModel = null;
    const when = mode === 'running' ? (kindOf(next) === 'live' ? ' (applies at the next step or improvement cycle)' : ' (applies at the next phase)') : '';
    appendEvent(run, 'config_changed', `${describeConfigChanges(before, next, fields)}${when}`);
    this.engine.publish(entry);
    // §20: a new folder → detect again how to run it
    if (fields.includes('workspace')) void this.refreshRunPlan(run.id);
  }

  /**
   * Side effects of a config change: new reward rules reach the live engine (reward function / rules file); a live
   * draft that just got its folder and has no rules derives them now (§14.1), so the user sees them before START.
   */
  private async afterConfigChange(runId: string, fields: readonly string[]): Promise<void> {
    const entry = this.store.get(runId);
    if (!entry) return;
    const run = entry.run;
    if (kindOf(run.config) !== 'live' || !run.config.live) return;
    if (run.status === 'draft') {
      if (fields.includes('workspace') && run.config.workspace && !run.config.live.rewardRules.length) {
        try {
          await this.deriveRulesForRun(runId, null);
        } catch (err) {
          console.error(`[localclaude] reinforce rule derivation for draft ${runId} failed:`, errorMessage(err));
        }
      }
      return;
    }
    if (!fields.includes('live.rewardRules')) return;
    try {
      await this.live.updateRules(runId, run.config.live.rewardRules);
    } catch (err) {
      const current = this.store.get(runId);
      if (!current) return;
      appendEvent(current.run, 'error', `The live engine could not take the new reward rules: ${errorMessage(err)}`);
      this.engine.publish(current);
    }
  }

  async remove(runId: string): Promise<void> {
    const entry = this.requireEntry(runId);
    for (const controller of this.coordinatorControllers.get(runId) ?? []) controller.abort();
    if (this.kind(entry) === 'live') {
      if (entry.run.status === 'running') {
        try {
          await this.live.stop(runId, { force: true });
        } catch (err) {
          console.error(`[localclaude] could not stop live run ${runId} before deleting it:`, errorMessage(err));
        }
      }
    } else if (this.engine.isActive(runId)) {
      this.engine.forceStop(runId);
    }
    this.operator.forget(runId);
    try {
      await this.environment.stop(runId, { includeKeepRunning: true });
    } catch (err) {
      console.error(`[localclaude] could not stop the environment of run ${runId} before deleting it:`, errorMessage(err));
    }
    const current = this.store.get(runId) ?? entry;
    const childIds = new Set<string>();
    for (const it of current.run.iterations) if (it.sessionId) childIds.add(it.sessionId);
    for (const v of current.run.live?.versions ?? []) if (v.sessionId) childIds.add(v.sessionId);
    if (current.run.operatorSessionId) childIds.add(current.run.operatorSessionId);
    try {
      for (const s of this.deps.sessions.list?.() ?? []) {
        if ((s.origin?.kind === 'reinforce' || s.origin?.kind === 'reinforce_operator') && s.origin.runId === runId) childIds.add(s.id);
      }
    } catch {
      /* listing is best effort */
    }
    await this.store.delete(runId);
    this.engine.forget(runId);
    this.deps.broadcast({ type: 'reinforce_deleted', runId });
    if (this.deps.deleteSession) {
      for (const sid of childIds) {
        try {
          await this.deps.deleteSession(sid);
        } catch (err) {
          console.error(`[localclaude] could not delete child session ${sid}:`, errorMessage(err));
        }
      }
    }
  }

  // ───────── lifecycle ─────────

  /** Starts a draft, resumes a paused run, or — for a finished run — STARTS AGAIN from the best version. */
  async start(runId: string): Promise<ReinforceRun> {
    this.requireEntry(runId);
    // §20: the builder prompt and the operator brief show how to run the project (stored silently — the start publishes)
    await this.refreshRunPlan(runId, { publish: false });
    const entry = this.requireEntry(runId);
    // §13: an autopilot run carries its autopilot state (retries, next retry, self-heal, fallback model, declared reward
    // delay) from the first start on, so clients and run_status see it populated instead of only after the first incident.
    if (autopilotEnabled(entry.run.config)) autopilotStateOf(entry.run);
    if (this.kind(entry) === 'live') {
      if (entry.run.status === 'running') return entry.run;
      const problem = startProblem(entry.run.config);
      if (problem) throw new HttpError(400, problem);
      this.assertWorkspaceFree(entry.run);
      if (entry.run.status === 'paused') await this.live.resume(runId);
      else await this.live.start(runId);
      return this.requireEntry(runId).run;
    }
    if (!this.engine.isActive(runId)) {
      const problem = startProblem(entry.run.config);
      if (problem) throw new HttpError(400, problem);
      this.assertWorkspaceFree(entry.run);
      // §20: the engine starts the app itself for its checks — an app started with RUN ▶ would hold its port
      await this.releaseProjectApp(runId);
    }
    return this.engine.start(runId);
  }

  resume(runId: string): Promise<ReinforceRun> {
    return this.start(runId);
  }

  async pause(runId: string): Promise<ReinforceRun> {
    const entry = this.requireEntry(runId);
    if (this.kind(entry) === 'live') {
      await this.live.pause(runId);
      return this.requireEntry(runId).run;
    }
    return this.engine.pause(runId);
  }

  async stop(runId: string): Promise<ReinforceRun> {
    const entry = this.requireEntry(runId);
    if (this.kind(entry) === 'live') {
      await this.live.stop(runId);
      return this.requireEntry(runId).run;
    }
    return this.engine.stop(runId);
  }

  async forceStop(runId: string): Promise<ReinforceRun> {
    const entry = this.requireEntry(runId);
    if (this.kind(entry) === 'live') {
      await this.live.stop(runId, { force: true });
      return this.requireEntry(runId).run;
    }
    return this.engine.forceStop(runId);
  }

  restore(runId: string, body: unknown): Promise<ReinforceRun> {
    const entry = this.requireEntry(runId);
    if (this.kind(entry) === 'live') throw new HttpError(400, 'Live runs switch policy versions with promote / rollback.');
    const iteration = isPlainObject(body) ? body.iteration : undefined;
    if (typeof iteration !== 'number' || !Number.isInteger(iteration) || iteration < 0) {
      throw new HttpError(400, 'iteration must be an iteration number (0 or higher).');
    }
    return this.engine.restore(runId, iteration);
  }

  async suggest(body: unknown): Promise<ReinforceSuggestion> {
    if (!isPlainObject(body)) throw new HttpError(400, 'Request body must be a JSON object.');
    const workspace = resolveWorkspaceDir(body.workspace);
    if (body.goal !== undefined && body.goal !== null && typeof body.goal !== 'string') throw new HttpError(400, 'goal must be a string.');
    const goal = typeof body.goal === 'string' ? body.goal.trim().slice(0, REINFORCE_LIMITS.maxTextChars) : '';
    const settings = this.deps.getSettings();
    const requested = typeof body.model === 'string' && body.model.trim() ? body.model.trim() : null;
    return suggestChecks({ workspace, goal, ollama: this.tryOllama(), model: requested ?? settings.defaultCodeModel, settings });
  }

  // ───────── chat (SPEC-PHASE3 §10.1) ─────────

  /**
   * POST /:id/messages — works in every status: appends the user entry + a pending instruction, then hands the message
   * to the run operator (SPEC-PHASE3 §11.1): an `operator_turn` entry follows (or the message waits behind the running
   * turn). When the run can't use the operator agent, a pending coordinator reply is added instead and the JSON
   * coordinator answers in the background with a notice. Resolves once that decision is made.
   */
  async postMessage(runId: string, body: unknown): Promise<ReinforceRun> {
    const entry = this.requireEntry(runId);
    if (!isPlainObject(body)) throw new HttpError(400, 'Request body must be a JSON object.');
    const text = messageText(body.text, 'text');
    const run = entry.run;
    if ((run.pendingInstructions?.length ?? 0) >= MAX_PENDING_INSTRUCTIONS) {
      throw new HttpError(409, `${MAX_PENDING_INSTRUCTIONS} instructions are already waiting for the run — wait until it picks them up.`);
    }
    const now = Date.now();
    // §14.1: "DERIVE AGAIN" re-runs the rule derivation — never a builder instruction, never an operator turn
    if (kindOf(run.config) === 'live' && isDeriveAgainMessage(text)) {
      const user = appendThreadEntry(run, { kind: 'user', text, appliedAt: now, appliedIn: 'Rule derivation' }, now);
      const reply = appendThreadEntry(run, { kind: 'coordinator', text: '', replyTo: user.id, configPatch: null, patchState: null, pending: true }, now);
      this.engine.publish(entry);
      this.queueDerivation(runId, reply.id);
      return this.store.get(runId)?.run ?? run;
    }
    const user = appendThreadEntry(run, { kind: 'user', text, appliedAt: null, appliedIn: null }, now);
    // a plain question is answered by the operator — it is not work for the next builder (the operator can still
    // queue or drop an instruction with run_control)
    if (!looksLikeQuestion(text)) addPendingInstruction(run, { id: user.id, text, at: now });
    this.engine.publish(entry);
    // §20: the operator brief says how to run the project (detected again — the builder may have changed it)
    await this.refreshRunPlan(runId);
    await this.operator.handle(runId, user.id, text);
    return this.store.get(runId)?.run ?? run;
  }

  // ───────── self-derived reward rules (SPEC-PHASE3 §14.1) ─────────

  /** Queues a rule derivation behind the run's coordinator replies (coordinatorIdle waits for it). */
  private queueDerivation(runId: string, replyEntryId: string | null): void {
    const previous = this.coordinatorQueues.get(runId) ?? Promise.resolve();
    const next: Promise<void> = previous
      .then(async () => {
        await this.deriveRulesForRun(runId, replyEntryId);
      })
      .catch((err) => {
        console.error(`[localclaude] reinforce rule derivation failed for run ${runId}:`, err);
        if (replyEntryId) this.settleReply(runId, replyEntryId, `I could not work out the reward rules: ${errorMessage(err)}`);
      });
    this.coordinatorQueues.set(runId, next);
    void next.finally(() => {
      if (this.coordinatorQueues.get(runId) === next) this.coordinatorQueues.delete(runId);
    });
  }

  /** Up to 3 recorded sample observations of a live run's workspace (the setup writes them), else none. */
  private async sampleObservations(run: ReinforceRun): Promise<unknown[]> {
    const cfg = run.config;
    if (!cfg.workspace || !cfg.live) return [];
    const out: unknown[] = [];
    try {
      const layout = liveLayout(cfg.workspace, cfg.live.runtime, cfg.live.policyDir);
      await scanLines(layout.samples, (line) => {
        try {
          out.push(JSON.parse(line));
        } catch {
          /* skip */
        }
        return out.length >= 3 ? false : undefined;
      });
    } catch {
      /* no samples yet */
    }
    return out;
  }

  /**
   * Derives (or re-derives) the reward rules of a live run from its objective, the run chat, the project folder and
   * recorded samples; applies them (source 'derived'), records `live.derivedRules`, posts the explanation as a
   * coordinator entry (filling `replyEntryId` when given) plus a `rules_derived` event, and hands the rules to an
   * active engine. Returns the derivation (null when the run is not live).
   */
  async deriveRulesForRun(runId: string, replyEntryId: string | null = null): Promise<DerivedRewardRules | null> {
    const entry = this.store.get(runId);
    if (!entry || kindOf(entry.run.config) !== 'live' || !entry.run.config.live) {
      if (replyEntryId) this.settleReply(runId, replyEntryId, 'Only LIVE runs have reward rules to work out.');
      return null;
    }
    const run = entry.run;
    const cfg = run.config;
    const settings = this.deps.getSettings();
    const said = (run.thread ?? [])
      .filter((e): e is Extract<RunThreadEntry, { kind: 'user' }> => e.kind === 'user' && !isDeriveAgainMessage(e.text))
      .map((e) => e.text.trim())
      .filter(Boolean)
      .slice(-12);
    const model = judgeModelOf(cfg) || (settings.defaultCodeModel ?? '');
    const derived = await deriveRewardRules({
      objective: cfg.live!.objective,
      userText: [cfg.live!.objective, cfg.goal, ...said].filter(Boolean).join('\n'),
      workspace: cfg.workspace,
      feedSamples: await this.sampleObservations(run),
      ollama: this.tryOllama(),
      model,
      keepAlive: settings.keepAlive,
      signal: AbortSignal.any([this.shutdownController.signal, AbortSignal.timeout(this.deps.draftTimeoutMs ?? DEFAULT_DRAFT_TIMEOUT_MS)]),
      currentRules: cfg.live!.rewardRules.length ? cfg.live!.rewardRules : undefined,
    });
    const current = this.store.get(runId);
    if (!current || kindOf(current.run.config) !== 'live' || !current.run.config.live) return derived;
    this.applyDerivedRules(current, derived, replyEntryId);
    if (this.liveActive(runId)) {
      try {
        await this.live.updateRules(runId, derived.rules);
      } catch (err) {
        appendEvent(current.run, 'error', `The live engine could not take the derived reward rules: ${errorMessage(err)}`);
        this.engine.publish(current);
      }
    }
    return derived;
  }

  /** Sets derived rules on a run and posts the coordinator explanation + `rules_derived` event. */
  private applyDerivedRules(entry: StoredRun, derived: DerivedRewardRules, replyEntryId: string | null): void {
    const run = entry.run;
    const now = Date.now();
    const before = run.config.live!;
    run.config = { ...run.config, live: { ...run.config.live!, rewardRules: derived.rules } };
    run.live ??= initialLiveState();
    // §19: asked for in the run chat (DERIVE AGAIN) or worked out automatically for a draft
    logBaseChanges(run, baseChangesBetween(before, run.config.live!, replyEntryId ? BASE_BY_RUN_CHAT : BASE_BY_DRAFT), now);
    run.live.derivedRules = { at: now, explanation: derived.explanation, sources: derived.sources, model: derived.model ?? '' };
    const text = `${derived.explanation}\n\n**Reward rules**\n${describeDerivedRules(derived.rules)}\n\nEdit them freely in SETTINGS, or say "change the rules …".`;
    const reply = replyEntryId ? findThreadEntry(run, replyEntryId, 'coordinator') : undefined;
    if (reply) {
      delete reply.pending;
      reply.text = text;
    } else {
      appendThreadEntry(run, { kind: 'coordinator', text, replyTo: null, configPatch: null, patchState: null }, now);
    }
    appendEvent(
      run,
      'rules_derived',
      `Derived ${derived.rules.length} reward rules from ${derived.sources.length ? derived.sources.slice(0, 5).join(', ') : 'the objective'}${derived.model ? ` (${derived.model})` : ' (defaults — no model answer)'}: ${derived.rules.map((r) => `${r.sign} ${r.description}`).join('; ')}`,
      now,
    );
    this.engine.publish(entry);
  }

  /** The JSON coordinator answers a chat message (no operator agent available); `notice` is appended to the reply. */
  private answerWithCoordinator(runId: string, userEntryId: string, notice: string | null): void {
    const entry = this.store.get(runId);
    if (!entry) return;
    const reply = appendThreadEntry(entry.run, { kind: 'coordinator', text: '', replyTo: userEntryId, configPatch: null, patchState: null, pending: true });
    this.engine.publish(entry);
    this.queueCoordinator(runId, userEntryId, reply.id, notice);
  }

  /** POST /:id/operator/stop — aborts the running operator turn (never the run itself). */
  stopOperator(runId: string): ReinforceRun {
    const entry = this.requireEntry(runId);
    this.operator.stop(runId);
    return entry.run;
  }

  /** Resolves once the run (or every run) has no running or queued operator turn. */
  operatorIdle(runId?: string): Promise<void> {
    return this.operator.idle(runId);
  }

  /** POST /:id/messages/:entryId/apply — applies a proposed settings change (re-validated for the current state). */
  async applyProposal(runId: string, entryId: string): Promise<ReinforceRun> {
    const entry = this.requireEntry(runId);
    const reply = findThreadEntry(entry.run, entryId, 'coordinator');
    if (!reply) throw new HttpError(404, 'Message not found.');
    if (reply.patchState === 'applied') return entry.run;
    if (reply.patchState !== 'proposed' || !reply.configPatch) throw new HttpError(409, 'There is no proposed change to apply.');
    const mode = this.patchMode(entry);
    const evaluation = evaluateConfigPatch(entry.run.config, reply.configPatch, { mode, settings: this.deps.getSettings(), allowKindChange: mode === 'draft' });
    if (evaluation.error) throw new HttpError(400, evaluation.error);
    if (evaluation.refused.length) throw new ConfigRefusedError(refusalMessage(evaluation.refused, mode), evaluation.refused);
    reply.patchState = 'applied';
    if (evaluation.next && evaluation.fields.length) {
      this.applyConfigChange(entry, evaluation.next, evaluation.fields, mode, BASE_BY_RUN_CHAT);
      await this.afterConfigChange(runId, evaluation.fields);
    } else {
      this.engine.publish(entry);
    }
    return this.requireEntry(runId).run;
  }

  /** POST /:id/messages/:entryId/dismiss — declines a proposed settings change. */
  dismissProposal(runId: string, entryId: string): ReinforceRun {
    const entry = this.requireEntry(runId);
    const reply = findThreadEntry(entry.run, entryId, 'coordinator');
    if (!reply) throw new HttpError(404, 'Message not found.');
    if (reply.patchState === 'dismissed') return entry.run;
    if (reply.patchState !== 'proposed') throw new HttpError(409, 'There is no proposed change to dismiss.');
    reply.patchState = 'dismissed';
    this.engine.publish(entry);
    return entry.run;
  }

  /** Resolves once every queued coordinator reply (of one run, or of all runs) is finished. */
  async coordinatorIdle(runId?: string): Promise<void> {
    for (;;) {
      const pending = runId ? [this.coordinatorQueues.get(runId)].filter((p): p is Promise<void> => Boolean(p)) : [...this.coordinatorQueues.values()];
      if (!pending.length) return;
      await Promise.allSettled(pending);
      await new Promise<void>((resolve) => setImmediate(resolve));
    }
  }

  private queueCoordinator(runId: string, userEntryId: string, replyEntryId: string, notice: string | null = null): void {
    const previous = this.coordinatorQueues.get(runId) ?? Promise.resolve();
    const next = previous
      .then(() => this.coordinate(runId, userEntryId, replyEntryId, notice))
      .catch((err) => {
        console.error(`[localclaude] reinforce coordinator failed for run ${runId}:`, err);
        this.settleReply(runId, replyEntryId, `Something went wrong while answering: ${errorMessage(err)}`);
      });
    this.coordinatorQueues.set(runId, next);
    void next.finally(() => {
      if (this.coordinatorQueues.get(runId) === next) this.coordinatorQueues.delete(runId);
    });
  }

  /** Fills a still-pending coordinator reply with `text` (when nothing else did). */
  private settleReply(runId: string, replyEntryId: string, text: string): void {
    const entry = this.store.get(runId);
    const reply = entry ? findThreadEntry(entry.run, replyEntryId, 'coordinator') : undefined;
    if (!entry || !reply || reply.pending !== true) return;
    delete reply.pending;
    reply.text = text;
    this.engine.publish(entry);
  }

  private async modelNames(ollama: OllamaClient): Promise<string[]> {
    try {
      return (await ollama.listModels()).map((m) => m.name);
    } catch {
      return [];
    }
  }

  /** Removes model names the coordinator invented (only when the installed list is known). */
  private dropUnknownModels(patch: Record<string, unknown>, models: readonly string[]): { patch: Record<string, unknown> | null; unknown: string[] } {
    if (!models.length) return { patch, unknown: [] };
    const known = new Set(models.map((m) => m.toLowerCase()));
    const isKnown = (name: string) => known.has(name.toLowerCase()) || known.has(`${name.toLowerCase()}:latest`);
    const unknown: string[] = [];
    const copy: Record<string, unknown> = { ...patch };
    for (const key of ['builderModel', 'judgeModel']) {
      const v = copy[key];
      if (typeof v === 'string' && v.trim() && !isKnown(v.trim())) {
        unknown.push(v.trim());
        delete copy[key];
      }
    }
    if (isPlainObject(copy.live) && typeof copy.live.policyModel === 'string' && copy.live.policyModel.trim() && !isKnown(copy.live.policyModel.trim())) {
      unknown.push(copy.live.policyModel.trim());
      const { policyModel: _dropped, ...rest } = copy.live;
      copy.live = rest;
    }
    return { patch: Object.keys(copy).length ? copy : null, unknown };
  }

  private trackController(runId: string, controller: AbortController): () => void {
    let set = this.coordinatorControllers.get(runId);
    if (!set) {
      set = new Set();
      this.coordinatorControllers.set(runId, set);
    }
    set.add(controller);
    return () => {
      const current = this.coordinatorControllers.get(runId);
      current?.delete(controller);
      if (current && !current.size) this.coordinatorControllers.delete(runId);
    };
  }

  /** One coordinator reply: model call, settings change (applied or proposed), instruction update, follow-ups. */
  private async coordinate(runId: string, userEntryId: string, replyEntryId: string, notice: string | null = null): Promise<void> {
    const noticeText = notice ? `_${notice}_` : '';
    const first = this.store.get(runId);
    if (!first) return;
    if (this.shutdownController.signal.aborted) {
      this.settleReply(runId, replyEntryId, INTERRUPTED_COORDINATOR_TEXT);
      return;
    }
    const message = findThreadEntry(first.run, userEntryId, 'user')?.text ?? '';
    const settings = this.deps.getSettings();
    const model = coordinatorModelOf(first.run.config, settings);
    const controller = new AbortController();
    const untrack = this.trackController(runId, controller);
    const onShutdown = () => controller.abort();
    this.shutdownController.signal.addEventListener('abort', onShutdown, { once: true });
    const timer = setTimeout(() => controller.abort(), this.deps.coordinatorTimeoutMs ?? DEFAULT_COORDINATOR_TIMEOUT_MS);
    timer.unref?.();
    let decision: CoordinatorDecision | null = null;
    let failure = '';
    let models: string[] = [];
    try {
      if (!model) throw new Error('no model is selected for this run');
      const ollama = this.deps.getOllama();
      models = await this.modelNames(ollama);
      decision = await callCoordinator({
        ollama,
        model,
        settings,
        signal: controller.signal,
        run: first.run,
        message,
        mode: this.patchMode(first),
        exclude: new Set([userEntryId, replyEntryId]),
        models,
      });
    } catch (err) {
      failure = this.shutdownController.signal.aborted ? 'shutdown' : controller.signal.aborted ? 'it took too long' : errorMessage(err);
    } finally {
      clearTimeout(timer);
      this.shutdownController.signal.removeEventListener('abort', onShutdown);
      untrack();
    }

    const entry = this.store.get(runId);
    const reply = entry ? findThreadEntry(entry.run, replyEntryId, 'coordinator') : undefined;
    if (!entry || !reply) return;
    const run = entry.run;
    const stillPending = (run.pendingInstructions ?? []).some((p) => p.id === userEntryId);
    if (!decision) {
      if (failure === 'shutdown') {
        this.settleReply(runId, replyEntryId, INTERRUPTED_COORDINATOR_TEXT);
        return;
      }
      this.settleReply(
        runId,
        replyEntryId,
        `I couldn't get an answer from the coordinator model${model ? ` (${model})` : ''}: ${failure}.\n\n${
          stillPending ? `Your message is kept as written and will be passed to the ${nextWorkLabel(run)}.` : 'Your message was passed to the run as written.'
        }${noticeText ? `\n\n${noticeText}` : ''}`,
      );
      return;
    }

    const parts: string[] = [decision.reply.trim()];
    const mode = this.patchMode(entry);
    let appliedFields: string[] = [];
    let patch = decision.configPatch;
    if (patch) {
      const checked = this.dropUnknownModels(patch, models);
      if (checked.unknown.length) {
        parts.push(`I don't see ${checked.unknown.map((n) => `\`${n}\``).join(', ')} among the installed models, so the model settings stay as they are.`);
      }
      patch = checked.patch;
    }
    if (patch) {
      const evaluation = evaluateConfigPatch(run.config, patch, { mode, settings, allowKindChange: mode === 'draft' });
      if (evaluation.refused.length) parts.push(refusalMessage(evaluation.refused, mode));
      if (evaluation.error) parts.push(`I could not change the settings: ${evaluation.error}`);
      if (evaluation.patch && evaluation.next) {
        reply.configPatch = evaluation.patch;
        const lines = evaluation.fields.map((f) => `- ${describeFieldChange(f, run.config, evaluation.next!)}`);
        if (decision.needsConfirmation || evaluation.confirmations.length) {
          reply.patchState = 'proposed';
          parts.push([`**Proposed change** — press APPLY to use it or DISMISS to keep the current settings:`, ...lines, ...evaluation.confirmations.map((r) => `- Note: ${r}`)].join('\n'));
        } else {
          reply.patchState = 'applied';
          parts.push([`**Changed:**`, ...lines].join('\n'));
          appliedFields = evaluation.fields;
          this.applyConfigChange(entry, evaluation.next, evaluation.fields, mode, BASE_BY_RUN_CHAT);
        }
      }
    }

    if (decision.instruction) {
      const pending = (run.pendingInstructions ?? []).find((p) => p.id === userEntryId);
      if (pending) pending.text = decision.instruction;
    } else if (stillPending) {
      dropPendingInstruction(run, userEntryId, entry.engine.thread);
    }

    if (decision.instruction && isFinishedStatus(run.status) && !/start again/i.test(decision.reply)) {
      parts.push(
        kindOf(run.config) === 'live'
          ? 'The run has finished — press **START AGAIN** to continue with the champion policy and this instruction.'
          : 'The run has finished — press **START AGAIN** to continue from the best version with this instruction.',
      );
    }
    this.engine.publish(entry);

    // Follow-ups that wait for other parts of the app; the reply stays pending until they are done.
    if (appliedFields.length) await this.afterConfigChange(runId, appliedFields);
    if (appliedFields.includes('workspace')) {
      const note = await this.suggestChecksForDraft(runId);
      if (note) parts.push(note);
      const envNote = await this.detectEnvironmentForDraft(runId);
      if (envNote) parts.push(envNote);
    }
    if (decision.learnNow && decision.instruction) {
      const current = this.store.get(runId);
      if (current && kindOf(current.run.config) === 'live') {
        if (this.liveActive(runId)) {
          try {
            await this.live.learnNow(runId);
            parts.push('Starting an improvement cycle now.');
          } catch (err) {
            parts.push(`I could not start an improvement cycle right now: ${errorMessage(err)} The instruction waits for the next cycle.`);
          }
        } else {
          parts.push('The run is not active — the instruction will be used in the first improvement cycle after you start it.');
        }
      }
    }

    const final = this.store.get(runId);
    const finalReply = final ? findThreadEntry(final.run, replyEntryId, 'coordinator') : undefined;
    if (!final || !finalReply) return;
    if (final.run.status === 'draft') {
      const needs = missingEssentials(final.run.config);
      if (needs.length) parts.push(`**Before it can start:**\n${needs.map((n) => `- ${n}`).join('\n')}`);
    }
    if (noticeText) parts.push(noticeText);
    finalReply.text = parts.filter(Boolean).join('\n\n');
    if (final !== entry) {
      finalReply.configPatch = reply.configPatch;
      finalReply.patchState = reply.patchState;
    }
    delete finalReply.pending;
    this.engine.publish(final);
  }

  /** A goal draft that just got its folder: replace the placeholder check with suggestions for that folder. */
  private async suggestChecksForDraft(runId: string): Promise<string | null> {
    const entry = this.store.get(runId);
    if (!entry) return null;
    const cfg = entry.run.config;
    if (entry.run.status !== 'draft' || kindOf(cfg) !== 'goal' || !cfg.workspace || !isPlaceholderCheckList(cfg.checks)) return null;
    const suggestion = await this.suggestFor(cfg.workspace, cfg.goal, coordinatorModelOf(cfg, this.deps.getSettings()));
    const current = this.store.get(runId);
    if (!suggestion?.checks.length || !current) return null;
    const before = current.run.config;
    if (current.run.status !== 'draft' || !isPlaceholderCheckList(before.checks) || !sameWorkspace(before.workspace, cfg.workspace)) return null;
    const next: ReinforceConfig = {
      ...before,
      checks: suggestion.checks,
      appStartCommand: before.appStartCommand ?? suggestion.appStartCommand,
      appUrl: before.appUrl ?? suggestion.appUrl,
      appReadyPattern: before.appReadyPattern ?? suggestion.appReadyPattern,
      successCriteria: before.successCriteria || suggestion.successCriteria,
    };
    const fields = changedConfigFields(before, next);
    if (!fields.length) return null;
    this.applyConfigChange(current, next, fields, 'draft', BASE_BY_DRAFT);
    const labels = suggestion.checks.map((c) => c.label).join(', ');
    return `I looked at the folder and set up ${suggestion.checks.length} check${suggestion.checks.length === 1 ? '' : 's'}: ${labels}.`;
  }

  /** A draft that just got its folder and has no environment yet: use the processes documented in that folder. */
  private async detectEnvironmentForDraft(runId: string): Promise<string | null> {
    const entry = this.store.get(runId);
    if (!entry || entry.run.status !== 'draft' || !entry.run.config.workspace || entry.run.config.environment?.length) return null;
    const workspace = entry.run.config.workspace;
    const detected = await detectEnvironment(workspace).catch(() => []);
    const current = this.store.get(runId);
    if (!current || current.run.status !== 'draft' || current.run.config.environment?.length || !sameWorkspace(current.run.config.workspace, workspace)) return null;
    const before = current.run.config;
    const usable = detected.filter((p) => !(kindOf(before) === 'goal' && before.appStartCommand && p.command === before.appStartCommand));
    if (!usable.length) return null;
    const next: ReinforceConfig = { ...before, environment: usable };
    this.applyConfigChange(current, next, ['environment'], 'draft', BASE_BY_DRAFT);
    return `I found how to start the environment in the folder: ${environmentSummary(usable)}. It is started before the run and kept running while the run is active.`;
  }

  // ───────── managed environment (SPEC-PHASE3 §11.2) ─────────

  /** The manager's states, else the stored ones. */
  private environmentStates(run: ReinforceRun): EnvironmentProcessState[] {
    try {
      const states = this.environment.status(run.id);
      if (states.length) return states;
    } catch {
      /* fall back to the stored states */
    }
    return run.environment ?? [];
  }

  /** EnvironmentManagerDeps.onChange: store the states, add a thread event, persist + broadcast. */
  private onEnvironmentChange(runId: string, states: EnvironmentProcessState[], event: EnvironmentEvent | null): void {
    const entry = this.store.get(runId);
    if (!entry) return;
    entry.run.environment = states.map((s) => ({ ...s }));
    if (event && event.text.trim()) {
      // §14.2: rebuilds get their own thread event; a failed build is an error (the old process keeps running)
      const kind: RunThreadEvent =
        event.kind === 'crashed' || event.kind === 'failed' || event.kind === 'build_failed' ? 'error' : event.kind === 'rebuilt' ? 'rebuilt' : 'phase';
      appendEvent(entry.run, kind, event.text);
    }
    this.engine.publish(entry);
  }

  /** §14.2: the environment processes whose code changed since they started (refreshes the stored states). */
  private async refreshCodeChanged(run: ReinforceRun): Promise<Map<string, number>> {
    const changed = new Map<string, number>();
    for (const spec of run.config.environment ?? []) {
      try {
        const report = await this.environment.codeChangedSince(run, spec, { exclude: this.codeChangeExcludes(run) });
        if (report.count > 0) changed.set(spec.id, report.count);
      } catch {
        /* the manager reports what it can */
      }
    }
    return changed;
  }

  /** Workspace-relative folders never counted as changed code: the live folder and a custom policy folder (§14.2). */
  private codeChangeExcludes(run: ReinforceRun): string[] {
    const out = ['.localclaude'];
    const dir = run.config.live?.policyDir;
    if (dir) out.push(dir);
    return out;
  }

  private rebuildSummary(reports: readonly RebuildReport[]): string {
    if (!reports.length) return 'No environment process was checked.';
    return reports
      .map((r) => {
        switch (r.action) {
          case 'unchanged':
            return `${r.name}: no code changed since it started.`;
          case 'rebuilt':
            return `${r.name}: rebuilt and restarted to load ${r.changedCount} changed file${r.changedCount === 1 ? '' : 's'} (${r.changedFiles.slice(0, 3).join(', ')}${r.changedCount > 3 ? ', …' : ''}).`;
          case 'restarted':
            return `${r.name}: restarted to load ${r.changedCount} changed file${r.changedCount === 1 ? '' : 's'} (${r.changedFiles.slice(0, 3).join(', ')}${r.changedCount > 3 ? ', …' : ''}) — no build command declared.`;
          case 'hot_reload':
            return `${r.name}: ${r.changedCount} changed file${r.changedCount === 1 ? '' : 's'} — it reloads code by itself (hotReload), not restarted.`;
          case 'external':
            return `${r.name}: runs outside Somnus AI DevTool and may be running old code (${r.changedCount} changed file${r.changedCount === 1 ? '' : 's'}) — restart it where it was started.`;
          case 'build_failed':
            return `${r.name}: the build failed (${r.error ?? 'unknown error'}) — it keeps running on the old code.${r.outputTail ? `\n\`\`\`\n${r.outputTail}\n\`\`\`` : ''}`;
          default:
            return `${r.name}: not running here — start it with {"action": "start"}.`;
        }
      })
      .join('\n');
  }

  private requireEnvironmentProcess(entry: StoredRun, processId: string | null): void {
    const specs = entry.run.config.environment ?? [];
    if (!specs.length) throw new HttpError(409, 'This run has no environment processes. Define them first (SETTINGS → Environment).');
    if (processId !== null && !specs.some((p) => p.id === processId)) {
      throw new HttpError(404, `There is no environment process "${processId}". Known: ${specs.map((p) => p.id).join(', ')}.`);
    }
  }

  /**
   * POST /:id/environment/:action — start | stop | restart one process (processId) or all; `rebuild` (§14.2) runs
   * the buildCommand and restarts only the processes whose code changed since they started.
   */
  async environmentAction(runId: string, action: string, body: unknown): Promise<ReinforceRun> {
    const entry = this.requireEntry(runId);
    if (!ENVIRONMENT_ACTIONS.has(action)) throw new HttpError(404, 'Unknown environment action (use start, stop, restart or rebuild).');
    const raw = isPlainObject(body) ? body.processId : undefined;
    if (raw !== undefined && raw !== null && typeof raw !== 'string') throw new HttpError(400, 'processId must be a string.');
    const processId = typeof raw === 'string' && raw.trim() ? raw.trim() : null;
    this.requireEnvironmentProcess(entry, processId);
    const run = entry.run;
    if (action === 'start') await this.environment.start(run, processId ?? undefined);
    else if (action === 'restart') await this.environment.restart(run, processId ?? undefined);
    else if (action === 'rebuild') await this.environment.rebuildIfChanged(run, { reason: 'requested by the user', processId, exclude: this.codeChangeExcludes(run) });
    else await this.environment.stop(runId, processId ? { includeKeepRunning: true, processId } : { includeKeepRunning: true });
    return this.requireEntry(runId).run;
  }

  /** GET /:id/environment/logs — console output of one environment process. */
  environmentLogs(runId: string, processId: unknown, tailLines: number): { output: string } {
    const entry = this.requireEntry(runId);
    if (typeof processId !== 'string' || !processId.trim()) throw new HttpError(400, 'processId is required.');
    const id = processId.trim();
    const known = (entry.run.config.environment ?? []).some((p) => p.id === id) || this.environmentStates(entry.run).some((s) => s.id === id);
    if (!known) throw new HttpError(404, `There is no environment process "${id}".`);
    return { output: this.environment.logs(runId, id, tailLines) };
  }

  // ───────── how to run the project (SPEC-PHASE3 §20) ─────────

  /**
   * Detects how to run the run's project and stores it as `run.runPlan` (published only when it changed). Never
   * throws; null when the run is gone or has no folder (a stored plan is then cleared). `publish: false` only sets the
   * field (start: the engine publishes the run itself — an earlier publish would let the thread sync see the run
   * still paused and add stray paused / resumed events).
   */
  async refreshRunPlan(runId: string, opts: { publish?: boolean } = {}): Promise<ProjectRunPlan | null> {
    const publish = (entry: StoredRun) => {
      if (opts.publish !== false) this.engine.publish(entry);
    };
    const entry = this.store.get(runId);
    if (!entry) return null;
    const workspace = entry.run.config.workspace;
    if (!workspace) {
      if (entry.run.runPlan) {
        entry.run.runPlan = null;
        publish(entry);
      }
      return null;
    }
    let plan: ProjectRunPlan;
    try {
      plan = await detectProject(workspace);
    } catch (err) {
      console.error(`[localclaude] reinforce run ${runId}: project detection failed:`, errorMessage(err));
      return entry.run.runPlan ?? null;
    }
    const current = this.store.get(runId);
    if (!current || !sameWorkspace(current.run.config.workspace, workspace)) return plan;
    if (!samePlan(current.run.runPlan, plan)) {
      current.run.runPlan = plan;
      publish(current);
    }
    return plan;
  }

  /** GET /:id/run-plan — detects (again) how to run the project, stores and returns it. */
  async runPlan(runId: string): Promise<ProjectRunPlan> {
    this.requireEntry(runId);
    return (await this.refreshRunPlan(runId)) ?? emptyPlan(NO_FOLDER_PLAN_SUMMARY);
  }

  /** The command guard (tools/commandGuard.ts) — or the injected one. Null = the command may run. */
  private guardCommand(command: string): Promise<string | null> {
    return this.deps.guardCommand ? this.deps.guardCommand(command) : defaultGuardCommand(command, this.deps.getSettings());
  }

  /**
   * POST /:id/run-project `{ mode?, command? }` and the operator's run_project: runs the project as detected (or
   * `command`). auto = background for a server, once for a program that exits; a static page only reports its file
   * URL. background → a managed environment process (CONSOLES) that is started and waited for; once → the command runs
   * in the folder (120 s, through the command guard) and the exit code + output tail come back. Refused (409) while a
   * GOAL run builds / evaluates (its engine starts the app itself for the checks). Every outcome is a thread event.
   */
  async runProject(runId: string, body: unknown): Promise<ProjectRunResult> {
    const entry = this.requireEntry(runId);
    if (body !== undefined && body !== null && !isPlainObject(body)) throw new HttpError(400, 'Request body must be a JSON object.');
    const b = isPlainObject(body) ? body : {};
    let mode: ProjectRunMode = 'auto';
    if (b.mode !== undefined && b.mode !== null && b.mode !== '') {
      if (typeof b.mode !== 'string' || !PROJECT_RUN_MODES.includes(b.mode as ProjectRunMode)) {
        throw new HttpError(400, 'mode must be "auto", "background" or "once".');
      }
      mode = b.mode as ProjectRunMode;
    }
    let command: string | null = null;
    if (b.command !== undefined && b.command !== null) {
      if (typeof b.command !== 'string') throw new HttpError(400, 'command must be a string.');
      const t = b.command.trim();
      if (/[\r\n]/.test(t)) throw new HttpError(400, 'command must be a single line.');
      if (t.length > REINFORCE_LIMITS.maxCommandChars) throw new HttpError(400, `command is too long (at most ${REINFORCE_LIMITS.maxCommandChars} characters).`);
      command = t || null;
    }
    if (!entry.run.config.workspace) throw new HttpError(409, 'The run has no project folder yet — choose one first (SETTINGS → Project folder).');
    this.assertProjectRunAllowed(entry);
    if (this.projectRunsBusy.has(runId)) throw new HttpError(409, 'The project is already being started — wait a moment.');
    this.projectRunsBusy.add(runId);
    try {
      return await this.executeProjectRun(runId, mode, command);
    } finally {
      this.projectRunsBusy.delete(runId);
    }
  }

  /** 409 while a GOAL run is building / evaluating — its engine starts the app itself for its checks. */
  private assertProjectRunAllowed(entry: StoredRun): void {
    if (this.kind(entry) !== 'goal' || !this.isRunning(entry) || entry.run.phase === 'paused' || entry.run.phase === 'done') return;
    throw new HttpError(
      409,
      'The run is building and checking the project right now — it starts the app itself for its checks. Pause the run (or wait until it finishes), then run the project.',
    );
  }

  private projectRunResult(runId: string, result: ProjectRunResult, event: { ok: boolean; text: string }): ProjectRunResult {
    const entry = this.store.get(runId);
    if (entry) {
      appendEvent(entry.run, event.ok ? 'phase' : 'error', event.text);
      this.engine.publish(entry);
    }
    return result;
  }

  private async executeProjectRun(runId: string, mode: ProjectRunMode, override: string | null): Promise<ProjectRunResult> {
    const plan = (await this.refreshRunPlan(runId)) ?? emptyPlan(NO_FOLDER_PLAN_SUMMARY);
    const entry = this.requireEntry(runId);
    const workspace = entry.run.config.workspace;
    const command = override ?? plan.run;
    const base: ProjectRunResult = { ok: false, detail: '', url: null, output: null, processId: null, plan };
    if (!command) {
      if (plan.kind === 'static' && plan.url) {
        return this.projectRunResult(
          runId,
          { ...base, ok: true, url: plan.url, detail: `It is a static page — nothing to start. Open ${plan.url} in the browser.` },
          { ok: true, text: `Ran the project: static page → ${plan.url}` },
        );
      }
      const why = plan.kind === 'unknown' ? plan.summary : `No run command was found (${plan.summary}).`;
      return this.projectRunResult(
        runId,
        { ...base, detail: `Nothing to run yet: ${why} Tell me the command (e.g. "npm start" or "python main.py") or let the builder add one.` },
        { ok: true, text: `Could not run the project: ${why}` },
      );
    }
    const background =
      mode === 'background' ||
      (mode === 'auto' && (override !== null && !sameCommandText(override, plan.run ?? '') ? looksLikeServerCommand(override) : plan.kind === 'server'));
    const blocked = await this.guardCommand(command);
    if (blocked) {
      return this.projectRunResult(runId, { ...base, detail: `\`${command}\` was not run: ${blocked}` }, { ok: false, text: `Ran the project: \`${command}\` was not run — ${blocked}` });
    }
    const settings = this.deps.getSettings();
    // a Node project whose dependencies were never installed: install them first (like a developer would)
    let installNote = '';
    if (plan.install && plan.stack[0] === 'node' && /^(?:npm|pnpm|yarn|bun|npx|node)\b/i.test(command) && !fs.existsSync(path.join(workspace, 'node_modules'))) {
      const installBlocked = await this.guardCommand(plan.install);
      if (!installBlocked) {
        const timeoutMs = this.deps.projectInstallTimeoutMs ?? PROJECT_INSTALL_TIMEOUT_MS;
        const r = await execShellCommand({ command: plan.install, cwd: workspace, shell: settings.shell, timeoutMs, signal: this.shutdownController.signal });
        if (r.timedOut || r.exitCode !== 0) {
          const how = r.timedOut ? `did not finish within ${Math.round(timeoutMs / 60_000)} min` : r.exitCode === null ? `could not run${r.spawnError ? ` (${r.spawnError})` : ''}` : `exited with code ${r.exitCode}`;
          return this.projectRunResult(
            runId,
            { ...base, detail: `Installing the dependencies first (\`${plan.install}\`) ${how}, so \`${command}\` was not started.`, output: tailText(r.output, PROJECT_OUTPUT_BYTES) || null },
            { ok: false, text: `Ran the project: \`${plan.install}\` ${how}${lastLine(r.output) ? `: ${lastLine(r.output)}` : ''}` },
          );
        }
        installNote = ` Installed the dependencies first (\`${plan.install}\`).`;
      }
    }
    return background ? this.runProjectInBackground(runId, plan, command, override, installNote) : this.runProjectOnce(runId, plan, command, installNote);
  }

  /** once: runs the command in the folder and reports the exit code + output tail. */
  private async runProjectOnce(runId: string, plan: ProjectRunPlan, command: string, installNote: string): Promise<ProjectRunResult> {
    const workspace = this.requireEntry(runId).run.config.workspace;
    const timeoutMs = this.deps.projectRunTimeoutMs ?? PROJECT_RUN_TIMEOUT_MS;
    const r = await execShellCommand({ command, cwd: workspace, shell: this.deps.getSettings().shell, timeoutMs, signal: this.shutdownController.signal });
    const output = tailText(r.output, PROJECT_OUTPUT_BYTES) || null;
    const ok = !r.timedOut && !r.aborted && r.exitCode === 0;
    let detail: string;
    let event: string;
    if (r.timedOut) {
      detail = `\`${command}\` did not finish within ${Math.round(timeoutMs / 1000)} s and was stopped. If it is a server, run it in the background instead.`;
      event = `Ran the project: \`${command}\` did not finish within ${Math.round(timeoutMs / 1000)} s (stopped)`;
    } else if (r.exitCode === null) {
      const why = r.aborted ? 'it was interrupted' : r.spawnError ? r.spawnError : r.signal ? `terminated by ${r.signal}` : 'unknown error';
      detail = `\`${command}\` could not run: ${why}.`;
      event = `Ran the project: \`${command}\` could not run — ${why}`;
    } else if (r.exitCode === 0) {
      detail = `\`${command}\` ran and exited with code 0.`;
      event = `Ran the project: \`${command}\` → exit code 0`;
    } else {
      detail = `\`${command}\` exited with code ${r.exitCode}.`;
      event = `Ran the project: \`${command}\` exited with code ${r.exitCode}${lastLine(r.output) ? `: ${lastLine(r.output)}` : ''}`;
      if (plan.install && /ModuleNotFoundError|No module named|Cannot find module|ERR_MODULE_NOT_FOUND/i.test(r.output)) {
        detail += ` A dependency is missing — install them first: \`${plan.install}\`.`;
      }
    }
    return this.projectRunResult(runId, { ok, detail: `${detail}${installNote}`, url: null, output, processId: null, plan }, { ok, text: event });
  }

  /** background: a managed environment process (reusing one with the same command / URL), started and waited for. */
  private async runProjectInBackground(runId: string, plan: ProjectRunPlan, command: string, override: string | null, installNote: string): Promise<ProjectRunResult> {
    const entry = this.requireEntry(runId);
    const run = entry.run;
    const workspace = run.config.workspace;
    const base: ProjectRunResult = { ok: false, detail: '', url: null, output: null, processId: null, plan };
    const detected = override === null || sameCommandText(override, plan.run ?? '');
    const explicitPort = portFromCommand(command);
    const url = explicitPort !== null ? `http://localhost:${explicitPort}` : detected && plan.kind === 'server' ? plan.url : null;
    const specs = run.config.environment ?? [];
    // a process the run already defines for the same command or the same port is started instead of a second copy
    const reuse = specs.find(
      (s) => !isProjectAppSpec(s) && ((!s.cwd && sameCommandText(s.command, command)) || (!!url && !!s.readyUrl && urlPort(s.readyUrl) === urlPort(url))),
    );
    let specId: string;
    if (reuse) {
      specId = reuse.id;
    } else {
      const takenByUser = specs.some((s) => s.id === PROJECT_APP_PROCESS_ID && !isProjectAppSpec(s));
      specId = takenByUser ? PROJECT_APP_FALLBACK_ID : PROJECT_APP_PROCESS_ID;
      const spec = {
        id: specId,
        name: PROJECT_APP_NAME,
        command,
        cwd: null,
        readyUrl: url,
        readyPattern: url && detected ? plan.readyPattern : null,
        readyTimeoutSeconds: this.deps.projectReadyTimeoutSeconds ?? PROJECT_READY_TIMEOUT_SECONDS,
        restartOnExit: false,
        keepRunningWhenPaused: true,
        buildCommand: null,
        hotReload: detected && plan.stack.some((s) => HOT_RELOAD_STACKS.has(s)),
      };
      const next = specs.some((s) => s.id === specId) ? specs.map((s) => (s.id === specId ? spec : s)) : [...specs, spec];
      let validated: EnvironmentProcessSpec[];
      try {
        validated = normalizeEnvironment(next, workspace);
      } catch (err) {
        return this.projectRunResult(runId, { ...base, detail: `\`${command}\` was not started: ${errorMessage(err)}` }, { ok: false, text: `Ran the project: \`${command}\` was not started — ${errorMessage(err)}` });
      }
      run.config = { ...run.config, environment: validated };
      this.engine.publish(entry);
    }

    try {
      await this.environment.start(this.requireEntry(runId).run, specId);
    } catch (err) {
      return this.projectRunResult(runId, { ...base, processId: specId, detail: `\`${command}\` was not started: ${errorMessage(err)}` }, { ok: false, text: `Ran the project: \`${command}\` was not started — ${errorMessage(err)}` });
    }
    const current = this.requireEntry(runId).run;
    const spec = (current.config.environment ?? []).find((s) => s.id === specId);
    const state = this.environmentStates(current).find((s) => s.id === specId);
    const readLogs = (lines: number) => {
      try {
        return this.environment.logs(runId, specId, lines);
      } catch {
        return '';
      }
    };
    if (!state || state.status !== 'ready') {
      const why = firstLine(state?.error) || `it is ${state?.status ?? 'not running'}`;
      const output = tailText(readLogs(60), PROJECT_OUTPUT_BYTES) || (state?.error ? tailText(state.error, PROJECT_OUTPUT_BYTES) : null);
      let detail = `\`${command}\` did not start: ${why}`;
      if (plan.install && output && /ModuleNotFoundError|No module named|Cannot find module|ERR_MODULE_NOT_FOUND|is not recognized/i.test(output)) {
        detail += ` Install the dependencies first: \`${plan.install}\`.`;
      }
      return this.projectRunResult(runId, { ...base, processId: specId, output, detail: `${detail}${installNote}` }, { ok: false, text: `Ran the project: \`${command}\` did not start — ${why}` });
    }
    const readyUrl = spec?.readyUrl ?? url;
    if (state.external) {
      const where = readyUrl ?? 'its address';
      return this.projectRunResult(
        runId,
        {
          ...base,
          ok: true,
          url: readyUrl,
          processId: specId,
          detail: `Something already answers at ${where}, so no second copy was started (it runs outside Somnus AI DevTool). If that is not this project, stop the other program and run it again.`,
        },
        { ok: true, text: `Ran the project: ${where} already answers — no second copy of \`${command}\` started` },
      );
    }
    // the URL the app printed wins (dev servers move to the next free port); a server without a known URL gets a moment to
    // print one — and a program that was only "ready" because it kept running for a moment may still exit
    let logs = readLogs(80);
    let printed = localUrlIn(logs);
    const stateNow = () => this.environmentStates(this.requireEntry(runId).run).find((s) => s.id === specId);
    if (!readyUrl && !printed) {
      const until = Date.now() + PROJECT_URL_LOG_WAIT_MS;
      while (!printed && Date.now() < until && stateNow()?.status === 'ready') {
        await new Promise<void>((resolve) => setTimeout(resolve, 250));
        logs = readLogs(80);
        printed = localUrlIn(logs);
      }
      const after = stateNow();
      if (after?.status !== 'ready') {
        const why = firstLine(after?.error) || `it is ${after?.status ?? 'not running'}`;
        const output = tailText(readLogs(60), PROJECT_OUTPUT_BYTES) || (after?.error ? tailText(after.error, PROJECT_OUTPUT_BYTES) : null);
        return this.projectRunResult(
          runId,
          { ...base, processId: specId, output, detail: `\`${command}\` did not keep running: ${why}${installNote} If it is a program that runs and exits, run it once instead.` },
          { ok: false, text: `Ran the project: \`${command}\` did not start — ${why}` },
        );
      }
    }
    let finalUrl = readyUrl;
    if (printed && (!readyUrl || urlPort(printed) !== urlPort(readyUrl))) finalUrl = printed;
    let note = '';
    if (finalUrl && !(await urlAnswers(finalUrl, readyUrl && finalUrl === readyUrl ? 3000 : PROJECT_URL_WAIT_MS))) {
      note = ` It does not answer at ${finalUrl} yet — check its console (CONSOLES → ${spec?.name ?? PROJECT_APP_NAME}).`;
    }
    const head = logs.replace(/\s+$/, '').split(/\r?\n/).slice(0, 30).join('\n');
    const output = head ? tailText(head, PROJECT_OUTPUT_BYTES) : null;
    const detail = finalUrl
      ? `Started \`${command}\` — it is running at ${finalUrl}.${note}${installNote}`
      : `Started \`${command}\` — it is running (no URL found in its output; see CONSOLES → ${spec?.name ?? PROJECT_APP_NAME}).${installNote}`;
    return this.projectRunResult(
      runId,
      { ...base, ok: true, url: finalUrl, output, processId: specId, detail },
      { ok: true, text: `Ran the project: \`${command}\`${finalUrl ? ` → ${finalUrl}` : ' (running, see CONSOLES)'}` },
    );
  }

  /**
   * §20: a GOAL run that starts stops the app RUN ▶ started and removes its environment process — the engine starts
   * the app itself for its checks and the copy would hold the port.
   */
  private async releaseProjectApp(runId: string): Promise<void> {
    const entry = this.store.get(runId);
    if (!entry || this.kind(entry) !== 'goal') return;
    const specs = entry.run.config.environment ?? [];
    const apps = specs.filter(isProjectAppSpec);
    if (!apps.length) return;
    let stopped = false;
    for (const app of apps) {
      const state = this.environmentStates(entry.run).find((s) => s.id === app.id);
      if (state && (state.status === 'ready' || state.status === 'starting') && !state.external) stopped = true;
      try {
        await this.environment.stop(runId, { includeKeepRunning: true, processId: app.id });
      } catch {
        /* it never ran here */
      }
    }
    const current = this.store.get(runId);
    if (!current) return;
    current.run.config = { ...current.run.config, environment: (current.run.config.environment ?? []).filter((s) => !isProjectAppSpec(s)) };
    if (stopped) appendEvent(current.run, 'phase', 'Stopped the app started with RUN ▶ — the run starts the app itself for its checks.');
    // not published here: the engine start right after publishes the run (an earlier publish of the still paused run
    // would let the thread sync add stray paused / resumed events)
  }

  /**
   * POST /new-folder `{ name?, goal? }` → `{ path }`: a new empty folder `<projectsRoot>/<slug>` (slug from the name or
   * the first words of the goal; ASCII, ≤ 40 characters; "-2", "-3" … when taken). Never writes outside the root.
   */
  async newFolder(body: unknown): Promise<{ path: string }> {
    if (body !== undefined && body !== null && !isPlainObject(body)) throw new HttpError(400, 'Request body must be a JSON object.');
    const b = isPlainObject(body) ? body : {};
    const textField = (value: unknown, field: string, max: number): string => {
      if (value === undefined || value === null) return '';
      if (typeof value !== 'string') throw new HttpError(400, `${field} must be a string.`);
      if (value.length > max) throw new HttpError(400, `${field} is too long (at most ${max} characters).`);
      return value.trim();
    };
    const name = textField(b.name, 'name', 200);
    const goal = textField(b.goal, 'goal', REINFORCE_LIMITS.maxTextChars);
    const slug = (name ? folderSlug(name) : '') || (goal ? goalFolderSlug(goal) : '') || 'project';
    const root = path.resolve(this.deps.projectsRoot ?? path.join(os.homedir(), 'Somnus Projects'));
    try {
      await fsp.mkdir(root, { recursive: true });
    } catch (err) {
      throw new HttpError(500, `Could not create ${root}: ${errorMessage(err)}`);
    }
    for (let n = 1; n <= 999; n++) {
      const candidate = path.join(root, n === 1 ? slug : `${slug}-${n}`);
      if (path.dirname(candidate) !== root || !isInside(root, candidate)) throw new HttpError(400, 'That folder name is not allowed.');
      try {
        await fsp.mkdir(candidate);
        return { path: candidate };
      } catch (err) {
        if ((err as NodeJS.ErrnoException).code === 'EEXIST') continue;
        throw new HttpError(500, `Could not create the folder: ${errorMessage(err)}`);
      }
    }
    throw new HttpError(409, `There are already too many "${slug}" folders — choose another name.`);
  }

  // ───────── run control tools (RunControlHost, SPEC-PHASE3 §11.1) ─────────

  runIdForSession(sessionId: string): string | null {
    const origin = this.deps.sessions.get(sessionId)?.origin;
    return origin?.kind === 'reinforce_operator' && this.store.has(origin.runId) ? origin.runId : null;
  }

  ownsRun(runId: string): boolean {
    return this.store.has(runId);
  }

  status(runId: string): RunControlResult {
    const run = this.requireEntry(runId).run;
    return {
      content: buildRunBrief(run, {
        states: this.environmentStates(run),
        logs: (processId) => this.environment.logs(runId, processId, 20),
        consoleLines: 20,
      }),
    };
  }

  async control(runId: string, action: RunControlAction, version: number | null): Promise<RunControlResult> {
    const before = this.requireEntry(runId).run.status;
    let done: string;
    switch (action) {
      case 'start':
        await this.start(runId);
        done = before === 'paused' ? 'Resumed the run' : isFinishedStatus(before) ? 'Started the run again' : before === 'running' ? 'The run is already running' : 'Started the run';
        break;
      case 'resume':
        await this.resume(runId);
        done = before === 'running' ? 'The run is already running' : 'Resumed the run';
        break;
      case 'pause':
        await this.pause(runId);
        done = 'Paused the run (a goal run finishes its current phase first)';
        break;
      case 'stop':
        await this.stop(runId);
        done = 'Stopped the run';
        break;
      case 'learn_now':
        await this.learnNow(runId);
        done = 'Started an improvement cycle';
        break;
      case 'promote':
        await this.promote(runId, { version });
        done = `Promoted v${version} to champion`;
        break;
      case 'rollback':
        await this.rollback(runId, { version });
        done = `Rolled back to v${version}`;
        break;
      case 'approve_reward':
        await this.approveReward(runId);
        done = 'Approved the reward function';
        break;
      case 'drop_instruction': {
        // the message being answered was a question / needs no builder work: it must not reach the next cycle
        const entry = this.requireEntry(runId);
        const pending = entry.run.pendingInstructions ?? [];
        const answering = this.operator.answering(runId);
        const target = (answering && pending.find((p) => p.id === answering)) ?? pending[pending.length - 1] ?? null;
        if (!target) {
          done = 'No instruction is waiting for the run';
          break;
        }
        dropPendingInstruction(entry.run, target.id, entry.engine.thread);
        this.engine.publish(entry);
        done = `Dropped the waiting instruction "${target.text.length > 80 ? `${target.text.slice(0, 79)}…` : target.text}" — it is answered here and not handed to the ${kindOf(entry.run.config) === 'live' ? 'next improvement cycle' : 'next iteration'}`;
        break;
      }
    }
    const run = this.requireEntry(runId).run;
    return { content: `${done}. Status: **${run.status}** · phase ${run.phase}${run.phaseDetail ? ` (${run.phaseDetail})` : ''}.` };
  }

  /**
   * run_config (and the operator's helpers that change settings). §19: while the base of a LIVE run is locked, base
   * fields in the patch (mission, round length, entries per round, base facts, reward rules) are not applied — each
   * becomes a proposal for the user (Base → Proposed changes, with `opts.reason`) and the rest of the patch applies.
   */
  async configure(runId: string, rawPatch: unknown, opts: { reason?: string | null } = {}): Promise<RunControlResult> {
    const entry = this.requireEntry(runId);
    if (!isPlainObject(rawPatch)) throw new HttpError(400, 'patch must be an object.');
    const patch: Record<string, unknown> = structuredClone(rawPatch);
    if (isPlainObject(patch.config)) Object.assign(patch, patch.config);
    delete patch.config;
    const forbidden = operatorForbiddenChanges(entry.run.config, patch);
    for (const f of forbidden.strip) {
      if (f.startsWith('live.') && isPlainObject(patch.live)) delete patch.live[f.slice(5)];
      else delete patch[f];
    }
    const proposals = this.proposeOperatorBaseChanges(entry, patch, opts.reason ?? null);
    const mode = this.patchMode(entry);
    const evaluation = evaluateConfigPatch(entry.run.config, patch, { mode, settings: this.deps.getSettings() });
    const lines: string[] = [];
    let applied = false;
    if (evaluation.next && evaluation.fields.length && !evaluation.error) {
      const before = entry.run.config;
      lines.push(`**Applied:**\n${evaluation.fields.map((f) => `- ${describeFieldChange(f, before, evaluation.next!)}`).join('\n')}`);
      if (mode === 'running') lines.push(kindOf(before) === 'live' ? '_Applies at the next step or improvement cycle._' : '_Applies at the next phase._');
      this.applyConfigChange(entry, evaluation.next, evaluation.fields, mode, BASE_BY_OPERATOR);
      await this.afterConfigChange(runId, evaluation.fields);
      applied = true;
    }
    if (proposals?.recorded.length) lines.push(`${BASE_LOCKED_NOTICE}\n${proposals.recorded.map((p) => `- ${p.summary}`).join('\n')}`);
    if (proposals?.unchanged.length) lines.push(`Already in the base (nothing to propose): ${proposals.unchanged.join(', ')}.`);
    if (proposals?.errors.length) lines.push(`**Not proposed** (invalid value): ${proposals.errors.join(' ')}`);
    if (evaluation.refused.length) lines.push(`**Refused** (${evaluation.refused.join(', ')}): ${refusalMessage(evaluation.refused, mode)}`);
    if (forbidden.reasons.length) lines.push(`**Not changed** (${forbidden.strip.join(', ')}): ${forbidden.reasons.join(' ')}`);
    if (evaluation.error) lines.push(`**Error:** ${evaluation.error}`);
    if (!lines.length) lines.push('Nothing changed — the values are already set.');
    const proposed = !!proposals?.recorded.length;
    return {
      content: lines.join('\n\n'),
      isError: !applied && !proposed && Boolean(evaluation.error || evaluation.refused.length || forbidden.strip.length || proposals?.errors.length),
    };
  }

  /**
   * §19: takes the base fields out of an operator patch while the run's base is locked and records each as a pending
   * proposal (validated like a settings change; an identical pending proposal is not repeated) with a thread event.
   * Null when the base is not locked or the patch has no base field.
   */
  private proposeOperatorBaseChanges(
    entry: StoredRun,
    patch: Record<string, unknown>,
    reason: string | null,
  ): { recorded: BaseProposal[]; unchanged: string[]; errors: string[] } | null {
    const run = entry.run;
    const cfg = run.config.live;
    if (kindOf(run.config) !== 'live' || !cfg || !isPlainObject(patch.live) || !isBaseLocked(cfg)) return null;
    const live = patch.live;
    const requested = BASE_FIELDS.filter((f) => live[f] !== undefined);
    if (!requested.length) return null;
    const state = (run.live ??= initialLiveState());
    const now = Date.now();
    const why = reason?.trim() || 'The run operator wants this change.';
    const out = { recorded: [] as BaseProposal[], unchanged: [] as string[], errors: [] as string[] };
    for (const field of requested) {
      const raw = live[field];
      delete live[field];
      const label = BASE_FIELD_LABELS[field];
      let value: unknown;
      try {
        value = baseValue(normalizeLiveConfig({ [field]: raw }, cfg), field);
      } catch (err) {
        out.errors.push(`${label}: ${errorMessage(err)}`);
        continue;
      }
      const known = new Set((state.baseProposals ?? []).map((p) => p.id));
      const summary = `${label}: ${describeBaseValue(field, baseValue(cfg, field))} → ${describeBaseValue(field, value)}`;
      const proposal = proposeBaseChange(run, { by: BASE_BY_OPERATOR, field, proposed: value, summary, reason: why }, now);
      if (!proposal) {
        out.unchanged.push(label);
        continue;
      }
      out.recorded.push(proposal);
      if (!known.has(proposal.id)) appendEvent(run, 'phase', `Proposed base change (${BASE_BY_OPERATOR}): ${proposal.summary}`, now);
    }
    if (!Object.keys(live).length) delete patch.live;
    if (out.recorded.length) this.engine.publish(entry);
    return out;
  }

  private environmentStatusText(runId: string): string {
    const run = this.requireEntry(runId).run;
    const specs = run.config.environment ?? [];
    if (!specs.length) return 'No environment processes are defined. Use action "define" to add them.';
    const states = new Map(this.environmentStates(run).map((s) => [s.id, s]));
    return specs
      .map((p) => {
        const s = states.get(p.id);
        const detail = s
          ? [s.status, s.external ? 'running outside the app' : '', s.pid ? `pid ${s.pid}` : '', s.restarts ? `${s.restarts} restarts` : '', s.error ? `error: ${s.error}` : '']
              .filter(Boolean)
              .join(' · ')
          : 'stopped';
        return `- **${p.name}** (\`${p.id}\`): \`${p.command}\`${p.cwd ? ` in \`${p.cwd}\`` : ''}${p.readyUrl ? ` · ready URL ${p.readyUrl}` : ''} — ${detail}`;
      })
      .join('\n');
  }

  /** run_environment: status | logs | define | start | stop | restart | rebuild. */
  async environmentCommand(runId: string, action: RunEnvironmentAction, args: RunEnvironmentArgs): Promise<RunControlResult> {
    const entry = this.requireEntry(runId);
    switch (action) {
      case 'status': {
        // §14.2: "code changed since start" is refreshed for the operator (the states carry it afterwards)
        if (entry.run.config.environment?.length) await this.refreshCodeChanged(entry.run);
        const changed = this.environmentStates(this.requireEntry(runId).run).filter((s) => s.codeChanged);
        const note = changed.length
          ? `\n\nCode changed since start: ${changed.map((s) => `\`${s.id}\`${s.changedFiles ? ` (${s.changedFiles} file${s.changedFiles === 1 ? '' : 's'})` : ''}`).join(', ')} — {"action": "rebuild"} builds and restarts them.`
          : '';
        return { content: `${this.environmentStatusText(runId)}${note}` };
      }
      case 'rebuild': {
        this.requireEnvironmentProcess(entry, args.processId);
        const reports = await this.environment.rebuildIfChanged(entry.run, {
          reason: 'requested by the run operator',
          processId: args.processId,
          exclude: this.codeChangeExcludes(entry.run),
        });
        const failed = reports.some((r) => r.action === 'build_failed');
        return { content: `${this.rebuildSummary(reports)}\n\n${this.environmentStatusText(runId)}`, isError: failed };
      }
      case 'logs': {
        if (!args.processId) return { content: 'Error: "process_id" is required for logs, e.g. {"action": "logs", "process_id": "desk"}.', isError: true };
        const { output } = this.environmentLogs(runId, args.processId, args.tailLines);
        const text = output.replace(/\s+$/, '');
        return { content: text ? `Last ${args.tailLines} lines of \`${args.processId}\`:\n\`\`\`\n${text}\n\`\`\`` : `\`${args.processId}\` has no console output yet.` };
      }
      case 'define': {
        if (!Array.isArray(args.processes)) {
          return { content: 'Error: "processes" must be the complete list of processes, e.g. [{"id": "desk", "name": "desk", "command": "npm start"}].', isError: true };
        }
        const specs = normalizeEnvironment(args.processes, entry.run.config.workspace, 'processes');
        const result = await this.configure(runId, { environment: specs });
        if (result.isError) return result;
        const summary = specs.length ? `Defined ${specs.length} environment process${specs.length === 1 ? '' : 'es'}: ${environmentSummary(specs)}.` : 'Removed every environment process.';
        return { content: `${summary}\n\n${result.content}\n\nStart them with {"action": "start"}; the run also starts them when it needs them.` };
      }
      default: {
        await this.environmentAction(runId, action, { processId: args.processId });
        const verb = action === 'start' ? 'Started' : action === 'stop' ? 'Stopped' : 'Restarted';
        return { content: `${verb} ${args.processId ? `\`${args.processId}\`` : 'every environment process'}.\n\n${this.environmentStatusText(runId)}` };
      }
    }
  }

  /** LiveDeps.onThreadEvent: policy / learnings / error entries reported by the LIVE engine (deduplicated with the state sync). */
  private onLiveThreadEvent(runId: string, raw: RunThreadEntry): void {
    const entry = this.store.get(runId);
    if (!entry || this.kind(entry) !== 'live') return;
    const item = normalizeThreadEntry(raw);
    if (!item) return;
    const run = entry.run;
    const sync = entry.engine.thread;
    const now = Date.now();
    switch (item.kind) {
      case 'policy': {
        const key = String(item.version);
        if (sync.policy[key] === item.status) {
          const existing = [...threadOf(run)].reverse().find((e) => e.kind === 'policy' && e.version === item.version && e.status === item.status);
          if (existing && existing.kind === 'policy') {
            if (item.text.trim()) existing.text = item.text;
            break;
          }
        }
        sync.policy[key] = item.status;
        const version = run.live?.versions.find((v) => v.version === item.version);
        const text = item.text.trim() || (version ? policyEntryText({ ...version, status: item.status }) : `v${item.version} is ${item.status}`);
        appendThreadEntry(run, { kind: 'policy', version: item.version, status: item.status, text }, now);
        break;
      }
      case 'learnings': {
        const known = new Set(sync.learnings);
        const fresh = item.items.filter((l) => !known.has(lessonKey(l)));
        if (!fresh.length) return;
        sync.learnings.push(...fresh.map((l) => lessonKey(l)));
        appendThreadEntry(run, { kind: 'learnings', items: fresh }, now);
        break;
      }
      case 'event':
        // started / paused / phase / reward approval … are derived from the run state by the store's thread sync.
        if (!LIVE_HOOK_EVENTS.has(item.event)) return;
        appendEvent(run, item.event, item.text, now);
        break;
      case 'coordinator':
        // §14.1: the engine explains derived / revised reward rules in the run's own voice
        if (!item.text.trim()) return;
        appendThreadEntry(run, { kind: 'coordinator', text: item.text, replyTo: item.replyTo, configPatch: null, patchState: null }, now);
        break;
      default:
        return;
    }
    this.engine.publish(entry);
  }

  // ───────── LIVE delegation (SPEC-PHASE3 §9.1) ─────────

  async learnNow(runId: string): Promise<ReinforceRun> {
    this.requireLive(runId);
    await this.live.learnNow(runId);
    return this.requireEntry(runId).run;
  }

  async promote(runId: string, body: unknown): Promise<ReinforceRun> {
    this.requireLive(runId);
    await this.live.promote(runId, positiveVersion(body));
    return this.requireEntry(runId).run;
  }

  async rollback(runId: string, body: unknown): Promise<ReinforceRun> {
    this.requireLive(runId);
    await this.live.rollback(runId, positiveVersion(body));
    return this.requireEntry(runId).run;
  }

  async approveReward(runId: string): Promise<ReinforceRun> {
    this.requireLive(runId);
    await this.live.approveReward(runId);
    return this.requireEntry(runId).run;
  }

  /**
   * POST /:id/live/reset-budget and the operator's run_reset_budget: wipes the run's paper account through
   * env_client.reset() (the live engine's when the run is active) and reports it in the run thread. A `cash` amount
   * (operator tool) is first saved as live.budgetCash — through the same path as run_config — so this reset and the
   * later automatic ones (a new version taking over) use the same bankroll.
   */
  async resetBudget(runId: string, cash?: number | null): Promise<LiveBudgetResetResult> {
    const entry = this.requireLive(runId);
    let saved = '';
    if (cash !== undefined && (entry.run.config.live?.budgetCash ?? null) !== cash) {
      const result = await this.configure(runId, { live: { budgetCash: cash } });
      if (result.isError) return { ok: false, detail: `The reset amount was not saved, so nothing was reset: ${result.content}` };
      saved = cash === null ? ' The reset amount is the environment default again.' : ` Saved $${cash} as the run's reset amount.`;
    }
    const res = await this.live.resetBudget(runId);
    return { ok: res.ok, detail: `${res.detail}${saved}` };
  }

  async updateRules(runId: string, body: unknown): Promise<ReinforceRun> {
    const entry = this.requireLive(runId);
    // §14.1: edited rules become the user's; untouched derived ones keep their DERIVED badge
    const rules = normalizeRewardRules(isPlainObject(body) ? body.rewardRules : undefined, 'rewardRules', entry.run.config.live?.rewardRules ?? null);
    if (!rules.length) throw new HttpError(400, `Keep at least one reward rule — or send "${DERIVE_AGAIN_MESSAGE}" in the run chat to let the run work them out.`);
    const before = structuredClone(entry.run.config);
    await this.live.updateRules(runId, rules);
    const current = this.requireEntry(runId);
    const fields = changedConfigFields(before, current.run.config);
    if (fields.length) {
      appendEvent(current.run, 'config_changed', describeConfigChanges(before, current.run.config, fields));
      if (before.live && current.run.config.live) logBaseChanges(current.run, baseChangesBetween(before.live, current.run.config.live, BASE_BY_USER), Date.now());
      this.engine.publish(current);
    }
    return current.run;
  }

  /**
   * POST /:id/live/base/:proposalId `{ decision: 'approve' | 'reject' }` (§19): approving applies the proposed value
   * and logs it, rejecting only marks the proposal — both with a run-thread event. 404 unknown proposal, 409 already
   * decided, 400 a suggestion in words (nothing to apply — edit the base in SETTINGS).
   */
  async decideBaseProposal(runId: string, proposalId: string, body: unknown): Promise<ReinforceRun> {
    this.requireLive(runId);
    const decision = isPlainObject(body) ? body.decision : undefined;
    if (decision !== 'approve' && decision !== 'reject') throw new HttpError(400, 'decision must be "approve" or "reject".');
    try {
      await this.live.decideBaseProposal(runId, proposalId, decision);
    } catch (err) {
      if (err instanceof BaseProposalError) throw new HttpError(err.status, err.message);
      throw err;
    }
    return this.requireEntry(runId).run;
  }

  steps(runId: string, offset: number, limit: number): Promise<LiveStepsPage> {
    this.requireLive(runId);
    return this.live.steps(runId, offset, limit);
  }

  /** Generated reward function + tests, for REVIEW & APPROVE. */
  rewardSource(runId: string): ReturnType<LiveController['rewardSource']> {
    this.requireLive(runId);
    return this.live.rewardSource(runId);
  }

  testFeed(body: unknown): Promise<LiveFeedTestResult> {
    if (!isPlainObject(body)) throw new HttpError(400, 'Request body must be a JSON object.');
    const feed = normalizeFeedSource(body.feed, 'feed');
    const workspace = resolveWorkspaceDir(body.workspace);
    return this.live.testFeed({ feed, workspace });
  }

  // ───────── shutdown ─────────

  /** Pauses active runs (goal engine + live controller), settles coordinator replies and flushes the store. Idempotent. */
  shutdown(): Promise<void> {
    if (!this.closing) {
      this.closing = (async () => {
        this.shutdownController.abort();
        this.unregisterTools();
        const queues = Promise.allSettled([...this.coordinatorQueues.values()]);
        const results = await Promise.allSettled([
          this.engine.shutdown(),
          this.live.shutdown(),
          this.operator.shutdown(),
          Promise.race([queues, new Promise<void>((resolve) => setTimeout(resolve, SHUTDOWN_COORDINATOR_WAIT_MS).unref?.())]),
        ]);
        // Engines are down: now stop every managed environment process.
        try {
          await this.environment.shutdown();
        } catch (err) {
          console.error('[localclaude] reinforce environment shutdown error:', errorMessage(err));
        }
        for (const r of results) {
          if (r.status === 'rejected') console.error('[localclaude] reinforce shutdown error:', errorMessage(r.reason));
        }
        for (const entry of this.store.all()) {
          if (settleInterruptedCoordinatorEntries(entry.run)) this.store.save(entry);
        }
        // §13.1.4: the next start follows a clean exit — it must not count toward the crash-loop guard
        recordCleanShutdown(path.join(this.store.dir, BOOT_LOG_FILE), Date.now());
        await this.store.close();
      })();
    }
    return this.closing;
  }
}

export type { Session };
