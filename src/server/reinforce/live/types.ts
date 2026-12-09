import type { GlobalSettings, PermissionMode, ServerEvent, Session } from '../../../shared/protocol';
import type {
  BaseProposal,
  LiveFeedTestRequest,
  LiveFeedTestResult,
  LiveStepsPage,
  ReinforceRun,
  RewardRule,
} from '../../../shared/reinforce';
import type { RunThreadEntry } from '../../../shared/reinforceThread';
import type { RunInput, RunOutcome } from '../../agent/types';
import type { OllamaClient } from '../../ollama/types';
import type { EnvironmentManager } from '../environment';
import type { Git } from '../git';
import type { BudgetResetResult } from './budget';

/** What the LIVE controller needs from the Reinforce service (implemented by S-reinforce in reinforce/service.ts). */
export interface LiveDeps {
  /** The stored run object (mutated in place by the controller, then passed to saveRun). */
  getRun(runId: string): ReinforceRun | undefined;
  /** Persist + throttled `reinforce_updated`. */
  saveRun(run: ReinforceRun): void;
  broadcast(event: ServerEvent): void;
  runs: {
    runAndWait(
      sessionId: string,
      input: RunInput,
      opts?: { maxAgentTurns?: number; permissionMode?: PermissionMode },
    ): Promise<RunOutcome>;
    abort(sessionId: string): boolean;
    forceStop(sessionId: string): boolean;
  };
  /** Child Code session for a builder (origin set; builder model, effort, context window, permission mode from the run). */
  createChildSession(run: ReinforceRun, opts: { title: string; iteration: number }): Session;
  getOllama(): OllamaClient;
  getSettings(): GlobalSettings;
  dataDir(): string;
  /**
   * Run-thread reports (SPEC-PHASE3.md §10.1): policy status changes (candidate, shadow, champion, rejected, failed),
   * learnings of a finished improvement cycle and skipped cycles. The service appends them to `run.thread`.
   */
  onThreadEvent?(runId: string, entry: RunThreadEntry): void;
  /**
   * Managed environment processes (SPEC-PHASE3.md §11.2). The engine ensures them before setup / improvement builder
   * sessions and before starting the feed, stops the non-keep-running ones on pause and all owned ones on stop /
   * completion. Omitted → runs without managed environment.
   */
  environment?: EnvironmentManager;
  /** §13.1.2: the builder's last reply of a child session — the "failing output tail" of the next attempt's prompt. */
  sessionTail?(sessionId: string): string;
  /**
   * §13.1.2: true when the builder session answered with neither text nor tool calls ("repeated empty replies") — such
   * a failure counts as a model failure and switches to the fallback builder model after the second one.
   */
  builderSilent?(sessionId: string): boolean;
  /** §13.1.2: VRAM the fallback builder model must fit (the training environment's gpuMemoryGb); null / omitted → 20 GB */
  gpuMemoryGb?(): Promise<number | null>;
}

export interface LiveRewardSourceFile {
  /** workspace-relative, forward slashes */
  path: string;
  content: string;
}

export interface LiveController {
  start(runId: string): Promise<void>;
  pause(runId: string): Promise<void>;
  resume(runId: string): Promise<void>;
  stop(runId: string, opts?: { force?: boolean }): Promise<void>;
  learnNow(runId: string): Promise<void>;
  promote(runId: string, version: number): Promise<void>;
  rollback(runId: string, version: number): Promise<void>;
  approveReward(runId: string): Promise<void>;
  updateRules(runId: string, rules: RewardRule[]): Promise<void>;
  steps(runId: string, offset: number, limit: number): Promise<LiveStepsPage>;
  testFeed(req: LiveFeedTestRequest): Promise<LiveFeedTestResult>;
  /**
   * On boot: running → paused, unfinished versions → failed. The service resumes AUTOPILOT runs right after loading
   * (SPEC-PHASE3.md §13.1.4); runs without autopilot stay paused.
   */
  recover(run: ReinforceRun): ReinforceRun;
  shutdown(): Promise<void>;
  /** Generated reward function + tests (optional route GET /api/reinforce/:id/live/reward-source). */
  rewardSource(runId: string): Promise<{ files: LiveRewardSourceFile[] }>;
  /** True while the run has an active engine (setting up, waiting for approval, or live). */
  isActive?(runId: string): boolean;
  /**
   * Wipes the run's paper account back to `config.live.budgetCash` (null = the environment's default) through
   * `env_client.reset()`. With an active engine the engine does it (and reports it in the run thread); without one the
   * controller calls the environment interface directly and appends a thread event. Never throws for a failed reset —
   * `ok: false` with the reason in `detail` (HttpError 404 / 400 for an unknown or non-live run).
   */
  resetBudget(runId: string): Promise<BudgetResetResult>;
  /**
   * §19: approves (applies the proposed value to run.config, logs it; approved reward rules reach an active engine
   * like updateRules) or rejects a pending base proposal, with a run-thread event. Works with or without an active
   * engine (the engine reads the config from the run). Throws BaseProposalError (404 / 409 / 400) or HttpError.
   */
  decideBaseProposal(runId: string, proposalId: string, decision: 'approve' | 'reject'): Promise<BaseProposal>;
}

/** Tuning knobs (tests shrink the timings). */
export interface LiveControllerOptions {
  /** Git helper (tests isolate git config) */
  git?: Git;
  /** rewarded steps required before an improvement cycle (default 30) */
  minRewardedSteps?: number;
  /** batch interval of reinforce_live_steps (default 500 ms) */
  broadcastIntervalMs?: number;
  /** housekeeping tick: stall detection, time triggers, time budget (default 1000 ms) */
  tickMs?: number;
  /** stalled = no observation for stallFactor × interval (default 3) */
  stallFactor?: number;
  /** extra time for the first observation after the feed starts (default 10 s) */
  startGraceMs?: number;
  /** feed retry back-off (default 2 s → 60 s) */
  feedBackoffMinMs?: number;
  feedBackoffMaxMs?: number;
  /** builder repair rounds when the setup verification fails (default 2) */
  setupRepairRounds?: number;
  /** minimum replay timeout (default 120 s) */
  replayTimeoutMs?: number;
  /** sample observations collected before the setup builder runs (default 20 within 20 s) */
  sampleObservations?: number;
  sampleTimeoutMs?: number;
  /** waits between environment ensure attempts when a process is not ready (default 2 s, 5 s, 15 s, 30 s, 60 s; the last repeats) */
  environmentRetryMs?: number[];
  /** follow-up messages to a builder that ended without writing a required file (default 2) */
  deliverableNudges?: number;
  /**
   * §11.3 exploration budget: builder steps of the first setup / improvement call before the engine checks for the
   * required files — a builder that only explored by then gets its reminder right away instead of after all
   * stepsPerIteration steps; one that wrote them continues with the remaining steps (default 12; 0 = off)
   */
  explorationTurns?: number;
  /** §13.1.2 autopilot retry back-off after a failed setup / improvement cycle (default 1, 3, 8, 15 min; the last repeats) */
  retryBackoffMs?: number[];
  /** §13.1.3 self-heal: stalled = no observation for max(healStallFactor × interval, healStallMinMs) (defaults 5 and 60 s) */
  healStallFactor?: number;
  healStallMinMs?: number;
  /** §13.1.3 self-heal: a feed error lasting this long counts as a stall (default 2 min) */
  healFeedErrorMs?: number;
  /** §13.1.3: feed restarts without a new observation before the feed adapter is repaired by a builder (default 3) */
  healMaxFeedRestarts?: number;
  /** §13.1.3: a failed environment process is started again this often (default 10 min) */
  healEnvironmentRetryMs?: number;
  /** §13.1.3: how long the repaired feed adapter may take to deliver its first observation (default 20 s) */
  feedRepairTestMs?: number;
  /**
   * §13.1.3: consecutive reward-function errors on live observations before a builder session repairs the reward
   * module (default 20) — otherwise rewards stay null and learning never starts
   */
  healRewardErrors?: number;
  /** §13.1.3: an identical self-heal reason (e.g. the same feed restart) is reported once per this window (default 30 min) */
  selfHealRepeatMs?: number;
  /**
   * a shadow challenger that did not collect `shadowObservations` rewarded shadow steps within this many × shadowObservations
   * live observations is rejected, so a dead reward path cannot pin the challenger forever (default 3)
   */
  shadowPatienceFactor?: number;
  /** time a policy runner / the reward module may take to load (default 180 s, at least 12 × the decision timeout) */
  runnerStartTimeoutMs?: number;
  /** budget of one judge / reflection model call (default 10 min) — a hung Ollama stream never blocks the run for good */
  modelCallTimeoutMs?: number;
  /**
   * §17 no-trade watchdog: a champion of a trading run that made no trade in max(deadPolicyMinDecisions,
   * deadPolicyMinutes × 60 / interval) live decisions is replaced by a repaired version (defaults 60 and 15 min)
   */
  deadPolicyMinDecisions?: number;
  deadPolicyMinutes?: number;
  /** §17: failed no-trade repairs in a row before the watchdog pauses for policyRepairPauseMs (defaults 3 and 60 min) */
  policyRepairMaxFailures?: number;
  policyRepairPauseMs?: number;
  now?: () => number;
}

export type ResolvedLiveOptions = Required<Omit<LiveControllerOptions, 'git'>> & { git: Git };
