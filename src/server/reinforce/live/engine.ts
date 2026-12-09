import { createHash } from 'node:crypto';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import type {
  AutopilotState,
  EnvironmentProcessState,
  LiveConfig,
  LiveEvidence,
  LivePolicyStatus,
  LivePolicyVersion,
  LiveRunState,
  LiveStep,
  ReinforcePhase,
  ReinforceRun,
  RewardRule,
  SignalSummaryEntry,
} from '../../../shared/reinforce';
import type { RunThreadEntry } from '../../../shared/reinforceThread';
import type { AuditFinding, AuditKind, BaseField } from '../../../shared/reinforce';
import type { RunOutcome } from '../../agent/types';
import { pathKey, writeFileAtomic } from '../../config';
import { HttpError } from '../../security';
import { isInside } from '../../tools/paths';
import {
  EMPTY_REPLIES_NOTE,
  MODEL_FAILURES_BEFORE_FALLBACK,
  type RetryStage,
  autopilotEnabled,
  autopilotStateOf,
  bumpInstructionImpact,
  classifyModelFailure,
  clipTail,
  formatDelay,
  recordAppliedInstructions,
  retryDelayMs,
  retryDetail,
  fallbackSwitchNote,
  selectFallbackModel,
  stageLabel,
} from '../autopilot';
import { mergeEnvironmentFile, type RebuildReport } from '../environment';
import { GitError } from '../git';
import { RUN_LESSONS_MAX, mergeLessons, recordLessons } from '../learnings';
import { asObject, asTextList, callModelJson, isAbortLike } from '../llm';
import { PAUSED_BY_RESTART_DETAIL } from '../store';
import { judgeModelOf } from '../validate';
import { initialLiveRunState } from './config';
import {
  auditRewardAlignment,
  deriveRewardRules,
  describeDerivedRules,
  unusedDefinitions,
  type AuditVersionEntry,
  type DerivedRewardRules,
  type RuleStat,
} from './ruleDerivation';
import {
  HISTORY_MIN_TRADES,
  TRAIN_FRACTION,
  decideAfterHistoryReplay,
  decideAfterReplay,
  decideAfterShadow,
  splitEvaluationWindow,
  summarizeTotals,
  type EvaluationWindow,
} from './evaluate';
import { agentFeedFile, collectObservations, createFeed, type FeedStatus, type LiveFeed } from './feeds';
import {
  DecisionError,
  ENV_SMOKE_TIMEOUT_MS,
  EVIDENCE_TIMEOUT_MS,
  HISTORY_REPLAY_MAX_EPISODES,
  HISTORY_REPLAY_TIMEOUT_MS,
  HISTORY_TRAIN_FRACTION,
  PolicyRunner,
  RewarderProcess,
  declaredRewardDelaySteps,
  describeHistoryReplay,
  describeRewardDistribution,
  evidenceArgs,
  historyReplayArgs,
  livePolicyEnv,
  describeReferenceRewardDelay,
  referenceRewardDelayOf,
  referenceRewardOtherRules,
  referenceRewardOutdated,
  renderReferenceReward,
  runDryrun,
  runEnvSmoke,
  runEvidence,
  runHistoryReplay,
  runReplay,
  runRewardTest,
  type DryrunResult,
  type EnvSmokeResult,
  type EvidenceResult,
  type HistoryEntry as RewardHistoryEntry,
  type HistoryReplayResult,
  type ReferenceRewardDelay,
  type ReplayResult,
  type RewardTestResult,
  type SignalStat,
} from './harness';
import { appenderFor, forEachRunLine, readLastJsonLine, scanLines } from './jsonl';
import { addReward, appendRewardPoint, applyCounters, emptyCounters, previewJson, upsertRecentStep, type RewardCounters } from './metrics';
import {
  DEFAULT_POLICY_DIR,
  LIVE_REL,
  LiveHarnessError,
  harnessAsset,
  harnessScript,
  highestPolicyFolder,
  liveLayout,
  liveRelPaths,
  renderCommand,
  resolveInterpreter,
  type LiveLayout,
  type LiveRuntime,
} from './paths';
import {
  LIVE_REFLECTION_SCHEMA,
  adapterHasSyntheticObservation,
  buildAdapterFixNudge,
  buildDeliverableNudge,
  buildEnvironmentInterfacePrompt,
  buildFeedRepairPrompt,
  buildHistoryAdapterPrompt,
  buildImprovePrompt,
  buildJudgeStepPrompt,
  buildLiveReflectionPrompt,
  buildNoTradeRepairPrompt,
  changedFindings,
  EVALUATION_EPISODES,
  historyAdapterInterfaceSummary,
  isTradingConfig,
  buildPolicyRepairPrompt,
  buildRepairPrompt,
  buildRewardRegeneratePrompt,
  buildRewardRepairPrompt,
  buildSetupPrompt,
  buildSmokeFailedNudge,
  clipText,
  envClientInterfaceSummary,
  envNotesInterfaceSummary,
  envSmokeInterfaceSummary,
  environmentInterfaceSummary,
  feedInterfaceSummary,
  judgeStepSchema,
  parseClientSignatures,
  policyInterfaceSummary,
  rewardInterfaceSummary,
  rewardTestInterfaceSummary,
  type EnvironmentInterfaceInfo,
  type HarnessCommands,
  type HistorySourceInfo,
  type MissingDeliverable,
  type PreviousAttempt,
  type StepLine,
} from './prompts';
import { observationFieldPaths, probeSampleVariants, parseThresholds, readSampleRows } from './probe';
import { deriveMission, liveOrderCap, missionLimitsLine } from './mission';
import { resetEnvironmentBudget, type BudgetResetResult } from './budget';
import { baseChangesBetween, contradictedFacts, isBaseLocked, logBaseChanges, proposeBaseChange } from './base';
import { auditWork } from '../audit';
import { DataSourcePoller, withContext } from './dataSources';
import { decisionSnapshot, writeDecisionFile, type DecisionSnapshot, type LiveDecisionRecord } from './decision';
import { SnapshotTail, TRAIN_SNAPSHOT_MAX_BYTES, writeLinesAtomic } from './snapshot';
import {
  betFromDecision,
  betsSection,
  buildMarketCheckPrompt,
  MARKET_CHECK_SCHEMA,
  marketCheckLine,
  MIN_BETS_FOR_EARLY_REVIEW,
  parseMarketCheck,
  pushBet,
  pushMarketCheck,
  settleBet,
  summarizeMarket,
  tradeCadence,
} from './bets';
import { readVersionSignalSummary } from './signals';
import {
  REPORTED_POLICY_STATUSES,
  eventThreadEntry,
  learningsThreadEntry,
  markInstructionsApplied,
  newThreadEntryId,
  pendingInstructionsOf,
  policyThreadEntry,
  reportThreadEntry,
  requeueInstructionsOfVersion,
} from './threadHooks';
import type { LiveDeps, ResolvedLiveOptions } from './types';

/**
 * One active LIVE run (SPEC-PHASE3.md §9.1): setup (builder writes reward function + tests + v1 baseline, verified by
 * the harness), the live loop (feed → champion [+ shadow challenger] → delayed rewards → steps/metrics/broadcasts),
 * improvement cycles (builder writes v{n+1} from the train split → holdout replay → shadow → promote/reject →
 * reflection → git checkpoint), pause/stop/force-stop.
 *
 * AUTOPILOT (§13): with `config.autopilot` a failed setup / live start / improvement cycle never fails the run — it
 * is retried with back-off (the next builder prompt starts with what went wrong; after repeated model failures the
 * builder switches to a fallback model), a stalled feed is restarted and, for agent-built feeds, repaired by a
 * builder session, a failed environment process is started again periodically, and patience only widens the
 * exploration hint of the next builder prompt. Every decision carries the policy's reasoning / signals (§12.1), each
 * version its signal summary (§12.2), and applied instructions count the champion's steps and trades (§12.3).
 */

/** Earlier steps given to the reward function (must match the harness). */
export const HISTORY_BEFORE = 64;
const TRAIN_SNAPSHOT_MAX_LINES = 50_000;
const BEST_WORST_COUNT = 15;
const MAX_JUDGED_REPLAY_STEPS = 60;
const CHAMPION_RETRY_MS = 10_000;
const ACTIVE_MS_PERSIST_EVERY_MS = 30_000;
/** §13.1.6: a declared REWARD_DELAY_STEPS outside this range is ignored */
const MAX_DECLARED_REWARD_DELAY = 5000;
/** holdout of an evaluation window must hold this many scored steps beyond the reward delay (evaluate.ts minScored) */
const HOLDOUT_MIN_SCORED = 5;
/** the champion failed to start this many attempts in a row → roll back to another version / repair its folder */
const CHAMPION_START_FAILURES_BEFORE_REPAIR = 2;
/** live observations the reward function failed on that are kept for the repair prompt */
const REWARD_ERROR_SAMPLES = 6;
/** §14.1: improvement cycles between two rule revisions triggered by the reward audit */
export const REVISION_EVERY_CYCLES = 5;
/** §14.1: non-retired versions (besides champion and candidate) re-scored after a rule revision */
const REBASELINE_OTHERS_MAX = 5;
/** §14.2: how often the "code changed since start" flag of the environment processes is refreshed while live */
const CODE_CHECK_INTERVAL_MS = 60_000;
/** §14.1: sample observations handed to the rule derivation */
const DERIVATION_SAMPLES = 3;

export const INTERRUPTED_BY_RESTART = 'Interrupted when Somnus AI DevTool closed.';
export const INTERRUPTED_BY_PAUSE = 'Interrupted because the run was paused or stopped.';

const EXCLUDE_MARKER = '# Somnus AI DevTool live runs: keep policies, reward and feed code versioned';
const EXCLUDE_BLOCK = [
  EXCLUDE_MARKER,
  '.localclaude/*',
  '!.localclaude/live/',
  '.localclaude/live/*',
  '!.localclaude/live/policies/',
  '!.localclaude/live/rules.json',
  '!.localclaude/live/reward.py',
  '!.localclaude/live/reward.mjs',
  '!.localclaude/live/reward_test.py',
  '!.localclaude/live/reward_test.mjs',
  '!.localclaude/live/feed.py',
  '!.localclaude/live/feed.mjs',
  '!.localclaude/live/history_adapter.py',
  '!.localclaude/live/history_adapter.mjs',
  '.localclaude/live/policies/**/__pycache__/',
];

/** §21.2: history sources shown to the adapter builder — entries listed per folder and characters of one file's head. */
const HISTORY_LISTING_MAX = 40;
const HISTORY_HEAD_CHARS = 3000;
const HISTORY_HEAD_LINES = 40;
const DATA_FILE_RE = /\.(?:jsonl?|ndjson|csv|tsv|txt|log|parquet|xlsx?)$/i;

type HaltKind = 'pause' | 'stop' | 'force' | 'shutdown' | 'complete' | 'fail';

interface Entry {
  seq: number;
  at: number;
  observation: unknown;
  action: unknown;
  version: number | null;
  shadow: { version: number; action: unknown } | null;
  step: LiveStep;
  rewarded: boolean;
  /** the champion's decision was a trade (§18.4 blind-reward watch) */
  traded: boolean;
}

interface VersionStats {
  liveSum: number;
  liveN: number;
  shadowSum: number;
  shadowN: number;
  champSum: number;
  champN: number;
}

interface ScoreResult {
  total: number | null;
  breakdown: { ruleId: string; value: number }[];
  error: string | null;
}

interface Decision {
  action: unknown;
  error: string | null;
  version: number | null;
  reasoning: string | null;
  signals: Record<string, number | string | boolean> | null;
  /** the policy actually sent an order / caused its effect (§12.3 trade counters) */
  traded: boolean;
}

/** §17: what the champion did on live data since it took over — drives the no-trade watchdog. */
interface TradeWatch {
  version: number;
  decisions: number;
  trades: number;
  since: number;
  /** when the champion traded (newest last, at most 400) — §18.2 overtrading */
  tradeTimes: number[];
  /** traded flags of the newest decisions (at most OVERTRADING_DECISIONS) */
  recent: boolean[];
  /** distinct values (JSON) per signal key — at most TRADE_WATCH_VALUES each, at most TRADE_WATCH_KEYS keys */
  signals: Map<string, Set<string>>;
  /** the first few distinct reasoning sentences */
  reasoning: string[];
}

const TRADE_WATCH_VALUES = 4;
/**
 * §20: audit findings that matter for a LIVE builder. Not reported: weakened / orphan tests (a LIVE builder rewrites
 * its own reward tests when the design changes, and its tests receive the reward function as a parameter instead of
 * importing it), reviewer and requirement findings (no reviewer pass here).
 */
const LIVE_AUDIT_KINDS: ReadonlySet<AuditKind> = new Set<AuditKind>(['syntax', 'stub', 'test_removed', 'test_skipped', 'test_trivial', 'check_weakened', 'claim']);

/** "reward.py:12 — message" */
function auditLine(f: AuditFinding): string {
  return `${f.file ? `${f.file}${f.line ? `:${f.line}` : ''} — ` : ''}${f.message}`;
}

/** §19.3: observations between two checks of the base facts against the live data */
const BASE_CHECK_EVERY = 100;
/** "Base change proposal: …" lines a builder writes into NOTES.md (§19.4) */
const BUILDER_PROPOSAL_RE = /^\s*(?:[-*]\s*)?\**base change proposal:?\**\s*:?\s*(.+)$/gim;

/** §18.2 without mission limits: at least half of this many newest decisions were trades → overtrading */
const OVERTRADING_DECISIONS = 60;

/** §18.4 blind reward: champion steps rewarded / trades among them before "all rewards equal" counts */
const BLIND_REWARD_STEPS = 60;
const BLIND_REWARD_TRADES = 5;
/** §21.8: the reason a reference reward rendered from older harness templates is rendered again */
const REFERENCE_TEMPLATE_CHANGED = 'the reference reward template changed — re-rendered';
const TRADE_WATCH_KEYS = 24;

const TRADING_RE = /\b(?:trad(?:e|es|ing)|buy|sell|order|bet|position)/i;

/** The objective, the rules or the mission are about trading (buy / sell / orders / positions). */
function isTradingObjective(cfg: LiveConfig): boolean {
  return isTradingConfig(cfg);
}

/** Outcome-like names — a policy cannot know these when it acts. */
const OUTCOME_KEY = /^(?:(?:realized|realised|net|settled|trade|lot)_?)?(?:pnl|profit|payout|outcome|settlement)(?:_?(?:usd|pct|value|amount))?$/i;

/**
 * §18.4: outcome fields the reward reads from the ACTION (`action.get("pnl")`, `action["pnl"]`, `action.pnl`) that
 * no action in `actions` carries. Such a reward scores every real step the same — the policy's action never holds
 * an outcome — so the run can never tell versions apart.
 */
export function outcomeReadsFromAction(rewardSource: string, actions: readonly unknown[]): string[] {
  const keys = new Set<string>();
  const re = /\baction\s*(?:\.get\(\s*["'](\w+)["']|\[\s*["'](\w+)["']\s*\]|\??\.(\w+))/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(rewardSource))) {
    const key = m[1] ?? m[2] ?? m[3];
    if (key && OUTCOME_KEY.test(key)) keys.add(key);
  }
  const present = new Set<string>();
  for (const a of actions) if (a && typeof a === 'object' && !Array.isArray(a)) for (const k of Object.keys(a)) present.add(k);
  return [...keys].filter((k) => !present.has(k));
}

/**
 * §17: "edge_pct = 0, momentum = 0" when the policy reported signals and not one of them ever changed over the dry
 * run's decisions (it reads fields the observations do not have); null otherwise.
 */
export function deadSignals(stats: Record<string, SignalStat> | null | undefined): string | null {
  const entries = Object.entries(stats ?? {});
  if (!entries.length || entries.some(([, st]) => st.distinct > 1)) return null;
  return entries
    .slice(0, 6)
    .map(([k, st]) => `${k} = ${st.examples.length ? JSON.stringify(st.examples[0]) : 'nothing'}`)
    .join(', ');
}

/** Why an attempt failed and the failing output tail the next builder prompt starts with (§13.1.2). */
interface Failure {
  reason: string;
  tail: string;
}

/** §15.2: one mutated-sample dry run of the trade probe. */
interface ProbeVariant {
  name: string;
  trades: number;
  error: string | null;
}

/** §15.2: did some amplified-signal variant make the policy trade? */
export interface TradeProbeResult {
  traded: boolean;
  variants: ProbeVariant[];
}

/** §15.2: the measured figures of the last setup verification (appended under the builder's report). */
interface VerificationFigures {
  rewardTest: RewardTestResult | null;
  dry: DryrunResult;
  probe: TradeProbeResult | null;
  /** §21.6: the baseline's replay on the holdout history rounds (null when the run has no history replay) */
  historyReplay: HistoryReplayResult | null;
  /** the delay the dry run used and whether the reward module declared it */
  delay: number;
  declared: boolean;
}

/** §15.1: "smoke" is the source tag the read-only smoke check runs with (never a version's tag). */
const SMOKE_SOURCE_TAG = 'smoke';

function sha256(data: string | Buffer): string {
  return createHash('sha256').update(data).digest('hex');
}

/** First paragraph of a Markdown file (headings skipped), for LiveRunState.environmentInterface.summary. */
export function firstParagraph(text: string, max = 600): string {
  const blocks = text.replace(/\r\n/g, '\n').split(/\n\s*\n/);
  for (const block of blocks) {
    const lines = block
      .split('\n')
      .map((l) => l.trim())
      .filter((l) => l && !l.startsWith('#'));
    if (!lines.length) continue;
    const para = lines.join(' ').replace(/\s+/g, ' ');
    return para.length > max ? `${para.slice(0, max - 1)}…` : para;
  }
  return '';
}

export function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function capitalize(text: string): string {
  return text ? text[0].toUpperCase() + text.slice(1) : text;
}

/** The first line of an error text (harness errors carry stack traces the thread does not need). */
function firstLine(text: string, max = 300): string {
  return clipText((text ?? '').split(/\r?\n/)[0].trim(), max);
}

/** Rounds to 6 decimals and normalises -0 to 0. */
const round6 = (n: number): number => Math.round(n * 1e6) / 1e6 + 0;

function fmtReward(n: number | null | undefined): string {
  return n === null || n === undefined ? 'n/a' : String(Math.round(n * 10000) / 10000);
}

function signedValue(rule: Pick<RewardRule, 'sign' | 'weight'>, magnitude: number): number {
  return round6(rule.sign === '-' ? -rule.weight * Math.abs(magnitude) : rule.weight * magnitude);
}

function safeJson(value: unknown): string {
  try {
    return JSON.stringify(value) ?? 'null';
  } catch {
    return 'null';
  }
}

/** §21.6: a version whose cycle ended "Inconclusive: …" — neither promoted nor a rejection that counts for patience. */
export const INCONCLUSIVE_PREFIX = 'Inconclusive:';

export function isInconclusive(v: Pick<LivePolicyVersion, 'error'>): boolean {
  return typeof v.error === 'string' && v.error.startsWith(INCONCLUSIVE_PREFIX);
}

function newVersion(version: number, status: LivePolicyVersion['status'], relPath: string, now: number): LivePolicyVersion {
  return {
    version,
    createdAt: now,
    status,
    path: relPath,
    sessionId: null,
    commit: null,
    approach: '',
    summary: '',
    replayReward: null,
    baselineReplayReward: null,
    shadowReward: null,
    shadowSteps: 0,
    liveReward: null,
    liveSteps: 0,
    learnings: [],
    error: null,
  };
}

/** Makes `version` the champion (previous champion → retired). Returns the previous champion version. */
export function promoteInRun(run: ReinforceRun, version: number): number | null {
  const live = run.live;
  if (!live) return null;
  const previous = live.championVersion;
  if (previous === version) return previous;
  for (const v of live.versions) {
    if (v.version === previous && v.status === 'champion') v.status = 'retired';
  }
  const target = live.versions.find((v) => v.version === version);
  if (target) {
    target.status = 'champion';
    target.error = null;
  }
  live.championVersion = version;
  if (live.challengerVersion === version) live.challengerVersion = null;
  return previous;
}

/** Validates a manual promote / rollback target (HttpError). */
export function assertPromotable(run: ReinforceRun, version: number): LivePolicyVersion {
  const live = run.live;
  const target = live?.versions.find((v) => v.version === version);
  if (!live || !target) throw new HttpError(404, `Policy v${version} does not exist.`);
  if (target.status === 'building' || target.status === 'candidate') {
    throw new HttpError(409, `Policy v${version} is still being built or evaluated.`);
  }
  const runtime = run.config.live?.runtime ?? 'python';
  const policyDir = run.config.live?.policyDir ?? null;
  let entry: string;
  try {
    entry = liveLayout(run.config.workspace, runtime, policyDir).policyEntry(version);
  } catch (err) {
    throw new HttpError(400, errorText(err));
  }
  if (!fs.existsSync(entry)) {
    throw new HttpError(409, `The policy file of v${version} is missing (${liveRelPaths(runtime, policyDir).policyEntry(version)}).`);
  }
  return target;
}

/** First line `# Approach: X` (or the first heading) and the first paragraph of NOTES.md. */
export function parseNotes(text: string): { approach: string; summary: string } {
  const lines = text.replace(/^﻿/, '').split(/\r?\n/);
  let approach = '';
  const body: string[] = [];
  for (const line of lines) {
    const t = line.trim();
    if (!approach) {
      const m = /^#+\s*(?:approach\s*:\s*)?(.+)$/i.exec(t) ?? /^approach\s*:\s*(.+)$/i.exec(t);
      if (m) {
        approach = m[1].trim();
        continue;
      }
    }
    if (!t) {
      if (body.length) break;
      continue;
    }
    if (t.startsWith('#')) {
      if (body.length) break;
      continue;
    }
    body.push(t);
  }
  const clip = (s: string, max: number) => (s.length > max ? `${s.slice(0, max - 1)}…` : s);
  return { approach: clip(approach, 120), summary: clip(body.join(' '), 600) };
}

export class LiveRunEngine {
  private stopping: HaltKind | null = null;
  halting: Promise<void> | null = null;
  private readonly abort = new AbortController();
  private mainTask: Promise<void> | null = null;
  private task: Promise<void> | null = null;
  private taskVersion: number | null = null;
  private childSessionId: string | null = null;
  private feed: LiveFeed | null = null;
  private feedStartedAt = 0;
  private feedEnded = false;
  private champion: PolicyRunner | null = null;
  private challenger: PolicyRunner | null = null;
  private rewarder: RewarderProcess | null = null;
  /** policyModel each runner was started with (a hot config field) */
  private readonly runnerModels = new WeakMap<PolicyRunner, string | null>();
  private championProblem: string | null = null;
  private championRetry: { version: number; at: number } | null = null;
  private previousChampion: number | null = null;
  private queue: Promise<void> = Promise.resolve();
  private syncing: Promise<void> = Promise.resolve();
  private history: Entry[] = [];
  private lastSeq = 0;
  private firstSeq: number | null = null;
  private counters: RewardCounters = emptyCounters();
  private readonly stats = new Map<number, VersionStats>();
  private seeded = false;
  private observationsSinceLearn = 0;
  private readonly pendingSteps = new Map<number, LiveStep>();
  private broadcastTimer: NodeJS.Timeout | null = null;
  private tickTimer: NodeJS.Timeout | null = null;
  private activeMsBase = 0;
  private activeSince: number | null = null;
  private lastActivePersist = 0;
  private gitReady = false;
  private gitChain: Promise<unknown> = Promise.resolve();
  private approvalAfterTask = false;
  /** learnEveryMinutes that live.nextLearnAt was last scheduled with */
  private learnMinutesScheduled: number | null = null;
  // ── §13 autopilot bookkeeping (in memory; the persisted part lives in run.autopilotState) ──
  /** the last failed attempt PER STAGE (its reason + output tail start the next builder prompt of that stage only) */
  private readonly lastFailures = new Map<RetryStage, Failure>();
  /** child session of the attempt in progress / that failed last (for the output tail) */
  private lastBuilderSessionId: string | null = null;
  /** consecutive live observations the reward function failed on (drives the reward repair, §13.1.3) */
  private rewardErrors = 0;
  private rewardErrorText: string | null = null;
  private rewardErrorSamples: unknown[] = [];
  private rewardRepairFailures = 0;
  private rewardRepairNotBefore = 0;
  /** consecutive live starts that failed because the champion policy does not load */
  private championStartFailures = 0;
  /** §17: hash of the agent-built feed adapter the engine-owned samples were recorded from (null = not recorded yet) */
  private recordedFeedHash: string | null = null;
  /** §17: the champion's live decisions since it took over (or since the last no-trade repair attempt) */
  private tradeWatch: TradeWatch | null = null;
  /** §17: failed no-trade repairs in a row, and the pause after too many */
  private policyRepairFailures = 0;
  private policyRepairNotBefore = 0;
  /** §18.4: the champion's rewarded steps — does the reward see the outcome of its trades at all? */
  private rewardSight: { version: number; rewarded: number; trades: number; values: Set<number> } | null = null;
  /** §21.1: polls the run's extra data sources while the feed runs; their latest values join every observation */
  private dataSources: DataSourcePoller | null = null;
  /** §22.1: the champion's last trading decision (undefined = not yet read back from decision.json) */
  private lastTradeDecision: DecisionSnapshot | null | undefined = undefined;
  /** §22.2: a market check is running (one at a time) / the last one asked for the review to start now */
  private marketCheckRunning = false;
  private reviewRequested = false;
  /** §22.2: the bets section of the current cycle's prompt */
  private betsReview = '';
  /** §20: HEAD when the current setup attempt's builder started (diff base of the setup audit) */
  private setupAuditFrom: string | null = null;
  /** §19.1: the mission / base facts were drafted or looked up by this engine already */
  private missionLookedUp = false;
  /** §19.3: observations since the base facts were last checked against the live data */
  private observationsSinceBaseCheck = 0;
  /**
   * §20: the reward code reads an outcome from the action (an old reward written before §18.4 was checked) — found when
   * the run starts; the reward is repaired before any improvement cycle, because every version would score the same
   */
  private blindAtStart: string[] | null = null;
  /** why the reward is to be repaired as blind: found at the start, or by the reward audit (every version scored the same) */
  private blindWhy: 'start' | 'audit' = 'start';
  private blindNote = '';
  /** attempts() when the audit last asked for a reward code repair (at most one per REVISION_EVERY_CYCLES cycles) */
  private lastBlindAuditAttempt: number | null = null;
  /** §18.1: the champion version a paper-budget reset is running for (one at a time per version) */
  private budgetResetPending: number | null = null;
  /** observations processed while the current challenger shadows (bounds the shadow phase) */
  private shadowWatch: { version: number; seen: number } | null = null;
  /** identical self-heal reasons reported recently (rate limit; the state still records every heal) */
  private readonly selfHealNotices = new Map<string, { at: number; suppressed: number }>();
  /** environment processes seen as "ready, running outside the app" at the last tick */
  private readonly externalReady = new Set<string>();
  /** REWARD_DELAY_STEPS the reward module declared when its tests last ran (null = none / not run yet) */
  private declaredDelayFromTests: number | null = null;
  /** consecutive failures caused by the model itself (OOM, model not found, unreachable, empty replies) */
  private modelFailures = 0;
  /** consecutive failed improvement cycles (drives the improve back-off) */
  private improveFailures = 0;
  /** when the pending improvement retry is due (checked by the tick) */
  private improveRetryAt: number | null = null;
  /** feed restarts since the last observation arrived */
  private feedRestarts = 0;
  private feedErrorSince: number | null = null;
  private lastFeedHealAt = 0;
  private lastEnvironmentHealAt = 0;
  /** feed repairs that did not bring the feed back (drives the repair back-off) */
  private feedRepairFailures = 0;
  private feedRepairNotBefore = 0;
  /** a self-heal (feed restart / repair / environment start) is in progress */
  private healing = false;
  // ── §14 ──
  /** attempts() when the reward audit last revised the rules (at most one revision per REVISION_EVERY_CYCLES) */
  private lastRevisionAttempt: number | null = null;
  /** objective metric / rule statistics of the last holdout replay per version (feeds the audit after shadowing) */
  private readonly replayAudit = new Map<number, { objectiveMetric: number | null; ruleStats: Record<string, RuleStat> | null }>();
  /** the last environment rebuild that failed — the next builder prompt starts with it */
  private buildFailure: string | null = null;
  private lastCodeCheckAt = 0;
  private codeChecking = false;
  // ── §15 ──
  /** sha256 of env_client when the smoke last ran — a client changed by a builder session re-runs the smoke */
  private envClientHash: string | null = null;
  /** the client's signatures at that time — a builder that changes an existing one is told (versions depend on them) */
  private envClientSignatures: string[] = [];
  /** true while setup stage 0 runs its own builder calls (the after-session hook must not re-run the smoke then) */
  private interfaceStage = false;
  /** the reward tests of the last verification (their figures go under the builder's report) */
  private lastRewardTest: RewardTestResult | null = null;
  /** the figures of the last setup verification (report footer, §15.2) */
  private lastVerification: VerificationFigures | null = null;
  /** §21.2: when this engine started — evidence older than that is measured again at the live start */
  private startedAt = 0;
  /** §21.2: the helper modules were written by this engine (a later difference is a builder edit to restore) */
  private helperModulesWritten = false;
  /** §21.2: EPISODE_SECONDS the adapter declares (null until measured / when it declares none) */
  private adapterEpisodeSeconds: number | null = null;
  /** §21.2: rule ids a reference reward leaves at 0 — tolerated by the reward verification, noted as a quality issue once */
  private referenceUnmeasured: string[] = [];
  waitingApproval = false;
  readonly layout: LiveLayout;
  readonly runtime: LiveRuntime;
  /** workspace-relative paths (policy versions in LiveConfig.policyDir) */
  readonly rel: ReturnType<typeof liveRelPaths>;

  constructor(
    readonly runId: string,
    readonly workspace: string,
    private readonly deps: LiveDeps,
    private readonly options: ResolvedLiveOptions,
    private readonly onFinished: (engine: LiveRunEngine) => void,
  ) {
    const run = deps.getRun(runId);
    this.runtime = run?.config.live?.runtime ?? 'python';
    const policyDir = run?.config.live?.policyDir ?? null;
    this.rel = liveRelPaths(this.runtime, policyDir);
    this.layout = liveLayout(workspace, this.runtime, policyDir);
  }

  get halted(): boolean {
    return this.stopping !== null;
  }

  private now(): number {
    return this.options.now();
  }

  private get obsLog() {
    return appenderFor(this.layout.observations);
  }

  private get stepsLog() {
    return appenderFor(this.layout.steps);
  }

  private tryRun(): ReinforceRun | undefined {
    const run = this.deps.getRun(this.runId);
    return run && run.config.kind === 'live' && run.config.live ? run : undefined;
  }

  private run(): ReinforceRun {
    const run = this.tryRun();
    if (!run) throw new Error('The run no longer exists.');
    run.live ??= initialLiveRunState();
    return run;
  }

  private cfg(): LiveConfig {
    return this.run().config.live!;
  }

  private liveState(): LiveRunState {
    return this.run().live!;
  }

  private save(): void {
    const run = this.tryRun();
    if (!run) return;
    run.updatedAt = this.now();
    this.deps.saveRun(run);
  }

  private setPhase(phase: ReinforcePhase, detail: string | null): void {
    const run = this.tryRun();
    if (!run || this.halted) return;
    run.phase = phase;
    run.phaseDetail = detail;
    this.save();
  }

  private livePhase(): ReinforcePhase {
    const live = this.tryRun()?.live;
    return live && live.challengerVersion !== null ? 'shadowing' : 'live';
  }

  private statsFor(version: number): VersionStats {
    let s = this.stats.get(version);
    if (!s) {
      s = { liveSum: 0, liveN: 0, shadowSum: 0, shadowN: 0, champSum: 0, champN: 0 };
      this.stats.set(version, s);
    }
    return s;
  }

  // ───────────────────────────── autopilot (§13) ─────────────────────────────

  private autopilot(): boolean {
    const run = this.tryRun();
    return !!run && autopilotEnabled(run.config);
  }

  private autopilotState(): AutopilotState {
    return autopilotStateOf(this.run());
  }

  /**
   * The reward delay in effect (§13.1.6): the delay the reward module declared (REWARD_DELAY_STEPS, 1–5000) when
   * `rewardDelayAuto` is on, else the configured `rewardDelaySteps`.
   */
  private rewardDelay(): number {
    const run = this.tryRun();
    const cfg = run?.config.live;
    if (!cfg) return 1;
    const declared = run?.autopilotState?.declaredRewardDelay ?? null;
    if (cfg.rewardDelayAuto !== false && declared !== null && Number.isInteger(declared) && declared >= 1 && declared <= MAX_DECLARED_REWARD_DELAY) return declared;
    return cfg.rewardDelaySteps;
  }

  /**
   * §15.2: the delay the dry run, the rendered harness commands and the prompts use — the REWARD_DELAY_STEPS the
   * reward module declared when its tests last ran (auto mode; known before the rewarder ever starts, so the setup
   * dry run does not run with `--delay 1` against a module declaring 60), else the delay in force.
   */
  private effectiveDelay(): number {
    const cfg = this.tryRun()?.config.live;
    if (cfg && cfg.rewardDelayAuto !== false && this.declaredDelayFromTests !== null) return this.declaredDelayFromTests;
    return this.rewardDelay();
  }

  /** The live config with the effective reward delay (what the builder prompts and harness commands must see). */
  private effectiveCfg(): LiveConfig {
    const cfg = this.cfg();
    const delay = this.effectiveDelay();
    return delay === cfg.rewardDelaySteps ? cfg : { ...cfg, rewardDelaySteps: delay };
  }

  /** Reads the rewarder's declared delay after it started; a change of the effective delay is reported in the thread. */
  private applyDeclaredDelay(): void {
    const run = this.tryRun();
    if (!run?.config.live || this.halted) return;
    const raw = (this.rewarder as unknown as { declaredDelay?: unknown } | null)?.declaredDelay;
    const declared = typeof raw === 'number' && Number.isInteger(raw) && raw >= 1 && raw <= MAX_DECLARED_REWARD_DELAY ? raw : null;
    const state = autopilotStateOf(run);
    const before = this.rewardDelay();
    if (state.declaredRewardDelay === declared) return;
    state.declaredRewardDelay = declared;
    const after = this.rewardDelay();
    const configured = run.config.live.rewardDelaySteps;
    if (after !== before) {
      this.report(
        eventThreadEntry(
          'config_changed',
          declared !== null
            ? `The reward module declares REWARD_DELAY_STEPS = ${declared}: rewards are now computed ${declared} step${declared === 1 ? '' : 's'} after each action (the configured delay is ${configured}).`
            : `The reward module no longer declares a reward delay — using the configured ${configured} step${configured === 1 ? '' : 's'} again.`,
          this.now(),
        ),
      );
    } else if (declared !== null && run.config.live.rewardDelayAuto === false && declared !== configured) {
      this.report(
        eventThreadEntry(
          'config_changed',
          `The reward module declares REWARD_DELAY_STEPS = ${declared}, but the reward delay is set manually to ${configured} — turn on "reward delay: auto" to use the declared value.`,
          this.now(),
        ),
      );
    }
    this.save();
  }

  /** §12.2: the signal summary of a version folder (NOTES.md block, else derived from the code); never throws. */
  private readSignalSummary(version: number): SignalSummaryEntry[] | null {
    try {
      const summary = readVersionSignalSummary(this.layout.policyDir(version));
      return Array.isArray(summary) && summary.length ? summary : null;
    } catch (err) {
      console.error(`[localclaude] live run ${this.runId}: could not read the signal summary of v${version}: ${errorText(err)}`);
      return null;
    }
  }

  /**
   * The reason + failing output tail of an attempt that threw. A builder session that answered with neither text
   * nor tool calls gets the "repeated empty replies" note so the failure counts as a model failure (§13.1.2).
   */
  private failureOf(err: unknown, tail?: string): Failure {
    let reason = errorText(err);
    const output = clipTail(tail ?? this.sessionTail(this.lastBuilderSessionId));
    if (!output && this.builderSilent(this.lastBuilderSessionId)) reason = `${reason} (${EMPTY_REPLIES_NOTE})`;
    return { reason, tail: output };
  }

  private builderSilent(sessionId: string | null): boolean {
    if (!sessionId || !this.deps.builderSilent) return false;
    try {
      return this.deps.builderSilent(sessionId) === true;
    } catch {
      return false;
    }
  }

  private sessionTail(sessionId: string | null): string {
    if (!sessionId || !this.deps.sessionTail) return '';
    try {
      return this.deps.sessionTail(sessionId) ?? '';
    } catch {
      return '';
    }
  }

  /**
   * What the previous attempt of `stage` did wrong — the next builder prompt of THAT stage starts with it (§13.1.2),
   * or null. Failures of other stages (a feed repair, say) never leak into an improvement prompt.
   */
  private previousAttempt(stage: RetryStage): PreviousAttempt | null {
    if (!this.autopilot()) return null;
    const state = this.tryRun()?.autopilotState;
    const failures = Object.entries(state?.retries ?? {})
      .filter(([key, n]) => n > 0 && (key === stage || key.startsWith(`${stage}:`)))
      .reduce((sum, [, n]) => sum + n, 0);
    const last = this.lastFailures.get(stage);
    if (last) return { reason: last.reason, outputTail: last.tail, attempt: failures + 1 };
    // after a restart the in-memory failure is gone, but the stored reason still tells the builder what went wrong —
    // unless another stage is waiting for a retry too and the reason is clearly that stage's
    const otherPending = Object.entries(state?.retries ?? {}).some(([key, n]) => n > 0 && key !== stage && !key.startsWith(`${stage}:`));
    const reason = state?.nextRetryReason ?? null;
    if (failures > 0 && reason && (!otherPending || reason.startsWith(capitalize(stageLabel(stage))))) {
      return { reason, outputTail: '', attempt: failures + 1 };
    }
    return null;
  }

  /**
   * A stage succeeded: its retry counter and remembered failure are cleared; the pending retry fields only when no
   * other stage still waits for one (a live start must not forget a scheduled improvement retry). The model-failure
   * streak is cleared by builder stages only (an observation arriving says nothing about the builder model).
   */
  private noteStageSuccess(stage: RetryStage): void {
    const run = this.tryRun();
    if (!run) return;
    const state = autopilotStateOf(run);
    let changed = false;
    for (const key of Object.keys(state.retries)) {
      if (key === stage || key.startsWith(`${stage}:`)) {
        delete state.retries[key];
        changed = true;
      }
    }
    const othersPending = Object.values(state.retries).some((n) => n > 0);
    if (!othersPending && (state.nextRetryAt !== null || state.nextRetryReason !== null)) {
      state.nextRetryAt = null;
      state.nextRetryReason = null;
      changed = true;
    }
    if (stage === 'improve') this.improveFailures = 0;
    if (stage === 'reward') this.rewardRepairFailures = 0;
    this.lastFailures.delete(stage);
    if (!othersPending) this.lastFailures.clear();
    if (stage !== 'start' && stage !== 'feed') this.modelFailures = 0;
    if (changed) this.save();
  }

  /**
   * Records a failed attempt of `stage` (§13.1.2): bumps the retry counter, schedules the next attempt with back-off
   * (phase detail "Retrying setup in 3 min · attempt 3"), switches the builder to a fallback model after repeated
   * model-caused failures and reports a `retry` thread event. Returns the delay.
   */
  private async recordFailure(stage: RetryStage, failure: Failure, opts: { key?: string; failures?: number } = {}): Promise<number> {
    const run = this.run();
    const state = autopilotStateOf(run);
    const key = opts.key ?? stage;
    state.retries[key] = (state.retries[key] ?? 0) + 1;
    const failures = opts.failures ?? state.retries[key];
    const delay = retryDelayMs(failures, this.options.retryBackoffMs);
    const now = this.now();
    state.nextRetryAt = now + delay;
    state.nextRetryReason = `${capitalize(stageLabel(stage))} failed: ${failure.reason}`;
    this.lastFailures.set(stage, failure);
    let fallbackNote = '';
    if (classifyModelFailure(`${failure.reason}\n${failure.tail}`)) {
      this.modelFailures++;
      if (this.modelFailures >= MODEL_FAILURES_BEFORE_FALLBACK) fallbackNote = await this.switchBuilderModel();
    } else {
      this.modelFailures = 0;
    }
    if (this.halted) return delay;
    const detail = retryDetail(stage, delay, failures + 1);
    this.setPhase(run.phase === 'setup' ? 'setup' : this.livePhase(), detail);
    this.report(
      eventThreadEntry(
        'retry',
        `${capitalize(stageLabel(stage))} failed (attempt ${failures}): ${clipText(failure.reason, 600)} — retrying in ${formatDelay(delay)} (attempt ${failures + 1}).${fallbackNote}`,
        now,
      ),
    );
    this.save();
    return delay;
  }

  /**
   * After {@link MODEL_FAILURES_BEFORE_FALLBACK} model-caused failures: the largest installed tool-capable local model
   * that fits the GPU and isn't the failed one becomes the builder model of the next attempts.
   */
  private async switchBuilderModel(): Promise<string> {
    const run = this.tryRun();
    if (!run) return '';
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
      console.error(`[localclaude] live run ${this.runId}: could not list models for a fallback builder: ${errorText(err)}`);
      candidate = null;
    }
    this.modelFailures = 0;
    const previous = state.fallbackBuilderModel ?? run.config.builderModel;
    if (candidate) state.fallbackBuilderModel = candidate.model.name;
    return fallbackSwitchNote(candidate, previous);
  }

  /** Waits for the scheduled retry of `stage` (abort-aware). False when the run halted meanwhile. */
  private async waitForRetry(delay: number): Promise<boolean> {
    await sleepUnlessAborted(delay, this.abort.signal);
    if (this.halted) return false;
    const state = this.autopilotState();
    if (state.nextRetryAt !== null) {
      state.nextRetryAt = null;
      this.save();
    }
    return true;
  }

  /**
   * §13.1.3: every self-heal is visible — thread event + autopilotState.lastSelfHealAt/Text. With `repeatKey` an
   * identical reason (e.g. the endless restart of a feed nobody can repair) gets one thread event per
   * selfHealRepeatMs with the number of repetitions, so the thread is not flooded; the state still records every heal.
   */
  private recordSelfHeal(text: string, repeatKey: string | null = null): void {
    const run = this.tryRun();
    if (!run) return;
    const state = autopilotStateOf(run);
    const now = this.now();
    state.lastSelfHealAt = now;
    state.lastSelfHealText = text;
    let notice: string | null = text;
    if (repeatKey) {
      const seen = this.selfHealNotices.get(repeatKey);
      if (seen && now - seen.at < this.options.selfHealRepeatMs) {
        seen.suppressed++;
        notice = null;
      } else {
        if (seen?.suppressed) notice = `${text} (${seen.suppressed} more time${seen.suppressed === 1 ? '' : 's'} since the last notice)`;
        this.selfHealNotices.set(repeatKey, { at: now, suppressed: 0 });
      }
    }
    if (notice !== null) this.report(eventThreadEntry('self_heal', notice, now));
    this.save();
  }

  /**
   * Versions rejected / failed in a row since the last promotion (the patience counter of a LIVE run). An
   * inconclusive history replay (§21.6: "Inconclusive: …" — nothing to compare yet) is skipped, not counted.
   */
  private consecutiveRejections(): number {
    const versions = [...this.liveState().versions].sort((a, b) => b.version - a.version);
    let count = 0;
    for (const v of versions) {
      if (v.status === 'rejected' && isInconclusive(v)) continue;
      if (v.status === 'rejected' || v.status === 'failed') count++;
      else if (v.status === 'building' || v.status === 'candidate') continue;
      else break;
    }
    return count;
  }

  // ───────────────────────────── run thread (§10.1) ─────────────────────────────

  private report(entry: RunThreadEntry): void {
    reportThreadEntry(this.deps, this.runId, entry);
  }

  /** Sets a version's status; candidate / shadow / champion / rejected / failed changes appear in the run thread. */
  private setVersionStatus(pv: LivePolicyVersion, status: LivePolicyStatus, text: string): void {
    const changed = pv.status !== status;
    pv.status = status;
    if (changed && REPORTED_POLICY_STATUSES.has(status)) this.report(policyThreadEntry(pv.version, status, text, this.now()));
  }

  /** {@link promoteInRun} plus the thread report. Returns the previous champion version. */
  private promoteVersion(run: ReinforceRun, version: number, text: string): number | null {
    const previous = promoteInRun(run, version);
    if (previous !== version) this.report(policyThreadEntry(version, 'champion', text, this.now()));
    this.maybeResetBudgetForChampion(`v${version} took over — paper budget reset so it starts from the same bankroll`);
    return previous;
  }

  // ───────────────────────────── the base (§19) ─────────────────────────────

  /**
   * A change of the base the RUN wants (reward audit, data check …): applied and logged when the base is unlocked,
   * otherwise recorded as a proposal for the user (thread note once per new proposal) — the run keeps working either way.
   */
  private changeBase(field: BaseField, value: unknown, by: string, summary: string, reason: string): 'applied' | 'proposed' | 'unchanged' {
    const run = this.tryRun();
    const cfg = run?.config.live;
    if (!run?.live || !cfg) return 'unchanged';
    const now = this.now();
    if (isBaseLocked(cfg)) {
      const before = run.live.baseProposals?.length ?? 0;
      const proposal = proposeBaseChange(run, { by, field, proposed: value, summary, reason }, now);
      if (!proposal) return 'unchanged';
      if ((run.live.baseProposals?.length ?? 0) > before) {
        this.report(
          eventThreadEntry(
            'phase',
            `Proposed base change (${by}): ${clipText(summary, 300)} — the base is locked, so it waits for your approval (Base → Proposed changes); the run keeps working with the current base.`,
            now,
          ),
        );
      }
      this.save();
      return 'proposed';
    }
    const next = { ...cfg, [field]: value } as LiveConfig;
    run.config = { ...run.config, live: next };
    logBaseChanges(run, baseChangesBetween(cfg, next, `${by} (base unlocked)`), now);
    this.report(eventThreadEntry('config_changed', `Base changed by ${by} (the base is unlocked): ${clipText(summary, 300)}`, now));
    this.save();
    return 'applied';
  }

  /**
   * §19.3: every BASE_CHECK_EVERY observations the base facts that carry evidence (an observation field and the value
   * it had) are checked against the newest observation; a contradiction becomes a base change of the run — a proposal
   * while the base is locked (a rejected one is not proposed again).
   */
  private checkBaseFacts(observation: unknown, seq: number): void {
    if (++this.observationsSinceBaseCheck < BASE_CHECK_EVERY) return;
    this.observationsSinceBaseCheck = 0;
    const cfg = this.tryRun()?.config.live;
    const facts = cfg?.baseFacts ?? [];
    if (!cfg || !facts.length) return;
    for (const { fact, now } of contradictedFacts(facts, observation)) {
      const updated = facts.map((f) =>
        f.id === fact.id ? { ...f, text: `${f.text} (the live data now shows ${f.evidencePath} = ${now})`, evidenceValue: now, verified: false } : f,
      );
      this.changeBase(
        'baseFacts',
        updated,
        'data check',
        `"${fact.text}" — the live data now shows ${fact.evidencePath} = ${now} (it was ${fact.evidenceValue})`,
        `Checked against live observation seq ${seq} (the base facts are compared with the data every ${BASE_CHECK_EVERY} observations).`,
      );
      // the round length itself, when this field is where it was found
      const was = fact.evidenceValue;
      if (typeof now === 'number' && typeof was === 'number' && cfg.episodeSeconds && (was === cfg.episodeSeconds || was === cfg.episodeSeconds * 1000)) {
        const seconds = was === cfg.episodeSeconds ? now : now / 1000;
        if (seconds > 0 && seconds !== cfg.episodeSeconds) {
          this.changeBase(
            'episodeSeconds',
            seconds,
            'data check',
            `Round length: ${cfg.episodeSeconds} s → ${seconds} s`,
            `${fact.evidencePath}, where the round length was found, now reads ${now} (live observation seq ${seq}).`,
          );
        }
      }
    }
  }

  /** §19.4: "Base change proposal: …" lines in a builder's NOTES.md become proposals in words (never applied). */
  private noteBuilderProposals(version: number, notesText: string): void {
    const run = this.tryRun();
    if (!run?.live || !notesText) return;
    const now = this.now();
    for (const m of notesText.matchAll(BUILDER_PROPOSAL_RE)) {
      const text = m[1].trim();
      if (text.length < 8) continue;
      const before = run.live.baseProposals?.length ?? 0;
      proposeBaseChange(run, { by: `builder v${version}`, field: 'mission', proposed: null, summary: text, reason: `Written by the builder of v${version} in its NOTES.md.` }, now);
      if ((run.live.baseProposals?.length ?? 0) > before) {
        this.report(eventThreadEntry('phase', `Proposed base change (builder v${version}): ${clipText(text, 300)} — a suggestion in words; the base stays as it is until you change it.`, now));
      }
    }
    this.save();
  }

  // ───────────────────────────── paper budget (§18.1) ─────────────────────────────

  /** Wipes the environment's paper account through env_client.reset() and notes it in the thread. */
  async resetBudget(trigger: string): Promise<BudgetResetResult> {
    const cfg = this.cfg();
    const res = await resetEnvironmentBudget({
      runtime: this.runtime,
      workspace: this.workspace,
      envUrl: this.envUrl(),
      cash: cfg.budgetCash ?? null,
      signal: this.abort.signal,
    });
    const run = this.tryRun();
    if (res.ok && run?.live) {
      run.live.budgetResetVersion = run.live.championVersion;
      this.save();
    }
    if (!this.halted) this.report(eventThreadEntry(res.ok ? 'phase' : 'error', `${trigger}: ${res.detail}`, this.now()));
    return res;
  }

  /**
   * A new champion of a trading run in live action mode starts from a fresh paper budget (resetBudgetOnNewChampion,
   * default on) — once per champion version, also when the run starts again with a champion never reset for.
   */
  private maybeResetBudgetForChampion(trigger: string): void {
    const run = this.tryRun();
    const cfg = run?.config.live;
    const live = run?.live;
    if (!cfg || !live || this.halted || cfg.resetBudgetOnNewChampion === false || cfg.actionMode !== 'live' || !isTradingObjective(cfg)) return;
    if (live.championVersion === null || live.budgetResetVersion === live.championVersion || this.budgetResetPending === live.championVersion) return;
    if (!fs.existsSync(this.layout.envClient)) return;
    const version = live.championVersion;
    this.budgetResetPending = version;
    void this.resetBudget(trigger)
      .catch((err: unknown) => {
        if (!this.halted) console.error(`[localclaude] live run ${this.runId}: paper budget reset failed: ${errorText(err)}`);
      })
      .finally(() => {
        if (this.budgetResetPending === version) this.budgetResetPending = null;
      });
  }

  // ───────────────────────────── lifecycle ─────────────────────────────

  /** Marks the run running and starts setup / live in the background. */
  async begin(): Promise<void> {
    const run = this.run();
    const live = run.live!;
    run.status = 'running';
    run.stopReason = null;
    run.phase = 'setup';
    run.phaseDetail = 'Starting…';
    live.learning = false;
    live.metrics.feedStatus = 'idle';
    live.metrics.feedError = null;
    for (const v of live.versions) {
      if (v.status === 'building' || v.status === 'candidate') {
        v.status = 'failed';
        v.error ??= 'Interrupted before it was evaluated.';
      }
    }
    this.activeMsBase = await this.loadActiveMs();
    this.startedAt = this.now();
    this.save();
    this.mainTask = this.main();
  }

  /**
   * Setup → (approval) → live. With autopilot a failed setup or live start is retried with back-off instead of
   * failing the run (§13.1.2); the next setup attempt's prompt starts with what went wrong.
   */
  private async main(): Promise<void> {
    for (;;) {
      try {
        await this.prepareWorkspace();
        if (this.halted) return;
        if (!(await this.ensureEnvironment('The setup'))) return;
        if (!this.isSetUp()) {
          await this.setup(this.previousAttempt('setup'));
          if (this.halted) return;
          this.noteStageSuccess('setup');
        }
        if (this.needsApproval()) {
          this.awaitApproval('Review and approve the generated reward function to start acting on live data.');
          return;
        }
        await this.goLive();
        if (!this.halted) {
          this.noteStageSuccess('start');
          this.championStartFailures = 0;
        }
        return;
      } catch (err) {
        if (this.halted || isAbortLike(err)) return;
        if (!this.autopilot()) {
          void this.halt('fail', errorText(err));
          return;
        }
        const stage: RetryStage = this.isSetUp() ? 'start' : 'setup';
        const failure = this.failureOf(err);
        console.error(`[localclaude] live run ${this.runId}: ${stageLabel(stage)} failed (autopilot will retry): ${failure.reason}`);
        try {
          await this.stopLiveLoop(false); // anything a half-started live loop left behind (rewarder, runners, feed)
        } catch (stopErr) {
          console.error(`[localclaude] live run ${this.runId}: cleanup after a failed attempt: ${errorText(stopErr)}`);
        }
        if (this.halted) return;
        const delay = await this.recordFailure(stage, failure);
        if (this.halted) return;
        // a champion that does not load is never fixed by waiting: roll back to another version or repair its folder
        if (stage === 'start' && (await this.healChampionStart(failure))) continue;
        if (this.halted) return;
        if (!(await this.waitForRetry(delay))) return;
      }
    }
  }

  /**
   * The live start failed because the champion policy itself does not load (a venv or dependency gone, an edit that
   * broke the import, a corrupt state file read in the constructor). After {@link CHAMPION_START_FAILURES_BEFORE_REPAIR}
   * such attempts in a row the engine rolls back to the newest other version whose policy file exists (versions that
   * ran before first) — the next attempt starts right away (returns true) — or, when there is none, runs a builder
   * session that repairs the champion folder before the scheduled retry (returns false).
   */
  private async healChampionStart(failure: Failure): Promise<boolean> {
    const m = /^Policy v(\d+) failed to start/.exec(failure.reason);
    if (!m) {
      this.championStartFailures = 0;
      return false;
    }
    this.championStartFailures++;
    if (this.championStartFailures < CHAMPION_START_FAILURES_BEFORE_REPAIR) return false;
    const run = this.run();
    const live = run.live!;
    const broken = Number(m[1]);
    const attempts = this.championStartFailures;
    const fallback = this.rollbackCandidate(broken);
    if (fallback !== null) {
      this.promoteVersion(run, fallback, `Rolled back to v${fallback} because v${broken} failed to start ${attempts} times in a row.`);
      const v = live.versions.find((x) => x.version === broken);
      if (v) {
        v.error = failure.reason;
        this.setVersionStatus(v, 'failed', `v${broken} failed — ${failure.reason}`);
      }
      this.championRetry = null;
      this.championStartFailures = 0;
      this.recordSelfHeal(`Champion v${broken} does not start (${firstLine(failure.reason)}) — rolled back to v${fallback}, which ran before.`);
      void this.commit(`live: rolled back to v${fallback} (v${broken} failed to start)`);
      return true;
    }
    await this.repairChampion(broken, failure, attempts);
    return false;
  }

  /** The newest other version whose policy file exists: former champions first, then evaluated (rejected) versions. */
  private rollbackCandidate(broken: number): number | null {
    const rank = (status: LivePolicyStatus): number => (status === 'retired' || status === 'champion' ? 0 : status === 'rejected' ? 1 : 9);
    const usable = this.liveState()
      .versions.filter((v) => v.version !== broken && rank(v.status) < 9 && fs.existsSync(this.layout.policyEntry(v.version)))
      .sort((a, b) => rank(a.status) - rank(b.status) || b.version - a.version);
    return usable[0]?.version ?? null;
  }

  /** A builder session repairs the champion folder in place (no other version can take over). */
  private async repairChampion(version: number, failure: Failure, attempts: number): Promise<void> {
    const run = this.run();
    const cfg = this.effectiveCfg();
    this.recordSelfHeal(
      `Champion v${version} does not start (${firstLine(failure.reason)}) and no other version can take over — a builder session repairs ${this.rel.policyDir(version)} now.`,
    );
    if (!(await this.ensureEnvironment('The policy repair'))) return;
    this.setPhase(this.livePhase(), `Repairing champion v${version} (${firstLine(failure.reason, 120)})`);
    const commands = await this.commands(this.rel.observations, version);
    const session = this.deps.createChildSession(run, { title: `Live · ${run.title} · v${version} repair`, iteration: version });
    const prompt = buildPolicyRepairPrompt({
      run,
      cfg,
      runtime: this.runtime,
      commands,
      version,
      error: failure.tail ? `${failure.reason}\n${failure.tail}` : failure.reason,
      attempts,
      environmentInterface: this.interfaceInfo(),
    });
    const outcome = await this.runBuilder(session.id, prompt);
    if (this.halted) return;
    if (outcome.reason === 'error') {
      console.error(`[localclaude] live run ${this.runId}: the policy repair builder failed: ${outcome.error ?? 'unknown error'}`);
    }
    await this.rebuildEnvironment('after the policy repair session');
    this.championRetry = null; // the next attempt must really try to start it
    this.championStartFailures = 0;
    void this.commit(`live: v${version} repaired (failed to start)`);
  }

  private needsApproval(): boolean {
    const run = this.run();
    return !run.config.yolo && run.config.live!.rewardMode !== 'judge' && !run.live!.rewardFunctionApproved;
  }

  private awaitApproval(detail: string): void {
    this.waitingApproval = true;
    this.setPhase('setup', detail);
  }

  /** The user approved the reward function while the engine waits for it. */
  async approve(): Promise<void> {
    if (!this.waitingApproval || this.halted) return;
    this.waitingApproval = false;
    for (;;) {
      try {
        await this.goLive();
        if (!this.halted) this.noteStageSuccess('start');
        return;
      } catch (err) {
        if (this.halted || isAbortLike(err)) return;
        if (!this.autopilot()) {
          void this.halt('fail', errorText(err));
          return;
        }
        try {
          await this.stopLiveLoop(false);
        } catch {
          /* best effort */
        }
        if (this.halted) return;
        const delay = await this.recordFailure('start', this.failureOf(err, ''));
        if (!(await this.waitForRetry(delay))) return;
      }
    }
  }

  // ───────────────────────────── workspace & git ─────────────────────────────

  private async prepareWorkspace(): Promise<void> {
    let isDir = false;
    try {
      isDir = (await fsp.stat(this.workspace)).isDirectory();
    } catch {
      isDir = false;
    }
    if (!isDir) throw new Error(`The project folder no longer exists: ${this.workspace}`);
    this.setPhase('setup', 'Preparing the workspace');
    await fsp.mkdir(this.layout.policies, { recursive: true });
    await fsp.mkdir(this.layout.state, { recursive: true });
    await this.setupGit();
    await this.writeRulesFile();
    // §15.1: a run that already has its interface remembers the client as it is now (a later change re-runs the smoke)
    if (this.tryRun()?.live?.environmentInterface) {
      this.envClientHash = this.fileHash(this.layout.envClient);
      this.envClientSignatures = this.clientSignatures();
    }
    const last = await readLastJsonLine(this.layout.observations);
    const lastSeq = last && typeof last === 'object' ? (last as { seq?: unknown }).seq : null;
    this.lastSeq = typeof lastSeq === 'number' && Number.isInteger(lastSeq) ? Math.max(this.lastSeq, lastSeq) : this.lastSeq;
    this.firstSeq = await this.readFirstSeq();
  }

  private async readFirstSeq(): Promise<number | null> {
    let first: number | null = null;
    await scanLines(this.layout.observations, (line) => {
      const m = /^\{"seq":(\d+)/.exec(line);
      if (m) {
        first = Number(m[1]);
        return false;
      }
      return undefined;
    });
    return first;
  }

  private async setupGit(): Promise<void> {
    const git = this.options.git;
    const ws = this.workspace;
    try {
      const top = await git.topLevel(ws);
      if (top && pathKey(top) !== pathKey(ws)) {
        // Never switch branches of a larger repository the project folder merely lives in.
        this.gitReady = false;
        return;
      }
      if (!top) {
        await git.init(ws);
        await git.ensureGitignore(ws);
      }
      await git.ensureIdentity(ws);
      await this.ensureExcludeBlock();
      const run = this.run();
      if (!(await git.hasCommits(ws))) {
        await git.commitAll(ws, 'live: baseline', { allowEmpty: true });
      } else if (await git.isDirty(ws)) {
        await git.commitAll(ws, run.branch ? 'live: changes made while the run was paused' : 'live: snapshot before run');
      }
      const branch = `reinforce/${this.runId.slice(0, 8)}`;
      if ((await git.currentBranch(ws)) !== branch) await git.switchBranch(ws, branch);
      run.branch = branch;
      this.gitReady = true;
      this.save();
    } catch (err) {
      if (err instanceof GitError && err.exitCode === null && /not installed/i.test(err.message)) {
        this.gitReady = false; // checkpoints are optional for live runs
        return;
      }
      throw err;
    }
  }

  private async ensureExcludeBlock(): Promise<void> {
    const git = this.options.git;
    const r = await git.run(this.workspace, ['rev-parse', '--git-path', 'info/exclude']);
    const rel = r.stdout.trim();
    const file = path.isAbsolute(rel) ? path.normalize(rel) : path.resolve(this.workspace, rel);
    let text = '';
    try {
      text = await fsp.readFile(file, 'utf8');
    } catch {
      text = '';
    }
    const bare = new Set(['.localclaude/', '.localclaude', '/.localclaude/', '/.localclaude']);
    let changed = false;
    const lines = text.split(/\r?\n/).map((line) => {
      if (bare.has(line.trim())) {
        changed = true;
        return '.localclaude/*';
      }
      return line;
    });
    if (!lines.includes(EXCLUDE_MARKER)) {
      while (lines.length && !lines[lines.length - 1].trim()) lines.pop();
      lines.push(...EXCLUDE_BLOCK);
      changed = true;
    }
    // §21.2: workspaces whose block predates the history adapter keep it versioned as well
    for (const keep of ['!.localclaude/live/history_adapter.py', '!.localclaude/live/history_adapter.mjs']) {
      if (!lines.includes(keep)) {
        lines.push(keep);
        changed = true;
      }
    }
    // a custom policy folder directly inside .localclaude/live stays versioned as well
    const custom = /^\.localclaude\/live\/([^/]+)$/.exec(this.rel.policies);
    if (custom && this.rel.policies !== DEFAULT_POLICY_DIR) {
      const keep = `!.localclaude/live/${custom[1]}/`;
      if (!lines.includes(keep)) {
        lines.push(keep);
        changed = true;
      }
    }
    if (changed) {
      await fsp.mkdir(path.dirname(file), { recursive: true });
      await fsp.writeFile(file, `${lines.join('\n')}\n`, 'utf8');
    }
  }

  /**
   * §20: a run gets a drafted mission and looked-up base facts when its policy ACTS on something — trading, live actions
   * against an environment, or a managed environment it controls — not only for the trading desk.
   */
  private needsMission(): boolean {
    const run = this.tryRun();
    const cfg = run?.config.live;
    if (!run || !cfg) return false;
    return isTradingObjective(cfg) || cfg.actionMode === 'live' || (run.config.environment?.length ?? 0) > 0;
  }

  /** §20: HEAD now (after pending commits), or null when checkpoints are off or git failed. */
  private headCommitNow(): Promise<string | null> {
    return this.gitChain.then(async () => {
      if (!this.gitReady) return null;
      try {
        return await this.options.git.headSha(this.workspace);
      } catch {
        return null;
      }
    });
  }

  /**
   * §20: the engine's own audit of a LIVE builder's work since `from` — syntax of the changed files, placeholder code,
   * removed / skipped / trivial tests, check scripts made to pass trivially, claims of its report that the workspace
   * contradicts. Report-only (mode 'live'); engine-owned data files are ignored. [] when there is no diff base.
   */
  private async auditLiveWork(from: string | null, sessionId: string | null): Promise<AuditFinding[]> {
    if (!from || this.halted) return [];
    const rel = this.rel;
    try {
      const audit = await auditWork({
        workspace: this.workspace,
        git: this.options.git,
        fromCommit: from,
        builderReport: this.sessionTail(sessionId),
        goal: this.cfg().objective,
        successCriteria: '',
        requirements: [],
        checks: [],
        results: [],
        reviewer: null,
        signal: this.abort.signal,
        mode: 'live',
        ignore: [
          rel.samples,
          rel.observations,
          rel.steps,
          rel.rules,
          rel.trainObservations,
          `${rel.root}/reward_rules.generated.json`,
          // §21.2: engine-owned evidence and helper modules
          rel.calibration,
          rel.evidenceReport,
          rel.calibrationLib,
          rel.featuresLib,
        ],
        now: () => this.now(),
      });
      return audit.findings.filter((f) => LIVE_AUDIT_KINDS.has(f.kind) && f.severity !== 'info');
    } catch (err) {
      if (this.halted || isAbortLike(err)) return [];
      console.error(`[localclaude] live run ${this.runId}: the builder audit failed: ${errorText(err)}`);
      return [];
    }
  }

  /** §20: reports the audit of a builder's work in the thread and returns the footer for the version summary ('' = clean). */
  private reportLiveAudit(who: string, findings: readonly AuditFinding[]): string {
    if (!findings.length || this.halted) return '';
    const lines = findings.slice(0, 6).map(auditLine);
    this.report(
      eventThreadEntry(
        'error',
        `Audit of ${who}: ${findings.length} problem${findings.length === 1 ? '' : 's'} the run found in the builder's work — ${lines.join(' · ')}${findings.length > 6 ? ' · …' : ''}`,
        this.now(),
      ),
    );
    return `Audit by the run: ${lines.join('; ')}${findings.length > 6 ? '; …' : ''}`;
  }

  /** Commits everything (serialized). Returns the sha, or null when checkpoints are off or git failed. */
  private commit(message: string): Promise<string | null> {
    const next = this.gitChain.then(async () => {
      if (!this.gitReady) return null;
      try {
        const res = await this.options.git.commitAll(this.workspace, message);
        return res.sha;
      } catch (err) {
        console.error(`[localclaude] live run ${this.runId}: git commit failed: ${errorText(err)}`);
        return null;
      }
    });
    this.gitChain = next.catch(() => null);
    return next;
  }

  private async writeRulesFile(): Promise<void> {
    const cfg = this.cfg();
    const data = {
      objective: cfg.objective,
      rewardMode: cfg.rewardMode,
      rewardDelaySteps: this.rewardDelay(),
      rewardRules: cfg.rewardRules.map((r) => ({ id: r.id, sign: r.sign, weight: r.weight, description: r.description, definition: r.definition ?? null })),
    };
    await writeFileAtomic(this.layout.rules, `${JSON.stringify(data, null, 2)}\n`);
  }

  /**
   * Re-writes rules.json after the user edited rules (weights apply to the next scored step). §14.1: a run whose
   * rules were all removed derives new ones instead of scoring nothing.
   */
  async onRulesChanged(): Promise<void> {
    if (!this.halted && !this.cfg().rewardRules.length) {
      try {
        await this.deriveRulesNow('cleared');
      } catch (err) {
        if (!this.halted && !isAbortLike(err)) console.error(`[localclaude] live run ${this.runId}: rule derivation failed: ${errorText(err)}`);
      }
    }
    await this.writeRulesFile().catch(() => undefined);
  }

  // ───────────────────────────── self-derived reward rules (§14.1) ─────────────────────────────

  /** The user's own words: the objective plus what was said in the run thread (rule derivation input). */
  private userText(): string {
    const run = this.run();
    const said = (run.thread ?? [])
      .filter((e): e is Extract<RunThreadEntry, { kind: 'user' }> => e.kind === 'user')
      .map((e) => e.text.trim())
      .filter(Boolean)
      .slice(-12);
    return [run.config.live!.objective, run.config.goal, ...said].filter(Boolean).join('\n');
  }

  /** Up to `count` observations for the derivation: the recorded samples, else the newest live observations. */
  private async recentSamples(count = DERIVATION_SAMPLES): Promise<unknown[]> {
    const out: unknown[] = [];
    try {
      await scanLines(this.layout.samples, (line) => {
        try {
          out.push(JSON.parse(line));
        } catch {
          /* skip */
        }
        return out.length >= count ? false : undefined;
      });
    } catch {
      /* no samples file */
    }
    if (out.length) return out.slice(0, count);
    return this.history.slice(-count).map((h) => h.observation);
  }

  /**
   * Derives the reward rules from the objective, the user's words, the project and a few observations (§14.1):
   * sets them on the config (source 'derived'), records `live.derivedRules`, posts a coordinator entry with the
   * explanation + rules and a `rules_derived` event, and writes rules.json. Never leaves the run without rules.
   */
  private async deriveRulesNow(reason: 'setup' | 'cleared' | 'requested'): Promise<DerivedRewardRules> {
    const run = this.run();
    const cfg = run.config.live!;
    this.setPhase(run.phase, 'Working out the reward rules from the objective and the project');
    const settings = this.deps.getSettings();
    const derived = await deriveRewardRules({
      objective: cfg.objective,
      userText: this.userText(),
      workspace: this.workspace,
      feedSamples: await this.recentSamples(),
      ollama: this.deps.getOllama(),
      model: judgeModelOf(run.config),
      signal: this.modelSignal(),
      keepAlive: settings.keepAlive,
    });
    if (this.halted) return derived;
    const current = this.run();
    const rulesBefore = current.config.live!;
    current.config = { ...current.config, live: { ...current.config.live!, rewardRules: derived.rules } };
    logBaseChanges(
      current,
      baseChangesBetween(rulesBefore, current.config.live!, reason === 'setup' ? 'run (first draft)' : reason === 'cleared' ? 'run (the rules were removed)' : 'run (asked to work them out again)'),
      this.now(),
    );
    const live = current.live!;
    const now = this.now();
    live.derivedRules = { at: now, explanation: derived.explanation, sources: derived.sources, model: derived.model ?? '' };
    const why = reason === 'setup' ? 'No reward rules were given, so I worked them out from the objective and the project.' : reason === 'cleared' ? 'The reward rules were removed, so I worked out new ones.' : 'I worked the reward rules out again.';
    this.report({
      id: newThreadEntryId(),
      at: now,
      kind: 'coordinator',
      text: `${why}\n\n${derived.explanation}\n\n**Reward rules**\n${describeDerivedRules(derived.rules)}\n\nEdit them freely in SETTINGS or say "change the rules …".`,
      replyTo: null,
      configPatch: null,
      patchState: null,
    });
    this.report(
      eventThreadEntry(
        'rules_derived',
        `Derived ${derived.rules.length} reward rules from ${derived.sources.length ? derived.sources.slice(0, 5).join(', ') : 'the objective'}${derived.model ? ` (${derived.model})` : ' (defaults — no model answer)'}: ${derived.rules.map((r) => `${r.sign} ${r.description}`).join('; ')}`,
        now,
      ),
    );
    this.save();
    await this.writeRulesFile().catch(() => undefined);
    return derived;
  }

  /**
   * §18: drafts the run's mission (the standing brief: how often a real action is allowed, when to act, what to look
   * for, the constraints) plus the episode length and the entry limit, from the objective, the user's words, the
   * project docs, ENVIRONMENT.md and sample observations. Numbers the user already set are kept.
   */
  private async deriveMissionNow(samples: readonly unknown[]): Promise<void> {
    this.missionLookedUp = true; // once per engine: setup and the live start must not both ask the model
    const run = this.run();
    const cfg = run.config.live!;
    this.setPhase(run.phase, 'Working out the mission from the objective and the project');
    let notes: string | null = null;
    try {
      notes = (await fsp.readFile(this.layout.envNotes, 'utf8')).slice(0, 4000);
    } catch {
      notes = null;
    }
    const settings = this.deps.getSettings();
    const draft = await deriveMission({
      objective: cfg.objective,
      userText: this.userText(),
      workspace: this.workspace,
      feedSamples: samples.length ? [...samples] : await this.recentSamples(),
      ollama: this.deps.getOllama(),
      model: judgeModelOf(run.config),
      signal: this.modelSignal(),
      keepAlive: settings.keepAlive,
      environmentNotes: notes,
      existingMission: cfg.mission?.trim() || null,
      // §21.2: the presets follow what the run measured
      evidence: run.live?.evidence?.adapterOk ? run.live.evidence.findings : null,
    });
    if (this.halted) return;
    const current = this.run();
    const liveCfg = current.config.live!;
    // §19.1: a mission the user wrote stays word for word — the draft only adds the numbers and the facts
    const own = liveCfg.mission?.trim() || null;
    const named = draft.presets.filter((p) => !draft.mission.includes(p.split(':')[0].trim()));
    const drafted = named.length ? `${draft.mission}\nPresets to start from:\n${named.map((p) => `- ${p}`).join('\n')}` : draft.mission;
    const mission = own ?? drafted;
    const next: LiveConfig = {
      ...liveCfg,
      mission,
      episodeSeconds: liveCfg.episodeSeconds ?? draft.episodeSeconds,
      maxEntriesPerEpisode: liveCfg.maxEntriesPerEpisode ?? draft.maxEntriesPerEpisode,
      baseFacts: liveCfg.baseFacts?.length ? liveCfg.baseFacts : draft.facts,
    };
    current.config = { ...current.config, live: next };
    const limits = missionLimitsLine(next);
    const now = this.now();
    // §19: the first draft opens the change log
    logBaseChanges(current, baseChangesBetween(liveCfg, next, own ? 'run (looked up the facts behind your mission)' : 'run (first draft)'), now);
    const facts = next.baseFacts ?? [];
    const factLines = facts.map((f) => `- ${f.verified ? '✓' : '?'} ${f.text} — ${f.source}`).join('\n');
    const locked = isBaseLocked(next);
    this.report({
      id: newThreadEntryId(),
      at: now,
      kind: 'coordinator',
      text: [
        own
          ? `I looked up how the environment works for your mission${draft.model ? '' : ` (the model gave no usable answer — ${draft.problem})`}. Your mission stays word for word.`
          : `I looked up how the environment works and wrote down the base every version works from${draft.model ? '' : ` (a default — ${draft.problem})`}.`,
        `**Mission**\n${mission}`,
        limits ? `**Limits**: ${limits}.` : '',
        facts.length ? `**Base facts** (✓ confirmed in the docs or the data · ? my reading, not confirmed)\n${factLines}` : '',
        locked
          ? 'The base is locked: only you change it (SETTINGS → Base, or say "change the mission …"). When the run thinks something in it is wrong it records a proposal under Base → Proposed changes and keeps working — you approve or reject it whenever you like.'
          : 'Edit it any time in SETTINGS → Base or say "change the mission …".',
      ]
        .filter(Boolean)
        .join('\n\n'),
      replyTo: null,
      configPatch: null,
      patchState: null,
    });
    const confirmed = facts.filter((f) => f.verified).length;
    this.report(
      eventThreadEntry(
        'phase',
        `Mission drafted${draft.model ? ` (${draft.model})` : ' (default)'}${limits ? ` — ${limits}` : ''}${facts.length ? ` · ${facts.length} base fact${facts.length === 1 ? '' : 's'}, ${confirmed} confirmed in the docs or the data` : ''}.`,
        now,
      ),
    );
    this.save();
  }

  /** attempts() at the last revision decides whether the audit may revise again (one revision per 5 cycles). */
  private revisionAllowed(): boolean {
    return this.lastRevisionAttempt === null || this.attempts() - this.lastRevisionAttempt >= REVISION_EVERY_CYCLES;
  }

  /** Audit entries of an evaluated candidate and its champion from the stored numbers + the last replay statistics. */
  private auditEntriesOf(candidate: LivePolicyVersion, champion: LivePolicyVersion | null): AuditVersionEntry[] {
    const stats = (v: number) => this.replayAudit.get(v) ?? { objectiveMetric: null, ruleStats: null };
    const entries: AuditVersionEntry[] = [];
    if (champion) {
      entries.push({ version: champion.version, label: 'champion', replayReward: candidate.baselineReplayReward ?? champion.replayReward, ...stats(champion.version) });
    }
    entries.push({ version: candidate.version, label: 'candidate', replayReward: candidate.replayReward, ...stats(candidate.version) });
    return entries;
  }

  /**
   * §14.1 reward alignment audit after an evaluation decision. Stores `live.rewardAudit`; a degenerate verdict under
   * autopilot revises the rules (once per {@link REVISION_EVERY_CYCLES} cycles): derivation with the audit note →
   * `rules_changed` → reward.* regenerated by a builder → every non-retired version re-scored on the same holdout
   * window. Returns true when the rules were revised (the caller must not promote on the old numbers).
   */
  private async auditReward(candidate: LivePolicyVersion, champion: LivePolicyVersion | null, window: EvaluationWindow, stage: 'replay' | 'shadow'): Promise<boolean> {
    const run = this.tryRun();
    if (!run?.live || !run.config.live || this.halted) return false;
    const cfg = run.config.live;
    const settings = this.deps.getSettings();
    let verdict: { verdict: 'aligned' | 'degenerate' | 'unknown'; note: string };
    try {
      verdict = await auditRewardAlignment({
        objective: cfg.objective,
        rules: cfg.rewardRules,
        entries: this.auditEntriesOf(candidate, champion),
        ollama: this.deps.getOllama(),
        model: judgeModelOf(run.config),
        signal: this.modelSignal(),
        keepAlive: settings.keepAlive,
      });
    } catch (err) {
      if (this.halted || isAbortLike(err)) return false;
      verdict = { verdict: 'unknown', note: `The audit could not run: ${firstLine(errorText(err))}` };
    }
    if (this.halted) return false;
    const live = run.live;
    live.rewardAudit = { at: this.now(), verdict: verdict.verdict, note: verdict.note, rebaselined: false };
    this.save();
    if (verdict.verdict !== 'degenerate') return false;
    const where = stage === 'replay' ? `after the holdout replay of v${candidate.version}` : `after shadowing v${candidate.version}`;
    if (!this.autopilot()) {
      this.report(
        eventThreadEntry(
          'phase',
          `Reward audit ${where}: degenerate — ${verdict.note} Autopilot is off, so the rules stay as they are: edit them in SETTINGS or say "change the rules …".`,
          this.now(),
        ),
      );
      return false;
    }
    if (!this.revisionAllowed()) {
      const since = this.attempts() - (this.lastRevisionAttempt ?? 0);
      this.report(
        eventThreadEntry(
          'phase',
          `Reward audit ${where}: degenerate — ${verdict.note} The rules were revised ${since} cycle${since === 1 ? '' : 's'} ago; the next revision is possible after ${REVISION_EVERY_CYCLES} cycles.`,
          this.now(),
        ),
      );
      return false;
    }
    return this.reviseRules(`${where}: ${verdict.note}`, window, candidate);
  }

  /**
   * One rule revision (§14.1): derive again with the audit note → apply (rules_changed) → regenerate reward.* in a
   * builder session → re-baseline. A failed regeneration restores the previous rules and reward files.
   */
  private async reviseRules(auditNote: string, window: EvaluationWindow, candidate: LivePolicyVersion): Promise<boolean> {
    const run = this.run();
    const cfg = run.config.live!;
    const live = run.live!;
    const settings = this.deps.getSettings();
    this.lastRevisionAttempt = this.attempts();
    const previous = cfg.rewardRules.map((r) => ({ ...r }));
    const previousDerived = live.derivedRules ? { ...live.derivedRules, sources: [...live.derivedRules.sources] } : null;
    this.setPhase('evaluating', `Reward audit: degenerate — revising the reward rules`);
    const derived = await deriveRewardRules({
      objective: cfg.objective,
      userText: this.userText(),
      workspace: this.workspace,
      feedSamples: await this.recentSamples(),
      ollama: this.deps.getOllama(),
      model: judgeModelOf(run.config),
      signal: this.modelSignal(),
      keepAlive: settings.keepAlive,
      currentRules: previous,
      auditNote,
    });
    if (this.halted) return false;
    const same = derived.rules.length === previous.length && derived.rules.every((r, i) => r.sign === previous[i].sign && r.description === previous[i].description && (r.definition ?? null) === (previous[i].definition ?? null));
    if (derived.problem || same) {
      this.report(
        eventThreadEntry(
          'phase',
          `Reward audit: degenerate — ${auditNote} ${derived.problem ? `A revision was not possible (${derived.problem}).` : 'The model kept the rules as they are.'} The rules stay unchanged — the reward code is repaired instead.`,
          this.now(),
        ),
      );
      await this.flagBlindRewardFromAudit(auditNote);
      return false;
    }
    // §19: a locked base is changed only by the user — the revision waits as a proposal, the run keeps its rules
    if (isBaseLocked(cfg)) {
      this.changeBase(
        'rewardRules',
        derived.rules,
        'reward audit',
        `Reward rules: ${previous.map((r) => `${r.sign} ${r.description}`).join('; ')} → ${derived.rules.map((r) => `${r.sign} ${r.description}`).join('; ')}`,
        `The reward audit found the reward degenerate (${auditNote}). ${derived.explanation}`,
      );
      // the rules wait for the user; the CODE that measures them may be the real culprit — repaired meanwhile
      await this.flagBlindRewardFromAudit(auditNote);
      return false;
    }
    const now = this.now();
    run.config = { ...run.config, live: { ...run.config.live!, rewardRules: derived.rules } };
    logBaseChanges(run, baseChangesBetween(cfg, run.config.live!, 'reward audit (base unlocked)'), now);
    live.derivedRules = { at: now, explanation: derived.explanation, sources: derived.sources, model: derived.model ?? '' };
    this.report({
      id: newThreadEntryId(),
      at: now,
      kind: 'coordinator',
      text: `The reward audit found the reward degenerate (${auditNote}), so I revised the rules.\n\n${derived.explanation}\n\n**Reward rules**\n${describeDerivedRules(derived.rules)}`,
      replyTo: null,
      configPatch: null,
      patchState: null,
    });
    this.report(
      eventThreadEntry(
        'rules_changed',
        `Reward rules revised after the audit (${firstLine(auditNote, 200)}): ${previous.map((r) => `${r.sign} ${r.description}`).join('; ')} → ${derived.rules.map((r) => `${r.sign} ${r.description}`).join('; ')}. The reward function is regenerated and every version re-scored with it.`,
        now,
      ),
    );
    this.save();
    await this.writeRulesFile().catch(() => undefined);
    const regenerated = await this.regenerateReward(`Reward audit ${auditNote}`, previous);
    if (this.halted) return false;
    if (!regenerated) {
      const current = this.run();
      const revised = current.config.live!;
      current.config = { ...current.config, live: { ...current.config.live!, rewardRules: previous } };
      logBaseChanges(current, baseChangesBetween(revised, current.config.live!, 'run (revision undone — the reward could not be regenerated)'), this.now());
      if (current.live) current.live.derivedRules = previousDerived;
      this.report(eventThreadEntry('error', `The reward function could not be regenerated for the revised rules — the previous rules and reward function stay in force.`, this.now()));
      this.save();
      await this.writeRulesFile().catch(() => undefined);
      return false;
    }
    await this.rebaseline(window, candidate);
    const current = this.tryRun()?.live;
    if (current?.rewardAudit) current.rewardAudit = { ...current.rewardAudit, rebaselined: true };
    this.save();
    return true;
  }

  /** A builder session rewrites reward.* + tests for the rules now in force; verified, then the rewarder restarts. */
  private async regenerateReward(reason: string, previousRules: readonly RewardRule[]): Promise<boolean> {
    const run = this.run();
    if (run.config.live!.rewardMode === 'judge') return true;
    const cfg = this.effectiveCfg();
    const live = run.live!;
    const rel = this.rel;
    if (!(await this.ensureEnvironment('The reward regeneration'))) return false;
    this.setPhase('evaluating', 'Regenerating the reward function for the revised rules');
    const commands = await this.commands(rel.observations, live.championVersion ?? 1);
    const session = this.deps.createChildSession(run, { title: `Live · ${run.title} · reward regeneration`, iteration: 0 });
    const prompt = buildRewardRegeneratePrompt({ run, cfg, runtime: this.runtime, commands, reason, previousRules, environmentInterface: this.interfaceInfo() });
    let outcome = await this.runBuilder(session.id, prompt);
    outcome = await this.finishDeliverables(session.id, outcome, () => this.missingRewardFiles(), [commands.rewardTest], 'evaluating');
    if (this.halted) return false;
    await this.rebuildEnvironment('after the reward regeneration session');
    if (this.halted) return false;
    let problems: string[] =
      outcome.reason === 'error'
        ? [`The reward regeneration builder failed: ${outcome.error ?? 'unknown error'}`]
        : outcome.reason === 'aborted'
          ? ['The reward regeneration builder was stopped before it finished.']
          : [];
    if (!problems.length) problems = await this.verifyReward();
    if (this.halted) return false;
    if (problems.length) {
      await this.restoreRewardFiles();
      this.report(eventThreadEntry('error', `The regenerated reward function did not pass verification: ${problems.join(' · ')}`, this.now()));
      return false;
    }
    await this.markRulesGenerated();
    await this.restartRewarder();
    if (!run.config.yolo) {
      live.rewardFunctionApproved = false;
      this.approvalAfterTask = true;
    }
    await this.commit('live: reward function regenerated (rules revised by the reward audit)');
    return true;
  }

  /**
   * Re-scores the champion, the candidate and the newest other non-retired versions on the same holdout window with
   * the regenerated reward, so no later promotion compares numbers produced by different rewards.
   */
  private async rebaseline(window: EvaluationWindow, candidate: LivePolicyVersion): Promise<void> {
    const live = this.liveState();
    const champion = live.championVersion !== null ? (live.versions.find((v) => v.version === live.championVersion) ?? null) : null;
    const others = live.versions
      .filter((v) => v !== candidate && v !== champion && v.status !== 'retired' && v.status !== 'failed' && v.status !== 'building' && fs.existsSync(this.layout.policyEntry(v.version)))
      .sort((a, b) => b.version - a.version)
      .slice(0, REBASELINE_OTHERS_MAX);
    const targets = [...(champion ? [champion] : []), candidate, ...others];
    this.setPhase('evaluating', `Re-scoring ${targets.length} version${targets.length === 1 ? '' : 's'} with the revised reward on the holdout window (seq ${window.holdoutStart}–${window.to})`);
    const replay = async (v: LivePolicyVersion): Promise<ReplayResult | null> => {
      try {
        return await this.replayVersion(v.version, window);
      } catch (err) {
        if (this.halted || isAbortLike(err)) throw err;
        console.error(`[localclaude] live run ${this.runId}: re-baseline replay of v${v.version} failed: ${errorText(err)}`);
        return null;
      }
    };
    const championReplay = champion ? await replay(champion) : null;
    if (this.halted) return;
    if (champion && championReplay) champion.replayReward = championReplay.meanReward;
    const lines: string[] = [];
    if (champion) lines.push(`v${champion.version} (champion) ${fmtReward(championReplay?.meanReward ?? null)}`);
    for (const v of [candidate, ...others]) {
      const r = await replay(v);
      if (this.halted) return;
      if (r) v.replayReward = r.meanReward;
      if (championReplay) v.baselineReplayReward = championReplay.meanReward;
      lines.push(`v${v.version} ${fmtReward(v.replayReward)}`);
    }
    this.report(eventThreadEntry('phase', `Re-baselined with the revised reward on the same holdout window: ${lines.join(' · ')}.`, this.now()));
    this.save();
  }

  // ───────────────────────────── rebuild awareness (§14.2) ─────────────────────────────

  /**
   * Merges `.localclaude/environment.json` into the config and rebuilds / restarts every owned environment process
   * whose code changed (the manager reports `rebuilt` / `build_failed` events). A failed build is remembered for the
   * next builder prompt and, under autopilot, noted as a self-heal.
   */
  private async rebuildEnvironment(reason: string): Promise<RebuildReport[]> {
    const env = this.deps.environment;
    const run = this.tryRun();
    if (!env || !run || this.halted) return [];
    try {
      const merged = await mergeEnvironmentFile(run, this.deps.getSettings().shell);
      if (merged.changes.length) {
        this.report(eventThreadEntry('config_changed', `Environment (from .localclaude/environment.json): ${merged.changes.join(' · ')}`, this.now()));
        this.save();
      }
      if (merged.problems.length) this.report(eventThreadEntry('error', `.localclaude/environment.json: ${merged.problems.join(' · ')}`, this.now()));
    } catch (err) {
      console.error(`[localclaude] live run ${this.runId}: environment.json merge failed: ${errorText(err)}`);
    }
    if (!run.config.environment?.length) return [];
    let reports: RebuildReport[] = [];
    try {
      reports = await env.rebuildIfChanged(run, { reason, exclude: [this.rel.policies, LIVE_REL] });
    } catch (err) {
      if (!this.halted) console.error(`[localclaude] live run ${this.runId}: rebuild check failed: ${errorText(err)}`);
      return [];
    }
    for (const r of reports) {
      if (r.action === 'build_failed') {
        this.buildFailure = `${r.name}: ${r.error ?? 'the build failed'}${r.outputTail ? `\n${r.outputTail}` : ''}`;
        if (this.autopilot()) {
          this.recordSelfHeal(`The build of ${r.name} failed after ${r.changedCount} changed file${r.changedCount === 1 ? '' : 's'} (${firstLine(r.error ?? 'unknown error')}) — it keeps running on the old code; the next builder session is asked to fix the build first.`);
        }
      } else if (r.action === 'rebuilt' || r.action === 'restarted') {
        this.buildFailure = null;
      }
    }
    return reports;
  }

  /** Refreshes the "code changed since start" flag of the environment processes for the UI (every CODE_CHECK_INTERVAL_MS). */
  private refreshCodeChanged(run: ReinforceRun, now: number): void {
    const env = this.deps.environment;
    if (!env || this.codeChecking || !run.config.environment?.length || now - this.lastCodeCheckAt < CODE_CHECK_INTERVAL_MS) return;
    this.lastCodeCheckAt = now;
    this.codeChecking = true;
    const specs = run.config.environment;
    void (async () => {
      try {
        for (const spec of specs) {
          if (this.halted) break;
          await env.codeChangedSince(run, spec, { exclude: [this.rel.policies, LIVE_REL] });
        }
      } catch (err) {
        if (!this.halted) console.error(`[localclaude] live run ${this.runId}: code change check failed: ${errorText(err)}`);
      } finally {
        this.codeChecking = false;
      }
    })();
  }

  private async markRulesGenerated(): Promise<void> {
    const rules = this.cfg().rewardRules.map((r) => ({ id: r.id, sign: r.sign, description: r.description }));
    await writeFileAtomic(this.layout.generatedRules, `${JSON.stringify(rules, null, 2)}\n`);
  }

  private async rulesNeedingRegeneration(): Promise<RewardRule[]> {
    let generated: { id: string; sign: string; description: string }[];
    try {
      generated = JSON.parse(await fsp.readFile(this.layout.generatedRules, 'utf8')) as typeof generated;
      if (!Array.isArray(generated)) return [];
    } catch {
      return [];
    }
    return this.cfg().rewardRules.filter((r) => {
      const g = generated.find((x) => x && x.id === r.id);
      return !g || g.sign !== r.sign || g.description !== r.description;
    });
  }

  // ───────────────────────────── active time ─────────────────────────────

  private activeFile(): string {
    return path.join(this.deps.dataDir(), 'reinforce-live', `${this.runId}.json`);
  }

  private async loadActiveMs(): Promise<number> {
    try {
      const data = JSON.parse(await fsp.readFile(this.activeFile(), 'utf8')) as { activeMs?: unknown };
      return typeof data.activeMs === 'number' && data.activeMs >= 0 ? data.activeMs : 0;
    } catch {
      return 0;
    }
  }

  private activeMsNow(): number {
    return this.activeMsBase + (this.activeSince !== null ? this.now() - this.activeSince : 0);
  }

  private async persistActiveMs(): Promise<void> {
    this.lastActivePersist = this.now();
    try {
      await writeFileAtomic(this.activeFile(), JSON.stringify({ activeMs: Math.round(this.activeMsNow()) }));
    } catch {
      /* best effort */
    }
  }

  // ───────────────────────────── harness helpers ─────────────────────────────

  /** Environment of one policy version (incl. LOCALCLAUDE_SOURCE_TAG and LOCALCLAUDE_ENV_URL). */
  private policyEnv(version: number): Record<string, string | undefined> {
    const cfg = this.cfg();
    // §18.3: the harness blocks orders above 3× the mission's entries per round length (a live champion only)
    const cap = liveOrderCap(cfg);
    const capEnv = cap ? { LOCALCLAUDE_ORDER_CAP: String(cap.cap), LOCALCLAUDE_ORDER_CAP_WINDOW_SECONDS: String(cap.windowSeconds) } : {};
    return {
      ...capEnv,
      ...livePolicyEnv({
      ollamaUrl: this.deps.getSettings().ollamaUrl,
      policyModel: cfg.policyModel,
      runId: this.runId,
      liveDir: this.layout.root,
      version,
      sourceTagTemplate: cfg.sourceTagTemplate,
      envUrl: this.envUrl(),
      }),
    };
  }

  /** Environment of the feed adapter / feed test processes (the agent-built adapter reads through env_client). */
  private feedEnv(): Record<string, string | undefined> {
    return { LOCALCLAUDE_RUN_ID: this.runId, LOCALCLAUDE_ENV_URL: this.envUrl() ?? undefined, LOCALCLAUDE_LIVE_DIR: this.layout.root };
  }

  /**
   * §15.1: the environment's HTTP origin — the first environment spec's readyUrl, else the URL of an http feed; null
   * when the run has neither (env_client then uses the default it documented).
   */
  private envUrl(): string | null {
    const run = this.tryRun();
    for (const spec of run?.config.environment ?? []) {
      if (!spec.readyUrl) continue;
      try {
        return new URL(spec.readyUrl).origin;
      } catch {
        /* not a URL */
      }
    }
    const feed = run?.config.live?.feed;
    if (feed?.kind === 'http') {
      try {
        return new URL(feed.url).origin;
      } catch {
        /* not a URL */
      }
    }
    return null;
  }

  /**
   * §15.1: setup stage 0 runs when there is an environment to interface with — an HTTP origin (managed process with a
   * readyUrl, or an http feed) or an agent-built feed that has to find the API itself. A file / replay / command feed
   * without an environment has no API to wrap, so those runs skip the stage (their prompts stay as before).
   */
  private hasEnvironmentApi(): boolean {
    return this.envUrl() !== null || this.tryRun()?.config.live?.feed.kind === 'agent_built';
  }

  /** Current per-decision timeout (a hot config field — read at every decision). */
  private decisionTimeoutMs(): number {
    const seconds = this.tryRun()?.config.live?.decisionTimeoutSeconds;
    return typeof seconds === 'number' && Number.isFinite(seconds) && seconds > 0 ? seconds * 1000 : 5000;
  }

  /** Time a policy runner / the reward module may take to load (a heavy ML policy imports torch on a cold disk). */
  private runnerStartTimeoutMs(): number {
    return Math.max(this.options.runnerStartTimeoutMs, 12 * this.decisionTimeoutMs());
  }

  /** The abort signal of a judge / reflection model call: the run's own plus the per-call budget. */
  private modelSignal(): AbortSignal {
    return AbortSignal.any([this.abort.signal, AbortSignal.timeout(this.options.modelCallTimeoutMs)]);
  }

  private makeRunner(version: number, actionMode: 'shadow' | 'live'): PolicyRunner {
    const engine = this;
    const runner = new PolicyRunner({
      runtime: this.runtime,
      workspace: this.workspace,
      version,
      policyDir: this.layout.policyDir(version),
      stateDir: this.layout.stateDir(version),
      actionMode,
      get decisionTimeoutMs() {
        return engine.decisionTimeoutMs();
      },
      startTimeoutMs: this.runnerStartTimeoutMs(),
      env: this.policyEnv(version),
    });
    this.runnerModels.set(runner, this.cfg().policyModel ?? null);
    return runner;
  }

  private makeRewarder(): RewarderProcess {
    return new RewarderProcess({
      runtime: this.runtime,
      workspace: this.workspace,
      rewardFile: this.layout.reward,
      startTimeoutMs: this.runnerStartTimeoutMs(),
      // §21.8: each observation goes to the reward process once; later windows name it by seq (the process caches it)
      cacheObservations: true,
    });
  }

  /** Swaps in a rewarder running the reward module as it is on disk now (regenerated or repaired). */
  private async restartRewarder(): Promise<void> {
    const old = this.rewarder;
    const next = this.makeRewarder();
    await next.start();
    this.rewarder = next;
    await old?.stop();
    const before = this.rewardDelay();
    this.applyDeclaredDelay();
    if (this.rewardDelay() !== before) await this.writeRulesFile().catch(() => undefined);
  }

  /** True when the runner was started with another policyModel than the config has now. */
  private runnerOutdated(runner: PolicyRunner | null, model: string | null): boolean {
    return !!runner && (this.runnerModels.get(runner) ?? null) !== model;
  }

  /** Harness command lines for the builder; the dry run targets `dryrunVersion`. */
  /**
   * @param dryrunData the observations the dry-run command reads — setup passes the run's own samples (§17: the shared
   * observation log can still hold an earlier run's rows in another shape)
   */
  private async commands(dataRel: string, dryrunVersion = 1, dryrunData?: string): Promise<HarnessCommands> {
    const cfg = this.effectiveCfg();
    const interpreter = await resolveInterpreter(this.runtime, this.workspace);
    const shell = this.deps.getSettings().shell;
    const rel = this.rel;
    const rewardArgs = cfg.rewardMode === 'judge' ? [] : ['--reward', rel.reward];
    const missing = cfg.rewardMode === 'code' ? [] : ['--missing', 'null'];
    // §15.2: the effective delay (declared by the reward module when known), never the raw config value
    const delay = String(this.effectiveDelay());
    return {
      interpreter: interpreter.description,
      rewardTest: renderCommand(
        interpreter,
        harnessScript(this.runtime, 'reward_test'),
        ['--reward', rel.reward, '--tests', rel.rewardTest, '--rules', rel.rules, ...(cfg.rewardMode === 'hybrid' ? ['--allow-null'] : [])],
        shell,
      ),
      dryrun: renderCommand(
        interpreter,
        harnessScript(this.runtime, 'dryrun'),
        ['--policy', rel.policyDir(dryrunVersion), ...rewardArgs, '--rules', rel.rules, '--delay', delay, '--data', dryrunData ?? rel.observations, '--samples', rel.samples, ...missing],
        shell,
      ),
      replay: (version: number) =>
        renderCommand(
          interpreter,
          harnessScript(this.runtime, 'replay'),
          ['--policy', rel.policyDir(version), ...rewardArgs, '--data', dataRel, '--delay', delay, '--rules', rel.rules, ...missing],
          shell,
        ),
      envSmoke: this.hasEnvironmentApi() ? renderCommand(interpreter, rel.envSmoke, [], shell) : null,
      evidence: this.evidenceCommand(interpreter, shell, dryrunData !== undefined),
      historyReplay: this.historyReplayAvailable()
        ? (version: number) =>
            renderCommand(
              interpreter,
              harnessScript(this.runtime, 'history_replay'),
              historyReplayArgs({
                policyDir: rel.policyDir(version),
                adapterFile: rel.historyAdapter,
                history: this.historySources().map((h) => ({ id: h.id, path: h.path })),
                episodesFrom: HISTORY_TRAIN_FRACTION,
                maxEpisodes: HISTORY_REPLAY_MAX_EPISODES,
                calibrationFile: fs.existsSync(this.layout.calibrationTrain) ? rel.calibrationTrain : null,
              }),
              shell,
            )
        : null,
    };
  }

  // ───────────────────────────── history replay (§21.6) ─────────────────────────────

  /**
   * True when versions can be judged on the history: the run has history sources and the adapter defines the optional
   * `synthetic_observation` (checked in its source — the script reports `available: false` when it is not callable).
   */
  private historyReplayAvailable(): boolean {
    if (!this.historySources().length) return false;
    let source = '';
    try {
      source = fs.readFileSync(this.layout.historyAdapter, 'utf8');
    } catch {
      return false;
    }
    return adapterHasSyntheticObservation(source, this.runtime);
  }

  /** One history replay of a version over the holdout rounds (the train-only calibration when it exists). */
  private async historyReplayOf(version: number): Promise<HistoryReplayResult> {
    return runHistoryReplay({
      runtime: this.runtime,
      workspace: this.workspace,
      policyDir: this.layout.policyDir(version),
      adapterFile: this.layout.historyAdapter,
      history: this.historySources().map((h) => ({ id: h.id, path: h.path })),
      episodesFrom: HISTORY_TRAIN_FRACTION,
      episodesTo: 1,
      maxEpisodes: HISTORY_REPLAY_MAX_EPISODES,
      calibrationFile: fs.existsSync(this.layout.calibrationTrain) ? this.layout.calibrationTrain : null,
      timeoutMs: Math.max(HISTORY_REPLAY_TIMEOUT_MS, this.options.replayTimeoutMs),
      signal: this.abort.signal,
      env: this.policyEnv(version),
    });
  }

  /** The figures of a history replay as the version record keeps them. */
  private historyFigures(r: HistoryReplayResult): NonNullable<LivePolicyVersion['historyReplay']> {
    return { episodes: r.episodes, trades: r.trades, winPct: r.winPct, returnPerDollar: r.returnPerDollar, returnPerEpisode: r.returnPerEpisode };
  }

  /**
   * §21.2: the evidence command the builder verifies the history adapter with — history sources by absolute path, the
   * live rows from the sample observations during setup and from this run's own log rows afterwards.
   */
  private evidenceCommand(interpreter: Awaited<ReturnType<typeof resolveInterpreter>>, shell: 'powershell' | 'cmd' | 'bash', setup: boolean): string | null {
    const history = this.historySources();
    const rel = this.rel;
    const observations = setup || !fs.existsSync(this.layout.observations) ? rel.samples : rel.observations;
    if (!history.length && !fs.existsSync(this.layout.samples) && !fs.existsSync(this.layout.observations)) return null;
    const args = evidenceArgs({
      adapterFile: rel.historyAdapter,
      history: history.map((h) => ({ id: h.id, path: h.path })),
      observationsFile: observations,
      outJson: rel.calibration,
      outMd: rel.evidenceReport,
      since: observations === rel.observations ? (this.tryRun()?.createdAt ?? null) : null,
    });
    return renderCommand(interpreter, harnessScript(this.runtime, 'evidence'), args, shell);
  }

  /** @param maxTurns builder steps of this call (default and upper bound: the run's stepsPerIteration) */
  private async runBuilder(sessionId: string, text: string, maxTurns?: number): Promise<RunOutcome> {
    const run = this.run();
    const total = run.config.stepsPerIteration;
    const budget = typeof maxTurns === 'number' && Number.isFinite(maxTurns) && maxTurns > 0 ? Math.min(Math.floor(maxTurns), total) : total;
    this.childSessionId = sessionId;
    this.lastBuilderSessionId = sessionId;
    try {
      return await this.deps.runs.runAndWait(
        sessionId,
        { text },
        { maxAgentTurns: budget, permissionMode: run.config.yolo ? 'bypass' : 'acceptEdits' },
      );
    } catch (err) {
      return { reason: 'error', error: errorText(err) };
    } finally {
      this.childSessionId = null;
      await this.afterBuilderSession();
    }
  }

  /**
   * §15 — after every builder call: an edited `sample_observations.jsonl` is restored from the engine copy (§15.2),
   * and a changed `env_client` re-runs the smoke (§15.1; not while stage 0 itself runs the builder — it runs the
   * smoke explicitly).
   */
  private async afterBuilderSession(): Promise<void> {
    if (this.halted) return;
    try {
      await this.restoreSamplesIfEdited();
    } catch (err) {
      console.error(`[localclaude] live run ${this.runId}: sample restore failed: ${errorText(err)}`);
    }
    // §21.2: the helper modules are engine-owned like the samples
    if (this.helperModulesWritten) {
      try {
        const restored = await this.ensureHelperModules();
        if (restored.length) {
          this.report(eventThreadEntry('error', `Restored ${restored.join(' and ')} — the calibration and feature helpers are written by the run and are not meant to be edited.`, this.now()));
        }
      } catch (err) {
        console.error(`[localclaude] live run ${this.runId}: helper module restore failed: ${errorText(err)}`);
      }
    }
    if (this.interfaceStage || this.halted) return;
    try {
      await this.smokeIfClientChanged();
    } catch (err) {
      console.error(`[localclaude] live run ${this.runId}: environment smoke after the builder session failed: ${errorText(err)}`);
    }
  }

  /**
   * The first builder call of a stage, with the §11.3 exploration budget: the builder gets `explorationTurns` steps to
   * get the required files on disk. A builder that only explored by then ended with 'max_turns' and the files still
   * missing — {@link finishDeliverables} reminds it right away instead of after all stepsPerIteration steps (a slow
   * local model turns that difference into hours of nothing written). A builder that did write them continues in the
   * same session with the remaining steps; one that finished on its own is not touched.
   */
  private async runBuilderWithBudget(
    sessionId: string,
    prompt: string,
    missing: () => MissingDeliverable[],
    phase: ReinforcePhase,
    working: string,
  ): Promise<RunOutcome> {
    const total = this.run().config.stepsPerIteration;
    const exploration = Math.floor(this.options.explorationTurns);
    if (!(exploration > 0) || exploration >= total) return this.runBuilder(sessionId, prompt);
    const outcome = await this.runBuilder(sessionId, prompt, exploration);
    if (this.halted || outcome.reason !== 'max_turns') return outcome;
    const list = missing();
    if (list.length) {
      const paths = list.map((m) => m.path).join(', ');
      console.error(`[localclaude] live run ${this.runId}: the builder used its first ${exploration} steps without creating ${paths} — reminding it now.`);
      this.setPhase(phase, `The builder used its first ${exploration} steps without creating ${paths} — reminding it now`);
      return outcome;
    }
    const remaining = total - exploration;
    this.setPhase(phase, `${working} — continuing with the remaining ${remaining} steps`);
    return this.runBuilder(sessionId, buildContinuePrompt(remaining), remaining);
  }

  private async readNotes(version: number): Promise<{ approach: string; summary: string; text: string }> {
    try {
      const text = (await fsp.readFile(this.layout.notes(version), 'utf8')).slice(0, 16_000);
      return { ...parseNotes(text), text };
    } catch {
      return { approach: '', summary: '', text: '' };
    }
  }

  private nextVersion(): number {
    const live = this.liveState();
    const known = live.versions.reduce((m, v) => Math.max(m, v.version), 0);
    return Math.max(known, highestPolicyFolder(this.workspace, this.rel.policies)) + 1;
  }

  // ───────────────────────────── managed environment (§11.2) & deliverables (§11.3) ─────────────────────────────

  /**
   * Brings the run's managed environment processes to ready before `purpose` (setup, a builder session, the feed).
   * When a process is not ready the phase detail explains why and the ensure is retried with back-off until it works
   * or the run halts. Returns false when the run halted meanwhile.
   */
  private async ensureEnvironment(purpose: string): Promise<boolean> {
    const env = this.deps.environment;
    const initial = this.tryRun();
    if (!env || !initial || !initial.config.environment?.length) return !this.halted;
    env.setActive(this.runId, true);
    const delays = this.options.environmentRetryMs.length ? this.options.environmentRetryMs : [2000];
    for (let attempt = 0; ; attempt++) {
      if (this.halted) return false;
      const run = this.tryRun();
      if (!run) return false;
      let problem: string;
      try {
        const states: EnvironmentProcessState[] = await env.ensure(run);
        const notReady = states.filter((s) => s.status !== 'ready');
        if (!notReady.length) {
          const live = this.tryRun()?.live;
          if (live && !this.feed && live.metrics.feedStatus === 'error' && live.metrics.feedError?.startsWith('Environment')) {
            live.metrics.feedStatus = 'idle';
            live.metrics.feedError = null;
            this.save();
          }
          return !this.halted;
        }
        problem = notReady
          .map((s) => {
            const name = run.config.environment?.find((spec) => spec.id === s.id)?.name || s.id;
            const why = (s.error ?? '').split('\n')[0].trim();
            return `${name} is ${s.status}${why ? ` (${why})` : ''}`;
          })
          .join(' · ');
      } catch (err) {
        problem = errorText(err);
      }
      if (this.halted) return false;
      const delay = delays[Math.min(attempt, delays.length - 1)];
      const current = this.tryRun();
      if (current?.live && !this.feed) {
        current.live.metrics.feedStatus = 'error';
        current.live.metrics.feedError = `Environment not ready: ${problem}`;
        this.queueBroadcast(null);
      }
      if (current) {
        this.setPhase(
          current.phase,
          `Waiting for the environment — ${problem}. ${purpose} starts once it is ready (next try in ${Math.max(1, Math.round(delay / 1000))} s).`,
        );
      }
      await sleepUnlessAborted(delay, this.abort.signal);
    }
  }

  /** Pause / shutdown → only processes without keepRunningWhenPaused; stop / complete / fail → every owned process. */
  private async stopEnvironment(kind: HaltKind): Promise<void> {
    const env = this.deps.environment;
    if (!env) return;
    try {
      env.setActive(this.runId, false);
      const keep = kind === 'pause' || kind === 'shutdown';
      await withTimeout(env.stop(this.runId, keep ? {} : { includeKeepRunning: true }), kind === 'force' ? 3000 : 30_000);
    } catch (err) {
      console.error(`[localclaude] live run ${this.runId}: stopping the environment failed: ${errorText(err)}`);
    }
  }

  /**
   * §11.3: when the builder ended (completed / out of steps) without writing a required file, up to
   * `deliverableNudges` follow-up messages in the same session ask it to create the file now.
   */
  private async finishDeliverables(
    sessionId: string,
    outcome: RunOutcome,
    missing: () => MissingDeliverable[],
    verifyCommands: string[],
    phase: ReinforcePhase,
  ): Promise<RunOutcome> {
    for (let i = 0; i < this.options.deliverableNudges; i++) {
      if (this.halted || (outcome.reason !== 'completed' && outcome.reason !== 'max_turns')) return outcome;
      const list = missing();
      if (!list.length) return outcome;
      this.setPhase(
        phase,
        `The builder has not created ${list.map((m) => m.path).join(', ')} yet — asking it to write ${list.length === 1 ? 'it' : 'them'} now (reminder ${i + 1} of ${this.options.deliverableNudges})`,
      );
      outcome = await this.runBuilder(sessionId, buildDeliverableNudge(list, verifyCommands));
    }
    return outcome;
  }

  private missingSetupFiles(version: number): MissingDeliverable[] {
    const cfg = this.cfg();
    const rel = this.rel;
    const missing: MissingDeliverable[] = [];
    if (cfg.rewardMode !== 'judge') {
      if (!fs.existsSync(this.layout.reward)) missing.push({ path: rel.reward, implement: rewardInterfaceSummary(this.runtime, cfg) });
      if (!fs.existsSync(this.layout.rewardTest)) missing.push({ path: rel.rewardTest, implement: rewardTestInterfaceSummary(this.runtime) });
    }
    if (cfg.feed.kind === 'agent_built' && !agentFeedFile(this.workspace, this.runtime)) {
      missing.push({ path: rel.feed, implement: feedInterfaceSummary(cfg) });
    }
    if (!fs.existsSync(this.layout.policyEntry(version))) {
      missing.push({ path: rel.policyEntry(version), implement: policyInterfaceSummary(this.runtime, cfg) });
    }
    return missing;
  }

  // ───────────────────────────── engine-owned samples (§15.2) ─────────────────────────────

  /** `<dataDir>/reinforce/<runId>/` — the engine's own copies (samples, probe files). */
  private runDataDir(): string {
    return path.join(this.deps.dataDir(), 'reinforce', this.runId);
  }

  private engineSamplesFile(): string {
    return path.join(this.runDataDir(), 'samples.jsonl');
  }

  private engineSamplesHashFile(): string {
    return path.join(this.runDataDir(), 'samples.sha256');
  }

  /** The samples file the dry run reads: the engine copy when it exists, else the workspace file. */
  private samplesForDryrun(): string {
    return fs.existsSync(this.engineSamplesFile()) ? this.engineSamplesFile() : this.layout.samples;
  }

  /** Copies the workspace samples to the engine folder with their sha256 (no-op when the workspace has none). */
  private async mirrorSamples(): Promise<void> {
    let text: string;
    try {
      text = await fsp.readFile(this.layout.samples, 'utf8');
    } catch {
      return;
    }
    await writeFileAtomic(this.engineSamplesFile(), text);
    await writeFileAtomic(this.engineSamplesHashFile(), `${sha256(text)}\n`);
  }

  /**
   * §17: a sample file found in the workspace when setup starts was left by an earlier run or attempt — its shape may
   * differ from what this run's feed delivers (a policy built and checked on it can hold forever on the live data).
   * It is moved to the engine folder, and the engine copy is dropped, before setup records fresh samples.
   */
  private async setAsideStaleSamples(): Promise<void> {
    await this.forgetSamples();
    this.recordedFeedHash = null;
    if (!fs.existsSync(this.layout.samples)) return;
    try {
      await fsp.mkdir(this.runDataDir(), { recursive: true });
      await fsp.copyFile(this.layout.samples, path.join(this.runDataDir(), `samples-before-setup-${this.now()}.jsonl`));
      await fsp.rm(this.layout.samples, { force: true });
    } catch (err) {
      console.error(`[localclaude] live run ${this.runId}: setting the old sample observations aside failed: ${errorText(err)}`);
      return;
    }
    this.report(
      eventThreadEntry(
        'phase',
        `Moved the sample observations found in ${this.rel.samples} aside (left by an earlier run or attempt) — this setup records its own from the feed, so the policy is built and checked on the data it will really see.`,
        this.now(),
      ),
    );
  }

  /**
   * §17: the samples of an agent-built feed come from the adapter itself — the engine runs it (about one observation
   * a second) and keeps what it prints as the run's samples, so the dry run and every setup check see exactly the
   * shape the live loop will deliver. Recorded again whenever the adapter changed. Returns a problem text or null.
   */
  private async recordAgentFeedSamples(): Promise<string | null> {
    const found = agentFeedFile(this.workspace, this.runtime);
    if (!found) return `${this.rel.feed} is missing.`;
    const hash = this.fileHash(found.file);
    if (hash !== null && hash === this.recordedFeedHash && fs.existsSync(this.engineSamplesFile())) return null;
    const cfg = this.effectiveCfg();
    this.setPhase('setup', 'Recording sample observations from the feed adapter');
    const max = Math.max(1, this.options.sampleObservations);
    const timeoutMs = Math.max(this.options.sampleTimeoutMs, 1000 * (max + 10));
    const result = await collectObservations(
      cfg.feed,
      {
        workspace: this.workspace,
        intervalSeconds: Math.min(cfg.intervalSeconds, 1),
        runtime: this.runtime,
        shell: this.deps.getSettings().shell,
        fileFromStart: true,
        replaySpeed: 0,
        backoffMinMs: 1000,
        backoffMaxMs: 4000,
        env: this.feedEnv(),
      },
      max,
      timeoutMs,
    );
    if (this.halted) return null;
    if (!result.observations.length) {
      return `The feed adapter ${this.rel.feed} delivered no observation when the run started it (${result.error ?? `nothing within ${Math.round(timeoutMs / 1000)} s`}). It must keep running and print one JSON observation per line (flush after every line).`;
    }
    await writeFileAtomic(this.layout.samples, `${(await this.withDataContext(cfg, result.observations)).map((o) => safeJson(o)).join('\n')}\n`);
    await this.mirrorSamples();
    this.recordedFeedHash = hash;
    this.report(
      eventThreadEntry(
        'phase',
        `Recorded ${result.observations.length} sample observation${result.observations.length === 1 ? '' : 's'} from the feed adapter — the dry run and the setup checks use exactly what the live loop will see.`,
        this.now(),
      ),
    );
    return null;
  }

  /**
   * §21.1: recorded samples carry the same `context` the live observations will — the extra data sources are polled
   * once (headlines only, no sentiment call: setup stays fast). Observations come back unchanged without sources.
   */
  private async withDataContext(cfg: LiveConfig, observations: readonly unknown[]): Promise<unknown[]> {
    const sources = (cfg.dataSources ?? []).filter((d) => d.enabled !== false);
    if (!sources.length || !observations.length) return [...observations];
    const poller = new DataSourcePoller({ getSources: () => sources, ollama: null, requestTimeoutMs: 10_000 });
    try {
      await poller.pollOnce();
      const latest = poller.latest();
      return observations.map((o) => withContext(o, latest));
    } catch {
      return [...observations];
    } finally {
      await poller.stop().catch(() => undefined);
    }
  }

  /** Drops the engine copy (a fresh setup of an agent-built feed records new samples). */
  private async forgetSamples(): Promise<void> {
    await Promise.all([fsp.rm(this.engineSamplesFile(), { force: true }), fsp.rm(this.engineSamplesHashFile(), { force: true })]);
  }

  /**
   * After a builder session: when the workspace samples differ from the engine copy (edited, or deleted), the engine
   * copy is written back and the thread gets a note. Without an engine copy yet (agent-built feeds record their
   * samples in the setup session) the builder's file is adopted as the engine copy. Returns true when restored.
   */
  private async restoreSamplesIfEdited(): Promise<boolean> {
    let stored: string | null = null;
    try {
      stored = (await fsp.readFile(this.engineSamplesHashFile(), 'utf8')).trim() || null;
    } catch {
      stored = null;
    }
    let text: string | null = null;
    try {
      text = await fsp.readFile(this.layout.samples, 'utf8');
    } catch {
      text = null;
    }
    if (stored === null || !fs.existsSync(this.engineSamplesFile())) {
      // §17: an agent-built feed's samples are recorded by the engine from the adapter itself (verifySetup) — a file
      // the builder wrote (or copied from an older run) is never adopted as the run's samples
      if (this.cfg().feed.kind === 'agent_built') return false;
      if (text !== null && text.trim()) await this.mirrorSamples();
      return false;
    }
    if (text !== null && sha256(text) === stored) return false;
    await writeFileAtomic(this.layout.samples, await fsp.readFile(this.engineSamplesFile(), 'utf8'));
    this.report(
      eventThreadEntry(
        'error',
        `Restored the sample observations — they are not meant to be edited (the builder ${text === null ? 'deleted' : 'changed'} ${this.rel.samples}; the run keeps its own copy and the dry run reads that one).`,
        this.now(),
      ),
    );
    return true;
  }

  // ───────────────────────────── environment interface (§15.1) ─────────────────────────────

  private fileHash(file: string): string | null {
    try {
      return sha256(fs.readFileSync(file));
    } catch {
      return null;
    }
  }

  private interfaceFilesMissing(): MissingDeliverable[] {
    const rel = this.rel;
    const missing: MissingDeliverable[] = [];
    if (!fs.existsSync(this.layout.envClient)) missing.push({ path: rel.envClient, implement: envClientInterfaceSummary(this.runtime) });
    if (!fs.existsSync(this.layout.envSmoke)) missing.push({ path: rel.envSmoke, implement: envSmokeInterfaceSummary() });
    if (!fs.existsSync(this.layout.envNotes)) missing.push({ path: rel.envNotes, implement: envNotesInterfaceSummary() });
    return missing;
  }

  /** The interface as the later prompts carry it (notes + signatures), or null when the client does not exist. */
  private interfaceInfo(): EnvironmentInterfaceInfo | null {
    if (!fs.existsSync(this.layout.envClient)) return null;
    let source = '';
    let notes = '';
    try {
      source = fs.readFileSync(this.layout.envClient, 'utf8').slice(0, 200_000);
    } catch {
      source = '';
    }
    try {
      notes = fs.readFileSync(this.layout.envNotes, 'utf8').slice(0, 8000);
    } catch {
      notes = '';
    }
    const iface = this.tryRun()?.live?.environmentInterface ?? null;
    return {
      clientPath: this.rel.envClient,
      smokePath: this.rel.envSmoke,
      notesPath: this.rel.envNotes,
      notes,
      signatures: parseClientSignatures(source, this.runtime),
      envUrl: this.envUrl(),
      smokeOk: iface ? iface.smokeOk : null,
      smokeDetail: iface?.smokeDetail ?? null,
    };
  }

  private clientSignatures(): string[] {
    try {
      return parseClientSignatures(fs.readFileSync(this.layout.envClient, 'utf8').slice(0, 200_000), this.runtime);
    } catch {
      return [];
    }
  }

  /**
   * Runs `env_smoke` (60 s, read-only, source tag "smoke") against the running environment and records the result in
   * `live.environmentInterface` together with the first paragraph of ENVIRONMENT.md; remembers the client's hash.
   */
  private async runSmoke(): Promise<EnvSmokeResult> {
    const rel = this.rel;
    let res: EnvSmokeResult;
    if (!fs.existsSync(this.layout.envSmoke)) {
      const error = `${rel.envSmoke} is missing.`;
      res = { ok: false, checks: [], detail: error, error };
    } else {
      res = await runEnvSmoke({
        runtime: this.runtime,
        workspace: this.workspace,
        script: this.layout.envSmoke,
        timeoutMs: ENV_SMOKE_TIMEOUT_MS,
        signal: this.abort.signal,
        env: { ...this.policyEnv(this.liveState().championVersion ?? 0), LOCALCLAUDE_SOURCE_TAG: SMOKE_SOURCE_TAG },
      });
    }
    if (this.halted) return res;
    let notes = '';
    try {
      notes = await fsp.readFile(this.layout.envNotes, 'utf8');
    } catch {
      notes = '';
    }
    this.liveState().environmentInterface = {
      at: this.now(),
      clientPath: rel.envClient,
      notesPath: rel.envNotes,
      smokeOk: res.ok,
      smokeDetail: clipText(res.detail, 2000),
      summary: firstParagraph(notes),
    };
    this.envClientHash = this.fileHash(this.layout.envClient);
    this.envClientSignatures = this.clientSignatures();
    this.save();
    return res;
  }

  /**
   * §15.1: a builder session changed env_client (mtime/hash) → the smoke runs again; the thread says how it went, and
   * names existing signatures the session changed or removed (sessions may add read functions, never change these).
   */
  private async smokeIfClientChanged(): Promise<void> {
    const live = this.tryRun()?.live;
    if (!live?.environmentInterface) return;
    const hash = this.fileHash(this.layout.envClient);
    if (hash === null || hash === this.envClientHash) return;
    const after = this.clientSignatures();
    const lost = this.envClientSignatures.filter((s) => !after.includes(s));
    const res = await this.runSmoke();
    if (this.halted) return;
    if (lost.length) {
      this.report(
        eventThreadEntry(
          'error',
          `The builder changed or removed existing env_client signatures (${lost.slice(0, 4).join('; ')}) — earlier policy versions depend on them; sessions may add read functions but must keep existing signatures.`,
          this.now(),
        ),
      );
    }
    this.report(
      eventThreadEntry(
        res.ok ? 'phase' : 'error',
        res.ok
          ? `The builder changed ${this.rel.envClient} — smoke re-run: OK (${res.detail}).`
          : `The builder changed ${this.rel.envClient} — smoke re-run FAILED: ${clipText(res.detail, 600)}. Policies keep using the client; the next builder session is told.`,
        this.now(),
      ),
    );
  }

  private reportInterfaceReady(res: EnvSmokeResult): void {
    this.report(eventThreadEntry('phase', environmentInterfaceSummary(this.clientSignatures(), true, res.detail), this.now()));
    this.setPhase('setup', 'Environment interface ready');
  }

  /**
   * §15.1 — setup stage 0, in the same child session as the rest of the setup: the builder produces `env_client`,
   * `env_smoke` and `ENVIRONMENT.md` from the docs / API / MCP server source, the engine runs the smoke (60 s). A
   * missing file or a failing smoke gets the usual follow-ups in the same session (`deliverableNudges`); when the
   * interface is still not usable the stage throws — the setup attempt fails and autopilot retries it (§13.1.2). A
   * retried setup whose interface already passes its smoke skips the builder part.
   */
  private async setupEnvironmentInterface(session: { id: string }, samples: unknown[], previousAttempt: PreviousAttempt | null): Promise<void> {
    const run = this.run();
    const cfg = this.effectiveCfg();
    const rel = this.rel;
    const existing = { client: fs.existsSync(this.layout.envClient), smoke: fs.existsSync(this.layout.envSmoke), notes: fs.existsSync(this.layout.envNotes) };
    let smokeProblem: string | null = null;
    if (existing.client && existing.smoke && existing.notes) {
      this.setPhase('setup', 'Checking the environment interface built earlier (smoke)');
      const res = await this.runSmoke();
      if (this.halted) return;
      if (res.ok) {
        this.reportInterfaceReady(res);
        return;
      }
      smokeProblem = res.detail;
    }
    this.interfaceStage = true;
    try {
      this.setPhase('setup', 'Building the environment interface');
      const commands = await this.commands(rel.observations, 1);
      const smokeCommand = commands.envSmoke ?? null;
      const prompt = buildEnvironmentInterfacePrompt({
        run,
        cfg,
        runtime: this.runtime,
        smokeCommand,
        envUrl: this.envUrl(),
        samples,
        existing,
        smokeProblem,
        previousAttempt,
      });
      let outcome = await this.runBuilderWithBudget(session.id, prompt, () => this.interfaceFilesMissing(), 'setup', 'Building the environment interface');
      outcome = await this.finishDeliverables(session.id, outcome, () => this.interfaceFilesMissing(), smokeCommand ? [smokeCommand] : [], 'setup');
      const nudges = this.options.deliverableNudges;
      for (let i = 0; ; i++) {
        if (this.halted) return;
        if (outcome.reason === 'error') throw new Error(`The environment interface builder failed: ${outcome.error ?? 'unknown error'}`);
        if (outcome.reason === 'aborted') throw new Error('The environment interface builder was stopped before it finished.');
        const missing = this.interfaceFilesMissing();
        if (missing.length) throw new Error(`The builder did not create ${missing.map((m) => m.path).join(', ')}.`);
        this.setPhase('setup', 'Running the environment smoke check (read-only)');
        const res = await this.runSmoke();
        if (this.halted) return;
        if (res.ok) {
          this.reportInterfaceReady(res);
          return;
        }
        // a failing smoke counts like a missing deliverable: the same follow-ups, then the attempt fails
        if (i >= nudges) throw new Error(`The environment smoke check failed: ${res.detail}`);
        this.setPhase('setup', `The environment smoke check failed — asking the builder to fix it (reminder ${i + 1} of ${nudges}): ${clipText(res.detail, 200)}`);
        outcome = await this.runBuilder(session.id, buildSmokeFailedNudge(res.detail, rel.envSmoke, rel.envClient, smokeCommand));
      }
    } finally {
      this.interfaceStage = false;
    }
  }

  // ───────────────────────────── history & evidence (§21.2) ─────────────────────────────

  /** `cfg.history` resolved against the project folder (absolute paths, safe unique ids). */
  private historySources(): { id: string; path: string; note: string | null }[] {
    const out: { id: string; path: string; note: string | null }[] = [];
    const seen = new Set<string>();
    for (const [i, h] of (this.tryRun()?.config.live?.history ?? []).entries()) {
      if (!h || typeof h.path !== 'string' || !h.path.trim()) continue;
      const raw = h.path.trim();
      const abs = path.isAbsolute(raw) ? path.normalize(raw) : path.resolve(this.workspace, raw);
      let id = (typeof h.id === 'string' && h.id.trim() ? h.id.trim() : `history${i + 1}`).replace(/[^A-Za-z0-9_.-]+/g, '_').slice(0, 60) || `history${i + 1}`;
      while (seen.has(id)) id = `${id}_${i + 1}`;
      seen.add(id);
      out.push({ id, path: abs, note: typeof h.note === 'string' && h.note.trim() ? h.note.trim() : null });
    }
    return out;
  }

  /** What the adapter builder sees of each history source: existence, a listing and the head of one data file. */
  private async historySourceInfos(history: readonly { id: string; path: string; note: string | null }[]): Promise<HistorySourceInfo[]> {
    const infos: HistorySourceInfo[] = [];
    for (const h of history) {
      const info: HistorySourceInfo = { id: h.id, path: h.path, note: h.note, exists: false, listing: [], headFile: null, head: '' };
      let stat: fs.Stats | null = null;
      try {
        stat = await fsp.stat(h.path);
      } catch {
        stat = null;
      }
      if (!stat) {
        infos.push(info);
        continue;
      }
      info.exists = true;
      let headPath: string | null = null;
      if (stat.isDirectory()) {
        let entries: fs.Dirent[] = [];
        try {
          entries = (await fsp.readdir(h.path, { withFileTypes: true })).sort((a, b) => a.name.localeCompare(b.name));
        } catch {
          entries = [];
        }
        info.listing = entries.slice(0, HISTORY_LISTING_MAX).map((e) => (e.isDirectory() ? `${e.name}/` : e.name));
        if (entries.length > HISTORY_LISTING_MAX) info.listing.push(`… ${entries.length - HISTORY_LISTING_MAX} more`);
        const files = entries.filter((e) => e.isFile());
        const first = files.find((e) => DATA_FILE_RE.test(e.name)) ?? files[0] ?? null;
        if (first) {
          headPath = path.join(h.path, first.name);
          info.headFile = first.name;
        } else {
          // one level down: the first data file of the first sub-folder
          const sub = entries.find((e) => e.isDirectory());
          if (sub) {
            try {
              const inner = (await fsp.readdir(path.join(h.path, sub.name), { withFileTypes: true })).filter((e) => e.isFile()).sort((a, b) => a.name.localeCompare(b.name));
              const pick = inner.find((e) => DATA_FILE_RE.test(e.name)) ?? inner[0] ?? null;
              if (pick) {
                headPath = path.join(h.path, sub.name, pick.name);
                info.headFile = `${sub.name}/${pick.name}`;
              }
            } catch {
              /* unreadable sub-folder */
            }
          }
        }
      } else {
        headPath = h.path;
        info.headFile = path.basename(h.path);
      }
      if (headPath) {
        try {
          const fh = await fsp.open(headPath, 'r');
          try {
            const buf = Buffer.alloc(HISTORY_HEAD_CHARS * 2);
            const { bytesRead } = await fh.read(buf, 0, buf.length, 0);
            const text = buf.subarray(0, bytesRead).toString('utf8').replace(/\uFFFD/g, '?');
            info.head = text.split(/\r?\n/).slice(0, HISTORY_HEAD_LINES).join('\n').slice(0, HISTORY_HEAD_CHARS);
          } finally {
            await fh.close();
          }
        } catch {
          info.head = '';
        }
      }
      infos.push(info);
    }
    return infos;
  }

  /** Writes the engine-owned helper modules into the live folder; returns the workspace-relative files it (re)wrote. */
  private async ensureHelperModules(): Promise<string[]> {
    const written: string[] = [];
    const targets = [
      ['lc_calibration', this.layout.calibrationLib, this.rel.calibrationLib],
      ['lc_features', this.layout.featuresLib, this.rel.featuresLib],
    ] as const;
    for (const [asset, target, rel] of targets) {
      let source: string;
      try {
        source = await fsp.readFile(harnessAsset(this.runtime, asset), 'utf8');
      } catch {
        continue;
      }
      let current: string | null = null;
      try {
        current = await fsp.readFile(target, 'utf8');
      } catch {
        current = null;
      }
      if (current === source) continue;
      await fsp.mkdir(path.dirname(target), { recursive: true });
      await writeFileAtomic(target, source);
      written.push(rel);
    }
    this.helperModulesWritten = true;
    return written;
  }

  private adapterMissing(): MissingDeliverable[] {
    return fs.existsSync(this.layout.historyAdapter) ? [] : [{ path: this.rel.historyAdapter, implement: historyAdapterInterfaceSummary(this.runtime) }];
  }

  /**
   * One evidence run: the history sources plus the live rows — the sample observations during setup, this run's own
   * log rows (`--since` the run's creation, §20.6) afterwards.
   */
  private async measureEvidence(stage: 'setup' | 'start' | 'improve'): Promise<EvidenceResult> {
    let observationsFile: string | null = null;
    let since: number | null = null;
    if (stage === 'setup') {
      const samples = this.samplesForDryrun();
      observationsFile = fs.existsSync(samples) ? samples : null;
    } else {
      await this.obsLog.flush();
      observationsFile = fs.existsSync(this.layout.observations) ? this.layout.observations : null;
      since = this.tryRun()?.createdAt ?? null;
    }
    const res = await runEvidence({
      runtime: this.runtime,
      workspace: this.workspace,
      adapterFile: this.layout.historyAdapter,
      history: this.historySources().map((h) => ({ id: h.id, path: h.path })),
      observationsFile,
      outJson: this.layout.calibration,
      outMd: this.layout.evidenceReport,
      // §21.6: the table the history replay lets policies read — fitted on the first part of the history only
      outTrain: this.layout.calibrationTrain,
      trainFraction: HISTORY_TRAIN_FRACTION,
      since,
      timeoutMs: EVIDENCE_TIMEOUT_MS,
      signal: this.abort.signal,
      env: this.feedEnv(),
    });
    if (res.episodeSeconds !== null) this.adapterEpisodeSeconds = res.episodeSeconds;
    return res;
  }

  private storeEvidence(res: EvidenceResult): LiveEvidence {
    const live = this.liveState();
    const evidence: LiveEvidence = {
      at: this.now(),
      sources: res.sources,
      findings: res.findings,
      reportPath: this.rel.evidenceReport,
      calibrationPath: this.rel.calibration,
      signals: res.signals,
      adapterOk: res.adapterOk,
      adapterDetail: res.adapterDetail || res.error || '',
      // §21.8: how long this run's rounds took to reveal their outcomes (the reference reward's delay waits that long)
      outcomeLag: res.outcomeLag,
    };
    live.evidence = evidence;
    this.save();
    return evidence;
  }

  /** "Evidence measured from july_rounds (608 episodes) and live (95): <first finding>" */
  private evidenceEventText(ev: LiveEvidence, lead = 'Evidence measured from'): string {
    const sources = ev.sources
      .filter((s) => s.episodes > 0 || s.rows > 0)
      .map((s) => `${s.id} (${s.episodes} episode${s.episodes === 1 ? '' : 's'})`)
      .join(' and ');
    return `${lead} ${sources || 'no source'}: ${ev.findings[0] ?? 'nothing measurable yet'}`;
  }

  /**
   * §21.2 — the stage "history & evidence" (setup: after the environment interface, before the mission; live start:
   * for runs set up earlier). An adapter that already exists is measured first and only fixed by the builder when the
   * evidence finds it not working; otherwise the builder writes it. A failing adapter never blocks the run: the
   * evidence is stored with `adapterOk: false`, the thread says so, and the run continues without findings.
   */
  private async historyAndEvidenceStage(
    getSession: () => { id: string },
    samples: readonly unknown[],
    previousAttempt: PreviousAttempt | null,
    phase: ReinforcePhase,
  ): Promise<void> {
    const history = this.historySources();
    const existing = fs.existsSync(this.layout.historyAdapter);
    // the stage applies to runs with history sources, and to runs whose adapter was written by hand
    if (!history.length && !existing) return;
    if (!history.length && !samples.length && !(phase !== 'setup' && this.lastSeq > 0)) return;
    await this.ensureHelperModules();
    const rel = this.rel;
    const stage = phase === 'setup' ? 'setup' : 'start';
    let problem: string | null = null;
    if (existing) {
      this.setPhase(phase, 'Measuring the evidence through the history adapter found in the project');
      const res = await this.measureEvidence(stage);
      if (this.halted) return;
      if (res.adapterOk) {
        this.report(eventThreadEntry('phase', `${this.evidenceEventText(this.storeEvidence(res))} (through the history adapter found in the project)`, this.now()));
        return;
      }
      problem = res.adapterDetail || res.error;
    }
    const softFail = (why: string, res: EvidenceResult | null) => {
      if (res) this.storeEvidence(res);
      this.report(
        eventThreadEntry(
          'error',
          `No evidence yet: ${firstLine(why, 600)} — the run continues without it; the policy cannot calibrate on the data until ${rel.historyAdapter} works (the next setup attempt or improvement cycle tries again).`,
          this.now(),
        ),
      );
    };
    const commands = await this.commands(rel.observations, 1, rel.samples);
    const session = getSession();
    const prompt = buildHistoryAdapterPrompt({
      run: this.run(),
      cfg: this.effectiveCfg(),
      runtime: this.runtime,
      evidenceCommand: commands.evidence ?? null,
      history: await this.historySourceInfos(history),
      samples: samples.slice(0, 3),
      existing,
      problem,
      previousAttempt,
      environmentInterface: this.interfaceInfo(),
    });
    const working = existing ? 'Asking the builder to fix the history adapter' : 'Building the history adapter (how old episodes and live observations map to rows)';
    this.setPhase(phase, working);
    let outcome = await this.runBuilderWithBudget(session.id, prompt, () => this.adapterMissing(), phase, working);
    outcome = await this.finishDeliverables(session.id, outcome, () => this.adapterMissing(), commands.evidence ? [commands.evidence] : [], phase);
    const nudges = this.options.deliverableNudges;
    for (let i = 0; ; i++) {
      if (this.halted) return;
      if (outcome.reason === 'error' || outcome.reason === 'aborted') {
        softFail(outcome.reason === 'error' ? `the history adapter builder failed: ${outcome.error ?? 'unknown error'}` : 'the history adapter builder was stopped before it finished', null);
        return;
      }
      if (this.adapterMissing().length) {
        softFail(`the builder did not create ${rel.historyAdapter}`, null);
        return;
      }
      this.setPhase(phase, 'Measuring the evidence from the history and the sample observations');
      const res = await this.measureEvidence(stage);
      if (this.halted) return;
      if (res.adapterOk) {
        this.report(eventThreadEntry('phase', this.evidenceEventText(this.storeEvidence(res)), this.now()));
        return;
      }
      const detail = res.adapterDetail || res.error || 'the adapter produced no row with an outcome';
      if (i >= nudges) {
        softFail(`the history adapter does not work: ${detail}`, res);
        return;
      }
      this.setPhase(phase, `The history adapter does not work yet — asking the builder to fix it (reminder ${i + 1} of ${nudges}): ${clipText(detail, 200)}`);
      outcome = await this.runBuilder(session.id, buildAdapterFixNudge(detail, rel.historyAdapter, commands.evidence ?? null));
    }
  }

  /**
   * §21.2 at the live start: a run that was set up before the evidence existed (or that restarted) gets the stage now
   * — the adapter is reused as it is, a builder is asked only when it is missing or fails — and a reward that reads
   * outcomes from the action is replaced by the reference reward before the champion runner starts.
   */
  private async evidenceAtStart(): Promise<void> {
    const run = this.run();
    const live = run.live!;
    const history = this.historySources();
    if (!history.length && !fs.existsSync(this.layout.historyAdapter)) return;
    if (!history.length && !(this.lastSeq > 0)) return;
    if (live.evidence && live.evidence.at >= this.startedAt) return;
    const samples = await this.recentSamples(3);
    let session: { id: string } | null = null;
    await this.historyAndEvidenceStage(
      () => {
        session ??= this.deps.createChildSession(run, { title: `Live · ${run.title} · history adapter`, iteration: 0 });
        return session;
      },
      samples,
      null,
      this.livePhase(),
    );
    if (this.halted) return;
    if (session) {
      await this.rebuildEnvironment('after the history adapter session');
      if (this.halted) return;
    }
    // a blind reward (§18.4 / §20.6) is replaced right away when the adapter works
    if (run.config.live!.rewardMode === 'judge' || !this.liveState().evidence?.adapterOk) return;
    let source = '';
    try {
      source = (await fsp.readFile(this.layout.reward, 'utf8')).slice(0, 400_000);
    } catch {
      return;
    }
    const reads = outcomeReadsFromAction(source, []);
    if (!reads.length) return;
    this.setPhase(this.livePhase(), 'Replacing the reward that reads outcomes from the action with the reference reward');
    const problem = await this.writeReferenceReward(`the reward read ${reads.map((k) => `action.${k}`).join(', ')}`);
    if (this.halted) return;
    if (problem === null) {
      await this.commit('live: blind reward replaced by the reference reward (history adapter)');
      this.recordSelfHeal(
        `The reward code read ${reads.map((k) => `action.${k}`).join(', ')}, which no decision carries — replaced it with the reference reward from the history adapter before the champion started (a traded decision earns 1/price − 1 per $ when its side wins and −1 when it loses, holds 0). No builder session was needed.`,
      );
    } else {
      console.error(`[localclaude] live run ${this.runId}: the reference reward could not replace the blind reward at start (${problem}).`);
    }
  }

  /** §21.2: fresh evidence before every improvement cycle's builder; returns it with the previous findings. */
  private async refreshEvidenceForCycle(): Promise<{ evidence: LiveEvidence | null; previousFindings: string[] | null }> {
    const live = this.liveState();
    const current = live.evidence ?? null;
    if (!fs.existsSync(this.layout.historyAdapter)) return { evidence: current, previousFindings: null };
    if (!this.historySources().length && !(this.lastSeq > 0)) return { evidence: current, previousFindings: null };
    this.setPhase('improving', "Measuring the evidence from the history and this run's own rounds");
    await this.ensureHelperModules();
    const previous = current?.findings ?? null;
    const res = await this.measureEvidence('improve');
    if (this.halted) return { evidence: current, previousFindings: null };
    const ev = this.storeEvidence(res);
    if (res.adapterOk) {
      const changed = changedFindings(ev.findings, previous);
      this.report(
        eventThreadEntry(
          'phase',
          changed.length ? `${this.evidenceEventText({ ...ev, findings: [] }, 'Evidence refreshed from').replace(/: nothing measurable yet$/, '')} — the run noticed: ${changed[0]}` : this.evidenceEventText(ev, 'Evidence refreshed from'),
          this.now(),
        ),
      );
      // §21.8: the outcome lag may have grown (or the templates changed) — the reference reward is re-rendered when needed
      await this.refreshReferenceReward(true);
      if (this.halted) return { evidence: ev, previousFindings: null };
    } else {
      this.report(eventThreadEntry('error', `The evidence could not be refreshed: ${firstLine(ev.adapterDetail || 'the history adapter produced no rows', 500)}`, this.now()));
    }
    return { evidence: ev, previousFindings: previous };
  }

  /** Copies the current reward files aside (data folder) and returns their text, so a failed replacement can restore them. */
  private async backupRewardFiles(): Promise<{ reward: string | null; test: string | null }> {
    const read = async (file: string) => {
      try {
        return await fsp.readFile(file, 'utf8');
      } catch {
        return null;
      }
    };
    const out = { reward: await read(this.layout.reward), test: await read(this.layout.rewardTest) };
    const ext = this.runtime === 'node' ? 'mjs' : 'py';
    const stamp = this.now();
    try {
      await fsp.mkdir(this.runDataDir(), { recursive: true });
      if (out.reward !== null) await fsp.writeFile(path.join(this.runDataDir(), `reward-before-reference-${stamp}.${ext}`), out.reward, 'utf8');
      if (out.test !== null) await fsp.writeFile(path.join(this.runDataDir(), `reward_test-before-reference-${stamp}.${ext}`), out.test, 'utf8');
    } catch (err) {
      console.error(`[localclaude] live run ${this.runId}: could not copy the reward files aside: ${errorText(err)}`);
    }
    return out;
  }

  /**
   * §21.2: writes the REFERENCE reward (+ tests) rendered from the harness templates — the settled return of the chosen
   * side read through the history adapter — and verifies it with the reward tests. Returns null when it is in place,
   * else why not (the previous files are restored, or the generated ones removed when there were none).
   */
  private async writeReferenceReward(reason: string, opts: { keepDelay?: number | null } = {}): Promise<string | null> {
    const cfg = this.effectiveCfg();
    const rel = this.rel;
    if (cfg.rewardMode === 'judge') return 'the run scores with a judge model';
    if (!fs.existsSync(this.layout.historyAdapter)) return `${rel.historyAdapter} is missing`;
    if (!this.liveState().evidence?.adapterOk) return 'the history adapter has not produced rows with outcomes yet';
    const plus = cfg.rewardRules.find((r) => r.sign === '+');
    const minus = cfg.rewardRules.find((r) => r.sign === '-');
    if (!plus || !minus) return 'the reward rules need at least one + and one − rule';
    const others = cfg.rewardRules.filter((r) => r.id !== plus.id && r.id !== minus.id).map((r) => r.id);
    // §21.8: one whole round plus the time its outcome takes to be revealed (measured on live rounds when known)
    const timing = this.referenceRewardDelay(cfg);
    // a re-render (template changed) never shortens the delay the reward already waits
    const delay = Math.max(timing.delay, opts.keepDelay ?? 0);
    const needs = describeReferenceRewardDelay(timing);
    const covers = delay > timing.delay ? `kept from the previous render — ${timing.delay} would cover ${needs || 'the outcome'}` : needs;
    let rendered: { reward: string; test: string };
    try {
      rendered = await renderReferenceReward(this.runtime, { plusRule: plus.id, minusRule: minus.id, otherRules: others, delay });
    } catch (err) {
      return `the reference reward template could not be read: ${errorText(err)}`;
    }
    const backup = await this.backupRewardFiles();
    await fsp.mkdir(path.dirname(this.layout.reward), { recursive: true });
    await writeFileAtomic(this.layout.reward, rendered.reward);
    await writeFileAtomic(this.layout.rewardTest, rendered.test);
    const problems = await this.verifyReward();
    if (this.halted) return 'the run was stopped';
    if (problems.length) {
      // put back what was there (nothing, when the run had no reward yet)
      if (backup.reward !== null) await writeFileAtomic(this.layout.reward, backup.reward);
      else await fsp.rm(this.layout.reward, { force: true });
      if (backup.test !== null) await writeFileAtomic(this.layout.rewardTest, backup.test);
      else await fsp.rm(this.layout.rewardTest, { force: true });
      this.referenceUnmeasured = [];
      return problems.join(' · ');
    }
    const live = this.liveState();
    live.rewardFunctionPath = rel.reward;
    this.report(
      eventThreadEntry(
        'phase',
        `Wrote the reference reward ${rel.reward} (+ ${rel.rewardTest}) from the history adapter because ${reason}: a traded decision earns 1/price − 1 per $ when its side wins and −1 when it loses, a hold 0 (a counterfactual would reward the leader every step); REWARD_DELAY_STEPS ${delay}${covers ? ` (${covers})` : ''}${others.length ? `; ${others.join(', ')} ${others.length === 1 ? 'stays' : 'stay'} 0 until a builder measures ${others.length === 1 ? 'it' : 'them'}` : ''}. Its ${this.lastRewardTest?.tests ?? 0} tests pass.`,
        this.now(),
      ),
    );
    this.save();
    return null;
  }

  /**
   * §21.8: REWARD_DELAY_STEPS the reference reward needs — a decision can come at the very start of a round, and the
   * environment reveals the outcome only some time after the round ends: one whole round plus that outcome lag (as the
   * evidence measured it on this run's own rounds; up to one more round while fewer than 3 were measured) plus 15
   * observations. Without a round length: the delay in force.
   */
  private referenceRewardDelay(cfg: LiveConfig): ReferenceRewardDelay {
    return referenceRewardDelayOf({
      episodeSeconds: this.adapterEpisodeSeconds ?? cfg.episodeSeconds ?? null,
      intervalSeconds: cfg.intervalSeconds,
      outcomeLag: this.tryRun()?.live?.evidence?.outcomeLag ?? null,
      fallbackSteps: cfg.rewardDelaySteps,
    });
  }

  /** §21.8: why a reference reward is rewritten with a longer delay (the reason in its "Wrote the reference reward" note). */
  private delayGrowthReason(declared: number | null, timing: ReferenceRewardDelay): string {
    if (declared === null) return 'the reference reward declared no REWARD_DELAY_STEPS';
    const lag = timing.outcomeLag;
    return timing.measured && lag
      ? `REWARD_DELAY_STEPS ${declared} ended before outcomes were revealed — the outcome lag grew to ${Math.round(lag.max)} s after a round ends (${lag.n} live rounds)`
      : `REWARD_DELAY_STEPS ${declared} ended before outcomes were revealed — an outcome can take up to one more round to be revealed after its round ends`;
  }

  /**
   * §21.8: the reference reward on disk against what it should be now — never touches a reward that is not one.
   * - `not_reference`: the reward is not the engine's reference reward (or unreadable, or the run uses a judge);
   * - `adequate`: its delay covers the outcome lag and it was rendered from the current templates — nothing is written;
   * - `rewritten`: re-rendered through {@link writeReferenceReward} — `why` `delay`: its REWARD_DELAY_STEPS was shorter
   *   than the outcome lag needs (written with the longer delay); `template`: the harness templates changed since it was
   *   rendered (same delay kept). The caller restarts a running rewarder and commits;
   * - `failed`: re-rendering failed and the previous files are back (`problem` says why).
   */
  private async checkReferenceReward(): Promise<{
    status: 'not_reference' | 'adequate' | 'rewritten' | 'failed';
    why: 'delay' | 'template' | null;
    declared: number | null;
    timing: ReferenceRewardDelay;
    problem: string | null;
  }> {
    const cfg = this.effectiveCfg();
    const timing = this.referenceRewardDelay(cfg);
    type Status = 'not_reference' | 'adequate' | 'rewritten' | 'failed';
    const result = (status: Status, why: 'delay' | 'template' | null = null, declared: number | null = null, problem: string | null = null) => ({ status, why, declared, timing, problem });
    if (cfg.rewardMode === 'judge') return result('not_reference');
    let source: string;
    try {
      source = (await fsp.readFile(this.layout.reward, 'utf8')).slice(0, 400_000);
    } catch {
      return result('not_reference');
    }
    if (referenceRewardOtherRules(source) === null) return result('not_reference');
    const declared = declaredRewardDelaySteps(source);
    if (declared === null || declared < timing.delay) {
      const problem = await this.writeReferenceReward(this.delayGrowthReason(declared, timing));
      return problem === null ? result('rewritten', 'delay', declared) : result('failed', 'delay', declared, problem);
    }
    let outdated = false;
    try {
      outdated = await referenceRewardOutdated(this.runtime, source);
    } catch (err) {
      console.error(`[localclaude] live run ${this.runId}: the reference reward templates could not be read: ${errorText(err)}`);
    }
    if (!outdated) return result('adequate', null, declared);
    const problem = await this.writeReferenceReward(REFERENCE_TEMPLATE_CHANGED, { keepDelay: declared });
    return problem === null ? result('rewritten', 'template', declared) : result('failed', 'template', declared, problem);
  }

  /**
   * §21.8 at the live start (before the rewarder starts) and after every cycle's evidence refresh: a reference reward
   * whose delay is now shorter than the measured outcome lag needs, or that was rendered from older templates, is
   * re-rendered — no builder. Never shortens a delay. `restart`: swap the running rewarder for one reading the new module.
   */
  private async refreshReferenceReward(restart: boolean): Promise<void> {
    if (this.halted) return;
    const check = await this.checkReferenceReward();
    if (this.halted || check.status === 'not_reference' || check.status === 'adequate') return;
    if (check.status === 'failed') {
      console.error(
        `[localclaude] live run ${this.runId}: the reference reward could not be re-rendered (${check.why === 'template' ? 'template changed' : `REWARD_DELAY_STEPS ${check.timing.delay}`}): ${check.problem}`,
      );
      return;
    }
    if (restart && this.rewarder) await this.restartRewarder();
    if (check.why === 'template') {
      await this.commit('live: the reference reward template changed — re-rendered');
      this.recordSelfHeal(
        `${REFERENCE_TEMPLATE_CHANGED[0].toUpperCase()}${REFERENCE_TEMPLATE_CHANGED.slice(1)} (${this.rel.reward} + ${this.rel.rewardTest}, REWARD_DELAY_STEPS ${Math.max(check.timing.delay, check.declared ?? 0)}); its tests pass. No builder session was needed.`,
      );
      return;
    }
    await this.commit(`live: the reference reward waits ${check.timing.delay} steps for the outcome (was ${check.declared ?? 'none'})`);
    const covers = describeReferenceRewardDelay(check.timing);
    this.recordSelfHeal(
      `The reference reward now waits ${check.timing.delay} steps for the outcome instead of ${check.declared ?? 'an undeclared delay'}${covers ? ` (${covers})` : ''} — a traded decision whose outcome came later scored 0. No builder session was needed.`,
    );
  }

  // ───────────────────────────── trade probe & report figures (§15.2) ─────────────────────────────

  /**
   * The dry run produced no trade: is the policy reading the right fields at all? Mutated copies of the (engine-owned)
   * samples — numeric fields × 3, × −3, and the fields the policy's THRESHOLDS name pushed past those values — go
   * through the same dry-run script (policy only); some variant trading means the plumbing works and the plain samples
   * simply carried no edge. Null when there are no samples to mutate.
   */
  private async tradeProbe(version: number): Promise<TradeProbeResult | null> {
    const rows = readSampleRows(this.samplesForDryrun());
    if (!rows.length) return null;
    // decisions do not depend on the reward delay: the probe runs policy-only with delay 1, so every row is a decision
    const delay = 1;
    let policySource = '';
    try {
      policySource = await fsp.readFile(this.layout.policyEntry(version), 'utf8');
    } catch {
      policySource = '';
    }
    const variants = probeSampleVariants(rows, parseThresholds(policySource));
    const dir = path.join(this.runDataDir(), 'probe');
    const out: ProbeVariant[] = [];
    for (const v of variants) {
      if (this.halted) break;
      const file = path.join(dir, `${v.name}.jsonl`);
      await writeFileAtomic(file, `${v.rows.map((r) => safeJson(r)).join('\n')}\n`);
      const dry = await runDryrun({
        runtime: this.runtime,
        workspace: this.workspace,
        policyDir: this.layout.policyDir(version),
        rewardFile: null,
        rulesFile: this.layout.rules,
        delay,
        dataFile: file,
        samplesFile: file,
        missing: 'null',
        timeoutMs: 120_000,
        count: rows.length,
        signal: this.abort.signal,
        env: this.policyEnv(version),
      });
      out.push({ name: v.label, trades: dry.trades, error: dry.ok ? null : (dry.error ?? dry.errors[0]?.message ?? 'the dry run failed') });
    }
    return { traded: out.some((v) => v.trades > 0), variants: out };
  }

  /** §15.2: the measured figures appended under the builder's report (version record + thread policy entry). */
  private verificationFigures(): string {
    const v = this.lastVerification;
    if (!v) return '';
    const parts: string[] = [];
    if (v.rewardTest) {
      parts.push(
        `reward tests ${v.rewardTest.passed} of ${v.rewardTest.tests} passed${v.rewardTest.failed.length ? ` (failed: ${v.rewardTest.failed.map((f) => f.name).join(', ')})` : ''}`,
      );
    }
    parts.push(`dry run ${v.dry.summary} (reward delay ${v.delay}${v.declared ? ', declared by the reward module' : ''})`);
    if (v.dry.steps > 0) {
      parts.push(`${v.dry.distinctRewards} distinct reward total${v.dry.distinctRewards === 1 ? '' : 's'}`);
      parts.push(describeRewardDistribution('hold', v.dry.holdRewards));
      parts.push(describeRewardDistribution('trade', v.dry.tradeRewards));
    }
    parts.push(`${v.dry.trades} trade${v.dry.trades === 1 ? '' : 's'} in ${v.dry.observations} decisions, ${v.dry.explained} explained`);
    if (v.probe) {
      parts.push(`probe with amplified signals: ${v.probe.variants.map((p) => `${p.name} → ${p.trades} trade${p.trades === 1 ? '' : 's'}${p.error ? ' (error)' : ''}`).join('; ')}`);
    }
    // §21.6: how the baseline does on the holdout rounds of the history
    if (v.historyReplay?.ok) parts.push(`history replay: ${describeHistoryReplay(v.historyReplay)}${v.historyReplay.extraTrades ? ` (${v.historyReplay.extraTrades} extra trades in rounds already entered)` : ''}`);
    else if (v.historyReplay?.available) parts.push(`history replay: ${firstLine(v.historyReplay.error ?? 'no figures', 200)}`);
    return `Verified by the run: ${parts.join(' · ')}.`;
  }

  // ───────────────────────────── setup ─────────────────────────────

  private isSetUp(): boolean {
    const run = this.run();
    const live = run.live!;
    if (live.championVersion === null) return false;
    if (!fs.existsSync(this.layout.policyEntry(live.championVersion))) return false;
    return run.config.live!.rewardMode === 'judge' || fs.existsSync(this.layout.reward);
  }

  private setupVersionNumber(): number {
    const live = this.liveState();
    if (live.championVersion === null && live.versions.length && live.versions.every((v) => v.status === 'failed')) {
      const reuse = Math.max(...live.versions.map((v) => v.version));
      live.versions = live.versions.filter((v) => v.version !== reuse);
      return reuse;
    }
    return this.nextVersion();
  }

  private async collectSamples(cfg: LiveConfig): Promise<{ samples: unknown[]; problem: string | null }> {
    if (cfg.feed.kind === 'agent_built') return { samples: [], problem: null };
    this.setPhase('setup', 'Reading sample observations from the feed');
    const result = await collectObservations(
      cfg.feed,
      {
        workspace: this.workspace,
        intervalSeconds: Math.min(cfg.intervalSeconds, 2),
        runtime: this.runtime,
        shell: this.deps.getSettings().shell,
        fileFromStart: true,
        replaySpeed: 0,
        backoffMinMs: 1000,
        backoffMaxMs: 4000,
        env: this.feedEnv(),
      },
      this.options.sampleObservations,
      this.options.sampleTimeoutMs,
    );
    if (result.observations.length) {
      const observations = await this.withDataContext(cfg, result.observations);
      await writeFileAtomic(this.layout.samples, `${observations.map((o) => safeJson(o)).join('\n')}\n`);
      // §15.2: the samples are engine-owned from here on — mirrored with a hash, restored after every builder session
      await this.mirrorSamples();
    }
    return {
      samples: result.observations,
      problem: result.observations.length ? null : `Reading the feed returned no observation${result.error ? `: ${result.error}` : '.'}`,
    };
  }

  /** @param previousAttempt what the previous attempt did wrong (§13.1.2) — the prompt starts with it */
  private async setup(previousAttempt: PreviousAttempt | null = null): Promise<void> {
    const run = this.run();
    const live = run.live!;
    const rel = this.rel;
    // §17: samples left by an earlier run or attempt never describe this run's data
    await this.setAsideStaleSamples();
    const { samples, problem } = await this.collectSamples(this.effectiveCfg());
    if (this.halted) return;
    // §14.1: no rules yet → the run works them out itself (the samples just read help the derivation)
    if (!this.cfg().rewardRules.length) {
      await this.deriveRulesNow('setup');
      if (this.halted) return;
    }
    const version = this.setupVersionNumber();
    const pv = newVersion(version, 'building', rel.policyDir(version), this.now());
    live.versions.push(pv);
    const session = this.deps.createChildSession(run, { title: `Live · ${run.title} · setup`, iteration: 0 });
    pv.sessionId = session.id;
    this.save();
    // §20: the setup audit compares the workspace with this commit
    this.setupAuditFrom = await this.headCommitNow();
    // §15.2: an agent-built feed records its samples in this session — the engine adopts them fresh per attempt
    if (this.cfg().feed.kind === 'agent_built') await this.forgetSamples();
    let commands: HarnessCommands;
    try {
      // §15.1 stage 0: the environment interface, in the same session, before feed / reward / policy
      if (this.hasEnvironmentApi()) {
        await this.setupEnvironmentInterface(session, samples, previousAttempt);
        if (this.halted) return;
      }
      // §21.2 stage "history & evidence": the adapter (written or fixed by the builder), then the measured findings
      await this.historyAndEvidenceStage(() => session, samples, previousAttempt, 'setup');
      if (this.halted) return;
      // §18: the mission every version works from — drafted once for a trading run, then the user's to edit
      if (!this.missionLookedUp && (!this.cfg().mission?.trim() || !this.cfg().baseFacts?.length) && this.needsMission()) {
        await this.deriveMissionNow(samples);
        if (this.halted) return;
      }
      // §21.2 (a): no reward yet and the adapter works → the reference reward, before the builder writes anything
      let referenceReward = false;
      if (this.cfg().rewardMode !== 'judge' && !fs.existsSync(this.layout.reward) && this.liveState().evidence?.adapterOk) {
        this.setPhase('setup', 'Writing the reference reward from the history adapter');
        referenceReward = (await this.writeReferenceReward('no reward existed at setup')) === null;
        if (this.halted) return;
      }
      const cfg = this.effectiveCfg();
      this.setPhase('setup', 'Writing the reward function, tests and baseline policy');
      const existing = {
        reward: fs.existsSync(this.layout.reward),
        tests: fs.existsSync(this.layout.rewardTest),
        feed: cfg.feed.kind === 'agent_built' && fs.existsSync(this.layout.feed),
        policies: live.versions.filter((v) => v.version !== version).map((v) => v.version),
      };
      commands = await this.commands(rel.observations, version, rel.samples);
      const prompt = buildSetupPrompt({
        run,
        cfg,
        runtime: this.runtime,
        version,
        commands,
        samples,
        feedProblem: problem,
        existing,
        previousAttempt,
        buildFailure: this.buildFailure,
        derivedExplanation: live.derivedRules?.explanation ?? null,
        environmentInterface: this.interfaceInfo(),
        evidence: live.evidence ?? null,
        referenceReward,
      });
      const setupVerify = () => (cfg.rewardMode === 'judge' ? [commands.dryrun] : [commands.rewardTest, commands.dryrun]);
      let outcome = await this.runBuilderWithBudget(
        session.id,
        prompt,
        () => this.missingSetupFiles(version),
        'setup',
        'Writing the reward function, tests and baseline policy',
      );
      outcome = await this.finishDeliverables(session.id, outcome, () => this.missingSetupFiles(version), setupVerify(), 'setup');
      let qualityRound = false;
      for (let round = 0; ; ) {
        if (this.halted) return;
        if (outcome.reason === 'error') throw new Error(`The setup builder failed: ${outcome.error ?? 'unknown error'}`);
        if (outcome.reason === 'aborted') throw new Error('The setup builder was stopped before it finished.');
        // §14.2: the builder may have changed code an environment process runs — load it before verifying
        await this.rebuildEnvironment('after the setup builder session');
        if (this.halted) return;
        this.setPhase('setup', 'Verifying the reward tests and the dry run');
        const delayBefore = this.effectiveDelay();
        const { problems, warnings } = await this.verifySetup(version, commands);
        if (this.halted) return;
        // §15.2: the reward module declared its delay in the tests — the commands the builder sees carry it from now on
        if (this.effectiveDelay() !== delayBefore) commands = await this.commands(rel.observations, version, rel.samples);
        if (!problems.length) {
          // quality checks (a reward that cannot tell good from bad, a delay of 1 for settled outcomes, a policy that
          // never trades) get ONE builder round; what remains is accepted and shown in the thread
          if (warnings.length && !qualityRound) {
            qualityRound = true;
            this.setPhase('setup', `Asking the builder to improve the setup (${warnings.length} quality ${warnings.length === 1 ? 'issue' : 'issues'})`);
            outcome = await this.runBuilder(session.id, buildRepairPrompt(warnings, commands, { quality: true }));
            outcome = await this.finishDeliverables(session.id, outcome, () => this.missingSetupFiles(version), setupVerify(), 'setup');
            continue;
          }
          if (warnings.length) this.report(eventThreadEntry('error', `Setup quality notes for v${version}: ${warnings.join(' · ')}`, this.now()));
          break;
        }
        if (round >= this.options.setupRepairRounds) {
          pv.error = problems.join('\n');
          this.setVersionStatus(pv, 'failed', `The setup of v${version} did not pass verification: ${problems.join(' · ')}`);
          throw new Error(`The setup did not pass verification: ${problems.join(' · ')}`);
        }
        round++;
        this.setPhase('setup', `Fixing setup problems (attempt ${round} of ${this.options.setupRepairRounds})`);
        outcome = await this.runBuilder(session.id, buildRepairPrompt(problems, commands));
        outcome = await this.finishDeliverables(session.id, outcome, () => this.missingSetupFiles(version), setupVerify(), 'setup');
      }
    } catch (err) {
      // the attempt is over: a retried setup (§13.1.2) reuses this version number
      if (!this.halted && pv.status === 'building') {
        pv.error = errorText(err);
        this.setVersionStatus(pv, 'failed', `The setup of v${version} failed: ${pv.error}`);
      }
      throw err;
    }
    const cfg = this.cfg();
    const notes = await this.readNotes(version);
    this.noteBuilderProposals(version, notes.text);
    // §15.2: the measured figures go under the builder's own report, so its claims can be checked
    const figures = this.verificationFigures();
    pv.approach = notes.approach || 'baseline';
    pv.summary = [notes.summary, figures].filter(Boolean).join('\n\n');
    pv.signalSummary = this.readSignalSummary(version);
    // §21.6: the baseline's history figures — the champion's side of the first improvement cycle's comparison
    const baselineHistory = this.lastVerification?.historyReplay ?? null;
    pv.historyReplay = baselineHistory?.ok ? this.historyFigures(baselineHistory) : null;
    this.promoteVersion(
      run,
      version,
      `v${version} baseline (${pv.approach}) passed the reward tests and the dry run — it is the champion.${figures ? ` ${figures}` : ''}`,
    );
    live.rewardFunctionPath = cfg.rewardMode === 'judge' ? null : rel.reward;
    live.rewardFunctionApproved = false;
    await this.markRulesGenerated();
    pv.commit = await this.commit(`live: setup — reward function and v${version} baseline`);
    this.setPhase('setup', 'Setup verified');
  }

  private async verifyReward(): Promise<string[]> {
    const cfg = this.cfg();
    const rel = this.rel;
    const problems: string[] = [];
    if (!fs.existsSync(this.layout.reward)) problems.push(`${rel.reward} is missing.`);
    if (!fs.existsSync(this.layout.rewardTest)) problems.push(`${rel.rewardTest} is missing.`);
    if (problems.length) return problems;
    const res = await runRewardTest({
      runtime: this.runtime,
      workspace: this.workspace,
      rewardFile: this.layout.reward,
      testsFile: this.layout.rewardTest,
      rulesFile: this.layout.rules,
      allowNull: cfg.rewardMode === 'hybrid',
      timeoutMs: 120_000,
      signal: this.abort.signal,
    });
    this.declaredDelayFromTests = res.declaredDelay;
    this.lastRewardTest = res;
    let source = '';
    try {
      source = (await fsp.readFile(this.layout.reward, 'utf8')).slice(0, 400_000);
    } catch {
      source = '';
    }
    // §21.2: the reference reward leaves the rules it cannot measure at 0 by design — those stay uncovered on purpose
    const tolerated = referenceRewardOtherRules(source) ?? [];
    const uncovered = res.uncoveredRules.filter((id) => !tolerated.includes(id));
    this.referenceUnmeasured = res.uncoveredRules.filter((id) => tolerated.includes(id));
    const ok = res.ok || (!res.error && res.tests > 0 && !res.failed.length && !uncovered.length);
    if (ok) {
      // §18.4: tests can hand the reward an action with a pnl in it — the live policy never can
      const reads = outcomeReadsFromAction(source, []);
      if (!reads.length) return [];
      return [
        `The reward reads ${reads.map((k) => `action.${k}`).join(', ')} — no action carries an outcome (the policy cannot know it when it acts), so every real step would score the same and nothing could be learned. Score the decision from the observations instead: what the policy saw in history[t].observation and the outcome in LATER observations (e.g. the settled round, the price move); build the tests from histories shaped like the recorded observations.`,
      ];
    }
    if (res.error) problems.push(`Reward tests: ${res.error}`);
    for (const f of res.failed.slice(0, 5)) problems.push(`Reward test ${f.name} failed: ${f.error}`);
    if (uncovered.length) {
      problems.push(`No reward test gives these rules a non-zero value: ${uncovered.join(', ')}.`);
    }
    if (!problems.length) problems.push('The reward tests did not pass.');
    return problems;
  }

  /**
   * Quality checks on a passing dry run — things that make a run learn nothing although every test is green: a
   * reward function that returns the same total for every step, a reward delay of 1 although the objective speaks of
   * settlements / fills known only later, and a policy that never trades in a run that is about trading.
   */
  private setupWarnings(dry: DryrunResult, cfg: LiveConfig, rewardSource = ''): string[] {
    const warnings = this.setupWarningsOf(dry, cfg, rewardSource);
    if (this.referenceUnmeasured.length && cfg.rewardMode !== 'judge') {
      warnings.push(
        `The reference reward (${this.rel.reward}, written by the run from the history adapter) scores the settled return only; ${this.referenceUnmeasured.map((id) => `\`${id}\``).join(', ')} ${this.referenceUnmeasured.length === 1 ? 'stays' : 'stay'} 0 for every step. Measure ${this.referenceUnmeasured.length === 1 ? 'it' : 'them'} from the observations as the rule definition says (keep the settled-return terms as they are), or explain in your report why ${this.referenceUnmeasured.length === 1 ? 'it' : 'they'} cannot be measured.`,
      );
    }
    return warnings;
  }

  private setupWarningsOf(dry: DryrunResult, cfg: LiveConfig, rewardSource = ''): string[] {
    const warnings: string[] = [];
    // §14.1: a rule whose definition names data the reward code never reads is measured wrong
    if (cfg.rewardMode !== 'judge' && rewardSource) {
      for (const u of unusedDefinitions(cfg.rewardRules, rewardSource)) {
        const rule = cfg.rewardRules.find((r) => r.id === u.ruleId);
        warnings.push(
          `Rule "${u.ruleId}" is defined as "${clipText(rule?.definition ?? '', 200)}" but ${this.rel.reward} never reads ${u.tokens.slice(0, 3).map((t) => `\`${t}\``).join(', ')} — measure it as the definition says (or adapt the definition to the fields the feed really delivers).`,
        );
      }
    }
    // a reward that cannot discriminate needs a few scored steps to show; a long declared delay may leave none (§15.2)
    if (dry.steps >= 5 && cfg.rewardMode !== 'judge' && dry.distinctRewards === 1) {
      warnings.push(
        `The reward function returned the same total (${fmtReward(dry.meanReward)}) for all ${dry.steps} scored dry-run steps — it cannot tell good decisions from bad ones. Make the magnitudes depend on the outcome of each decision and score holds counterfactually (smaller magnitudes).`,
      );
    }
    if (dry.observations < 5) return warnings;
    const text = `${cfg.objective}\n${cfg.rewardRules.map((r) => r.description).join('\n')}`;
    const settled = /\bsettl|\bfill(?:s|ed)?\b|\bexpir|\bresolv|\bpayout|\bmatur|round (?:ends|closes|settles)/i.test(text);
    const declared = this.declaredDelayFromTests;
    if (cfg.rewardMode !== 'judge' && cfg.rewardDelayAuto !== false && settled && (declared === null || declared <= 1)) {
      const estimate = Math.max(2, Math.round(300 / Math.max(0.05, cfg.intervalSeconds)));
      warnings.push(
        `The reward module declares ${declared === null ? 'no REWARD_DELAY_STEPS' : 'REWARD_DELAY_STEPS = 1'} although the objective or rules speak of an outcome that is only known later (settlement / fill / expiry). Declare the real number of observations between a decision and the observation that shows its outcome — e.g. about ${estimate} for a 5-minute settlement at one observation every ${cfg.intervalSeconds} s — and compute the reward from those later observations.`,
      );
    }
    return warnings;
  }

  /**
   * §17: checks that make the policy of a run about trading useless on the data it will really see — BLOCKING (the
   * builder gets the repair rounds, then the attempt fails), because such a policy holds forever and every later
   * comparison is between zeros: it never trades, not on the observations the feed delivered and not on their
   * amplified copies (§15.2 probe) — worded as "reads fields that are not there" when every signal it reports stays
   * the same. Attempted orders that the harness blocked count as trades.
   */
  private usefulnessProblems(dry: DryrunResult, cfg: LiveConfig, probe: TradeProbeResult | null, rows: readonly unknown[], history: HistoryReplayResult | null = null): string[] {
    // only runs about trading: elsewhere signals are optional labels and holding can be the whole job
    if (!isTradingObjective(cfg) || dry.observations < 5) return [];
    const over = this.overtradingProblem(dry, cfg);
    if (over) return [over];
    if (dry.trades > 0) return [];
    // §21.6: with a history replay the question is settled on real rounds — trades there count, the probe does not
    const h = history?.ok ? history : null;
    if (h ? h.trades > 0 : probe?.traded) return [];
    const fields = rows.length ? observationFieldPaths(rows[rows.length - 1], 30) : [];
    const fieldText = fields.length
      ? ` The observations the feed delivers have these fields (nested paths; arrays show their first element): ${fields.join('; ')}.`
      : '';
    const tried = [
      probe ? ` Amplified copies of the observations did not make it trade either (${probe.variants.map((p) => `${p.name}: ${p.trades} trade${p.trades === 1 ? '' : 's'}`).join('; ')}).` : '',
      h ? ` It made no trade on the ${h.episodes} history rounds either (${h.decisions} decisions through the history adapter) — a policy that never trades on hundreds of real rounds is dead.` : '',
    ].join('');
    const shadowHint =
      ' If the policy does decide to trade but returns "traded": false because the order was not sent (dry runs never send orders), return "traded": true for the decision itself.';
    const dead = deadSignals(dry.signalStats);
    if (dead) {
      return [
        `On the ${dry.observations} observations the feed really delivers, every signal the policy reports stays the same (${dead}) and it never trades — it reads fields that are not in the observations (or on another scale), so it would hold forever.${tried}${fieldText} Read the values where they really are and make the signals follow the data. Do not lower thresholds or edit the samples to force a trade.`,
      ];
    }
    const fix = `${fieldText}${shadowHint}`;
    return [
      `The policy never trades — none of the ${dry.observations} observations the feed delivers produced a trade (no act() return had "traded": true and no order was attempted).${tried} Check the field names and scales it reads against the observations, nested objects included: a policy that reads a field the feed does not deliver holds forever and earns nothing${cfg.actionMode === 'live' ? ' and places no orders' : ''}.${fix} Fix the cause — do not lower thresholds or edit the samples to force a trade.`,
    ];
  }

  private async verifySetup(version: number, commands: HarnessCommands): Promise<{ problems: string[]; warnings: string[] }> {
    const cfg = this.cfg();
    const rel = this.rel;
    const problems: string[] = [];
    if (!fs.existsSync(this.layout.policyEntry(version))) problems.push(`${rel.policyEntry(version)} is missing.`);
    if (cfg.feed.kind === 'agent_built' && !agentFeedFile(this.workspace, this.runtime)) problems.push(`${rel.feed} is missing.`);
    if (cfg.rewardMode !== 'judge') problems.push(...(await this.verifyReward()));
    if (problems.length) return { problems, warnings: [] };
    // §17: an agent-built feed's samples are recorded from the adapter now (the builder may have just changed it)
    if (cfg.feed.kind === 'agent_built') {
      const problem = await this.recordAgentFeedSamples();
      if (this.halted) return { problems: [], warnings: [] };
      if (problem) return { problems: [problem], warnings: [] };
    }
    // §15.2: the dry run uses the declared delay and the engine-owned samples; a long delay scores fewer steps.
    // §17: ONLY the samples — the shared observation log can still hold an earlier run's rows in another shape.
    const delay = this.effectiveDelay();
    const samplesFile = this.samplesForDryrun();
    const dry = await runDryrun({
      runtime: this.runtime,
      workspace: this.workspace,
      policyDir: this.layout.policyDir(version),
      rewardFile: cfg.rewardMode === 'judge' ? null : this.layout.reward,
      rulesFile: this.layout.rules,
      delay,
      dataFile: samplesFile,
      samplesFile,
      missing: cfg.rewardMode === 'code' ? 'zero' : 'null',
      timeoutMs: 180_000,
      count: delay + 20,
      signal: this.abort.signal,
      env: this.policyEnv(version),
    });
    if (dry.ok) {
      let rewardSource = '';
      if (cfg.rewardMode !== 'judge') {
        try {
          rewardSource = (await fsp.readFile(this.layout.reward, 'utf8')).slice(0, 400_000);
        } catch {
          rewardSource = '';
        }
      }
      const probe = dry.trades === 0 && isTradingObjective(cfg) ? await this.tradeProbe(version) : null;
      if (this.halted) return { problems: [], warnings: [] };
      // §21.6: the baseline on the holdout rounds of the history (figures under the report; a dead policy shows here)
      let historyReplay: HistoryReplayResult | null = null;
      if (this.historyReplayAvailable()) {
        this.setPhase('setup', `Replaying v${version} on the holdout rounds of the history`);
        historyReplay = await this.historyReplayOf(version);
        if (this.halted) return { problems: [], warnings: [] };
      }
      const declared = cfg.rewardDelayAuto !== false && this.declaredDelayFromTests !== null;
      this.lastVerification = { rewardTest: cfg.rewardMode === 'judge' ? null : this.lastRewardTest, dry, probe, historyReplay, delay, declared };
      if (dry.steps === 0) {
        this.report(
          eventThreadEntry(
            'phase',
            `Dry run of v${version}: ${dry.summary} — the reward delay of ${delay} step${delay === 1 ? '' : 's'}${declared ? ' (declared by the reward module)' : ''} exceeds the ${dry.observations} sample observations, so the reward function was checked by its tests only; live steps will be scored once ${delay} later observations exist.`,
            this.now(),
          ),
        );
      }
      const audited = await this.auditLiveWork(this.setupAuditFrom, this.liveState().versions.find((v) => v.version === version)?.sessionId ?? null);
      const auditWarnings = audited.slice(0, 6).map((f) => `Audit by the run: ${auditLine(f)}${f.evidence ? ` (\`${f.evidence.slice(0, 160)}\`)` : ''}`);
      return {
        problems: this.usefulnessProblems(dry, cfg, probe, readSampleRows(samplesFile), historyReplay),
        warnings: [...this.setupWarnings(dry, cfg, rewardSource), ...auditWarnings],
      };
    }
    if (dry.error) problems.push(`Dry run: ${dry.error}`);
    for (const e of dry.errors) problems.push(`Dry run: the policy failed on observation ${e.seq ?? '?'}: ${e.message}`);
    for (const e of dry.rewardErrors) problems.push(`Dry run: the reward function failed on step ${e.seq ?? '?'}: ${e.message}`);
    if (dry.missingRules.length) problems.push(`Dry run: reward() did not return these rule ids: ${dry.missingRules.join(', ')}.`);
    if (!problems.length) problems.push(`The dry run did not pass (${commands.dryrun}).`);
    return { problems, warnings: [] };
  }

  // ───────────────────────────── live loop ─────────────────────────────

  private async seedFromLog(): Promise<void> {
    if (this.seeded) return;
    this.seeded = true;
    const counters = emptyCounters();
    await forEachRunLine(this.layout.steps, this.runId, (s) => {
      const reward = typeof s.reward === 'number' && Number.isFinite(s.reward) ? s.reward : null;
      const version = typeof s.policyVersion === 'number' ? s.policyVersion : null;
      if (reward !== null) {
        addReward(counters, reward);
        if (version !== null) {
          const st = this.statsFor(version);
          st.liveSum += reward;
          st.liveN++;
        }
      }
      const sh = s.shadow as { version?: unknown; reward?: unknown } | null | undefined;
      if (sh && typeof sh.version === 'number' && typeof sh.reward === 'number' && reward !== null) {
        const st = this.statsFor(sh.version);
        st.shadowSum += sh.reward;
        st.shadowN++;
        st.champSum += reward;
        st.champN++;
      }
    });
    this.counters = counters;
    if (counters.rewarded) applyCounters(this.liveState().metrics, counters);
  }

  async goLive(): Promise<void> {
    const run = this.run();
    const cfg = run.config.live!;
    const live = run.live!;
    if (!(await this.ensureEnvironment('Acting on live data'))) return;
    // §14.2: code edited while the run was paused (or by the setup builder) is loaded before the feed starts
    await this.rebuildEnvironment('before starting the feed');
    if (this.halted) return;
    this.setPhase(this.livePhase(), 'Starting the policy runners');
    await this.seedFromLog();
    await this.writeRulesFile();
    // §21.2: a run set up before the evidence existed (or restarted) measures it now; a blind reward is replaced first
    await this.evidenceAtStart();
    if (this.halted) return;
    // §21.8: a reference reward written with a shorter delay than the outcome lag of this run's rounds needs, or rendered
    // from older templates, is rendered again before the rewarder starts
    if (cfg.rewardMode !== 'judge' && this.liveState().evidence?.adapterOk) {
      await this.refreshReferenceReward(false);
      if (this.halted) return;
    }
    if (cfg.rewardMode !== 'judge') {
      this.rewarder = this.makeRewarder();
      await this.rewarder.start();
      // §13.1.6: the reward module may declare the delay its rewards need
      const before = this.rewardDelay();
      this.applyDeclaredDelay();
      if (this.rewardDelay() !== before) await this.writeRulesFile();
    } else {
      this.rewarder = null;
    }
    if (this.halted) return;
    if (!this.missionLookedUp && (!this.cfg().mission?.trim() || !this.cfg().baseFacts?.length) && this.needsMission()) {
      await this.deriveMissionNow([]);
      if (this.halted) return;
    }
    this.maybeResetBudgetForChampion(`v${this.liveState().championVersion ?? '?'} starts acting — paper budget reset so it starts from the same bankroll`);
    await this.checkRewardSightAtStart();
    await this.syncRunners();
    if (this.halted) return;
    if (!this.champion) throw new Error(this.championProblem ?? 'No champion policy could be started.');
    const now = this.now();
    if (cfg.learnEveryMinutes !== null && live.nextLearnAt === null) live.nextLearnAt = now + cfg.learnEveryMinutes * 60_000;
    this.learnMinutesScheduled = cfg.learnEveryMinutes;
    this.activeSince = now;
    this.rewardErrors = 0;
    this.rewardErrorText = null;
    this.rewardErrorSamples = [];
    this.shadowWatch = null;
    this.tickTimer = setInterval(() => this.tick(), this.options.tickMs);
    this.tickTimer.unref?.();
    this.startFeed();
    // §13.1.2: an improvement retry that was pending when the run paused / the app closed is armed again
    const state = run.autopilotState;
    if (this.autopilot() && state?.nextRetryAt !== null && state?.nextRetryAt !== undefined && Object.keys(state.retries).some((k) => k.startsWith('improve'))) {
      this.improveRetryAt = Math.max(now, state.nextRetryAt);
      this.improveFailures = Math.max(this.improveFailures, Object.entries(state.retries).filter(([k]) => k.startsWith('improve')).length);
    } else if (this.autopilot() && this.improveRetryAt === null && this.cycleWasInterrupted() && this.counters.rewarded >= this.options.minRewardedSteps) {
      // a cycle cut short by a pause / restart starts again once the feed delivers (manual-only learning would never re-arm it)
      this.improveRetryAt = now;
    }
    this.setPhase(this.livePhase(), live.challengerVersion !== null ? `Shadowing v${live.challengerVersion}` : null);
  }

  /** The newest version was interrupted (pause / app restart) before it was evaluated. */
  private cycleWasInterrupted(): boolean {
    const live = this.liveState();
    const newest = live.versions.reduce<LivePolicyVersion | null>((m, v) => (!m || v.version > m.version ? v : m), null);
    return (
      !!newest &&
      newest.status === 'failed' &&
      newest.version !== live.championVersion &&
      (newest.error === INTERRUPTED_BY_PAUSE || newest.error === INTERRUPTED_BY_RESTART || newest.error === 'Interrupted before it was evaluated.')
    );
  }

  /** Creates and starts the feed of the run (also used when a self-heal restarts it). */
  private startFeed(): void {
    const run = this.run();
    const cfg = run.config.live!;
    const live = run.live!;
    const now = this.now();
    this.feedStartedAt = now;
    this.feedEnded = false;
    this.feedErrorSince = null;
    live.metrics.feedStatus = 'starting';
    live.metrics.feedError = null;
    // §21.1: the extra data sources — always started, so sources added in SETTINGS / by run_config while the run is
    // live are picked up at the poller's next tick
    const poller = new DataSourcePoller({
      getSources: () => this.tryRun()?.config.live?.dataSources ?? [],
      ollama: this.deps.getOllama(),
      model: judgeModelOf(run.config),
      keepAlive: this.deps.getSettings().keepAlive,
      onState: (states) => {
        const current = this.tryRun()?.live;
        if (current && !this.halted && this.dataSources === poller) {
          current.dataSourceStates = states;
          this.queueBroadcast(null);
        }
      },
    });
    this.dataSources = poller;
    poller.start();
    const engine = this;
    this.feed = createFeed(
      cfg.feed,
      {
        workspace: this.workspace,
        // a hot config field: polling feeds pick up a changed interval at their next wait
        get intervalSeconds() {
          return engine.tryRun()?.config.live?.intervalSeconds ?? cfg.intervalSeconds;
        },
        runtime: this.runtime,
        shell: this.deps.getSettings().shell,
        backoffMinMs: this.options.feedBackoffMinMs,
        backoffMaxMs: this.options.feedBackoffMaxMs,
        env: this.feedEnv(),
      },
      {
        observation: (value) => this.onObservation(value),
        status: (status, error) => this.onFeedStatus(status, error),
        ended: (detail) => this.onFeedEnded(detail),
      },
    );
    this.feed.start();
    this.queueBroadcast(null);
  }

  private onFeedStatus(status: FeedStatus, error: string | null): void {
    const live = this.tryRun()?.live;
    if (!live || this.halted) return;
    live.metrics.feedStatus = status;
    live.metrics.feedError = status === 'running' ? null : error;
    if (status === 'error') this.feedErrorSince ??= this.now();
    else if (status === 'running') this.feedErrorSince = null;
    this.queueBroadcast(null);
  }

  private onFeedEnded(detail: string): void {
    this.feedEnded = true;
    const run = this.tryRun();
    if (!run || this.halted) return;
    if (!run.live?.learning) run.phaseDetail = detail;
    this.save();
  }

  private onObservation(raw: unknown): Promise<void> {
    if (this.halted) return Promise.resolve();
    // §21.1: the latest values of the extra data sources ride along under `context` (log, policies, reward, samples)
    const value = this.dataSources ? withContext(raw, this.dataSources.latest()) : raw;
    const next = this.queue.then(() => this.processObservation(value)).catch((err) => {
      if (!this.halted) console.error(`[localclaude] live run ${this.runId}: observation failed: ${errorText(err)}`);
    });
    this.queue = next;
    return next;
  }

  private async decide(runner: PolicyRunner | null, seq: number, value: unknown): Promise<Decision> {
    const none: Decision = { action: null, error: null, version: null, reasoning: null, signals: null, traded: false };
    if (!runner) return { ...none, error: this.championProblem ?? 'No policy is running.' };
    try {
      const res = await runner.act(seq, value);
      return {
        action: res.action,
        error: null,
        version: runner.version,
        reasoning: res.reasoning ?? null,
        signals: res.signals ?? null,
        traded: res.traded === true,
      };
    } catch (err) {
      return { ...none, error: err instanceof DecisionError ? err.message : errorText(err), version: runner.version };
    }
  }

  private async processObservation(value: unknown): Promise<void> {
    if (this.halted) return;
    const run = this.tryRun();
    if (!run?.live || !run.config.live) return;
    const live = run.live;
    const at = this.now();
    const seq = ++this.lastSeq;
    if (this.firstSeq === null) this.firstSeq = seq;
    this.obsLog.append(`{"seq":${seq},"at":${at},"observation":${safeJson(value)}}`);
    live.metrics.steps++;
    live.metrics.lastObservationAt = at;
    if (live.metrics.feedStatus !== 'running') {
      live.metrics.feedStatus = 'running';
      live.metrics.feedError = null;
    }
    this.feedErrorSince = null;
    // the feed delivers again: self-heal counters start over (§13.1.3) and a pending feed-repair retry is done with
    if (this.feedRestarts > 0 || this.feedRepairFailures > 0 || (run.autopilotState?.retries.feed ?? 0) > 0) {
      this.feedRestarts = 0;
      this.feedRepairFailures = 0;
      this.feedRepairNotBefore = 0;
      this.noteStageSuccess('feed');
    }
    await this.syncRunners();
    if (this.halted) return;
    const championRunner = this.champion ?? null;
    const challengerRunner = this.challenger;
    const [main, shadow] = await Promise.all([
      this.decide(championRunner, seq, value),
      challengerRunner ? this.decide(challengerRunner, seq, value) : Promise.resolve(null),
    ]);
    if (this.halted) return;
    const version = main.version ?? live.championVersion ?? 0;
    const step: LiveStep = {
      seq,
      at,
      observation: previewJson(value),
      action: previewJson(main.action),
      reward: null,
      breakdown: [],
      policyVersion: version,
      shadow: shadow && shadow.version !== null ? { version: shadow.version, action: previewJson(shadow.action), reward: null } : null,
      error: main.error,
      // §12.1: why the policy decided this (holds included) and the values it looked at
      reasoning: main.reasoning,
      signals: main.signals,
    };
    this.history.push({
      seq,
      at,
      traded: main.traded,
      observation: value,
      action: main.action,
      version: main.version,
      shadow: shadow && shadow.version !== null ? { version: shadow.version, action: shadow.action } : null,
      step,
      rewarded: false,
    });
    upsertRecentStep(live.recentSteps, step);
    // §12.3: every instruction applied from this champion version on counts the step (and the trade)
    if (main.version !== null) bumpInstructionImpact(run, main.version, main.traded, at);
    this.watchTrades(live, main, at);
    this.publishDecision(run, main, at, seq);
    // §22.2: every champion decision that traded is a bet the reviews look at
    if (main.traded && !main.error && main.version !== null && main.version === live.championVersion) {
      pushBet(live, betFromDecision({ seq, at, version: main.version, action: main.action, reasoning: main.reasoning, signals: main.signals, observation: value }));
    }
    this.checkBaseFacts(value, seq);
    this.queueBroadcast(step);
    this.watchShadow(live);
    const delay = this.rewardDelay();
    for (const entry of this.history) {
      if (entry.rewarded || entry.seq > seq - delay) continue;
      await this.rewardEntry(entry);
      if (this.halted) return;
    }
    const keep = HISTORY_BEFORE + delay + 2;
    if (this.history.length > keep) this.history.splice(0, this.history.length - keep);
    this.observationsSinceLearn++;
    this.checkLearnTriggers();
  }

  /**
   * Bounds the shadow phase: a challenger that cannot collect `shadowObservations` rewarded shadow steps within
   * shadowPatienceFactor × shadowObservations live observations (a reward path that returns nothing) is rejected, so
   * a dead reward function cannot pin `challengerVersion` and block every later cycle.
   */
  private watchShadow(live: LiveRunState): void {
    const challenger = live.challengerVersion;
    if (challenger === null) {
      this.shadowWatch = null;
      return;
    }
    if (!this.shadowWatch || this.shadowWatch.version !== challenger) this.shadowWatch = { version: challenger, seen: 0 };
    this.shadowWatch.seen++;
    this.maybeAbandonShadow();
  }

  /** Starts the abandon task once the shadow watch is over its limit and no other task runs (also checked after tasks). */
  private maybeAbandonShadow(): void {
    const run = this.tryRun();
    const live = run?.live;
    const cfg = run?.config.live;
    const watch = this.shadowWatch;
    if (!live || !cfg || !watch || this.task || this.halted || live.challengerVersion !== watch.version) return;
    if (watch.seen < Math.ceil(this.shadowTarget(cfg) * this.options.shadowPatienceFactor)) return;
    const pv = live.versions.find((v) => v.version === watch.version);
    if (pv?.status !== 'shadow' || this.statsFor(watch.version).shadowN >= this.shadowTarget(cfg)) return;
    const { version, seen } = watch;
    this.startTask(version, () => this.abandonShadow(version, seen));
  }

  private async abandonShadow(version: number, seen: number): Promise<void> {
    const run = this.run();
    const live = run.live!;
    const cfg = run.config.live!;
    const pv = live.versions.find((v) => v.version === version);
    if (!pv || pv.status !== 'shadow' || live.challengerVersion !== version) return;
    const st = this.statsFor(version);
    const reason = `Only ${st.shadowN} of the ${this.shadowTarget(cfg)} shadow steps were rewarded after ${seen} live observations — the reward function is not scoring them, so the shadow test cannot conclude.`;
    live.challengerVersion = null;
    this.shadowWatch = null;
    pv.error = reason;
    this.setVersionStatus(pv, 'rejected', `v${version} was rejected after shadowing — ${reason}`);
    pv.commit = await this.commit(`live: v${version} rejected (shadow test could not conclude)`);
    this.finishCycle(reason);
    this.noteStageSuccess('improve');
  }

  private async judgeMagnitudes(history: RewardHistoryEntry[], t: number, rules: RewardRule[]): Promise<Record<string, number>> {
    const run = this.run();
    const cfg = run.config.live!;
    const prompt = buildJudgeStepPrompt({ cfg, rules, history, t });
    const signal = this.modelSignal();
    try {
      return await callModelJson<Record<string, number>>({
        ollama: this.deps.getOllama(),
        model: judgeModelOf(run.config),
        system: prompt.system,
        user: prompt.user,
        schema: judgeStepSchema(rules.map((r) => r.id)),
        signal,
        numCtx: Math.min(run.config.contextWindow, 16384),
        temperature: 0,
        validate: (value) => {
          const obj = asObject(value);
          const scores = asObject(obj.scores, 'scores');
          const out: Record<string, number> = {};
          for (const r of rules) {
            const raw = scores[r.id];
            const n = typeof raw === 'number' ? raw : typeof raw === 'string' ? Number(raw) : Number.NaN;
            if (!Number.isFinite(n)) throw new Error(`scores.${r.id} must be a number between 0 and 1`);
            out[r.id] = Math.min(1, Math.max(0, n > 1 && n <= 100 ? n / 100 : n));
          }
          return out;
        },
      });
    } catch (err) {
      if (signal.aborted && !this.abort.signal.aborted) {
        throw new Error(`The judge model did not answer within ${formatDelay(this.options.modelCallTimeoutMs)}.`);
      }
      throw err;
    }
  }

  /** Signed & weighted reward of history[t] (code: rewarder; judge: LLM; hybrid: code, judge for null terms). */
  private async score(history: RewardHistoryEntry[], t: number, cfg: LiveConfig): Promise<ScoreResult> {
    const values: Record<string, number | null> = {};
    let error: string | null = null;
    if (cfg.rewardMode !== 'judge') {
      if (!this.rewarder) return { total: null, breakdown: [], error: 'The reward function is not running.' };
      try {
        const res = await this.rewarder.score({
          history,
          t,
          rules: cfg.rewardRules.map((r) => ({ id: r.id, sign: r.sign, weight: r.weight })),
          missing: cfg.rewardMode === 'hybrid' ? 'null' : 'zero',
        });
        Object.assign(values, res.breakdown);
      } catch (err) {
        return { total: null, breakdown: [], error: errorText(err) };
      }
    }
    if (cfg.rewardMode !== 'code') {
      const judged = cfg.rewardRules.filter((r) => typeof values[r.id] !== 'number');
      if (judged.length) {
        try {
          const magnitudes = await this.judgeMagnitudes(history, t, judged);
          for (const r of judged) values[r.id] = signedValue(r, magnitudes[r.id] ?? 0);
        } catch (err) {
          if (isAbortLike(err) || this.halted) return { total: null, breakdown: [], error: null };
          error = `Judge: ${errorText(err)}`;
        }
      }
    }
    const breakdown = cfg.rewardRules
      .filter((r) => typeof values[r.id] === 'number')
      .map((r) => ({ ruleId: r.id, value: values[r.id] as number }));
    if (!breakdown.length) return { total: null, breakdown, error };
    return { total: round6(breakdown.reduce((s, b) => s + b.value, 0)), breakdown, error };
  }

  private async rewardEntry(entry: Entry): Promise<void> {
    const run = this.tryRun();
    if (!run?.live || !run.config.live) return;
    const live = run.live;
    const cfg = run.config.live;
    const idx = this.history.indexOf(entry);
    if (idx < 0) return;
    const start = Math.max(0, idx - HISTORY_BEFORE);
    const window = this.history.slice(start, idx + this.rewardDelay() + 1);
    const t = idx - start;
    const main = await this.score(window.map((h) => ({ seq: h.seq, observation: h.observation, action: h.action })), t, cfg);
    this.watchRewardSight(entry, main.total);
    if (this.halted && main.total === null) return;
    this.trackRewardHealth(main, entry.observation, cfg);
    entry.rewarded = true;
    if (entry.traded) this.onBetSettled(live, entry.seq, main.total);
    const step = entry.step;
    step.reward = main.total;
    step.breakdown = main.breakdown;
    if (main.error) step.error = step.error ? `${step.error}\n${main.error}` : main.error;
    if (main.total !== null) {
      addReward(this.counters, main.total);
      applyCounters(live.metrics, this.counters);
      appendRewardPoint(live.rewardSeries, {
        at: entry.at,
        seq: entry.seq,
        reward: main.total,
        rolling: live.metrics.rollingReward ?? main.total,
        version: entry.version ?? 0,
      });
      if (entry.version !== null) {
        const st = this.statsFor(entry.version);
        st.liveSum += main.total;
        st.liveN++;
        const v = live.versions.find((x) => x.version === entry.version);
        if (v) {
          v.liveSteps = st.liveN;
          v.liveReward = round6(st.liveSum / st.liveN);
        }
        if (this.champion?.version === entry.version) this.champion.learn(entry.seq, entry.observation, entry.action, main.total);
      }
    }
    if (entry.shadow && step.shadow) {
      const sv = entry.shadow.version;
      const shadowHistory = window.map((h) => ({
        seq: h.seq,
        observation: h.observation,
        action: h.shadow && h.shadow.version === sv ? h.shadow.action : h.action,
      }));
      const res = await this.score(shadowHistory, t, cfg);
      step.shadow.reward = res.total;
      if (res.total !== null) {
        if (this.challenger?.version === sv) this.challenger.learn(entry.seq, entry.observation, entry.shadow.action, res.total);
        if (main.total !== null) {
          const st = this.statsFor(sv);
          st.shadowSum += res.total;
          st.shadowN++;
          st.champSum += main.total;
          st.champN++;
          const v = live.versions.find((x) => x.version === sv);
          if (v) {
            v.shadowSteps = st.shadowN;
            v.shadowReward = round6(st.shadowSum / st.shadowN);
          }
        }
      }
    }
    this.logStep(step);
    upsertRecentStep(live.recentSteps, step);
    this.queueBroadcast(step);
    const challenger = live.challengerVersion;
    if (challenger !== null && !this.task) {
      const v = live.versions.find((x) => x.version === challenger);
      if (v?.status === 'shadow' && this.statsFor(challenger).shadowN >= this.shadowTarget(cfg)) {
        this.startTask(challenger, () => this.concludeShadow(challenger));
      }
    }
  }

  private logStep(step: LiveStep): void {
    this.stepsLog.append(`{"runId":${JSON.stringify(this.runId)},${safeJson(step).slice(1)}`);
  }

  /** §13.1.3: counts consecutive reward-function failures on live observations (the reward repair trigger). */
  private trackRewardHealth(result: ScoreResult, observation: unknown, cfg: LiveConfig): void {
    if (cfg.rewardMode === 'judge') return;
    if (result.total !== null || !result.error) {
      this.rewardErrors = 0;
      this.rewardErrorText = null;
      this.rewardErrorSamples = [];
      return;
    }
    this.rewardErrors++;
    this.rewardErrorText = result.error;
    if (this.rewardErrorSamples.length < REWARD_ERROR_SAMPLES) this.rewardErrorSamples.push(observation);
  }

  /** §18.4: collects the champion's rewarded steps — how many were trades, which totals came out. */
  private watchRewardSight(entry: Entry, total: number | null): void {
    const champion = this.tryRun()?.live?.championVersion ?? null;
    if (total === null || entry.version === null || entry.version !== champion) return;
    if (!this.rewardSight || this.rewardSight.version !== entry.version) this.rewardSight = { version: entry.version, rewarded: 0, trades: 0, values: new Set() };
    const sight = this.rewardSight;
    sight.rewarded++;
    if (entry.traded) sight.trades++;
    if (sight.values.size < 3) sight.values.add(Math.round(total * 1e6) / 1e6);
  }

  /**
   * §20: a run set up before the outcome check of §18.4 may still carry a reward that reads the outcome from the action
   * (`action.get("pnl")`) — every real step then scores the same and no improvement cycle can ever win. Checked once
   * when the run starts; such a reward is repaired before the first improvement cycle.
   */
  private async checkRewardSightAtStart(): Promise<void> {
    if (this.cfg().rewardMode === 'judge') return;
    let source = '';
    try {
      source = (await fsp.readFile(this.layout.reward, 'utf8')).slice(0, 400_000);
    } catch {
      return;
    }
    const reads = outcomeReadsFromAction(source, []);
    if (!reads.length) return;
    this.blindAtStart = reads;
    this.blindWhy = 'start';
    this.report(
      eventThreadEntry(
        'error',
        `The reward code reads ${reads.map((k) => `action.${k}`).join(', ')} — no decision carries an outcome, so every version would score the same. It is repaired before the next improvement cycle.`,
        this.now(),
      ),
    );
  }

  /**
   * §20: the reward audit found every version scoring the same and the rules were not revised (the model kept them, or
   * the locked base turned the revision into a proposal) — the code that measures them is repaired before the next
   * improvement cycle. At most once per REVISION_EVERY_CYCLES cycles.
   */
  private async flagBlindRewardFromAudit(note: string): Promise<void> {
    if (this.cfg().rewardMode === 'judge') return;
    const attempts = this.attempts();
    if (this.lastBlindAuditAttempt !== null && attempts - this.lastBlindAuditAttempt < REVISION_EVERY_CYCLES) return;
    this.lastBlindAuditAttempt = attempts;
    let source = '';
    try {
      source = (await fsp.readFile(this.layout.reward, 'utf8')).slice(0, 400_000);
    } catch {
      source = '';
    }
    this.blindAtStart = outcomeReadsFromAction(source, []);
    this.blindWhy = 'audit';
    this.blindNote = note;
  }

  /** The champion traded, its outcomes are due, yet every reward came out the same — the reward cannot see outcomes. */
  private blindRewardDue(): boolean {
    const cfg = this.tryRun()?.config.live;
    const sight = this.rewardSight;
    if (cfg && cfg.rewardMode !== 'judge' && this.blindAtStart && !this.healing && this.now() >= this.rewardRepairNotBefore) return true;
    if (!cfg || cfg.rewardMode === 'judge' || !sight || this.healing || this.now() < this.rewardRepairNotBefore) return false;
    return sight.rewarded >= BLIND_REWARD_STEPS && sight.trades >= BLIND_REWARD_TRADES && sight.values.size === 1;
  }

  /** Starts / stops / hot-swaps runners to match championVersion and the shadow challenger. */
  private syncRunners(): Promise<void> {
    const next = this.syncing.then(() => this.syncRunnersNow());
    this.syncing = next.catch(() => undefined);
    return next;
  }

  private async syncRunnersNow(): Promise<void> {
    if (this.halted) return;
    const run = this.tryRun();
    if (!run?.live || !run.config.live) return;
    const live = run.live;
    const shadowVersion =
      live.challengerVersion !== null &&
      live.challengerVersion !== live.championVersion &&
      live.versions.some((v) => v.version === live.challengerVersion && v.status === 'shadow')
        ? live.challengerVersion
        : null;
    const model = run.config.live.policyModel ?? null;
    if (this.challenger && (this.challenger.version !== shadowVersion || this.runnerOutdated(this.challenger, model))) {
      const old = this.challenger;
      this.challenger = null;
      await old.stop({ save: true, timeoutMs: 3000 });
    }
    if (
      live.championVersion !== null &&
      (this.champion?.version !== live.championVersion || this.runnerOutdated(this.champion, model))
    ) {
      const old = this.champion;
      this.champion = null;
      if (old) await old.stop({ save: true, timeoutMs: 3000 });
      await this.startChampion(live.championVersion);
    }
    if (shadowVersion !== null && !this.challenger && !this.halted) {
      const runner = this.makeRunner(shadowVersion, 'shadow');
      try {
        await runner.start();
        if (this.halted) {
          await runner.stop({ save: false });
          return;
        }
        this.challenger = runner;
      } catch (err) {
        await runner.stop({ save: false });
        const v = live.versions.find((x) => x.version === shadowVersion);
        if (v) {
          v.error = `Could not start in shadow mode: ${errorText(err)}`;
          this.setVersionStatus(v, 'rejected', `v${shadowVersion} was rejected — ${v.error}`);
        }
        live.challengerVersion = null;
        this.setPhase('live', `v${shadowVersion} could not start in shadow mode and was rejected.`);
        void this.commit(`live: v${shadowVersion} rejected (failed to start in shadow mode)`);
      }
    }
  }

  private async startChampion(version: number): Promise<void> {
    const run = this.run();
    const live = run.live!;
    const retry = this.championRetry;
    if (retry && retry.version === version && this.now() - retry.at < CHAMPION_RETRY_MS) return;
    const runner = this.makeRunner(version, run.config.live!.actionMode);
    try {
      await runner.start();
      if (this.halted) {
        await runner.stop({ save: false });
        return;
      }
      this.champion = runner;
      this.championProblem = null;
      this.championRetry = null;
    } catch (err) {
      await runner.stop({ save: false });
      const message = `Policy v${version} failed to start: ${errorText(err)}`;
      const v = live.versions.find((x) => x.version === version);
      if (v) v.error = message;
      const fallback = this.previousChampion;
      this.previousChampion = null;
      if (
        fallback !== null &&
        fallback !== version &&
        live.versions.some((x) => x.version === fallback) &&
        fs.existsSync(this.layout.policyEntry(fallback))
      ) {
        if (v) this.setVersionStatus(v, 'failed', message);
        this.promoteVersion(run, fallback, `Rolled back to v${fallback} because v${version} failed to start.`);
        this.setPhase(this.livePhase(), `${message} — rolled back to v${fallback}.`);
        void this.commit(`live: rolled back to v${fallback} (v${version} failed to start)`);
        await this.startChampion(fallback);
        return;
      }
      this.championProblem = message;
      this.championRetry = { version, at: this.now() };
      this.save();
    }
  }

  private queueBroadcast(step: LiveStep | null): void {
    if (step) this.pendingSteps.set(step.seq, step);
    if (this.broadcastTimer) return;
    this.broadcastTimer = setTimeout(() => {
      this.broadcastTimer = null;
      this.flushBroadcast();
    }, this.options.broadcastIntervalMs);
    this.broadcastTimer.unref?.();
  }

  private flushBroadcast(): void {
    if (this.broadcastTimer) {
      clearTimeout(this.broadcastTimer);
      this.broadcastTimer = null;
    }
    const run = this.tryRun();
    if (!run?.live) return;
    const steps = [...this.pendingSteps.values()].sort((a, b) => a.seq - b.seq);
    this.pendingSteps.clear();
    try {
      this.deps.broadcast({ type: 'reinforce_live_steps', runId: this.runId, steps, metrics: { ...run.live.metrics } });
    } catch (err) {
      console.error(`[localclaude] live run ${this.runId}: broadcast failed: ${errorText(err)}`);
    }
    this.save();
  }

  private tick(): void {
    if (this.halted) return;
    const run = this.tryRun();
    if (!run) {
      void this.halt('stop', 'The run was deleted.');
      return;
    }
    const live = run.live!;
    const cfg = run.config.live!;
    const m = live.metrics;
    const now = this.now();
    if (this.feed && !this.feedEnded && (m.feedStatus === 'running' || m.feedStatus === 'starting')) {
      const limit = this.options.stallFactor * cfg.intervalSeconds * 1000;
      const sinceStart = m.lastObservationAt === null || m.lastObservationAt < this.feedStartedAt;
      const ref = sinceStart ? this.feedStartedAt : m.lastObservationAt!;
      const grace = sinceStart ? this.options.startGraceMs : 0;
      if (now - ref > limit + grace) {
        m.feedStatus = 'stalled';
        m.feedError = `No observation for ${Math.round((now - ref) / 1000)} s (expected about every ${cfg.intervalSeconds} s).`;
        this.queueBroadcast(null);
      }
    }
    if (run.config.maxMinutes !== null && this.activeSince !== null && this.activeMsNow() >= run.config.maxMinutes * 60_000) {
      void this.halt('complete', `Reached the time budget of ${run.config.maxMinutes} minutes.`);
      return;
    }
    if (now - this.lastActivePersist >= ACTIVE_MS_PERSIST_EVERY_MS) void this.persistActiveMs();
    this.rescheduleLearnTimer(cfg.learnEveryMinutes);
    this.refreshCodeChanged(run, now);
    if (this.autopilot()) {
      this.healTick(run, now);
      if (this.improveRetryAt !== null && now >= this.improveRetryAt && this.canImprove()) {
        this.improveRetryAt = null;
        this.startTask(null, () => this.improve());
        return;
      }
    }
    this.checkLearnTriggers();
  }

  /** An improvement cycle may start now (no cycle, no self-heal, no challenger being shadowed, feed running, no approval pending). */
  private canImprove(): boolean {
    const live = this.tryRun()?.live;
    return !this.halted && !this.task && !this.healing && !this.waitingApproval && !!this.feed && !!live && live.challengerVersion === null;
  }

  // ───────────────────────────── self-healing (§13.1.3) ─────────────────────────────

  /**
   * Stall = no observation for max(healStallFactor × interval, healStallMinMs) or a feed error older than
   * healFeedErrorMs → restart the feed (and ensure the environment); after healMaxFeedRestarts restarts without a new
   * observation an agent-built feed adapter is repaired by a builder session. A failed environment process is started
   * again every healEnvironmentRetryMs.
   */
  private healTick(run: ReinforceRun, now: number): void {
    if (this.healing || this.halted || this.waitingApproval || !run.live || !run.config.live) return;
    const cfg = run.config.live;
    const m = run.live.metrics;
    if (this.feed && !this.feedEnded) {
      const stallMs = Math.max(this.options.healStallFactor * cfg.intervalSeconds * 1000, this.options.healStallMinMs);
      const sinceStart = m.lastObservationAt === null || m.lastObservationAt < this.feedStartedAt;
      const ref = Math.max(sinceStart ? this.feedStartedAt : m.lastObservationAt!, this.lastFeedHealAt);
      const stalled = now - ref > stallMs + (sinceStart ? this.options.startGraceMs : 0);
      const erroring = this.feedErrorSince !== null && now - Math.max(this.feedErrorSince, this.lastFeedHealAt) > this.options.healFeedErrorMs;
      if (stalled || erroring) {
        const reason = erroring
          ? `error for ${Math.round((now - this.feedErrorSince!) / 1000)} s (${m.feedError?.trim() || 'unknown error'})`
          : `no observation for ${Math.round((now - ref) / 1000)} s (expected about every ${cfg.intervalSeconds} s)`;
        // the agent-built adapter and a workspace script run by a command feed can be repaired by a builder
        const repairable = cfg.feed.kind === 'agent_built' || this.feedScript(cfg) !== null;
        const repair = this.feedRestarts >= this.options.healMaxFeedRestarts && repairable;
        if (repair) {
          if (!this.task && now >= this.feedRepairNotBefore) void this.repairFeed(reason);
        } else {
          void this.restartFeed(reason);
        }
        return;
      }
    }
    // the reward function fails on live data (passed its tests, fails on the real shape): a builder repairs it
    if (
      cfg.rewardMode !== 'judge' &&
      this.rewardErrors >= this.options.healRewardErrors &&
      !this.task &&
      now >= this.rewardRepairNotBefore
    ) {
      void this.repairReward();
      return;
    }
    const env = this.deps.environment;
    if (env && run.config.environment?.length) {
      let states: EnvironmentProcessState[] = [];
      try {
        states = env.status(this.runId);
      } catch {
        states = [];
      }
      this.watchExternalEnvironment(run, states);
      if (now - this.lastEnvironmentHealAt >= this.options.healEnvironmentRetryMs) {
        const failed = states.filter((s) => s.status === 'failed');
        if (failed.length) {
          this.lastEnvironmentHealAt = now;
          void this.healEnvironment(run, failed);
        }
      }
    }
  }

  /**
   * An environment process that ran outside the app and stopped answering is started by the environment manager
   * (its periodic probe flips it from external to owned) — that self-heal is reported here.
   */
  private watchExternalEnvironment(run: ReinforceRun, states: readonly EnvironmentProcessState[]): void {
    for (const s of states) {
      const wasExternal = this.externalReady.has(s.id);
      const isExternal = s.external && s.status === 'ready';
      if (isExternal) this.externalReady.add(s.id);
      else this.externalReady.delete(s.id);
      if (wasExternal && !isExternal && s.status !== 'stopped') {
        const spec = run.config.environment?.find((p) => p.id === s.id);
        this.recordSelfHeal(
          `${spec?.name || s.id} stopped answering at ${spec?.readyUrl ?? 'its ready URL'} (it was running outside Somnus AI DevTool) — starting it here.`,
        );
      }
    }
  }

  /** For poll_command / stream_command feeds: the script inside the project the command runs (a builder can repair it). */
  private feedScript(cfg: LiveConfig): { file: string; rel: string } | null {
    const feed = cfg.feed;
    if (feed.kind !== 'poll_command' && feed.kind !== 'stream_command') return null;
    return findWorkspaceScript(feed.command, this.workspace);
  }

  private async restartFeed(reason: string): Promise<void> {
    if (this.healing || this.halted) return;
    this.healing = true;
    try {
      const run = this.run();
      const cfg = run.config.live!;
      this.feedRestarts++;
      this.lastFeedHealAt = this.now();
      const script = this.feedScript(cfg);
      const repairable = cfg.feed.kind === 'agent_built' || script !== null;
      const limit = repairable
        ? ` (${this.feedRestarts} of ${this.options.healMaxFeedRestarts} before the ${script ? 'feed script' : 'adapter'} is repaired)`
        : ` (restart ${this.feedRestarts})`;
      // a feed nobody can repair restarts forever: one thread notice per selfHealRepeatMs beyond the repair threshold
      const repeatKey = this.feedRestarts > this.options.healMaxFeedRestarts ? `feed-restart:${cfg.feed.kind}` : null;
      this.recordSelfHeal(`The feed stalled — ${reason}. Restarting the feed${limit} and checking the environment.`, repeatKey);
      const old = this.feed;
      this.feed = null;
      if (old) await withTimeout(old.stop(), 10_000);
      if (this.halted) return;
      if (!(await withTimeout(this.queue, 5000))) {
        // an observation stuck in a hung reward / judge call must not block every later observation
        console.error(`[localclaude] live run ${this.runId}: observation processing did not finish in time — continuing with a fresh queue.`);
        this.queue = Promise.resolve();
      }
      await this.ensureEnvironmentOnce(run);
      if (this.halted) return;
      await this.rebuildEnvironment('before restarting the feed');
      if (this.halted) return;
      this.startFeed();
    } catch (err) {
      if (!this.halted) console.error(`[localclaude] live run ${this.runId}: feed restart failed: ${errorText(err)}`);
    } finally {
      this.healing = false;
    }
  }

  private missingRewardFiles(): MissingDeliverable[] {
    const cfg = this.cfg();
    const rel = this.rel;
    const missing: MissingDeliverable[] = [];
    if (!fs.existsSync(this.layout.reward)) missing.push({ path: rel.reward, implement: rewardInterfaceSummary(this.runtime, cfg) });
    if (!fs.existsSync(this.layout.rewardTest)) missing.push({ path: rel.rewardTest, implement: rewardTestInterfaceSummary(this.runtime) });
    return missing;
  }

  /**
   * §13.1.3: the reward function fails on live observations (it passed its tests and the dry run on the samples) — no
   * step earns a reward, so learning never starts and a shadow test never concludes. A builder session repairs it and
   * the rewarder restarts with the repaired module; a failed repair backs off like every other stage.
   */
  private async repairReward(mode: 'errors' | 'blind' = 'errors'): Promise<void> {
    if (this.healing || this.halted) return;
    this.healing = true;
    try {
      const run = this.run();
      const cfg = this.effectiveCfg();
      const live = run.live!;
      const rel = this.rel;
      const error = this.rewardErrorText ?? 'unknown error';
      const failures = this.rewardErrors;
      const sight = this.rewardSight;
      let blind: { trades: number; rewarded: number; value: number | null; reads: string[]; why?: 'start' | 'audit'; note?: string } | null = null;
      if (mode === 'blind') {
        let source = '';
        try {
          source = await fsp.readFile(this.layout.reward, 'utf8');
        } catch {
          source = '';
        }
        blind = sight
          ? { trades: sight.trades, rewarded: sight.rewarded, value: [...sight.values][0] ?? null, reads: outcomeReadsFromAction(source, []) }
          : { trades: 0, rewarded: 0, value: null, reads: this.blindAtStart ?? outcomeReadsFromAction(source, []), why: this.blindWhy, note: this.blindNote };
        this.rewardSight = null; // counted afresh after the repair
        this.blindAtStart = null; // one repair per finding; a still-blind reward shows up again in the live statistics
        // §21.8: the reference reward is already in place — it is rewritten only when its delay is shorter than the time
        // the outcomes take to be revealed, or its templates changed (rewriting the same file again would change nothing)
        const delayCheck = await this.checkReferenceReward();
        if (this.halted) return;
        if (delayCheck.status === 'failed' && delayCheck.why === 'template') {
          // the newer template did not pass on this run's samples — the previous reference reward is back and stays
          console.error(`[localclaude] live run ${this.runId}: the reference reward could not be re-rendered from the changed template: ${delayCheck.problem}`);
        }
        if (delayCheck.status === 'adequate' || (delayCheck.status === 'failed' && delayCheck.why === 'template')) {
          const declared = delayCheck.declared ?? delayCheck.timing.delay;
          const covers = describeReferenceRewardDelay(delayCheck.timing);
          this.recordSelfHeal(
            `The reference reward is in place (REWARD_DELAY_STEPS ${declared}); rewards are still ${blind.value ?? 0} because no traded decision's outcome was revealed within ${declared} steps yet — the delay already covers ${covers || `the ${delayCheck.timing.delay} steps the outcome needs`}, so the reward is not rewritten and no builder session starts. Rewards that stay 0 much longer mean live_outcome() in ${rel.historyAdapter} does not recognise the reveal.`,
            'reference-reward-waiting',
          );
          return;
        }
        // §21.2 (b): when the history adapter works, the reference reward replaces the blind one — no builder needed
        const raised = delayCheck.status === 'rewritten';
        const problem =
          delayCheck.status === 'rewritten'
            ? null
            : delayCheck.status === 'failed'
              ? delayCheck.problem
              : await this.writeReferenceReward(
                  blind.rewarded ? `every reward of champion v${sight?.version ?? '?'} was ${blind.value ?? 'the same'} although it traded` : blind.why === 'audit' ? 'the reward audit found every version scoring the same' : `the reward read ${blind.reads.map((k) => `action.${k}`).join(', ')}`,
                );
        if (this.halted) return;
        if (problem === null) {
          await this.restartRewarder();
          this.rewardErrors = 0;
          this.rewardErrorText = null;
          this.rewardErrorSamples = [];
          this.rewardRepairNotBefore = 0;
          this.noteStageSuccess('reward');
          if (raised && delayCheck.why === 'template') {
            await this.commit('live: the reference reward template changed — re-rendered');
            this.recordSelfHeal(
              `Every reward of the reference reward was ${blind.value ?? 0} and ${REFERENCE_TEMPLATE_CHANGED} (REWARD_DELAY_STEPS ${Math.max(delayCheck.timing.delay, delayCheck.declared ?? 0)} kept). No builder session was needed; rewards continue with the restarted reward process.`,
            );
            return;
          }
          if (raised) {
            const covers = describeReferenceRewardDelay(delayCheck.timing);
            await this.commit(`live: the reference reward waits ${delayCheck.timing.delay} steps for the outcome (was ${delayCheck.declared ?? 'none'})`);
            this.recordSelfHeal(
              `Rewards stayed ${blind.value ?? 0} because REWARD_DELAY_STEPS ${delayCheck.declared ?? '(none)'} ended before the outcomes were revealed — the reference reward now waits ${delayCheck.timing.delay} steps${covers ? ` (${covers})` : ''}. No builder session was needed; rewards continue with the restarted reward process.`,
            );
            return;
          }
          await this.commit('live: blind reward replaced by the reference reward (history adapter)');
          this.recordSelfHeal(
            `The reward could not see outcomes${blind.reads.length ? ` (it read ${blind.reads.map((k) => `action.${k}`).join(', ')})` : ''} — replaced it with the reference reward from the history adapter: a traded decision earns 1/price − 1 per $ when its side wins and −1 when it loses, holds 0. No builder session was needed; rewards continue with the restarted reward process.`,
          );
          return;
        }
        console.error(`[localclaude] live run ${this.runId}: the reference reward could not replace the blind reward (${problem}) — a builder session repairs it.`);
      }
      this.recordSelfHeal(
        blind
          ? blind.rewarded
            ? `Every reward of champion v${sight?.version ?? '?'} is ${blind.value ?? 'the same'} although it traded ${blind.trades} times in ${blind.rewarded} rewarded steps — the reward cannot see outcomes, so no version could ever beat another. A builder session rewrites ${rel.reward} to score decisions from the observations.`
            : blind.why === 'audit'
              ? `The reward audit found every version scoring the same (${firstLine(blind.note ?? '', 200)}) — a builder session rewrites ${rel.reward} so it scores decisions from the observations.`
              : `The reward code reads ${blind.reads.map((k) => `action.${k}`).join(', ')}, which no decision carries — no version could ever beat another. A builder session rewrites ${rel.reward} to score decisions from the observations.`
          : `The reward function failed on ${failures} live observations in a row (${firstLine(error)}) — a builder session repairs ${rel.reward} now.`,
      );
      if (!(await this.ensureEnvironment('The reward function repair'))) return;
      this.setPhase(this.livePhase(), `Repairing the reward function (${firstLine(error, 120)})`);
      const commands = await this.commands(rel.observations, live.championVersion ?? 1);
      const session = this.deps.createChildSession(run, { title: `Live · ${run.title} · reward repair`, iteration: 0 });
      const prompt = buildRewardRepairPrompt({
        run,
        cfg,
        runtime: this.runtime,
        commands,
        error,
        failures,
        samples: blind ? this.history.slice(-4).map((h) => h.observation) : this.rewardErrorSamples,
        blind,
        previousAttempt: this.previousAttempt('reward'),
        environmentInterface: this.interfaceInfo(),
      });
      let outcome = await this.runBuilder(session.id, prompt);
      outcome = await this.finishDeliverables(session.id, outcome, () => this.missingRewardFiles(), [commands.rewardTest], this.livePhase());
      if (this.halted) return;
      await this.rebuildEnvironment('after the reward repair session');
      if (this.halted) return;
      let problems: string[] =
        outcome.reason === 'error'
          ? [`The reward repair builder failed: ${outcome.error ?? 'unknown error'}`]
          : outcome.reason === 'aborted'
            ? ['The reward repair builder was stopped before it finished.']
            : [];
      if (!problems.length) problems = await this.verifyReward();
      if (this.halted) return;
      if (problems.length) {
        await this.restoreRewardFiles();
        this.rewardRepairFailures++;
        const delay = await this.recordFailure('reward', this.failureOf(new Error(problems.join(' · ')), this.sessionTail(session.id)), {
          failures: this.rewardRepairFailures,
        });
        this.rewardRepairNotBefore = this.now() + delay;
        this.rewardErrors = 0; // count afresh until the next repair is due
        return;
      }
      await this.restartRewarder();
      this.rewardErrors = 0;
      this.rewardErrorText = null;
      this.rewardErrorSamples = [];
      this.rewardRepairNotBefore = 0;
      this.noteStageSuccess('reward');
      await this.commit('live: reward function repaired (failed on live observations)');
      this.recordSelfHeal('The repaired reward function passes its tests again — rewards continue with the restarted reward process.');
      this.setPhase(this.livePhase(), live.challengerVersion !== null ? `Shadowing v${live.challengerVersion}` : null);
    } catch (err) {
      if (!this.halted) console.error(`[localclaude] live run ${this.runId}: reward function repair failed: ${errorText(err)}`);
    } finally {
      this.healing = false;
    }
  }

  /** One environment ensure (self-heal): problems are reported by the manager's own events; never blocks the run. */
  private async ensureEnvironmentOnce(run: ReinforceRun): Promise<void> {
    const env = this.deps.environment;
    if (!env || !run.config.environment?.length) return;
    try {
      env.setActive(this.runId, true);
      await env.ensure(run);
    } catch (err) {
      console.error(`[localclaude] live run ${this.runId}: environment ensure during self-heal failed: ${errorText(err)}`);
    }
  }

  /** A failed environment process (too many restarts) is started again — every healEnvironmentRetryMs until it works. */
  private async healEnvironment(run: ReinforceRun, failed: readonly EnvironmentProcessState[]): Promise<void> {
    const env = this.deps.environment;
    if (!env || this.healing || this.halted) return;
    this.healing = true;
    try {
      const names = failed.map((s) => run.config.environment?.find((p) => p.id === s.id)?.name || s.id);
      this.recordSelfHeal(
        `Environment process${names.length === 1 ? '' : 'es'} ${names.join(', ')} failed (too many restarts) — starting ${names.length === 1 ? 'it' : 'them'} again (retried every ${formatDelay(this.options.healEnvironmentRetryMs)}).`,
      );
      env.setActive(this.runId, true);
      await env.start(run);
    } catch (err) {
      if (!this.halted) console.error(`[localclaude] live run ${this.runId}: environment self-heal failed: ${errorText(err)}`);
    } finally {
      this.healing = false;
    }
  }

  /**
   * The agent-built feed adapter kept failing after every restart: a new builder session repairs `.localclaude/live/
   * feed.*` (verified by reading one observation from it), then the feed is restarted.
   */
  private async repairFeed(reason: string): Promise<void> {
    if (this.healing || this.halted) return;
    this.healing = true;
    try {
      const run = this.run();
      const cfg = run.config.live!;
      const live = run.live!;
      const now = this.now();
      this.lastFeedHealAt = now;
      const error = live.metrics.feedError?.trim() || reason;
      const script = this.feedScript(cfg);
      const target = script ? script.rel : this.rel.feed;
      this.recordSelfHeal(`The feed ${script ? 'script' : 'adapter'} stopped working after ${this.feedRestarts} restarts — a builder session repairs ${target} now (${clipText(error, 300)}).`);
      const old = this.feed;
      this.feed = null;
      if (old) await withTimeout(old.stop(), 10_000);
      if (this.halted) return;
      if (!(await this.ensureEnvironment('The feed repair'))) return;
      this.setPhase(this.livePhase(), `Repairing the feed ${script ? 'script' : 'adapter'} (${clipText(error, 120)})`);
      const session = this.deps.createChildSession(run, { title: `Live · ${run.title} · feed repair`, iteration: 0 });
      const prompt = buildFeedRepairPrompt({
        run,
        cfg,
        runtime: this.runtime,
        error: `${error} (the engine restarted the ${script ? 'feed' : 'adapter'} ${this.feedRestarts} time${this.feedRestarts === 1 ? '' : 's'} without getting a single new observation)`,
        outputTail: null,
        testCommand: null,
        scriptPath: script?.rel ?? null,
        environmentInterface: this.interfaceInfo(),
      });
      let outcome = await this.runBuilder(session.id, prompt);
      outcome = await this.finishDeliverables(
        session.id,
        outcome,
        () => {
          if (script) return fs.existsSync(script.file) ? [] : [{ path: script.rel, implement: feedInterfaceSummary(cfg) }];
          return agentFeedFile(this.workspace, this.runtime) ? [] : [{ path: this.rel.feed, implement: feedInterfaceSummary(cfg) }];
        },
        [],
        this.livePhase(),
      );
      if (this.halted) return;
      await this.rebuildEnvironment('after the feed repair session');
      if (this.halted) return;
      const verified = outcome.reason !== 'error' && outcome.reason !== 'aborted' && (await this.feedDelivers(cfg));
      if (this.halted) return;
      if (verified) {
        this.feedRestarts = 0;
        this.feedRepairFailures = 0;
        this.feedRepairNotBefore = 0;
        this.noteStageSuccess('feed');
        this.modelFailures = 0;
        this.recordSelfHeal(`The repaired feed ${script ? 'script' : 'adapter'} delivers observations again — restarting the feed.`);
      } else {
        this.feedRepairFailures++;
        const failure: Failure = {
          reason:
            outcome.reason === 'error'
              ? `The feed repair builder failed: ${outcome.error ?? 'unknown error'}`
              : `The feed ${script ? 'script' : 'adapter'} still delivers no observation after the repair (${clipText(error, 300)}).`,
          tail: clipTail(this.sessionTail(session.id)),
        };
        const delay = await this.recordFailure('feed', failure, { failures: this.feedRepairFailures });
        this.feedRepairNotBefore = this.now() + delay;
      }
      if (this.halted) return;
      this.startFeed();
      this.setPhase(this.livePhase(), live.challengerVersion !== null ? `Shadowing v${live.challengerVersion}` : null);
    } catch (err) {
      if (!this.halted) console.error(`[localclaude] live run ${this.runId}: feed repair failed: ${errorText(err)}`);
      if (!this.halted && !this.feed) this.startFeed();
    } finally {
      this.healing = false;
    }
  }

  /** Reads one observation from the (repaired) feed adapter within feedRepairTestMs. */
  private async feedDelivers(cfg: LiveConfig): Promise<boolean> {
    try {
      const result = await collectObservations(
        cfg.feed,
        {
          workspace: this.workspace,
          intervalSeconds: Math.min(cfg.intervalSeconds, 2),
          runtime: this.runtime,
          shell: this.deps.getSettings().shell,
          fileFromStart: true,
          replaySpeed: 0,
          backoffMinMs: 1000,
          backoffMaxMs: 4000,
          env: this.feedEnv(),
        },
        1,
        this.options.feedRepairTestMs,
      );
      return result.observations.length > 0;
    } catch {
      return false;
    }
  }

  /** learnEveryMinutes is a hot config field: a changed value re-schedules the next time-triggered cycle. */
  private rescheduleLearnTimer(minutes: number | null): void {
    if (minutes === this.learnMinutesScheduled) return;
    this.learnMinutesScheduled = minutes;
    const live = this.tryRun()?.live;
    if (!live || live.learning || this.task) return;
    live.nextLearnAt = minutes === null ? null : (live.lastLearnAt ?? this.feedStartedAt) + minutes * 60_000;
    this.queueBroadcast(null);
  }

  // ───────────────────────────── improvement ─────────────────────────────

  private baselineVersion(): number {
    const versions = this.liveState().versions;
    return versions.length ? Math.min(...versions.map((v) => v.version)) : 1;
  }

  private attempts(): number {
    const base = this.baselineVersion();
    return this.liveState().versions.filter((v) => v.version > base).length;
  }

  private versionLimitReached(): boolean {
    const max = this.cfg().maxPolicyVersions;
    return max !== null && this.attempts() >= max;
  }

  private checkLearnTriggers(): void {
    if (this.halted || this.task || this.healing || this.waitingApproval || !this.feed) return;
    // §17: a champion that never trades is repaired before anything else — no comparison of zeros can replace it
    if (this.noTradeDue()) {
      this.startTask(null, () => this.repairBehavior('no_trade'));
      return;
    }
    const over = this.overtradingNow();
    if (over) {
      this.startTask(null, () => this.repairBehavior('overtrading', over));
      return;
    }
    // §18.4: rewards that never change although the champion trades — repair the reward before any comparison
    if (this.blindRewardDue()) {
      this.startTask(null, () => this.repairReward('blind'));
      return;
    }
    if (this.improveRetryAt !== null) return; // §13.1.2: the retried cycle is the next one (the tick starts it)
    const run = this.tryRun();
    if (!run?.live || !run.config.live) return;
    const live = run.live;
    const cfg = run.config.live;
    if (live.challengerVersion !== null || this.versionLimitReached()) return;
    if (this.counters.rewarded < this.options.minRewardedSteps) return;
    // §22.2: a trading run reviews after N settled bets (or earlier when a market check asks for it); the observation
    // count no longer starts cycles and learnEveryMinutes is the longest wait, once there is at least one settled bet
    const { reviewEvery } = tradeCadence(cfg, isTradingObjective(cfg));
    const bets = live.tradesSinceReview ?? 0;
    const byTrades = reviewEvery !== null && (bets >= reviewEvery || (this.reviewRequested && bets >= MIN_BETS_FOR_EARLY_REVIEW));
    const byCount = reviewEvery === null && cfg.learnEveryObservations !== null && this.observationsSinceLearn >= cfg.learnEveryObservations;
    const byTime = cfg.learnEveryMinutes !== null && live.nextLearnAt !== null && this.now() >= live.nextLearnAt && (reviewEvery === null || bets >= 1);
    // §18.5: a cycle needs recorded data covering several rounds — wait quietly until there is enough
    if ((byTrades || byCount || byTime) && this.evaluationWindow(this.effectiveCfg())) this.startTask(null, () => this.improve());
  }

  // ───────────────────────────── bets, market checks and reviews (§22.2) ─────────────────────────────

  /** A recorded bet got its reward: count it for the review and the market check. */
  private onBetSettled(live: LiveRunState, seq: number, reward: number | null): void {
    const bet = settleBet(live, seq, reward, this.now());
    if (!bet) return;
    live.tradesSinceReview = (live.tradesSinceReview ?? 0) + 1;
    live.tradesSinceCheck = (live.tradesSinceCheck ?? 0) + 1;
    const cfg = this.tryRun()?.config.live;
    if (!cfg) return;
    const { checkEvery } = tradeCadence(cfg, isTradingObjective(cfg));
    if (checkEvery !== null && live.tradesSinceCheck >= checkEvery && !this.marketCheckRunning && !this.halted) {
      this.marketCheckRunning = true;
      void this.marketCheck(checkEvery)
        .catch((err) => {
          if (!this.halted && !isAbortLike(err)) console.error(`[localclaude] live run ${this.runId}: market check failed: ${errorText(err)}`);
        })
        .finally(() => {
          this.marketCheckRunning = false;
        });
    }
  }

  /** §22.2: the judge model compares the newest settled bets with the wider market (the observations' `context`). */
  private async marketCheck(newest: number): Promise<void> {
    const run = this.run();
    const live = run.live!;
    const cfg = run.config.live!;
    const recent = (live.bets ?? []).filter((b) => b.settledAt !== null).slice(-Math.max(newest, 10));
    live.tradesSinceCheck = 0;
    if (!recent.length) return;
    const latest = this.history.at(-1)?.observation;
    const prompt = buildMarketCheckPrompt({ mission: cfg.mission ?? null, objective: cfg.objective, recent, newest, marketNow: summarizeMarket(latest) });
    const model = judgeModelOf(run.config);
    const settings = this.deps.getSettings();
    let parsed: ReturnType<typeof parseMarketCheck>;
    try {
      parsed = await callModelJson({
        ollama: this.deps.getOllama(),
        model,
        system: prompt.system,
        user: prompt.user,
        schema: MARKET_CHECK_SCHEMA as unknown as Record<string, unknown>,
        validate: parseMarketCheck,
        signal: this.modelSignal(),
        keepAlive: settings.keepAlive,
        numCtx: 8192,
        temperature: 0.1,
      });
    } catch (err) {
      if (this.halted || isAbortLike(err)) return;
      this.report(eventThreadEntry('phase', `Market check after ${newest} bets could not run: ${firstLine(errorText(err), 200)} — the next one runs after ${newest} more.`, this.now()));
      return;
    }
    if (this.halted) return;
    const newestBets = recent.slice(-newest);
    const check = {
      at: this.now(),
      bets: newestBets.length,
      wins: newestBets.filter((b) => (b.reward ?? 0) > 0).length,
      ...parsed,
      model,
    };
    pushMarketCheck(live, check);
    const { reviewEvery } = tradeCadence(cfg, isTradingObjective(cfg));
    const early = check.reviewNow && reviewEvery !== null && (live.tradesSinceReview ?? 0) < reviewEvery;
    if (early) this.reviewRequested = true;
    this.report(
      eventThreadEntry(
        'phase',
        `Market check: ${marketCheckLine(check)}${early ? ` — the bets look hurt by the market, so the review starts now (${live.tradesSinceReview ?? 0} settled bets) instead of after ${reviewEvery}.` : reviewEvery !== null ? ` Next review after ${Math.max(0, reviewEvery - (live.tradesSinceReview ?? 0))} more settled bet(s).` : ''}`,
        check.at,
      ),
    );
    this.save();
    this.checkLearnTriggers();
  }

  // ───────────────────────────── no-trade watchdog (§17) ─────────────────────────────

  /** §22.1: the champion's decision and the checks it evaluated, for the environment's own UI (`.localclaude/live/decision.json`). */
  private publishDecision(run: ReinforceRun, main: Decision, at: number, seq: number): void {
    const cfg = run.config.live;
    if (!cfg) return;
    if (this.lastTradeDecision === undefined) {
      this.lastTradeDecision = null;
      try {
        const prev = JSON.parse(fs.readFileSync(this.layout.decision, 'utf8')) as Partial<LiveDecisionRecord>;
        if (prev.runId === run.id && prev.lastTrade && typeof prev.lastTrade.at === 'number') this.lastTradeDecision = prev.lastTrade;
      } catch {
        // no earlier decision file
      }
    }
    const current = decisionSnapshot({ at, seq, version: main.version, action: main.action, traded: main.traded, reasoning: main.reasoning, signals: main.signals, error: main.error });
    if (main.traded && main.version !== null) this.lastTradeDecision = current;
    writeDecisionFile(this.layout.decision, {
      runId: run.id,
      title: run.title,
      updatedAt: at,
      mode: cfg.actionMode === 'live' ? 'live' : 'shadow',
      championVersion: run.live?.championVersion ?? null,
      episodeSeconds: typeof cfg.episodeSeconds === 'number' ? cfg.episodeSeconds : null,
      current,
      lastTrade: this.lastTradeDecision,
    });
  }

  /** Counts the champion's live decisions and trades, and remembers what its signals and reasoning said. */
  private watchTrades(live: LiveRunState, main: Decision, at: number): void {
    if (main.version === null || main.version !== live.championVersion || main.error) return;
    if (!this.tradeWatch || this.tradeWatch.version !== main.version) {
      this.tradeWatch = { version: main.version, decisions: 0, trades: 0, since: at, tradeTimes: [], recent: [], signals: new Map(), reasoning: [] };
    }
    const w = this.tradeWatch;
    w.decisions++;
    if (main.traded) {
      w.trades++;
      w.tradeTimes.push(at);
      if (w.tradeTimes.length > 400) w.tradeTimes.splice(0, w.tradeTimes.length - 400);
    }
    w.recent.push(main.traded);
    if (w.recent.length > OVERTRADING_DECISIONS) w.recent.shift();
    for (const [key, value] of Object.entries(main.signals ?? {})) {
      let seen = w.signals.get(key);
      if (!seen) {
        if (w.signals.size >= TRADE_WATCH_KEYS) continue;
        seen = new Set();
        w.signals.set(key, seen);
      }
      if (seen.size < TRADE_WATCH_VALUES) seen.add(JSON.stringify(value));
    }
    const reason = main.reasoning?.trim();
    if (reason && w.reasoning.length < 3 && !w.reasoning.includes(reason)) w.reasoning.push(clipText(reason, 300));
  }

  /** Live decisions without a trade after which the watchdog repairs the champion. */
  private noTradeWindow(cfg: LiveConfig): number {
    const byTime = Math.ceil((this.options.deadPolicyMinutes * 60) / Math.max(0.05, cfg.intervalSeconds));
    return Math.max(this.options.deadPolicyMinDecisions, byTime);
  }

  /** The champion of a trading run made no trade in a whole watchdog window (and a repair may start now). */
  private noTradeDue(): boolean {
    const run = this.tryRun();
    const live = run?.live;
    const cfg = run?.config.live;
    const w = this.tradeWatch;
    if (!live || !cfg || !w || w.trades > 0 || w.version !== live.championVersion || live.challengerVersion !== null) return false;
    if (!isTradingObjective(cfg) || this.now() < this.policyRepairNotBefore || this.versionLimitReached()) return false;
    return w.decisions >= this.noTradeWindow(cfg);
  }

  /**
   * §18.2: the champion trades far more often than the mission allows — with mission limits: 3 × the entries per round
   * within one round length (the harness cap: reaching it means it tried at least that often); without: half of the
   * newest OVERTRADING_DECISIONS decisions (at least 20 trades). Null when not (or a repair may not start now).
   */
  private overtradingNow(): { trades: number; windowSeconds: number } | null {
    const run = this.tryRun();
    const live = run?.live;
    const cfg = run?.config.live;
    const w = this.tradeWatch;
    if (!live || !cfg || !w || w.version !== live.championVersion || live.challengerVersion !== null) return null;
    if (!isTradingObjective(cfg) || this.now() < this.policyRepairNotBefore || this.versionLimitReached()) return null;
    if (cfg.episodeSeconds && cfg.maxEntriesPerEpisode) {
      const now = this.now();
      const recent = w.tradeTimes.filter((t) => now - t <= cfg.episodeSeconds! * 1000).length;
      return recent >= Math.max(2, 3 * cfg.maxEntriesPerEpisode) ? { trades: recent, windowSeconds: cfg.episodeSeconds } : null;
    }
    if (w.recent.length < OVERTRADING_DECISIONS) return null;
    const trades = w.recent.filter(Boolean).length;
    return trades >= 20 && trades * 2 >= w.recent.length ? { trades, windowSeconds: Math.round(w.recent.length * cfg.intervalSeconds) } : null;
  }

  /** "edge_pct: always 0, momentum: 3 values" — what the champion's signals did during the window. */
  private watchedSignalsText(w: TradeWatch): string {
    return [...w.signals.entries()]
      .map(([key, seen]) => `${key}: ${seen.size === 1 ? `always ${[...seen][0]}` : `${seen.size}${seen.size >= TRADE_WATCH_VALUES ? '+' : ''} different values`}`)
      .join(', ');
  }

  /**
   * §17 no-trade watchdog: the champion of a trading run made no trade in a whole window of live decisions. The
   * rewards of a policy that never acts are all the same, so replay and shadow comparisons can never pick a better
   * version. A builder writes a repaired version from the live evidence (what the observations contain, what the
   * champion's signals and reasoning said), and it replaces the champion directly when it passes the checks on the
   * newest live observations: no errors, signals that follow the data, and trades (or attempted orders, which the
   * harness blocks) on those observations or on their amplified copies.
   */
  private async repairBehavior(kind: 'no_trade' | 'overtrading', over: { trades: number; windowSeconds: number } | null = null): Promise<void> {
    const run = this.run();
    const live = run.live!;
    const cfg = this.effectiveCfg();
    const w = this.tradeWatch;
    const champion = live.championVersion !== null ? (live.versions.find((v) => v.version === live.championVersion) ?? null) : null;
    if (!w || !champion) return;
    // the window as it was when the watchdog fired (the champion keeps deciding while the builder works)
    const decisions = w.decisions;
    const minutes = Math.max(1, Math.round((this.now() - w.since) / 60_000));
    const signalsText = this.watchedSignalsText(w);
    const limits = missionLimitsLine(cfg);
    const what =
      kind === 'no_trade'
        ? `made no trade in ${decisions} live decisions (about ${minutes} min)`
        : `opened ${over?.trades ?? w.trades} positions within ${over?.windowSeconds ?? '?'} s${limits ? ` — the mission allows ${limits}` : ''}`;
    this.recordSelfHeal(
      `Champion v${champion.version} ${what}${kind === 'no_trade' && signalsText ? ` — its signals: ${clipText(signalsText, 240)}` : ''}. A builder writes a repaired version from the live data.`,
    );
    await Promise.all([this.obsLog.flush(), this.stepsLog.flush()]);
    const version = this.nextVersion();
    const pv = newVersion(version, 'building', this.rel.policyDir(version), this.now());
    live.versions.push(pv);
    this.taskVersion = version;
    live.learning = true;
    this.save();
    const rel = this.rel;
    try {
      if (!(await this.ensureEnvironment(`Building policy v${version}`))) {
        await this.failNoTradeRepair(pv, 'The environment is not ready.');
        return;
      }
      const observations = this.history.slice(-3).map((h) => h.observation);
      const latest = observations.length ? observations[observations.length - 1] : null;
      const commands = await this.commands(rel.observations, version);
      const championNotes = (await this.readNotes(champion.version)).text;
      const prompt = buildNoTradeRepairPrompt({
        kind,
        tradesInWindow: over?.trades,
        windowSeconds: over?.windowSeconds,
        run,
        cfg,
        runtime: this.runtime,
        commands,
        version,
        champion: champion.version,
        decisions,
        minutes,
        signals: signalsText,
        reasoning: w.reasoning,
        observations,
        fields: latest === null ? [] : observationFieldPaths(latest, 40),
        championNotes,
        environmentInterface: this.interfaceInfo(),
      });
      const session = this.deps.createChildSession(run, {
        title: `Live · ${run.title} · v${version} (${kind === 'no_trade' ? 'no-trade repair' : 'overtrading repair'})`,
        iteration: version,
      });
      pv.sessionId = session.id;
      const auditFrom = await this.headCommitNow(); // §20
      const doing = `Building v${version} — champion v${champion.version} ${kind === 'no_trade' ? `made no trade in ${decisions} live decisions` : 'trades far too often'}`;
      this.setPhase('improving', doing);
      const missingPolicy = (): MissingDeliverable[] =>
        fs.existsSync(this.layout.policyEntry(version)) ? [] : [{ path: rel.policyEntry(version), implement: policyInterfaceSummary(this.runtime, cfg) }];
      let outcome = await this.runBuilderWithBudget(session.id, prompt, missingPolicy, 'improving', doing);
      outcome = await this.finishDeliverables(session.id, outcome, missingPolicy, [commands.dryrun], 'improving');
      if (this.halted) return;
      await this.rebuildEnvironment(`after the builder session of v${version}`);
      if (this.halted) return;
      if (outcome.reason === 'error' || outcome.reason === 'aborted') {
        await this.failNoTradeRepair(pv, outcome.reason === 'aborted' ? 'The builder was stopped before it finished.' : `The builder failed: ${outcome.error ?? 'unknown error'}`);
        return;
      }
      if (!fs.existsSync(this.layout.policyEntry(version))) {
        await this.failNoTradeRepair(pv, `The builder did not create ${rel.policyEntry(version)}.`);
        return;
      }
      const notes = await this.readNotes(version);
      this.noteBuilderProposals(version, notes.text);
      pv.approach = notes.approach || (kind === 'no_trade' ? 'no-trade repair' : 'overtrading repair');
      pv.summary = notes.summary;
      pv.signalSummary = this.readSignalSummary(version);
      const repairAudit = this.reportLiveAudit(`v${version}`, await this.auditLiveWork(auditFrom, session.id)); // §20
      if (repairAudit) pv.summary = [pv.summary, repairAudit].filter(Boolean).join('\n\n');
      if (this.halted) return;
      this.setPhase('evaluating', `Checking v${version} on the newest live observations`);
      const verdict = await this.checkOnLiveData(version, observations);
      if (this.halted) return;
      if (verdict.problems.length) {
        await this.failNoTradeRepair(pv, `v${version} did not pass the checks on the newest live observations: ${verdict.problems.join(' · ')}`);
        return;
      }
      this.previousChampion = this.promoteVersion(
        run,
        version,
        `v${version} replaces v${champion.version}, which ${kind === 'no_trade' ? `made no trade in ${decisions} live decisions` : what} — on the newest live observations v${version} ${verdict.summary}.`,
      );
      pv.commit = await this.commit(`live: v${version} promoted (${kind === 'no_trade' ? 'no-trade' : 'overtrading'} repair of v${champion.version})`);
      this.policyRepairFailures = 0;
      this.tradeWatch = null;
      this.finishCycle(`v${version} replaced v${champion.version}, which ${kind === 'no_trade' ? 'never traded' : 'traded far too often'}.`);
    } catch (err) {
      if (this.halted || isAbortLike(err)) return;
      await this.failNoTradeRepair(pv, `The ${kind === 'no_trade' ? 'no-trade' : 'overtrading'} repair failed: ${errorText(err)}`);
    }
  }

  /**
   * §18.2: the policy opens a new position on far more of the (consecutive) observations than the mission allows —
   * it keeps no record of the round it entered. The observations are taken as one every interval seconds (a
   * conservative spacing: sampled observations are closer together, which only lowers the allowance).
   */
  private overtradingProblem(dry: DryrunResult, cfg: LiveConfig): string | null {
    if (dry.observations < 10 || dry.trades < 3) return null;
    const span = Math.round(dry.observations * cfg.intervalSeconds);
    let allowed: number;
    if (cfg.maxEntriesPerEpisode) {
      const episodes = cfg.episodeSeconds ? Math.ceil(span / cfg.episodeSeconds) + 1 : 2;
      allowed = cfg.maxEntriesPerEpisode * episodes;
    } else {
      allowed = Math.max(3, Math.ceil(0.3 * dry.observations));
    }
    if (dry.trades <= allowed) return null;
    const limits = missionLimitsLine(cfg);
    return `The policy trades on ${dry.trades} of ${dry.observations} consecutive observations (about ${span} s of data)${limits ? ` — the mission allows ${limits}` : ''}. It opens a new position again and again instead of taking one and holding it, which pays the spread every time and drains the budget. Keep your own record of the round / position you entered (set it when you DECIDE to trade — also in dry runs, where orders are not sent), hold for the rest of that round, and check the available cash and pending orders before an order. Keep the entry rules as presets in params.json.`;
  }

  /**
   * §17: the version the watchdog built is policy-only dry-run on the newest recorded live observations (the order
   * guard of the harness blocks every order), plus the trade probe when it does not trade on them.
   */
  private async checkOnLiveData(version: number, recent: readonly unknown[]): Promise<{ problems: string[]; summary: string }> {
    const cfg = this.cfg();
    const dry = await runDryrun({
      runtime: this.runtime,
      workspace: this.workspace,
      policyDir: this.layout.policyDir(version),
      rewardFile: null,
      rulesFile: this.layout.rules,
      delay: 1,
      dataFile: this.layout.observations,
      samplesFile: this.samplesForDryrun(),
      missing: 'null',
      timeoutMs: 180_000,
      count: 40,
      signal: this.abort.signal,
      env: this.policyEnv(version),
    });
    if (!dry.ok) {
      const problems: string[] = [];
      if (dry.error) problems.push(`Dry run: ${dry.error}`);
      for (const e of dry.errors) problems.push(`the policy failed on observation ${e.seq ?? '?'}: ${e.message}`);
      if (!problems.length) problems.push('The dry run did not pass.');
      return { problems, summary: '' };
    }
    const probe = dry.trades === 0 ? await this.tradeProbe(version) : null;
    if (this.halted) return { problems: [], summary: '' };
    // §21.6: the repaired version must trade on the history rounds OR on the newest live observations
    const history = this.historyReplayAvailable() ? await this.historyReplayOf(version) : null;
    if (this.halted) return { problems: [], summary: '' };
    const problems = this.usefulnessProblems(dry, cfg, probe, recent, history);
    const historyText = history?.ok ? `${describeHistoryReplay(history)} of the history` : '';
    const summary =
      dry.trades > 0
        ? `traded ${dry.trades} time${dry.trades === 1 ? '' : 's'} in ${dry.observations} decisions (about ${Math.round(dry.observations * cfg.intervalSeconds)} s)${historyText ? ` and ${historyText}` : ''}`
        : history?.ok && history.trades > 0
          ? `made ${historyText} although no trade on the newest ${dry.observations} live observations`
          : `traded on amplified copies of them (${probe?.variants.filter((p) => p.trades > 0).map((p) => p.name).join('; ') ?? 'probe'}) although not on the plain ones`;
    return { problems, summary };
  }

  /** §17: a no-trade repair that failed — the champion keeps running and gets a fresh window before the next try. */
  private async failNoTradeRepair(pv: LivePolicyVersion, reason: string): Promise<void> {
    pv.error = reason;
    this.setVersionStatus(pv, 'rejected', `v${pv.version} was rejected — ${reason}`);
    this.policyRepairFailures++;
    if (this.tradeWatch) {
      this.tradeWatch.decisions = 0;
      this.tradeWatch.since = this.now();
      this.tradeWatch.tradeTimes = [];
      this.tradeWatch.recent = [];
    }
    if (this.policyRepairFailures >= this.options.policyRepairMaxFailures) {
      this.policyRepairFailures = 0;
      this.policyRepairNotBefore = this.now() + this.options.policyRepairPauseMs;
      this.report(
        eventThreadEntry(
          'error',
          `${this.options.policyRepairMaxFailures} no-trade repair${this.options.policyRepairMaxFailures === 1 ? '' : 's'} in a row did not produce a policy that trades on the live data — the next attempt waits ${Math.round(this.options.policyRepairPauseMs / 60_000)} min. An instruction in this thread (what to trade on) helps the next builder.`,
          this.now(),
        ),
      );
    }
    try {
      pv.commit = await this.commit(`live: v${pv.version} rejected (no-trade repair)`);
    } catch {
      /* a commit problem does not change the outcome */
    }
    this.finishCycle(reason);
  }

  /** LEARN NOW (HttpError 409 when a cycle can't start). */
  learnNow(): void {
    const run = this.run();
    const live = run.live!;
    if (this.halted) throw new HttpError(409, 'The run is stopping.');
    if (this.waitingApproval) throw new HttpError(409, 'Approve the reward function first.');
    if (!this.feed) throw new HttpError(409, 'The run is still setting up.');
    if (live.challengerVersion !== null) {
      throw new HttpError(409, `Challenger v${live.challengerVersion} is being shadowed — wait for its decision.`);
    }
    if (this.task) throw new HttpError(409, 'An improvement cycle is already running.');
    if (this.healing) throw new HttpError(409, 'A self-heal (feed, reward function or environment) is in progress — try again in a moment.');
    if (this.versionLimitReached()) throw new HttpError(409, 'The maximum number of policy versions is reached.');
    if (this.counters.rewarded < this.options.minRewardedSteps) {
      throw new HttpError(409, `Collect at least ${this.options.minRewardedSteps} rewarded steps first (${this.counters.rewarded} so far).`);
    }
    this.improveRetryAt = null; // LEARN NOW replaces a scheduled retry
    this.startTask(null, () => this.improve());
  }

  private startTask(version: number | null, fn: () => Promise<void>): void {
    this.taskVersion = version;
    const task = fn()
      .catch((err) => {
        if (!this.halted && !isAbortLike(err)) console.error(`[localclaude] live run ${this.runId}: ${errorText(err)}`);
      })
      .finally(() => {
        if (this.task === task) {
          this.task = null;
          this.taskVersion = null;
        }
        this.afterTask();
      });
    this.task = task;
  }

  private afterTask(): void {
    if (this.halted) return;
    const run = this.tryRun();
    if (!run?.live) return;
    if (this.approvalAfterTask) {
      this.approvalAfterTask = false;
      void this.suspendForApproval();
      return;
    }
    if (this.versionLimitReached() && run.live.challengerVersion === null) {
      void this.halt('complete', `Reached the maximum of ${run.config.live!.maxPolicyVersions} policy versions.`);
      return;
    }
    // a shadow watch that ran over its limit while this task (e.g. the cycle's own commit) was still busy
    this.maybeAbandonShadow();
    if (this.task) return;
    this.checkLearnTriggers();
  }

  private finishCycle(detail: string | null): void {
    const run = this.tryRun();
    if (!run?.live || this.halted) return;
    const cfg = run.config.live!;
    run.live.learning = false;
    run.live.nextLearnAt = cfg.learnEveryMinutes !== null ? this.now() + cfg.learnEveryMinutes * 60_000 : null;
    this.learnMinutesScheduled = cfg.learnEveryMinutes;
    this.setPhase(this.livePhase(), detail);
  }

  /** Writes the train split (observations before the holdout, at most the newest 50 000) for the builder. */
  private async writeTrainSnapshot(window: EvaluationWindow): Promise<{ firstSeq: number | null; count: number }> {
    await this.obsLog.flush();
    // §20: the observation log is shared by every run in this folder — rows recorded before this run was created come
    // from older runs (another feed, another observation layout) and must not be handed to its builder
    const since = this.tryRun()?.createdAt ?? 0;
    // the newest lines within BOTH caps — observations with order books and context run to ~20 KB each, so 50 000 of
    // them would be ~1 GB: more than a V8 string can hold ("Invalid string length") and more than a builder can read
    const keep = new SnapshotTail(TRAIN_SNAPSHOT_MAX_LINES, TRAIN_SNAPSHOT_MAX_BYTES);
    await scanLines(this.layout.observations, (line) => {
      const m = /^\{"seq":(\d+)(?:,"at":(\d+))?/.exec(line);
      if (!m) return undefined;
      if (Number(m[1]) >= window.holdoutStart) return false;
      if (m[2] !== undefined && Number(m[2]) < since) return undefined;
      keep.push(line);
      return undefined;
    });
    const lines = keep.lines();
    await fsp.mkdir(this.layout.train, { recursive: true });
    await writeLinesAtomic(this.layout.trainObservations, lines);
    const first = lines.length ? /^\{"seq":(\d+)/.exec(lines[0]) : null;
    return { firstSeq: first ? Number(first[1]) : null, count: lines.length };
  }

  private async bestAndWorst(window: EvaluationWindow): Promise<{ best: StepLine[]; worst: StepLine[] }> {
    await this.stepsLog.flush();
    const candidates: StepLine[] = [];
    await forEachRunLine(this.layout.steps, this.runId, (s) => {
      const seq = typeof s.seq === 'number' ? s.seq : -1;
      if (seq < window.from || seq >= window.holdoutStart || typeof s.reward !== 'number') return;
      candidates.push({
        seq,
        observation: s.observation,
        action: s.action,
        reward: s.reward,
        breakdown: Array.isArray(s.breakdown) ? (s.breakdown as StepLine['breakdown']) : [],
        policyVersion: typeof s.policyVersion === 'number' ? s.policyVersion : 0,
      });
    });
    const sorted = [...candidates].sort((a, b) => (b.reward ?? 0) - (a.reward ?? 0));
    const best = sorted.slice(0, BEST_WORST_COUNT);
    const worst = sorted.slice(-BEST_WORST_COUNT).reverse().filter((s) => !best.includes(s));
    return { best, worst };
  }

  private replayTimeoutMs(window: EvaluationWindow): number {
    const cfg = this.cfg();
    return Math.min(3_600_000, Math.max(this.options.replayTimeoutMs, window.holdoutCount * cfg.decisionTimeoutSeconds * 1000 + 60_000));
  }

  /** Holdout replay of one version (judge terms filled in for judge / hybrid modes). */
  private async replayVersion(version: number, window: EvaluationWindow): Promise<ReplayResult> {
    const cfg = this.effectiveCfg();
    const judged = cfg.rewardMode !== 'code';
    const stepsOut = judged ? path.join(this.layout.evals, `v${version}-${window.holdoutStart}-${window.to}.jsonl`) : undefined;
    const result = await runReplay({
      runtime: this.runtime,
      workspace: this.workspace,
      policyDir: this.layout.policyDir(version),
      rewardFile: cfg.rewardMode === 'judge' ? null : this.layout.reward,
      dataFile: this.layout.observations,
      from: window.holdoutStart,
      to: window.to,
      delay: cfg.rewardDelaySteps,
      rulesFile: this.layout.rules,
      missing: judged ? 'null' : 'zero',
      stepsOut,
      timeoutMs: this.replayTimeoutMs(window),
      signal: this.abort.signal,
      env: this.policyEnv(version),
    });
    // §14.1: what the reward audit compares later (objective metric, per-rule statistics)
    this.replayAudit.set(version, { objectiveMetric: result.objectiveMetric ?? null, ruleStats: result.ruleStats ?? null });
    if (!judged || !stepsOut) return result;
    return { ...result, ...(await this.judgeReplay(stepsOut, window, cfg)) };
  }

  private async judgeReplay(stepsOut: string, window: EvaluationWindow, cfg: LiveConfig): Promise<Pick<ReplayResult, 'meanReward' | 'steps' | 'positiveRate' | 'totalReward'>> {
    const decisions: { seq: number; action: unknown; breakdown: Record<string, number | null> }[] = [];
    await scanLines(stepsOut, (line) => {
      try {
        const d = JSON.parse(line) as { seq: number; action: unknown; breakdown?: Record<string, number | null> };
        decisions.push({ seq: d.seq, action: d.action, breakdown: d.breakdown ?? {} });
      } catch {
        /* skip */
      }
    });
    const observations = new Map<number, unknown>();
    const firstNeeded = window.holdoutStart;
    await scanLines(this.layout.observations, (line) => {
      const m = /^\{"seq":(\d+)/.exec(line);
      if (!m) return undefined;
      const seq = Number(m[1]);
      if (seq > window.to) return false;
      if (seq < firstNeeded) return undefined;
      try {
        observations.set(seq, (JSON.parse(line) as { observation: unknown }).observation);
      } catch {
        /* skip */
      }
      return undefined;
    });
    const actions = new Map<number, unknown>();
    const seqs: number[] = [];
    for (let s = window.holdoutStart; s <= window.to; s++) if (observations.has(s)) seqs.push(s);
    // the replay's own decisions (the policy acted on every holdout observation)
    const replayActions = new Map(decisions.map((d) => [d.seq, d.action]));
    for (const s of seqs) actions.set(s, replayActions.get(s) ?? null);
    const stride = Math.max(1, Math.ceil(decisions.length / MAX_JUDGED_REPLAY_STEPS));
    const totals: (number | null)[] = [];
    for (let i = 0; i < decisions.length; i += stride) {
      if (this.halted) break;
      const d = decisions[i];
      const idx = seqs.indexOf(d.seq);
      if (idx < 0) continue;
      const start = Math.max(0, idx - HISTORY_BEFORE);
      const history = seqs
        .slice(start, idx + cfg.rewardDelaySteps + 1)
        .map((s) => ({ seq: s, observation: observations.get(s), action: actions.get(s) ?? null }));
      const values: Record<string, number | null> = { ...d.breakdown };
      const needJudge = cfg.rewardRules.filter((r) => typeof values[r.id] !== 'number');
      if (needJudge.length) {
        try {
          const magnitudes = await this.judgeMagnitudes(history, idx - start, needJudge);
          for (const r of needJudge) values[r.id] = signedValue(r, magnitudes[r.id] ?? 0);
        } catch (err) {
          if (isAbortLike(err)) throw err;
          totals.push(null);
          continue;
        }
      }
      const nums = cfg.rewardRules.map((r) => values[r.id]).filter((v): v is number => typeof v === 'number');
      totals.push(nums.length ? round6(nums.reduce((a, b) => a + b, 0)) : null);
    }
    return summarizeTotals(totals);
  }

  private async restoreRewardFiles(): Promise<void> {
    if (!this.gitReady) return;
    const rel = this.rel;
    await this.options.git.run(this.workspace, ['checkout', 'HEAD', '--', rel.reward, rel.rewardTest], { allowFail: true });
  }

  /**
   * A failed improvement cycle (§13.1.2): the version gets `status` and `reason`; with autopilot the cycle is retried
   * with back-off (the next builder prompt starts with the reason and the failing output).
   */
  private async failCycle(pv: LivePolicyVersion, status: 'failed' | 'rejected', reason: string, commitMessage: string, tail = ''): Promise<void> {
    pv.error = reason;
    this.setVersionStatus(pv, status, `v${pv.version} ${status === 'failed' ? 'failed' : 'was rejected'} — ${reason}`);
    // a version that never got evaluated did not apply the user's instructions — the next cycle (or the retry) does
    if (status === 'failed') this.requeueInstructions(pv.version);
    pv.commit = await this.commit(commitMessage);
    this.finishCycle(reason);
    await this.scheduleImproveRetry(pv.version, { reason, tail });
  }

  /** §12.3: instructions consumed by a version that never got evaluated go back to the queue (see threadHooks). */
  private requeueInstructions(version: number): void {
    const run = this.tryRun();
    if (!run) return;
    const count = requeueInstructionsOfVersion(run, version);
    if (!count) return;
    console.error(`[localclaude] live run ${this.runId}: v${version} was not evaluated — ${count} instruction${count === 1 ? '' : 's'} go back to the queue for the next cycle.`);
    this.save();
  }

  private async scheduleImproveRetry(version: number | null, failure: Failure): Promise<void> {
    if (!this.autopilot() || this.halted) return;
    this.improveFailures++;
    const delay = await this.recordFailure(
      'improve',
      { reason: failure.reason, tail: clipTail(failure.tail || this.sessionTail(this.lastBuilderSessionId)) },
      { key: version === null ? 'improve' : `improve:v${version}`, failures: this.improveFailures },
    );
    if (this.halted) return;
    this.improveRetryAt = this.now() + delay;
  }

  /**
   * The evaluation window of a cycle: the configured window, widened when the reward delay is so long that the 20 %
   * holdout could never hold `delay + 5` scored steps (a declared REWARD_DELAY_STEPS of 180 at a window of 500 would
   * otherwise skip every cycle forever). Null while the observations on disk are still too few.
   */
  private evaluationWindow(cfg: LiveConfig): EvaluationWindow | null {
    if (this.firstSeq === null) return null;
    // §18.5: the holdout covers EVALUATION_EPISODES rounds (plus the reward delay) when the mission names a round length
    const episodes = this.episodeObservations(cfg);
    const byEpisodes = episodes ? Math.ceil((episodes + cfg.rewardDelaySteps + 5) / (1 - TRAIN_FRACTION)) : 0;
    const window = Math.max(cfg.evaluationWindow, requiredEvaluationWindow(cfg.rewardDelaySteps), byEpisodes);
    return splitEvaluationWindow(this.firstSeq, this.lastSeq, window, cfg.rewardDelaySteps);
  }

  /** §18.5: observations that cover EVALUATION_EPISODES rounds (0 when the run has no round length). */
  private episodeObservations(cfg: LiveConfig): number {
    return cfg.episodeSeconds ? Math.ceil((EVALUATION_EPISODES * cfg.episodeSeconds) / Math.max(0.05, cfg.intervalSeconds)) : 0;
  }

  /** §18.5: live observations a challenger is shadowed for — the configured count, at least EVALUATION_EPISODES rounds. */
  private shadowTarget(cfg: LiveConfig): number {
    return Math.max(cfg.shadowObservations, this.episodeObservations(cfg));
  }

  /**
   * The version number of the next cycle. A retried cycle (§13.1.2) reuses the number of the newest version when that
   * attempt failed before it was evaluated, so endless retries do not pile up failed entries: the entry is dropped and
   * rebuilt (its folder is reused, like a retried setup reuses v1).
   */
  private improveVersionNumber(): number {
    const live = this.liveState();
    const newest = live.versions.reduce<LivePolicyVersion | null>((m, v) => (!m || v.version > m.version ? v : m), null);
    const retries = this.tryRun()?.autopilotState?.retries ?? {};
    if (newest && newest.status === 'failed' && newest.version !== live.championVersion && (retries[`improve:v${newest.version}`] ?? 0) > 0) {
      live.versions = live.versions.filter((v) => v !== newest);
      return newest.version;
    }
    return this.nextVersion();
  }

  /** Flushes the logs, computes the window and registers the new version — everything a cycle needs before its builder. */
  private async prepareCycle(cfg: LiveConfig): Promise<{ window: EvaluationWindow; version: number; pv: LivePolicyVersion } | null> {
    const live = this.liveState();
    await Promise.all([this.obsLog.flush(), this.stepsLog.flush()]);
    // rules.json carries the weights the replays use — rule edits made through a config PATCH land here
    await this.writeRulesFile().catch(() => undefined);
    const window = this.evaluationWindow(cfg);
    if (!window) {
      const available = this.firstSeq === null ? 0 : this.lastSeq - this.firstSeq + 1;
      const needed = requiredEvaluationWindow(cfg.rewardDelaySteps);
      const detail = `Not enough observations for a holdout evaluation yet: ${available} recorded, about ${needed} needed with a reward delay of ${cfg.rewardDelaySteps} step${cfg.rewardDelaySteps === 1 ? '' : 's'}.`;
      this.report(eventThreadEntry('phase', `Improvement cycle skipped — ${detail}`, this.now()));
      this.finishCycle(detail);
      return null;
    }
    const version = this.improveVersionNumber();
    const pv = newVersion(version, 'building', this.rel.policyDir(version), this.now());
    live.versions.push(pv);
    this.taskVersion = version;
    this.save();
    return { window, version, pv };
  }

  private async improve(): Promise<void> {
    const run = this.run();
    const cfg = this.effectiveCfg();
    const live = run.live!;
    const rel = this.rel;
    live.learning = true;
    this.observationsSinceLearn = 0;
    // §22.2: the bets and market checks since the previous review are what this review looks at
    const reviewSince = live.lastLearnAt ?? 0;
    const cadence = tradeCadence(cfg, isTradingObjective(cfg));
    const betsSince = (live.bets ?? []).filter((b) => b.settledAt !== null && b.at >= reviewSince);
    this.betsReview = betsSection(
      betsSince.length ? betsSince : (live.bets ?? []).filter((b) => b.settledAt !== null).slice(-(cadence.reviewEvery ?? 10)),
      (live.marketChecks ?? []).filter((c) => c.at >= reviewSince),
      cadence.reviewEvery,
    );
    live.tradesSinceReview = 0;
    this.reviewRequested = false;
    live.lastLearnAt = this.now();
    live.nextLearnAt = null;
    this.setPhase('improving', 'Preparing the improvement cycle');
    let prepared: { window: EvaluationWindow; version: number; pv: LivePolicyVersion } | null;
    try {
      prepared = await this.prepareCycle(cfg);
    } catch (err) {
      // a locked log file or an unreadable policy folder must not leave the run marked "learning" for good
      if (this.halted || isAbortLike(err)) return;
      const reason = errorText(err);
      this.finishCycle(`The improvement cycle failed: ${reason}`);
      await this.scheduleImproveRetry(null, { reason, tail: '' });
      return;
    }
    if (!prepared) return;
    const { window, version, pv } = prepared;
    try {
      const snapshot = await this.writeTrainSnapshot(window);
      const { best, worst } = await this.bestAndWorst(window);
      // §21.2: the evidence is measured again from the history and this run's own rounds before every builder
      const { evidence, previousFindings } = await this.refreshEvidenceForCycle();
      if (this.halted) return;
      const champion = live.championVersion !== null ? (live.versions.find((v) => v.version === live.championVersion) ?? null) : null;
      const championNotes = champion ? (await this.readNotes(champion.version)).text : '';
      const regenerate = await this.rulesNeedingRegeneration();
      const commands = await this.commands(rel.trainObservations, version);
      if (this.halted) return;
      // §21.6: a run with history judges versions on hundreds of old rounds — the champion's figures come first (the
      // builder sees them) and are reused for the decision after the candidate is built
      let historyAvailable = this.historyReplayAvailable();
      let championHistory: HistoryReplayResult | null = null;
      if (historyAvailable && champion) {
        this.setPhase('improving', `Replaying champion v${champion.version} on the holdout rounds of the history`);
        championHistory = await this.historyReplayOf(champion.version);
        if (this.halted) return;
        if (!championHistory.available) {
          historyAvailable = false;
          championHistory = null;
        } else if (championHistory.ok) {
          champion.historyReplay = this.historyFigures(championHistory);
          this.save();
        } else {
          this.report(
            eventThreadEntry(
              'error',
              `Champion v${champion.version} could not be replayed on the history (${firstLine(championHistory.error ?? 'no figures', 300)}) — v${version} will be judged on its own history figures.`,
              this.now(),
            ),
          );
        }
      }
      if (!(await this.ensureEnvironment(`Building policy v${version}`))) return;
      // §10.1: instructions the user gave in the run thread are applied by this cycle's builder
      const instructions = pendingInstructionsOf(run);
      // §13.1.5: patience never stops a LIVE run — it only widens the exploration hint of the next builder prompt
      const rejections = this.consecutiveRejections();
      const prompt = buildImprovePrompt({
        run,
        cfg,
        runtime: this.runtime,
        version,
        champion,
        championNotes,
        window,
        best,
        worst,
        lessons: run.learnings,
        commands,
        regenerateRules: regenerate,
        rollingReward: live.metrics.rollingReward,
        trainFirstSeq: snapshot.firstSeq,
        instructions: instructions.map((i) => i.text),
        consecutiveRejections: rejections >= run.config.patience ? rejections : 0,
        previousAttempt: this.previousAttempt('improve'), // §13.1.2
        buildFailure: this.buildFailure, // §14.2
        environmentInterface: this.interfaceInfo(), // §15.1
        evidence, // §21.2
        previousFindings,
        betsReview: this.betsReview, // §22.2
        historyReplay: historyAvailable
          ? { episodes: championHistory?.episodes ?? 0, minTrades: HISTORY_MIN_TRADES, champion: championHistory?.ok ? (champion?.historyReplay ?? null) : null }
          : null, // §21.6
      });
      const session = this.deps.createChildSession(run, { title: `Live · ${run.title} · v${version}`, iteration: version });
      pv.sessionId = session.id;
      const auditFrom = await this.headCommitNow(); // §20
      if (instructions.length) {
        const appliedAt = this.now();
        markInstructionsApplied(run, instructions, `Improvement cycle → v${version}`, appliedAt);
        // §12.3: from this version on the champion's steps and trades are counted per instruction
        recordAppliedInstructions(run, instructions, `Improvement cycle → v${version}`, version, appliedAt);
      }
      this.setPhase(
        'improving',
        instructions.length
          ? `Building policy v${version} — applying ${instructions.length === 1 ? 'your instruction' : `${instructions.length} instructions`}`
          : `Building policy v${version}`,
      );
      const missingPolicy = (): MissingDeliverable[] =>
        fs.existsSync(this.layout.policyEntry(version)) ? [] : [{ path: rel.policyEntry(version), implement: policyInterfaceSummary(this.runtime, cfg) }];
      let outcome = await this.runBuilderWithBudget(session.id, prompt, missingPolicy, 'improving', `Building policy v${version}`);
      outcome = await this.finishDeliverables(session.id, outcome, missingPolicy, [commands.replay(version)], 'improving');
      if (this.halted) return;
      // §14.2: environment code the builder changed is rebuilt / restarted before the evaluation
      await this.rebuildEnvironment(`after the builder session of v${version}`);
      if (this.halted) return;
      if (outcome.reason === 'error' || outcome.reason === 'aborted') {
        await this.failCycle(
          pv,
          'failed',
          outcome.reason === 'aborted' ? 'The builder was stopped before it finished.' : `The builder failed: ${outcome.error ?? 'unknown error'}`,
          `live: v${version} failed (builder ${outcome.reason})`,
        );
        return;
      }
      if (!fs.existsSync(this.layout.policyEntry(version))) {
        await this.failCycle(pv, 'failed', `The builder did not create ${rel.policyEntry(version)}.`, `live: v${version} failed (no policy written)`);
        return;
      }
      const notes = await this.readNotes(version);
      this.noteBuilderProposals(version, notes.text);
      pv.approach = notes.approach;
      pv.summary = notes.summary;
      // §12.2: what this version trades on — shown even when it is rejected later
      pv.signalSummary = this.readSignalSummary(version);
      // §20: the run's own audit of the builder's work, under the builder's report
      const cycleAudit = this.reportLiveAudit(`v${version}`, await this.auditLiveWork(auditFrom, session.id));
      if (cycleAudit) pv.summary = [pv.summary, cycleAudit].filter(Boolean).join('\n\n');
      if (this.halted) return;
      if (regenerate.length && cfg.rewardMode !== 'judge') {
        this.setPhase('evaluating', 'Verifying the updated reward function');
        const problems = await this.verifyReward();
        if (this.halted) return;
        if (problems.length) {
          await this.restoreRewardFiles();
          await this.failCycle(
            pv,
            'failed',
            `The updated reward function failed verification: ${problems.join(' · ')}`,
            `live: v${version} failed (reward function verification)`,
            problems.join('\n'),
          );
          return;
        }
        await this.markRulesGenerated();
        await this.restartRewarder();
        if (!run.config.yolo) {
          live.rewardFunctionApproved = false;
          this.approvalAfterTask = true;
        }
      }
      this.setVersionStatus(
        pv,
        'candidate',
        `v${version} is built${pv.approach ? ` (${pv.approach})` : ''} — replaying it${champion ? ` against champion v${champion.version}` : ''} on ${historyAvailable ? 'the holdout rounds of the history and ' : ''}the holdout window.`,
      );
      // §21.6: history FIRST — the candidate on the same holdout rounds as the champion
      let candidateHistory: HistoryReplayResult | null = null;
      if (historyAvailable) {
        this.setPhase('evaluating', `Replaying v${version} on the ${championHistory?.episodes ? `${championHistory.episodes} ` : ''}holdout rounds of the history`);
        candidateHistory = await this.historyReplayOf(version);
        if (this.halted) return;
        if (!candidateHistory.available) {
          historyAvailable = false;
          candidateHistory = null;
        } else if (candidateHistory.ok) {
          pv.historyReplay = this.historyFigures(candidateHistory);
        }
      }
      this.setPhase(
        'evaluating',
        `Replaying v${version}${champion ? ` and champion v${champion.version}` : ''} on the holdout window (seq ${window.holdoutStart}–${window.to})`,
      );
      let championReplay: ReplayResult | null = null;
      let candidateReplay: ReplayResult;
      // a champion whose replay fails (its code no longer loads) must not reject every candidate: it is judged alone
      let championProblem: string | null = null;
      try {
        [candidateReplay, championReplay] = await Promise.all([
          this.replayVersion(version, window),
          champion
            ? this.replayVersion(champion.version, window).catch((err: unknown) => {
                if (this.halted || isAbortLike(err)) throw err;
                championProblem = errorText(err);
                return null;
              })
            : Promise.resolve(null),
        ]);
      } catch (err) {
        if (this.halted || isAbortLike(err)) return;
        await this.failCycle(pv, 'rejected', `Holdout replay failed: ${errorText(err)}`, `live: v${version} rejected (replay failed)`);
        return;
      }
      if (this.halted) return;
      if (champion && championReplay && championReplay.steps === 0 && championReplay.firstError) {
        championProblem = championReplay.firstError;
        championReplay = null;
      }
      if (champion && championProblem) {
        this.report(
          eventThreadEntry(
            'error',
            `Champion v${champion.version} failed on the holdout replay (${firstLine(championProblem, 400)}) — v${version} is judged on its own.`,
            this.now(),
          ),
        );
      }
      pv.replayReward = candidateReplay.meanReward;
      pv.baselineReplayReward = championReplay?.meanReward ?? null;
      let decision = decideAfterReplay({
        candidate: candidateReplay.meanReward,
        champion: championReplay ? championReplay.meanReward : null,
        marginPct: cfg.promoteMarginPct,
        shadowChallenger: cfg.shadowChallenger,
      });
      if (candidateReplay.steps === 0 && candidateReplay.firstError) {
        decision = { decision: 'rejected', reason: `v${version} failed on the holdout replay: ${candidateReplay.firstError}` };
      } else if (champion && championProblem) {
        decision = { ...decision, reason: `${decision.reason} The champion's replay failed (${firstLine(championProblem, 200)}), so the candidate was judged on its own.` };
      }
      const liveReplayText = `replay ${fmtReward(candidateReplay.meanReward)} vs ${fmtReward(championReplay?.meanReward ?? null)}`;
      // §21.6: when the history replay exists it decides; the live holdout replay is reported alongside
      let inconclusive = false;
      let historyDecided = false;
      if (candidateHistory) {
        if (!candidateHistory.ok) {
          this.report(
            eventThreadEntry('error', `The history replay of v${version} could not run (${firstLine(candidateHistory.error ?? 'no figures', 300)}) — judged on the live holdout replay instead.`, this.now()),
          );
        } else if (candidateHistory.trades === 0 && candidateHistory.policyErrors > 0) {
          decision = { decision: 'rejected', reason: `v${version} failed on the history replay (${candidateHistory.policyErrors} errors in ${candidateHistory.decisions} decisions): ${firstLine(candidateHistory.errors[0]?.message ?? 'policy error', 300)}` };
        } else {
          const championFigures = champion && championHistory?.ok ? this.historyFigures(championHistory) : null;
          const verdict = decideAfterHistoryReplay({
            version,
            candidate: this.historyFigures(candidateHistory),
            champion: championFigures,
            championVersion: champion?.version ?? null,
            marginPct: cfg.promoteMarginPct,
            minTrades: HISTORY_MIN_TRADES,
            shadowChallenger: cfg.shadowChallenger,
          });
          historyDecided = true;
          inconclusive = verdict.decision === 'inconclusive';
          // the version record carries the history figures (per round); the live replay stays in the text
          pv.replayReward = candidateHistory.returnPerEpisode;
          pv.baselineReplayReward = championFigures?.returnPerEpisode ?? null;
          decision = { decision: verdict.decision === 'inconclusive' ? 'rejected' : verdict.decision, reason: `${verdict.reason} Live holdout ${liveReplayText}.` };
        }
      }
      // §14.1: does the reward still measure the objective? A revision re-scores every version with the new reward,
      // and nothing is promoted on numbers the old (degenerate) reward produced — the next cycle starts fresh. (A
      // decision made on the history does not rest on the reward and stands.)
      if (candidateReplay.steps > 0 && (await this.auditReward(pv, champion, window, 'replay')) && !historyDecided) {
        if (this.halted) return;
        decision = {
          decision: 'rejected',
          reason: `The reward rules were revised after this evaluation (${firstLine(this.tryRun()?.live?.rewardAudit?.note ?? 'reward audit', 200)}) — v${version} was built and scored for the old reward, so it is not promoted on those numbers; the next cycle builds against the new reward.`,
        };
        if (this.autopilot()) this.improveRetryAt = this.now();
      }
      if (this.halted) return;
      const replayText = historyDecided
        ? `history ${fmtReward(pv.replayReward)} vs ${fmtReward(pv.baselineReplayReward)} per round over ${candidateHistory?.episodes ?? 0} rounds; live ${liveReplayText}`
        : liveReplayText;
      if (inconclusive) {
        // neither promoted nor a rejection that counts for patience — the next cycle tries again
        pv.error = decision.reason;
        this.setVersionStatus(pv, 'rejected', `v${version} was not promoted — ${decision.reason}`);
        pv.commit = await this.commit(`live: v${version} inconclusive (${replayText})`);
        this.setPhase('learning', decision.reason);
        this.finishCycle(decision.reason);
        this.noteStageSuccess('improve');
        return;
      }
      if (decision.decision === 'shadow') {
        live.challengerVersion = version;
        this.setVersionStatus(
          pv,
          'shadow',
          `v${version} passed the ${historyDecided ? 'history replay' : 'holdout replay'} (${replayText}) — shadowing it next to the champion for ${this.shadowTarget(cfg)} live observations.`,
        );
        this.stats.set(version, { liveSum: 0, liveN: 0, shadowSum: 0, shadowN: 0, champSum: 0, champN: 0 });
        pv.commit = await this.commit(`live: v${version} shadow (${replayText})`);
        live.learning = false;
        this.setPhase('shadowing', `Shadowing v${version} for ${this.shadowTarget(cfg)} live observations — ${decision.reason}`);
        this.noteStageSuccess('improve');
        return;
      }
      this.setPhase('learning', decision.reason);
      if (decision.decision === 'promote') {
        this.previousChampion = this.promoteVersion(run, version, `v${version} is the new champion — ${decision.reason}`);
      } else {
        this.setVersionStatus(pv, 'rejected', `v${version} was rejected — ${decision.reason}`);
      }
      pv.commit = await this.commit(`live: v${version} ${decision.decision === 'promote' ? 'promoted' : 'rejected'} (${replayText})`);
      await this.reflect(pv, champion, decision.decision === 'promote' ? 'Promoted' : 'Rejected', decision.reason);
      this.finishCycle(decision.reason);
      this.noteStageSuccess('improve');
    } catch (err) {
      if (this.halted || isAbortLike(err)) return;
      const reason = errorText(err);
      if (pv.status === 'building' || pv.status === 'candidate') {
        pv.error = reason;
        this.setVersionStatus(pv, 'failed', `v${version} failed — ${pv.error}`);
        this.requeueInstructions(version);
      }
      this.finishCycle(`The improvement cycle failed: ${reason}`);
      await this.scheduleImproveRetry(version, { reason, tail: '' });
    }
  }

  private async concludeShadow(version: number): Promise<void> {
    const run = this.run();
    const live = run.live!;
    const cfg = run.config.live!;
    const pv = live.versions.find((v) => v.version === version);
    if (!pv || pv.status !== 'shadow') return;
    const st = this.statsFor(version);
    let decision: { decision: 'promote' | 'rejected'; reason: string } = decideAfterShadow({
      shadowMean: st.shadowN ? st.shadowSum / st.shadowN : null,
      championMean: st.champN ? st.champSum / st.champN : null,
      marginPct: cfg.promoteMarginPct,
    });
    const champion = live.championVersion !== null ? (live.versions.find((v) => v.version === live.championVersion) ?? null) : null;
    live.challengerVersion = null;
    live.learning = true;
    // §14.1: the audit after the shadow decision (the replay numbers of both versions are still on record)
    const window = this.evaluationWindow(this.effectiveCfg());
    if (window && (await this.auditReward(pv, champion, window, 'shadow'))) {
      if (this.halted) return;
      decision = {
        decision: 'rejected',
        reason: `The reward rules were revised after shadowing (${firstLine(this.tryRun()?.live?.rewardAudit?.note ?? 'reward audit', 200)}) — the shadow scores came from the old reward, so v${version} is not promoted on them; the next cycle builds against the new reward.`,
      };
      if (this.autopilot()) this.improveRetryAt = this.now();
    }
    if (this.halted) return;
    if (decision.decision === 'promote') {
      this.previousChampion = this.promoteVersion(run, version, `v${version} is the new champion after shadowing — ${decision.reason}`);
    } else {
      this.setVersionStatus(pv, 'rejected', `v${version} was rejected after shadowing — ${decision.reason}`);
    }
    this.setPhase('learning', decision.reason);
    pv.commit = await this.commit(
      `live: v${version} ${decision.decision === 'promote' ? 'promoted' : 'rejected'} (replay ${fmtReward(pv.replayReward)} vs ${fmtReward(pv.baselineReplayReward)}; shadow ${fmtReward(pv.shadowReward)} vs ${fmtReward(st.champN ? st.champSum / st.champN : null)})`,
    );
    await this.reflect(pv, champion, decision.decision === 'promote' ? 'Promoted after shadowing' : 'Rejected after shadowing', decision.reason);
    this.finishCycle(decision.reason);
    this.noteStageSuccess('improve');
  }

  private async reflect(pv: LivePolicyVersion, champion: LivePolicyVersion | null, decision: string, reason: string): Promise<void> {
    const run = this.tryRun();
    if (!run?.config.live || this.halted) return;
    try {
      const notes = await this.readNotes(pv.version);
      const prompt = buildLiveReflectionPrompt({
        cfg: run.config.live,
        version: pv,
        champion,
        decision,
        reason,
        notes: notes.text,
        lessons: run.learnings,
      });
      const res = await callModelJson({
        ollama: this.deps.getOllama(),
        model: judgeModelOf(run.config),
        system: prompt.system,
        user: prompt.user,
        schema: LIVE_REFLECTION_SCHEMA,
        signal: this.modelSignal(),
        numCtx: Math.min(run.config.contextWindow, 16384),
        validate: (value) => {
          const obj = asObject(value);
          const learnings = asTextList(obj.learnings, 5, 300);
          const general = Array.isArray(obj.general) ? obj.general.map((g) => g === true) : [];
          return { learnings, general };
        },
      });
      if (!res.learnings.length) return;
      pv.learnings = res.learnings;
      this.report(learningsThreadEntry(res.learnings, this.now()));
      const current = this.tryRun();
      if (current) current.learnings = mergeLessons(current.learnings, res.learnings, RUN_LESSONS_MAX).lessons;
      await recordLessons({
        workspace: this.workspace,
        dataDir: this.deps.dataDir(),
        lessons: res.learnings.map((text, i) => ({ text, general: res.general[i] === true })),
      });
      this.save();
    } catch (err) {
      if (!isAbortLike(err) && !this.halted) {
        console.error(`[localclaude] live run ${this.runId}: reflection failed: ${errorText(err)}`);
      }
    }
  }

  // ───────────────────────────── manual promotion ─────────────────────────────

  async promote(version: number, how: 'promote' | 'rollback'): Promise<void> {
    const run = this.run();
    assertPromotable(run, version);
    if (this.taskVersion === version) throw new HttpError(409, `Policy v${version} is being evaluated right now.`);
    const live = run.live!;
    if (live.championVersion === version) return;
    const wasShadow = live.challengerVersion === version;
    this.previousChampion = this.promoteVersion(
      run,
      version,
      how === 'rollback' ? `Rolled back to v${version}.` : `v${version} was promoted manually.`,
    );
    this.championRetry = null;
    if (this.feed && !this.halted) {
      run.phase = wasShadow || live.challengerVersion === null ? 'live' : run.phase;
    }
    run.phaseDetail = how === 'rollback' ? `Rolled back to v${version}.` : `v${version} was promoted manually.`;
    this.save();
    const sha = await this.commit(how === 'rollback' ? `live: rolled back to v${version}` : `live: v${version} promoted manually`);
    if (sha) {
      const target = this.tryRun()?.live?.versions.find((v) => v.version === version);
      if (target && !target.commit) target.commit = sha;
    }
  }

  // ───────────────────────────── stopping ─────────────────────────────

  private async stopLiveLoop(force: boolean): Promise<void> {
    if (this.tickTimer) {
      clearInterval(this.tickTimer);
      this.tickTimer = null;
    }
    this.activeMsBase = this.activeMsNow();
    this.activeSince = null;
    const feed = this.feed;
    this.feed = null;
    if (feed) await withTimeout(feed.stop(), force ? 2000 : 10_000);
    const sources = this.dataSources;
    this.dataSources = null;
    if (sources) await withTimeout(sources.stop(), force ? 500 : 3000);
    // an observation stuck in a hung reward / judge call is abandoned (the abort signal ends it eventually)
    if (!(await withTimeout(this.queue, force ? 500 : 10_000))) this.queue = Promise.resolve();
    await withTimeout(this.syncing, force ? 500 : 5000);
    const runners = [this.champion, this.challenger].filter((r): r is PolicyRunner => r !== null);
    this.champion = null;
    this.challenger = null;
    await Promise.allSettled(runners.map((r) => r.stop(force ? { save: false } : { save: true, timeoutMs: 5000 })));
    const rewarder = this.rewarder;
    this.rewarder = null;
    if (rewarder) await rewarder.stop();
    for (const entry of this.history) {
      if (entry.rewarded) continue;
      entry.rewarded = true;
      this.logStep(entry.step);
    }
    this.history = [];
    await Promise.allSettled([this.obsLog.flush(), this.stepsLog.flush()]);
  }

  /** Stops acting (feed + runners off) until the user approves the updated reward function. */
  private async suspendForApproval(): Promise<void> {
    if (this.halted) return;
    await this.stopLiveLoop(false);
    if (this.halted) return;
    this.flushBroadcast();
    const live = this.tryRun()?.live;
    if (live) live.metrics.feedStatus = 'idle';
    this.awaitApproval('The reward function was regenerated for the changed rules — review and approve it to continue.');
  }

  halt(kind: HaltKind, reason: string | null = null): Promise<void> {
    if (this.halting) return this.halting;
    this.stopping = kind;
    this.improveRetryAt = null; // pause / stop cancel scheduled retries (resume re-arms them from the stored state)
    this.halting = (async () => {
      const force = kind === 'force';
      this.abort.abort();
      const child = this.childSessionId;
      if (child) {
        try {
          if (force) this.deps.runs.forceStop(child);
          else this.deps.runs.abort(child);
        } catch {
          /* the child run may already be gone */
        }
      }
      try {
        await this.stopLiveLoop(force);
      } catch (err) {
        console.error(`[localclaude] live run ${this.runId}: stopping failed: ${errorText(err)}`);
      }
      await this.stopEnvironment(kind);
      if (!force) await withTimeout(Promise.allSettled([this.mainTask, this.task]), 15_000);
      this.flushBroadcast();
      await this.persistActiveMs();
      const run = this.tryRun();
      if (run) {
        const live = run.live;
        if (live) {
          live.learning = false;
          live.nextLearnAt = null;
          live.metrics.feedStatus = 'idle';
          for (const v of live.versions) {
            if (v.status === 'building' || v.status === 'candidate') {
              v.error ??=
                kind === 'shutdown'
                  ? INTERRUPTED_BY_RESTART
                  : (kind === 'fail' || kind === 'complete') && reason
                    ? reason
                    : INTERRUPTED_BY_PAUSE;
              this.setVersionStatus(v, 'failed', `v${v.version} failed — ${v.error}`);
              requeueInstructionsOfVersion(run, v.version); // its instructions are applied by the next cycle
            }
          }
        }
        if (run.autopilotState && kind !== 'pause' && kind !== 'shutdown') {
          // only a pause keeps its pending retry (it is re-armed on resume)
          run.autopilotState.nextRetryAt = null;
          run.autopilotState.nextRetryReason = null;
        }
        switch (kind) {
          case 'pause':
            run.status = 'paused';
            run.phase = 'paused';
            run.phaseDetail = 'Paused — the feed is off and the policy state is saved.';
            break;
          case 'shutdown':
            // the same marker as a crash recovery: the autopilot resumes the run on the next boot (§13.1.4)
            run.status = 'paused';
            run.phase = 'paused';
            run.phaseDetail = PAUSED_BY_RESTART_DETAIL;
            break;
          case 'stop':
          case 'force':
            run.status = 'stopped';
            run.phase = 'done';
            run.phaseDetail = null;
            run.stopReason = reason ?? (force ? 'Force-stopped by the user.' : 'Stopped by the user.');
            break;
          case 'complete':
            run.status = 'completed';
            run.phase = 'done';
            run.phaseDetail = null;
            run.stopReason = reason ?? 'Completed.';
            break;
          case 'fail':
            run.status = 'failed';
            run.phase = 'done';
            run.phaseDetail = null;
            run.stopReason = reason ?? 'The run failed.';
            break;
        }
        run.updatedAt = this.now();
        this.deps.saveRun(run);
      }
      this.onFinished(this);
    })();
    return this.halting;
  }
}

/** Continuation of a builder that wrote its required files within the exploration budget (§11.3). */
function buildContinuePrompt(stepsLeft: number): string {
  return `Continue exactly where you left off — the required files exist now. Verify them with the commands from your instructions (reward tests, dry run / replay), fix what fails, complete NOTES.md with its \`\`\`signals block and finish with the final report. You have ${stepsLeft} more steps.`;
}

function sleepUnlessAborted(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise<void>((resolve) => {
    if (signal.aborted) return resolve();
    const timer = setTimeout(done, ms);
    timer.unref?.();
    function done() {
      clearTimeout(timer);
      signal.removeEventListener('abort', done);
      resolve();
    }
    signal.addEventListener('abort', done, { once: true });
  });
}

/** Waits for `promise` at most `ms`; true when it settled in time, false when it is still pending. */
function withTimeout(promise: Promise<unknown> | null, ms: number): Promise<boolean> {
  if (!promise) return Promise.resolve(true);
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

/** Smallest evaluation window whose 20 % holdout holds `delay + 5` scored steps (see evaluate.ts splitEvaluationWindow). */
export function requiredEvaluationWindow(delay: number): number {
  // the epsilon keeps 6 / 0.2 from rounding up to 31 (floating point) — the window is whole observations
  return Math.ceil((Math.max(0, Math.floor(delay)) + HOLDOUT_MIN_SCORED) / (1 - TRAIN_FRACTION) - 1e-9) + 1;
}

/**
 * For poll_command / stream_command feeds: the first argument of the command that names an existing file inside the
 * workspace (e.g. `python feed.py` → feed.py) — the file a builder can repair when the feed keeps failing.
 */
export function findWorkspaceScript(command: string, workspace: string): { file: string; rel: string } | null {
  const tokens = command.match(/"[^"]+"|'[^']+'|\S+/g) ?? [];
  for (const raw of tokens) {
    const token = raw.replace(/^["']|["']$/g, '');
    if (!token || token.startsWith('-') || /^[a-z][a-z0-9+.-]*:\/\//i.test(token)) continue;
    if (!/[\\/.]/.test(token)) continue; // bare words (python, npm, run) name programs, not files
    const file = path.resolve(workspace, token);
    if (!isInside(workspace, file)) continue;
    try {
      if (!fs.statSync(file).isFile()) continue;
    } catch {
      continue;
    }
    return { file, rel: path.relative(workspace, file).split(path.sep).join('/') };
  }
  return null;
}

/**
 * On boot: running → paused; unfinished versions → failed. The service resumes autopilot runs afterwards
 * (SPEC-PHASE3.md §13.1.4); runs without autopilot stay paused.
 */
export function recoverLiveRun(run: ReinforceRun, now: number = Date.now()): ReinforceRun {
  if (run.config.kind !== 'live') return run;
  const live = run.live ?? initialLiveRunState();
  run.live = live;
  live.learning = false;
  live.nextLearnAt = null;
  live.metrics.feedStatus = 'idle';
  for (const v of live.versions) {
    if (v.status === 'building' || v.status === 'candidate') {
      v.status = 'failed';
      v.error ??= INTERRUPTED_BY_RESTART;
      requeueInstructionsOfVersion(run, v.version); // the interrupted cycle never applied them — the next one does
    }
  }
  if (
    live.challengerVersion !== null &&
    !live.versions.some((v) => v.version === live.challengerVersion && v.status === 'shadow')
  ) {
    live.challengerVersion = null;
  }
  if (run.status === 'running') {
    run.status = 'paused';
    run.phase = 'paused';
    run.phaseDetail = PAUSED_BY_RESTART_DETAIL;
    run.updatedAt = now;
  }
  return run;
}

export { LiveHarnessError };
