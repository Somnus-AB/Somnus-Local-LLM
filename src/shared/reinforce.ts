/**
 * Reinforce — autonomous build · test · score · learn loop (SPEC-PHASE3.md §4.1) and LIVE reinforcement on streaming
 * data (SPEC-PHASE3.md §9.1). Shared by server and web UI; re-exported from protocol.ts. Types only here (plus helpers
 * added by the Reinforce implementation).
 */

import type { Effort, ImageRef } from './protocol';

export type ReinforcePhase =
  | 'setup'
  | 'baseline'
  | 'planning'
  | 'building'
  | 'evaluating'
  | 'learning'
  | 'paused'
  | 'done'
  // LIVE runs (§9.1)
  | 'live'
  | 'improving'
  | 'shadowing';

export type ReinforceStatus = 'draft' | 'running' | 'paused' | 'completed' | 'stopped' | 'failed';

/** goal = build · test · score · learn a project; live = act on streaming data and learn from + / − rewards */
export type ReinforceKind = 'goal' | 'live';

export interface ReinforceCheck {
  id: string;
  kind: 'command' | 'http' | 'browser' | 'judge';
  label: string;
  /** relative weight (default 1) */
  weight: number;
  /** command: pass when exit code 0 (e.g. "npm test") */
  command?: string;
  /** http/browser; may use {appUrl} */
  url?: string;
  /** http (default 200) */
  expectStatus?: number;
  /** judge/browser: what to score, e.g. "Looks polished and matches the goal" */
  rubric?: string;
}

export interface ReinforceConfig {
  /** undefined → 'goal' */
  kind?: ReinforceKind;
  /** goal runs: the goal; live runs: mirrors live.objective */
  goal: string;
  workspace: string;
  successCriteria: string;
  checks: ReinforceCheck[];
  /** e.g. "npm run dev" — started before http/browser checks */
  appStartCommand: string | null;
  /** e.g. "http://localhost:5173" */
  appUrl: string | null;
  /** e.g. "Local:" */
  appReadyPattern: string | null;
  builderModel: string;
  /** null → builderModel */
  judgeModel: string | null;
  effort: Effort;
  contextWindow: number;
  /** default 8 (goal runs) */
  maxIterations: number;
  /** default null */
  maxMinutes: number | null;
  /** default 90 (goal runs) */
  targetScore: number;
  /** iterations without improvement before stopping (default 3) */
  patience: number;
  /** builder maxAgentTurns per iteration / improvement cycle (default 40) */
  stepsPerIteration: number;
  /** default true → bypass permissions for builder sessions (never enables live side effects — see LiveConfig.actionMode) */
  yolo: boolean;
  /** default true → restore best checkpoint after a regression */
  keepBest: boolean;
  /** LIVE runs only */
  live?: LiveConfig | null;
  /** long-lived programs the run needs (e.g. the environment server) — started before feeds/checks, kept alive while active (§11.2) */
  environment?: EnvironmentProcessSpec[];
  /** §13: never waits for the user, retries failed cycles, self-heals the feed/environment, resumes after restarts (default true when created with yolo) */
  autopilot?: boolean;
  /** Library (RAG) collections connected to the run's builder and operator sessions; missing/empty = none */
  libraryIds?: string[];
}

export interface ReinforceCheckResult {
  checkId: string;
  label: string;
  passed: boolean | null;
  score: number;
  detail: string;
}

export interface ReinforceScore {
  total: number;
  results: ReinforceCheckResult[];
  judgeSummary: string;
  issues: string[];
}

export interface ReinforceIteration {
  /** 0 = baseline */
  index: number;
  startedAt: number;
  endedAt: number | null;
  phase: ReinforcePhase;
  plan: string;
  /** child code session (builder transcript) */
  sessionId: string | null;
  builderReport: string;
  score: ReinforceScore | null;
  /** vs best before this iteration */
  delta: number | null;
  kept: boolean | null;
  commit: string | null;
  learnings: string[];
  screenshots: ImageRef[];
  error: string | null;
  /** SPEC-PHASE3.md §20: the engine's own audit of the builder's work (null / undefined = not audited) */
  audit?: IterationAudit | null;
}

// ───────── §20 builder audit: "is what the builder did correct?" ─────────

/** block = proven wrong / gaming (never kept as a new best); warn = likely wrong; info = worth knowing */
export type AuditSeverity = 'block' | 'warn' | 'info';

export type AuditKind =
  /** a changed file does not parse / compile */
  | 'syntax'
  /** placeholder / unimplemented code was added (TODO, NotImplementedError, "not implemented" …) */
  | 'stub'
  /** a test file was deleted, or the number of tests went down */
  | 'test_removed'
  /** skip / only / xfail markers were added to tests */
  | 'test_skipped'
  /** a modified test file has fewer assertions than before */
  | 'test_weakened'
  /** assertions that can never fail (assert True, expect(true).toBe(true)) */
  | 'test_trivial'
  /** a test file that never imports the project's own code */
  | 'test_orphan'
  /** a script a check runs was made to pass trivially ("echo ok", "|| true", "exit 0") */
  | 'check_weakened'
  /** the builder's report claims something the workspace or the check results contradict */
  | 'claim'
  /** a reviewer finding whose quoted code was found in the file */
  | 'review'
  /** a requirement of the goal without evidence */
  | 'requirement';

export interface AuditFinding {
  kind: AuditKind;
  severity: AuditSeverity;
  /** workspace-relative, forward slashes (null = not about one file) */
  file: string | null;
  /** 1-based line in the file as it is now (null = unknown / whole file) */
  line: number | null;
  /** one plain sentence */
  message: string;
  /** quoted code / command output that shows it (≤ 300 chars) */
  evidence: string | null;
  /** deterministic findings are always true; a reviewer finding only when its quote was found in the file */
  grounded: boolean;
}

export type RequirementState = 'met' | 'partial' | 'unmet' | 'unknown';

export interface RequirementStatus {
  /** stable id, e.g. "r1" */
  id: string;
  text: string;
  status: RequirementState;
  /** where the reviewer saw it (file, test, check), null when there is none */
  evidence: string | null;
}

export interface IterationAudit {
  at: number;
  /** workspace-relative files the audit looked at (changed since the iteration started) */
  files: string[];
  findings: AuditFinding[];
  /** points subtracted from the checks' total (0–40) */
  penalty: number;
  /** a block-level finding exists: the iteration is never kept as a new best, and keepBest reverts it */
  blocking: boolean;
  /** the run's requirements as the reviewer saw them in this iteration */
  requirements: RequirementStatus[];
  /** the reviewer model's pass (null = not run, e.g. no model) */
  reviewer: {
    model: string | null;
    verdict: 'correct' | 'issues' | 'broken' | null;
    summary: string;
    /** reviewer findings dropped because their quote was not found in the file */
    dropped: number;
  } | null;
  /** the checks' total before the penalty (null = not scored) */
  scoreBefore: number | null;
}

/** §20: the testable requirements a GOAL run works out from its goal and success criteria (once per goal). */
export interface RunRequirements {
  /** hash of goal + success criteria they were derived from (a changed goal derives them again) */
  basis: string;
  items: { id: string; text: string }[];
  at: number;
  /** the model that derived them (null = split from the goal text) */
  model: string | null;
}

// ───────── §20 build & run: how to run what was built ─────────

/** What the engine detected about a project folder (language, how to install / build / test / run it). */
export interface ProjectRunPlan {
  /** server = keeps running and answers on a URL; cli = runs and exits; static = open a file in the browser */
  kind: 'server' | 'cli' | 'static' | 'unknown';
  /** e.g. ["node", "vite", "react"] or ["python", "flask"] */
  stack: string[];
  install: string | null;
  build: string | null;
  test: string | null;
  /** the command that runs the project (null = not found) */
  run: string | null;
  /** server: the URL it answers on; static: the file URL */
  url: string | null;
  readyPattern: string | null;
  /** files the plan was derived from, e.g. ["package.json", "README.md"] */
  sources: string[];
  /** one plain line: "Node (Vite + React) · run npm run dev → http://localhost:5173 · tests npm test" */
  summary: string;
}

/** Result of running the project on request (POST /api/reinforce/:id/run-project, operator tool run_project). */
export interface ProjectRunResult {
  ok: boolean;
  /** plain-language outcome */
  detail: string;
  /** server: the URL; null otherwise */
  url: string | null;
  /** cli: the output tail (≤ 4 KB); server: the first log lines */
  output: string | null;
  /** server: the managed process id (environment spec id) */
  processId: string | null;
  plan: ProjectRunPlan;
}

export interface ReinforceRun {
  id: string;
  title: string;
  createdAt: number;
  updatedAt: number;
  config: ReinforceConfig;
  status: ReinforceStatus;
  phase: ReinforcePhase;
  phaseDetail: string | null;
  branch: string | null;
  /** goal runs (live runs keep their history in `live.versions`) */
  iterations: ReinforceIteration[];
  bestIteration: number | null;
  bestScore: number | null;
  learnings: string[];
  stopReason: string | null;
  /** LIVE runs only */
  live?: LiveRunState | null;
  /** Chat-like run thread (§10.1), oldest first, ≤ 1000 entries */
  thread?: import('./reinforceThread').RunThreadEntry[];
  /** user instructions not yet consumed by the engine (goal: next planning; live: next improvement cycle) */
  pendingInstructions?: import('./reinforceThread').PendingInstruction[];
  /** live state of the managed environment processes (§11.2) */
  environment?: EnvironmentProcessState[];
  /** hidden Code session of the run operator agent that answers the run chat with tools (§11.1) */
  operatorSessionId?: string | null;
  /** §13 autopilot bookkeeping */
  autopilotState?: AutopilotState | null;
  /** instructions the engines already consumed (§12.3) */
  appliedInstructions?: import('./reinforceThread').AppliedInstruction[];
  /** live counters per applied instruction (§12.3) */
  instructionImpact?: import('./reinforceThread').InstructionImpact[];
  /** §20: GOAL runs — the testable requirements derived from the goal (null / undefined = not derived yet) */
  requirements?: RunRequirements | null;
  /** §20: how to run the project, as last detected (null / undefined = not detected yet) */
  runPlan?: ProjectRunPlan | null;
}

/** §13 autopilot bookkeeping */
export interface AutopilotState {
  /** consecutive failed attempts per stage, e.g. { setup: 2, "improve:v4": 1 } */
  retries: Record<string, number>;
  /** when the next retry is due (null = none scheduled) */
  nextRetryAt: number | null;
  nextRetryReason: string | null;
  lastSelfHealAt: number | null;
  lastSelfHealText: string | null;
  resumedOnBootAt: number | null;
  /** builder model the engine switched to after repeated model failures (null = configured model) */
  fallbackBuilderModel: string | null;
  /** reward delay declared by the reward module (rewardDelayAuto), null = config value in use */
  declaredRewardDelay: number | null;
}

export interface ReinforceRunSummary {
  id: string;
  title: string;
  status: ReinforceStatus;
  phase: ReinforcePhase;
  workspace: string;
  iterations: number;
  bestScore: number | null;
  updatedAt: number;
  /** undefined → 'goal' */
  kind?: ReinforceKind;
  /** LIVE runs: rolling mean reward of the champion */
  liveReward?: number | null;
  /** LIVE runs: champion policy version */
  championVersion?: number | null;
}

// ───────── LIVE reinforcement (SPEC-PHASE3.md §9.1) ─────────

/** Where observations come from. Every source yields one JSON observation per tick. */
export type LiveFeedSource =
  /** long-running process that prints one JSON observation per line (e.g. "python feed.py") */
  | { kind: 'stream_command'; command: string }
  /** command run every interval; its stdout is one JSON observation */
  | { kind: 'poll_command'; command: string }
  /** URL polled every interval; JSON response, optionally narrowed with a dot path (e.g. "data.price") */
  | {
      kind: 'http';
      url: string;
      method: 'GET' | 'POST';
      headers: Record<string, string>;
      body: string | null;
      jsonPath: string | null;
    }
  /** tail new rows appended to a file */
  | { kind: 'file'; path: string; format: 'jsonl' | 'csv' }
  /** replay recorded data (backtest / fast training); speed = observations per second, 0 = as fast as possible */
  | { kind: 'replay'; path: string; format: 'jsonl' | 'csv'; speed: number }
  /** the builder agent writes the feed adapter (.localclaude/live/feed.*) from this description during setup */
  | { kind: 'agent_built'; description: string };

export interface RewardRule {
  id: string;
  sign: '+' | '-';
  /** plain language, e.g. "the predicted direction was right" / "the action lost money" */
  description: string;
  /** relative importance (default 1) */
  weight: number;
  /** §14.1: how it is measured (which observation field / event, how computed), e.g. "change of account.equity between this step and the next settled one" */
  definition?: string | null;
  /** who wrote it (default 'user') */
  source?: 'user' | 'derived';
}

export interface LiveConfig {
  /** "learn how to do X best" */
  objective: string;
  feed: LiveFeedSource;
  /** seconds between observations (poll interval / expected cadence) */
  intervalSeconds: number;
  rewardRules: RewardRule[];
  /** code = generated reward function (fast, deterministic); judge = an LLM scores every step; hybrid = code + judge for fuzzy rules */
  rewardMode: 'code' | 'judge' | 'hybrid';
  /** steps until an action's outcome is known: the reward for step t is computed when observation t+delay arrives (default 1) */
  rewardDelaySteps: number;
  /** shadow = actions are only logged and scored; live = the policy may cause real side effects (explicit opt-in, default shadow) */
  actionMode: 'shadow' | 'live';
  /** auto = the agent chooses; code = heuristic program; ml = learned model (online / offline RL); llm = an Ollama model decides */
  policyKind: 'auto' | 'code' | 'ml' | 'llm';
  /** model used when the policy calls an LLM */
  policyModel: string | null;
  runtime: 'python' | 'node';
  /** learning cycle trigger — whichever comes first (null = unused) */
  learnEveryObservations: number | null;
  learnEveryMinutes: number | null;
  /**
   * §22.2: review the champion after this many SETTLED bets (trades whose outcome the reward has seen) instead of
   * every N observations — with it set, learnEveryObservations no longer starts cycles and learnEveryMinutes is the
   * longest wait (needs ≥ 1 settled bet). Undefined = 10 for trading runs, off otherwise; null = off.
   */
  learnEveryTrades?: number | null;
  /** §22.2: a market check (judge model: these bets vs the wider market context) every this many settled bets. Undefined = 3 for trading runs; null = off. */
  marketCheckEveryTrades?: number | null;
  /** recent observations used for replay evaluation (default 500) */
  evaluationWindow: number;
  /** required mean-reward improvement to promote a challenger, in percent (default 5) */
  promoteMarginPct: number;
  /** run a promising challenger in shadow next to the champion before promoting (default true) */
  shadowChallenger: boolean;
  /** live observations a shadow challenger must see before a decision (default 50) */
  shadowObservations: number;
  /** stop after this many improvement attempts (null = unlimited) */
  maxPolicyVersions: number | null;
  /** max seconds a policy may take per decision (default 5) */
  decisionTimeoutSeconds: number;
  /** workspace-relative folder with one sub-folder per policy version (default ".localclaude/live/policies", e.g. "rl/models") */
  policyDir?: string | null;
  /** passed to policies as LOCALCLAUDE_SOURCE_TAG; "{version}" is replaced (default "rl-v{version}") */
  sourceTagTemplate?: string | null;
  /** §13.1.6: use the delay declared by the reward module (REWARD_DELAY_STEPS) instead of rewardDelaySteps (default true) */
  rewardDelayAuto?: boolean;
  /**
   * What the policy must always do — plain text (≤ 4000 characters), drafted from the user's description at setup and
   * editable any time (null / undefined = none)
   */
  mission?: string | null;
  /** seconds of one round / episode of the environment, e.g. 300 for a 5-minute market (null / undefined = none) */
  episodeSeconds?: number | null;
  /**
   * how many times the policy may open a position per round (integer ≥ 1; null / undefined = no limit) — the harness
   * blocks orders above ~3× this per round length as a safety net
   */
  maxEntriesPerEpisode?: number | null;
  /**
   * reset the paper budget whenever a new policy version takes over, so every version starts from the same bankroll
   * (default true when undefined)
   */
  resetBudgetOnNewChampion?: boolean;
  /** amount the paper budget is reset to (null / undefined = the environment's default) */
  budgetCash?: number | null;
  /**
   * SPEC-PHASE3.md §19: facts about the environment the run looked up (docs, observations) or the user wrote — the
   * fixed ground every version works from (null / undefined = none yet)
   */
  baseFacts?: BaseFact[] | null;
  /**
   * §19: the base (mission, round length, entries per round, base facts, reward rules) is locked — only the user
   * changes it; the run records what it would change as proposals and keeps working (default true when undefined)
   */
  baseLocked?: boolean;
  /**
   * SPEC-PHASE3.md §21.1: extra data the engine polls and merges into every observation under `context.<id>` (HOT)
   */
  dataSources?: LiveDataSource[] | null;
  /** §21.2: old data the run measures its evidence from (folders / files of past episodes or bets) */
  history?: LiveHistorySource[] | null;
}

// ───────── §21.1 extra data sources ─────────

/** One extra data source: polled by the engine at its own cadence, the latest value merged into every observation. */
export interface LiveDataSource {
  /** slug, e.g. "binance_funding", "fear_greed", "news" — the key under `context` */
  id: string;
  label: string;
  kind: 'http' | 'rss';
  url: string;
  /** poll cadence in seconds (≥ 5) */
  everySeconds: number;
  /** http: dotted path into the JSON response to keep (null = the whole body) */
  jsonPath?: string | null;
  /** http: keep only these keys of the selected value (null = all, capped by the engine) */
  fields?: string[] | null;
  /** rss: newest N items kept as headlines (default 10) */
  maxItems?: number | null;
  /** rss: the judge model rates the headlines (−1 … 1) and writes a one-line summary on every poll */
  sentiment?: boolean;
  /** what it is for — shown in the prompts */
  note?: string | null;
  enabled?: boolean;
}

/** §21.1: the last state of a data source (engine-owned, in LiveRunState.dataSourceStates). */
export interface LiveDataSourceState {
  id: string;
  status: 'idle' | 'ok' | 'error';
  lastAt: number | null;
  error: string | null;
  /** compact preview of the latest value (≤ 300 chars) */
  preview: string | null;
}

// ───────── §21.2 history & evidence ─────────

/** A folder or file of old episodes / bets the run reads through its history adapter. */
export interface LiveHistorySource {
  /** slug used in the evidence, e.g. "july_rounds" */
  id: string;
  /** absolute path, or relative to the project folder */
  path: string;
  /** what it holds, in the user's words — the builder reads it to write the adapter */
  note?: string | null;
}

/** §21.2: the evidence the run measured (engine-owned, in LiveRunState.evidence). */
/** §22.2: one bet of the champion as the reviews see it. */
export interface LiveBet {
  seq: number;
  at: number;
  version: number;
  /** the side / choice the decision named (null when it named none) */
  side: string | null;
  amount: number | null;
  reasoning: string | null;
  /** the checks that passed at entry, in order (names only) */
  checks: string[];
  /** the policy's signals at entry (flat, clipped) */
  signals: Record<string, string | number | boolean | null>;
  /** the wider market at entry (compact text from the observation's `context`) */
  market: string;
  /** the reward of the decision once settled (null until then) */
  reward: number | null;
  settledAt: number | null;
}

/** §22.2: what the judge model saw in the last bets vs the wider market. */
export interface LiveMarketCheck {
  at: number;
  /** settled bets the check looked at (the newest ones) */
  bets: number;
  wins: number;
  /** one line: the market regime now (trend, volatility, sentiment) */
  regime: string;
  /** does the regime affect the bets? */
  effect: 'helps' | 'hurts' | 'none' | 'unclear';
  why: string;
  suggestion: string;
  /** the judge asked for the review to start now instead of at the bet count */
  reviewNow: boolean;
  model: string;
}

export interface LiveEvidence {
  at: number;
  /** episodes and rows the evidence is based on, per source id ("live" = the run's own observations) */
  sources: { id: string; episodes: number; rows: number }[];
  /** short plain-language findings, newest evidence first (≤ 12, each ≤ 300 chars) */
  findings: string[];
  /** workspace-relative paths of the full report and the calibration table */
  reportPath: string;
  calibrationPath: string;
  /** signals ranked by how much they tell about the outcome (name, lift in percentage points) */
  signals: { name: string; lift: number }[];
  /** the adapter check: it produced rows with outcomes from the history and from live observations */
  adapterOk: boolean;
  adapterDetail: string;
  /**
   * §21.8: seconds from an episode's last live observation to the observation that revealed its outcome, over this
   * run's own rounds (null / absent = not measured yet). The reference reward's REWARD_DELAY_STEPS waits that long.
   */
  outcomeLag?: LiveOutcomeLag | null;
}

/** §21.8: the measured outcome lag in seconds — median, 95th percentile, maximum and how many rounds were measured. */
export interface LiveOutcomeLag {
  p50: number;
  p95: number;
  max: number;
  n: number;
}

/** §19: one fact of a run's base — what it says and where it came from. */
export interface BaseFact {
  /** short slug, e.g. "round_length" */
  id: string;
  /** one plain sentence, e.g. "One betting round lasts 300 s (5 minutes)." */
  text: string;
  /** where it came from: "docs/PAPER_DESK_GUIDE.md", "observation: config.roundSec = 300", "you" */
  source: string;
  /** the run found it confirmed in the docs or the data (false = the model's reading, unconfirmed) */
  verified: boolean;
  /** an observation field whose value the fact states (re-checked against live data), e.g. "config.roundSec" */
  evidencePath?: string | null;
  /** the value evidencePath had when the fact was set */
  evidenceValue?: number | string | boolean | null;
}

/** The parts of a LIVE run's config that form its base (§19). */
export type BaseField = 'mission' | 'episodeSeconds' | 'maxEntriesPerEpisode' | 'baseFacts' | 'rewardRules';

/** §19: a change of the base the run would like — recorded, never applied until the user approves it. */
export interface BaseProposal {
  id: string;
  at: number;
  /** who wants it: "reward audit", "data check", "run operator", "builder v4" … */
  by: string;
  field: BaseField;
  /** one line: what would change */
  summary: string;
  /** why — the evidence */
  reason: string;
  /** the new value (null = a suggestion in words only; the user edits the base themselves) */
  proposed: unknown;
  status: 'pending' | 'approved' | 'rejected';
  decidedAt: number | null;
}

/** §19: one applied change of the base (the change log). */
export interface BaseChange {
  at: number;
  field: BaseField;
  /** "you", "you (run chat)", "approved proposal from reward audit", "run (first draft)" … */
  by: string;
  /** one line: what changed */
  summary: string;
}

export type LivePolicyStatus = 'building' | 'candidate' | 'shadow' | 'champion' | 'retired' | 'rejected' | 'failed';

export interface LivePolicyVersion {
  version: number;
  createdAt: number;
  status: LivePolicyStatus;
  /** folder relative to the workspace, e.g. ".localclaude/live/policies/v3" */
  path: string;
  /** builder child session that produced it */
  sessionId: string | null;
  commit: string | null;
  /** e.g. "moving-average heuristic", "gradient boosting on 12 features", "tabular Q-learning" */
  approach: string;
  summary: string;
  /** mean reward per step on the held-out replay window */
  replayReward: number | null;
  /** the champion's replay reward on the same window at evaluation time */
  baselineReplayReward: number | null;
  shadowReward: number | null;
  shadowSteps: number;
  liveReward: number | null;
  liveSteps: number;
  learnings: string[];
  error: string | null;
  /** §12.2: the named signals this version trades on, most important first (null when the builder gave none) */
  signalSummary?: SignalSummaryEntry[] | null;
  /**
   * §21.6: how this version did on the holdout rounds of the history (one scored trade per round, reference-reward
   * semantics); null / undefined when the run has no history replay
   */
  historyReplay?: {
    episodes: number;
    trades: number;
    winPct: number | null;
    returnPerDollar: number | null;
    returnPerEpisode: number | null;
  } | null;
}

/** §12.2 */
export interface SignalSummaryEntry {
  name: string;
  /** one clause, e.g. "entry filter: only when above 3%" */
  role: string;
  weight: number | null;
}

export interface LiveStep {
  seq: number;
  at: number;
  /** compact JSON preview (≤ 2 KB) */
  observation: unknown;
  action: unknown;
  /** null until the reward is known (rewardDelaySteps) */
  reward: number | null;
  breakdown: { ruleId: string; value: number }[];
  policyVersion: number;
  /** counterfactual decision of a shadow challenger on the same observation */
  shadow: { version: number; action: unknown; reward: number | null } | null;
  error: string | null;
  /** §12.1: one plain sentence from the policy on why it decided this (holds included) */
  reasoning?: string | null;
  /** §12.1: the named values it looked at */
  signals?: Record<string, number | string | boolean> | null;
}

export interface LiveMetrics {
  steps: number;
  totalReward: number;
  meanReward: number | null;
  /** mean of the last 100 rewarded steps */
  rollingReward: number | null;
  /** share of rewarded steps with reward > 0 */
  positiveRate: number | null;
  lastObservationAt: number | null;
  feedStatus: 'idle' | 'starting' | 'running' | 'stalled' | 'error';
  feedError: string | null;
}

export interface LiveRunState {
  championVersion: number | null;
  challengerVersion: number | null;
  versions: LivePolicyVersion[];
  metrics: LiveMetrics;
  /** last ≤ 200 steps (full log: <workspace>/.localclaude/live/steps.jsonl) */
  recentSteps: LiveStep[];
  /** downsampled reward history for charts (≤ 2000 points) */
  rewardSeries: { at: number; seq: number; reward: number; rolling: number; version: number }[];
  /** workspace-relative, e.g. ".localclaude/live/reward.py" */
  rewardFunctionPath: string | null;
  /** the user approved the generated reward function (required before acting unless yolo) */
  rewardFunctionApproved: boolean;
  lastLearnAt: number | null;
  nextLearnAt: number | null;
  /** an improvement cycle is in progress */
  learning: boolean;
  /** §14.1: how the rules were derived from the objective + project (null when the user wrote them) */
  derivedRules?: { at: number; explanation: string; sources: string[]; model: string } | null;
  /** §14.1: last reward-alignment check */
  rewardAudit?: { at: number; verdict: 'aligned' | 'degenerate' | 'unknown'; note: string; rebaselined: boolean } | null;
  /** §15: the environment interface built in setup stage 0 (client module + notes) and its live smoke result */
  environmentInterface?: {
    at: number;
    /** workspace-relative, e.g. ".localclaude/live/env_client.py" */
    clientPath: string;
    /** workspace-relative ".localclaude/live/ENVIRONMENT.md" */
    notesPath: string;
    smokeOk: boolean;
    smokeDetail: string;
    /** one paragraph: what the environment provides and how actions are sent */
    summary: string;
  } | null;
  /** the champion version the paper budget was last reset for (set by the engine; null / undefined = never) */
  budgetResetVersion?: number | null;
  /** §19: changes of the base the run would like (newest last, at most 100) */
  baseProposals?: BaseProposal[];
  /** §19: applied changes of the base (newest last, at most 200) */
  baseLog?: BaseChange[];
  /** §21.1: the state of every data source */
  dataSourceStates?: LiveDataSourceState[];
  /** §21.2: the evidence measured from history and the run's own episodes (null / undefined = none yet) */
  evidence?: LiveEvidence | null;
  /** §22.2: the champion's recent bets (newest last, at most 40) */
  bets?: LiveBet[];
  /** §22.2: market checks (newest last, at most 12) */
  marketChecks?: LiveMarketCheck[];
  /** §22.2: settled bets since the last review / market check */
  tradesSinceReview?: number;
  tradesSinceCheck?: number;
}

// ───────── REST bodies (prefix /api/reinforce) ─────────

/** POST /api/reinforce → ReinforceRun */
export interface CreateReinforceRunRequest {
  config: ReinforceConfig;
  title?: string;
  /** start immediately (default false → status 'draft') */
  start?: boolean;
}

/** PATCH /api/reinforce/:id → ReinforceRun. `config` is merged over the current config (only when not running). */
export interface UpdateReinforceRunRequest {
  title?: string;
  config?: Partial<ReinforceConfig>;
}

/** POST /api/reinforce/:id/restore → ReinforceRun (refused while running) */
export interface RestoreReinforceRequest {
  iteration: number;
}

/** POST /api/reinforce/suggest → ReinforceSuggestion */
export interface ReinforceSuggestRequest {
  workspace: string;
  goal: string;
}

export interface ReinforceSuggestion {
  checks: ReinforceCheck[];
  appStartCommand: string | null;
  appUrl: string | null;
  appReadyPattern: string | null;
  successCriteria: string;
}

// LIVE endpoints:
//   POST  /api/reinforce/:id/live/learn-now       → ReinforceRun
//   POST  /api/reinforce/:id/live/promote         LiveVersionRequest → ReinforceRun
//   POST  /api/reinforce/:id/live/rollback        LiveVersionRequest → ReinforceRun
//   POST  /api/reinforce/:id/live/approve-reward  → ReinforceRun
//   POST  /api/reinforce/:id/live/reset-budget    → LiveBudgetResetResult (env_client.reset() of the paper account)
//   PATCH /api/reinforce/:id/live/rules           LiveRulesRequest → ReinforceRun
//   GET   /api/reinforce/:id/live/steps?offset&limit → LiveStepsPage
//   POST  /api/reinforce/live/test-feed           LiveFeedTestRequest → LiveFeedTestResult

export interface LiveVersionRequest {
  version: number;
}

/** Outcome of a paper budget reset (env_client.reset(cash) of the run's environment interface). */
export interface LiveBudgetResetResult {
  ok: boolean;
  /** plain language, e.g. "Paper budget reset to $1000." or why it failed */
  detail: string;
}

/** Weight changes apply to future steps immediately; added/changed rules regenerate the reward function in the next cycle. */
export interface LiveRulesRequest {
  rewardRules: RewardRule[];
}

export interface LiveStepsPage {
  offset: number;
  limit: number;
  total: number;
  steps: LiveStep[];
}

export interface LiveFeedTestRequest {
  feed: LiveFeedSource;
  workspace: string;
}

export interface LiveFeedTestResult {
  ok: boolean;
  /** up to 3 observations read within ~20 s */
  observations: unknown[];
  error: string | null;
  elapsedMs: number;
}

// ───────── Managed environment (SPEC-PHASE3.md §11.2) ─────────

/** A long-lived program the run needs, e.g. a local environment server (`npm start`). */
export interface EnvironmentProcessSpec {
  id: string;
  name: string;
  command: string;
  /** workspace-relative working directory (null = workspace root) */
  cwd: string | null;
  /** ready when this URL answers with HTTP < 500 (e.g. "http://127.0.0.1:8787/api") */
  readyUrl: string | null;
  /** or when this text / regex appears in its output */
  readyPattern: string | null;
  /** default 60 */
  readyTimeoutSeconds: number;
  /** restart automatically when it exits while the run is active (default true) */
  restartOnExit: boolean;
  /** keep it running while the run is paused (default true) */
  keepRunningWhenPaused: boolean;
  /** §14.2: run before (re)starting when code under `cwd` changed, e.g. "npm run build" (null = none) */
  buildCommand?: string | null;
  /** §14.2: the process reloads changed code by itself — never restart it for code changes (default false) */
  hotReload?: boolean;
}

export type EnvironmentProcessStatus = 'stopped' | 'starting' | 'ready' | 'crashed' | 'restarting' | 'failed';

export interface EnvironmentProcessState {
  id: string;
  /** processManager id — its console output is visible like any background process */
  processId: string | null;
  pid: number | null;
  status: EnvironmentProcessStatus;
  restarts: number;
  lastStartedAt: number | null;
  lastExitCode: number | null;
  error: string | null;
  /** it was already running outside the app (readyUrl answered before we started it) */
  external: boolean;
  /** §14.2: files under its code root changed after `lastStartedAt` (codeChangedSince) — it may be running old code */
  codeChanged?: boolean;
  /** §14.2: how many files changed (when counted) */
  changedFiles?: number;
}
