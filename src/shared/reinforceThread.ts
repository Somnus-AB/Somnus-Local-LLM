/**
 * Reinforce run conversation (SPEC-PHASE3.md §10.1). Every Reinforce run is a chat-like thread: the user steers the
 * run with messages, a coordinator model answers (and may propose config changes), and engine events — iterations,
 * scores, policy versions, learnings, phase changes — appear inline. Shared by server and web UI.
 */

import type { LivePolicyStatus, ReinforceConfig, ReinforceKind } from './reinforce';

export type RunThreadEvent =
  | 'created'
  | 'started'
  | 'paused'
  | 'resumed'
  | 'stopped'
  | 'completed'
  | 'failed'
  | 'phase'
  | 'config_changed'
  | 'reward_approved'
  | 'error'
  // §13 autopilot
  | 'auto_resumed'
  | 'retry'
  | 'self_heal'
  // §14
  | 'rules_derived'
  | 'rules_changed'
  | 'rebuilt';

export type RunThreadEntry =
  | {
      id: string;
      at: number;
      kind: 'user';
      text: string;
      /** when the engine picked the instruction up (null = still pending) */
      appliedAt: number | null;
      /** e.g. "Iteration 4" or "Improvement cycle → v3" */
      appliedIn: string | null;
    }
  | {
      id: string;
      at: number;
      kind: 'coordinator';
      text: string;
      /** the user entry this answers */
      replyTo: string | null;
      /** proposed changes to hot config fields */
      configPatch: Partial<ReinforceConfig> | null;
      /** applied automatically, proposed (waiting for the user's OK), dismissed, or no patch */
      patchState: 'applied' | 'proposed' | 'dismissed' | null;
      /** true while the coordinator is still thinking (text may be empty) */
      pending?: boolean;
    }
  | { id: string; at: number; kind: 'event'; event: RunThreadEvent; text: string }
  /** GOAL runs — rendered from run.iterations[index] */
  | { id: string; at: number; kind: 'iteration'; index: number; stage: 'started' | 'finished' }
  /** LIVE runs — rendered from run.live.versions */
  | { id: string; at: number; kind: 'policy'; version: number; status: LivePolicyStatus; text: string }
  | { id: string; at: number; kind: 'learnings'; items: string[] }
  /** one turn of the run operator agent (§11.1); the UI renders the operator session messages of this turn */
  | {
      id: string;
      at: number;
      kind: 'operator_turn';
      sessionId: string;
      /** id of the UserMessage that starts this turn in the operator session */
      userMessageId: string;
      status: 'running' | 'done' | 'error' | 'aborted';
    };

export interface PendingInstruction {
  id: string;
  text: string;
  at: number;
}

/** §12.3: an instruction the engine consumed */
export interface AppliedInstruction {
  id: string;
  text: string;
  appliedAt: number;
  /** e.g. "Iteration 4" or "Improvement cycle → v3" */
  appliedIn: string;
  /** live runs: policy version the instruction first applied to (counters start here); goal runs: null */
  sinceVersion: number | null;
}

/** §12.3: what happened since an instruction was applied */
export interface InstructionImpact {
  instructionId: string;
  stepsSince: number;
  tradesSince: number;
  lastTradeAt: number | null;
}

// ───────── REST (prefix /api/reinforce) ─────────
//   POST /api/reinforce/draft                          DraftRunRequest → ReinforceRun (status 'draft')
//   POST /api/reinforce/:id/messages                   RunMessageRequest → ReinforceRun (coordinator reply follows via reinforce_updated)
//   POST /api/reinforce/:id/messages/:entryId/apply    → ReinforceRun (apply a proposed configPatch)
//   POST /api/reinforce/:id/messages/:entryId/dismiss  → ReinforceRun
//   PATCH /api/reinforce/:id                           while running only HOT fields are accepted (409 lists refused fields)

export interface RunMessageRequest {
  text: string;
}

/** Chat-first run creation: the coordinator turns a description into a full draft config. */
export interface DraftRunRequest {
  text: string;
  workspace?: string | null;
  /** null/undefined → the coordinator decides (data every X seconds → live, otherwise goal) */
  kind?: ReinforceKind | null;
}

/** ReinforceConfig fields that may change while a run is active (applied at the next phase boundary). */
export const HOT_CONFIG_FIELDS = [
  'goal',
  'successCriteria',
  'checks',
  'maxIterations',
  'maxMinutes',
  'targetScore',
  'patience',
  'stepsPerIteration',
  'builderModel',
  'judgeModel',
  'effort',
  'contextWindow',
  'keepBest',
  'yolo',
  'appStartCommand',
  'appUrl',
  'appReadyPattern',
  'environment',
  'autopilot',
  'libraryIds',
] as const;

/** LiveConfig fields that may change while a LIVE run is active (applied at the next tick / cycle). */
export const HOT_LIVE_FIELDS = [
  'objective',
  'rewardRules',
  'intervalSeconds',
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
  'policyModel',
  'decisionTimeoutSeconds',
  'rewardDelayAuto',
  'mission',
  'episodeSeconds',
  'maxEntriesPerEpisode',
  'resetBudgetOnNewChampion',
  'budgetCash',
  // §19
  'baseFacts',
  'baseLocked',
  // §21: extra data sources (polled by the engine) and old data (measured for evidence)
  'dataSources',
  'history',
] as const;
