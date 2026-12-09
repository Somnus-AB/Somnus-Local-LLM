import type { CreateReinforceRunRequest, ReinforceRun, UpdateReinforceRunRequest } from '../../shared/protocol';
import type {
  LiveBudgetResetResult,
  LiveFeedTestRequest,
  LiveFeedTestResult,
  LiveRulesRequest,
  LiveStepsPage,
  LiveVersionRequest,
  RewardRule,
} from '../../shared/reinforce';
import { request } from './rest';

/**
 * REST client for LIVE reinforcement runs (SPEC-PHASE3.md §9.1). Live runs are ordinary Reinforce runs with
 * `config.kind = 'live'`: they are created with `POST /api/reinforce` and use the shared lifecycle routes
 * (`/start|pause|resume|stop|force-stop`, see api/reinforceApi.ts); the live-only endpoints live under `/live/*`.
 */

const enc = encodeURIComponent;

/** A test feed may take up to ~20 s on the server; leave room for process start-up and the response. */
const TEST_FEED_TIMEOUT_MS = 45_000;
/** The reset call may take up to 60 s on the server (interpreter start + the environment's answer). */
const RESET_BUDGET_TIMEOUT_MS = 75_000;

/** One generated source file of a live run (reward function, reward tests). */
export interface LiveSourceFile {
  /** Workspace-relative path, e.g. ".localclaude/live/reward.py" */
  path: string;
  content: string;
}

/** Optional server response of `GET /api/reinforce/:id/live/reward-source`. */
export interface LiveRewardSource {
  files: LiveSourceFile[];
}

export const reinforceLiveApi = {
  /** Creates a run; `req.config.kind` must be 'live' with `req.config.live` set. */
  create: (req: CreateReinforceRunRequest) => request<ReinforceRun>('POST', '/api/reinforce', req),

  /**
   * Saves settings of an existing run (LiveWizard with `runId`). `req.config` is merged over the run's config and
   * `req.config.live` over its live config, so partial objects are fine. While running only HOT fields are accepted
   * (409 otherwise).
   */
  update: (id: string, req: UpdateReinforceRunRequest) => request<ReinforceRun>('PATCH', `/api/reinforce/${enc(id)}`, req),

  learnNow: (id: string) => request<ReinforceRun>('POST', `/api/reinforce/${enc(id)}/live/learn-now`),

  promote: (id: string, version: number) =>
    request<ReinforceRun>('POST', `/api/reinforce/${enc(id)}/live/promote`, { version } satisfies LiveVersionRequest),

  rollback: (id: string, version: number) =>
    request<ReinforceRun>('POST', `/api/reinforce/${enc(id)}/live/rollback`, { version } satisfies LiveVersionRequest),

  approveReward: (id: string) => request<ReinforceRun>('POST', `/api/reinforce/${enc(id)}/live/approve-reward`),

  /**
   * Wipes the run's paper account back to `live.budgetCash` (or the environment's default) through the environment
   * interface's reset(). A failed reset is `ok: false` with the reason in `detail` (HTTP 200).
   */
  resetBudget: (id: string) =>
    request<LiveBudgetResetResult>('POST', `/api/reinforce/${enc(id)}/live/reset-budget`, undefined, { timeoutMs: RESET_BUDGET_TIMEOUT_MS }),

  updateRules: (id: string, rewardRules: RewardRule[]) =>
    request<ReinforceRun>('PATCH', `/api/reinforce/${enc(id)}/live/rules`, { rewardRules } satisfies LiveRulesRequest),

  /**
   * §19: approves (applies the proposed base change and logs it) or rejects a pending base proposal. 404 unknown, 409
   * already decided, 400 when a suggestion in words is approved (edit the base in SETTINGS instead).
   */
  decideBaseProposal: (id: string, proposalId: string, decision: 'approve' | 'reject') =>
    request<ReinforceRun>('POST', `/api/reinforce/${enc(id)}/live/base/${enc(proposalId)}`, { decision }),

  /** `offset` counts from the oldest step of the run (0 = first step). */
  steps: (id: string, offset: number, limit: number) =>
    request<LiveStepsPage>(
      'GET',
      `/api/reinforce/${enc(id)}/live/steps?offset=${Math.max(0, Math.floor(offset))}&limit=${Math.max(1, Math.floor(limit))}`,
    ),

  testFeed: (req: LiveFeedTestRequest) =>
    request<LiveFeedTestResult>('POST', '/api/reinforce/live/test-feed', req, { timeoutMs: TEST_FEED_TIMEOUT_MS }),

  /**
   * Generated reward function + tests as stored in the workspace. Optional route: callers must treat 404 as "not
   * available" and fall back to reconstructing the files from the builder transcripts (see liveLogic.ts).
   */
  rewardSource: (id: string) => request<LiveRewardSource>('GET', `/api/reinforce/${enc(id)}/live/reward-source`),
};

export type ReinforceLiveApi = typeof reinforceLiveApi;

/** True when a response body looks like a LIVE ReinforceRun. */
export function isLiveRun(value: unknown): value is ReinforceRun {
  if (!value || typeof value !== 'object') return false;
  const v = value as Partial<ReinforceRun>;
  return (
    typeof v.id === 'string' &&
    !!v.config &&
    typeof v.config === 'object' &&
    v.config.kind === 'live' &&
    Array.isArray(v.iterations)
  );
}
