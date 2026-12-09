import type {
  CreateReinforceRunRequest,
  ReinforceRun,
  ReinforceRunSummary,
  ReinforceSuggestion,
  ReinforceSuggestRequest,
  Session,
  UpdateReinforceRunRequest,
} from '../../shared/protocol';
import type { ProjectRunPlan, ProjectRunResult } from '../../shared/reinforce';
import type { DraftRunRequest, RunMessageRequest } from '../../shared/reinforceThread';
import { DERIVE_AGAIN_MESSAGE } from '../components/reinforce/live/rulesLogic';
import { request } from './rest';

/** REST client for Reinforce runs (SPEC-PHASE3.md §4.1 / §10.1, prefix /api/reinforce). */

const enc = encodeURIComponent;

/** Lifecycle actions exposed as `POST /api/reinforce/:id/<action>`. */
export type ReinforceRunAction = 'start' | 'pause' | 'resume' | 'stop' | 'force-stop';

export const REINFORCE_RUN_ACTIONS: readonly ReinforceRunAction[] = ['start', 'pause', 'resume', 'stop', 'force-stop'];

/**
 * Chat-first creation runs the coordinator (and, for goal runs with a folder, check suggestions) on local models that
 * may still have to load, so it gets a generous timeout.
 */
export const DRAFT_TIMEOUT_MS = 5 * 60_000;
/** A message returns as soon as it is stored; the coordinator answers later via `reinforce_updated`. */
export const MESSAGE_TIMEOUT_MS = 60_000;

export const reinforceApi = {
  list: () => request<ReinforceRunSummary[]>('GET', '/api/reinforce'),
  create: (req: CreateReinforceRunRequest) => request<ReinforceRun>('POST', '/api/reinforce', req),
  get: (id: string) => request<ReinforceRun>('GET', `/api/reinforce/${enc(id)}`),
  /** While running only HOT config fields are accepted (409 otherwise). */
  update: (id: string, req: UpdateReinforceRunRequest) => request<ReinforceRun>('PATCH', `/api/reinforce/${enc(id)}`, req),
  /** Most servers answer with the updated run; callers must tolerate other bodies (see `isReinforceRun`). */
  action: (id: string, action: ReinforceRunAction) =>
    request<ReinforceRun | { ok: true } | null>('POST', `/api/reinforce/${enc(id)}/${action}`),
  restore: (id: string, iteration: number) =>
    request<ReinforceRun | { ok: true } | null>('POST', `/api/reinforce/${enc(id)}/restore`, { iteration }),
  remove: (id: string) => request<{ ok: true } | null>('DELETE', `/api/reinforce/${enc(id)}`),
  suggest: (req: ReinforceSuggestRequest) => request<ReinforceSuggestion>('POST', '/api/reinforce/suggest', req),
  /** Child (builder) sessions are hidden from the session list but load normally by id. */
  getSession: (id: string) => request<Session>('GET', `/api/sessions/${enc(id)}?includeChildren=1`),

  // ───────── run chat (§10.1) ─────────

  /** Describe a run in plain language → a `draft` run whose thread explains the proposed setup. */
  draft: (req: DraftRunRequest) =>
    request<ReinforceRun>('POST', '/api/reinforce/draft', req, { timeoutMs: DRAFT_TIMEOUT_MS }),
  /** Works in every status; the coordinator reply follows via `reinforce_updated`. */
  sendMessage: (id: string, text: string) =>
    request<ReinforceRun>('POST', `/api/reinforce/${enc(id)}/messages`, { text } satisfies RunMessageRequest, {
      timeoutMs: MESSAGE_TIMEOUT_MS,
    }),
  /** Apply a configPatch the coordinator proposed. */
  applyPatch: (id: string, entryId: string) =>
    request<ReinforceRun>('POST', `/api/reinforce/${enc(id)}/messages/${enc(entryId)}/apply`),
  dismissPatch: (id: string, entryId: string) =>
    request<ReinforceRun>('POST', `/api/reinforce/${enc(id)}/messages/${enc(entryId)}/dismiss`),

  // ───────── run operator & managed environment (§11) ─────────

  /** Aborts the current operator turn only (never stops the run). */
  stopOperator: (id: string) => request<ReinforceRun>('POST', `/api/reinforce/${enc(id)}/operator/stop`),
  /**
   * §14.1: re-derive the reward rules from the objective and the project. There is no dedicated endpoint: the
   * request goes through the run chat, where the operator / coordinator re-runs the derivation and posts the result
   * (`rules_derived` event + coordinator entry). Callers that want the message in the thread's outbox use the store's
   * `sendMessage` with `DERIVE_AGAIN_MESSAGE` instead.
   */
  deriveRules: (id: string) =>
    request<ReinforceRun>('POST', `/api/reinforce/${enc(id)}/messages`, { text: DERIVE_AGAIN_MESSAGE } satisfies RunMessageRequest, {
      timeoutMs: MESSAGE_TIMEOUT_MS,
    }),
  /**
   * START / STOP / RESTART one managed environment process (by spec id) or all of them; REBUILD (§14.2) runs the
   * process's build command (when set) and restarts it only where its code changed.
   */
  environmentAction: (id: string, action: EnvironmentAction, processId?: string | null) =>
    request<ReinforceRun>(
      'POST',
      `/api/reinforce/${enc(id)}/environment/${action}`,
      processId ? { processId } : {},
      { timeoutMs: ENVIRONMENT_TIMEOUT_MS },
    ),
  /** Last `tail` console lines of a managed environment process (by spec id). */
  environmentLogs: (id: string, processId: string, tail = ENVIRONMENT_LOG_TAIL) =>
    request<EnvironmentLogs>(
      'GET',
      `/api/reinforce/${enc(id)}/environment/logs?processId=${enc(processId)}&tail=${Math.max(1, Math.floor(tail))}`,
      undefined,
      { timeoutMs: 15_000 },
    ),

  // ───────── build & run (§20) ─────────

  /** Detects (again) how to run the run's project; the server also stores it as `run.runPlan`. */
  getRunPlan: (id: string) => request<ProjectRunPlan>('GET', `/api/reinforce/${enc(id)}/run-plan`, undefined, { timeoutMs: 30_000 }),
  /**
   * RUN ▶: runs the project — a server in the background (environment process "App"), a program once (exit code +
   * output), a static page's file URL. 409 while a GOAL run builds / evaluates.
   */
  runProject: (id: string, req: RunProjectRequest = {}) =>
    request<ProjectRunResult>('POST', `/api/reinforce/${enc(id)}/run-project`, req, { timeoutMs: RUN_PROJECT_TIMEOUT_MS }),
  /** NEW FOLDER: a new empty folder `<home>/Somnus Projects/<slug>` named after `name` or the goal → its path. */
  newFolder: (req: NewFolderRequest) => request<{ path: string }>('POST', '/api/reinforce/new-folder', req, { timeoutMs: 30_000 }),
};

/** Body of `POST /api/reinforce/:id/run-project`. */
export interface RunProjectRequest {
  /** auto (default) = background for a server, once for a program that exits */
  mode?: 'auto' | 'background' | 'once';
  /** run this instead of the detected command */
  command?: string;
}

/** Body of `POST /api/reinforce/new-folder`. */
export interface NewFolderRequest {
  name?: string;
  goal?: string;
}

/** Installing missing dependencies first (≤ 10 min) + waiting for the app (≤ 90 s) or a program (≤ 120 s). */
export const RUN_PROJECT_TIMEOUT_MS = 14 * 60_000;

/** Managed environment actions exposed as `POST /api/reinforce/:id/environment/<action>` (body `{ processId? }`). */
export type EnvironmentAction = 'start' | 'stop' | 'restart' | 'rebuild';

export interface EnvironmentLogs {
  output: string;
}

/** Starting waits for the ready URL / pattern (default timeout 60 s), so allow a little more. */
export const ENVIRONMENT_TIMEOUT_MS = 3 * 60_000;
/** Console lines requested by the CONSOLES output view. */
export const ENVIRONMENT_LOG_TAIL = 400;

export type ReinforceApi = typeof reinforceApi;

/**
 * True when a response body looks like a full ReinforceRun: id + config, and either the iterations array (goal runs)
 * or LIVE state (LIVE runs keep their history in `live.versions`).
 */
export function isReinforceRun(value: unknown): value is ReinforceRun {
  if (!value || typeof value !== 'object') return false;
  const v = value as Partial<ReinforceRun>;
  if (typeof v.id !== 'string' || !v.config || typeof v.config !== 'object') return false;
  if (Array.isArray(v.iterations)) return true;
  return v.config.kind === 'live' && !!v.live && typeof v.live === 'object';
}
