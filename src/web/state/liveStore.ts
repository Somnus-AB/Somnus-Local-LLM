import { create } from 'zustand';
import type { CreateReinforceRunRequest, ReinforceRun, ServerEvent, UpdateReinforceRunRequest } from '../../shared/protocol';
import type { LiveBudgetResetResult, LiveFeedTestRequest, LiveFeedTestResult, LiveMetrics, LiveStep, RewardRule } from '../../shared/reinforce';
import { isLiveRun, reinforceLiveApi } from '../api/reinforceLiveApi';
import { socket } from '../api/ws';
import {
  extendSeries,
  mergeSteps,
  newerMetrics,
  sameSeries,
  toLiveMetrics,
  toLiveStep,
  toRewardSeries,
  type LiveEditDraft,
  type LiveWizardDraft,
  type RewardPoint,
  type StepFilter,
} from '../components/reinforce/live/liveLogic';
import { errorMessage } from '../lib/format';
import { applyRun, useReinforce } from './reinforceStore';
import { useApp } from './store';

/**
 * LIVE reinforcement store (SPEC-PHASE3.md §9.1). Separate from the Reinforce store (which owns runs and follows
 * `reinforce_updated`): this one follows the batched `reinforce_live_steps` events, keeps the recent steps, the
 * newest metrics and a live-extended reward series per run, pages older steps over REST, runs the live-only actions
 * (learn now, promote, rollback, approve reward, rules) and holds the LiveWizard draft.
 *
 * Run snapshots are read from the Reinforce store (subscription, read-only) so both channels merge in arrival order.
 */

export interface LiveRunData {
  /** Ascending by seq, at most LIVE_STEP_CAP */
  steps: LiveStep[];
  metrics: LiveMetrics | null;
  /** Reward series for the chart: the last run snapshot's series + rewarded steps that arrived since */
  series: RewardPoint[];
  /** The last run snapshot's series (before live extension) */
  seriesBase: RewardPoint[];
  /** Epoch ms when the last step batch arrived */
  lastBatchAt: number | null;
}

export interface LiveHistory {
  /** 0 = the newest page */
  pageIndex: number;
  offset: number;
  limit: number;
  total: number | null;
  /** Ascending by seq */
  steps: LiveStep[];
  loading: boolean;
  error: string | null;
}

export type LiveBusyAction = 'learn-now' | 'promote' | 'rollback' | 'approve-reward' | 'rules' | 'reset-budget' | 'base-proposal';

/** A request to bring the step stream into view (§12.3: "✓ 3 trades since" links to the stream). */
export interface StepFocus {
  /** Filter to apply (null = keep the current one) */
  filter: StepFilter | null;
  /** Expand the step recorded at this time when it is loaded (e.g. the last trade) */
  at: number | null;
  /** Changes with every request so the same focus can be asked for twice */
  nonce: number;
}

export interface LiveState {
  initialized: boolean;
  data: Record<string, LiveRunData>;
  history: Record<string, LiveHistory>;
  busy: Record<string, LiveBusyAction>;
  /** LiveWizard state of a new run (survives navigating away) */
  draft: LiveWizardDraft | null;
  /** What `draft` was seeded from: null = defaults, otherwise the configKey of a LiveWizard `initialConfig` */
  draftSeed: string | null;
  /** LiveWizard edit forms of existing runs (`runId` prop), by run id */
  editDrafts: Record<string, LiveEditDraft>;
  /** runId → pending step-stream focus request (consumed by the StepStream) */
  stepFocus: Record<string, StepFocus>;

  init(): void;
  /** Ask the run's step stream to show itself with a filter and/or a specific step expanded */
  focusSteps(runId: string, focus: { filter?: StepFilter | null; at?: number | null }): void;
  clearStepFocus(runId: string): void;
  ingestSteps(runId: string, steps: readonly unknown[], metrics: unknown): void;
  ingestRun(run: ReinforceRun): void;
  /** Loads a page of older steps (0 = newest page) */
  loadHistory(runId: string, pageIndex: number): Promise<void>;
  closeHistory(runId: string): void;
  learnNow(runId: string): Promise<boolean>;
  promote(runId: string, version: number): Promise<boolean>;
  rollback(runId: string, version: number): Promise<boolean>;
  approveReward(runId: string): Promise<boolean>;
  /** Wipes the paper account (env_client.reset()); toasts the detail. null when the request itself failed or was busy */
  resetBudget(runId: string): Promise<LiveBudgetResetResult | null>;
  updateRules(runId: string, rules: RewardRule[]): Promise<boolean>;
  /** §19: approve (apply + log) or reject a proposed base change; toasts the outcome */
  decideBaseProposal(runId: string, proposalId: string, decision: 'approve' | 'reject'): Promise<boolean>;
  /** Throws on failure (the wizard shows the error inline) */
  testFeed(req: LiveFeedTestRequest): Promise<LiveFeedTestResult>;
  /** Throws on failure (the wizard shows the error inline) */
  createRun(req: CreateReinforceRunRequest): Promise<ReinforceRun>;
  /** PATCH an existing run's settings. Throws on failure (the wizard shows the error inline) */
  saveRun(runId: string, req: UpdateReinforceRunRequest): Promise<ReinforceRun>;
  /** `seed` omitted = keep the current seed (null when the draft is cleared) */
  setDraft(draft: LiveWizardDraft | null, seed?: string | null): void;
  setEditDraft(runId: string, edit: LiveEditDraft | null): void;
  forget(runId: string): void;
}

export const LIVE_HISTORY_PAGE = 50;

const EMPTY_DATA: LiveRunData = Object.freeze({
  steps: [],
  metrics: null,
  series: [],
  seriesBase: [],
  lastBatchAt: null,
}) as LiveRunData;

let unsubscribeEvents: (() => void) | null = null;
let unsubscribeStatus: (() => void) | null = null;
let unsubscribeRuns: (() => void) | null = null;
let lastConnected = false;
const deletedRuns = new Set<string>();
const historyTokens = new Map<string, number>();

function omitKey<T>(record: Record<string, T>, key: string): Record<string, T> {
  if (!(key in record)) return record;
  const next = { ...record };
  delete next[key];
  return next;
}

function toast(level: 'info' | 'success' | 'warning' | 'error', message: string): void {
  useApp.getState().addToast(level, message);
}

export const useLive = create<LiveState>()((set, get) => ({
  initialized: false,
  data: {},
  history: {},
  busy: {},
  draft: null,
  draftSeed: null,
  editDrafts: {},
  stepFocus: {},

  focusSteps(runId, focus) {
    if (typeof runId !== 'string' || !runId) return;
    set((s) => ({
      stepFocus: {
        ...s.stepFocus,
        [runId]: { filter: focus.filter ?? null, at: focus.at ?? null, nonce: (s.stepFocus[runId]?.nonce ?? 0) + 1 },
      },
    }));
  },

  clearStepFocus(runId) {
    set((s) => (runId in s.stepFocus ? { stepFocus: omitKey(s.stepFocus, runId) } : s));
  },

  init() {
    if (get().initialized) return;
    set({ initialized: true });
    unsubscribeEvents = socket.onEvent(handleLiveEvent);
    lastConnected = socket.isConnected();
    unsubscribeStatus = socket.onStatus(handleSocketStatus);
    unsubscribeRuns = useReinforce.subscribe((state, prev) => {
      if (state.runs === prev.runs) return;
      for (const [id, run] of Object.entries(state.runs)) {
        if (prev.runs[id] !== run) get().ingestRun(run);
      }
    });
    for (const run of Object.values(useReinforce.getState().runs)) get().ingestRun(run);
    void useReinforce.getState().init();
  },

  ingestSteps(runId, steps, metrics) {
    if (typeof runId !== 'string' || !runId || deletedRuns.has(runId)) return;
    const batchMetrics = toLiveMetrics(metrics);
    const list = Array.isArray(steps) ? steps : [];
    set((s) => {
      const prev = s.data[runId] ?? EMPTY_DATA;
      const nextSteps = mergeSteps(prev.steps, list);
      const nextMetrics = batchMetrics ? newerMetrics(prev.metrics, batchMetrics) : prev.metrics;
      const hint = batchMetrics && nextMetrics === batchMetrics ? batchMetrics.rollingReward : null;
      const series = nextSteps !== prev.steps ? extendSeries(prev.series, nextSteps, hint) : prev.series;
      if (nextSteps === prev.steps && nextMetrics === prev.metrics && series === prev.series) return s;
      return {
        data: {
          ...s.data,
          [runId]: { ...prev, steps: nextSteps, metrics: nextMetrics, series, lastBatchAt: Date.now() },
        },
      };
    });
  },

  ingestRun(run) {
    if (!isLiveRun(run) || !run.live || deletedRuns.has(run.id)) return;
    const live = run.live;
    set((s) => {
      const prev = s.data[run.id] ?? EMPTY_DATA;
      const steps = mergeSteps(prev.steps, Array.isArray(live.recentSteps) ? live.recentSteps : []);
      const snapshot = toLiveMetrics(live.metrics);
      const metrics = snapshot ? newerMetrics(prev.metrics, snapshot) : prev.metrics;
      const incomingBase = toRewardSeries(live.rewardSeries);
      let seriesBase = prev.seriesBase;
      let series = prev.series;
      if (!sameSeries(prev.seriesBase, incomingBase)) {
        seriesBase = incomingBase;
        series = extendSeries(incomingBase, steps, null);
      } else if (steps !== prev.steps) {
        series = extendSeries(prev.series, steps, null);
      }
      if (steps === prev.steps && metrics === prev.metrics && series === prev.series && seriesBase === prev.seriesBase) {
        return s;
      }
      return { data: { ...s.data, [run.id]: { ...prev, steps, metrics, series, seriesBase } } };
    });
  },

  async loadHistory(runId, pageIndex) {
    const token = (historyTokens.get(runId) ?? 0) + 1;
    historyTokens.set(runId, token);
    const current = get().history[runId];
    const guess = current?.total ?? get().data[runId]?.metrics?.steps ?? null;
    let index = Math.max(0, Math.floor(pageIndex));
    set((s) => ({
      history: {
        ...s.history,
        [runId]: {
          pageIndex: index,
          offset: current?.offset ?? 0,
          limit: current?.limit ?? LIVE_HISTORY_PAGE,
          total: current?.total ?? null,
          steps: current?.steps ?? [],
          loading: true,
          error: null,
        },
      },
    }));
    try {
      let window = pageWindow(guess, index);
      let page = await reinforceLiveApi.steps(runId, window.offset, window.limit);
      const total = typeof page?.total === 'number' && page.total >= 0 ? page.total : 0;
      const lastIndex = Math.max(0, Math.ceil(total / LIVE_HISTORY_PAGE) - 1);
      index = Math.min(index, lastIndex);
      const corrected = pageWindow(total, index);
      if (total > 0 && (corrected.offset !== window.offset || corrected.limit !== window.limit)) {
        window = corrected;
        page = await reinforceLiveApi.steps(runId, window.offset, window.limit);
      } else {
        window = corrected;
      }
      if (historyTokens.get(runId) !== token) return;
      const steps = (Array.isArray(page?.steps) ? page.steps : [])
        .map(toLiveStep)
        .filter((x): x is LiveStep => x !== null)
        .sort((a, b) => a.seq - b.seq);
      set((s) => ({
        history: {
          ...s.history,
          [runId]: {
            pageIndex: index,
            offset: window.offset,
            limit: window.limit,
            total: typeof page?.total === 'number' ? page.total : total,
            steps,
            loading: false,
            error: null,
          },
        },
      }));
    } catch (err) {
      if (historyTokens.get(runId) !== token) return;
      set((s) => {
        const h = s.history[runId];
        if (!h) return s;
        return { history: { ...s.history, [runId]: { ...h, loading: false, error: errorMessage(err) } } };
      });
    }
  },

  closeHistory(runId) {
    historyTokens.set(runId, (historyTokens.get(runId) ?? 0) + 1);
    set((s) => (s.history[runId] ? { history: omitKey(s.history, runId) } : s));
  },

  learnNow(runId) {
    return liveAction(runId, 'learn-now', () => reinforceLiveApi.learnNow(runId), 'start a learning cycle', 'Learning cycle started.');
  },

  promote(runId, version) {
    return liveAction(runId, 'promote', () => reinforceLiveApi.promote(runId, version), `promote V${version}`, `V${version} is the champion now.`);
  },

  rollback(runId, version) {
    return liveAction(runId, 'rollback', () => reinforceLiveApi.rollback(runId, version), `roll back to V${version}`, `Rolled back to V${version}.`);
  },

  approveReward(runId) {
    return liveAction(runId, 'approve-reward', () => reinforceLiveApi.approveReward(runId), 'approve the reward function', 'Reward function approved.');
  },

  async resetBudget(runId) {
    if (get().busy[runId]) return null;
    setBusy(runId, 'reset-budget');
    try {
      const res = await reinforceLiveApi.resetBudget(runId);
      const result: LiveBudgetResetResult = {
        ok: res?.ok === true,
        detail: typeof res?.detail === 'string' && res.detail ? res.detail : res?.ok === true ? 'Paper budget reset.' : 'The paper budget reset failed.',
      };
      toast(result.ok ? 'success' : 'warning', result.detail);
      return result;
    } catch (err) {
      toast('error', `Couldn't reset the paper budget: ${errorMessage(err)}`);
      return null;
    } finally {
      setBusy(runId, null);
    }
  },

  updateRules(runId, rules) {
    return liveAction(runId, 'rules', () => reinforceLiveApi.updateRules(runId, rules), 'save the reward rules', 'Reward rules saved.');
  },

  decideBaseProposal(runId, proposalId, decision) {
    return liveAction(
      runId,
      'base-proposal',
      () => reinforceLiveApi.decideBaseProposal(runId, proposalId, decision),
      decision === 'approve' ? 'approve the base change' : 'reject the base change',
      decision === 'approve' ? 'Base change approved — it applies from now on.' : 'Base change rejected.',
    );
  },

  async testFeed(req) {
    const res = await reinforceLiveApi.testFeed(req);
    if (!res || typeof res !== 'object') throw new Error('Unexpected response from the server.');
    return {
      ok: res.ok === true,
      observations: Array.isArray(res.observations) ? res.observations.slice(0, 3) : [],
      error: typeof res.error === 'string' && res.error ? res.error : null,
      elapsedMs: typeof res.elapsedMs === 'number' && Number.isFinite(res.elapsedMs) ? res.elapsedMs : 0,
    };
  },

  async createRun(req) {
    const run = await reinforceLiveApi.create(req);
    if (!isLiveRun(run)) throw new Error('Unexpected response from the server.');
    applyRun(run);
    get().ingestRun(run);
    return run;
  },

  async saveRun(runId, req) {
    const run = await reinforceLiveApi.update(runId, req);
    if (!isLiveRun(run) || run.id !== runId) throw new Error('Unexpected response from the server.');
    applyRun(run);
    get().ingestRun(run);
    return run;
  },

  setDraft(draft, seed) {
    const s = get();
    const nextSeed = draft === null ? null : seed === undefined ? s.draftSeed : seed;
    if (s.draft !== draft || s.draftSeed !== nextSeed) set({ draft, draftSeed: nextSeed });
  },

  setEditDraft(runId, edit) {
    set((s) => {
      if (edit === null) return runId in s.editDrafts ? { editDrafts: omitKey(s.editDrafts, runId) } : s;
      return s.editDrafts[runId] === edit ? s : { editDrafts: { ...s.editDrafts, [runId]: edit } };
    });
  },

  forget(runId) {
    historyTokens.delete(runId);
    set((s) => {
      if (!(runId in s.data) && !(runId in s.history) && !(runId in s.busy) && !(runId in s.editDrafts) && !(runId in s.stepFocus)) return s;
      return {
        data: omitKey(s.data, runId),
        history: omitKey(s.history, runId),
        busy: omitKey(s.busy, runId),
        editDrafts: omitKey(s.editDrafts, runId),
        stepFocus: omitKey(s.stepFocus, runId),
      };
    });
  },
}));

// ───────────────────────────── selectors (stable references) ─────────────────────────────

export function selectLiveData(runId: string): (s: LiveState) => LiveRunData {
  return (s) => s.data[runId] ?? EMPTY_DATA;
}

// ───────────────────────────── internals ─────────────────────────────

function get(): LiveState {
  return useLive.getState();
}

function set(partial: Partial<LiveState> | ((s: LiveState) => Partial<LiveState> | LiveState)): void {
  useLive.setState(partial);
}

/** Offset/limit of a page counted from the newest step; `total` unknown → the first page from the start. */
function pageWindow(total: number | null, index: number): { offset: number; limit: number } {
  if (total === null) return { offset: 0, limit: LIVE_HISTORY_PAGE };
  const end = Math.max(0, total - index * LIVE_HISTORY_PAGE);
  const offset = Math.max(0, end - LIVE_HISTORY_PAGE);
  return { offset, limit: Math.max(1, end - offset) };
}

function setBusy(runId: string, action: LiveBusyAction | null): void {
  set((s) => {
    if (action === null) return s.busy[runId] ? { busy: omitKey(s.busy, runId) } : s;
    return { busy: { ...s.busy, [runId]: action } };
  });
}

async function liveAction(
  runId: string,
  action: LiveBusyAction,
  call: () => Promise<ReinforceRun>,
  what: string,
  success: string,
): Promise<boolean> {
  if (get().busy[runId]) return false;
  setBusy(runId, action);
  try {
    const run = await call();
    if (isLiveRun(run)) applyRun(run);
    else void useReinforce.getState().loadRun(runId);
    toast('success', success);
    return true;
  } catch (err) {
    toast('error', `Couldn't ${what}: ${errorMessage(err)}`);
    return false;
  } finally {
    setBusy(runId, null);
  }
}

function handleSocketStatus(connected: boolean): void {
  const was = lastConnected;
  lastConnected = connected;
  if (!connected || was) return;
  // Reconnected: step batches may have been missed. Run snapshots are reloaded by the Reinforce store; refresh open
  // history pages here.
  for (const [runId, h] of Object.entries(get().history)) void get().loadHistory(runId, h.pageIndex);
}

export function handleLiveEvent(e: ServerEvent): void {
  switch (e.type) {
    case 'reinforce_live_steps':
      get().ingestSteps(e.runId, e.steps, e.metrics);
      return;
    case 'reinforce_deleted':
      if (typeof e.runId === 'string') {
        deletedRuns.add(e.runId);
        get().forget(e.runId);
      }
      return;
    default:
      return;
  }
}

/** Test helper: resets module state and the store. */
export function resetLiveStoreForTests(): void {
  unsubscribeEvents?.();
  unsubscribeStatus?.();
  unsubscribeRuns?.();
  unsubscribeEvents = null;
  unsubscribeStatus = null;
  unsubscribeRuns = null;
  lastConnected = false;
  deletedRuns.clear();
  historyTokens.clear();
  useLive.setState({ initialized: false, data: {}, history: {}, busy: {}, draft: null, draftSeed: null, editDrafts: {}, stepFocus: {} });
}
