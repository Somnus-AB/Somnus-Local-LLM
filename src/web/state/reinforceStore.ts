import { create } from 'zustand';
import type {
  CreateReinforceRunRequest,
  PermissionDecision,
  PermissionRequest,
  QuestionRequest,
  ReinforceConfig,
  ReinforceRun,
  ReinforceRunSummary,
  ReinforceSuggestion,
  ReinforceSuggestRequest,
  ServerEvent,
  Session,
  UpdateReinforceRunRequest,
} from '../../shared/protocol';
import type { LiveConfig, ProjectRunPlan, ProjectRunResult, ReinforceKind } from '../../shared/reinforce';
import { api } from '../api/rest';
import {
  isReinforceRun,
  reinforceApi,
  type EnvironmentAction,
  type NewFolderRequest,
  type ReinforceRunAction,
  type RunProjectRequest,
} from '../api/reinforceApi';
import type { ProjectRunState } from '../components/reinforce/chat/runProjectLogic';
import { autopilotPatch } from '../components/reinforce/chat/autopilotLogic';
import { activeOperatorTurn } from '../components/reinforce/chat/operatorLogic';
import { DERIVE_AGAIN_MESSAGE } from '../components/reinforce/live/rulesLogic';
import { socket } from '../api/ws';
import {
  applyEdits,
  buildConfigPatch,
  diffEdits,
  draftIssues,
  editIssues,
  editedKeys,
  fieldLabel,
  normalizeEditedConfig,
  refusedKeys,
  type ConfigEdits,
  type DraftKindChoice,
  type OutboxMessage,
} from '../components/reinforce/chat/threadLogic';
import {
  applySessionEvent,
  isActiveStatus,
  normalizeRun,
  patchConfig,
  sessionEventTarget,
  sortRunSummaries,
  toRunSummary,
  upsertRunSummary,
} from '../components/reinforce/reinforceLogic';
import { errorMessage, samePath } from '../lib/format';
import { randomId } from '../lib/ids';
import { openReinforceRun, useApp, useSectionRoute } from './store';

/**
 * Reinforce feature store (SPEC-PHASE3.md §3 / §4.3 / §9.1 / §10.1). Separate from the main app store: loads runs over
 * REST, follows `reinforce_updated` / `reinforce_deleted` / `reinforce_live_steps` events for goal and LIVE runs, keeps
 * read-only transcripts of the builder (child) sessions the Reinforce view is showing, and owns the run chat state:
 * the chat-first home composer, optimistic messages, proposed-patch actions, unsaved SETTINGS edits and the side panel.
 *
 * Routing: the selected run is owned by the main store's section route (`useSectionRoute.reinforceRunId`, hash
 * `#/reinforce[/runId]`); `selectedRunId` mirrors it and `selectRun` navigates through `openReinforceRun`.
 */

export interface NewRunDraft {
  title: string;
  config: ReinforceConfig;
  /** Set while editing a draft run (PATCH instead of POST) */
  editingRunId: string | null;
}

export interface RunRequest {
  action: 'pause' | 'stop';
  at: number;
}

/**
 * What the section shows when no run is selected: the chat-first home, the advanced setup (kind chooser), the GOAL
 * form or the LIVE wizard.
 */
export type ReinforceHomeView = 'home' | 'advanced' | ReinforceKind;

/** Tabs of the run page's right side panel. */
export type RunPanelTab = 'settings' | 'dashboard' | 'consoles' | 'learnings';

export interface RunPanelState {
  open: boolean;
  tab: RunPanelTab;
}

/** The chat-first home composer ("Describe what it should build or learn…"). */
export interface HomeDraft {
  text: string;
  workspace: string;
  kind: DraftKindChoice;
  /** §13.2: drafts start with autopilot + YOLO on; off → the draft run is patched right after creation */
  autopilot: boolean;
}

/** LIVE wizard prefill: a draft LIVE run to edit (PATCH) or a configuration to start a new run from. */
export interface LiveWizardTarget {
  runId: string | null;
  config: ReinforceConfig;
  title: string;
}

export interface ReinforceState {
  initialized: boolean;
  /** The first list request finished (successfully or not) */
  listLoaded: boolean;
  listError: string | null;
  /** updatedAt desc */
  summaries: ReinforceRunSummary[];
  /** Fully loaded runs (REST or events) */
  runs: Record<string, ReinforceRun>;
  /** Load errors per run id */
  runErrors: Record<string, string>;
  /** Mirrors the section route; null → section home */
  selectedRunId: string | null;
  homeView: ReinforceHomeView;
  /** Incremented whenever NEW RUN is requested, so the home can move focus to its composer */
  newRunRequest: number;
  /** runId → REST action in flight */
  busy: Record<string, ReinforceRunAction | 'restore' | 'delete' | 'update'>;
  /** runId → pause/stop was requested and the run is still running */
  requests: Record<string, RunRequest>;
  /** Builder session transcripts by session id */
  transcripts: Record<string, Session>;
  transcriptErrors: Record<string, string>;
  /** GOAL form state (survives navigating away) */
  draft: NewRunDraft | null;

  // ───────── run chat (§10.1) ─────────
  homeDraft: HomeDraft;
  /** POST /draft in flight */
  drafting: boolean;
  draftError: string | null;
  /** Right side panel of the run page (remembered across runs and restarts) */
  panel: RunPanelState;
  /** runId → messages not yet confirmed by the server */
  outbox: Record<string, OutboxMessage[]>;
  /** coordinator entry id → apply/dismiss in flight */
  patchBusy: Record<string, 'apply' | 'dismiss'>;
  /** runId → unsaved SETTINGS changes */
  edits: Record<string, ConfigEdits>;
  /** runId → why SAVE / START was refused */
  saveErrors: Record<string, string>;
  /** Prefill of the LIVE wizard page (null → a fresh wizard) */
  liveWizard: LiveWizardTarget | null;

  // ───────── operator & managed environment (§11) ─────────
  /** runId → STOP of the current operator turn requested and the turn is still running */
  operatorStopping: Record<string, true>;
  /** `${runId}:${processId}` (processId '' = all processes) → environment action in flight */
  envBusy: Record<string, EnvironmentAction>;
  /** §20 RUN ▶: the run-project call of each run (busy / last result / error) */
  projectRuns: Record<string, ProjectRunState>;
  /** §20: run plans loaded with GET run-plan (newer than `run.runPlan` until the next run update) */
  runPlans: Record<string, ProjectRunPlan>;

  init(): Promise<void>;
  refresh(): Promise<void>;
  selectRun(id: string | null, opts?: { replace?: boolean }): void;
  /** Section home (chat-first composer) */
  showHome(): void;
  /** ADVANCED SETUP: the GOAL / LIVE kind chooser */
  showAdvanced(): void;
  /** NEW RUN: the chat-first home, or directly the GOAL form / LIVE wizard */
  startNewRun(kind?: ReinforceKind): void;
  /** Show the GOAL form, optionally prefilled (run again / edit a draft run) */
  newRun(prefill?: { config: ReinforceConfig; title?: string; editingRunId?: string | null }): void;
  /** Show the LIVE wizard prefilled (edit a draft LIVE run, or duplicate a LIVE run's configuration) */
  openLiveWizard(target: LiveWizardTarget): void;
  setDraft(draft: NewRunDraft | null): void;
  /** A run was created (home composer, GOAL form or LIVE wizard): store it, reset the home and open its chat */
  onRunCreated(run: ReinforceRun, opts?: { openSettings?: boolean }): void;
  loadRun(id: string): Promise<ReinforceRun | null>;
  createRun(req: CreateReinforceRunRequest): Promise<ReinforceRun | null>;
  updateRun(id: string, req: UpdateReinforceRunRequest): Promise<ReinforceRun | null>;
  runAction(id: string, action: ReinforceRunAction): Promise<boolean>;
  restore(id: string, iteration: number): Promise<boolean>;
  deleteRun(id: string): Promise<boolean>;
  /** Throws on failure (the form shows the error inline) */
  suggest(req: ReinforceSuggestRequest): Promise<ReinforceSuggestion>;
  /** Keep a transcript loaded and live while mounted; returns the release function */
  retainTranscript(sessionId: string): () => void;
  reloadTranscript(sessionId: string): Promise<void>;
  respondPermission(request: PermissionRequest, decision: PermissionDecision, feedback?: string): void;
  respondQuestion(request: QuestionRequest, answer: string): void;

  setHomeDraft(patch: Partial<HomeDraft>): void;
  /** POST /draft with the home composer → opens the new draft run with SETTINGS open */
  createDraft(): Promise<ReinforceRun | null>;
  setPanel(patch: Partial<RunPanelState>): void;
  togglePanel(): void;
  openPanel(tab: RunPanelTab): void;
  /** Sends a chat message (optimistic); false when it failed (it stays in the outbox with RETRY) */
  sendMessage(runId: string, text: string): Promise<boolean>;
  retryMessage(runId: string, messageId: string): Promise<boolean>;
  discardMessage(runId: string, messageId: string): void;
  /** APPLY / DISMISS a configPatch the coordinator proposed */
  resolvePatch(runId: string, entryId: string, action: 'apply' | 'dismiss'): Promise<boolean>;
  editConfig(runId: string, patch: Partial<ReinforceConfig>): void;
  editLive(runId: string, patch: Partial<LiveConfig>): void;
  discardEdits(runId: string): void;
  /** PATCH the unsaved SETTINGS changes (only fields the run's status allows) */
  saveEdits(runId: string): Promise<boolean>;
  /** START a draft run: saves pending edits, checks the draft is complete (else opens SETTINGS), then starts */
  startDraft(runId: string): Promise<boolean>;
  /** STOP on the composer: aborts the operator's current turn (never the run itself) */
  stopOperator(runId: string): Promise<boolean>;
  /** START / STOP / RESTART / REBUILD a managed environment process (null = all) */
  environmentAction(runId: string, action: EnvironmentAction, processId?: string | null): Promise<boolean>;
  /** DERIVE AGAIN (§14.1): asks the run, through its chat, to work the reward rules out again from the objective and the project */
  deriveRules(runId: string): Promise<boolean>;
  /** §20: detect how to run the run's project (GET run-plan) */
  loadRunPlan(runId: string): Promise<ProjectRunPlan | null>;
  /** §20 RUN ▶: run the project (result in `projectRuns[runId]`; one call per run at a time) */
  runProject(runId: string, req?: RunProjectRequest): Promise<ProjectRunResult | null>;
  /** forget the shown run-project result */
  clearProjectRun(runId: string): void;
  /** §20 NEW FOLDER: creates `<home>/Somnus Projects/<slug>` → its path (null on failure, with a toast) */
  newFolder(req: NewFolderRequest): Promise<string | null>;
}

/** Key of `envBusy`. */
export function envBusyKey(runId: string, processId?: string | null): string {
  return `${runId}:${processId ?? ''}`;
}

/** Unretained transcripts kept in memory for quick switching */
export const TRANSCRIPT_CACHE = 3;

/** Window event of the sidebar NEW RUN button / Ctrl+N (Sidebar.tsx `NEW_ITEM_EVENT`, detail `{ section }`). */
export const REINFORCE_NEW_ITEM_EVENT = 'lc:new-item';

/** localStorage key of the run page's side panel state */
export const PANEL_STORAGE_KEY = 'lc.reinforce.panel';

const MAX_RECENT_WORKSPACES = 10;
const PANEL_TABS: readonly RunPanelTab[] = ['settings', 'dashboard', 'consoles', 'learnings'];
const DEFAULT_PANEL: RunPanelState = { open: false, tab: 'dashboard' };
const EMPTY_HOME_DRAFT: HomeDraft = { text: '', workspace: '', kind: 'auto', autopilot: true };

const hasWindow = typeof window !== 'undefined';

// ───────────────────────────── module state ─────────────────────────────

let initPromise: Promise<void> | null = null;
let lastConnected = false;
const deletedRuns = new Set<string>();
const eventBuffers = new Map<string, ServerEvent[]>();
const loadingTranscripts = new Map<string, Promise<void>>();
const retainCounts = new Map<string, number>();
/** Least recently used first */
let transcriptOrder: string[] = [];

function omitKey<T>(record: Record<string, T>, key: string): Record<string, T> {
  if (!(key in record)) return record;
  const next = { ...record };
  delete next[key];
  return next;
}

function httpStatus(err: unknown): number | null {
  const status = (err as { status?: unknown } | null)?.status;
  return typeof status === 'number' ? status : null;
}

function toast(level: 'info' | 'success' | 'warning' | 'error', message: string): void {
  useApp.getState().addToast(level, message);
}

const ACTION_VERBS: Record<ReinforceRunAction, string> = {
  start: 'start',
  pause: 'pause',
  resume: 'resume',
  stop: 'stop',
  'force-stop': 'force stop',
};

function loadPanel(): RunPanelState {
  if (!hasWindow) return DEFAULT_PANEL;
  try {
    const raw = window.localStorage.getItem(PANEL_STORAGE_KEY);
    if (!raw) return DEFAULT_PANEL;
    const parsed = JSON.parse(raw) as Partial<RunPanelState> | null;
    return {
      open: typeof parsed?.open === 'boolean' ? parsed.open : DEFAULT_PANEL.open,
      tab: PANEL_TABS.includes(parsed?.tab as RunPanelTab) ? (parsed!.tab as RunPanelTab) : DEFAULT_PANEL.tab,
    };
  } catch {
    return DEFAULT_PANEL;
  }
}

function savePanel(panel: RunPanelState): void {
  if (!hasWindow) return;
  try {
    window.localStorage.setItem(PANEL_STORAGE_KEY, JSON.stringify(panel));
  } catch {
    // Storage full or disabled: the panel state just isn't remembered.
  }
}

/** Moves a folder to the front of the recent workspaces in the global settings. */
export function rememberWorkspace(path: string): void {
  const app = useApp.getState();
  const settings = app.settings;
  if (!settings) return;
  const current = settings.recentWorkspaces ?? [];
  const next = [path, ...current.filter((p) => !samePath(p, path))].slice(0, MAX_RECENT_WORKSPACES);
  if (next.length === current.length && next.every((p, i) => p === current[i])) return;
  void app.updateSettings({ recentWorkspaces: next });
}

// ───────────────────────────── store ─────────────────────────────

export const useReinforce = create<ReinforceState>()((set, get) => ({
  initialized: false,
  listLoaded: false,
  listError: null,
  summaries: [],
  runs: {},
  runErrors: {},
  selectedRunId: useSectionRoute.getState().reinforceRunId,
  homeView: 'home',
  newRunRequest: 0,
  busy: {},
  requests: {},
  transcripts: {},
  transcriptErrors: {},
  draft: null,

  homeDraft: EMPTY_HOME_DRAFT,
  drafting: false,
  draftError: null,
  panel: loadPanel(),
  outbox: {},
  patchBusy: {},
  edits: {},
  saveErrors: {},
  liveWizard: null,
  operatorStopping: {},
  envBusy: {},
  projectRuns: {},
  runPlans: {},

  init() {
    if (initPromise) return initPromise;
    initPromise = (async () => {
      socket.onEvent(handleReinforceEvent);
      socket.onStatus(handleSocketStatus);
      lastConnected = socket.isConnected();
      syncSelectionFromRoute();
      set({ initialized: true });
      const selected = get().selectedRunId;
      if (selected && !get().runs[selected]) void get().loadRun(selected);
      await get().refresh();
    })();
    return initPromise;
  },

  async refresh() {
    const startedAt = Date.now();
    try {
      const list = await reinforceApi.list();
      set((s) => {
        const byId = new Map<string, ReinforceRunSummary>();
        for (const item of Array.isArray(list) ? list : []) {
          if (!item || typeof item.id !== 'string' || deletedRuns.has(item.id)) continue;
          const local = s.runs[item.id];
          byId.set(item.id, local && local.updatedAt > item.updatedAt ? toRunSummary(local) : item);
        }
        // Runs created or updated locally while the list request was in flight.
        for (const run of Object.values(s.runs)) {
          if (!byId.has(run.id) && run.updatedAt >= startedAt && !deletedRuns.has(run.id)) byId.set(run.id, toRunSummary(run));
        }
        return { summaries: sortRunSummaries([...byId.values()]), listLoaded: true, listError: null };
      });
    } catch (err) {
      set({ listLoaded: true, listError: errorMessage(err) });
    }
  },

  selectRun(id, opts) {
    // The route subscription below mirrors the change into `selectedRunId` and loads the run.
    openReinforceRun(id, { replace: opts?.replace === true });
    syncSelectionFromRoute();
  },

  showHome() {
    set((s) => (s.homeView === 'home' && !s.liveWizard ? s : { homeView: 'home', liveWizard: null }));
    get().selectRun(null);
  },

  showAdvanced() {
    set({ homeView: 'advanced', liveWizard: null });
    get().selectRun(null);
  },

  startNewRun(kind) {
    const homeView: ReinforceHomeView = kind ?? 'home';
    set((s) => ({
      homeView,
      newRunRequest: s.newRunRequest + 1,
      liveWizard: null,
      // A fresh GOAL form must not keep editing a draft run.
      draft: homeView === 'goal' && s.draft?.editingRunId ? null : s.draft,
    }));
    get().selectRun(null);
  },

  newRun(prefill) {
    if (prefill) {
      set({
        homeView: 'goal',
        liveWizard: null,
        draft: { title: prefill.title ?? '', config: prefill.config, editingRunId: prefill.editingRunId ?? null },
      });
    } else {
      set((s) => ({ homeView: 'goal', liveWizard: null, draft: s.draft?.editingRunId ? null : s.draft }));
    }
    get().selectRun(null);
  },

  openLiveWizard(target) {
    set({ homeView: 'live', liveWizard: target });
    get().selectRun(null);
  },

  setDraft(draft) {
    if (get().draft !== draft) set({ draft });
  },

  onRunCreated(run, opts) {
    if (!isReinforceRun(run)) return;
    applyRun(run);
    set({ homeView: 'home', liveWizard: null });
    if (opts?.openSettings) get().setPanel({ open: true, tab: 'settings' });
    get().selectRun(run.id);
  },

  async loadRun(id) {
    if (deletedRuns.has(id)) return null;
    try {
      const run = await reinforceApi.get(id);
      if (!isReinforceRun(run)) throw new Error('Unexpected response from the server.');
      applyRun(run);
      return get().runs[id] ?? normalizeRun(run);
    } catch (err) {
      const message = httpStatus(err) === 404 ? 'This run no longer exists.' : errorMessage(err);
      set((s) => ({
        runErrors: { ...s.runErrors, [id]: message },
        summaries: httpStatus(err) === 404 ? s.summaries.filter((x) => x.id !== id) : s.summaries,
      }));
      return null;
    }
  },

  async createRun(req) {
    try {
      const run = await reinforceApi.create(req);
      if (!isReinforceRun(run)) throw new Error('Unexpected response from the server.');
      applyRun(run);
      return get().runs[run.id] ?? normalizeRun(run);
    } catch (err) {
      toast('error', `Couldn't create the run: ${errorMessage(err)}`);
      return null;
    }
  },

  async updateRun(id, req) {
    if (get().busy[id]) return null;
    setBusy(id, 'update');
    try {
      const run = await reinforceApi.update(id, req);
      if (!isReinforceRun(run)) throw new Error('Unexpected response from the server.');
      applyRun(run);
      return get().runs[run.id] ?? normalizeRun(run);
    } catch (err) {
      toast('error', `Couldn't update the run: ${errorMessage(err)}`);
      return null;
    } finally {
      setBusy(id, null);
    }
  },

  async runAction(id, action) {
    if (get().busy[id]) return false;
    setBusy(id, action);
    if (action === 'pause' || action === 'stop') {
      set((s) => ({ requests: { ...s.requests, [id]: { action, at: Date.now() } } }));
    } else if (get().requests[id]) {
      set((s) => ({ requests: omitKey(s.requests, id) }));
    }
    try {
      const res = await reinforceApi.action(id, action);
      if (isReinforceRun(res)) applyRun(res);
      else void get().loadRun(id);
      return true;
    } catch (err) {
      if ((action === 'pause' || action === 'stop') && get().requests[id]?.action === action) {
        set((s) => ({ requests: omitKey(s.requests, id) }));
      }
      if (httpStatus(err) === 404) removeRunLocal(id);
      toast('error', `Couldn't ${ACTION_VERBS[action]} the run: ${errorMessage(err)}`);
      return false;
    } finally {
      setBusy(id, null);
    }
  },

  async restore(id, iteration) {
    if (get().busy[id]) return false;
    setBusy(id, 'restore');
    try {
      const res = await reinforceApi.restore(id, iteration);
      if (isReinforceRun(res)) applyRun(res);
      else void get().loadRun(id);
      toast('success', iteration === 0 ? 'Restored the baseline version.' : `Restored the version from iteration #${iteration}.`);
      return true;
    } catch (err) {
      toast('error', `Couldn't restore that version: ${errorMessage(err)}`);
      return false;
    } finally {
      setBusy(id, null);
    }
  },

  async deleteRun(id) {
    if (get().busy[id]) return false;
    setBusy(id, 'delete');
    try {
      await reinforceApi.remove(id);
      removeRunLocal(id);
      return true;
    } catch (err) {
      if (httpStatus(err) === 404) {
        removeRunLocal(id);
        return true;
      }
      toast('error', `Couldn't delete the run: ${errorMessage(err)}`);
      return false;
    } finally {
      setBusy(id, null);
    }
  },

  suggest(req) {
    return reinforceApi.suggest(req);
  },

  retainTranscript(sessionId) {
    retainCounts.set(sessionId, (retainCounts.get(sessionId) ?? 0) + 1);
    touchTranscript(sessionId);
    socket.send({ type: 'subscribe', sessionId });
    if (!get().transcripts[sessionId] && !loadingTranscripts.has(sessionId)) void get().reloadTranscript(sessionId);
    let released = false;
    return () => {
      if (released) return;
      released = true;
      const n = (retainCounts.get(sessionId) ?? 1) - 1;
      if (n <= 0) retainCounts.delete(sessionId);
      else retainCounts.set(sessionId, n);
      evictTranscripts();
    };
  },

  reloadTranscript(sessionId) {
    const existing = loadingTranscripts.get(sessionId);
    if (existing) return existing;
    eventBuffers.set(sessionId, []);
    if (get().transcriptErrors[sessionId]) set((s) => ({ transcriptErrors: omitKey(s.transcriptErrors, sessionId) }));
    const promise = reinforceApi
      .getSession(sessionId)
      .then((session) => {
        const buffered = eventBuffers.get(sessionId) ?? [];
        eventBuffers.delete(sessionId);
        if (!session || typeof session.id !== 'string' || !Array.isArray(session.messages)) {
          throw new Error('Unexpected response from the server.');
        }
        let next = session;
        for (const ev of buffered) next = applySessionEvent(next, ev);
        set((s) => ({ transcripts: { ...s.transcripts, [sessionId]: next } }));
        touchTranscript(sessionId);
        evictTranscripts();
      })
      .catch((err: unknown) => {
        eventBuffers.delete(sessionId);
        const message = httpStatus(err) === 404 ? 'The builder session no longer exists.' : errorMessage(err);
        set((s) => ({ transcriptErrors: { ...s.transcriptErrors, [sessionId]: message } }));
      })
      .finally(() => {
        loadingTranscripts.delete(sessionId);
      });
    loadingTranscripts.set(sessionId, promise);
    return promise;
  },

  respondPermission(request, decision, feedback) {
    const trimmed = feedback?.trim();
    socket.send({
      type: 'permission_response',
      sessionId: request.sessionId,
      requestId: request.requestId,
      decision,
      ...(trimmed ? { feedback: trimmed } : {}),
    });
  },

  respondQuestion(request, answer) {
    const value = answer.trim();
    if (!value) return;
    socket.send({ type: 'question_response', sessionId: request.sessionId, requestId: request.requestId, answer: value });
  },

  // ───────── run chat ─────────

  setHomeDraft(patch) {
    set((s) => ({ homeDraft: { ...s.homeDraft, ...patch }, draftError: s.draftError && patch.text !== undefined ? null : s.draftError }));
  },

  async createDraft() {
    const { homeDraft, drafting } = get();
    const text = homeDraft.text.trim();
    if (!text || drafting) return null;
    set({ drafting: true, draftError: null });
    try {
      let workspace: string | null = homeDraft.workspace.trim().replace(/^"(.*)"$/, '$1') || null;
      if (workspace) {
        try {
          const listing = await api.browse(workspace);
          workspace = listing.path || workspace;
        } catch (err) {
          set({ draftError: `Can't open that folder: ${errorMessage(err)}` });
          return null;
        }
      }
      let run = await reinforceApi.draft({ text, workspace, kind: homeDraft.kind === 'auto' ? null : homeDraft.kind });
      if (!isReinforceRun(run)) throw new Error('Unexpected response from the server.');
      if (workspace) rememberWorkspace(workspace);
      // The coordinator drafts with autopilot on (§13.1); the composer's switch turns it off on the fresh draft.
      if (!homeDraft.autopilot && run.config.autopilot !== false) {
        try {
          const patched = await reinforceApi.update(run.id, { config: autopilotPatch(false) });
          if (isReinforceRun(patched)) run = patched;
        } catch (err) {
          toast('warning', `The draft was created with autopilot on (couldn't turn it off: ${errorMessage(err)}). Change it in Settings.`);
        }
      }
      set((s) => ({ homeDraft: { ...s.homeDraft, text: '' } }));
      get().onRunCreated(run, { openSettings: true });
      return get().runs[run.id] ?? normalizeRun(run);
    } catch (err) {
      set({
        draftError:
          httpStatus(err) === 404
            ? "The server can't draft runs from a description yet. Use Advanced setup to configure the run."
            : errorMessage(err),
      });
      return null;
    } finally {
      set({ drafting: false });
    }
  },

  setPanel(patch) {
    const current = get().panel;
    const next: RunPanelState = { open: patch.open ?? current.open, tab: patch.tab ?? current.tab };
    if (next.open === current.open && next.tab === current.tab) return;
    set({ panel: next });
    savePanel(next);
  },

  togglePanel() {
    get().setPanel({ open: !get().panel.open });
  },

  openPanel(tab) {
    get().setPanel({ open: true, tab });
  },

  async sendMessage(runId, text) {
    const value = text.trim();
    if (!value) return false;
    const message: OutboxMessage = { id: randomId('msg', 10), text: value, at: Date.now(), status: 'sending', error: null };
    set((s) => ({ outbox: { ...s.outbox, [runId]: [...(s.outbox[runId] ?? []), message] } }));
    return deliverMessage(runId, message);
  },

  async retryMessage(runId, messageId) {
    const message = get().outbox[runId]?.find((m) => m.id === messageId);
    if (!message || message.status === 'sending') return false;
    const retry: OutboxMessage = { ...message, status: 'sending', error: null, at: Date.now() };
    updateOutbox(runId, messageId, () => retry);
    return deliverMessage(runId, retry);
  },

  discardMessage(runId, messageId) {
    updateOutbox(runId, messageId, () => null);
  },

  async resolvePatch(runId, entryId, action) {
    if (get().patchBusy[entryId]) return false;
    set((s) => ({ patchBusy: { ...s.patchBusy, [entryId]: action } }));
    try {
      const run =
        action === 'apply' ? await reinforceApi.applyPatch(runId, entryId) : await reinforceApi.dismissPatch(runId, entryId);
      if (isReinforceRun(run)) applyRun(run);
      else void get().loadRun(runId);
      return true;
    } catch (err) {
      toast('error', `Couldn't ${action === 'apply' ? 'apply' : 'dismiss'} the proposed change: ${errorMessage(err)}`);
      return false;
    } finally {
      set((s) => ({ patchBusy: omitKey(s.patchBusy, entryId) }));
    }
  },

  editConfig(runId, patch) {
    const run = get().runs[runId];
    if (!run) return;
    const current = applyEdits(run.config, get().edits[runId]);
    const next = patchConfig(current, patch, useApp.getState().models);
    setEdits(runId, diffEdits(run.config, next));
  },

  editLive(runId, patch) {
    const run = get().runs[runId];
    if (!run?.config.live) return;
    const current = applyEdits(run.config, get().edits[runId]);
    const next: ReinforceConfig = { ...current, live: { ...(current.live ?? run.config.live), ...patch } };
    setEdits(runId, diffEdits(run.config, next));
  },

  discardEdits(runId) {
    set((s) => ({ edits: omitKey(s.edits, runId), saveErrors: omitKey(s.saveErrors, runId) }));
  },

  async saveEdits(runId) {
    const run = get().runs[runId];
    if (!run) return false;
    const edits = get().edits[runId];
    const keys = editedKeys(run.config, edits);
    if (keys.length === 0) {
      get().discardEdits(runId);
      return true;
    }
    if (get().busy[runId]) return false;
    const effective = normalizeEditedConfig(applyEdits(run.config, edits));
    const issues = editIssues(effective, keys, useApp.getState().models);
    if (issues.length > 0) {
      setSaveError(runId, issues.join(' '));
      return false;
    }
    const refused = refusedKeys(run.status, keys);
    if (refused.length > 0) {
      const names = refused.map(fieldLabel).join(', ');
      setSaveError(
        runId,
        run.status === 'running'
          ? `${names} can't change while the run is running. Pause it first.`
          : `${names} can't change on an existing run. Duplicate it as a new run instead.`,
      );
      return false;
    }
    setBusy(runId, 'update');
    setSaveError(runId, null);
    try {
      const patch = buildConfigPatch(run.config, effective, keys);
      if (patch.workspace) {
        try {
          const listing = await api.browse(patch.workspace);
          patch.workspace = listing.path || patch.workspace;
        } catch (err) {
          setSaveError(runId, `Can't open that folder: ${errorMessage(err)}`);
          return false;
        }
      }
      const updated = await reinforceApi.update(runId, { config: patch });
      if (isReinforceRun(updated)) applyRun(updated);
      else void get().loadRun(runId);
      if (patch.workspace) rememberWorkspace(patch.workspace);
      set((s) => ({ edits: omitKey(s.edits, runId) }));
      return true;
    } catch (err) {
      if (httpStatus(err) === 404) removeRunLocal(runId);
      setSaveError(runId, `Couldn't save: ${errorMessage(err)}`);
      return false;
    } finally {
      setBusy(runId, null);
    }
  },

  async startDraft(runId) {
    const run = get().runs[runId];
    if (!run) return false;
    if (editedKeys(run.config, get().edits[runId]).length > 0) {
      const saved = await get().saveEdits(runId);
      if (!saved) {
        get().openPanel('settings');
        return false;
      }
    }
    const current = get().runs[runId] ?? run;
    if (current.status === 'draft') {
      const issues = draftIssues(current.config, useApp.getState().models);
      if (issues.length > 0) {
        setSaveError(runId, `Before starting: ${issues.join(' ')}`);
        get().openPanel('settings');
        return false;
      }
    }
    setSaveError(runId, null);
    return get().runAction(runId, 'start');
  },

  async stopOperator(runId) {
    if (get().operatorStopping[runId]) return false;
    set((s) => ({ operatorStopping: { ...s.operatorStopping, [runId]: true } }));
    try {
      const run = await reinforceApi.stopOperator(runId);
      if (isReinforceRun(run)) applyRun(run);
      else void get().loadRun(runId);
      return true;
    } catch (err) {
      set((s) => ({ operatorStopping: omitKey(s.operatorStopping, runId) }));
      if (httpStatus(err) === 404 && deletedRuns.has(runId)) return false;
      toast('error', `Couldn't stop the operator: ${errorMessage(err)}`);
      return false;
    }
  },

  async deriveRules(runId) {
    const pending = get().outbox[runId]?.some((m) => m.status === 'sending' && m.text === DERIVE_AGAIN_MESSAGE);
    if (pending) return false;
    return get().sendMessage(runId, DERIVE_AGAIN_MESSAGE);
  },

  async environmentAction(runId, action, processId) {
    const key = envBusyKey(runId, processId);
    if (get().envBusy[key]) return false;
    set((s) => ({ envBusy: { ...s.envBusy, [key]: action } }));
    try {
      const run = await reinforceApi.environmentAction(runId, action, processId ?? null);
      if (isReinforceRun(run)) applyRun(run);
      else void get().loadRun(runId);
      return true;
    } catch (err) {
      if (httpStatus(err) === 404 && deletedRuns.has(runId)) return false;
      toast('error', `Couldn't ${action} ${processId ? 'the process' : 'the environment'}: ${errorMessage(err)}`);
      return false;
    } finally {
      set((s) => ({ envBusy: omitKey(s.envBusy, key) }));
    }
  },

  async loadRunPlan(runId) {
    try {
      const plan = await reinforceApi.getRunPlan(runId);
      if (!plan || typeof plan !== 'object' || typeof plan.summary !== 'string') return null;
      set((s) => ({ runPlans: { ...s.runPlans, [runId]: plan } }));
      return plan;
    } catch {
      // the button falls back to the plan stored on the run
      return null;
    }
  },

  async runProject(runId, req = {}) {
    if (get().projectRuns[runId]?.busy) return null;
    set((s) => ({ projectRuns: { ...s.projectRuns, [runId]: { busy: true, result: null, error: null } } }));
    try {
      const result = await reinforceApi.runProject(runId, req);
      set((s) => ({
        projectRuns: { ...s.projectRuns, [runId]: { busy: false, result, error: null } },
        runPlans: result?.plan ? { ...s.runPlans, [runId]: result.plan } : s.runPlans,
      }));
      return result;
    } catch (err) {
      if (httpStatus(err) === 404 && deletedRuns.has(runId)) {
        set((s) => ({ projectRuns: omitKey(s.projectRuns, runId) }));
        return null;
      }
      set((s) => ({ projectRuns: { ...s.projectRuns, [runId]: { busy: false, result: null, error: errorMessage(err) } } }));
      return null;
    }
  },

  clearProjectRun(runId) {
    if (get().projectRuns[runId]?.busy) return;
    set((s) => ({ projectRuns: omitKey(s.projectRuns, runId) }));
  },

  async newFolder(req) {
    try {
      const res = await reinforceApi.newFolder(req);
      if (!res || typeof res.path !== 'string' || !res.path) throw new Error('Unexpected response from the server.');
      return res.path;
    } catch (err) {
      toast('error', `Couldn't create a new folder: ${errorMessage(err)}`);
      return null;
    }
  },
}));

// ───────────────────────────── selectors (primitives or existing references) ─────────────────────────────

export function selectSelectedRun(s: ReinforceState): ReinforceRun | null {
  return s.selectedRunId ? (s.runs[s.selectedRunId] ?? null) : null;
}

/** Number of runs that are running (for section indicators) */
export function selectRunningCount(s: ReinforceState): number {
  let n = 0;
  for (const x of s.summaries) if (x.status === 'running') n++;
  return n;
}

export function selectHasActiveRun(s: ReinforceState): boolean {
  return s.summaries.some((x) => isActiveStatus(x.status));
}

const NO_OUTBOX: OutboxMessage[] = [];

/** Stable selector factory for a run's unconfirmed messages. */
export function selectOutbox(runId: string): (s: ReinforceState) => OutboxMessage[] {
  return (s) => s.outbox[runId] ?? NO_OUTBOX;
}

// ───────────────────────────── internals ─────────────────────────────

function get(): ReinforceState {
  return useReinforce.getState();
}

function set(partial: Partial<ReinforceState> | ((s: ReinforceState) => Partial<ReinforceState> | ReinforceState)): void {
  useReinforce.setState(partial);
}

function setBusy(id: string, action: ReinforceState['busy'][string] | null): void {
  set((s) => {
    if (action === null) return s.busy[id] ? { busy: omitKey(s.busy, id) } : s;
    return { busy: { ...s.busy, [id]: action } };
  });
}

function setEdits(runId: string, edits: ConfigEdits | null): void {
  set((s) => ({
    edits: edits ? { ...s.edits, [runId]: edits } : omitKey(s.edits, runId),
    saveErrors: omitKey(s.saveErrors, runId),
  }));
}

function setSaveError(runId: string, message: string | null): void {
  set((s) => {
    if (message === null) return s.saveErrors[runId] === undefined ? s : { saveErrors: omitKey(s.saveErrors, runId) };
    return { saveErrors: { ...s.saveErrors, [runId]: message } };
  });
}

function updateOutbox(runId: string, messageId: string, fn: (m: OutboxMessage) => OutboxMessage | null): void {
  set((s) => {
    const list = s.outbox[runId];
    if (!list || !list.some((m) => m.id === messageId)) return s;
    const next = list.flatMap((m) => {
      if (m.id !== messageId) return [m];
      const updated = fn(m);
      return updated ? [updated] : [];
    });
    return { outbox: next.length > 0 ? { ...s.outbox, [runId]: next } : omitKey(s.outbox, runId) };
  });
}

async function deliverMessage(runId: string, message: OutboxMessage): Promise<boolean> {
  try {
    const run = await reinforceApi.sendMessage(runId, message.text);
    if (isReinforceRun(run)) applyRun(run);
    else void get().loadRun(runId);
    updateOutbox(runId, message.id, () => null);
    return true;
  } catch (err) {
    if (httpStatus(err) === 404 && deletedRuns.has(runId)) return false;
    updateOutbox(runId, message.id, (m) => ({ ...m, status: 'failed', error: errorMessage(err) }));
    return false;
  }
}

/** Mirrors the section route's run id into `selectedRunId` and loads a newly selected run. */
function syncSelectionFromRoute(): void {
  const routeId = useSectionRoute.getState().reinforceRunId;
  if (get().selectedRunId === routeId) return;
  set({ selectedRunId: routeId });
  if (routeId && get().initialized) void get().loadRun(routeId);
}

useSectionRoute.subscribe((state, prev) => {
  if (state.reinforceRunId !== prev.reinforceRunId) syncSelectionFromRoute();
});

/** Stores a run unless we already hold a newer copy; clears pause/stop requests once the run stopped running. */
export function applyRun(input: ReinforceRun): void {
  if (!isReinforceRun(input) || deletedRuns.has(input.id)) return;
  const run = normalizeRun(input);
  set((s) => {
    const existing = s.runs[run.id];
    if (existing && existing.updatedAt > run.updatedAt) return s;
    const request = s.requests[run.id];
    const requestDone = !!request && (run.status !== 'running' || (request.action === 'pause' && run.phase === 'paused'));
    const operatorStopped = !!s.operatorStopping[run.id] && !activeOperatorTurn(run);
    return {
      runs: { ...s.runs, [run.id]: run },
      summaries: upsertRunSummary(s.summaries, toRunSummary(run)),
      runErrors: omitKey(s.runErrors, run.id),
      requests: requestDone ? omitKey(s.requests, run.id) : s.requests,
      operatorStopping: operatorStopped ? omitKey(s.operatorStopping, run.id) : s.operatorStopping,
    };
  });
}

/**
 * LIVE step batch: only the run list's rolling reward is refreshed here. Steps and metrics are owned by the LIVE store
 * (state/liveStore.ts), so the loaded run object is left untouched and the dashboard doesn't re-render per batch.
 */
function applyLiveStepsEvent(e: Extract<ServerEvent, { type: 'reinforce_live_steps' }>): void {
  if (typeof e.runId !== 'string' || deletedRuns.has(e.runId)) return;
  const rolling = e.metrics?.rollingReward;
  if (rolling === undefined || (rolling !== null && !Number.isFinite(rolling))) return;
  set((s) => {
    const idx = s.summaries.findIndex((x) => x.id === e.runId);
    if (idx < 0 || (s.summaries[idx].liveReward ?? null) === rolling) return s;
    return { summaries: s.summaries.map((x, i) => (i === idx ? { ...x, kind: 'live', liveReward: rolling } : x)) };
  });
}

function removeRunLocal(id: string): void {
  deletedRuns.add(id);
  set((s) => ({
    summaries: s.summaries.some((x) => x.id === id) ? s.summaries.filter((x) => x.id !== id) : s.summaries,
    runs: omitKey(s.runs, id),
    runErrors: omitKey(s.runErrors, id),
    requests: omitKey(s.requests, id),
    outbox: omitKey(s.outbox, id),
    edits: omitKey(s.edits, id),
    saveErrors: omitKey(s.saveErrors, id),
    draft: s.draft?.editingRunId === id ? null : s.draft,
    liveWizard: s.liveWizard?.runId === id ? null : s.liveWizard,
    operatorStopping: omitKey(s.operatorStopping, id),
    projectRuns: omitKey(s.projectRuns, id),
    runPlans: omitKey(s.runPlans, id),
  }));
  if (useSectionRoute.getState().reinforceRunId !== id) return;
  if (useApp.getState().section === 'reinforce') {
    get().selectRun(null, { replace: true });
  } else {
    // Don't pull the user into Reinforce when a run they aren't looking at disappears.
    useSectionRoute.setState({ reinforceRunId: null });
  }
}

function touchTranscript(sessionId: string): void {
  transcriptOrder = [...transcriptOrder.filter((x) => x !== sessionId), sessionId];
}

function evictTranscripts(): void {
  const { transcripts, transcriptErrors } = get();
  const unretained = transcriptOrder.filter((id) => !retainCounts.has(id) && (id in transcripts || id in transcriptErrors));
  const excess = unretained.length - TRANSCRIPT_CACHE;
  if (excess <= 0) return;
  const drop = new Set(unretained.slice(0, excess));
  transcriptOrder = transcriptOrder.filter((id) => !drop.has(id));
  set((s) => {
    const nextTranscripts = { ...s.transcripts };
    const nextErrors = { ...s.transcriptErrors };
    for (const id of drop) {
      delete nextTranscripts[id];
      delete nextErrors[id];
    }
    return { transcripts: nextTranscripts, transcriptErrors: nextErrors };
  });
}

/** Sidebar NEW RUN / Ctrl+N while in (or switching to) the Reinforce section. Installed at module load. */
export function handleNewItemEvent(event: Event): void {
  const detail = (event as CustomEvent<{ section?: string } | undefined>).detail;
  if (detail?.section !== 'reinforce') return;
  get().startNewRun();
}

if (hasWindow) window.addEventListener(REINFORCE_NEW_ITEM_EVENT, handleNewItemEvent);

function handleSocketStatus(connected: boolean): void {
  const wasConnected = lastConnected;
  lastConnected = connected;
  if (!connected || wasConnected || !get().initialized) return;
  // Reconnected: events may have been missed.
  void get().refresh();
  const selected = get().selectedRunId;
  if (selected) void get().loadRun(selected);
  for (const sessionId of retainCounts.keys()) {
    socket.send({ type: 'subscribe', sessionId });
    void get().reloadTranscript(sessionId);
  }
}

export function handleReinforceEvent(e: ServerEvent): void {
  switch (e.type) {
    case 'reinforce_updated':
      if (e.run) applyRun(e.run);
      return;
    case 'reinforce_deleted':
      if (typeof e.runId === 'string') removeRunLocal(e.runId);
      return;
    case 'reinforce_live_steps':
      applyLiveStepsEvent(e);
      return;
    case 'session_deleted': {
      const id = e.sessionId;
      eventBuffers.delete(id);
      if (get().transcripts[id]) {
        set((s) => ({
          transcripts: omitKey(s.transcripts, id),
          transcriptErrors: { ...s.transcriptErrors, [id]: 'The builder session was deleted.' },
        }));
      }
      return;
    }
    default: {
      const sessionId = sessionEventTarget(e);
      if (!sessionId) return;
      const buffer = eventBuffers.get(sessionId);
      if (buffer) {
        if (e.type !== 'message_delta') buffer.push(e);
        return;
      }
      const session = get().transcripts[sessionId];
      if (!session) return;
      const next = applySessionEvent(session, e);
      if (next !== session) set((s) => ({ transcripts: { ...s.transcripts, [sessionId]: next } }));
    }
  }
}

/** Test helper: resets module state and the store to its initial values. */
export function resetReinforceStoreForTests(): void {
  initPromise = null;
  lastConnected = false;
  deletedRuns.clear();
  eventBuffers.clear();
  loadingTranscripts.clear();
  retainCounts.clear();
  transcriptOrder = [];
  useReinforce.setState({
    initialized: false,
    listLoaded: false,
    listError: null,
    summaries: [],
    runs: {},
    runErrors: {},
    selectedRunId: useSectionRoute.getState().reinforceRunId,
    homeView: 'home',
    newRunRequest: 0,
    busy: {},
    requests: {},
    transcripts: {},
    transcriptErrors: {},
    draft: null,
    homeDraft: EMPTY_HOME_DRAFT,
    drafting: false,
    draftError: null,
    panel: DEFAULT_PANEL,
    outbox: {},
    patchBusy: {},
    edits: {},
    saveErrors: {},
    liveWizard: null,
    operatorStopping: {},
    envBusy: {},
    projectRuns: {},
    runPlans: {},
  });
}
