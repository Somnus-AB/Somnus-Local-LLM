import { create } from 'zustand';
import { PROVIDER_MODEL_PREFIX } from '../../shared/providers';
import type {
  AssistantMessage,
  ChatMessage,
  Effort,
  GlobalSettings,
  FileAttachment,
  ImageAttachment,
  Mode,
  ModelInfo,
  OllamaStatus,
  PermissionDecision,
  ServerEvent,
  Session,
  SessionRuntimeState,
  SessionSettings,
  SessionSummary,
} from '../../shared/protocol';
import { modelFitsGpu, pickModelForGpu } from '../../shared/modelFit';
import { ApiError, api } from '../api/rest';
import { socket } from '../api/ws';
import { errorMessage, samePath } from '../lib/format';
import { toastId } from '../lib/ids';
import type { AppSection, AppState, DraftSession, QueuedMessage, RightPanelTab, Toast } from './storeTypes';

/**
 * Global UI store (SPEC.md §11.3). Implements `AppState` from storeTypes.ts.
 *
 * Performance notes: streaming deltas arrive ~25/s. Event handlers only copy the affected session and message,
 * every other reference stays identical so memoized components and selectors don't re-render.
 */

// ───────────────────────────── constants ─────────────────────────────

export const FALLBACK_SESSION_SETTINGS: SessionSettings = {
  model: '',
  effort: 'medium',
  contextWindow: 32768,
  temperature: null,
  permissionMode: 'default',
};

/** Context window choices offered in the UI */
export const CONTEXT_WINDOW_OPTIONS = [4096, 8192, 16384, 32768, 65536, 131072, 262144];

const PREFERRED_MODEL = 'qwen3.6:latest';
/** Cap for liveToolOutput per tool call (characters, ≈200 KB) */
export const LIVE_OUTPUT_CAP = 200_000;
const MAX_RECENT_WORKSPACES = 10;
const MAX_TOASTS = 5;
const NARROW_WIDTH = 900;
const MIN_CONTEXT_WINDOW = 1024;

const LS_THEME = 'lc-theme';
const LS_MODE = 'lc-mode';
const LS_SIDEBAR = 'lc-sidebar-collapsed';
const LS_PANEL = 'lc-right-panel';
const LS_SECTION = 'lc-section';

/** WebSocket disconnected longer than this → `connectionLost` (banner; running sessions shown as interrupted) */
export const CONNECTION_LOST_AFTER_MS = 3000;
/** A second `abort()` for the same session within this window escalates to `forceStop()` (Esc pressed twice) */
export const DOUBLE_STOP_MS = 1000;
/** The Stop button turns into "Force stop" when a requested stop hasn't ended the run after this long */
export const FORCE_STOP_AFTER_MS = 3000;
/** After `force_stop`, ask the server for the runtime state if the run still looks active locally */
export const FORCE_STOP_CONFIRM_MS = 4000;

const EMPTY_QUEUE: QueuedMessage[] = [];

// ───────────────────────────── browser helpers (SSR/test safe) ─────────────────────────────

const hasWindow = typeof window !== 'undefined';
const hasDocument = typeof document !== 'undefined';

function lsGet(key: string): string | null {
  if (!hasWindow) return null;
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function lsSet(key: string, value: string | null): void {
  if (!hasWindow) return;
  try {
    if (value === null) window.localStorage.removeItem(key);
    else window.localStorage.setItem(key, value);
  } catch {
    // storage unavailable (private mode / quota) — preferences just won't persist
  }
}

function systemPrefersDark(): boolean {
  if (!hasWindow || typeof window.matchMedia !== 'function') return false;
  try {
    return window.matchMedia('(prefers-color-scheme: dark)').matches;
  } catch {
    return false;
  }
}

function isThemePref(v: unknown): v is GlobalSettings['theme'] {
  return v === 'system' || v === 'light' || v === 'dark';
}

function resolveTheme(pref: GlobalSettings['theme']): 'light' | 'dark' {
  return pref === 'system' ? (systemPrefersDark() ? 'dark' : 'light') : pref;
}

function initialResolvedTheme(): 'light' | 'dark' {
  if (hasDocument) {
    const attr = document.documentElement.getAttribute('data-theme');
    if (attr === 'light' || attr === 'dark') return attr;
  }
  const stored = lsGet(LS_THEME);
  return resolveTheme(isThemePref(stored) ? stored : 'dark');
}

function isNarrow(): boolean {
  return hasWindow && window.innerWidth < NARROW_WIDTH;
}

function initialMode(): Mode {
  const route = hasWindow ? parseHash(window.location.hash) : { mode: null, sessionId: null };
  if (route.mode) return route.mode;
  const stored = lsGet(LS_MODE);
  return stored === 'chat' || stored === 'code' ? stored : 'code';
}

function initialRightPanel(): RightPanelTab | null {
  const v = lsGet(LS_PANEL);
  if (v === 'processes') return 'terminal'; // Phase 1 name of the tab
  return v === 'tasks' || v === 'changes' || v === 'terminal' || v === 'browser' ? v : null;
}

function storedSection(): AppSection | null {
  const v = lsGet(LS_SECTION);
  // chat/code follow the stored mode; only the feature sections are restored from here.
  return v === 'reinforce' || v === 'train' ? v : null;
}

// ───────────────────────────── routing ─────────────────────────────

/** Sub-views of the Train section (SPEC-PHASE3 §5.3) that have their own hash */
export type TrainRouteView = 'overview' | 'datasets' | 'jobs' | 'compare';

/**
 * Hash routes (SPEC-PHASE3 §3): `#/chat[/id]`, `#/code[/id]`, `#/reinforce[/runId]`,
 * `#/train`, `#/train/jobs[/id]`, `#/train/datasets[/id]`, `#/train/compare`.
 */
export type AppRoute =
  | { section: 'chat' | 'code'; sessionId: string | null }
  | { section: 'reinforce'; runId: string | null }
  | { section: 'train'; view: TrainRouteView; id: string | null }
  | { section: 'pc' }
  | { section: 'library' }
  | { section: 'clean' }
  | { section: 'data' }
  | { section: 'guide' };

type ConversationRoute = Extract<AppRoute, { section: 'chat' | 'code' }>;
type FeatureRoute = Exclude<AppRoute, ConversationRoute>;

function isConversationRoute(route: AppRoute | null): route is ConversationRoute {
  return !!route && (route.section === 'chat' || route.section === 'code');
}

export interface Route {
  mode: Mode | null;
  sessionId: string | null;
}

function decodeSegment(segment: string): string {
  try {
    return decodeURIComponent(segment);
  } catch {
    return segment;
  }
}

/** Parses any section route; null for an empty or unknown hash. */
export function parseRoute(hash: string): AppRoute | null {
  const path = /^#?\/?(.*?)\/?$/.exec(hash.trim())?.[1] ?? '';
  if (!path) return null;
  const segments = path.split('/');
  if (segments.some((seg) => !/^[^/?#]+$/.test(seg))) return null;
  const [head, ...rest] = segments;
  const ids = rest.map(decodeSegment);
  switch (head) {
    case 'chat':
    case 'code':
      return rest.length <= 1 ? { section: head as Mode, sessionId: ids[0] ?? null } : null;
    case 'reinforce':
      return rest.length <= 1 ? { section: 'reinforce', runId: ids[0] ?? null } : null;
    case 'train': {
      if (rest.length === 0) return { section: 'train', view: 'overview', id: null };
      const view = rest[0];
      if ((view === 'overview' || view === 'compare') && rest.length === 1) return { section: 'train', view, id: null };
      if ((view === 'jobs' || view === 'datasets') && rest.length <= 2) {
        return { section: 'train', view, id: ids[1] ?? null };
      }
      return null;
    }
    case 'pc':
      return rest.length === 0 ? { section: 'pc' } : null;
    case 'library':
      return rest.length === 0 ? { section: 'library' } : null;
    case 'clean':
      return rest.length === 0 ? { section: 'clean' } : null;
    case 'data':
      return rest.length === 0 ? { section: 'data' } : null;
    case 'guide':
      return rest.length === 0 ? { section: 'guide' } : null;
    default:
      return null;
  }
}

/** Canonical hash for a route (inverse of parseRoute). */
export function routeToHash(route: AppRoute): string {
  const enc = encodeURIComponent;
  switch (route.section) {
    case 'chat':
    case 'code':
      return route.sessionId ? `#/${route.section}/${enc(route.sessionId)}` : `#/${route.section}`;
    case 'reinforce':
      return route.runId ? `#/reinforce/${enc(route.runId)}` : '#/reinforce';
    case 'pc':
      return '#/pc';
    case 'library':
      return '#/library';
    case 'clean':
      return '#/clean';
    case 'data':
      return '#/data';
    case 'guide':
      return '#/guide';
    case 'train':
      if (route.view === 'overview') return '#/train';
      if (route.view === 'compare') return '#/train/compare';
      return route.id ? `#/train/${route.view}/${enc(route.id)}` : `#/train/${route.view}`;
  }
}

/** Conversation routes only: `#/chat`, `#/code`, `#/chat/<id>`, `#/code/<id>` (other sections → nulls). */
export function parseHash(hash: string): Route {
  const route = parseRoute(hash);
  return isConversationRoute(route) ? { mode: route.section, sessionId: route.sessionId } : { mode: null, sessionId: null };
}

export function hashFor(mode: Mode, sessionId: string | null): string {
  return routeToHash({ section: mode, sessionId });
}

function homeRoute(section: AppSection): AppRoute {
  switch (section) {
    case 'reinforce':
      return { section, runId: null };
    case 'train':
      return { section, view: 'overview', id: null };
    case 'pc':
    case 'library':
    case 'clean':
    case 'data':
    case 'guide':
      return { section };
    default:
      return { section, sessionId: null };
  }
}

function writeRoute(route: AppRoute, replace = false): void {
  if (!hasWindow) return;
  const next = routeToHash(route);
  if (window.location.hash === next) return;
  if (replace) {
    const url = `${window.location.pathname}${window.location.search}${next}`;
    window.history.replaceState(window.history.state, '', url);
  } else {
    window.location.hash = next;
  }
}

/** Writes a conversation hash — skipped while another section is shown, so that section's route is kept. */
function writeHash(mode: Mode, sessionId: string | null, replace = false): void {
  if (get().section !== mode) return;
  writeRoute({ section: mode, sessionId }, replace);
}

// ───────────────────────────── pure helpers (exported for tests & components) ─────────────────────────────

export function clampEffort(effort: Effort, model: ModelInfo | null | undefined): Effort {
  if (!model) return effort;
  const supported = model.supportedEfforts;
  if (supported.length === 0) return 'off';
  return supported.includes(effort) ? effort : supported[0];
}

export function clampContextWindow(contextWindow: number, model: ModelInfo | null | undefined): number {
  const n =
    Number.isFinite(contextWindow) && contextWindow > 0
      ? Math.max(MIN_CONTEXT_WINDOW, Math.round(contextWindow))
      : FALLBACK_SESSION_SETTINGS.contextWindow;
  return model?.contextLength ? Math.min(n, model.contextLength) : n;
}

/** True when `pickDefaultModel` would choose on its own (no configured default for `mode`, or it is not installed). */
export function isAutoPickedModel(mode: Mode, settings: GlobalSettings | null, models: ModelInfo[]): boolean {
  const configured = mode === 'chat' ? settings?.defaultChatModel : settings?.defaultCodeModel;
  return !configured || !models.some((m) => m.name === configured);
}

/**
 * Default model for a new session of `mode` (SPEC.md §11.3). Without a configured default the pick must fit the GPU
 * at the context window it will run with (weights + KV cache + overhead, shared/modelFit.ts): the preferred model when
 * it fits, else the largest tool-capable local model that does — a model that spills into system RAM is far slower
 * than a smaller one that runs fully on the GPU. `gpuMemoryGb` null → 20 GB assumed.
 */
export function pickDefaultModel(
  mode: Mode,
  settings: GlobalSettings | null,
  models: ModelInfo[],
  gpuMemoryGb: number | null = null,
  contextWindow: number = settings?.defaultContextWindow ?? FALLBACK_SESSION_SETTINGS.contextWindow,
): string {
  const configured = mode === 'chat' ? settings?.defaultChatModel : settings?.defaultCodeModel;
  if (models.length === 0) return configured ?? '';
  if (configured && models.some((m) => m.name === configured)) return configured;
  // Models from the user's own API keys (`@provider/model`) cost money: only ever used when picked, never by default.
  models = models.filter((m) => !m.name.startsWith(PROVIDER_MODEL_PREFIX));
  if (models.length === 0) return '';
  const fitsGpu = (m: ModelInfo) => m.isCloud || !(m.sizeBytes > 0) || modelFitsGpu(m, gpuMemoryGb, contextWindow).fits;
  const preferred = models.find((m) => m.name === PREFERRED_MODEL);
  if (preferred && fitsGpu(preferred)) return preferred.name;
  const pick = pickModelForGpu(models, { gpuMemoryGb, contextWindow });
  if (pick) return pick.model.name;
  if (mode === 'code') {
    // only cloud / unknown-size tool models left: the old order (local first, biggest window first)
    const withTools = models.filter((m) => m.capabilities.tools);
    if (withTools.length > 0) {
      const ranked = [...withTools].sort(
        (a, b) => Number(a.isCloud) - Number(b.isCloud) || (b.contextLength ?? 0) - (a.contextLength ?? 0),
      );
      return ranked[0].name;
    }
  }
  return (models.find((m) => m.capabilities.completion) ?? models[0]).name;
}

export function buildDraft(mode: Mode, settings: GlobalSettings | null, models: ModelInfo[], gpuMemoryGb: number | null = null): DraftSession {
  return {
    workspace: mode === 'code' ? (settings?.recentWorkspaces?.[0] ?? null) : null,
    settings: buildDraftSettings(mode, settings, models, gpuMemoryGb),
  };
}

function buildDraftSettings(mode: Mode, settings: GlobalSettings | null, models: ModelInfo[], gpuMemoryGb: number | null = null): SessionSettings {
  const model = pickDefaultModel(mode, settings, models, gpuMemoryGb);
  const info = models.find((m) => m.name === model) ?? null;
  return {
    model,
    effort: clampEffort(settings?.defaultEffort ?? FALLBACK_SESSION_SETTINGS.effort, info),
    contextWindow: clampContextWindow(settings?.defaultContextWindow ?? FALLBACK_SESSION_SETTINGS.contextWindow, info),
    temperature: null,
    permissionMode: settings?.defaultPermissionMode ?? FALLBACK_SESSION_SETTINGS.permissionMode,
  };
}

/** Fill in / re-clamp draft models once the model list is known. Returns the same object when nothing changed. */
export function reconcileDrafts(
  drafts: Record<Mode, DraftSession>,
  settings: GlobalSettings | null,
  models: ModelInfo[],
  gpuMemoryGb: number | null = null,
): Record<Mode, DraftSession> {
  let changed = false;
  const next: Record<Mode, DraftSession> = { ...drafts };
  for (const mode of ['chat', 'code'] as const) {
    const draft = drafts[mode];
    const current = draft.settings;
    if (!current.model || (models.length > 0 && !models.some((m) => m.name === current.model))) {
      if (models.length === 0) continue;
      const fresh = buildDraftSettings(mode, settings, models, gpuMemoryGb);
      next[mode] = { ...draft, settings: { ...fresh, permissionMode: current.permissionMode, ...(current.libraryIds ? { libraryIds: current.libraryIds } : {}) } };
      changed = true;
      continue;
    }
    const info = models.find((m) => m.name === current.model);
    if (!info) continue;
    const effort = clampEffort(current.effort, info);
    const contextWindow = clampContextWindow(current.contextWindow, info);
    if (effort !== current.effort || contextWindow !== current.contextWindow) {
      next[mode] = { ...draft, settings: { ...current, effort, contextWindow } };
      changed = true;
    }
  }
  return changed ? next : drafts;
}

/** Applies a settings patch, re-clamping effort & context window when the model changes (SPEC.md §11.3). */
export function computeNextSettings(
  current: SessionSettings,
  patch: Partial<SessionSettings>,
  models: ModelInfo[],
  globalSettings: GlobalSettings | null,
): SessionSettings {
  const next: SessionSettings = { ...current, ...patch };
  const model = models.find((m) => m.name === next.model) ?? null;
  const modelChanged = patch.model !== undefined && patch.model !== current.model;
  if (modelChanged) {
    const prevModel = models.find((m) => m.name === current.model) ?? null;
    let effort = patch.effort ?? current.effort;
    if (patch.effort === undefined && prevModel && prevModel.supportedEfforts.length === 0 && globalSettings) {
      // The previous model forced 'off'; restore the user's preferred default for a thinking model.
      effort = globalSettings.defaultEffort;
    }
    next.effort = clampEffort(effort, model);
    let contextWindow = patch.contextWindow ?? current.contextWindow;
    if (
      patch.contextWindow === undefined &&
      globalSettings &&
      prevModel?.contextLength != null &&
      contextWindow === prevModel.contextLength &&
      contextWindow < globalSettings.defaultContextWindow
    ) {
      // It had been clamped down to the previous model's maximum.
      contextWindow = globalSettings.defaultContextWindow;
    }
    next.contextWindow = clampContextWindow(contextWindow, model);
  } else {
    if (patch.effort !== undefined) next.effort = clampEffort(patch.effort, model);
    if (patch.contextWindow !== undefined) next.contextWindow = clampContextWindow(patch.contextWindow, model);
  }
  return next;
}

function settingsEqual(a: SessionSettings, b: SessionSettings): boolean {
  return (
    a.model === b.model &&
    a.effort === b.effort &&
    a.contextWindow === b.contextWindow &&
    a.temperature === b.temperature &&
    a.permissionMode === b.permissionMode &&
    sameIds(a.libraryIds, b.libraryIds)
  );
}

function sameIds(a: readonly string[] | undefined, b: readonly string[] | undefined): boolean {
  const x = a ?? [];
  const y = b ?? [];
  return x.length === y.length && x.every((v, i) => v === y[i]);
}

function settingsDiff(a: SessionSettings, b: SessionSettings): Partial<SessionSettings> {
  const diff: Partial<SessionSettings> = {};
  if (a.model !== b.model) diff.model = b.model;
  if (a.effort !== b.effort) diff.effort = b.effort;
  if (a.contextWindow !== b.contextWindow) diff.contextWindow = b.contextWindow;
  if (a.temperature !== b.temperature) diff.temperature = b.temperature;
  if (a.permissionMode !== b.permissionMode) diff.permissionMode = b.permissionMode;
  if (!sameIds(a.libraryIds, b.libraryIds)) diff.libraryIds = b.libraryIds ?? [];
  return diff;
}

export function toSummary(s: Session): SessionSummary {
  return {
    id: s.id,
    mode: s.mode,
    title: s.title,
    createdAt: s.createdAt,
    updatedAt: s.updatedAt,
    workspace: s.workspace,
    model: s.settings.model,
    messageCount: s.messages.length,
    ...(s.origin ? { origin: s.origin } : {}),
    ...(s.settings.libraryIds?.length ? { libraryIds: s.settings.libraryIds } : {}),
  };
}

function originKey(summary: SessionSummary): string {
  const o = summary.origin;
  if (!o) return '';
  switch (o.kind) {
    case 'reinforce':
      return `${o.kind}:${o.runId}:${o.iteration}`;
    case 'reinforce_operator':
      return `${o.kind}:${o.runId}`;
    case 'collector':
      return `${o.kind}:${o.collectorId}:${o.datasetId}`;
  }
}

function summaryEqual(a: SessionSummary, b: SessionSummary): boolean {
  return (
    a.id === b.id &&
    a.mode === b.mode &&
    a.title === b.title &&
    a.createdAt === b.createdAt &&
    a.updatedAt === b.updatedAt &&
    a.workspace === b.workspace &&
    a.model === b.model &&
    a.messageCount === b.messageCount &&
    originKey(a) === originKey(b)
  );
}

function sortSummaries(list: SessionSummary[]): SessionSummary[] {
  return list.sort((a, b) => b.updatedAt - a.updatedAt);
}

/** Insert or replace a summary; keeps updatedAt-desc order. Returns the same array when unchanged. */
export function upsertSummary(list: SessionSummary[], summary: SessionSummary): SessionSummary[] {
  const idx = list.findIndex((x) => x.id === summary.id);
  if (idx >= 0 && summaryEqual(list[idx], summary)) return list;
  const next = idx >= 0 ? list.map((x, i) => (i === idx ? summary : x)) : [...list, summary];
  return sortSummaries(next);
}

/**
 * upsertSummary for the sidebar list: child sessions (with an `origin`, e.g. Reinforce builder sessions) never join
 * it — GET /api/sessions excludes them too — but an already listed entry is still updated.
 */
function upsertListed(list: SessionSummary[], summary: SessionSummary): SessionSummary[] {
  if (summary.origin && !list.some((x) => x.id === summary.id)) return list;
  return upsertSummary(list, summary);
}

function omitKey<T>(record: Record<string, T>, key: string): Record<string, T> {
  if (!(key in record)) return record;
  const next = { ...record };
  delete next[key];
  return next;
}

function recentWithPath(recent: string[], path: string): string[] {
  return [path, ...recent.filter((p) => !samePath(p, path))].slice(0, MAX_RECENT_WORKSPACES);
}

function findMessageIndex(messages: ChatMessage[], id: string): number {
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i].id === id) return i;
  }
  return -1;
}

function capTail(text: string, cap: number): string {
  if (text.length <= cap) return text;
  let start = text.length - cap;
  const newline = text.indexOf('\n', start);
  if (newline >= 0 && newline - start < 2000) start = newline + 1;
  return text.slice(start);
}

function idleRuntime(sessionId: string): SessionRuntimeState {
  return {
    sessionId,
    running: false,
    status: 'idle',
    statusDetail: null,
    pendingPermission: null,
    pendingQuestion: null,
    startedAt: null,
  };
}

// ───────────────────────────── selectors (return existing references only) ─────────────────────────────

export function selectActiveSession(s: AppState): Session | null {
  return s.activeSessionId ? (s.sessionsById[s.activeSessionId] ?? null) : null;
}

export function selectCurrentSettings(s: AppState): SessionSettings {
  const active = selectActiveSession(s);
  return active ? active.settings : s.drafts[s.mode].settings;
}

export function selectCurrentWorkspace(s: AppState): string | null {
  const active = selectActiveSession(s);
  if (active) return active.workspace;
  if (s.activeSessionId) {
    const summary = s.sessions.find((x) => x.id === s.activeSessionId);
    if (summary) return summary.workspace;
  }
  return s.drafts[s.mode].workspace;
}

export function selectActiveRuntime(s: AppState): SessionRuntimeState | null {
  return s.activeSessionId ? (s.runtime[s.activeSessionId] ?? null) : null;
}

export function selectModel(s: AppState, name: string): ModelInfo | undefined {
  return s.models.find((m) => m.name === name);
}

export function selectIsRunning(s: AppState): boolean {
  return !!selectActiveRuntime(s)?.running;
}

export function selectActiveSummary(s: AppState): SessionSummary | null {
  if (!s.activeSessionId) return null;
  return s.sessions.find((x) => x.id === s.activeSessionId) ?? null;
}

/** Queued messages of the active session (a shared empty array when none) */
export function selectActiveQueued(s: AppState): QueuedMessage[] {
  return (s.activeSessionId && s.queued[s.activeSessionId]) || EMPTY_QUEUE;
}

// ───────────────────────────── module state ─────────────────────────────

let initPromise: Promise<void> | null = null;
let creatingSession: Promise<string | null> | null = null;
let listenersInstalled = false;
let statusTimer: ReturnType<typeof setInterval> | null = null;
/** Sessions for which a `send` went out but no session_state arrived yet (treated as running for queueing) */
const pendingSend = new Set<string>();
const loadingSessions = new Map<string, Promise<boolean>>();
/** Events for sessions whose REST snapshot is still loading; replayed after the snapshot lands */
const eventBuffers = new Map<string, ServerEvent[]>();
const toolCallsBySession = new Map<string, Set<string>>();
const deletedSessionIds = new Set<string>();
const lastActiveByMode: Record<Mode, string | null> = { chat: null, code: null };
/** Last abort() per session — a second one within DOUBLE_STOP_MS escalates to force_stop (Esc twice) */
const lastAbortAt = new Map<string, number>();
/** Pending post-force_stop checks (see FORCE_STOP_CONFIRM_MS) */
const forceStopChecks = new Map<string, ReturnType<typeof setTimeout>>();
/** Bumped by every runtime-changing event of a session; REST runtime snapshots older than an event are ignored */
const runtimeSeq = new Map<string, number>();
/** Sessions the user stopped while the connection was lost — their earlier queued messages are not auto-sent */
const stoppedWhileDisconnected = new Set<string>();
/** Sessions whose queued messages go out as soon as the session is idle, whatever the finish reason */
const pendingDequeue = new Set<string>();
let connectionLostTimer: ReturnType<typeof setTimeout> | null = null;

// ───────────────────────────── store ─────────────────────────────

const bootRoute: AppRoute | null = hasWindow ? parseRoute(window.location.hash) : null;
const bootMode = initialMode();
const bootSection: AppSection = bootRoute ? bootRoute.section : (storedSection() ?? bootMode);

/** Selected item of the Reinforce / Train sections, kept in sync with the hash (see openReinforceRun / openTrainView). */
export interface SectionRouteState {
  /** `#/reinforce/<runId>`; null = Reinforce home (new-run form) */
  reinforceRunId: string | null;
  trainView: TrainRouteView;
  /** Job id (view 'jobs') or dataset id (view 'datasets'); null = the list */
  trainItemId: string | null;
}

export const useSectionRoute = create<SectionRouteState>()(() => ({
  reinforceRunId: bootRoute?.section === 'reinforce' ? bootRoute.runId : null,
  trainView: bootRoute?.section === 'train' ? bootRoute.view : 'overview',
  trainItemId: bootRoute?.section === 'train' ? bootRoute.id : null,
}));

export const useApp = create<AppState>()((set, get) => ({
  initialized: false,
  connected: false,
  connectionLost: false,
  ollama: null,
  models: [],
  settings: null,
  gpuMemoryGb: null,
  section: bootSection,
  mode: bootMode,
  sessions: [],
  activeSessionId: null,
  sessionsById: {},
  drafts: {
    chat: { workspace: null, settings: FALLBACK_SESSION_SETTINGS },
    code: { workspace: null, settings: FALLBACK_SESSION_SETTINGS },
  },
  runtime: {},
  stopRequestedAt: {},
  liveToolOutput: {},
  queued: {},
  processes: [],
  toasts: [],
  knowledgeInbox: 0,
  ui: {
    sidebarCollapsed: isNarrow() ? true : lsGet(LS_SIDEBAR) === '1',
    rightPanel: initialRightPanel(),
    settingsOpen: false,
    workspacePickerOpen: false,
    resolvedTheme: initialResolvedTheme(),
  },

  init() {
    if (initPromise) return initPromise;
    initPromise = (async () => {
      installBrowserListeners();
      socket.onEvent(handleServerEvent);
      socket.onStatus(handleSocketStatus);
      socket.connect();
      armConnectionLostTimer();
      await loadAll();
      const route = hasWindow ? parseRoute(window.location.hash) : null;
      if (isConversationRoute(route)) {
        if (route.section !== get().mode) set({ mode: route.section });
        if (get().section !== route.section) set({ section: route.section });
      } else if (route) {
        applyFeatureRoute(route);
      }
      lsSet(LS_MODE, get().mode);
      set({ initialized: true });
      if (isConversationRoute(route) && route.sessionId) void get().selectSession(route.sessionId);
      else writeRoute(currentRoute(), true);
      startStatusPolling();
    })();
    return initPromise;
  },

  setSection(section) {
    // chat/code are conversation modes: setMode shows that section (and restores its last session).
    if (section === 'chat' || section === 'code') {
      get().setMode(section);
      return;
    }
    if (get().section !== section) set({ section });
    writeRoute(currentRoute());
  },

  setMode(mode) {
    const s = get();
    if (mode === s.mode) {
      if (s.section !== mode) {
        set({ section: mode });
        writeHash(mode, s.activeSessionId);
      }
      return;
    }
    lastActiveByMode[s.mode] = s.activeSessionId;
    lsSet(LS_MODE, mode);
    const remembered = lastActiveByMode[mode];
    if (
      remembered &&
      !deletedSessionIds.has(remembered) &&
      (s.sessionsById[remembered]?.mode === mode || s.sessions.some((x) => x.id === remembered && x.mode === mode))
    ) {
      void get().selectSession(remembered);
      return;
    }
    set({ mode, activeSessionId: null });
    writeHash(mode, null);
  },

  newSession() {
    const s = get();
    lastActiveByMode[s.mode] = null;
    const patch: Partial<AppState> = {};
    if (s.activeSessionId !== null) patch.activeSessionId = null;
    if (s.section !== s.mode) patch.section = s.mode;
    const recent = s.settings?.recentWorkspaces?.[0];
    if (s.mode === 'code' && !s.drafts.code.workspace && recent) {
      patch.drafts = { ...s.drafts, code: { ...s.drafts.code, workspace: recent } };
    }
    if (Object.keys(patch).length > 0) set(patch);
    writeHash(s.mode, null);
  },

  async selectSession(id) {
    const s = get();
    const loaded = s.sessionsById[id];
    const summary = s.sessions.find((x) => x.id === id);
    const mode = loaded?.mode ?? summary?.mode ?? s.mode;
    lastActiveByMode[mode] = id;
    if (s.activeSessionId !== id || s.mode !== mode || s.section !== mode) set({ activeSessionId: id, mode, section: mode });
    lsSet(LS_MODE, mode);
    writeHash(mode, id);
    socket.send({ type: 'subscribe', sessionId: id });
    if (loaded) return;
    const ok = await loadSession(id);
    if (!ok && get().activeSessionId === id) {
      set({ activeSessionId: null });
      lastActiveByMode[mode] = null;
      writeHash(get().mode, null, true);
    }
  },

  async sendMessage(text, images = [], files = []) {
    const imgs: ImageAttachment[] = Array.isArray(images) ? images : [];
    const fl: FileAttachment[] = Array.isArray(files) ? files : [];
    if (!text.trim() && imgs.length === 0 && fl.length === 0) return;

    if (creatingSession) {
      // A session is being created from the draft right now; this message gets queued behind the first one.
      const createdId = await creatingSession.catch(() => null);
      if (!createdId) return;
      enqueue(createdId, text, imgs, fl);
      return;
    }

    const s = get();
    const activeId = s.activeSessionId;
    if (activeId) {
      if (s.connectionLost) {
        // Nothing reaches the server right now: queue it; it is sent after reconnecting once the session is idle.
        enqueue(activeId, text, imgs, fl);
        if (!s.runtime[activeId]?.running) pendingDequeue.add(activeId);
        get().addToast('info', 'Not connected to the server. Your message is queued and will be sent when the connection is back.');
        return;
      }
      if (s.runtime[activeId]?.running || pendingSend.has(activeId)) {
        enqueue(activeId, text, imgs, fl);
        return;
      }
      const session = s.sessionsById[activeId];
      const summary = s.sessions.find((x) => x.id === activeId);
      const mode = session?.mode ?? summary?.mode ?? s.mode;
      const workspace = session ? session.workspace : (summary?.workspace ?? null);
      if (mode === 'code' && !workspace) {
        set({ ui: { ...get().ui, workspacePickerOpen: true } });
        get().addToast('info', 'Choose a project folder first.');
        return;
      }
      if (session && !session.settings.model) {
        get().addToast('info', 'Choose a model first.');
        return;
      }
      pendingSend.add(activeId);
      socket.send({ type: 'send', sessionId: activeId, text, ...(imgs.length > 0 ? { images: imgs } : {}), ...(fl.length > 0 ? { files: fl } : {}) });
      return;
    }

    const mode = s.mode;
    const draft = s.drafts[mode];
    if (mode === 'code' && !draft.workspace) {
      set({ ui: { ...s.ui, workspacePickerOpen: true } });
      get().addToast('info', 'Choose a project folder first.');
      return;
    }
    if (!draft.settings.model) {
      get().addToast(
        'info',
        s.models.length > 0 ? 'Choose a model first.' : 'No models available. Is Ollama running?',
      );
      return;
    }

    const creation = (async (): Promise<string | null> => {
      try {
        const session = await api.createSession({
          mode,
          workspace: mode === 'code' ? draft.workspace : null,
          settings: draft.settings,
        });
        set((st) => ({
          sessionsById: { ...st.sessionsById, [session.id]: session },
          sessions: upsertListed(st.sessions, toSummary(session)),
        }));
        return session.id;
      } catch (err) {
        get().addToast('error', `Couldn't start a new ${mode === 'code' ? 'session' : 'chat'}: ${errorMessage(err)}`);
        return null;
      }
    })();
    creatingSession = creation;
    let id: string | null;
    try {
      id = await creation;
    } finally {
      creatingSession = null;
    }
    if (!id) return;

    lastActiveByMode[mode] = id;
    const now = get();
    if (now.activeSessionId === null && now.mode === mode) {
      set({ activeSessionId: id });
      writeHash(mode, id, true);
    }
    socket.send({ type: 'subscribe', sessionId: id });
    pendingSend.add(id);
    socket.send({ type: 'send', sessionId: id, text, ...(imgs.length > 0 ? { images: imgs } : {}), ...(fl.length > 0 ? { files: fl } : {}) });
  },

  abort() {
    const s = get();
    const id = s.activeSessionId;
    if (!id) return;
    if (!s.runtime[id]?.running && !pendingSend.has(id)) return;
    if (s.connectionLost) {
      // The server can't confirm anything now: reset locally right away (SPEC-PHASE3 §1.4). The abort is still
      // delivered on reconnect in case the server kept running this session.
      socket.send({ type: 'abort', sessionId: id });
      stopRunWhileDisconnected(id);
      return;
    }
    const now = Date.now();
    const previous = lastAbortAt.get(id);
    lastAbortAt.set(id, now);
    if (previous !== undefined && now - previous <= DOUBLE_STOP_MS) {
      // Esc pressed twice (or abort requested twice) in quick succession → force stop.
      get().forceStop();
      return;
    }
    socket.send({ type: 'abort', sessionId: id });
    if (s.stopRequestedAt[id] === undefined) {
      set((st) => ({ stopRequestedAt: { ...st.stopRequestedAt, [id]: now } }));
    }
  },

  forceStop() {
    const s = get();
    const id = s.activeSessionId;
    if (!id) return;
    // Always sent (the server ignores it when nothing runs), so a run that is stuck server-side can still be ended.
    socket.send({ type: 'force_stop', sessionId: id });
    lastAbortAt.delete(id);
    if (!s.runtime[id]?.running && !pendingSend.has(id)) return;
    if (s.connectionLost) {
      stopRunWhileDisconnected(id);
      return;
    }
    if (s.stopRequestedAt[id] === undefined) {
      set((st) => ({ stopRequestedAt: { ...st.stopRequestedAt, [id]: Date.now() } }));
    }
    scheduleForceStopCheck(id);
  },

  respondPermission(decision: PermissionDecision, feedback?: string) {
    const s = get();
    const id = s.activeSessionId;
    if (!id) return;
    const rt = s.runtime[id];
    const req = rt?.pendingPermission;
    if (!rt || !req) return;
    const trimmed = feedback?.trim();
    socket.send({
      type: 'permission_response',
      sessionId: req.sessionId,
      requestId: req.requestId,
      decision,
      ...(trimmed ? { feedback: trimmed } : {}),
    });
    set((st) => ({
      runtime: {
        ...st.runtime,
        [id]: { ...rt, pendingPermission: null, status: rt.status === 'waiting_permission' ? 'running_tool' : rt.status },
      },
    }));
  },

  respondQuestion(answer: string) {
    const s = get();
    const id = s.activeSessionId;
    if (!id) return;
    const rt = s.runtime[id];
    const req = rt?.pendingQuestion;
    if (!rt || !req) return;
    socket.send({ type: 'question_response', sessionId: req.sessionId, requestId: req.requestId, answer });
    set((st) => ({
      runtime: {
        ...st.runtime,
        [id]: { ...rt, pendingQuestion: null, status: rt.status === 'waiting_answer' ? 'running_tool' : rt.status },
      },
    }));
  },

  async renameSession(id, title) {
    const next = title.replace(/\s+/g, ' ').trim().slice(0, 200);
    if (!next) return;
    const s = get();
    const summary = s.sessions.find((x) => x.id === id);
    const loaded = s.sessionsById[id];
    const previous = loaded?.title ?? summary?.title;
    if (previous === undefined || previous === next) return;
    applyTitle(id, next);
    try {
      const updated = await api.updateSession(id, { title: next });
      mergeSessionMeta(updated);
    } catch (err) {
      if ((get().sessionsById[id]?.title ?? get().sessions.find((x) => x.id === id)?.title) === next) {
        applyTitle(id, previous);
      }
      get().addToast('error', `Couldn't rename: ${errorMessage(err)}`);
    }
  },

  async deleteSession(id) {
    try {
      await api.deleteSession(id);
    } catch (err) {
      if (err instanceof ApiError && err.status === 404) {
        removeSessionLocal(id);
        return;
      }
      get().addToast('error', `Couldn't delete: ${errorMessage(err)}`);
      return;
    }
    removeSessionLocal(id);
  },

  async clearSession() {
    const s = get();
    const id = s.activeSessionId;
    if (!id) return;
    if (s.runtime[id]?.running) {
      get().addToast('warning', 'Stop the current run before clearing the conversation.');
      return;
    }
    try {
      const updated = await api.clearSession(id);
      replaceSession(updated);
    } catch (err) {
      get().addToast('error', `Couldn't clear the conversation: ${errorMessage(err)}`);
    }
  },

  async compactSession() {
    const s = get();
    const id = s.activeSessionId;
    if (!id) return;
    if (s.runtime[id]?.running) {
      get().addToast('warning', 'Stop the current run before compacting the conversation.');
      return;
    }
    try {
      const updated = await api.compactSession(id);
      replaceSession(updated);
    } catch (err) {
      get().addToast('error', `Couldn't compact the conversation: ${errorMessage(err)}`);
    }
  },

  async updateSessionSettings(patch) {
    const s = get();
    const session = selectActiveSession(s);
    const current = session ? session.settings : s.drafts[s.mode].settings;
    const next = computeNextSettings(current, patch, s.models, s.settings);
    if (settingsEqual(current, next)) return;

    if (!session) {
      const mode = s.mode;
      set((st) => ({ drafts: { ...st.drafts, [mode]: { ...st.drafts[mode], settings: next } } }));
      return;
    }

    const id = session.id;
    patchLoadedSession(id, (sess) => ({ ...sess, settings: next }));
    try {
      const updated = await api.updateSession(id, { settings: settingsDiff(current, next) });
      mergeSessionMeta(updated);
    } catch (err) {
      const latest = get().sessionsById[id];
      if (latest && latest.settings === next) patchLoadedSession(id, (sess) => ({ ...sess, settings: current }));
      get().addToast('error', `Couldn't update session settings: ${errorMessage(err)}`);
    }
  },

  async setWorkspace(path) {
    const requested = path.trim();
    if (!requested) return;
    const s = get();
    const session = selectActiveSession(s);
    let finalPath = requested;

    if (session) {
      if (samePath(session.workspace, requested)) {
        finalPath = session.workspace ?? requested;
      } else {
        if (s.runtime[session.id]?.running) {
          get().addToast('warning', "The project folder can't be changed while a run is active.");
          return;
        }
        try {
          const updated = await api.updateSession(session.id, { workspace: requested });
          mergeSessionMeta(updated);
          finalPath = updated.workspace ?? requested;
        } catch (err) {
          get().addToast('error', errorMessage(err));
          return;
        }
      }
    } else {
      try {
        const listing = await api.browse(requested);
        finalPath = listing.path || requested;
      } catch (err) {
        get().addToast('error', `Can't open that folder: ${errorMessage(err)}`);
        return;
      }
      const mode = get().mode;
      set((st) => ({ drafts: { ...st.drafts, [mode]: { ...st.drafts[mode], workspace: finalPath } } }));
    }

    set((st) => ({ ui: { ...st.ui, workspacePickerOpen: false } }));
    const settings = get().settings;
    if (settings) {
      const recent = recentWithPath(settings.recentWorkspaces ?? [], finalPath);
      const same =
        recent.length === settings.recentWorkspaces.length && recent.every((p, i) => p === settings.recentWorkspaces[i]);
      if (!same) await get().updateSettings({ recentWorkspaces: recent });
    }
  },

  removeQueued(sessionId, index) {
    set((st) => {
      const list = st.queued[sessionId];
      if (!list || index < 0 || index >= list.length) return st;
      const nextList = list.filter((_, i) => i !== index);
      return {
        queued: nextList.length > 0 ? { ...st.queued, [sessionId]: nextList } : omitKey(st.queued, sessionId),
      };
    });
  },

  async refreshModels() {
    await Promise.all([refreshStatus(), loadModels(true, false)]);
  },

  async updateSettings(patch) {
    const prev = get().settings;
    if (prev) set({ settings: { ...prev, ...patch } });
    if (patch.theme && isThemePref(patch.theme)) applyTheme(patch.theme);
    try {
      const saved = await api.putSettings(patch);
      set((st) => {
        const touchesDefaults =
          'defaultChatModel' in patch ||
          'defaultCodeModel' in patch ||
          'defaultEffort' in patch ||
          'defaultContextWindow' in patch ||
          'defaultPermissionMode' in patch;
        if (!touchesDefaults) return { settings: saved };
        return {
          settings: saved,
          drafts: {
            chat: { ...st.drafts.chat, settings: buildDraftSettings('chat', saved, st.models) },
            code: { ...st.drafts.code, settings: buildDraftSettings('code', saved, st.models) },
          },
        };
      });
      applyTheme(saved.theme);
      if (patch.ollamaUrl !== undefined && patch.ollamaUrl !== prev?.ollamaUrl) {
        await Promise.all([refreshStatus(), loadModels(true, true)]);
      }
    } catch (err) {
      get().addToast('error', `Couldn't save settings: ${errorMessage(err)}`);
      try {
        const fresh = await api.getSettings();
        set({ settings: fresh });
        applyTheme(fresh.theme);
      } catch {
        if (prev) {
          set({ settings: prev });
          applyTheme(prev.theme);
        }
      }
    }
  },

  async stopProcess(id) {
    try {
      const info = await api.stopProcess(id);
      set((st) => ({ processes: st.processes.map((p) => (p.id === id ? info : p)) }));
    } catch (err) {
      get().addToast('error', `Couldn't stop the process: ${errorMessage(err)}`);
    }
  },

  async fetchProcessOutput(id) {
    const res = await api.processOutput(id, 500);
    return typeof res?.output === 'string' ? res.output : '';
  },

  setRightPanel(tab) {
    const ui = get().ui;
    if (ui.rightPanel === tab) return;
    set({ ui: { ...ui, rightPanel: tab } });
    lsSet(LS_PANEL, tab);
  },

  toggleSidebar() {
    const ui = get().ui;
    const collapsed = !ui.sidebarCollapsed;
    set({ ui: { ...ui, sidebarCollapsed: collapsed } });
    if (!isNarrow()) lsSet(LS_SIDEBAR, collapsed ? '1' : '0');
  },

  setSettingsOpen(open) {
    const ui = get().ui;
    if (ui.settingsOpen !== open) set({ ui: { ...ui, settingsOpen: open } });
  },

  setWorkspacePickerOpen(open) {
    const ui = get().ui;
    if (ui.workspacePickerOpen !== open) set({ ui: { ...ui, workspacePickerOpen: open } });
  },

  addToast(level, message) {
    const text = (message ?? '').toString().trim() || 'Something went wrong.';
    set((st) => {
      const rest = st.toasts.filter((t) => !(t.message === text && t.level === level));
      const toast: Toast = { id: toastId(), level, message: text };
      const next = [...rest, toast];
      return { toasts: next.length > MAX_TOASTS ? next.slice(next.length - MAX_TOASTS) : next };
    });
  },

  dismissToast(id) {
    set((st) => {
      if (!st.toasts.some((t) => t.id === id)) return st;
      return { toasts: st.toasts.filter((t) => t.id !== id) };
    });
  },

  setKnowledgeInbox(count) {
    set((st) => (st.knowledgeInbox === count ? st : { knowledgeInbox: Math.max(0, count) }));
  },
}));

// `section` mirrors `mode`: any mode change (sidebar, session selection, hash route) shows that conversation section.
useApp.subscribe((state, prev) => {
  if (state.mode !== prev.mode && state.section !== state.mode) {
    useApp.setState({ section: state.mode }); // re-enters this listener, which persists the section
    return;
  }
  if (state.section !== prev.section) lsSet(LS_SECTION, state.section);
});

// ───────────────────────────── section routes ─────────────────────────────

/** The route of what is currently shown (section + selected session / run / job / dataset). */
export function currentRoute(s: AppState = get()): AppRoute {
  const r = useSectionRoute.getState();
  switch (s.section) {
    case 'reinforce':
      return { section: 'reinforce', runId: r.reinforceRunId };
    case 'train':
      return {
        section: 'train',
        view: r.trainView,
        id: r.trainView === 'jobs' || r.trainView === 'datasets' ? r.trainItemId : null,
      };
    default:
      return { section: s.section, sessionId: s.activeSessionId };
  }
}

function setSectionRoute(patch: Partial<SectionRouteState>): void {
  const current = useSectionRoute.getState();
  const changed = (Object.keys(patch) as (keyof SectionRouteState)[]).some((k) => current[k] !== patch[k]);
  if (changed) useSectionRoute.setState(patch);
}

function applyFeatureRoute(route: FeatureRoute): void {
  if (route.section === 'reinforce') setSectionRoute({ reinforceRunId: route.runId });
  else if (route.section === 'train') setSectionRoute({ trainView: route.view, trainItemId: route.id });
  if (get().section !== route.section) set({ section: route.section });
}

/** Show the Reinforce section with `runId` selected (null = home / new-run form) and write `#/reinforce[/runId]`. */
export function openReinforceRun(runId: string | null, opts: { replace?: boolean } = {}): void {
  applyFeatureRoute({ section: 'reinforce', runId });
  writeRoute(currentRoute(), opts.replace);
}

/**
 * Show a Train sub-view and write its hash: 'overview' → `#/train`, 'jobs' → `#/train/jobs[/id]`,
 * 'datasets' → `#/train/datasets[/id]`, 'compare' → `#/train/compare` (ids only apply to jobs/datasets).
 */
export function openTrainView(view: TrainRouteView, id: string | null = null, opts: { replace?: boolean } = {}): void {
  applyFeatureRoute({ section: 'train', view, id: view === 'jobs' || view === 'datasets' ? id : null });
  writeRoute(currentRoute(), opts.replace);
}

// ───────────────────────────── internals ─────────────────────────────

function get(): AppState {
  return useApp.getState();
}

function set(partial: Partial<AppState> | ((s: AppState) => Partial<AppState> | AppState)): void {
  useApp.setState(partial);
}

function bumpRuntimeSeq(sessionId: string): void {
  runtimeSeq.set(sessionId, (runtimeSeq.get(sessionId) ?? 0) + 1);
}

/** Removes and returns the tool call ids that streamed live output for a session. */
function takeToolCallIds(sessionId: string): Set<string> | undefined {
  const ids = toolCallsBySession.get(sessionId);
  toolCallsBySession.delete(sessionId);
  return ids;
}

function omitKeys<T>(record: Record<string, T>, keys: Set<string> | undefined): Record<string, T> {
  if (!keys || keys.size === 0) return record;
  let next: Record<string, T> | null = null;
  for (const key of keys) {
    if (!(key in record)) continue;
    next ??= { ...record };
    delete next[key];
  }
  return next ?? record;
}

function clearForceStopCheck(sessionId: string): void {
  const timer = forceStopChecks.get(sessionId);
  if (timer === undefined) return;
  clearTimeout(timer);
  forceStopChecks.delete(sessionId);
}

function isRunLocallyActive(sessionId: string): boolean {
  return !!get().runtime[sessionId]?.running || pendingSend.has(sessionId);
}

/** Local end of a run (run_finished, or a reset without the server): idle runtime, no live output, no stop UI. */
function finishRunLocally(sessionId: string): void {
  pendingSend.delete(sessionId);
  lastAbortAt.delete(sessionId);
  clearForceStopCheck(sessionId);
  const ids = takeToolCallIds(sessionId);
  set((s) => {
    const liveToolOutput = omitKeys(s.liveToolOutput, ids);
    const rt = s.runtime[sessionId];
    const runtime =
      rt && (rt.running || rt.pendingPermission || rt.pendingQuestion)
        ? { ...s.runtime, [sessionId]: idleRuntime(sessionId) }
        : s.runtime;
    const stopRequestedAt = omitKey(s.stopRequestedAt, sessionId);
    if (liveToolOutput === s.liveToolOutput && runtime === s.runtime && stopRequestedAt === s.stopRequestedAt) return s;
    return { liveToolOutput, runtime, stopRequestedAt };
  });
}

/** Stop pressed while the server connection is lost: the run is reset locally at once. */
function stopRunWhileDisconnected(sessionId: string): void {
  stoppedWhileDisconnected.add(sessionId);
  pendingDequeue.delete(sessionId);
  bumpRuntimeSeq(sessionId);
  finishRunLocally(sessionId);
}

/** Runtime snapshot from REST (GET /api/sessions/:id/state). Leaves pendingSend alone (a send may be in flight). */
function applyRuntimeSnapshot(state: SessionRuntimeState): void {
  const id = state.sessionId;
  if (deletedSessionIds.has(id)) return;
  if (state.running) {
    set((s) => ({ runtime: { ...s.runtime, [id]: state } }));
    return;
  }
  // The run ended while no events reached us (e.g. a missed run_finished): clear its live output and stop UI.
  lastAbortAt.delete(id);
  clearForceStopCheck(id);
  const ids = takeToolCallIds(id);
  set((s) => ({
    runtime: { ...s.runtime, [id]: state },
    liveToolOutput: omitKeys(s.liveToolOutput, ids),
    stopRequestedAt: omitKey(s.stopRequestedAt, id),
  }));
}

function scheduleForceStopCheck(sessionId: string): void {
  clearForceStopCheck(sessionId);
  forceStopChecks.set(
    sessionId,
    setTimeout(() => {
      forceStopChecks.delete(sessionId);
      void confirmForceStop(sessionId);
    }, FORCE_STOP_CONFIRM_MS),
  );
}

/** The run still looks active a while after force_stop: ask the server; if it can't answer, reset locally. */
async function confirmForceStop(sessionId: string): Promise<void> {
  if (deletedSessionIds.has(sessionId) || !isRunLocallyActive(sessionId)) return;
  const seq = runtimeSeq.get(sessionId) ?? 0;
  let state: SessionRuntimeState;
  try {
    state = await api.getSessionState(sessionId);
  } catch (err) {
    if (deletedSessionIds.has(sessionId) || !isRunLocallyActive(sessionId)) return;
    bumpRuntimeSeq(sessionId);
    finishRunLocally(sessionId);
    if (!(err instanceof ApiError && err.status === 404)) {
      get().addToast(
        'warning',
        `Couldn't confirm the stop with the server (${errorMessage(err)}). The run is shown as stopped here.`,
      );
    }
    return;
  }
  if ((runtimeSeq.get(sessionId) ?? 0) !== seq || !state || state.sessionId !== sessionId) return;
  if (!state.running) pendingSend.delete(sessionId);
  applyRuntimeSnapshot(state);
  if (state.running) get().addToast('warning', "The server hasn't confirmed the stop yet. Try Force stop again.");
}

function armConnectionLostTimer(): void {
  if (connectionLostTimer !== null) return;
  const s = get();
  if (s.connected || s.connectionLost) return;
  connectionLostTimer = setTimeout(() => {
    connectionLostTimer = null;
    const st = get();
    if (!st.connected && !st.connectionLost) set({ connectionLost: true });
  }, CONNECTION_LOST_AFTER_MS);
}

function disarmConnectionLostTimer(): void {
  if (connectionLostTimer === null) return;
  clearTimeout(connectionLostTimer);
  connectionLostTimer = null;
}

function enqueue(sessionId: string, text: string, images: ImageAttachment[], files: FileAttachment[] = []): void {
  set((st) => ({
    queued: { ...st.queued, [sessionId]: [...(st.queued[sessionId] ?? []), { text, images, ...(files.length ? { files } : {}) }] },
  }));
}

function patchLoadedSession(id: string, fn: (session: Session) => Session): void {
  set((st) => {
    const session = st.sessionsById[id];
    if (!session) return st;
    const next = fn(session);
    if (next === session) return st;
    return { sessionsById: { ...st.sessionsById, [id]: next } };
  });
}

function applyTitle(id: string, title: string): void {
  set((st) => {
    const loaded = st.sessionsById[id];
    const idx = st.sessions.findIndex((x) => x.id === id);
    const sessions =
      idx >= 0 && st.sessions[idx].title !== title
        ? st.sessions.map((x, i) => (i === idx ? { ...x, title } : x))
        : st.sessions;
    const sessionsById =
      loaded && loaded.title !== title ? { ...st.sessionsById, [id]: { ...loaded, title } } : st.sessionsById;
    if (sessions === st.sessions && sessionsById === st.sessionsById) return st;
    return { sessions, sessionsById };
  });
}

/** Take metadata from a server copy but keep live message state (events are fresher than a PATCH response). */
function mergeSessionMeta(updated: Session): void {
  if (deletedSessionIds.has(updated.id)) return;
  set((st) => {
    const loaded = st.sessionsById[updated.id];
    const merged: Session = loaded
      ? {
          ...loaded,
          title: updated.title,
          workspace: updated.workspace,
          settings: settingsEqual(loaded.settings, updated.settings) ? loaded.settings : updated.settings,
          allowRules: updated.allowRules,
          updatedAt: updated.updatedAt,
        }
      : updated;
    return {
      sessionsById: loaded ? { ...st.sessionsById, [updated.id]: merged } : st.sessionsById,
      sessions: upsertListed(st.sessions, toSummary(merged)),
    };
  });
}

/** Full replacement (clear / compact responses) */
function replaceSession(updated: Session): void {
  if (deletedSessionIds.has(updated.id)) return;
  set((st) => ({
    sessionsById: { ...st.sessionsById, [updated.id]: updated },
    sessions: upsertListed(st.sessions, toSummary(updated)),
  }));
}

function removeSessionLocal(id: string): void {
  deletedSessionIds.add(id);
  pendingSend.delete(id);
  eventBuffers.delete(id);
  lastAbortAt.delete(id);
  clearForceStopCheck(id);
  runtimeSeq.delete(id);
  stoppedWhileDisconnected.delete(id);
  pendingDequeue.delete(id);
  const toolIds = takeToolCallIds(id);
  for (const m of ['chat', 'code'] as const) {
    if (lastActiveByMode[m] === id) lastActiveByMode[m] = null;
  }
  const s = get();
  const wasActive = s.activeSessionId === id;
  set({
    sessions: s.sessions.some((x) => x.id === id) ? s.sessions.filter((x) => x.id !== id) : s.sessions,
    sessionsById: omitKey(s.sessionsById, id),
    runtime: omitKey(s.runtime, id),
    queued: omitKey(s.queued, id),
    stopRequestedAt: omitKey(s.stopRequestedAt, id),
    liveToolOutput: omitKeys(s.liveToolOutput, toolIds),
    activeSessionId: wasActive ? null : s.activeSessionId,
  });
  if (wasActive) writeHash(s.mode, null, true);
}

function loadSession(id: string): Promise<boolean> {
  const existing = loadingSessions.get(id);
  if (existing) return existing;
  eventBuffers.set(id, []);
  const promise = api
    .getSession(id)
    .then(
      (session) => {
        const buffered = eventBuffers.get(id) ?? [];
        eventBuffers.delete(id);
        if (deletedSessionIds.has(id)) return false;
        set((st) => ({
          sessionsById: { ...st.sessionsById, [id]: session },
          sessions: upsertListed(st.sessions, toSummary(session)),
        }));
        for (const ev of buffered) handleServerEvent(ev);
        return true;
      },
      (err: unknown) => {
        eventBuffers.delete(id);
        if (err instanceof ApiError && err.status === 404) {
          removeSessionLocal(id);
          get().addToast('error', 'That conversation no longer exists.');
        } else {
          get().addToast('error', `Couldn't open the conversation: ${errorMessage(err)}`);
        }
        return false;
      },
    )
    .finally(() => {
      loadingSessions.delete(id);
    });
  loadingSessions.set(id, promise);
  return promise;
}

function applyTheme(pref: GlobalSettings['theme']): void {
  const resolved = resolveTheme(pref);
  if (hasDocument) document.documentElement.setAttribute('data-theme', resolved);
  lsSet(LS_THEME, pref);
  const ui = get().ui;
  if (ui.resolvedTheme !== resolved) set({ ui: { ...ui, resolvedTheme: resolved } });
}

function statusEqual(a: OllamaStatus | null, b: OllamaStatus): boolean {
  return !!a && a.ok === b.ok && a.url === b.url && a.version === b.version && a.error === b.error;
}

async function refreshStatus(): Promise<OllamaStatus | null> {
  try {
    const status = await api.status();
    const prev = get().ollama;
    // Models first, so the UI never sees "Ollama is up" with an empty model list (the setup banner would flash).
    if (status.ok && (!prev?.ok || get().models.length === 0)) await loadModels(false, true);
    if (!statusEqual(get().ollama, status)) set({ ollama: status });
    return status;
  } catch (err) {
    const s = get();
    const status: OllamaStatus = {
      ok: false,
      url: s.settings?.ollamaUrl ?? s.ollama?.url ?? '',
      version: null,
      error: errorMessage(err),
    };
    if (!statusEqual(s.ollama, status)) set({ ollama: status });
    return null;
  }
}

async function loadModels(refresh: boolean, silent: boolean): Promise<boolean> {
  try {
    const models = await api.models(refresh);
    set((st) => ({ models, drafts: reconcileDrafts(st.drafts, st.settings, models) }));
    return true;
  } catch (err) {
    if (!silent) get().addToast('error', errorMessage(err));
    return false;
  }
}

async function loadAll(): Promise<void> {
  const [statusR, settingsR, sessionsR, modelsR, processesR, envR] = await Promise.allSettled([
    api.status(),
    api.getSettings(),
    api.listSessions(),
    api.models(),
    api.processes(),
    // the measured VRAM (model-fit hints, default picks); optional — Train may be unavailable
    Promise.resolve().then(() => api.trainingEnv()),
  ]);
  const prev = get();
  const settings = settingsR.status === 'fulfilled' ? settingsR.value : prev.settings;
  const models = modelsR.status === 'fulfilled' && Array.isArray(modelsR.value) ? modelsR.value : prev.models;
  const gpuMemoryGb =
    envR.status === 'fulfilled' && envR.value && typeof envR.value === 'object' && typeof envR.value.gpuMemoryGb === 'number' && envR.value.gpuMemoryGb > 0
      ? envR.value.gpuMemoryGb
      : prev.gpuMemoryGb;
  const sessions =
    sessionsR.status === 'fulfilled' && Array.isArray(sessionsR.value)
      ? sortSummaries(sessionsR.value.filter((x) => !deletedSessionIds.has(x.id) && !x.origin))
      : prev.sessions;
  const ollama: OllamaStatus =
    statusR.status === 'fulfilled'
      ? statusR.value
      : { ok: false, url: settings?.ollamaUrl ?? '', version: null, error: errorMessage(statusR.reason) };
  const drafts = prev.settings
    ? reconcileDrafts(prev.drafts, settings, models, gpuMemoryGb)
    : { chat: buildDraft('chat', settings, models, gpuMemoryGb), code: buildDraft('code', settings, models, gpuMemoryGb) };

  set({
    settings,
    models,
    gpuMemoryGb,
    sessions,
    ollama,
    drafts,
    processes: processesR.status === 'fulfilled' && Array.isArray(processesR.value) ? processesR.value : prev.processes,
  });
  if (settings) applyTheme(settings.theme);
  if (settingsR.status === 'rejected') {
    get().addToast('error', errorMessage(settingsR.reason));
  }
}

async function resyncAfterReconnect(): Promise<void> {
  const s = get();
  const activeId = s.activeSessionId;
  const toSubscribe = new Set<string>();
  for (const rt of Object.values(s.runtime)) if (rt.running) toSubscribe.add(rt.sessionId);
  if (activeId) toSubscribe.add(activeId);
  for (const id of toSubscribe) socket.send({ type: 'subscribe', sessionId: id });

  // Runtime snapshots (SPEC-PHASE3 §1.4) for runs that may have ended while we were away, the active session, and
  // sessions with queued messages (whose run_finished may have been missed).
  const stateIds = new Set<string>(toSubscribe);
  for (const [id, list] of Object.entries(s.queued)) if (list.length > 0) stateIds.add(id);
  const stoppedLocally = new Set(stoppedWhileDisconnected);
  stoppedWhileDisconnected.clear();
  const statesPromise = Promise.all(
    [...stateIds].map(async (id) => {
      const seq = runtimeSeq.get(id) ?? 0;
      try {
        return { id, seq, state: await api.getSessionState(id) };
      } catch {
        return { id, seq, state: null };
      }
    }),
  );

  const activeLoaded = activeId ? !!s.sessionsById[activeId] : false;
  const [sessionsR, activeR] = await Promise.allSettled([
    api.listSessions(),
    activeId && activeLoaded ? api.getSession(activeId) : Promise.resolve(null),
  ]);
  void refreshStatus();

  set((st) => {
    const patch: Partial<AppState> = {};
    if (sessionsR.status === 'fulfilled' && Array.isArray(sessionsR.value)) {
      patch.sessions = sortSummaries(sessionsR.value.filter((x) => !deletedSessionIds.has(x.id) && !x.origin));
    }
    // Loaded sessions other than the active one may have missed events: drop them, they reload on selection.
    const kept: Record<string, Session> = {};
    if (activeId && st.sessionsById[activeId]) {
      kept[activeId] =
        activeR.status === 'fulfilled' && activeR.value && activeR.value.id === activeId
          ? activeR.value
          : st.sessionsById[activeId];
    }
    patch.sessionsById = kept;
    return patch;
  });

  if (activeId && activeR.status === 'rejected' && activeR.reason instanceof ApiError && activeR.reason.status === 404) {
    removeSessionLocal(activeId);
  }

  const states = await statesPromise;
  for (const { id, seq, state } of states) {
    if (!state || state.sessionId !== id || deletedSessionIds.has(id)) continue;
    // A session_state / run_finished that arrived after the request went out is newer than this snapshot.
    if ((runtimeSeq.get(id) ?? 0) === seq) applyRuntimeSnapshot(state);
  }
  for (const { id, state } of states) {
    if (!state || deletedSessionIds.has(id)) continue;
    if (stoppedLocally.has(id) && !pendingDequeue.has(id)) continue;
    if (isRunLocallyActive(id)) continue;
    dequeueAndSend(id);
  }
}

/** WebSocket status listener (exported for tests). */
export function handleSocketStatus(connected: boolean): void {
  const s = get();
  if (s.connected !== connected) set({ connected });
  if (!connected) {
    armConnectionLostTimer();
    return;
  }
  disarmConnectionLostTimer();
  if (s.connectionLost) set({ connectionLost: false });
  if (!s.initialized) return;
  if (!s.settings) {
    void loadAll().then(() => {
      const route = hasWindow ? parseHash(window.location.hash) : { mode: null, sessionId: null };
      const st = get();
      if (route.sessionId && route.sessionId !== st.activeSessionId) void st.selectSession(route.sessionId);
    });
    return;
  }
  void resyncAfterReconnect();
}

/** Hash changed (back/forward, typed URL, links). An empty/unknown hash shows the current section's home. */
function applyRoute(route: AppRoute | null): void {
  const s = get();
  if (!s.initialized) return;
  const target = route ?? homeRoute(s.section);
  if (isConversationRoute(target)) {
    const mode = target.section;
    if (target.sessionId) {
      if (target.sessionId !== s.activeSessionId || s.mode !== mode || s.section !== mode) {
        void s.selectSession(target.sessionId);
      }
      return;
    }
    if (mode !== s.mode || s.activeSessionId !== null || s.section !== mode) {
      lastActiveByMode[mode] = null;
      set({ mode, activeSessionId: null, section: mode });
      lsSet(LS_MODE, mode);
    }
  } else {
    applyFeatureRoute(target);
  }
  // Canonicalize (e.g. `#/train/overview` → `#/train`, unknown → the section home).
  if (hasWindow && window.location.hash !== routeToHash(currentRoute())) writeRoute(currentRoute(), true);
}

function installBrowserListeners(): void {
  if (listenersInstalled || !hasWindow) return;
  listenersInstalled = true;

  window.addEventListener('hashchange', () => applyRoute(parseRoute(window.location.hash)));

  if (typeof window.matchMedia === 'function') {
    try {
      const mq = window.matchMedia('(prefers-color-scheme: dark)');
      mq.addEventListener('change', () => {
        const stored = lsGet(LS_THEME);
        const pref = get().settings?.theme ?? (isThemePref(stored) ? stored : 'dark');
        if (pref === 'system') applyTheme('system');
      });
    } catch {
      // matchMedia listeners unsupported — theme just won't follow the OS live
    }
  }

  let narrow = isNarrow();
  window.addEventListener('resize', () => {
    const nowNarrow = isNarrow();
    if (nowNarrow === narrow) return;
    narrow = nowNarrow;
    const ui = get().ui;
    const collapsed = nowNarrow ? true : lsGet(LS_SIDEBAR) === '1';
    if (ui.sidebarCollapsed !== collapsed) set({ ui: { ...ui, sidebarCollapsed: collapsed } });
  });
}

function startStatusPolling(): void {
  if (statusTimer || !hasWindow) return;
  let tick = 0;
  statusTimer = setInterval(() => {
    tick++;
    const s = get();
    // Every 15 s while Ollama is offline, every 60 s otherwise.
    if (!s.ollama?.ok || tick % 4 === 0) void refreshStatus();
  }, 15_000);
}

// ───────────────────────────── server events ─────────────────────────────

/** Session-scoped events that are buffered while that session's snapshot is loading */
function bufferIfLoading(sessionId: string, event: ServerEvent): boolean {
  const buffer = eventBuffers.get(sessionId);
  if (!buffer) return false;
  if (event.type !== 'message_delta') buffer.push(event);
  return true;
}

export function handleServerEvent(e: ServerEvent): void {
  switch (e.type) {
    case 'session_state': {
      const st = e.state;
      if (!st || typeof st.sessionId !== 'string' || deletedSessionIds.has(st.sessionId)) return;
      const id = st.sessionId;
      pendingSend.delete(id);
      bumpRuntimeSeq(id);
      if (!st.running) {
        lastAbortAt.delete(id);
        clearForceStopCheck(id);
      }
      set((s) =>
        !st.running && id in s.stopRequestedAt
          ? { runtime: { ...s.runtime, [id]: st }, stopRequestedAt: omitKey(s.stopRequestedAt, id) }
          : { runtime: { ...s.runtime, [id]: st } },
      );
      return;
    }

    case 'message_added': {
      if (bufferIfLoading(e.sessionId, e)) return;
      set((s) => {
        const session = s.sessionsById[e.sessionId];
        if (!session || findMessageIndex(session.messages, e.message.id) >= 0) return s;
        return {
          sessionsById: { ...s.sessionsById, [e.sessionId]: { ...session, messages: [...session.messages, e.message] } },
        };
      });
      return;
    }

    case 'message_delta': {
      if (bufferIfLoading(e.sessionId, e)) return;
      if (!e.content && !e.thinking) return;
      set((s) => {
        const session = s.sessionsById[e.sessionId];
        if (!session) return s;
        const idx = findMessageIndex(session.messages, e.messageId);
        if (idx < 0) return s;
        const msg = session.messages[idx];
        if (msg.role !== 'assistant') return s;
        const updated: AssistantMessage = {
          ...msg,
          content: e.content ? msg.content + e.content : msg.content,
          thinking: e.thinking ? msg.thinking + e.thinking : msg.thinking,
        };
        const messages = session.messages.slice();
        messages[idx] = updated;
        return { sessionsById: { ...s.sessionsById, [e.sessionId]: { ...session, messages } } };
      });
      return;
    }

    case 'message_updated': {
      if (bufferIfLoading(e.sessionId, e)) return;
      set((s) => {
        const session = s.sessionsById[e.sessionId];
        if (!session) return s;
        const idx = findMessageIndex(session.messages, e.message.id);
        const messages = session.messages.slice();
        if (idx >= 0) messages[idx] = e.message;
        else messages.push(e.message);
        return { sessionsById: { ...s.sessionsById, [e.sessionId]: { ...session, messages } } };
      });
      return;
    }

    case 'messages_replaced': {
      if (bufferIfLoading(e.sessionId, e)) return;
      set((s) => {
        const session = s.sessionsById[e.sessionId];
        if (!session) return s;
        return { sessionsById: { ...s.sessionsById, [e.sessionId]: { ...session, messages: e.messages } } };
      });
      return;
    }

    case 'tool_output': {
      if (!e.chunk) return;
      let ids = toolCallsBySession.get(e.sessionId);
      if (!ids) {
        ids = new Set();
        toolCallsBySession.set(e.sessionId, ids);
      }
      ids.add(e.toolCallId);
      set((s) => ({
        liveToolOutput: {
          ...s.liveToolOutput,
          [e.toolCallId]: capTail((s.liveToolOutput[e.toolCallId] ?? '') + e.chunk, LIVE_OUTPUT_CAP),
        },
      }));
      return;
    }

    case 'todos_updated': {
      if (bufferIfLoading(e.sessionId, e)) return;
      patchLoadedSession(e.sessionId, (session) => ({ ...session, todos: e.todos }));
      return;
    }

    case 'usage': {
      if (bufferIfLoading(e.sessionId, e)) return;
      patchLoadedSession(e.sessionId, (session) => ({ ...session, lastUsage: e.usage }));
      return;
    }

    case 'run_finished': {
      bumpRuntimeSeq(e.sessionId);
      finishRunLocally(e.sessionId);
      if (e.reason === 'error') {
        get().addToast('error', e.error || 'The run stopped because of an error.');
      }
      if (e.reason === 'completed' || pendingDequeue.has(e.sessionId)) dequeueAndSend(e.sessionId);
      return;
    }

    case 'session_updated': {
      const summary = e.summary;
      if (!summary || deletedSessionIds.has(summary.id)) return;
      set((s) => {
        const sessions = upsertListed(s.sessions, summary);
        const loaded = s.sessionsById[summary.id];
        let sessionsById = s.sessionsById;
        if (
          loaded &&
          (loaded.title !== summary.title ||
            loaded.workspace !== summary.workspace ||
            loaded.settings.model !== summary.model ||
            loaded.updatedAt !== summary.updatedAt)
        ) {
          sessionsById = {
            ...s.sessionsById,
            [summary.id]: {
              ...loaded,
              title: summary.title,
              workspace: summary.workspace,
              updatedAt: summary.updatedAt,
              settings:
                loaded.settings.model === summary.model ? loaded.settings : { ...loaded.settings, model: summary.model },
            },
          };
        }
        if (sessions === s.sessions && sessionsById === s.sessionsById) return s;
        return { sessions, sessionsById };
      });
      return;
    }

    case 'session_deleted': {
      removeSessionLocal(e.sessionId);
      return;
    }

    case 'processes_updated': {
      if (Array.isArray(e.processes)) set({ processes: e.processes });
      return;
    }

    case 'training_env': {
      // the Train section owns the status; the app only keeps the measured VRAM for model-fit hints
      const gb = e.status && typeof e.status === 'object' ? e.status.gpuMemoryGb : null;
      if (typeof gb === 'number' && gb > 0 && gb !== get().gpuMemoryGb) set({ gpuMemoryGb: gb });
      return;
    }

    case 'error': {
      if (e.sessionId) pendingSend.delete(e.sessionId);
      get().addToast('error', e.message);
      return;
    }

    case 'knowledge_inbox': {
      // Cards proposed from a finished session (SPEC-PHASE3 §23.2): badge + a short toast; the panel loads the details
      set((s) => ({ knowledgeInbox: s.knowledgeInbox + e.count }));
      get().addToast('info', `Learned ${e.count} thing${e.count === 1 ? '' : 's'} from the last session — review in the Knowledge panel.`);
      return;
    }

    case 'pong':
    default:
      return;
  }
}

function dequeueAndSend(sessionId: string): void {
  pendingDequeue.delete(sessionId);
  const queue = get().queued[sessionId];
  if (!queue || queue.length === 0) return;
  const [first, ...rest] = queue;
  set((s) => ({ queued: rest.length > 0 ? { ...s.queued, [sessionId]: rest } : omitKey(s.queued, sessionId) }));
  pendingSend.add(sessionId);
  bumpRuntimeSeq(sessionId);
  socket.send({
    type: 'send',
    sessionId,
    text: first.text,
    ...(first.images && first.images.length > 0 ? { images: first.images } : {}),
    ...(first.files && first.files.length > 0 ? { files: first.files } : {}),
  });
}
