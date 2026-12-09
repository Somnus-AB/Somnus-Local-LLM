import type {
  GlobalSettings,
  FileAttachment,
  ImageAttachment,
  Mode,
  ModelInfo,
  OllamaStatus,
  PermissionDecision,
  ProcessInfo,
  Session,
  SessionRuntimeState,
  SessionSettings,
  SessionSummary,
} from '../../shared/protocol';

/**
 * Contract for the web UI store (implemented with zustand in ./store.ts as `useApp`).
 * See SPEC.md §11.3 for semantics and the selector helpers that store.ts must also export, and SPEC-PHASE3.md §3.
 * Feature state (devtools, reinforce, training) lives in its own stores (state/devtoolsStore.ts, reinforceStore.ts,
 * trainingStore.ts), not here.
 */

export interface Toast {
  id: string;
  level: 'info' | 'success' | 'warning' | 'error';
  message: string;
}

export interface DraftSession {
  workspace: string | null;
  settings: SessionSettings;
}

/** Top-level app sections (sidebar switcher). chat/code are the conversation modes. */
export type AppSection = 'chat' | 'code' | 'reinforce' | 'train' | 'pc' | 'library' | 'clean' | 'data' | 'guide';

/** The Processes view lives inside the Terminal tab. 'knowledge' = skills & knowledge cards (SPEC-PHASE3 §23). */
export type RightPanelTab = 'tasks' | 'changes' | 'terminal' | 'browser' | 'knowledge';

export interface QueuedMessage {
  text: string;
  images: ImageAttachment[];
  files?: FileAttachment[];
}

export interface AppState {
  // ───────── data ─────────
  initialized: boolean;
  /** WebSocket connected */
  connected: boolean;
  /** WebSocket has been disconnected for more than 3 s (connection banner) */
  connectionLost: boolean;
  ollama: OllamaStatus | null;
  models: ModelInfo[];
  settings: GlobalSettings | null;
  /** VRAM of the GPU the training environment measured (GB); null = unknown → the 20 GB assumption of shared/modelFit.ts */
  gpuMemoryGb: number | null;
  /** Current top-level section; mirrors `mode` while it is 'chat' or 'code' */
  section: AppSection;
  mode: Mode;
  /** All modes, sorted by updatedAt desc */
  sessions: SessionSummary[];
  /** null => the empty "new session" screen for `mode` */
  activeSessionId: string | null;
  /** Fully loaded sessions */
  sessionsById: Record<string, Session>;
  /** Workspace/settings used by the empty screen before a session exists */
  drafts: Record<Mode, DraftSession>;
  /** Runtime state per session id (from session_state events) */
  runtime: Record<string, SessionRuntimeState>;
  /** sessionId -> time (ms) Stop was clicked for the current run (drives "Stopping…" → "Force stop") */
  stopRequestedAt: Record<string, number>;
  /** toolCallId -> output streamed while the tool is running */
  liveToolOutput: Record<string, string>;
  /** sessionId -> messages typed while a run was active; sent automatically when it completes */
  queued: Record<string, QueuedMessage[]>;
  processes: ProcessInfo[];
  toasts: Toast[];
  /** Knowledge cards waiting in the inbox (badge on the Knowledge tab); bumped by `knowledge_inbox` events */
  knowledgeInbox: number;
  ui: {
    sidebarCollapsed: boolean;
    rightPanel: RightPanelTab | null;
    settingsOpen: boolean;
    workspacePickerOpen: boolean;
    resolvedTheme: 'light' | 'dark';
  };

  // ───────── actions ─────────
  init(): Promise<void>;
  /** Switch section; 'chat' / 'code' also set `mode` */
  setSection(section: AppSection): void;
  setMode(mode: Mode): void;
  /** Show the empty new-session screen for the current mode */
  newSession(): void;
  selectSession(id: string): Promise<void>;
  /** Creates the session from the draft if needed; queues if a run is active */
  sendMessage(text: string, images?: ImageAttachment[], files?: FileAttachment[]): Promise<void>;
  abort(): void;
  /** Sends `force_stop` for the active session (when `abort` did not end the run) */
  forceStop(): void;
  respondPermission(decision: PermissionDecision, feedback?: string): void;
  respondQuestion(answer: string): void;
  renameSession(id: string, title: string): Promise<void>;
  deleteSession(id: string): Promise<void>;
  clearSession(): Promise<void>;
  compactSession(): Promise<void>;
  /** Active session, or the current mode's draft */
  updateSessionSettings(patch: Partial<SessionSettings>): Promise<void>;
  /** Active session, or the current mode's draft. Also records it in recentWorkspaces. */
  setWorkspace(path: string): Promise<void>;
  removeQueued(sessionId: string, index: number): void;
  refreshModels(): Promise<void>;
  updateSettings(patch: Partial<GlobalSettings>): Promise<void>;
  stopProcess(id: string): Promise<void>;
  fetchProcessOutput(id: string): Promise<string>;
  setRightPanel(tab: RightPanelTab | null): void;
  toggleSidebar(): void;
  setSettingsOpen(open: boolean): void;
  setWorkspacePickerOpen(open: boolean): void;
  addToast(level: Toast['level'], message: string): void;
  dismissToast(id: string): void;
  /** Set the inbox badge (the Knowledge panel reports the real count after loading) */
  setKnowledgeInbox(count: number): void;
}
