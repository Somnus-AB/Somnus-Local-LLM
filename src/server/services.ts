import fs from 'node:fs';
import path from 'node:path';
import type {
  CreateSessionRequest,
  GlobalSettings,
  ModelInfo,
  OllamaStatus,
  Session,
  UpdateSessionRequest,
} from '../shared/protocol';
import { browserManager } from './browser/manager';
import { MAX_RECENT_WORKSPACES, getSettingsStore, samePath, type SettingsStore } from './config';
import { Hub } from './hub';
import { createOllamaClient } from './ollama/client';
import type { OllamaClient } from './ollama/types';
import { ProviderStore } from './providers/store';
import { cloudModels, createRoutedClient } from './providers/router';
import { RunManager } from './runs';
import { HttpError, errorMessage } from './security';
import { distillSession, shouldDistill } from './knowledge/distill';
import { configureKnowledge, KnowledgeStore } from './knowledge/index';
import { globalLearningsFile } from './reinforce/learnings';
import { SessionStore } from './sessions/store';
import { loadDetectedApps } from './skills/detect';
import { configureSkills, installStarterSkills } from './skills/index';
import { terminalManager, type TerminalManager } from './terminals/manager';
import { processManager } from './tools/processes';
import { clearSessionEnv } from './tools/sessionEnv';
import { collectImageIds, deleteImages } from './vision/images';

/**
 * Per-server service container (SPEC.md §2 "services.ts"): settings store, session store, Ollama client, run manager
 * and WebSocket hub. One instance per startServer() call so several servers can coexist in one process (tests).
 * The process, terminal and browser managers are process-wide singletons owned by their modules.
 */

export type ProcessManager = typeof processManager;
export type BrowserManagerInstance = typeof browserManager;

export class TimeoutError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TimeoutError';
  }
}

/** Resolves/rejects like `promise`, or rejects with a TimeoutError after `ms`. */
export function withTimeout<T>(promise: Promise<T>, ms: number, message: string): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => reject(new TimeoutError(message)), ms);
    timer.unref?.();
    promise.then(
      (value) => {
        clearTimeout(timer);
        resolve(value);
      },
      (err) => {
        clearTimeout(timer);
        reject(err);
      },
    );
  });
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

export interface ServicesOptions {
  dataDir: string;
  /** Session save debounce (ms), default 300 */
  saveDebounceMs?: number;
}

export class Services {
  readonly dataDir: string;
  readonly settingsStore: SettingsStore;
  readonly store: SessionStore;
  readonly hub: Hub;
  readonly runs: RunManager;
  readonly processes: ProcessManager;
  readonly terminals: TerminalManager;
  readonly browser: BrowserManagerInstance;
  /** Cloud model providers (Settings → Cloud models) */
  readonly providers: ProviderStore;
  private ollama: OllamaClient | null = null;
  private ollamaUrl: string | null = null;
  /** sessionId → client ids (WebSocket connections) watching that session's browser live view */
  private readonly browserWatchers = new Map<string, Set<string>>();

  constructor(opts: ServicesOptions) {
    this.dataDir = path.resolve(opts.dataDir);
    fs.mkdirSync(this.dataDir, { recursive: true });
    this.settingsStore = getSettingsStore(this.dataDir);
    this.providers = new ProviderStore(this.dataDir);
    this.store = new SessionStore(this.dataDir, { debounceMs: opts.saveDebounceMs });
    this.hub = new Hub();
    this.processes = processManager;
    this.terminals = terminalManager;
    this.browser = browserManager;
    this.runs = new RunManager({
      store: this.store,
      events: this.hub,
      getSettings: () => this.getSettings(),
      getOllama: () => this.getOllama(),
      onRunFinished: (session, outcome) => {
        // Session-end distillation (SPEC-PHASE3 §23.2): propose knowledge cards from a completed Code session, in the background
        if (outcome.reason !== 'completed' || !shouldDistill(this.dataDir, session)) return;
        const model = session.settings.model || this.getSettings().defaultCodeModel || this.getSettings().defaultChatModel;
        if (!model) return;
        distillSession(session, { ollama: this.getOllama(), model, store: new KnowledgeStore(this.dataDir) })
          .then((cards) => {
            if (cards.length > 0) {
              console.log(`[knowledge] ${cards.length} card(s) proposed from session ${session.id}`);
              this.hub.broadcast({ type: 'knowledge_inbox', sessionId: session.id, count: cards.length, titles: cards.map((c) => c.title) });
            }
          })
          .catch((err) => console.warn(`[knowledge] distillation failed: ${errorMessage(err)}`));
      },
    });
    // Skills (SPEC-PHASE3 §23.1): the use_skill tool learns the data dir here; starter skills are installed/updated and
    // the installed apps re-detected on every start. Never fatal.
    configureSkills({ dataDir: this.dataDir });
    try {
      const installed = installStarterSkills(this.dataDir);
      if (installed.length > 0) console.log(`[skills] installed/updated starter skills: ${installed.join(', ')}`);
      loadDetectedApps(this.dataDir, { force: true });
    } catch (err) {
      console.warn(`[skills] setup skipped: ${errorMessage(err)}`);
    }
    // Knowledge (SPEC-PHASE3 §23.2): the search_knowledge/remember tools learn the data dir; old global lessons become cards once.
    configureKnowledge(this.dataDir);
    try {
      const imported = new KnowledgeStore(this.dataDir).importLearnings([{ file: globalLearningsFile(this.dataDir), scope: 'global' }]);
      if (imported > 0) console.log(`[knowledge] imported ${imported} lesson(s) from learnings/GLOBAL.md`);
    } catch (err) {
      console.warn(`[knowledge] import skipped: ${errorMessage(err)}`);
    }
  }

  // ───────── settings & ollama ─────────

  getSettings(): GlobalSettings {
    return this.settingsStore.get();
  }

  /** Validates + saves a settings patch (HttpError 400 on invalid input). A new ollamaUrl recreates the client. */
  updateSettings(patch: unknown): GlobalSettings {
    const next = this.settingsStore.update(patch);
    if (next.ollamaUrl !== this.ollamaUrl) {
      this.ollama = null;
      this.ollamaUrl = null;
    }
    return next;
  }

  getOllama(): OllamaClient {
    const url = this.settingsStore.get().ollamaUrl;
    if (!this.ollama || this.ollamaUrl !== url) {
      this.ollama = createRoutedClient(createOllamaClient(url), this.providers);
      this.ollamaUrl = url;
    }
    return this.ollama;
  }

  async getOllamaStatus(timeoutMs = 4000): Promise<OllamaStatus> {
    let client: OllamaClient;
    try {
      client = this.getOllama();
    } catch (err) {
      return { ok: false, url: this.getSettings().ollamaUrl, version: null, error: errorMessage(err) };
    }
    try {
      const version = await withTimeout(
        Promise.resolve().then(() => client.version()),
        timeoutMs,
        `Ollama at ${client.baseUrl} did not respond within ${Math.round(timeoutMs / 1000)} s.`,
      );
      return { ok: true, url: client.baseUrl, version: String(version), error: null };
    } catch (err) {
      return { ok: false, url: client.baseUrl, version: null, error: errorMessage(err) };
    }
  }

  /** Local Ollama models plus the models of the user's cloud providers (when Ollama is down, the cloud ones alone). */
  async listModels(refresh: boolean, timeoutMs = 60000): Promise<ModelInfo[]> {
    const client = this.getOllama();
    const cloud = cloudModels(this.providers);
    try {
      const local = await withTimeout(
        Promise.resolve().then(() => client.listModels(refresh)),
        timeoutMs,
        `Ollama at ${client.baseUrl} did not respond within ${Math.round(timeoutMs / 1000)} s.`,
      );
      return [...local, ...cloud];
    } catch (err) {
      if (cloud.length) return cloud;
      throw err;
    }
  }

  private pushRecentWorkspace(workspace: string): void {
    try {
      const current = this.getSettings().recentWorkspaces;
      const next = [workspace, ...current.filter((w) => !samePath(w, workspace))].slice(0, MAX_RECENT_WORKSPACES);
      if (next.length === current.length && next.every((w, i) => w === current[i])) return;
      this.settingsStore.update({ recentWorkspaces: next });
    } catch (err) {
      console.error('[localclaude] could not update recent workspaces:', errorMessage(err));
    }
  }

  // ───────── sessions ─────────

  private broadcastSummary(session: Session): void {
    this.hub.broadcast({ type: 'session_updated', summary: this.store.summary(session) });
  }

  requireSession(id: string): Session {
    const session = this.store.get(id);
    if (!session) throw new HttpError(404, 'Session not found.');
    return session;
  }

  createSession(body: unknown): Session {
    const session = this.store.create(body as CreateSessionRequest, this.getSettings());
    if (session.workspace) this.pushRecentWorkspace(session.workspace);
    this.broadcastSummary(session);
    return session;
  }

  updateSession(id: string, body: unknown): Session {
    const session = this.requireSession(id);
    if (!isPlainObject(body)) throw new HttpError(400, 'Request body must be a JSON object.');
    if (body.workspace !== undefined && this.runs.isRunning(id)) {
      const unchanged =
        (body.workspace === null && session.workspace === null) ||
        (typeof body.workspace === 'string' && session.workspace !== null && samePath(body.workspace, session.workspace));
      if (!unchanged) {
        throw new HttpError(409, "Can't change the project folder while the agent is running. Stop it first.");
      }
    }
    const updated = this.store.update(id, body as UpdateSessionRequest);
    if (body.workspace !== undefined && updated.workspace && !updated.origin) this.pushRecentWorkspace(updated.workspace);
    this.broadcastSummary(updated);
    return updated;
  }

  /**
   * Stops a running session (abort, then force stop), stops its background processes, terminals and browser,
   * deletes it and its stored images. False when it doesn't exist.
   */
  async deleteSession(id: string): Promise<boolean> {
    const session = this.store.get(id);
    if (!session) return false;
    if (this.runs.isRunning(id)) {
      this.runs.abort(id);
      if (!(await this.runs.waitForIdle(id, 10000))) this.runs.forceStop(id);
    }
    const cleanup = await Promise.allSettled([
      this.processes.stopAllForSession(id),
      this.terminals.killAllForSession(id),
      this.browser.closeSession(id),
    ]);
    const labels = ['background processes', 'terminals', 'browser'];
    cleanup.forEach((r, i) => {
      if (r.status === 'rejected') console.error(`[localclaude] could not stop the ${labels[i]} of session ${id}:`, errorMessage(r.reason));
    });
    this.browserWatchers.delete(id);
    clearSessionEnv(id);
    const imageIds = collectImageIds(session);
    const deleted = await this.store.delete(id);
    if (!deleted) return false;
    this.hub.broadcast({ type: 'session_deleted', sessionId: id });
    if (imageIds.length) {
      try {
        await deleteImages(imageIds);
      } catch (err) {
        console.error(`[localclaude] could not delete the images of session ${id}:`, errorMessage(err));
      }
    }
    return true;
  }

  clearSession(id: string): Session {
    this.requireSession(id);
    if (this.runs.isRunning(id)) {
      throw new HttpError(409, 'Stop the current response before clearing the conversation.');
    }
    const session = this.store.clear(id);
    this.hub.broadcast({ type: 'messages_replaced', sessionId: id, messages: session.messages });
    this.hub.broadcast({ type: 'todos_updated', sessionId: id, todos: session.todos });
    this.broadcastSummary(session);
    return session;
  }

  async compactSession(id: string): Promise<Session> {
    const session = await this.runs.compact(id);
    if (this.store.get(id) === session) this.broadcastSummary(session);
    return session;
  }

  // ───────── browser live view watchers (per WebSocket connection) ─────────

  /** A client starts/stops watching a session's browser (the screencast runs while anyone watches). */
  watchBrowser(sessionId: string, clientId: string, watching: boolean): void {
    if (!sessionId || !clientId) return;
    let set = this.browserWatchers.get(sessionId);
    if (watching) {
      if (!set) this.browserWatchers.set(sessionId, (set = new Set()));
      set.add(clientId);
    } else if (set) {
      set.delete(clientId);
      if (set.size === 0) this.browserWatchers.delete(sessionId);
    }
    this.browser.setWatching(sessionId, clientId, watching);
  }

  isWatchingBrowser(sessionId: string, clientId: string): boolean {
    return this.browserWatchers.get(sessionId)?.has(clientId) ?? false;
  }

  /** A client disconnected: it stops watching every browser. */
  unwatchBrowserClient(clientId: string): void {
    for (const [sessionId, set] of this.browserWatchers) {
      if (set.delete(clientId) && set.size === 0) this.browserWatchers.delete(sessionId);
    }
    this.browser.unwatchAll(clientId);
  }

  // ───────── lifecycle ─────────

  /**
   * Stops runs, then background processes, terminals and agent browsers (all of them when this is the last server in
   * the process, otherwise only this server's sessions) and flushes sessions.
   */
  async close(opts: { stopAllProcesses: boolean }): Promise<void> {
    await this.runs.abortAll(8000);
    const ids = this.store.ids();
    const tasks: { label: string; run: () => Promise<unknown> }[] = opts.stopAllProcesses
      ? [
          { label: 'background processes', run: () => this.processes.stopAll() },
          { label: 'terminals', run: () => this.terminals.killAll() },
          { label: 'browsers', run: () => this.browser.closeAll() },
        ]
      : [
          { label: 'background processes', run: () => Promise.all(ids.map((id) => this.processes.stopAllForSession(id))) },
          { label: 'terminals', run: () => Promise.all(ids.map((id) => this.terminals.killAllForSession(id))) },
          { label: 'browsers', run: () => Promise.all(ids.map((id) => this.browser.closeSession(id))) },
        ];
    const results = await Promise.allSettled(tasks.map((t) => Promise.resolve().then(t.run)));
    results.forEach((r, i) => {
      if (r.status === 'rejected') console.error(`[localclaude] failed to stop ${tasks[i].label}:`, errorMessage(r.reason));
    });
    this.browserWatchers.clear();
    await this.store.close();
  }
}
