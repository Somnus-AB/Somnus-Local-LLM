import fs from 'node:fs';
import fsp from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { randomBytes } from 'node:crypto';
import type {
  ChatMessage,
  CreateSessionRequest,
  GlobalSettings,
  ImageDescription,
  ImageRef,
  Mode,
  Session,
  SessionOrigin,
  SessionSettings,
  SessionSummary,
  TodoItem,
  UpdateSessionRequest,
  Usage,
} from '../../shared/protocol';
import {
  EFFORTS,
  MAX_CONTEXT_WINDOW,
  MIN_CONTEXT_WINDOW,
  PERMISSION_MODES,
  quarantineFileSync,
  withFsRetry,
  writeFileAtomic,
} from '../config';
import { HttpError } from '../security';

/**
 * Session persistence (SPEC.md §5.1): one JSON file per session in `<dataDir>/sessions/`, all sessions kept in
 * memory. Saves are debounced and atomic (temp file + fsync + rename with Windows lock retries).
 */

export const SESSION_ID_RE = /^[A-Za-z0-9_-]{1,100}$/;
export const DEFAULT_SAVE_DEBOUNCE_MS = 300;
const RETRY_FAILED_SAVE_MS = 2000;
const MAX_TITLE_CHARS = 200;

export function newSessionId(): string {
  return `s_${Date.now().toString(36)}${randomBytes(5).toString('hex')}`;
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

export function defaultTitle(mode: Mode): string {
  return mode === 'chat' ? 'New chat' : 'New session';
}

// ───────────────────────────── validation helpers ─────────────────────────────

/** Validates a Partial<SessionSettings> from a client. Throws HttpError(400). */
export function validateSessionSettingsPatch(input: unknown): Partial<SessionSettings> {
  if (input === undefined || input === null) return {};
  if (!isPlainObject(input)) throw new HttpError(400, 'settings must be an object.');
  const out: Partial<SessionSettings> = {};
  if (input.model !== undefined) {
    if (typeof input.model !== 'string' || input.model.length > 300) {
      throw new HttpError(400, 'settings.model must be a model name.');
    }
    out.model = input.model.trim();
  }
  if (input.effort !== undefined) {
    if (typeof input.effort !== 'string' || !(EFFORTS as readonly string[]).includes(input.effort)) {
      throw new HttpError(400, `settings.effort must be one of ${EFFORTS.join(', ')}.`);
    }
    out.effort = input.effort as SessionSettings['effort'];
  }
  if (input.contextWindow !== undefined) {
    const v = input.contextWindow;
    if (typeof v !== 'number' || !Number.isInteger(v) || v < MIN_CONTEXT_WINDOW || v > MAX_CONTEXT_WINDOW) {
      throw new HttpError(
        400,
        `settings.contextWindow must be an integer between ${MIN_CONTEXT_WINDOW} and ${MAX_CONTEXT_WINDOW}.`,
      );
    }
    out.contextWindow = v;
  }
  if (input.temperature !== undefined) {
    const v = input.temperature;
    if (v !== null && (typeof v !== 'number' || !Number.isFinite(v) || v < 0 || v > 2)) {
      throw new HttpError(400, 'settings.temperature must be null or a number between 0 and 2.');
    }
    out.temperature = v as number | null;
  }
  if (input.permissionMode !== undefined) {
    const v = input.permissionMode;
    if (typeof v !== 'string' || !(PERMISSION_MODES as readonly string[]).includes(v)) {
      throw new HttpError(400, `settings.permissionMode must be one of ${PERMISSION_MODES.join(', ')}.`);
    }
    out.permissionMode = v as SessionSettings['permissionMode'];
  }
  if (input.libraryIds !== undefined) {
    const v = input.libraryIds;
    if (!Array.isArray(v) || v.length > 10 || !v.every((x) => typeof x === 'string' && /^[a-z0-9-]{8,64}$/.test(x))) {
      throw new HttpError(400, 'settings.libraryIds must be a list of at most 10 Library collection ids.');
    }
    out.libraryIds = [...new Set(v as string[])];
  }
  return out;
}

function expandHome(p: string): string {
  if (p === '~') return os.homedir();
  if (p.startsWith('~/') || p.startsWith('~\\')) return path.join(os.homedir(), p.slice(2));
  return p;
}

/** Resolves a workspace path and checks that it is an existing directory. Throws HttpError(400). */
export function resolveWorkspaceDir(input: unknown): string {
  if (typeof input !== 'string' || !input.trim()) throw new HttpError(400, 'workspace must be a folder path.');
  let p = expandHome(input.trim());
  if (/^[a-zA-Z]:$/.test(p)) p += path.sep; // "C:" alone means "cwd of drive C" to path.resolve
  const resolved = path.resolve(p);
  let stat: fs.Stats;
  try {
    stat = fs.statSync(resolved);
  } catch {
    throw new HttpError(400, `Folder not found: ${resolved}`);
  }
  if (!stat.isDirectory()) throw new HttpError(400, `Not a folder: ${resolved}`);
  return resolved;
}

function normalizeTitle(input: unknown): string {
  if (typeof input !== 'string') throw new HttpError(400, 'title must be a string.');
  const t = input.replace(/\s+/g, ' ').trim();
  if (!t) throw new HttpError(400, 'title cannot be empty.');
  return t.length > MAX_TITLE_CHARS ? t.slice(0, MAX_TITLE_CHARS - 1) + '…' : t;
}

// ───────────────────────────── load-time normalization ─────────────────────────────

const ROLES = new Set(['user', 'assistant', 'tool', 'summary', 'notice']);
const TOOL_STATUSES = new Set(['ok', 'error', 'denied', 'aborted']);
const NOTICE_LEVELS = new Set(['info', 'warning', 'error']);

const str = (v: unknown, d = ''): string => (typeof v === 'string' ? v : d);
const num = (v: unknown, d: number): number => (typeof v === 'number' && Number.isFinite(v) ? v : d);
const numOrNull = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);

function normalizeUsage(v: unknown): Usage | null {
  if (!isPlainObject(v)) return null;
  return {
    promptTokens: num(v.promptTokens, 0),
    completionTokens: num(v.completionTokens, 0),
    contextWindow: num(v.contextWindow, 0),
    tokensPerSecond: numOrNull(v.tokensPerSecond),
  };
}

function isImageRef(v: unknown): v is ImageRef {
  return isPlainObject(v) && typeof v.id === 'string' && typeof v.url === 'string' && typeof v.mimeType === 'string';
}

function isImageDescription(v: unknown): v is ImageDescription {
  return isPlainObject(v) && typeof v.imageId === 'string' && typeof v.model === 'string' && typeof v.text === 'string';
}

/** Validates a session origin (stored files and in-process creation). Returns null for anything unusable. */
export function normalizeOrigin(v: unknown): SessionOrigin | null {
  if (!isPlainObject(v)) return null;
  if (v.kind === 'reinforce') {
    if (typeof v.runId !== 'string' || !v.runId) return null;
    const iteration = num(v.iteration, 0);
    return { kind: 'reinforce', runId: v.runId, iteration: Number.isInteger(iteration) && iteration >= 0 ? iteration : 0 };
  }
  if (v.kind === 'reinforce_operator') {
    if (typeof v.runId !== 'string' || !v.runId) return null;
    return { kind: 'reinforce_operator', runId: v.runId };
  }
  if (v.kind === 'collector') {
    if (typeof v.collectorId !== 'string' || !v.collectorId || typeof v.datasetId !== 'string' || !v.datasetId) return null;
    return { kind: 'collector', collectorId: v.collectorId, datasetId: v.datasetId };
  }
  return null;
}

/** Fills missing fields of a stored message. Returns null for unusable entries. Sets `fixed` for mid-run leftovers. */
function normalizeMessage(raw: unknown, state: { fixed: boolean }): ChatMessage | null {
  if (!isPlainObject(raw) || typeof raw.id !== 'string' || typeof raw.role !== 'string' || !ROLES.has(raw.role)) {
    return null;
  }
  const base = { id: raw.id, createdAt: num(raw.createdAt, 0) };
  switch (raw.role) {
    case 'user':
      return {
        ...base,
        role: 'user',
        content: str(raw.content),
        ...(Array.isArray(raw.images) ? { images: raw.images as never } : {}),
        ...(Array.isArray(raw.imageRefs) ? { imageRefs: raw.imageRefs.filter(isImageRef) } : {}),
        ...(Array.isArray(raw.imageDescriptions)
          ? { imageDescriptions: raw.imageDescriptions.filter(isImageDescription) }
          : {}),
      };
    case 'assistant': {
      let complete = raw.complete === true;
      let aborted = raw.aborted === true;
      if (!complete) {
        // Saved while streaming (crash / hard kill): close it so the conversation stays valid.
        complete = true;
        aborted = true;
        state.fixed = true;
      }
      return {
        ...base,
        role: 'assistant',
        content: str(raw.content),
        thinking: str(raw.thinking),
        toolCalls: Array.isArray(raw.toolCalls)
          ? (raw.toolCalls.filter(
              (c) => isPlainObject(c) && typeof c.id === 'string' && typeof c.name === 'string',
            ) as never)
          : [],
        model: str(raw.model),
        complete,
        thinkingMs: numOrNull(raw.thinkingMs),
        durationMs: numOrNull(raw.durationMs),
        usage: normalizeUsage(raw.usage),
        error: typeof raw.error === 'string' ? raw.error : null,
        aborted,
      };
    }
    case 'tool':
      return {
        ...base,
        role: 'tool',
        toolCallId: str(raw.toolCallId),
        toolName: str(raw.toolName),
        content: str(raw.content),
        status: typeof raw.status === 'string' && TOOL_STATUSES.has(raw.status) ? (raw.status as never) : 'error',
        display: isPlainObject(raw.display) ? (raw.display as never) : null,
        durationMs: num(raw.durationMs, 0),
        ...(Array.isArray(raw.images) ? { images: raw.images.filter(isImageRef) } : {}),
        ...(Array.isArray(raw.imageDescriptions)
          ? { imageDescriptions: raw.imageDescriptions.filter(isImageDescription) }
          : {}),
      };
    case 'summary':
      return { ...base, role: 'summary', content: str(raw.content), replacedCount: num(raw.replacedCount, 0) };
    case 'notice':
      return {
        ...base,
        role: 'notice',
        content: str(raw.content),
        level: typeof raw.level === 'string' && NOTICE_LEVELS.has(raw.level) ? (raw.level as never) : 'info',
      };
    default:
      return null;
  }
}

const FALLBACK_SESSION_SETTINGS: SessionSettings = {
  model: '',
  effort: 'medium',
  contextWindow: 32768,
  temperature: null,
  permissionMode: 'default',
};

function normalizeStoredSettings(raw: unknown): SessionSettings {
  const result: SessionSettings = { ...FALLBACK_SESSION_SETTINGS };
  if (!isPlainObject(raw)) return result;
  // Validate field by field so one bad value doesn't discard the rest.
  for (const key of Object.keys(FALLBACK_SESSION_SETTINGS) as (keyof SessionSettings)[]) {
    if (raw[key] === undefined) continue;
    try {
      Object.assign(result, validateSessionSettingsPatch({ [key]: raw[key] }));
    } catch {
      /* keep fallback */
    }
  }
  return result;
}

/** Parses a stored session file. Throws when the content is not a usable session. */
export function normalizeStoredSession(raw: unknown, id: string, fallbackTime: number): { session: Session; fixed: boolean } {
  if (!isPlainObject(raw)) throw new Error('not an object');
  if (raw.mode !== 'chat' && raw.mode !== 'code') throw new Error('invalid mode');
  if (!Array.isArray(raw.messages)) throw new Error('missing messages');
  const state = { fixed: false };
  const messages: ChatMessage[] = [];
  for (const m of raw.messages) {
    const nm = normalizeMessage(m, state);
    if (nm) messages.push(nm);
  }
  const createdAt = num(raw.createdAt, fallbackTime);
  const session: Session = {
    id,
    mode: raw.mode,
    title: typeof raw.title === 'string' && raw.title.trim() ? raw.title : defaultTitle(raw.mode),
    createdAt,
    updatedAt: num(raw.updatedAt, createdAt),
    workspace: typeof raw.workspace === 'string' && raw.workspace ? raw.workspace : null,
    settings: normalizeStoredSettings(raw.settings),
    messages,
    todos: Array.isArray(raw.todos)
      ? (raw.todos.filter((t) => isPlainObject(t) && typeof t.content === 'string') as TodoItem[])
      : [],
    allowRules: Array.isArray(raw.allowRules) ? raw.allowRules.filter((r): r is string => typeof r === 'string') : [],
    lastUsage: normalizeUsage(raw.lastUsage),
  };
  const origin = normalizeOrigin(raw.origin);
  if (origin) session.origin = origin;
  return { session, fixed: state.fixed };
}

// ───────────────────────────── store ─────────────────────────────

export interface SessionStoreOptions {
  debounceMs?: number;
}

export interface LoadReport {
  loaded: number;
  /** Paths of files that were renamed to *.corrupt */
  corrupt: string[];
  /** Sessions that had in-flight (incomplete) assistant messages and were repaired */
  repaired: number;
}

export class SessionStore {
  readonly dir: string;
  private readonly debounceMs: number;
  private readonly sessions = new Map<string, Session>();
  private readonly timers = new Map<string, NodeJS.Timeout>();
  private readonly dirty = new Set<string>();
  private readonly writes = new Map<string, Promise<void>>();
  private closed = false;

  constructor(dataDir: string, opts: SessionStoreOptions = {}) {
    this.dir = path.join(dataDir, 'sessions');
    this.debounceMs = opts.debounceMs ?? DEFAULT_SAVE_DEBOUNCE_MS;
  }

  private fileFor(id: string): string {
    return path.join(this.dir, `${id}.json`);
  }

  /** Loads every sessions/*.json. Corrupt files are renamed to *.corrupt; mid-run leftovers are repaired. */
  load(): LoadReport {
    const report: LoadReport = { loaded: 0, corrupt: [], repaired: 0 };
    fs.mkdirSync(this.dir, { recursive: true });
    let names: string[];
    try {
      names = fs.readdirSync(this.dir);
    } catch (err) {
      console.error(`[localclaude] could not list ${this.dir}:`, (err as Error).message);
      return report;
    }
    for (const name of names) {
      const full = path.join(this.dir, name);
      if (name.endsWith('.tmp')) {
        // Leftover from an interrupted atomic write — the real file is intact.
        try {
          fs.rmSync(full, { force: true });
        } catch {
          /* ignore */
        }
        continue;
      }
      if (!name.endsWith('.json')) continue;
      const id = name.slice(0, -'.json'.length);
      if (!SESSION_ID_RE.test(id)) continue;
      try {
        const stat = fs.statSync(full);
        if (!stat.isFile()) continue;
        const text = fs.readFileSync(full, 'utf8').replace(/^﻿/, '');
        const { session, fixed } = normalizeStoredSession(JSON.parse(text), id, stat.mtimeMs);
        this.sessions.set(id, session);
        report.loaded++;
        if (fixed) {
          report.repaired++;
          this.save(session, { touch: false });
        }
      } catch (err) {
        const moved = quarantineFileSync(full);
        console.error(
          `[localclaude] skipped corrupt session file ${full}: ${(err as Error).message}` +
            (moved ? ` (renamed to ${path.basename(moved)})` : ''),
        );
        if (moved) report.corrupt.push(moved);
      }
    }
    return report;
  }

  get(id: string): Session | undefined {
    return this.sessions.get(id);
  }

  has(id: string): boolean {
    return this.sessions.has(id);
  }

  ids(): string[] {
    return [...this.sessions.keys()];
  }

  summary(session: Session): SessionSummary {
    return {
      id: session.id,
      mode: session.mode,
      title: session.title,
      createdAt: session.createdAt,
      updatedAt: session.updatedAt,
      workspace: session.workspace,
      model: session.settings.model,
      messageCount: session.messages.length,
      ...(session.origin ? { origin: session.origin } : {}),
      ...(session.settings.libraryIds?.length ? { libraryIds: session.settings.libraryIds } : {}),
    };
  }

  /**
   * All sessions, most recently updated first. Child sessions (with an `origin`: Reinforce builders, data collector
   * builders) are included unless `includeChildren` is false.
   */
  list(opts: { includeChildren?: boolean } = {}): SessionSummary[] {
    const includeChildren = opts.includeChildren !== false;
    return [...this.sessions.values()]
      .filter((s) => includeChildren || !s.origin)
      .map((s) => this.summary(s))
      .sort((a, b) => b.updatedAt - a.updatedAt);
  }

  /**
   * Creates a session from a client request. Throws HttpError(400) on invalid input. `opts.origin` marks a hidden
   * child session (validated; an invalid origin is a programming error and throws).
   */
  create(req: CreateSessionRequest, settings: GlobalSettings, opts: { origin?: SessionOrigin | null } = {}): Session {
    let origin: SessionOrigin | null = null;
    if (opts.origin !== undefined && opts.origin !== null) {
      origin = normalizeOrigin(opts.origin);
      if (!origin) throw new Error('Invalid session origin.');
    }
    if (!isPlainObject(req)) throw new HttpError(400, 'Request body must be a JSON object.');
    const mode = req.mode;
    if (mode !== 'chat' && mode !== 'code') throw new HttpError(400, 'mode must be "chat" or "code".');
    const title = req.title === undefined || req.title === null || req.title === '' ? defaultTitle(mode) : normalizeTitle(req.title);
    const workspace =
      mode === 'code' && req.workspace !== undefined && req.workspace !== null && req.workspace !== ''
        ? resolveWorkspaceDir(req.workspace)
        : null;
    const patch = validateSessionSettingsPatch(req.settings);
    const now = Date.now();
    const session: Session = {
      id: newSessionId(),
      mode,
      title,
      createdAt: now,
      updatedAt: now,
      workspace,
      settings: {
        model: (mode === 'chat' ? settings.defaultChatModel : settings.defaultCodeModel) ?? '',
        effort: settings.defaultEffort,
        contextWindow: settings.defaultContextWindow,
        temperature: null,
        permissionMode: settings.defaultPermissionMode,
        ...patch,
      },
      messages: [],
      todos: [],
      allowRules: [],
      lastUsage: null,
    };
    if (origin) session.origin = origin;
    this.sessions.set(session.id, session);
    this.save(session, { touch: false });
    return session;
  }

  /**
   * Applies an update. All fields are validated before anything changes. Settings are merged IN PLACE so a running
   * agent loop (which holds this object) sees them on its next model call. Throws HttpError 404/400.
   */
  update(id: string, req: UpdateSessionRequest): Session {
    const session = this.sessions.get(id);
    if (!session) throw new HttpError(404, 'Session not found.');
    if (!isPlainObject(req)) throw new HttpError(400, 'Request body must be a JSON object.');
    const title = req.title !== undefined ? normalizeTitle(req.title) : undefined;
    let workspace: string | null | undefined;
    if (req.workspace !== undefined) {
      workspace = req.workspace === null || req.workspace === '' ? null : resolveWorkspaceDir(req.workspace);
    }
    const settingsPatch = req.settings !== undefined ? validateSessionSettingsPatch(req.settings) : undefined;

    if (title !== undefined) session.title = title;
    if (workspace !== undefined) session.workspace = workspace;
    if (settingsPatch) Object.assign(session.settings, settingsPatch);
    this.save(session);
    return session;
  }

  /** Resets messages, todos and usage. */
  clear(id: string): Session {
    const session = this.sessions.get(id);
    if (!session) throw new HttpError(404, 'Session not found.');
    session.messages = [];
    session.todos = [];
    session.lastUsage = null;
    this.save(session);
    return session;
  }

  /**
   * Schedules a debounced atomic save. Ignored for objects that are no longer the stored session (e.g. deleted).
   * `touch` (default true) bumps updatedAt.
   */
  save(session: Session, opts: { touch?: boolean } = {}): void {
    if (this.sessions.get(session.id) !== session) return;
    if (opts.touch !== false) session.updatedAt = Date.now();
    this.dirty.add(session.id);
    this.schedule(session.id, this.debounceMs);
  }

  private schedule(id: string, delayMs: number): void {
    if (this.timers.has(id)) return;
    const timer = setTimeout(() => {
      this.timers.delete(id);
      void this.flush(id);
    }, delayMs);
    timer.unref?.();
    this.timers.set(id, timer);
  }

  /** Writes a session now if it has unsaved changes. Resolves when the write (and any earlier queued write) is done. */
  flush(id: string): Promise<void> {
    const timer = this.timers.get(id);
    if (timer) {
      clearTimeout(timer);
      this.timers.delete(id);
    }
    const previous = this.writes.get(id) ?? Promise.resolve();
    if (!this.dirty.has(id)) return previous;
    this.dirty.delete(id);
    const chain = previous.then(() => this.writeNow(id));
    this.writes.set(id, chain);
    void chain.finally(() => {
      if (this.writes.get(id) === chain) this.writes.delete(id);
    });
    return chain;
  }

  private async writeNow(id: string): Promise<void> {
    const session = this.sessions.get(id);
    if (!session) return;
    let json: string;
    try {
      json = JSON.stringify(session);
    } catch (err) {
      console.error(`[localclaude] could not serialize session ${id}:`, (err as Error).message);
      return;
    }
    try {
      await writeFileAtomic(this.fileFor(id), json);
    } catch (err) {
      console.error(`[localclaude] failed to save session ${id}:`, (err as Error).message);
      if (!this.closed && this.sessions.has(id)) {
        this.dirty.add(id);
        this.schedule(id, RETRY_FAILED_SAVE_MS);
      }
    }
  }

  /** Writes all pending changes and waits for in-flight writes. */
  async flushAll(): Promise<void> {
    const ids = new Set([...this.dirty, ...this.timers.keys(), ...this.writes.keys()]);
    await Promise.allSettled([...ids].map((id) => this.flush(id)));
  }

  /** Flushes everything and stops retrying failed saves. */
  async close(): Promise<void> {
    this.closed = true;
    await this.flushAll();
    for (const t of this.timers.values()) clearTimeout(t);
    this.timers.clear();
  }

  /** Removes a session from memory and disk. Returns false when it doesn't exist. */
  async delete(id: string): Promise<boolean> {
    if (!this.sessions.has(id)) return false;
    this.sessions.delete(id);
    this.dirty.delete(id);
    const timer = this.timers.get(id);
    if (timer) {
      clearTimeout(timer);
      this.timers.delete(id);
    }
    // Let an in-flight write finish first so it can't resurrect the file after we unlink it.
    await (this.writes.get(id) ?? Promise.resolve()).catch(() => {});
    try {
      await withFsRetry(() => fsp.rm(this.fileFor(id), { force: true }));
    } catch (err) {
      console.error(`[localclaude] could not delete session file for ${id}:`, (err as Error).message);
    }
    return true;
  }
}
