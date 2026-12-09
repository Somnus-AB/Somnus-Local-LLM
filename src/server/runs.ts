import fs from 'node:fs';
import { randomBytes } from 'node:crypto';
import type {
  GlobalSettings,
  FileAttachment,
  ImageAttachment,
  ModelInfo,
  NoticeMessage,
  PermissionDecision,
  PermissionMode,
  PermissionRequest,
  QuestionRequest,
  RunFinishReason,
  RunStatus,
  Session,
  SessionRuntimeState,
  ToolResultMessage,
} from '../shared/protocol';
import type { CompactSession, RunContext, RunInput, RunOutcome, RunSession } from './agent/types';
import type { OllamaClient } from './ollama/types';
import { runSession as agentRunSession } from './agent/loop';
import { compactSession as agentCompactSession } from './agent/context';
import type { EventSink } from './hub';
import { HttpError, errorMessage } from './security';
import type { SessionStore } from './sessions/store';

/**
 * RunManager (SPEC.md §5.2): one active run (agent turn loop or compaction) per session. Builds the RunContext for the
 * agent loop, tracks runtime state, resolves permission/question prompts by requestId, aborts, and guarantees the
 * session never stays "running" once the run ends.
 */

export function abortError(): DOMException {
  return new DOMException('Aborted', 'AbortError');
}

export function isAbortError(err: unknown): boolean {
  if (!err || typeof err !== 'object') return false;
  const e = err as { name?: unknown; code?: unknown };
  return e.name === 'AbortError' || (e.name === 'OllamaError' && e.code === 'aborted');
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function newRequestId(prefix: string): string {
  return `${prefix}_${randomBytes(8).toString('hex')}`;
}

export function idleState(sessionId: string): SessionRuntimeState {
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

function handledRejection<T>(err: unknown): Promise<T> {
  const p = Promise.reject(err) as Promise<T>;
  p.catch(() => {});
  return p;
}

/** The answer every ask_user call of an unattended child session gets (SPEC-PHASE3 §13.1.1). */
export const AUTOPILOT_AUTO_ANSWER = 'Decide yourself and continue with the most sensible option — nobody is watching.';
const UNATTENDED_ORIGINS = new Set<string>(['reinforce', 'reinforce_operator', 'collector']);

/** A hidden session of a Reinforce run or data collector that runs in bypass mode: nobody answers its questions. */
export function isUnattendedSession(session: Pick<Session, 'origin' | 'settings'>): boolean {
  const kind = session.origin?.kind;
  return typeof kind === 'string' && UNATTENDED_ORIGINS.has(kind) && session.settings?.permissionMode === 'bypass';
}

const DECISIONS = new Set<PermissionDecision>(['allow_once', 'allow_always', 'deny']);
const FINISH_REASONS = new Set<RunFinishReason>(['completed', 'aborted', 'error', 'max_turns']);
const MAX_IMAGES = 20;
/** SPEC-PHASE3 §1.2: how long after `abort` a still-running run is force-stopped. */
const FORCE_STOP_DELAY_MS = 2500;
/** Tool result added for a call left unanswered when a run is force-stopped (matches the agent loop's text). */
const ABORTED_TOOL_RESULT = 'Interrupted by the user.';

function newMessageId(): string {
  return `m_${randomBytes(8).toString('hex')}`;
}

/** Validates image attachments from a client; tolerates `data:` URL prefixes. Throws a friendly Error. */
/** At most this many text files per message, each cut to MAX_FILE_CHARS (the model gets the rest via the Library). */
export const MAX_FILES = 10;
export const MAX_FILE_CHARS = 200_000;

export function normalizeFiles(files: unknown): FileAttachment[] {
  if (files === undefined || files === null) return [];
  if (!Array.isArray(files)) throw new Error('Invalid file attachments.');
  if (files.length > MAX_FILES) throw new Error(`Too many files (at most ${MAX_FILES} per message).`);
  return files.map((f, i) => {
    if (!isPlainObject(f) || typeof f.text !== 'string') throw new Error(`File ${i + 1} is invalid.`);
    const name = (typeof f.name === 'string' && f.name.trim() ? f.name.trim() : `file-${i + 1}.txt`).slice(0, 200);
    const truncated = f.text.length > MAX_FILE_CHARS || f.truncated === true;
    const size = typeof f.size === 'number' && Number.isFinite(f.size) && f.size >= 0 ? Math.floor(f.size) : f.text.length;
    return { name, text: f.text.slice(0, MAX_FILE_CHARS), size, ...(truncated ? { truncated: true } : {}) };
  });
}

export function normalizeImages(images: unknown): ImageAttachment[] {
  if (images === undefined || images === null) return [];
  if (!Array.isArray(images)) throw new Error('Invalid image attachments.');
  if (images.length > MAX_IMAGES) throw new Error(`Too many images (at most ${MAX_IMAGES} per message).`);
  return images.map((img, i) => {
    if (!isPlainObject(img) || typeof img.dataBase64 !== 'string') throw new Error(`Image ${i + 1} is invalid.`);
    let data = img.dataBase64.trim();
    let mimeType = typeof img.mimeType === 'string' ? img.mimeType.trim() : '';
    const dataUrl = /^data:([^;,]*)(?:;[^,]*)?,/.exec(data);
    if (dataUrl) {
      if (!mimeType && dataUrl[1]) mimeType = dataUrl[1];
      data = data.slice(dataUrl[0].length);
    }
    data = data.replace(/\s+/g, '');
    if (!data || !/^[A-Za-z0-9+/]+={0,2}$/.test(data)) throw new Error(`Image ${i + 1} is not valid base64 data.`);
    if (!mimeType) mimeType = 'image/png';
    if (!mimeType.startsWith('image/')) throw new Error(`Attachment ${i + 1} is not an image.`);
    const name = typeof img.name === 'string' && img.name.trim() ? img.name.trim().slice(0, 255) : `image-${i + 1}`;
    return { name, mimeType, dataBase64: data };
  });
}

interface Pending<T> {
  requestId: string;
  resolve(value: T): void;
  reject(err: unknown): void;
}

type PermissionAnswer = { decision: PermissionDecision; feedback?: string };

interface ActiveRun {
  sessionId: string;
  kind: 'run' | 'compact';
  controller: AbortController;
  state: SessionRuntimeState;
  permission: Pending<PermissionAnswer> | null;
  question: Pending<string> | null;
  done: Promise<RunOutcome>;
  finished: boolean;
  /**
   * Monotonic per-session run generation. Once a run is finished (normally or via forceStop), the detached agent loop
   * may still be alive; its late events/persists are dropped because they flow through this run's guarded context and
   * `finished` is already true.
   */
  generation: number;
  /** Armed by abort(); force-stops the run if it hasn't finished within FORCE_STOP_DELAY_MS. */
  watchdog: NodeJS.Timeout | null;
  /** Per-run settings overrides (runAndWait maxAgentTurns), layered over the global settings the loop reads. */
  settingsOverride: { maxAgentTurns?: number } | null;
}

export interface RunManagerDeps {
  store: SessionStore;
  events: EventSink;
  getSettings(): GlobalSettings;
  getOllama(): OllamaClient;
  /** Override the agent loop (defaults to agent/loop.ts runSession) */
  runSession?: RunSession;
  /** Override compaction (defaults to agent/context.ts compactSession) */
  compactSession?: CompactSession;
  /** Max time to wait for model info before starting without it (default 10 s) */
  modelLookupTimeoutMs?: number;
  /** How long after abort() a still-running run is force-stopped (default 2500 ms). */
  forceStopDelayMs?: number;
  /** Called once per finished run, after the run_finished event (SPEC-PHASE3 §23.2 distillation). Errors are ignored. */
  onRunFinished?(session: Session, outcome: RunOutcome): void;
}

export class RunManager {
  private readonly runs = new Map<string, ActiveRun>();
  private readonly generations = new Map<string, number>();
  private readonly modelLookupTimeoutMs: number;
  private readonly forceStopDelayMs: number;

  constructor(private readonly deps: RunManagerDeps) {
    this.modelLookupTimeoutMs = deps.modelLookupTimeoutMs ?? 10000;
    this.forceStopDelayMs = deps.forceStopDelayMs ?? FORCE_STOP_DELAY_MS;
  }

  private get store(): SessionStore {
    return this.deps.store;
  }

  isRunning(sessionId: string): boolean {
    return this.runs.has(sessionId);
  }

  activeSessionIds(): string[] {
    return [...this.runs.keys()];
  }

  /** Runtime state snapshot (idle default). */
  getState(sessionId: string): SessionRuntimeState {
    const run = this.runs.get(sessionId);
    return run ? { ...run.state } : idleState(sessionId);
  }

  private emitState(run: ActiveRun): void {
    this.deps.events.broadcast({ type: 'session_state', state: { ...run.state } });
  }

  // ───────────────────────────── start ─────────────────────────────

  /**
   * Validates and starts a run. Throws an Error with a user-facing message when the run can't start; otherwise
   * returns a promise that resolves (never rejects) with the outcome once the run has fully finished.
   */
  start(sessionId: string, input: RunInput): Promise<RunOutcome> {
    return this.beginRun(sessionId, input);
  }

  /**
   * Like `start`, with per-run overrides (SPEC-PHASE3 §1.2). Used by Reinforce to run a builder turn with a bounded
   * step budget and a fixed permission mode. Resolves (never rejects) with the outcome once the run has finished.
   */
  runAndWait(
    sessionId: string,
    input: RunInput,
    opts?: { maxAgentTurns?: number; permissionMode?: PermissionMode },
  ): Promise<RunOutcome> {
    return this.beginRun(sessionId, input, opts);
  }

  private beginRun(
    sessionId: string,
    input: RunInput,
    opts?: { maxAgentTurns?: number; permissionMode?: PermissionMode },
  ): Promise<RunOutcome> {
    const session = this.store.get(sessionId);
    if (!session) throw new Error('Session not found. It may have been deleted.');
    const existing = this.runs.get(sessionId);
    if (existing) {
      throw new Error(
        existing.kind === 'compact'
          ? 'The conversation is being compacted. Try again in a moment.'
          : 'A response is already in progress for this session. Wait for it to finish or stop it first.',
      );
    }
    const text = typeof input?.text === 'string' ? input.text : '';
    const images = normalizeImages(input?.images);
    const files = normalizeFiles(input?.files);
    if (!text.trim() && images.length === 0 && files.length === 0) throw new Error('Type a message first.');
    if (opts?.permissionMode) session.settings.permissionMode = opts.permissionMode;
    if (!session.settings.model) throw new Error('Choose a model first');
    if (session.mode === 'code') {
      if (!session.workspace) throw new Error('Choose a project folder first');
      let isDir = false;
      try {
        isDir = fs.statSync(session.workspace).isDirectory();
      } catch {
        isDir = false;
      }
      if (!isDir) {
        throw new Error(`The project folder no longer exists: ${session.workspace}. Choose another folder.`);
      }
    }

    const run = this.register(sessionId, 'run', 'waiting_model');
    if (opts?.maxAgentTurns !== undefined && Number.isFinite(opts.maxAgentTurns)) {
      run.settingsOverride = { maxAgentTurns: Math.max(1, Math.floor(opts.maxAgentTurns)) };
    }
    run.done = this.execute(run, session, { text, ...(images.length ? { images } : {}), ...(files.length ? { files } : {}) });
    return run.done;
  }

  private register(sessionId: string, kind: ActiveRun['kind'], status: RunStatus): ActiveRun {
    const generation = (this.generations.get(sessionId) ?? 0) + 1;
    this.generations.set(sessionId, generation);
    const run: ActiveRun = {
      sessionId,
      kind,
      controller: new AbortController(),
      state: {
        sessionId,
        running: true,
        status,
        statusDetail: null,
        pendingPermission: null,
        pendingQuestion: null,
        startedAt: Date.now(),
      },
      permission: null,
      question: null,
      done: Promise.resolve({ reason: 'completed' }),
      finished: false,
      generation,
      watchdog: null,
      settingsOverride: null,
    };
    this.runs.set(sessionId, run);
    this.emitState(run);
    return run;
  }

  private async execute(run: ActiveRun, session: Session, input: RunInput): Promise<RunOutcome> {
    let outcome: RunOutcome = { reason: 'error', error: 'The run ended unexpectedly.' };
    try {
      const model = await this.resolveModel(session.settings.model, run.controller.signal);
      const ctx = this.createContext(run, session, model, true);
      const impl = this.deps.runSession ?? agentRunSession;
      outcome = this.normalizeOutcome(await impl(ctx, input), run);
    } catch (err) {
      if (isAbortError(err) || run.controller.signal.aborted) {
        outcome = { reason: 'aborted' };
      } else {
        console.error(`[localclaude] run for session ${run.sessionId} crashed:`, err);
        outcome = { reason: 'error', error: errorMessage(err) };
      }
    } finally {
      this.finish(run, outcome);
    }
    return outcome;
  }

  private normalizeOutcome(result: unknown, run: ActiveRun): RunOutcome {
    if (isPlainObject(result) && typeof result.reason === 'string' && FINISH_REASONS.has(result.reason as RunFinishReason)) {
      const reason = result.reason as RunFinishReason;
      if (reason === 'error') {
        return { reason, error: typeof result.error === 'string' && result.error ? result.error : 'Something went wrong.' };
      }
      return typeof result.error === 'string' && result.error ? { reason, error: result.error } : { reason };
    }
    return { reason: run.controller.signal.aborted ? 'aborted' : 'completed' };
  }

  /** Looks up model info; returns null when Ollama is slow/unreachable or the run is aborted meanwhile. */
  private resolveModel(name: string, signal: AbortSignal): Promise<ModelInfo | null> {
    if (!name) return Promise.resolve(null);
    let ollama: OllamaClient;
    try {
      ollama = this.deps.getOllama();
    } catch {
      return Promise.resolve(null);
    }
    return new Promise<ModelInfo | null>((resolve) => {
      let settled = false;
      const done = (value: ModelInfo | null) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        signal.removeEventListener('abort', onAbort);
        resolve(value);
      };
      const onAbort = () => done(null);
      const timer = setTimeout(() => done(null), this.modelLookupTimeoutMs);
      timer.unref?.();
      signal.addEventListener('abort', onAbort, { once: true });
      Promise.resolve()
        .then(() => ollama.getModel(name))
        .then(
          (m) => done(m ?? null),
          () => done(null),
        );
    });
  }

  private createContext(run: ActiveRun, session: Session, model: ModelInfo | null, interactive: boolean): RunContext {
    const manager = this;
    return {
      session,
      get settings(): GlobalSettings {
        const base = manager.deps.getSettings();
        if (run.settingsOverride && run.settingsOverride.maxAgentTurns !== undefined) {
          return { ...base, maxAgentTurns: run.settingsOverride.maxAgentTurns };
        }
        return base;
      },
      model,
      get ollama(): OllamaClient {
        return manager.deps.getOllama();
      },
      signal: run.controller.signal,
      // Once the run is finished (normally or via forceStop) the detached loop's late events are dropped (generation guard).
      emit: (event) => {
        if (run.finished) return;
        manager.deps.events.broadcast(event);
      },
      setStatus: (status, detail) => manager.setStatus(run, status, detail),
      requestPermission: interactive
        ? (req) => manager.requestPermission(run, req)
        : () => handledRejection(new Error('Permission prompts are not available during compaction.')),
      askQuestion: interactive
        ? (req) => manager.askQuestion(run, req)
        : () => handledRejection(new Error('Questions are not available during compaction.')),
      persist: () => {
        if (run.finished) return;
        manager.persist(session);
      },
    };
  }

  private setStatus(run: ActiveRun, status: RunStatus, detail?: string | null): void {
    if (run.finished || typeof status !== 'string') return;
    const nextDetail = typeof detail === 'string' ? detail : null;
    if (run.state.status === status && run.state.statusDetail === nextDetail) return;
    run.state.status = status;
    run.state.statusDetail = nextDetail;
    this.emitState(run);
  }

  private persist(session: Session): void {
    if (this.store.get(session.id) !== session) return; // deleted meanwhile
    this.store.save(session);
    this.deps.events.broadcast({ type: 'session_updated', summary: this.store.summary(session) });
  }

  // ───────────────────────────── prompts ─────────────────────────────

  private requestPermission(
    run: ActiveRun,
    req: Omit<PermissionRequest, 'requestId' | 'sessionId'>,
  ): Promise<PermissionAnswer> {
    if (run.finished || run.controller.signal.aborted) return handledRejection(abortError());
    if (run.permission) {
      const old = run.permission;
      run.permission = null;
      old.reject(new Error('Superseded by a newer permission request.'));
    }
    const requestId = newRequestId('perm');
    const request: PermissionRequest = {
      requestId,
      sessionId: run.sessionId,
      toolCallId: String(req?.toolCallId ?? ''),
      toolName: String(req?.toolName ?? ''),
      args: isPlainObject(req?.args) ? req.args : {},
      title: typeof req?.title === 'string' && req.title ? req.title : 'Permission required',
      description: typeof req?.description === 'string' ? req.description : '',
      preview: req?.preview ?? null,
      alwaysAllowLabel:
        typeof req?.alwaysAllowLabel === 'string' && req.alwaysAllowLabel
          ? req.alwaysAllowLabel
          : 'Always allow in this session',
    };
    const promise = new Promise<PermissionAnswer>((resolve, reject) => {
      run.permission = { requestId, resolve, reject };
    });
    promise.catch(() => {});
    run.state.pendingPermission = request;
    run.state.status = 'waiting_permission';
    this.emitState(run);
    return promise;
  }

  private askQuestion(run: ActiveRun, req: { toolCallId: string; question: string; options: string[] }): Promise<string> {
    if (run.finished || run.controller.signal.aborted) return handledRejection(abortError());
    const session = this.store.get(run.sessionId);
    if (session && isUnattendedSession(session)) return Promise.resolve(this.answerUnattended(run, session, req));
    if (run.question) {
      const old = run.question;
      run.question = null;
      old.reject(new Error('Superseded by a newer question.'));
    }
    const requestId = newRequestId('q');
    const request: QuestionRequest = {
      requestId,
      sessionId: run.sessionId,
      toolCallId: String(req?.toolCallId ?? ''),
      question: typeof req?.question === 'string' ? req.question : String(req?.question ?? ''),
      options: Array.isArray(req?.options) ? req.options.filter((o): o is string => typeof o === 'string') : [],
    };
    const promise = new Promise<string>((resolve, reject) => {
      run.question = { requestId, resolve, reject };
    });
    promise.catch(() => {});
    run.state.pendingQuestion = request;
    run.state.status = 'waiting_answer';
    this.emitState(run);
    return promise;
  }

  /**
   * SPEC-PHASE3 §13.1.1: a child session of a Reinforce run / data collector running in bypass never waits for a
   * human — ask_user gets {@link AUTOPILOT_AUTO_ANSWER} right away (the tool records it as a normal result) and the
   * session shows a notice, so no pending question state ever exists for it.
   */
  private answerUnattended(run: ActiveRun, session: Session, req: { question: string }): string {
    const question = typeof req?.question === 'string' ? req.question.trim() : String(req?.question ?? '').trim();
    const shown = question.length > 300 ? `${question.slice(0, 299)}…` : question;
    const notice: NoticeMessage = {
      id: newMessageId(),
      createdAt: Date.now(),
      role: 'notice',
      level: 'info',
      content: `ask_user was answered automatically (nobody is watching this run)${shown ? `: "${shown}"` : ''} → ${AUTOPILOT_AUTO_ANSWER}`,
    };
    session.messages.push(notice);
    try {
      this.deps.events.broadcast({ type: 'message_added', sessionId: session.id, message: notice });
    } catch {
      /* ignore */
    }
    if (!run.finished) this.persist(session);
    return AUTOPILOT_AUTO_ANSWER;
  }

  /**
   * Resolves a pending permission prompt. Returns false when there is no such pending request (already answered,
   * run finished, wrong id). Throws on an invalid decision.
   */
  respondPermission(sessionId: string, requestId: string, decision: PermissionDecision, feedback?: string): boolean {
    const run = this.runs.get(sessionId);
    const pending = run?.permission;
    if (!run || !pending || pending.requestId !== requestId) return false;
    if (!DECISIONS.has(decision)) throw new Error('Invalid permission decision.');
    run.permission = null;
    run.state.pendingPermission = null;
    run.state.status = 'running_tool';
    this.emitState(run);
    const fb = typeof feedback === 'string' && feedback.trim() ? feedback.trim() : undefined;
    pending.resolve(fb === undefined ? { decision } : { decision, feedback: fb });
    return true;
  }

  /** Resolves a pending ask_user question. Returns false when there is no such pending question. */
  respondQuestion(sessionId: string, requestId: string, answer: string): boolean {
    const run = this.runs.get(sessionId);
    const pending = run?.question;
    if (!run || !pending || pending.requestId !== requestId) return false;
    run.question = null;
    run.state.pendingQuestion = null;
    run.state.status = 'running_tool';
    this.emitState(run);
    pending.resolve(typeof answer === 'string' ? answer : String(answer ?? ''));
    return true;
  }

  private rejectPending(run: ActiveRun, err: unknown): boolean {
    const permission = run.permission;
    const question = run.question;
    if (!permission && !question && !run.state.pendingPermission && !run.state.pendingQuestion) return false;
    run.permission = null;
    run.question = null;
    run.state.pendingPermission = null;
    run.state.pendingQuestion = null;
    if (run.state.status === 'waiting_permission' || run.state.status === 'waiting_answer') {
      run.state.status = 'running_tool';
    }
    permission?.reject(err);
    question?.reject(err);
    return true;
  }

  // ───────────────────────────── abort / finish ─────────────────────────────

  /**
   * Aborts the session's active run (if any). Pending prompts reject with an AbortError immediately, and a watchdog
   * force-stops the run if it hasn't wound down within forceStopDelayMs (SPEC-PHASE3 §1.2).
   */
  abort(sessionId: string): boolean {
    const run = this.runs.get(sessionId);
    if (!run || run.finished) return false;
    if (!run.controller.signal.aborted) run.controller.abort(abortError());
    if (this.rejectPending(run, abortError())) this.emitState(run);
    this.armWatchdog(run);
    return true;
  }

  private armWatchdog(run: ActiveRun): void {
    if (run.watchdog || run.finished) return;
    const timer = setTimeout(() => {
      run.watchdog = null;
      if (!run.finished && this.runs.get(run.sessionId) === run) this.forceStop(run.sessionId);
    }, this.forceStopDelayMs);
    timer.unref?.();
    run.watchdog = timer;
  }

  /**
   * Ends the session's run immediately without waiting for the agent loop (SPEC-PHASE3 §1.2): aborts the run (so the
   * in-flight tool kills its process tree), repairs the transcript, emits run_finished {reason:'aborted'} and idle
   * state, and — because the run is now finished — ignores any late writes/events from the detached loop. Returns
   * false when there is no active, unfinished run.
   */
  forceStop(sessionId: string): boolean {
    const run = this.runs.get(sessionId);
    if (!run || run.finished) return false;
    // Fire the abort signal so in-flight tools (run_command, terminals, just-started processes) tear down their trees.
    if (!run.controller.signal.aborted) run.controller.abort(abortError());
    this.finish(run, { reason: 'aborted' }, { force: true });
    return true;
  }

  /** Waits until the session has no active run (true) or the timeout passes (false). */
  async waitForIdle(sessionId: string, timeoutMs = 10000): Promise<boolean> {
    const run = this.runs.get(sessionId);
    if (!run) return true;
    let timer: NodeJS.Timeout | undefined;
    const timedOut = new Promise<'timeout'>((resolve) => {
      timer = setTimeout(() => resolve('timeout'), timeoutMs);
      timer.unref?.();
    });
    const result = await Promise.race([run.done.then(() => 'done' as const), timedOut]);
    clearTimeout(timer);
    return result === 'done';
  }

  /** Aborts every run and waits (bounded) for them to wind down. Stragglers are force-finished. */
  async abortAll(timeoutMs = 8000): Promise<void> {
    const runs = [...this.runs.values()];
    if (runs.length === 0) return;
    for (const run of runs) this.abort(run.sessionId);
    let timer: NodeJS.Timeout | undefined;
    await Promise.race([
      Promise.allSettled(runs.map((r) => r.done)),
      new Promise<void>((resolve) => {
        timer = setTimeout(resolve, timeoutMs);
        timer.unref?.();
      }),
    ]);
    clearTimeout(timer);
    for (const run of runs) if (!run.finished) this.finish(run, { reason: 'aborted' }, { force: true });
  }

  /** Ends a run: settles prompts, repairs unfinished messages, emits idle state + run_finished, flushes the save. */
  private finish(run: ActiveRun, outcome: RunOutcome, opts: { force?: boolean } = {}): void {
    if (run.finished) return;
    run.finished = true;
    if (run.watchdog) {
      clearTimeout(run.watchdog);
      run.watchdog = null;
    }
    try {
      this.rejectPending(run, abortError());
    } catch {
      /* ignore */
    }
    const session = this.store.get(run.sessionId);
    if (session) {
      for (const m of session.messages) {
        if (m.role === 'assistant' && !m.complete) {
          m.complete = true;
          if (outcome.reason === 'error') m.error = m.error ?? outcome.error ?? 'The response ended unexpectedly.';
          else m.aborted = true;
          try {
            this.deps.events.broadcast({ type: 'message_updated', sessionId: run.sessionId, message: m });
          } catch {
            /* ignore */
          }
        }
      }
      // Force stop can't wait for the loop to repair the transcript, so add aborted results for unanswered calls here.
      if (opts.force) this.repairUnansweredToolCalls(session);
    }
    // Remove BEFORE emitting so a client that reacts to run_finished (e.g. sending a queued message) can start a run.
    if (this.runs.get(run.sessionId) === run) this.runs.delete(run.sessionId);
    try {
      this.deps.events.broadcast({ type: 'session_state', state: idleState(run.sessionId) });
      this.deps.events.broadcast(
        outcome.error !== undefined
          ? { type: 'run_finished', sessionId: run.sessionId, reason: outcome.reason, error: outcome.error }
          : { type: 'run_finished', sessionId: run.sessionId, reason: outcome.reason },
      );
    } catch (err) {
      console.error('[localclaude] failed to emit run end events:', err);
    }
    if (session && this.store.get(run.sessionId) === session) {
      this.store.save(session, { touch: false });
      this.store.flush(run.sessionId).catch(() => {});
    }
    if (session && this.deps.onRunFinished) {
      try {
        this.deps.onRunFinished(session, outcome);
      } catch (err) {
        console.error('[localclaude] onRunFinished failed:', err);
      }
    }
  }

  /**
   * Adds an "Interrupted by the user." tool result for every tool call of the latest assistant message that has no
   * result yet, keeping the transcript valid after a force stop. Idempotent: calls already answered are skipped.
   */
  private repairUnansweredToolCalls(session: Session): void {
    const msgs = session.messages;
    for (let i = msgs.length - 1; i >= 0; i--) {
      const m = msgs[i];
      if (m.role === 'user') break;
      if (m.role !== 'assistant') continue;
      if (m.toolCalls?.length) {
        const answered = new Set(msgs.slice(i + 1).flatMap((x) => (x.role === 'tool' ? [x.toolCallId] : [])));
        for (const call of m.toolCalls) {
          if (answered.has(call.id)) continue;
          const result: ToolResultMessage = {
            id: newMessageId(),
            createdAt: Date.now(),
            role: 'tool',
            toolCallId: call.id,
            toolName: call.name || 'unknown',
            content: ABORTED_TOOL_RESULT,
            status: 'aborted',
            display: null,
            durationMs: 0,
          };
          msgs.push(result);
          try {
            this.deps.events.broadcast({ type: 'message_added', sessionId: session.id, message: result });
          } catch {
            /* ignore */
          }
        }
      }
      break;
    }
  }

  // ───────────────────────────── compaction ─────────────────────────────

  /** Manually compacts a session (REST). HttpError 404 / 409 (running) / 400 (too short, no model) / 5xx. */
  async compact(sessionId: string, opts: { instructions?: string } = {}): Promise<Session> {
    const session = this.store.get(sessionId);
    if (!session) throw new HttpError(404, 'Session not found.');
    if (this.runs.has(sessionId)) {
      throw new HttpError(409, 'Wait for the current response to finish before compacting.');
    }
    if (session.messages.length < 4) throw new HttpError(400, 'There is not enough conversation to compact yet.');
    if (!session.settings.model) throw new HttpError(400, 'Choose a model first');

    const run = this.register(sessionId, 'compact', 'compacting');
    let failure: unknown = null;
    const execute = async (): Promise<RunOutcome> => {
      let outcome: RunOutcome = { reason: 'error', error: 'Compaction ended unexpectedly.' };
      try {
        const model = await this.resolveModel(session.settings.model, run.controller.signal);
        const ctx = this.createContext(run, session, model, false);
        const impl = this.deps.compactSession ?? agentCompactSession;
        await impl(ctx, opts.instructions ? { instructions: opts.instructions } : undefined);
        outcome = run.controller.signal.aborted ? { reason: 'aborted' } : { reason: 'completed' };
      } catch (err) {
        if (isAbortError(err) || run.controller.signal.aborted) {
          outcome = { reason: 'aborted' };
        } else {
          failure = err;
          outcome = { reason: 'error', error: `Compaction failed: ${errorMessage(err)}` };
        }
      } finally {
        this.finish(run, outcome);
      }
      return outcome;
    };
    run.done = execute();
    const outcome = await run.done;
    if (outcome.reason === 'aborted') throw new HttpError(409, 'Compaction was interrupted.');
    if (outcome.reason === 'error') {
      const f = failure as { name?: unknown; code?: unknown; message?: unknown } | null;
      const message = typeof f?.message === 'string' ? f.message : '';
      let status = 500;
      if (f?.name === 'OllamaError') status = f.code === 'unreachable' ? 503 : 502;
      else if (failure instanceof HttpError) status = failure.status;
      // compactSession refuses conversations it can't meaningfully summarize — that's a client-side condition.
      else if (/nothing to compact|too short|choose a model first/i.test(message)) status = 400;
      throw new HttpError(status, status === 400 ? message : (outcome.error ?? 'Compaction failed.'));
    }
    return session;
  }
}
