/**
 * LocalClaude end-to-end test (SPEC.md §13) — drives a real server over REST + WebSocket against real Ollama.
 *
 *   npm run e2e -- [options]
 *
 * Options:
 *   --scenario <name>   Run only this scenario (repeatable, or comma-separated). Names: hello, fix-test, chat, abort,
 *                       server
 *   --model <name>      Ollama model to use (overrides $E2E_MODEL; default qwen3-vl:latest)
 *   --effort <level>    off | low | medium | high (default: the lowest level the model supports)
 *   --ctx <tokens>      Context window for the sessions (default 32768, clamped to the model's maximum)
 *   --timeout <sec>     Per-scenario timeout in seconds (default 360)
 *   --keep              Keep the temporary data dir and workspaces for inspection
 *   --verbose           Print status changes, live tool output and full assistant text
 *   --help              Show this help
 *
 * Environment: E2E_MODEL, E2E_OLLAMA_URL (overrides the Ollama URL in the temporary settings).
 *
 * Every scenario verifies the outcome itself (files on disk, `node --test`, persisted session state) instead of
 * trusting what the model says.
 */

import { spawn, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import WebSocket from 'ws';
import {
  CLIENT_HEADER,
  type AssistantMessage,
  type ChatMessage,
  type ClientMessage,
  type Effort,
  type GlobalSettings,
  type Mode,
  type ModelInfo,
  type OllamaStatus,
  type PermissionMode,
  type PermissionRequest,
  type ProcessInfo,
  type ServerEvent,
  type Session,
  type SessionRuntimeState,
  type SessionSettings,
  type ToolResultMessage,
} from '../../src/shared/protocol';

// ───────────────────────────── options ─────────────────────────────

const SCENARIO_NAMES = ['hello', 'fix-test', 'chat', 'abort', 'server'] as const;
type ScenarioName = (typeof SCENARIO_NAMES)[number];
const EFFORTS: readonly Effort[] = ['off', 'low', 'medium', 'high'];

interface Options {
  scenarios: ScenarioName[];
  model: string;
  effort: Effort | null;
  contextWindow: number;
  timeoutMs: number;
  keep: boolean;
  verbose: boolean;
}

const USAGE = `Usage: npm run e2e -- [--scenario <name>]... [--model <name>] [--effort <level>] [--ctx <tokens>]
                     [--timeout <sec>] [--keep] [--verbose]
Scenarios: ${SCENARIO_NAMES.join(', ')}`;

class UsageError extends Error {}

function parseArgs(argv: string[]): Options | null {
  const opts: Options = {
    scenarios: [],
    model: process.env.E2E_MODEL?.trim() || 'qwen3-vl:latest',
    effort: null,
    contextWindow: 32768,
    timeoutMs: 6 * 60 * 1000,
    keep: false,
    verbose: false,
  };
  for (let i = 0; i < argv.length; i++) {
    let arg = argv[i];
    let inlineValue: string | undefined;
    const eq = arg.indexOf('=');
    if (arg.startsWith('--') && eq > 0) {
      inlineValue = arg.slice(eq + 1);
      arg = arg.slice(0, eq);
    }
    const value = (): string => {
      if (inlineValue !== undefined) return inlineValue;
      const next = argv[i + 1];
      if (next === undefined || next.startsWith('--')) throw new UsageError(`${arg} needs a value`);
      i++;
      return next;
    };
    switch (arg) {
      case '--scenario':
      case '-s':
        for (const raw of value().split(',')) {
          const name = raw.trim();
          if (!name) continue;
          if (!(SCENARIO_NAMES as readonly string[]).includes(name)) {
            throw new UsageError(`Unknown scenario "${name}". Available: ${SCENARIO_NAMES.join(', ')}`);
          }
          if (!opts.scenarios.includes(name as ScenarioName)) opts.scenarios.push(name as ScenarioName);
        }
        break;
      case '--model':
      case '-m':
        opts.model = value().trim();
        break;
      case '--effort': {
        const v = value().trim() as Effort;
        if (!EFFORTS.includes(v)) throw new UsageError(`--effort must be one of ${EFFORTS.join(', ')}`);
        opts.effort = v;
        break;
      }
      case '--ctx': {
        const n = Number(value());
        if (!Number.isInteger(n) || n < 2048) throw new UsageError('--ctx must be an integer ≥ 2048');
        opts.contextWindow = n;
        break;
      }
      case '--timeout': {
        const n = Number(value());
        if (!Number.isFinite(n) || n <= 0) throw new UsageError('--timeout must be a positive number of seconds');
        opts.timeoutMs = Math.round(n * 1000);
        break;
      }
      case '--keep':
        opts.keep = true;
        break;
      case '--verbose':
      case '-v':
        opts.verbose = true;
        break;
      case '--help':
      case '-h':
        return null;
      default:
        throw new UsageError(`Unknown argument "${argv[i]}"`);
    }
  }
  if (!opts.model) throw new UsageError('--model must not be empty');
  if (opts.scenarios.length === 0) opts.scenarios = [...SCENARIO_NAMES];
  return opts;
}

// ───────────────────────────── small helpers ─────────────────────────────

type EventOf<K extends ServerEvent['type']> = Extract<ServerEvent, { type: K }>;
type RunFinishedEvent = EventOf<'run_finished'>;

function errorMessage(err: unknown): string {
  if (err instanceof Error) return err.message;
  return String(err);
}

function oneLine(text: string, max: number): string {
  const flat = text.replace(/\s+/g, ' ').trim();
  return flat.length > max ? `${flat.slice(0, max - 1)}…` : flat;
}

function clipLines(text: string, maxLines: number, maxLineChars = 200): string[] {
  const lines = text.replace(/\r\n/g, '\n').split('\n');
  const out = lines.slice(0, maxLines).map((l) => (l.length > maxLineChars ? `${l.slice(0, maxLineChars - 1)}…` : l));
  if (lines.length > maxLines) out.push(`… (${lines.length - maxLines} more lines)`);
  return out;
}

function formatMs(ms: number): string {
  if (ms < 1000) return `${ms}ms`;
  const s = ms / 1000;
  if (s < 59.95) return `${s.toFixed(1)}s`;
  const total = Math.round(s);
  return `${Math.floor(total / 60)}m ${total % 60}s`;
}

function sha256(file: string): string {
  return createHash('sha256').update(fs.readFileSync(file)).digest('hex');
}

function makeTempDir(prefix: string): string {
  // realpath.native expands 8.3 short names (C:\Users\NAME~1\…) so paths match what the server reports.
  return fs.realpathSync.native(fs.mkdtempSync(path.join(os.tmpdir(), prefix)));
}

function removeDir(dir: string): void {
  try {
    fs.rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 250 });
  } catch (err) {
    console.warn(`  (could not remove ${dir}: ${errorMessage(err)})`);
  }
}

interface NodeRun {
  status: number | null;
  output: string;
}

/** Runs `node <args>` ourselves (not through the agent) to verify results. */
function runNode(args: string[], cwd: string, timeoutMs = 90_000): NodeRun {
  const env: NodeJS.ProcessEnv = { ...process.env, NO_COLOR: '1', FORCE_COLOR: '0', CI: '1' };
  // Don't leak tsx's loader into the child process.
  delete env.NODE_OPTIONS;
  const r = spawnSync(process.execPath, args, {
    cwd,
    env,
    encoding: 'utf8',
    timeout: timeoutMs,
    windowsHide: true,
  });
  const output = `${r.stdout ?? ''}${r.stderr ?? ''}${r.error ? `\n[spawn error] ${r.error.message}` : ''}`;
  return { status: r.status, output };
}

function isAssistant(m: ChatMessage): m is AssistantMessage {
  return m.role === 'assistant';
}

function isToolResult(m: ChatMessage): m is ToolResultMessage {
  return m.role === 'tool';
}

function lastAssistant(session: Session): AssistantMessage | null {
  for (let i = session.messages.length - 1; i >= 0; i--) {
    const m = session.messages[i];
    if (isAssistant(m)) return m;
  }
  return null;
}

/** Every assistant tool call must have exactly one result, or the next model call would be invalid. */
function findOrphanToolCalls(session: Session): string[] {
  const results = new Set(session.messages.filter(isToolResult).map((m) => m.toolCallId));
  const orphans: string[] = [];
  for (const m of session.messages) {
    if (!isAssistant(m)) continue;
    for (const call of m.toolCalls) if (!results.has(call.id)) orphans.push(`${call.name} (${call.id})`);
  }
  return orphans;
}

// ───────────────────────────── REST client ─────────────────────────────

class Api {
  constructor(private readonly baseUrl: string) {}

  private async request<T>(method: string, pathname: string, body?: unknown, withClientHeader = true): Promise<T> {
    const headers: Record<string, string> = {};
    if (withClientHeader) headers[CLIENT_HEADER] = '1';
    if (body !== undefined) headers['Content-Type'] = 'application/json';
    const res = await fetch(`${this.baseUrl}${pathname}`, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    const text = await res.text();
    let data: unknown = null;
    if (text) {
      try {
        data = JSON.parse(text);
      } catch {
        data = text;
      }
    }
    if (!res.ok) {
      const detail =
        data && typeof data === 'object' && 'error' in data && typeof (data as { error: unknown }).error === 'string'
          ? (data as { error: string }).error
          : `${res.status} ${res.statusText}`;
      throw new Error(`${method} ${pathname} → ${res.status}: ${detail}`);
    }
    return data as T;
  }

  status(): Promise<OllamaStatus> {
    return this.request('GET', '/api/status', undefined, false);
  }
  models(refresh = false): Promise<ModelInfo[]> {
    return this.request('GET', `/api/models${refresh ? '?refresh=1' : ''}`);
  }
  putSettings(patch: Partial<GlobalSettings>): Promise<GlobalSettings> {
    return this.request('PUT', '/api/settings', patch);
  }
  createSession(mode: Mode, workspace: string | null, settings: Partial<SessionSettings>): Promise<Session> {
    return this.request('POST', '/api/sessions', { mode, workspace, settings });
  }
  getSession(id: string): Promise<Session> {
    return this.request('GET', `/api/sessions/${encodeURIComponent(id)}`);
  }
  getState(id: string): Promise<SessionRuntimeState> {
    return this.request('GET', `/api/sessions/${encodeURIComponent(id)}/state`);
  }
  processes(sessionId: string): Promise<ProcessInfo[]> {
    return this.request('GET', `/api/processes?sessionId=${encodeURIComponent(sessionId)}`);
  }
  stopProcess(id: string): Promise<ProcessInfo> {
    return this.request('POST', `/api/processes/${encodeURIComponent(id)}/stop`);
  }
}

// ───────────────────────────── WebSocket connection ─────────────────────────────

class Connection {
  readonly events: ServerEvent[] = [];
  private readonly listeners = new Set<(e: ServerEvent) => void>();
  private readonly closeListeners = new Set<(reason: string) => void>();
  private closedReason: string | null = null;

  private constructor(private readonly ws: WebSocket) {
    ws.on('message', (data: WebSocket.RawData, isBinary: boolean) => {
      if (isBinary) return;
      let event: ServerEvent;
      try {
        event = JSON.parse(data.toString()) as ServerEvent;
      } catch {
        console.warn(`  (ignoring non-JSON WebSocket frame: ${oneLine(data.toString(), 120)})`);
        return;
      }
      this.events.push(event);
      for (const cb of [...this.listeners]) cb(event);
    });
    ws.on('close', (code: number, reason: Buffer) => {
      this.closedReason = `WebSocket closed (code ${code}${reason.length ? `: ${reason.toString()}` : ''})`;
      for (const cb of [...this.closeListeners]) cb(this.closedReason);
    });
    ws.on('error', (err: Error) => {
      if (!this.closedReason) console.warn(`  (WebSocket error: ${err.message})`);
    });
  }

  static open(url: string, timeoutMs = 10_000): Promise<Connection> {
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(url);
      const conn = new Connection(ws);
      const timer = setTimeout(() => {
        ws.terminate();
        reject(new Error(`Timed out connecting to ${url}`));
      }, timeoutMs);
      ws.once('open', () => {
        clearTimeout(timer);
        resolve(conn);
      });
      ws.once('unexpected-response', (_req, res) => {
        clearTimeout(timer);
        reject(new Error(`WebSocket upgrade to ${url} was rejected with HTTP ${res.statusCode}`));
      });
      ws.once('error', (err: Error) => {
        clearTimeout(timer);
        reject(new Error(`Could not connect to ${url}: ${err.message}`));
      });
    });
  }

  send(msg: ClientMessage): void {
    if (this.ws.readyState !== WebSocket.OPEN) throw new Error(this.closedReason ?? 'WebSocket is not open');
    this.ws.send(JSON.stringify(msg));
  }

  onEvent(cb: (e: ServerEvent) => void): () => void {
    this.listeners.add(cb);
    return () => this.listeners.delete(cb);
  }

  /**
   * Resolves with the first event (at index ≥ `from`) matching `pred`. Already-received events are searched first,
   * so a caller can record `events.length` before sending and never miss a fast reply.
   */
  waitFor<T extends ServerEvent>(
    pred: (e: ServerEvent) => e is T,
    opts: { from: number; timeoutMs: number; label: string; signal?: AbortSignal },
  ): Promise<{ event: T; index: number }> {
    for (let i = opts.from; i < this.events.length; i++) {
      const e = this.events[i];
      if (pred(e)) return Promise.resolve({ event: e, index: i });
    }
    return new Promise((resolve, reject) => {
      if (this.closedReason) return reject(new Error(`${this.closedReason} while waiting for ${opts.label}`));
      if (opts.signal?.aborted) return reject(abortError(opts.signal, opts.label));
      const cleanup = () => {
        clearTimeout(timer);
        this.listeners.delete(onEvent);
        this.closeListeners.delete(onClose);
        opts.signal?.removeEventListener('abort', onAbort);
      };
      const onEvent = (e: ServerEvent) => {
        if (!pred(e)) return;
        cleanup();
        resolve({ event: e, index: this.events.lastIndexOf(e) });
      };
      const onClose = (reason: string) => {
        cleanup();
        reject(new Error(`${reason} while waiting for ${opts.label}`));
      };
      const onAbort = () => {
        cleanup();
        reject(abortError(opts.signal!, opts.label));
      };
      const timer = setTimeout(() => {
        cleanup();
        reject(new Error(`Timed out after ${formatMs(opts.timeoutMs)} waiting for ${opts.label}`));
      }, Math.max(0, opts.timeoutMs));
      this.listeners.add(onEvent);
      this.closeListeners.add(onClose);
      opts.signal?.addEventListener('abort', onAbort, { once: true });
    });
  }

  close(): Promise<void> {
    return new Promise((resolve) => {
      if (this.ws.readyState === WebSocket.CLOSED) return resolve();
      const timer = setTimeout(() => {
        this.ws.terminate();
        resolve();
      }, 2000);
      this.ws.once('close', () => {
        clearTimeout(timer);
        resolve();
      });
      this.ws.close();
    });
  }
}

function abortError(signal: AbortSignal, label: string): Error {
  const reason: unknown = signal.reason;
  return new Error(`${reason instanceof Error ? reason.message : 'Aborted'} (while waiting for ${label})`);
}

const isRunFinished =
  (sessionId: string) =>
  (e: ServerEvent): e is RunFinishedEvent =>
    e.type === 'run_finished' && e.sessionId === sessionId;

// ───────────────────────────── scenario plumbing ─────────────────────────────

class ScenarioAssertion extends Error {}

interface Shared {
  opts: Options;
  api: Api;
  conn: Connection;
  model: ModelInfo;
  effort: Effort;
  contextWindow: number;
  tempDirs: string[];
}

class ScenarioContext {
  readonly failures: string[] = [];
  readonly notes: string[] = [];
  readonly startedAt = Date.now();
  private readonly watchers: SessionWatcher[] = [];
  private readonly sessionIds: string[] = [];

  constructor(
    readonly name: ScenarioName,
    readonly shared: Shared,
    readonly signal: AbortSignal,
  ) {}

  get api(): Api {
    return this.shared.api;
  }
  get conn(): Connection {
    return this.shared.conn;
  }
  get verbose(): boolean {
    return this.shared.opts.verbose;
  }

  /** Remaining time before the scenario deadline (the signal aborts at the deadline too). */
  remainingMs(): number {
    return Math.max(1000, this.startedAt + this.shared.opts.timeoutMs - Date.now());
  }

  log(line: string): void {
    const t = ((Date.now() - this.startedAt) / 1000).toFixed(1).padStart(6);
    console.log(`[${this.name.padEnd(8)} ${t}s] ${line}`);
  }

  /** Records a failure (scenario continues). Returns the condition so callers can skip dependent checks. */
  check(condition: boolean, failure: string): boolean {
    if (!condition) {
      this.failures.push(failure);
      this.log(`CHECK FAILED: ${failure}`);
    }
    return condition;
  }

  /** Records a failure and stops the scenario. */
  require(condition: boolean, failure: string): asserts condition {
    if (!condition) throw new ScenarioAssertion(failure);
  }

  note(text: string): void {
    this.notes.push(text);
    this.log(`note: ${text}`);
  }

  makeWorkspace(): string {
    const dir = makeTempDir(`localclaude-e2e-${this.name}-`);
    this.shared.tempDirs.push(dir);
    return dir;
  }

  async createSession(mode: Mode, workspace: string | null, permissionMode: PermissionMode): Promise<Session> {
    const session = await this.api.createSession(mode, workspace, {
      model: this.shared.model.name,
      effort: this.shared.effort,
      contextWindow: this.shared.contextWindow,
      temperature: null,
      permissionMode,
    });
    this.sessionIds.push(session.id);
    this.log(
      `session ${session.id}: ${mode}${mode === 'code' ? `/${permissionMode}` : ''} · ${session.settings.model} · effort ${session.settings.effort} · ctx ${session.settings.contextWindow}${workspace ? ` · ${workspace}` : ''}`,
    );
    this.conn.send({ type: 'subscribe', sessionId: session.id });
    return session;
  }

  watch(sessionId: string): SessionWatcher {
    const w = new SessionWatcher(this, sessionId);
    this.watchers.push(w);
    return w;
  }

  /** Aborts anything still running for this scenario's sessions and detaches the watchers. */
  async cleanup(): Promise<void> {
    for (const id of this.sessionIds) {
      try {
        const state = await this.api.getState(id);
        if (!state.running) continue;
        this.log(`cleanup: session ${id} is still running (${state.status}); aborting`);
        const from = this.conn.events.length;
        this.conn.send({ type: 'abort', sessionId: id });
        await this.conn.waitFor(isRunFinished(id), { from, timeoutMs: 30_000, label: 'run_finished after abort' });
      } catch (err) {
        this.log(`cleanup: ${errorMessage(err)}`);
      }
    }
    // Background processes the agent left running must not leak into later scenarios (ports!).
    for (const id of this.sessionIds) {
      try {
        for (const p of await this.api.processes(id)) {
          if (p.status !== 'running') continue;
          this.log(`cleanup: stopping background process ${p.id} (${p.command})`);
          await this.api.stopProcess(p.id);
        }
      } catch (err) {
        this.log(`cleanup: ${errorMessage(err)}`);
      }
    }
    for (const w of this.watchers) w.detach();
  }
}

/** Prints a concise transcript for one session and auto-answers permission prompts and questions. */
class SessionWatcher {
  readonly permissionRequests: PermissionRequest[] = [];
  lastState: SessionRuntimeState | null = null;
  private readonly answered = new Set<string>();
  private readonly printedAssistant = new Set<string>();
  private readonly deltaChars = new Map<string, { thinking: number; content: number }>();
  private readonly detachListener: () => void;

  constructor(
    private readonly ctx: ScenarioContext,
    readonly sessionId: string,
  ) {
    this.detachListener = ctx.conn.onEvent((e) => {
      try {
        this.handle(e);
      } catch (err) {
        ctx.log(`(watcher error: ${errorMessage(err)})`);
      }
    });
  }

  detach(): void {
    this.detachListener();
  }

  private handle(e: ServerEvent): void {
    const { ctx } = this;
    const sid = this.sessionId;
    switch (e.type) {
      case 'session_state': {
        if (e.state.sessionId !== sid) return;
        const prev = this.lastState;
        this.lastState = e.state;
        if (ctx.verbose && (prev?.status !== e.state.status || prev?.statusDetail !== e.state.statusDetail)) {
          ctx.log(`  · status ${e.state.status}${e.state.statusDetail ? ` (${e.state.statusDetail})` : ''}`);
        }
        const perm = e.state.pendingPermission;
        if (perm && !this.answered.has(perm.requestId)) {
          this.answered.add(perm.requestId);
          this.permissionRequests.push(perm);
          ctx.log(`  ? permission "${perm.title}": ${oneLine(perm.description, 160)} → allow_once`);
          ctx.conn.send({ type: 'permission_response', sessionId: sid, requestId: perm.requestId, decision: 'allow_once' });
        }
        const question = e.state.pendingQuestion;
        if (question && !this.answered.has(question.requestId)) {
          this.answered.add(question.requestId);
          const answer = question.options[0] ?? 'Use your best judgment and continue without asking again.';
          ctx.log(`  ? question: ${oneLine(question.question, 160)} → "${oneLine(answer, 80)}"`);
          ctx.conn.send({ type: 'question_response', sessionId: sid, requestId: question.requestId, answer });
        }
        return;
      }
      case 'message_added': {
        if (e.sessionId !== sid) return;
        this.printMessage(e.message);
        return;
      }
      case 'message_updated': {
        if (e.sessionId !== sid) return;
        this.printMessage(e.message);
        return;
      }
      case 'message_delta': {
        if (e.sessionId !== sid) return;
        const c = this.deltaChars.get(e.messageId) ?? { thinking: 0, content: 0 };
        c.thinking += e.thinking?.length ?? 0;
        c.content += e.content?.length ?? 0;
        this.deltaChars.set(e.messageId, c);
        return;
      }
      case 'messages_replaced': {
        if (e.sessionId !== sid) return;
        ctx.log(`  · messages replaced (${e.messages.length} messages)`);
        return;
      }
      case 'tool_output': {
        if (e.sessionId !== sid || !ctx.verbose) return;
        for (const line of clipLines(e.chunk.replace(/\n$/, ''), 40)) ctx.log(`    | ${line}`);
        return;
      }
      case 'todos_updated': {
        if (e.sessionId !== sid) return;
        const mark = { pending: '[ ]', in_progress: '[~]', completed: '[x]' } as const;
        ctx.log(`  · todos: ${e.todos.map((t) => `${mark[t.status]} ${oneLine(t.content, 50)}`).join('; ') || '(empty)'}`);
        return;
      }
      case 'usage': {
        if (e.sessionId !== sid || !ctx.verbose) return;
        const u = e.usage;
        ctx.log(
          `  · usage: prompt ${u.promptTokens} / ctx ${u.contextWindow}, completion ${u.completionTokens}${u.tokensPerSecond ? `, ${u.tokensPerSecond.toFixed(1)} tok/s` : ''}`,
        );
        return;
      }
      case 'run_finished': {
        if (e.sessionId !== sid) return;
        ctx.log(`  ■ run_finished: ${e.reason}${e.error ? ` — ${e.error}` : ''}`);
        return;
      }
      case 'error': {
        if (e.sessionId !== undefined && e.sessionId !== sid) return;
        ctx.log(`  ✖ server error event: ${e.message}`);
        return;
      }
      default:
        return;
    }
  }

  private printMessage(m: ChatMessage): void {
    const { ctx } = this;
    switch (m.role) {
      case 'user':
        ctx.log(`> user: ${oneLine(m.content, 200)}${m.images?.length ? ` [${m.images.length} image(s)]` : ''}`);
        return;
      case 'assistant': {
        if (!m.complete) {
          if (ctx.verbose && !this.printedAssistant.has(`${m.id}:start`)) {
            this.printedAssistant.add(`${m.id}:start`);
            ctx.log(`  · assistant message started (${m.id})`);
          }
          return;
        }
        const key = `${m.id}:${m.aborted ? 'aborted' : 'done'}`;
        if (this.printedAssistant.has(key)) return;
        this.printedAssistant.add(key);
        const deltas = this.deltaChars.get(m.id);
        const facts: string[] = [];
        if (m.thinking) facts.push(`thought ${m.thinking.length} chars${m.thinkingMs ? ` / ${formatMs(m.thinkingMs)}` : ''}`);
        if (m.durationMs !== null) facts.push(formatMs(m.durationMs));
        if (m.usage?.tokensPerSecond) facts.push(`${m.usage.tokensPerSecond.toFixed(1)} tok/s`);
        if (deltas) facts.push(`streamed ${deltas.thinking}+${deltas.content} chars`);
        if (m.aborted) facts.push('ABORTED');
        ctx.log(`< assistant${facts.length ? ` (${facts.join(', ')})` : ''}:`);
        const content = m.content.trim();
        if (content) {
          const lines = ctx.verbose ? content.split(/\r?\n/) : clipLines(content, 12);
          for (const line of lines) ctx.log(`    ${line}`);
        } else {
          ctx.log('    (no text)');
        }
        for (const call of m.toolCalls) {
          const args = JSON.stringify(call.arguments);
          ctx.log(`  -> ${call.name} ${ctx.verbose ? args : oneLine(args, 220)}`);
        }
        if (m.error) ctx.log(`  ✖ assistant error: ${m.error}`);
        return;
      }
      case 'tool': {
        const lines = clipLines(m.content.trim(), ctx.verbose ? 60 : 4, 180);
        ctx.log(`  <- ${m.toolName} [${m.status}] ${formatMs(m.durationMs)}${lines.length ? `: ${lines[0]}` : ''}`);
        for (const line of lines.slice(1)) ctx.log(`       ${line}`);
        return;
      }
      case 'notice':
        ctx.log(`  ! notice (${m.level}): ${oneLine(m.content, 240)}`);
        return;
      case 'summary':
        ctx.log(`  · summary replaced ${m.replacedCount} messages`);
        return;
    }
  }

  /**
   * Sends a message and waits for the run to finish. Detects messages the server refused to start
   * (validation errors arrive as an `error` event and no run_finished follows).
   */
  async send(text: string, opts: { onStarted?: (from: number) => Promise<void> } = {}): Promise<RunFinishedEvent> {
    const { ctx } = this;
    const sid = this.sessionId;
    const from = ctx.conn.events.length;
    ctx.conn.send({ type: 'send', sessionId: sid, text });

    const ticker = setInterval(() => {
      const s = this.lastState;
      ctx.log(`  … still waiting (status ${s?.status ?? 'unknown'}${s?.statusDetail ? `: ${s.statusDetail}` : ''})`);
    }, 30_000);
    try {
      const refusedOrFinished = (e: ServerEvent): e is RunFinishedEvent | EventOf<'error'> =>
        (e.type === 'run_finished' && e.sessionId === sid) ||
        (e.type === 'error' && (e.sessionId === undefined || e.sessionId === sid));

      if (opts.onStarted) await opts.onStarted(from);

      let searchFrom = from;
      for (;;) {
        const { event, index } = await ctx.conn.waitFor(refusedOrFinished, {
          from: searchFrom,
          timeoutMs: ctx.remainingMs(),
          label: `run_finished for session ${sid}`,
          signal: ctx.signal,
        });
        if (event.type === 'run_finished') return event;
        // An error event: either the run was refused, or an unrelated error while the run continues.
        const startedRunning = ctx.conn.events
          .slice(from, index + 1)
          .some((e) => e.type === 'session_state' && e.state.sessionId === sid && e.state.running);
        let running = startedRunning;
        if (!running) {
          await new Promise((r) => setTimeout(r, 300));
          running = (await ctx.api.getState(sid)).running;
        }
        if (!running) {
          throw new ScenarioAssertion(`The server refused the message: ${event.message}`);
        }
        searchFrom = index + 1;
      }
    } finally {
      clearInterval(ticker);
    }
  }
}

// ───────────────────────────── scenarios ─────────────────────────────

interface ScenarioDef {
  name: ScenarioName;
  title: string;
  run(ctx: ScenarioContext): Promise<void>;
}

const HELLO_TEXT = 'Hello from LocalClaude';

const helloScenario: ScenarioDef = {
  name: 'hello',
  title: 'code/bypass: create hello.js, run it, report the output',
  async run(ctx: ScenarioContext) {
    const workspace = ctx.makeWorkspace();
    const session = await ctx.createSession('code', workspace, 'bypass');
    const watcher = ctx.watch(session.id);

    const finished = await watcher.send(
      `Create hello.js that prints '${HELLO_TEXT}', run it with node, and tell me the output.`,
    );
    ctx.check(
      finished.reason === 'completed',
      `run finished with "${finished.reason}"${finished.error ? ` (${finished.error})` : ''}, expected "completed"`,
    );

    const file = path.join(workspace, 'hello.js');
    if (ctx.check(fs.existsSync(file), 'hello.js was not created in the workspace')) {
      const run = runNode(['hello.js'], workspace);
      ctx.check(
        run.status === 0 && run.output.includes(HELLO_TEXT),
        `running "node hello.js" ourselves did not print "${HELLO_TEXT}" (exit ${run.status}): ${oneLine(run.output, 200)}`,
      );
    }

    const saved = await ctx.api.getSession(session.id);
    const commands = saved.messages.filter(isToolResult).filter((m) => m.toolName === 'run_command');
    const success = commands.find((m) => {
      const display = m.display?.kind === 'command' ? m.display : null;
      const text = `${m.content}\n${display?.output ?? ''}`;
      return m.status === 'ok' && display !== null && display.exitCode === 0 && text.includes(HELLO_TEXT);
    });
    ctx.check(
      success !== undefined,
      commands.length === 0
        ? 'the agent never used run_command'
        : `none of the ${commands.length} run_command result(s) had exit code 0 and contained "${HELLO_TEXT}"`,
    );
    ctx.check(
      watcher.permissionRequests.length === 0,
      `bypass mode asked for permission ${watcher.permissionRequests.length} time(s)`,
    );
    const orphans = findOrphanToolCalls(saved);
    ctx.check(orphans.length === 0, `tool calls without results: ${orphans.join(', ')}`);

    const final = lastAssistant(saved);
    if (!final?.content.includes(HELLO_TEXT)) ctx.note('the final answer does not quote the program output verbatim');
  },
};

const SUM_JS = `'use strict';

/**
 * Returns the sum of all numbers in the array.
 * @param {number[]} numbers
 */
function sum(numbers) {
  let total = 0;
  for (let i = 1; i < numbers.length; i++) {
    total += numbers[i];
  }
  return total;
}

module.exports = { sum };
`;

const SUM_TEST_JS = `'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { sum } = require('./sum');

test('adds up a list of numbers', () => {
  assert.equal(sum([1, 2, 3]), 6);
});

test('returns 0 for an empty list', () => {
  assert.equal(sum([]), 0);
});

test('handles a single number', () => {
  assert.equal(sum([5]), 5);
});

test('handles negative numbers', () => {
  assert.equal(sum([-1, 1, -2]), -2);
});
`;

const fixTestScenario: ScenarioDef = {
  name: 'fix-test',
  title: 'code/default: run failing node --test, fix sum.js, re-run (auto-approving permissions)',
  async run(ctx: ScenarioContext) {
    const workspace = ctx.makeWorkspace();
    fs.writeFileSync(
      path.join(workspace, 'package.json'),
      `${JSON.stringify({ name: 'e2e-sum', version: '1.0.0', private: true, type: 'commonjs', scripts: { test: 'node --test' } }, null, 2)}\n`,
    );
    fs.writeFileSync(path.join(workspace, 'sum.js'), SUM_JS);
    fs.writeFileSync(path.join(workspace, 'sum.test.js'), SUM_TEST_JS);
    const testFile = path.join(workspace, 'sum.test.js');
    const testHash = sha256(testFile);
    const sumHash = sha256(path.join(workspace, 'sum.js'));

    const before = runNode(['--test'], workspace);
    ctx.require(before.status !== null && before.status !== 0, `the seeded tests should fail before the run, but "node --test" exited ${before.status}`);
    ctx.log(`seeded project: node --test fails as expected (exit ${before.status})`);

    const session = await ctx.createSession('code', workspace, 'default');
    const watcher = ctx.watch(session.id);
    const finished = await watcher.send('Run the tests with `node --test`, fix the bug, and re-run until they pass.');
    ctx.check(
      finished.reason === 'completed',
      `run finished with "${finished.reason}"${finished.error ? ` (${finished.error})` : ''}, expected "completed"`,
    );

    const after = runNode(['--test'], workspace);
    if (!ctx.check(after.status === 0, `"node --test" still fails after the run (exit ${after.status})`)) {
      for (const line of clipLines(after.output.trim(), 25)) ctx.log(`    ${line}`);
    }
    ctx.check(
      fs.existsSync(testFile) && sha256(testFile) === testHash,
      'the test file sum.test.js was modified or deleted (the bug is in sum.js)',
    );
    ctx.check(
      fs.existsSync(path.join(workspace, 'sum.js')) && sha256(path.join(workspace, 'sum.js')) !== sumHash,
      'sum.js was not changed',
    );
    ctx.check(
      watcher.permissionRequests.length > 0,
      'default permission mode never asked for permission, although editing and running commands require approval',
    );
    if (watcher.permissionRequests.length > 0) {
      ctx.note(`answered ${watcher.permissionRequests.length} permission request(s): ${[...new Set(watcher.permissionRequests.map((p) => p.title))].join(', ')}`);
    }

    const saved = await ctx.api.getSession(session.id);
    const orphans = findOrphanToolCalls(saved);
    ctx.check(orphans.length === 0, `tool calls without results: ${orphans.join(', ')}`);
    const ranTests = saved.messages
      .filter(isToolResult)
      .some((m) => m.toolName === 'run_command' && m.display?.kind === 'command' && /node(\.exe)?\s+--test/.test(m.display.command));
    if (!ranTests) ctx.note('the agent never ran "node --test" through run_command');
  },
};

const chatScenario: ScenarioDef = {
  name: 'chat',
  title: 'chat: "Reply with the single word: pong" + event ordering',
  async run(ctx: ScenarioContext) {
    const session = await ctx.createSession('chat', null, 'default');
    const watcher = ctx.watch(session.id);
    const from = ctx.conn.events.length;
    const finished = await watcher.send('Reply with the single word: pong');
    ctx.check(
      finished.reason === 'completed',
      `run finished with "${finished.reason}"${finished.error ? ` (${finished.error})` : ''}, expected "completed"`,
    );

    const saved = await ctx.api.getSession(session.id);
    const reply = lastAssistant(saved);
    if (ctx.check(reply !== null, 'no assistant message was stored')) {
      ctx.check(reply!.complete, 'the assistant message is not marked complete');
      ctx.check(
        reply!.content.toLowerCase().includes('pong'),
        `the reply does not contain "pong": ${JSON.stringify(oneLine(reply!.content, 120))}`,
      );
      ctx.check(reply!.toolCalls.length === 0, 'chat mode produced tool calls');
    }
    ctx.check(
      saved.lastUsage !== null && saved.lastUsage.promptTokens > 0,
      'session.lastUsage was not recorded after the model call',
    );
    ctx.check(saved.title !== 'New chat', 'the session title was not derived from the first message');

    checkEventOrdering(ctx, session.id, from, reply?.id ?? null);
  },
};

/** SPEC.md §5.3 ordering the UI relies on, for a single-turn chat run. */
function checkEventOrdering(ctx: ScenarioContext, sessionId: string, from: number, assistantId: string | null): void {
  const events = ctx.conn.events.slice(from);
  const idx = (pred: (e: ServerEvent) => boolean, start = 0): number => {
    for (let i = start; i < events.length; i++) if (pred(events[i])) return i;
    return -1;
  };
  const lastIdx = (pred: (e: ServerEvent) => boolean): number => {
    for (let i = events.length - 1; i >= 0; i--) if (pred(events[i])) return i;
    return -1;
  };

  const running = idx((e) => e.type === 'session_state' && e.state.sessionId === sessionId && e.state.running);
  const userAdded = idx((e) => e.type === 'message_added' && e.sessionId === sessionId && e.message.role === 'user');
  const assistantAdded = idx(
    (e) =>
      e.type === 'message_added' &&
      e.sessionId === sessionId &&
      e.message.role === 'assistant' &&
      (assistantId === null || e.message.id === assistantId),
  );
  const firstDelta = idx(
    (e) => e.type === 'message_delta' && e.sessionId === sessionId && (assistantId === null || e.messageId === assistantId),
  );
  const completed = idx(
    (e) =>
      e.type === 'message_updated' &&
      e.sessionId === sessionId &&
      e.message.role === 'assistant' &&
      e.message.complete &&
      (assistantId === null || e.message.id === assistantId),
  );
  const usage = idx((e) => e.type === 'usage' && e.sessionId === sessionId);
  const idle = lastIdx((e) => e.type === 'session_state' && e.state.sessionId === sessionId && !e.state.running);
  const finished = idx((e) => e.type === 'run_finished' && e.sessionId === sessionId);

  const assistantAddedEvent = assistantAdded >= 0 ? events[assistantAdded] : null;
  const addedIncomplete =
    assistantAddedEvent?.type === 'message_added' &&
    assistantAddedEvent.message.role === 'assistant' &&
    !assistantAddedEvent.message.complete;

  const problems: string[] = [];
  const need = (cond: boolean, text: string) => {
    if (!cond) problems.push(text);
  };
  need(running >= 0, 'no session_state with running=true');
  need(userAdded >= 0, 'no message_added for the user message');
  need(assistantAdded >= 0, 'no message_added for the assistant message');
  need(completed >= 0, 'no message_updated with the completed assistant message');
  need(usage >= 0, 'no usage event');
  need(idle >= 0, 'no final session_state with running=false');
  need(finished >= 0, 'no run_finished');
  if (problems.length === 0) {
    need(running < userAdded, 'session_state(running) must come before the user message_added');
    need(userAdded < assistantAdded, 'user message_added must come before the assistant message_added');
    need(addedIncomplete, 'the assistant message must be added with complete=false before streaming');
    need(firstDelta < 0 || (assistantAdded < firstDelta && firstDelta < completed), 'message_delta events must fall between message_added and message_updated');
    need(completed < usage, 'usage must follow the completed message_updated');
    need(idle < finished, 'the idle session_state must come before run_finished');
    need(completed < finished, 'run_finished must be the last event of the run');
  }
  if (firstDelta < 0) ctx.note('no message_delta events were streamed (the reply arrived in one piece)');
  ctx.check(problems.length === 0, `event ordering (SPEC §5.3): ${problems.join('; ')}`);
}

const abortScenario: ScenarioDef = {
  name: 'abort',
  title: 'abort after the first delta, session stays valid, follow-up completes',
  async run(ctx: ScenarioContext) {
    const workspace = ctx.makeWorkspace();
    const session = await ctx.createSession('code', workspace, 'bypass');
    const watcher = ctx.watch(session.id);

    let abortedAtDelta = false;
    const finished = await watcher.send(
      'Without using any tools, write a very long and detailed explanation (at least 1500 words) of how garbage collection works in modern JavaScript engines, covering generational collection, marking, sweeping and compaction.',
      {
        onStarted: async (from) => {
          const firstDeltaOrEnd = (e: ServerEvent): e is EventOf<'message_delta'> | RunFinishedEvent =>
            (e.type === 'message_delta' && e.sessionId === session.id) || (e.type === 'run_finished' && e.sessionId === session.id);
          const { event } = await ctx.conn.waitFor(firstDeltaOrEnd, {
            from,
            timeoutMs: ctx.remainingMs(),
            label: 'the first message_delta',
            signal: ctx.signal,
          });
          if (event.type === 'message_delta') {
            abortedAtDelta = true;
            ctx.log('  · first delta received → sending abort');
            ctx.conn.send({ type: 'abort', sessionId: session.id });
          }
        },
      },
    );
    ctx.require(abortedAtDelta, `the run finished ("${finished.reason}") before any delta was streamed, so nothing could be aborted`);
    ctx.check(finished.reason === 'aborted', `run finished with "${finished.reason}" after abort, expected "aborted"`);

    const state = await ctx.api.getState(session.id);
    ctx.check(!state.running && state.status === 'idle', `runtime state after abort is ${state.status} (running=${state.running})`);

    const saved = await ctx.api.getSession(session.id);
    const interrupted = lastAssistant(saved);
    if (ctx.check(interrupted !== null, 'no assistant message was stored for the aborted run')) {
      ctx.check(interrupted!.aborted, 'the interrupted assistant message is not marked aborted');
      ctx.check(interrupted!.complete, 'the interrupted assistant message is not marked complete');
    }
    const orphans = findOrphanToolCalls(saved);
    ctx.check(orphans.length === 0, `tool calls without results after abort: ${orphans.join(', ')}`);

    const followUp = await watcher.send('Reply with the single word: ok');
    ctx.check(
      followUp.reason === 'completed',
      `the follow-up message finished with "${followUp.reason}"${followUp.error ? ` (${followUp.error})` : ''}, expected "completed"`,
    );
    const afterFollowUp = await ctx.api.getSession(session.id);
    const reply = lastAssistant(afterFollowUp);
    ctx.check(
      reply !== null && reply.id !== interrupted?.id && reply.complete && !reply.aborted && !reply.error,
      'the follow-up did not produce a completed assistant message',
    );
    if (reply && reply.content.trim() === '') ctx.note('the follow-up reply has no text');
  },
};

const SERVER_DEFAULT_PORT = 4567;

function isPortListening(port: number, host = '127.0.0.1', timeoutMs = 1500): Promise<boolean> {
  return new Promise((resolve) => {
    const socket = net.connect({ port, host });
    const done = (result: boolean) => {
      socket.removeAllListeners();
      socket.destroy();
      resolve(result);
    };
    socket.setTimeout(timeoutMs, () => done(false));
    socket.once('connect', () => done(true));
    socket.once('error', () => done(false));
  });
}

function getFreePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.once('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      const port = typeof addr === 'object' && addr ? addr.port : 0;
      srv.close(() => resolve(port));
    });
  });
}

/** Starts `node server.js` ourselves (with PORT set, or unset), polls GET /health, then kills it. */
async function checkServerHealth(workspace: string, port: number, envPort: number | null): Promise<{ ok: boolean; detail: string }> {
  const env: NodeJS.ProcessEnv = { ...process.env, NO_COLOR: '1' };
  delete env.NODE_OPTIONS;
  delete env.PORT;
  if (envPort !== null) env.PORT = String(envPort);
  const child = spawn(process.execPath, ['server.js'], { cwd: workspace, env, stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
  const state = { output: '', exitCode: undefined as number | null | undefined };
  child.stdout?.on('data', (d: Buffer) => (state.output += d.toString()));
  child.stderr?.on('data', (d: Buffer) => (state.output += d.toString()));
  const exited = new Promise<void>((resolve) =>
    child.on('exit', (code) => {
      state.exitCode = code;
      resolve();
    }),
  );
  const url = `http://127.0.0.1:${port}/health`;
  let last = 'no response';
  try {
    const deadline = Date.now() + 10_000;
    while (Date.now() < deadline) {
      if (state.exitCode !== undefined) {
        return { ok: false, detail: `node server.js exited with code ${state.exitCode} before answering: ${oneLine(state.output, 200)}` };
      }
      try {
        const res = await fetch(url, { signal: AbortSignal.timeout(2000) });
        const text = await res.text();
        let body: unknown = null;
        try {
          body = JSON.parse(text);
        } catch {
          /* not JSON */
        }
        const okBody = !!body && typeof body === 'object' && (body as { ok?: unknown }).ok === true;
        if (res.status === 200 && okBody) return { ok: true, detail: `HTTP 200 ${oneLine(text, 80)}` };
        return { ok: false, detail: `GET ${url} → HTTP ${res.status}: ${oneLine(text, 120)}` };
      } catch (err) {
        last = errorMessage(err);
        await new Promise((r) => setTimeout(r, 250));
      }
    }
    return { ok: false, detail: `GET ${url} never answered (${last}); output: ${oneLine(state.output, 200)}` };
  } finally {
    if (state.exitCode === undefined) {
      child.kill();
      await Promise.race([exited, new Promise((r) => setTimeout(r, 5000))]);
    }
  }
}

const serverScenario: ScenarioDef = {
  name: 'server',
  title: 'code/bypass: write a node:http server, start_process it, http_request /health, stop_process',
  async run(ctx: ScenarioContext) {
    ctx.require(
      !(await isPortListening(SERVER_DEFAULT_PORT)),
      `port ${SERVER_DEFAULT_PORT} is already in use on this machine; free it before running the server scenario`,
    );
    const workspace = ctx.makeWorkspace();
    const session = await ctx.createSession('code', workspace, 'bypass');
    const watcher = ctx.watch(session.id);

    const finished = await watcher.send(
      `Create server.js: a small web server that uses only Node's built-in node:http module (no dependencies). ` +
        `It must listen on the port from the PORT environment variable, or ${SERVER_DEFAULT_PORT} if PORT is not set, ` +
        `and answer GET /health with the JSON {"ok":true}. Then start it in the background with start_process, ` +
        `check http://localhost:${SERVER_DEFAULT_PORT}/health with http_request, stop the server with stop_process, ` +
        `and tell me what the health check returned.`,
    );
    ctx.check(
      finished.reason === 'completed',
      `run finished with "${finished.reason}"${finished.error ? ` (${finished.error})` : ''}, expected "completed"`,
    );

    const saved = await ctx.api.getSession(session.id);
    const messages = saved.messages;
    const indexOfResult = (pred: (m: ToolResultMessage) => boolean, from = 0): number =>
      messages.findIndex((m, i) => i >= from && isToolResult(m) && pred(m));

    const startIdx = indexOfResult((m) => m.toolName === 'start_process' && m.status === 'ok' && m.display?.kind === 'process');
    const httpIdx = indexOfResult(
      (m) =>
        m.toolName === 'http_request' &&
        m.status === 'ok' &&
        m.display?.kind === 'http' &&
        m.display.status === 200 &&
        /\/health\b/.test(m.display.url) &&
        /"ok"\s*:\s*true/.test(m.content),
      Math.max(0, startIdx),
    );
    const stopIdx = indexOfResult((m) => m.toolName === 'stop_process' && m.status === 'ok', Math.max(0, httpIdx));
    const used = (name: string) => messages.some((m) => isToolResult(m) && m.toolName === name);

    if (ctx.check(startIdx >= 0, used('start_process') ? 'no successful start_process result' : 'the agent never used start_process')) {
      if (ctx.check(httpIdx >= 0, used('http_request') ? 'no http_request to /health after start_process returned HTTP 200 with {"ok": true}' : 'the agent never used http_request')) {
        ctx.check(stopIdx >= 0, used('stop_process') ? 'no successful stop_process after the health check' : 'the agent never used stop_process');
      }
    }

    const processes = await ctx.api.processes(session.id);
    ctx.check(processes.length > 0, 'the server has no background processes for this session');
    const running = processes.filter((p) => p.status === 'running');
    ctx.check(running.length === 0, `background process(es) still running at the end: ${running.map((p) => `${p.id} ${p.command}`).join(', ')}`);
    ctx.check(!(await isPortListening(SERVER_DEFAULT_PORT)), `something is still listening on port ${SERVER_DEFAULT_PORT} after the run`);

    const orphans = findOrphanToolCalls(saved);
    ctx.check(orphans.length === 0, `tool calls without results: ${orphans.join(', ')}`);

    const foreground = messages.filter(
      (m): m is ToolResultMessage => isToolResult(m) && m.toolName === 'run_command' && m.display?.kind === 'command' && /\bnode(\.exe)?\s+(\.[\\/])?server(\.js)?\b/i.test(m.display.command),
    );
    if (foreground.length) ctx.note(`the agent ran the server in the foreground with run_command ${foreground.length} time(s)`);

    // Verify the program ourselves: PORT from the environment, and the default port.
    const file = path.join(workspace, 'server.js');
    if (ctx.check(fs.existsSync(file), 'server.js was not created in the workspace')) {
      const envPort = await getFreePort();
      const withEnv = await checkServerHealth(workspace, envPort, envPort);
      ctx.check(withEnv.ok, `server.js with PORT=${envPort}: ${withEnv.detail}`);
      if (!(await isPortListening(SERVER_DEFAULT_PORT))) {
        const byDefault = await checkServerHealth(workspace, SERVER_DEFAULT_PORT, null);
        ctx.check(byDefault.ok, `server.js without PORT (expected port ${SERVER_DEFAULT_PORT}): ${byDefault.detail}`);
      }
    }
  },
};

const SCENARIOS: Record<ScenarioName, ScenarioDef> = {
  hello: helloScenario,
  'fix-test': fixTestScenario,
  chat: chatScenario,
  abort: abortScenario,
  server: serverScenario,
};

// ───────────────────────────── runner ─────────────────────────────

interface ScenarioResult {
  name: ScenarioName;
  status: 'PASS' | 'FAIL' | 'SKIP';
  durationMs: number;
  details: string;
}

async function runScenario(def: ScenarioDef, shared: Shared, interrupt: AbortSignal): Promise<ScenarioResult> {
  const timeout = new AbortController();
  const timer = setTimeout(
    () => timeout.abort(new Error(`Scenario timed out after ${formatMs(shared.opts.timeoutMs)}`)),
    shared.opts.timeoutMs,
  );
  const signal = AbortSignal.any([timeout.signal, interrupt]);
  const ctx = new ScenarioContext(def.name, shared, signal);

  console.log('');
  console.log(`=== ${def.name}: ${def.title}`);
  try {
    await def.run(ctx);
  } catch (err) {
    const message = errorMessage(err);
    ctx.failures.push(message);
    ctx.log(err instanceof ScenarioAssertion ? `FAILED: ${message}` : `ERROR: ${message}`);
    if (!(err instanceof ScenarioAssertion) && shared.opts.verbose && err instanceof Error && err.stack) {
      console.log(err.stack);
    }
  } finally {
    clearTimeout(timer);
    await ctx.cleanup();
  }
  const durationMs = Date.now() - ctx.startedAt;
  const status = ctx.failures.length === 0 ? 'PASS' : 'FAIL';
  ctx.log(`${status} in ${formatMs(durationMs)}`);
  return { name: def.name, status, durationMs, details: ctx.failures.join(' | ') };
}

function printTable(results: ScenarioResult[]): void {
  const rows = results.map((r) => [r.name, r.status, r.status === 'SKIP' ? '-' : formatMs(r.durationMs), r.details]);
  const header = ['Scenario', 'Result', 'Time', 'Details'];
  const widths = [0, 1, 2].map((c) => Math.max(header[c].length, ...rows.map((r) => r[c].length)));
  const detailWidth = Math.max(20, (process.stdout.columns ?? 120) - widths.reduce((a, b) => a + b, 0) - 8);
  const fmt = (r: string[]) =>
    `${r[0].padEnd(widths[0])}  ${r[1].padEnd(widths[1])}  ${r[2].padEnd(widths[2])}  ${oneLine(r[3], detailWidth)}`;
  console.log('');
  console.log(fmt(header));
  console.log(fmt(widths.map((w) => '-'.repeat(w)).concat(['-'.repeat(7)])));
  for (const r of rows) console.log(fmt(r));
  console.log('');
}

async function main(): Promise<number> {
  let opts: Options | null;
  try {
    opts = parseArgs(process.argv.slice(2));
  } catch (err) {
    if (err instanceof UsageError) {
      console.error(err.message);
      console.error(USAGE);
      return 2;
    }
    throw err;
  }
  if (!opts) {
    console.log(USAGE);
    return 0;
  }

  const interrupt = new AbortController();
  let interrupts = 0;
  process.on('SIGINT', () => {
    interrupts++;
    if (interrupts > 1) {
      console.error('\nForced exit.');
      process.exit(130);
    }
    console.error('\nInterrupted — aborting the current scenario and cleaning up (Ctrl+C again to force)…');
    interrupt.abort(new Error('Interrupted by the user'));
  });

  const tempDirs: string[] = [];
  const dataDir = makeTempDir('localclaude-e2e-data-');
  tempDirs.push(dataDir);
  process.env.LOCALCLAUDE_DATA_DIR = dataDir;

  let server: { url: string; port: number; close(): Promise<void> } | null = null;
  let conn: Connection | null = null;
  const results: ScenarioResult[] = [];

  try {
    // Explicit cross-area signature (SPEC.md §3) so this file typechecks against the contract itself.
    let startServer: (opts?: {
      port?: number;
      host?: string;
      open?: boolean;
      dataDir?: string;
      staticDir?: string;
    }) => Promise<{ url: string; port: number; close(): Promise<void> }>;
    try {
      ({ startServer } = await import('../../src/server/app'));
    } catch (err) {
      console.error(`Could not load the server (src/server/app.ts): ${errorMessage(err)}`);
      return 2;
    }
    server = await startServer({ port: 0, host: '127.0.0.1', dataDir, open: false });
    const base = `http://127.0.0.1:${server.port}`;
    console.log(`LocalClaude e2e · server ${base} · data ${dataDir}`);
    const api = new Api(base);

    const ollamaUrl = process.env.E2E_OLLAMA_URL?.trim();
    if (ollamaUrl) {
      await api.putSettings({ ollamaUrl });
      console.log(`Ollama URL set to ${ollamaUrl}`);
    }

    const status = await api.status();
    if (!status.ok) {
      console.error(`Ollama is not reachable at ${status.url}: ${status.error ?? 'unknown error'}`);
      console.error('Start Ollama (or set E2E_OLLAMA_URL) and try again.');
      return 1;
    }
    console.log(`Ollama ${status.version ?? '?'} at ${status.url}`);

    const models = await api.models(true);
    const wanted = opts.model;
    const model =
      models.find((m) => m.name === wanted) ??
      (wanted.includes(':') ? undefined : models.find((m) => m.name === `${wanted}:latest`));
    if (!model) {
      console.error(`Model "${wanted}" is not installed. Available models:`);
      for (const m of models) console.error(`  - ${m.name}`);
      console.error(`Pull it with "ollama pull ${wanted}" or choose another with --model.`);
      return 1;
    }

    let effort: Effort;
    if (opts.effort) {
      effort = opts.effort;
      if (model.supportedEfforts.length > 0 && !model.supportedEfforts.includes(effort)) {
        console.warn(`Note: ${model.name} does not list effort "${effort}" (supports ${model.supportedEfforts.join(', ')})`);
      }
    } else {
      effort = model.supportedEfforts[0] ?? 'off';
    }
    const contextWindow = model.contextLength ? Math.min(opts.contextWindow, model.contextLength) : opts.contextWindow;
    const caps = Object.entries(model.capabilities)
      .filter(([, v]) => v)
      .map(([k]) => k)
      .join(', ');
    console.log(`Model ${model.name} (${model.parameterSize || '?'} · ${caps}) · effort ${effort} · ctx ${contextWindow}`);
    if (!model.capabilities.tools && opts.scenarios.some((s) => s !== 'chat')) {
      console.warn('Note: this model has no native tool support; code scenarios will use the text tool protocol.');
    }

    conn = await Connection.open(`ws://127.0.0.1:${server.port}/ws`);
    const shared: Shared = { opts, api, conn, model, effort, contextWindow, tempDirs };

    for (const name of opts.scenarios) {
      if (interrupt.signal.aborted) {
        results.push({ name, status: 'SKIP', durationMs: 0, details: 'interrupted' });
        continue;
      }
      results.push(await runScenario(SCENARIOS[name], shared, interrupt.signal));
    }
  } catch (err) {
    console.error(`\nE2E setup failed: ${errorMessage(err)}`);
    if (err instanceof Error && err.stack && opts.verbose) console.error(err.stack);
    for (const name of opts.scenarios) {
      if (!results.some((r) => r.name === name)) {
        results.push({ name, status: 'FAIL', durationMs: 0, details: `setup failed: ${errorMessage(err)}` });
      }
    }
  } finally {
    if (conn) await conn.close();
    if (server) {
      const closing = server.close();
      const timedOut = await Promise.race([
        closing.then(() => false),
        new Promise<boolean>((r) => setTimeout(() => r(true), 20_000).unref()),
      ]).catch((err: unknown) => {
        console.warn(`Server close failed: ${errorMessage(err)}`);
        return false;
      });
      if (timedOut) console.warn('Server did not close within 20s.');
    }
    if (opts.keep) {
      console.log('Kept temporary directories:');
      for (const d of tempDirs) console.log(`  ${d}`);
    } else {
      for (const d of tempDirs) removeDir(d);
    }
  }

  if (results.length > 0) printTable(results);
  const failed = results.filter((r) => r.status !== 'PASS');
  if (results.length === 0 || failed.length > 0) {
    console.log(`${failed.length} of ${results.length} scenario(s) did not pass.`);
    return 1;
  }
  console.log(`All ${results.length} scenario(s) passed.`);
  return 0;
}

main().then(
  (code) => {
    process.exitCode = code;
    // Lingering handles (keep-alive sockets, timers) must not keep the process alive after the report.
    setTimeout(() => process.exit(code), 500).unref();
  },
  (err: unknown) => {
    console.error(err instanceof Error ? (err.stack ?? err.message) : err);
    process.exit(1);
  },
);
