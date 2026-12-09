import { spawn, spawnSync, type ChildProcess } from 'node:child_process';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import type { McpServerSpec, McpToolInfo } from '../../shared/mcp';
import { appVersion } from '../appPaths';
import { killProcessTree } from '../tools/shell';

/**
 * Minimal MCP client over stdio (newline-delimited JSON-RPC 2.0): initialize → notifications/initialized →
 * tools/list → tools/call. Answers the server's `ping` and `roots/list`; refreshes tools on
 * `notifications/tools/list_changed`. No sampling / elicitation (those requests get "method not found").
 */

export const MCP_PROTOCOL_VERSIONS: readonly string[] = ['2025-06-18', '2025-03-26', '2024-11-05'];
const CLIENT_NAME = 'Somnus AI DevTool';
const MAX_LINE_CHARS = 16 * 1024 * 1024;
const STDERR_TAIL_LINES = 40;
const GRACEFUL_EXIT_MS = 1500;

export type McpContent =
  | { type: 'text'; text: string }
  | { type: 'image'; data: string; mimeType: string }
  | { type: 'audio'; data: string; mimeType: string }
  | { type: 'resource'; resource: { uri: string; mimeType?: string; text?: string; blob?: string } }
  | { type: 'resource_link'; uri: string; name?: string; description?: string; mimeType?: string }
  | { type: string; [key: string]: unknown };

export interface McpCallResult {
  content: McpContent[];
  isError: boolean;
  structuredContent: unknown;
}

export class McpError extends Error {
  constructor(
    message: string,
    readonly code: number | null = null,
    readonly data?: unknown,
  ) {
    super(message);
    this.name = 'McpError';
  }
}

export interface McpClientOptions {
  /** Working directory for the server process (the workspace unless the spec names one) */
  cwd: string;
  env?: NodeJS.ProcessEnv;
  /** Default timeout of tools/call (ms), default 120 000 */
  requestTimeoutMs?: number;
  /** Timeout of initialize + tools/list (ms), default 20 000 */
  initTimeoutMs?: number;
  /** Roots reported to the server (`roots/list`), default [cwd] */
  roots?: string[];
  onToolsChanged?: (tools: McpToolInfo[]) => void;
  onLog?: (level: string, text: string) => void;
  onExit?: (info: { code: number | null; error: string | null }) => void;
}

type JsonRpcId = number | string;
interface Pending {
  resolve: (value: unknown) => void;
  reject: (err: Error) => void;
  timer: NodeJS.Timeout | null;
}

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

/**
 * Windows: `npx`, `npm`, `uvx` … are `.cmd` shims that Node refuses to spawn without a shell. Resolve the command on
 * PATH: prefer an `.exe`, fall back to a shim run through the shell. Elsewhere the command is used as is.
 */
export function resolveCommand(command: string, platform: NodeJS.Platform = process.platform): { file: string; shell: boolean } {
  if (platform !== 'win32') return { file: command, shell: false };
  if (/\.(cmd|bat)$/i.test(command)) return { file: command, shell: true };
  if (/\.[A-Za-z0-9]{1,4}$/.test(command) || /[\\/]/.test(command)) return { file: command, shell: false };
  let lines: string[] = [];
  try {
    const found = spawnSync('where', [command], { encoding: 'utf8', windowsHide: true, timeout: 3000 });
    if (found.status === 0 && typeof found.stdout === 'string') {
      lines = found.stdout.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
    }
  } catch {
    lines = [];
  }
  const exe = lines.find((l) => /\.exe$/i.test(l));
  if (exe) return { file: exe, shell: false };
  const shim = lines.find((l) => /\.(cmd|bat)$/i.test(l));
  if (shim) return { file: shim, shell: true };
  return { file: command, shell: false };
}

function quoteForCmd(arg: string): string {
  if (arg === '') return '""';
  if (!/[\s"&|<>^()]/.test(arg)) return arg;
  return `"${arg.replace(/"/g, '\\"')}"`;
}

function toToolInfo(raw: unknown): McpToolInfo | null {
  if (!isPlainObject(raw) || typeof raw.name !== 'string' || !raw.name.trim()) return null;
  const ann = isPlainObject(raw.annotations) ? raw.annotations : {};
  const readOnly = ann.readOnlyHint === true;
  const destructive = readOnly ? false : ann.destructiveHint !== false;
  const schema = isPlainObject(raw.inputSchema) ? raw.inputSchema : { type: 'object', properties: {} };
  return {
    name: raw.name.trim(),
    title: typeof raw.title === 'string' ? raw.title : typeof ann.title === 'string' ? ann.title : null,
    description: typeof raw.description === 'string' ? raw.description.trim() : '',
    inputSchema: schema,
    readOnly,
    destructive,
  };
}

export class McpClient {
  readonly label: string;
  pid: number | null = null;
  exited = false;
  exitCode: number | null = null;
  spawnError: string | null = null;
  serverInfo: { name: string; version: string } | null = null;
  protocolVersion: string | null = null;
  instructions: string | null = null;
  tools: McpToolInfo[] = [];
  readonly exited$: Promise<void>;

  private child: ChildProcess | null = null;
  private nextId = 1;
  private readonly pending = new Map<JsonRpcId, Pending>();
  private stdoutBuffer = '';
  private stderrBuffer = '';
  private readonly stderrLines: string[] = [];
  private resolveExit!: () => void;
  private stopping = false;
  private initialized = false;
  private toolsCapability = false;

  constructor(
    readonly spec: McpServerSpec,
    private readonly opts: McpClientOptions,
  ) {
    this.label = `MCP server "${spec.id}"`;
    this.exited$ = new Promise<void>((resolve) => {
      this.resolveExit = resolve;
    });
  }

  /** Spawns the server, negotiates the protocol and lists its tools. Rejects (and kills the process) on failure. */
  async start(): Promise<void> {
    this.spawnProcess();
    const initTimeout = this.opts.initTimeoutMs ?? 20_000;
    try {
      const init = await this.request(
        'initialize',
        {
          protocolVersion: MCP_PROTOCOL_VERSIONS[0],
          capabilities: { roots: { listChanged: false } },
          clientInfo: { name: CLIENT_NAME, version: safeAppVersion() },
        },
        initTimeout,
      );
      const result = isPlainObject(init) ? init : {};
      const version = typeof result.protocolVersion === 'string' ? result.protocolVersion : '';
      if (!MCP_PROTOCOL_VERSIONS.includes(version)) {
        throw new McpError(`speaks MCP protocol "${version || 'unknown'}"; supported: ${MCP_PROTOCOL_VERSIONS.join(', ')}`);
      }
      this.protocolVersion = version;
      const info = isPlainObject(result.serverInfo) ? result.serverInfo : null;
      this.serverInfo = info ? { name: String(info.name ?? ''), version: String(info.version ?? '') } : null;
      this.instructions = typeof result.instructions === 'string' && result.instructions.trim() ? result.instructions.trim().slice(0, 4000) : null;
      const caps = isPlainObject(result.capabilities) ? result.capabilities : {};
      this.toolsCapability = caps.tools !== undefined;
      this.notify('notifications/initialized', {});
      this.initialized = true;
      if (this.toolsCapability) await this.refreshTools(initTimeout);
      else this.tools = [];
    } catch (err) {
      await this.stop();
      throw err instanceof McpError ? err : new McpError(errorText(err));
    }
  }

  /** tools/list with cursor pagination. */
  async refreshTools(timeoutMs = this.opts.initTimeoutMs ?? 20_000): Promise<McpToolInfo[]> {
    const tools: McpToolInfo[] = [];
    let cursor: string | undefined;
    for (let page = 0; page < 20; page++) {
      const res = await this.request('tools/list', cursor ? { cursor } : {}, timeoutMs);
      const list = isPlainObject(res) && Array.isArray(res.tools) ? res.tools : [];
      for (const raw of list) {
        const info = toToolInfo(raw);
        if (info && !tools.some((t) => t.name === info.name)) tools.push(info);
      }
      const next = isPlainObject(res) && typeof res.nextCursor === 'string' && res.nextCursor ? res.nextCursor : undefined;
      if (!next) break;
      cursor = next;
    }
    this.tools = tools;
    return tools;
  }

  async callTool(name: string, args: Record<string, unknown>, opts: { timeoutMs?: number; signal?: AbortSignal } = {}): Promise<McpCallResult> {
    if (!this.initialized) throw new McpError(`${this.label} is not initialized`);
    const timeoutMs = opts.timeoutMs ?? this.opts.requestTimeoutMs ?? 120_000;
    const id = this.nextId++;
    const raw = await this.requestWithId(id, 'tools/call', { name, arguments: args ?? {} }, timeoutMs, opts.signal);
    const result = isPlainObject(raw) ? raw : {};
    const content = Array.isArray(result.content) ? (result.content.filter(isPlainObject) as McpContent[]) : [];
    return { content, isError: result.isError === true, structuredContent: result.structuredContent };
  }

  stderrTail(lines = 12): string {
    return this.stderrLines.slice(-lines).join('\n');
  }

  describeExit(): string {
    const parts: string[] = [];
    if (this.spawnError) parts.push(`could not start (${this.spawnError})`);
    else parts.push(`exited${this.exitCode !== null ? ` with code ${this.exitCode}` : ''}`);
    const tail = this.stderrTail(6).trim();
    if (tail) parts.push(`\n${tail}`);
    return parts.join('');
  }

  /** Closes stdin (well-behaved servers exit), then kills the process tree if it is still there. */
  async stop(): Promise<void> {
    this.stopping = true;
    if (this.exited) return;
    try {
      this.child?.stdin?.end();
    } catch {
      /* ignore */
    }
    const gone = await this.waitExit(GRACEFUL_EXIT_MS);
    if (gone) return;
    try {
      if (this.pid) await killProcessTree(this.pid);
      else this.child?.kill();
    } catch {
      /* ignore */
    }
    await this.waitExit(5000);
  }

  private async waitExit(timeoutMs: number): Promise<boolean> {
    if (this.exited) return true;
    let timer: NodeJS.Timeout | undefined;
    const done = await Promise.race([
      this.exited$.then(() => true),
      new Promise<boolean>((resolve) => {
        timer = setTimeout(() => resolve(false), timeoutMs);
        timer.unref?.();
      }),
    ]);
    clearTimeout(timer);
    return done;
  }

  // ───────── process ─────────

  private spawnProcess(): void {
    const { file, shell } = resolveCommand(this.spec.command);
    const env: NodeJS.ProcessEnv = { ...(this.opts.env ?? process.env), NO_COLOR: '1', ...this.spec.env };
    const cwd = this.spec.cwd ?? this.opts.cwd;
    let child: ChildProcess | null = null;
    try {
      child = shell
        ? spawn([quoteForCmd(file), ...this.spec.args.map(quoteForCmd)].join(' '), { cwd, env, stdio: ['pipe', 'pipe', 'pipe'], windowsHide: true, shell: true })
        : spawn(file, [...this.spec.args], { cwd, env, stdio: ['pipe', 'pipe', 'pipe'], windowsHide: true, detached: process.platform !== 'win32' });
    } catch (err) {
      this.spawnError = errorText(err);
    }
    this.child = child;
    this.pid = child?.pid ?? null;
    if (!child) {
      queueMicrotask(() => this.finish(null));
      return;
    }
    const decoderOut = new TextDecoder('utf-8');
    const decoderErr = new TextDecoder('utf-8');
    child.stdout?.on('data', (d: Buffer) => this.onStdout(decoderOut.decode(d, { stream: true })));
    child.stderr?.on('data', (d: Buffer) => this.onStderr(decoderErr.decode(d, { stream: true })));
    child.stdin?.on('error', () => undefined);
    child.on('error', (err) => {
      this.spawnError = err.message;
      this.finish(null);
    });
    child.on('close', (code) => this.finish(code));
  }

  private finish(code: number | null): void {
    if (this.exited) return;
    this.exited = true;
    this.exitCode = code;
    this.flushBuffers();
    const reason = this.spawnError ? `could not start: ${this.spawnError}` : this.stopping ? null : `${this.label} ${this.describeExit()}`;
    for (const [id, p] of [...this.pending]) {
      this.pending.delete(id);
      if (p.timer) clearTimeout(p.timer);
      p.reject(new McpError(reason ?? `${this.label} was stopped`));
    }
    this.resolveExit();
    try {
      this.opts.onExit?.({ code, error: this.spawnError ? `could not start: ${this.spawnError}` : this.stopping ? null : this.describeExit() });
    } catch {
      /* ignore listener errors */
    }
  }

  private onStdout(text: string): void {
    this.stdoutBuffer += text;
    let nl = this.stdoutBuffer.indexOf('\n');
    while (nl >= 0) {
      const line = this.stdoutBuffer.slice(0, nl).replace(/\r$/, '');
      this.stdoutBuffer = this.stdoutBuffer.slice(nl + 1);
      this.handleLine(line);
      nl = this.stdoutBuffer.indexOf('\n');
    }
    if (this.stdoutBuffer.length > MAX_LINE_CHARS) {
      const line = this.stdoutBuffer;
      this.stdoutBuffer = '';
      this.handleLine(line);
    }
  }

  private onStderr(text: string): void {
    this.stderrBuffer += text;
    let nl = this.stderrBuffer.indexOf('\n');
    while (nl >= 0) {
      const line = this.stderrBuffer.slice(0, nl).replace(/\r$/, '');
      this.stderrBuffer = this.stderrBuffer.slice(nl + 1);
      this.pushStderr(line);
      nl = this.stderrBuffer.indexOf('\n');
    }
    if (this.stderrBuffer.length > 64 * 1024) {
      this.pushStderr(this.stderrBuffer.slice(0, 4000));
      this.stderrBuffer = '';
    }
  }

  private flushBuffers(): void {
    if (this.stdoutBuffer.trim()) this.handleLine(this.stdoutBuffer);
    this.stdoutBuffer = '';
    if (this.stderrBuffer.trim()) this.pushStderr(this.stderrBuffer);
    this.stderrBuffer = '';
  }

  private pushStderr(line: string): void {
    if (!line.trim()) return;
    this.stderrLines.push(line.length > 2000 ? `${line.slice(0, 1999)}…` : line);
    if (this.stderrLines.length > STDERR_TAIL_LINES) this.stderrLines.shift();
    try {
      this.opts.onLog?.('stderr', line);
    } catch {
      /* ignore */
    }
  }

  private handleLine(line: string): void {
    const t = line.trim();
    if (!t || (t[0] !== '{' && t[0] !== '[')) return;
    let msg: unknown;
    try {
      msg = JSON.parse(t);
    } catch {
      return;
    }
    for (const m of Array.isArray(msg) ? msg : [msg]) {
      if (isPlainObject(m)) this.dispatch(m);
    }
  }

  private dispatch(msg: Record<string, unknown>): void {
    const hasId = msg.id !== undefined && msg.id !== null;
    if (hasId && ('result' in msg || 'error' in msg) && !('method' in msg)) {
      const p = this.pending.get(msg.id as JsonRpcId);
      if (!p) return;
      this.pending.delete(msg.id as JsonRpcId);
      if (p.timer) clearTimeout(p.timer);
      if ('error' in msg && msg.error !== undefined && msg.error !== null) {
        const e = isPlainObject(msg.error) ? msg.error : { message: String(msg.error) };
        p.reject(new McpError(typeof e.message === 'string' ? e.message : 'unknown error', typeof e.code === 'number' ? e.code : null, e.data));
      } else {
        p.resolve(msg.result);
      }
      return;
    }
    if (typeof msg.method !== 'string') return;
    if (hasId) this.handleServerRequest(msg.id as JsonRpcId, msg.method, msg.params);
    else this.handleNotification(msg.method, msg.params);
  }

  private handleServerRequest(id: JsonRpcId, method: string, _params: unknown): void {
    if (method === 'ping') {
      this.write({ jsonrpc: '2.0', id, result: {} });
      return;
    }
    if (method === 'roots/list') {
      const roots = (this.opts.roots ?? [this.opts.cwd]).map((dir) => ({ uri: pathToFileURL(path.resolve(dir)).href, name: path.basename(dir) }));
      this.write({ jsonrpc: '2.0', id, result: { roots } });
      return;
    }
    this.write({ jsonrpc: '2.0', id, error: { code: -32601, message: `${CLIENT_NAME} does not support ${method}` } });
  }

  private handleNotification(method: string, params: unknown): void {
    if (method === 'notifications/tools/list_changed') {
      if (!this.initialized || !this.toolsCapability) return;
      this.refreshTools()
        .then((tools) => this.opts.onToolsChanged?.(tools))
        .catch(() => undefined);
      return;
    }
    if (method === 'notifications/message' && isPlainObject(params)) {
      const level = typeof params.level === 'string' ? params.level : 'info';
      const data = typeof params.data === 'string' ? params.data : JSON.stringify(params.data ?? '');
      try {
        this.opts.onLog?.(level, data);
      } catch {
        /* ignore */
      }
    }
  }

  private write(obj: unknown): boolean {
    if (this.exited || !this.child?.stdin || this.child.stdin.destroyed) return false;
    try {
      this.child.stdin.write(`${JSON.stringify(obj)}\n`);
      return true;
    } catch {
      return false;
    }
  }

  private notify(method: string, params: unknown): void {
    this.write({ jsonrpc: '2.0', method, params });
  }

  private request(method: string, params: unknown, timeoutMs: number): Promise<unknown> {
    const id = this.nextId++;
    return this.requestWithId(id, method, params, timeoutMs);
  }

  private requestWithId(id: number, method: string, params: unknown, timeoutMs: number, signal?: AbortSignal): Promise<unknown> {
    return new Promise<unknown>((resolve, reject) => {
      if (this.exited) {
        reject(new McpError(this.spawnError ? `${this.label} could not start: ${this.spawnError}` : `${this.label} ${this.describeExit()}`));
        return;
      }
      if (signal?.aborted) {
        reject(new McpError('cancelled'));
        return;
      }
      const cleanup = () => {
        this.pending.delete(id);
        if (entry.timer) clearTimeout(entry.timer);
        signal?.removeEventListener('abort', onAbort);
      };
      const onAbort = () => {
        cleanup();
        this.notify('notifications/cancelled', { requestId: id, reason: 'cancelled by the user' });
        reject(new McpError('cancelled'));
      };
      const entry: Pending = {
        resolve: (v) => {
          signal?.removeEventListener('abort', onAbort);
          resolve(v);
        },
        reject: (e) => {
          signal?.removeEventListener('abort', onAbort);
          reject(e);
        },
        timer: null,
      };
      if (timeoutMs > 0 && Number.isFinite(timeoutMs)) {
        entry.timer = setTimeout(() => {
          cleanup();
          this.notify('notifications/cancelled', { requestId: id, reason: 'timeout' });
          reject(new McpError(`${this.label} did not answer ${method} within ${Math.round(timeoutMs / 1000)} s`));
        }, timeoutMs);
        entry.timer.unref?.();
      }
      signal?.addEventListener('abort', onAbort, { once: true });
      this.pending.set(id, entry);
      if (!this.write({ jsonrpc: '2.0', id, method, params })) {
        cleanup();
        reject(new McpError(`${this.label} is not accepting input`));
      }
    });
  }
}

function safeAppVersion(): string {
  try {
    return appVersion();
  } catch {
    return '0.0.0';
  }
}
