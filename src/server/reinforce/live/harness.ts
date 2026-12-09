import { spawn, type ChildProcess } from 'node:child_process';
import { createHash } from 'node:crypto';
import fsp from 'node:fs/promises';
import path from 'node:path';
import type { LiveOutcomeLag } from '../../../shared/reinforce';
import { killProcessTree, stripAnsi } from '../../tools/shell';
import { sanitizeOutcomeLag } from './config';
import {
  LiveHarnessError,
  harnessAsset,
  harnessEnv,
  harnessScript,
  resolveInterpreter,
  sourceTagFor,
  type HarnessTool,
  type Interpreter,
  type LiveRuntime,
} from './paths';

/**
 * Process management for the LIVE harness (SPEC-PHASE3.md §9.1): long-lived JSON-lines children (policy runners with
 * per-decision timeouts and automatic restarts, the rewarder) and one-shot tools (replay, reward_test, dryrun, env_call,
 * evidence).
 * Every child is started without a shell and killed as a whole process tree.
 */

const START_TIMEOUT_MS = 60_000;
const START_RETRY_MS = 5_000;
const STDERR_TAIL_LINES = 30;
const MAX_LINE_CHARS = 8 * 1024 * 1024;

const activeChildren = new Set<number>();

/** PIDs of harness processes started by this server process. */
export function activeHarnessPids(): number[] {
  return [...activeChildren];
}

/** Kills every harness process this server started (shutdown safety net). */
export async function killAllHarnessProcesses(): Promise<void> {
  await Promise.allSettled([...activeChildren].map((pid) => killProcessTree(pid)));
  activeChildren.clear();
}

export class HarnessTimeoutError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'HarnessTimeoutError';
  }
}

export class HarnessExitError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'HarnessExitError';
  }
}

/** A failed decision: policy error, timeout (runner restarted) or runner crash. */
export class DecisionError extends Error {
  constructor(
    message: string,
    readonly timedOut: boolean,
  ) {
    super(message);
    this.name = 'DecisionError';
  }
}

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

// ───────────────────────────── decision explanation (SPEC-PHASE3.md §12.1) & reward delay (§13.1.6) ─────────────────────────────

/** Bounds of a reward delay declared by a reward module (`REWARD_DELAY_STEPS`). */
export const REWARD_DELAY_BOUNDS = { min: 1, max: 5000 } as const;
const MAX_SIGNALS = 40;
const MAX_REASONING_CHARS = 500;
const MAX_SIGNAL_TEXT_CHARS = 200;

export type SignalValue = number | string | boolean;

/** What a policy's `reasoning` / `signals` / `traded` look like once the harness validated them. */
export interface DecisionExplanation {
  /** one plain sentence on why it decided this (holds included); null when the policy gave none */
  reasoning: string | null;
  /** the named values it looked at; null when the policy gave none */
  signals: Record<string, SignalValue> | null;
  /** true when this decision is a trade (live: the order was sent; shadow / replay: it would have been) */
  traded: boolean;
}

/** One decision of a policy runner. */
export interface DecisionResult extends DecisionExplanation {
  action: unknown;
  ms: number;
}

/** A reward delay declared by a reward module, clamped into {@link REWARD_DELAY_BOUNDS}; null when not a number. */
export function clampRewardDelay(value: unknown): number | null {
  const n = typeof value === 'number' ? value : typeof value === 'string' && value.trim() ? Number(value) : Number.NaN;
  if (!Number.isFinite(n)) return null;
  return Math.min(REWARD_DELAY_BOUNDS.max, Math.max(REWARD_DELAY_BOUNDS.min, Math.round(n)));
}

function signalValueOf(value: unknown): SignalValue | null {
  if (typeof value === 'boolean') return value;
  if (typeof value === 'number') return Number.isFinite(value) ? value : null;
  if (typeof value === 'string') {
    const text = value.trim();
    if (!text) return null;
    return text.length <= MAX_SIGNAL_TEXT_CHARS ? text : `${text.slice(0, MAX_SIGNAL_TEXT_CHARS - 1)}…`;
  }
  return null;
}

/** Validated `reasoning` / `signals` / `traded` of one message level (undefined = the level says nothing). */
function explanationOf(source: Record<string, unknown>): Partial<DecisionExplanation> {
  const out: Partial<DecisionExplanation> = {};
  if (typeof source.reasoning === 'string') {
    const text = source.reasoning.replace(/\s+/g, ' ').trim();
    if (text) out.reasoning = text.length <= MAX_REASONING_CHARS ? text : `${text.slice(0, MAX_REASONING_CHARS - 1)}…`;
  }
  const signals = source.signals;
  if (signals && typeof signals === 'object' && !Array.isArray(signals)) {
    const flat: Record<string, SignalValue> = {};
    let count = 0;
    for (const [key, value] of Object.entries(signals as Record<string, unknown>)) {
      const shown = signalValueOf(value);
      if (shown === null) continue;
      flat[key] = shown;
      if (++count >= MAX_SIGNALS) break;
    }
    if (count) out.signals = flat;
  }
  const traded = source.traded;
  if (typeof traded === 'boolean') out.traded = traded;
  else if (typeof traded === 'number' && Number.isFinite(traded)) out.traded = traded !== 0;
  else if (typeof traded === 'string') out.traded = ['true', 'yes', '1'].includes(traded.trim().toLowerCase());
  return out;
}

/**
 * The explanation carried by an `action` message: the runner lifts `reasoning` / `signals` / `traded` to the message
 * level; the action object itself is read as a fallback (older harness copies, replay step lines), so a policy that
 * returns `{ "action": "HOLD", "reasoning": "…" }` is explained either way. Missing → null / null / false.
 */
export function decisionExplanationOf(msg: Record<string, unknown>): DecisionExplanation {
  const top = explanationOf(msg);
  const action = msg.action;
  const inner = action && typeof action === 'object' && !Array.isArray(action) ? explanationOf(action as Record<string, unknown>) : {};
  return {
    reasoning: top.reasoning ?? inner.reasoning ?? null,
    signals: top.signals ?? inner.signals ?? null,
    traded: top.traded ?? inner.traded ?? false,
  };
}

/** §14.2: the tunables file of a policy version (`params.json` in its folder) — passed as LOCALCLAUDE_PARAMS_PATH. */
export const PARAMS_FILE_NAME = 'params.json';

export function paramsPathOf(policyDir: string): string {
  return path.join(policyDir, PARAMS_FILE_NAME);
}

export interface LivePolicyEnvInput {
  ollamaUrl: string;
  policyModel: string | null;
  runId: string;
  /** absolute .localclaude/live folder */
  liveDir: string;
  version: number;
  /** LiveConfig.sourceTagTemplate (default "rl-v{version}") */
  sourceTagTemplate?: string | null;
  /** §15.1: base URL of the environment's HTTP API (origin of the first environment spec's readyUrl or of the feed URL) */
  envUrl?: string | null;
}

/**
 * Environment of a policy version (runner, replay, dry run): Ollama URL / policy model for LLM policies, the run id,
 * the live folder, LOCALCLAUDE_SOURCE_TAG — the tag a policy puts on every action it executes in live mode
 * (e.g. `"source": "rl-v3"`), so each version's effects stay attributable (SPEC-PHASE3.md §11.3) — and
 * LOCALCLAUDE_ENV_URL, the base URL `env_client` talks to (§15.1; absent when the run has no environment URL).
 */
export function livePolicyEnv(input: LivePolicyEnvInput): Record<string, string | undefined> {
  return {
    LOCALCLAUDE_OLLAMA_URL: input.ollamaUrl,
    LOCALCLAUDE_POLICY_MODEL: input.policyModel ?? undefined,
    LOCALCLAUDE_RUN_ID: input.runId,
    LOCALCLAUDE_LIVE_DIR: input.liveDir,
    LOCALCLAUDE_SOURCE_TAG: sourceTagFor(input.sourceTagTemplate, input.version),
    LOCALCLAUDE_ENV_URL: input.envUrl ?? undefined,
  };
}

type Message = Record<string, unknown>;

/** A child process speaking JSON lines on stdout. */
export class JsonLineChild {
  readonly pid: number | null;
  exited = false;
  exitCode: number | null = null;
  private readonly child: ChildProcess | null;
  private readonly stderrLines: string[] = [];
  private readonly messageListeners = new Set<(msg: Message) => void>();
  private readonly exitListeners = new Set<() => void>();
  private readonly lineListeners = new Set<(line: string, stream: 'stdout' | 'stderr') => void>();
  private spawnError: string | null = null;
  private stdoutBuffer = '';
  private stderrBuffer = '';
  readonly exited$: Promise<void>;

  constructor(
    readonly label: string,
    file: string,
    args: readonly string[],
    opts: { cwd: string; env: NodeJS.ProcessEnv },
  ) {
    let resolveExit!: () => void;
    this.exited$ = new Promise<void>((resolve) => {
      resolveExit = resolve;
    });
    let child: ChildProcess | null = null;
    try {
      child = spawn(file, [...args], {
        cwd: opts.cwd,
        env: opts.env,
        stdio: ['pipe', 'pipe', 'pipe'],
        windowsHide: true,
        detached: process.platform !== 'win32',
      });
    } catch (err) {
      this.spawnError = errorText(err);
    }
    this.child = child;
    this.pid = child?.pid ?? null;
    const finish = (code: number | null) => {
      if (this.exited) return;
      this.exited = true;
      this.exitCode = code;
      if (this.pid) activeChildren.delete(this.pid);
      this.flushBuffers();
      for (const fn of [...this.exitListeners]) fn();
      resolveExit();
    };
    if (!child) {
      queueMicrotask(() => finish(null));
      return;
    }
    if (this.pid) activeChildren.add(this.pid);
    const decoderOut = new TextDecoder('utf-8');
    const decoderErr = new TextDecoder('utf-8');
    child.stdout?.on('data', (d: Buffer) => this.onStdout(decoderOut.decode(d, { stream: true })));
    child.stderr?.on('data', (d: Buffer) => this.onStderr(decoderErr.decode(d, { stream: true })));
    child.stdin?.on('error', () => undefined);
    child.on('error', (err) => {
      this.spawnError = err.message;
      finish(null);
    });
    child.on('close', (code) => finish(code));
  }

  private onStdout(text: string): void {
    this.stdoutBuffer += text;
    let nl = this.stdoutBuffer.indexOf('\n');
    while (nl >= 0) {
      const line = this.stdoutBuffer.slice(0, nl).replace(/\r$/, '');
      this.stdoutBuffer = this.stdoutBuffer.slice(nl + 1);
      this.handleStdoutLine(line);
      nl = this.stdoutBuffer.indexOf('\n');
    }
    if (this.stdoutBuffer.length > MAX_LINE_CHARS) {
      const line = this.stdoutBuffer;
      this.stdoutBuffer = '';
      this.handleStdoutLine(line);
    }
  }

  private onStderr(text: string): void {
    this.stderrBuffer += text;
    let nl = this.stderrBuffer.indexOf('\n');
    while (nl >= 0) {
      const line = stripAnsi(this.stderrBuffer.slice(0, nl).replace(/\r$/, ''));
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
    if (this.stdoutBuffer.trim()) this.handleStdoutLine(this.stdoutBuffer);
    this.stdoutBuffer = '';
    if (this.stderrBuffer.trim()) this.pushStderr(stripAnsi(this.stderrBuffer));
    this.stderrBuffer = '';
  }

  private pushStderr(line: string): void {
    if (!line.trim()) return;
    this.stderrLines.push(line.length > 2000 ? `${line.slice(0, 1999)}…` : line);
    if (this.stderrLines.length > STDERR_TAIL_LINES) this.stderrLines.shift();
    for (const fn of this.lineListeners) fn(line, 'stderr');
  }

  private handleStdoutLine(line: string): void {
    const t = line.trim();
    if (!t) return;
    let msg: unknown = null;
    if (t.startsWith('{')) {
      try {
        msg = JSON.parse(t);
      } catch {
        msg = null;
      }
    }
    if (msg && typeof msg === 'object' && !Array.isArray(msg)) {
      for (const fn of [...this.messageListeners]) fn(msg as Message);
    } else {
      for (const fn of this.lineListeners) fn(t, 'stdout');
    }
  }

  onMessage(fn: (msg: Message) => void): () => void {
    this.messageListeners.add(fn);
    return () => this.messageListeners.delete(fn);
  }

  onLine(fn: (line: string, stream: 'stdout' | 'stderr') => void): () => void {
    this.lineListeners.add(fn);
    return () => this.lineListeners.delete(fn);
  }

  stderrTail(lines = 12): string {
    return this.stderrLines.slice(-lines).join('\n');
  }

  describeExit(): string {
    const parts: string[] = [];
    if (this.spawnError) parts.push(`could not start (${this.spawnError})`);
    else parts.push(`exited${this.exitCode !== null ? ` with code ${this.exitCode}` : ''}`);
    const tail = this.stderrTail(8).trim();
    if (tail) parts.push(`\n${tail}`);
    return parts.join('');
  }

  send(msg: Message): boolean {
    if (this.exited || !this.child?.stdin || this.child.stdin.destroyed) return false;
    try {
      this.child.stdin.write(`${JSON.stringify(msg)}\n`);
      return true;
    } catch {
      return false;
    }
  }

  /** Resolves with the first message matching `match`; rejects on timeout (HarnessTimeoutError) or exit. */
  waitFor(match: (msg: Message) => boolean, timeoutMs: number, what = 'a reply'): Promise<Message> {
    return new Promise<Message>((resolve, reject) => {
      if (this.exited) {
        reject(new HarnessExitError(`${this.label} ${this.describeExit()}`));
        return;
      }
      let timer: NodeJS.Timeout | null = null;
      const cleanup = () => {
        off();
        this.exitListeners.delete(onExit);
        if (timer) clearTimeout(timer);
      };
      const off = this.onMessage((msg) => {
        if (!match(msg)) return;
        cleanup();
        resolve(msg);
      });
      const onExit = () => {
        cleanup();
        reject(new HarnessExitError(`${this.label} ${this.describeExit()}`));
      };
      this.exitListeners.add(onExit);
      if (timeoutMs > 0 && Number.isFinite(timeoutMs)) {
        timer = setTimeout(() => {
          cleanup();
          reject(new HarnessTimeoutError(`${this.label} did not send ${what} within ${Math.round(timeoutMs) / 1000} s`));
        }, timeoutMs);
        timer.unref?.();
      }
    });
  }

  /** Closes stdin (children exit when their input ends). */
  endInput(): void {
    try {
      this.child?.stdin?.end();
    } catch {
      /* ignore */
    }
  }

  async kill(): Promise<void> {
    if (this.exited) return;
    if (this.pid) await killProcessTree(this.pid);
    else this.child?.kill();
    let timer: NodeJS.Timeout | undefined;
    await Promise.race([
      this.exited$,
      new Promise<void>((resolve) => {
        timer = setTimeout(resolve, 5000);
        timer.unref?.();
      }),
    ]);
    clearTimeout(timer);
  }

  async waitExit(timeoutMs: number): Promise<boolean> {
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
}

// ───────────────────────────── policy runner ─────────────────────────────

export interface PolicyRunnerOptions {
  runtime: LiveRuntime;
  workspace: string;
  version: number;
  /** absolute policy version folder */
  policyDir: string;
  /** absolute state folder */
  stateDir: string;
  /** challengers always run in 'shadow' */
  actionMode: 'shadow' | 'live';
  decisionTimeoutMs: number;
  startTimeoutMs?: number;
  env?: Record<string, string | undefined>;
  /** stderr lines and runner log messages */
  onLog?(line: string): void;
}

/** Hosts one policy version in a long-lived runner process; restarts it after a hang or crash. */
export class PolicyRunner {
  private proc: JsonLineChild | null = null;
  private starting: Promise<JsonLineChild> | null = null;
  private lastStartError: { message: string; at: number } | null = null;
  private stopped = false;
  /** restarts after a timeout or crash */
  restarts = 0;
  canLearn = false;

  constructor(private readonly opts: PolicyRunnerOptions) {}

  get version(): number {
    return this.opts.version;
  }

  get actionMode(): 'shadow' | 'live' {
    return this.opts.actionMode;
  }

  get alive(): boolean {
    return !!this.proc && !this.proc.exited;
  }

  get pid(): number | null {
    return this.proc && !this.proc.exited ? this.proc.pid : null;
  }

  /** Starts the runner (waits for "ready"). Throws LiveHarnessError when the policy can't load. */
  async start(): Promise<void> {
    await this.ensure();
  }

  private ensure(): Promise<JsonLineChild> {
    if (this.stopped) return Promise.reject(new LiveHarnessError('The policy runner was stopped.'));
    if (this.proc && !this.proc.exited) return Promise.resolve(this.proc);
    if (this.starting) return this.starting;
    if (this.lastStartError && Date.now() - this.lastStartError.at < START_RETRY_MS) {
      return Promise.reject(new LiveHarnessError(this.lastStartError.message));
    }
    const starting = this.spawnRunner().then(
      (proc) => {
        this.lastStartError = null;
        if (this.stopped) {
          void proc.kill();
          throw new LiveHarnessError('The policy runner was stopped.');
        }
        this.proc = proc;
        return proc;
      },
      (err: unknown) => {
        this.lastStartError = { message: errorText(err), at: Date.now() };
        throw err instanceof LiveHarnessError ? err : new LiveHarnessError(errorText(err));
      },
    );
    this.starting = starting;
    const clear = () => {
      if (this.starting === starting) this.starting = null;
    };
    starting.then(clear, clear);
    return starting;
  }

  private async spawnRunner(): Promise<JsonLineChild> {
    const o = this.opts;
    const interpreter = await resolveInterpreter(o.runtime, o.workspace);
    const script = harnessScript(o.runtime, 'runner');
    await fsp.mkdir(o.stateDir, { recursive: true });
    const env = harnessEnv(interpreter, {
      LOCALCLAUDE_ACTION_MODE: o.actionMode,
      LOCALCLAUDE_POLICY_VERSION: String(o.version),
      LOCALCLAUDE_STATE_DIR: o.stateDir,
      LOCALCLAUDE_WORKSPACE: o.workspace,
      LOCALCLAUDE_DECISION_TIMEOUT_SECONDS: String(o.decisionTimeoutMs / 1000),
      // §14.2: tunables next to the policy, re-read by the runner every 10 s (LOCALCLAUDE_PARAMS_REFRESH_SECONDS)
      LOCALCLAUDE_PARAMS_PATH: paramsPathOf(o.policyDir),
      ...o.env,
    });
    const child = new JsonLineChild(`Policy v${o.version} runner`, interpreter.file, [...interpreter.args, script, '--policy', o.policyDir, '--state', o.stateDir], {
      cwd: o.workspace,
      env,
    });
    if (o.onLog) {
      const onLog = o.onLog;
      child.onLine((line) => onLog(`[v${o.version}] ${line}`));
      child.onMessage((msg) => {
        if (msg.type === 'log' && typeof msg.message === 'string') onLog(`[v${o.version}] ${msg.message}`);
      });
    }
    try {
      const msg = await child.waitFor((m) => m.type === 'ready' || m.type === 'fatal', o.startTimeoutMs ?? START_TIMEOUT_MS, '"ready"');
      if (msg.type === 'fatal') {
        await child.kill();
        throw new LiveHarnessError(String(msg.message ?? `Policy v${o.version} failed to load.`));
      }
      this.canLearn = msg.canLearn === true;
      return child;
    } catch (err) {
      await child.kill();
      if (err instanceof LiveHarnessError) throw err;
      // a start timeout carries the runner's stderr so the next builder prompt can address a slow / failing import
      const tail = err instanceof HarnessTimeoutError ? child.stderrTail(8).trim() : '';
      throw new LiveHarnessError(`Policy v${o.version} did not start: ${errorText(err)}${tail ? `\n${tail}` : ''}`);
    }
  }

  /**
   * One decision. Throws DecisionError (policy error, timeout → runner restarted, crash). The result carries the
   * policy's `reasoning` / `signals` / `traded` (SPEC-PHASE3.md §12.1) — null / null / false when it gave none.
   */
  async act(seq: number, observation: unknown): Promise<DecisionResult> {
    let proc: JsonLineChild;
    try {
      proc = await this.ensure();
    } catch (err) {
      throw new DecisionError(`Policy v${this.opts.version} is not running: ${errorText(err)}`, false);
    }
    const timeoutMs = this.opts.decisionTimeoutMs;
    const reply = proc.waitFor((m) => (m.type === 'action' || m.type === 'error') && m.seq === seq, timeoutMs, 'a decision');
    reply.catch(() => undefined);
    proc.send({ type: 'observe', seq, observation });
    try {
      const msg = await reply;
      if (msg.type === 'error') throw new DecisionError(String(msg.message ?? 'The policy raised an error.'), false);
      return { action: msg.action ?? null, ms: typeof msg.ms === 'number' ? msg.ms : 0, ...decisionExplanationOf(msg) };
    } catch (err) {
      if (err instanceof DecisionError) throw err;
      const timedOut = err instanceof HarnessTimeoutError;
      if (this.proc === proc) this.proc = null;
      this.restarts++;
      void proc.kill().then(() => {
        if (!this.stopped) this.ensure().catch(() => undefined);
      });
      if (timedOut) {
        throw new DecisionError(
          `Decision timed out after ${Math.round(timeoutMs) / 1000} s — the policy runner was restarted.`,
          true,
        );
      }
      throw new DecisionError(`The policy runner stopped while deciding (${errorText(err)}) — restarting it.`, false);
    }
  }

  /** Forwards a reward to learn() (fire and forget). */
  learn(seq: number, observation: unknown, action: unknown, reward: number): void {
    if (!this.proc || this.proc.exited || !this.canLearn) return;
    this.proc.send({ type: 'learn', seq, observation, action, reward });
  }

  async save(timeoutMs = 10_000): Promise<boolean> {
    const proc = this.proc;
    if (!proc || proc.exited) return false;
    const reply = proc.waitFor((m) => m.type === 'saved' || (m.type === 'error' && m.seq === undefined), timeoutMs, '"saved"');
    reply.catch(() => undefined);
    proc.send({ type: 'save' });
    try {
      return (await reply).type === 'saved';
    } catch {
      return false;
    }
  }

  /** Stops the runner: graceful shutdown (policy.save()) within `timeoutMs`, then kill. */
  async stop(opts: { save?: boolean; timeoutMs?: number } = {}): Promise<void> {
    this.stopped = true;
    if (this.starting) await this.starting.catch(() => undefined);
    const proc = this.proc;
    this.proc = null;
    if (!proc || proc.exited) return;
    if (opts.save !== false) {
      proc.send({ type: 'shutdown' });
      proc.endInput();
      if (await proc.waitExit(opts.timeoutMs ?? 5000)) return;
    }
    await proc.kill();
  }
}

// ───────────────────────────── rewarder ─────────────────────────────

export interface RuleSpec {
  id: string;
  sign: '+' | '-';
  weight: number;
}

export interface HistoryEntry {
  seq: number;
  observation: unknown;
  action: unknown;
}

export interface RewardScore {
  total: number | null;
  /** signed & weighted values; null = left to the judge */
  breakdown: Record<string, number | null>;
  raw: Record<string, number | null>;
  /** rule ids the reward code did not return */
  missing: string[];
}

export interface RewarderOptions {
  runtime: LiveRuntime;
  workspace: string;
  /** absolute reward file, or null (judge mode) */
  rewardFile: string | null;
  timeoutMs?: number;
  /** time the reward module may take to load (default 60 s) */
  startTimeoutMs?: number;
  env?: Record<string, string | undefined>;
  onLog?(line: string): void;
  /**
   * §21.8 (the live loop): send each observation to the reward process only once — later windows carry `{seq, action,
   * cached: true}` for it and the process fills the observation in from its own cache (seqs must identify observations).
   */
  cacheObservations?: boolean;
}

/** One history entry as written to the reward process — `cached`: the process fills `observation` from its cache (§21.8). */
type WireHistoryEntry = HistoryEntry | { seq: number; action: unknown; cached: true };

function toNumberRecord(value: unknown): Record<string, number | null> {
  const out: Record<string, number | null> = {};
  if (value && typeof value === 'object' && !Array.isArray(value)) {
    for (const [k, v] of Object.entries(value)) out[k] = typeof v === 'number' && Number.isFinite(v) ? v : null;
  }
  return out;
}

/** Hosts the reward function in a long-lived process; restarts it after a hang or crash. */
export class RewarderProcess {
  private proc: JsonLineChild | null = null;
  private starting: Promise<JsonLineChild> | null = null;
  private stopped = false;
  private seqCounter = 0;
  restarts = 0;
  /**
   * Reward delay the reward module declares (`REWARD_DELAY_STEPS`, SPEC-PHASE3.md §13.1.6), known after start();
   * null when it declares none (or in judge mode). Re-read whenever the process (re)starts.
   */
  declaredDelay: number | null = null;
  /**
   * §21.8: the observation (object identity) sent for each seq to the CURRENT reward process — what that process has
   * cached. Belongs to one process: a restarted process starts with an empty cache, and so does this record.
   */
  private sentObservations: { proc: JsonLineChild; bySeq: Map<number, unknown> } | null = null;

  constructor(private readonly opts: RewarderOptions) {}

  async start(): Promise<void> {
    await this.ensure();
  }

  private ensure(): Promise<JsonLineChild> {
    if (this.stopped) return Promise.reject(new LiveHarnessError('The rewarder was stopped.'));
    if (this.proc && !this.proc.exited) return Promise.resolve(this.proc);
    if (this.starting) return this.starting;
    const starting = (async () => {
      const o = this.opts;
      const interpreter = await resolveInterpreter(o.runtime, o.workspace);
      const script = harnessScript(o.runtime, 'rewarder');
      const args = [...interpreter.args, script, ...(o.rewardFile ? ['--reward', o.rewardFile] : [])];
      const child = new JsonLineChild('Reward function', interpreter.file, args, {
        cwd: o.workspace,
        env: harnessEnv(interpreter, { LOCALCLAUDE_WORKSPACE: o.workspace, LOCALCLAUDE_ACTION_MODE: 'shadow', ...o.env }),
      });
      if (o.onLog) {
        const onLog = o.onLog;
        child.onLine((line) => onLog(`[reward] ${line}`));
      }
      try {
        const msg = await child.waitFor((m) => m.type === 'ready' || m.type === 'fatal', o.startTimeoutMs ?? START_TIMEOUT_MS, '"ready"');
        if (msg.type === 'fatal') throw new LiveHarnessError(String(msg.message ?? 'The reward function failed to load.'));
        this.declaredDelay = clampRewardDelay(msg.delay);
      } catch (err) {
        await child.kill();
        if (err instanceof LiveHarnessError) throw err;
        const tail = err instanceof HarnessTimeoutError ? child.stderrTail(8).trim() : '';
        throw new LiveHarnessError(`The reward function did not start: ${errorText(err)}${tail ? `\n${tail}` : ''}`);
      }
      if (this.stopped) {
        await child.kill();
        throw new LiveHarnessError('The rewarder was stopped.');
      }
      this.proc = child;
      return child;
    })();
    this.starting = starting;
    const clear = () => {
      if (this.starting === starting) this.starting = null;
    };
    starting.then(clear, clear);
    return starting;
  }

  /** Scores history[t]. Throws on a reward error, timeout or crash (the process restarts on the next call). */
  async score(req: { history: HistoryEntry[]; t: number; rules: RuleSpec[]; missing: 'zero' | 'null' }): Promise<RewardScore> {
    const proc = await this.ensure();
    let msg = await this.request(proc, req, true);
    if (msg.type === 'error' && msg.code === 'cache_miss') {
      // §21.8: the process lacks an observation it was sent (it should not happen) — the whole window goes in full once
      msg = await this.request(proc, req, false);
    }
    if (msg.type === 'error') throw new LiveHarnessError(`Reward function error: ${String(msg.message ?? 'unknown error')}`);
    return {
      total: typeof msg.total === 'number' && Number.isFinite(msg.total) ? msg.total : null,
      breakdown: toNumberRecord(msg.breakdown),
      raw: toNumberRecord(msg.raw),
      missing: Array.isArray(msg.missing) ? msg.missing.filter((m): m is string => typeof m === 'string') : [],
    };
  }

  /** One `score` message and its reply; a timeout or crash kills the process (the next call starts a new one). */
  private async request(
    proc: JsonLineChild,
    req: { history: HistoryEntry[]; t: number; rules: RuleSpec[]; missing: 'zero' | 'null' },
    reuse: boolean,
  ): Promise<Message> {
    const seq = ++this.seqCounter;
    const reply = proc.waitFor((m) => (m.type === 'reward' || m.type === 'error') && m.seq === seq, this.opts.timeoutMs ?? 30_000, 'a reward');
    reply.catch(() => undefined);
    proc.send({ type: 'score', seq, t: req.t, history: this.wireHistory(proc, req.history, reuse), rules: req.rules, missing: req.missing });
    try {
      return await reply;
    } catch (err) {
      if (this.proc === proc) this.proc = null;
      this.restarts++;
      void proc.kill();
      throw new LiveHarnessError(`Reward function: ${errorText(err)}`);
    }
  }

  /**
   * §21.8: the window as written to the process. With `cacheObservations`, an observation this process was already sent
   * goes as `{seq, action, cached: true}` (`reuse` false: everything in full, the cache is rebuilt); seqs below the
   * window's lowest are forgotten — exactly what the process prunes from its cache.
   */
  private wireHistory(proc: JsonLineChild, history: HistoryEntry[], reuse: boolean): WireHistoryEntry[] {
    if (!this.opts.cacheObservations) return history;
    if (!reuse || !this.sentObservations || this.sentObservations.proc !== proc) this.sentObservations = { proc, bySeq: new Map() };
    const sent = this.sentObservations.bySeq;
    let low = Number.POSITIVE_INFINITY;
    const wire = history.map((h): WireHistoryEntry => {
      if (!Number.isSafeInteger(h.seq)) return h;
      if (h.seq < low) low = h.seq;
      if (sent.has(h.seq) && sent.get(h.seq) === h.observation) return { seq: h.seq, action: h.action, cached: true };
      sent.set(h.seq, h.observation);
      return h;
    });
    for (const seq of sent.keys()) if (seq < low) sent.delete(seq);
    return wire;
  }

  async stop(): Promise<void> {
    this.stopped = true;
    if (this.starting) await this.starting.catch(() => undefined);
    const proc = this.proc;
    this.proc = null;
    if (!proc || proc.exited) return;
    proc.send({ type: 'shutdown' });
    proc.endInput();
    if (!(await proc.waitExit(3000))) await proc.kill();
  }
}

// ───────────────────────────── one-shot tools ─────────────────────────────

export interface OneShotOptions {
  runtime: LiveRuntime;
  workspace: string;
  tool: HarnessTool;
  args: string[];
  timeoutMs: number;
  signal?: AbortSignal;
  env?: Record<string, string | undefined>;
  interpreter?: Interpreter;
}

export interface OneShotResult {
  exitCode: number | null;
  /** the last JSON object printed on stdout */
  result: Message | null;
  stderr: string;
  timedOut: boolean;
  aborted: boolean;
}

export async function runHarnessTool(opts: OneShotOptions): Promise<OneShotResult> {
  return runScript({ ...opts, label: opts.tool, script: harnessScript(opts.runtime, opts.tool) });
}

export interface ScriptRunOptions {
  runtime: LiveRuntime;
  workspace: string;
  /** absolute path of the script to run with the runtime's interpreter */
  script: string;
  label: string;
  args?: readonly string[];
  timeoutMs: number;
  signal?: AbortSignal;
  env?: Record<string, string | undefined>;
  interpreter?: Interpreter;
}

/**
 * Runs one script with the runtime's interpreter (a harness tool or a builder-written file such as `env_smoke.*`)
 * until it exits, the timeout passes or the signal aborts; the result is the last JSON object it printed on stdout.
 */
export async function runScript(opts: ScriptRunOptions): Promise<OneShotResult> {
  const interpreter = opts.interpreter ?? (await resolveInterpreter(opts.runtime, opts.workspace));
  if (opts.signal?.aborted) return { exitCode: null, result: null, stderr: '', timedOut: false, aborted: true };
  const child = new JsonLineChild(opts.label, interpreter.file, [...interpreter.args, opts.script, ...(opts.args ?? [])], {
    cwd: opts.workspace,
    env: harnessEnv(interpreter, { LOCALCLAUDE_ACTION_MODE: 'shadow', LOCALCLAUDE_WORKSPACE: opts.workspace, ...opts.env }),
  });
  let result: Message | null = null;
  child.onMessage((msg) => {
    result = msg;
  });
  child.endInput();
  let timedOut = false;
  let aborted = false;
  const onAbort = () => {
    aborted = true;
    void child.kill();
  };
  opts.signal?.addEventListener('abort', onAbort, { once: true });
  const timer = setTimeout(() => {
    timedOut = true;
    void child.kill();
  }, opts.timeoutMs);
  timer.unref?.();
  await child.exited$;
  clearTimeout(timer);
  opts.signal?.removeEventListener('abort', onAbort);
  return { exitCode: child.exitCode, result, stderr: child.describeExit(), timedOut, aborted };
}

function oneShotProblem(what: string, res: OneShotResult, timeoutMs: number): string {
  if (res.aborted) return `${what} was cancelled.`;
  if (res.timedOut) return `${what} timed out after ${Math.round(timeoutMs / 1000)} s.`;
  return `${what} produced no result: ${res.stderr}`;
}

const numOrNull = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const strList = (v: unknown): string[] => (Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string') : []);

// ───────────────────────────── environment smoke (§15.1) ─────────────────────────────

export interface EnvSmokeCheck {
  name: string;
  ok: boolean;
  detail: string;
}

export interface EnvSmokeResult {
  ok: boolean;
  checks: EnvSmokeCheck[];
  /** one line: "3 of 4 checks passed — positions: KeyError 'lots'" (or the run problem) */
  detail: string;
  /** why the smoke could not run at all (timeout, crash, no result line); null when it printed a result */
  error: string | null;
}

/** Default budget of one env_smoke run. */
export const ENV_SMOKE_TIMEOUT_MS = 60_000;

/**
 * Runs the builder's read-only `env_smoke.py|mjs` against the running environment (LOCALCLAUDE_ENV_URL in `env`). It
 * must print `{"type":"result","ok":bool,"checks":[{name, ok, detail}]}` as its last JSON line; anything else counts
 * as a failed smoke with the reason in `error`.
 */
export async function runEnvSmoke(opts: {
  runtime: LiveRuntime;
  workspace: string;
  script: string;
  timeoutMs?: number;
  signal?: AbortSignal;
  env?: Record<string, string | undefined>;
}): Promise<EnvSmokeResult> {
  const timeoutMs = opts.timeoutMs ?? ENV_SMOKE_TIMEOUT_MS;
  const res = await runScript({ runtime: opts.runtime, workspace: opts.workspace, script: opts.script, label: 'env_smoke', timeoutMs, signal: opts.signal, env: opts.env });
  const r = res.result;
  if (!r || res.timedOut || res.aborted) {
    const error = oneShotProblem('The environment smoke', res, timeoutMs);
    return { ok: false, checks: [], detail: error, error };
  }
  if (r.type !== 'result') {
    const error = `The environment smoke printed no {"type":"result"} line (last line: ${JSON.stringify(r).slice(0, 300)})`;
    return { ok: false, checks: [], detail: error, error };
  }
  const checks: EnvSmokeCheck[] = (Array.isArray(r.checks) ? r.checks : [])
    .filter((c): c is Record<string, unknown> => !!c && typeof c === 'object')
    .map((c) => ({ name: String(c.name ?? 'check').slice(0, 120), ok: c.ok === true, detail: String(c.detail ?? '').slice(0, 600) }));
  const passed = checks.filter((c) => c.ok).length;
  const failed = checks.filter((c) => !c.ok);
  const ok = r.ok === true && failed.length === 0;
  const parts = [`${passed} of ${checks.length} checks passed`];
  if (failed.length) parts.push(failed.slice(0, 4).map((c) => `${c.name}: ${c.detail || 'failed'}`).join(' · '));
  else if (!ok && typeof r.error === 'string') parts.push(r.error.slice(0, 400));
  return { ok, checks, detail: parts.join(' — '), error: null };
}

// ───────────────────────────── environment interface calls ─────────────────────────────

export interface EnvCallResult {
  ok: boolean;
  /** env_client has no such function (or it is not callable) */
  missing: boolean;
  error: string | null;
  /** the JSON-safe return value of the function (null when it failed) */
  result: unknown;
}

/**
 * Calls one function of the run's environment interface (`env_client.py|mjs`, e.g. `reset(cash)`) through the
 * `env_call` harness script — WITHOUT the order guard: this is a deliberate action the user or the engine requested.
 * `env` should carry LOCALCLAUDE_ENV_URL (and LOCALCLAUDE_ACTION_MODE, 'live' by default here). Never throws: a
 * timeout, an abort, a missing interpreter or a crash become `ok: false` with the reason in `error`.
 */
export async function runEnvCall(opts: {
  runtime: LiveRuntime;
  workspace: string;
  clientFile: string;
  fn: string;
  args?: unknown[];
  timeoutMs: number;
  signal?: AbortSignal;
  env?: Record<string, string | undefined>;
}): Promise<EnvCallResult> {
  const fail = (error: string): EnvCallResult => ({ ok: false, missing: false, error, result: null });
  const what = `env_client.${opts.fn}()`;
  let res: OneShotResult;
  try {
    res = await runHarnessTool({
      runtime: opts.runtime,
      workspace: opts.workspace,
      tool: 'env_call',
      args: ['--client', opts.clientFile, '--fn', opts.fn, '--args', JSON.stringify(opts.args ?? [])],
      timeoutMs: opts.timeoutMs,
      signal: opts.signal,
      env: { LOCALCLAUDE_ACTION_MODE: 'live', ...opts.env },
    });
  } catch (err) {
    return fail(`${what} could not run: ${err instanceof Error ? err.message : String(err)}`);
  }
  const r = res.result;
  if (res.aborted) return fail(`${what} was cancelled.`);
  if (res.timedOut) return fail(`${what} timed out after ${Math.round(opts.timeoutMs / 1000)} s.`);
  if (!r) return fail(`${what} produced no result: ${res.stderr}`);
  const missing = r.missing === true;
  const error = typeof r.error === 'string' && r.error.trim() ? r.error.trim() : null;
  const ok = r.ok === true && !missing;
  return {
    ok,
    missing,
    error: ok ? null : (error ?? `${what} failed${res.exitCode !== null ? ` (exit code ${res.exitCode})` : ''}.`),
    result: r.result === undefined ? null : r.result,
  };
}

export interface ReplayOptions {
  runtime: LiveRuntime;
  workspace: string;
  policyDir: string;
  rewardFile: string | null;
  dataFile: string;
  from: number;
  to: number;
  delay: number;
  rulesFile: string;
  missing: 'zero' | 'null';
  stepsOut?: string;
  timeoutMs: number;
  signal?: AbortSignal;
  env?: Record<string, string | undefined>;
}

export interface ReplayResult {
  meanReward: number | null;
  steps: number;
  positiveRate: number | null;
  errors: number;
  totalReward: number;
  decisions: number;
  rewardErrors: number;
  missingRules: string[];
  firstError: string | null;
  /** decisions the policy marked `traded: true` (§12.1) */
  trades: number;
  /** decisions that carried both reasoning and signals (§12.1) */
  explained: number;
  /** reward delay the replay used (the reward module's declaration when none was passed) */
  delay: number | null;
  /** §14.1: mean of the reward module's objective_metric() over the scored steps (null when it exports none) */
  objectiveMetric?: number | null;
  /** §14.1: scored steps the objective metric was available for */
  objectiveSteps?: number;
  /** §14.1: per rule id, the mean absolute contribution and the number of distinct values (1 = never changes) */
  ruleStats?: Record<string, { meanAbs: number; distinct: number }> | null;
}

function ruleStatsOf(value: unknown): Record<string, { meanAbs: number; distinct: number }> | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  const out: Record<string, { meanAbs: number; distinct: number }> = {};
  for (const [id, raw] of Object.entries(value as Record<string, unknown>)) {
    if (!raw || typeof raw !== 'object') continue;
    const s = raw as { meanAbs?: unknown; distinct?: unknown };
    out[id] = { meanAbs: numOrNull(s.meanAbs) ?? 0, distinct: typeof s.distinct === 'number' ? s.distinct : 0 };
  }
  return Object.keys(out).length ? out : null;
}

/** Walk-forward replay of a policy on [from, to]. Throws LiveHarnessError when the replay can't run. */
export async function runReplay(opts: ReplayOptions): Promise<ReplayResult> {
  const args = [
    '--policy', opts.policyDir,
    '--data', opts.dataFile,
    '--from', String(opts.from),
    '--to', String(opts.to),
    '--delay', String(opts.delay),
    '--rules', opts.rulesFile,
    '--missing', opts.missing,
  ];
  if (opts.rewardFile) args.push('--reward', opts.rewardFile);
  if (opts.stepsOut) args.push('--steps-out', opts.stepsOut);
  const env = { LOCALCLAUDE_PARAMS_PATH: paramsPathOf(opts.policyDir), ...opts.env };
  const res = await runHarnessTool({ runtime: opts.runtime, workspace: opts.workspace, tool: 'replay', args, timeoutMs: opts.timeoutMs, signal: opts.signal, env });
  const r = res.result;
  if (!r || res.timedOut || res.aborted) throw new LiveHarnessError(oneShotProblem('The replay', res, opts.timeoutMs));
  if (typeof r.fatal === 'string') throw new LiveHarnessError(`Replay failed: ${r.fatal}`);
  return {
    meanReward: numOrNull(r.meanReward),
    steps: typeof r.steps === 'number' ? r.steps : 0,
    positiveRate: numOrNull(r.positiveRate),
    errors: typeof r.errors === 'number' ? r.errors : 0,
    totalReward: numOrNull(r.totalReward) ?? 0,
    decisions: typeof r.decisions === 'number' ? r.decisions : 0,
    rewardErrors: typeof r.rewardErrors === 'number' ? r.rewardErrors : 0,
    missingRules: strList(r.missingRules),
    firstError: typeof r.firstError === 'string' ? r.firstError : null,
    trades: typeof r.trades === 'number' ? r.trades : 0,
    explained: typeof r.explained === 'number' ? r.explained : 0,
    delay: numOrNull(r.delay),
    objectiveMetric: numOrNull(r.objectiveMetric),
    objectiveSteps: typeof r.objectiveSteps === 'number' ? r.objectiveSteps : 0,
    ruleStats: ruleStatsOf(r.ruleStats),
  };
}

export interface RewardTestResult {
  ok: boolean;
  tests: number;
  passed: number;
  failed: { name: string; error: string }[];
  uncoveredRules: string[];
  calls: number;
  error: string | null;
  /** `REWARD_DELAY_STEPS` the reward module declares (§13.1.6), null when none */
  declaredDelay: number | null;
}

export async function runRewardTest(opts: {
  runtime: LiveRuntime;
  workspace: string;
  rewardFile: string;
  testsFile: string;
  rulesFile: string;
  allowNull: boolean;
  timeoutMs: number;
  signal?: AbortSignal;
}): Promise<RewardTestResult> {
  const args = ['--reward', opts.rewardFile, '--tests', opts.testsFile, '--rules', opts.rulesFile];
  if (opts.allowNull) args.push('--allow-null');
  const res = await runHarnessTool({ runtime: opts.runtime, workspace: opts.workspace, tool: 'reward_test', args, timeoutMs: opts.timeoutMs, signal: opts.signal });
  const r = res.result;
  if (!r || res.timedOut || res.aborted) {
    return {
      ok: false,
      tests: 0,
      passed: 0,
      failed: [],
      uncoveredRules: [],
      calls: 0,
      error: oneShotProblem('The reward tests', res, opts.timeoutMs),
      declaredDelay: null,
    };
  }
  return {
    ok: r.ok === true,
    tests: typeof r.tests === 'number' ? r.tests : 0,
    passed: typeof r.passed === 'number' ? r.passed : 0,
    failed: Array.isArray(r.failed)
      ? r.failed
          .filter((f): f is Record<string, unknown> => !!f && typeof f === 'object')
          .map((f) => ({ name: String(f.name ?? ''), error: String(f.error ?? '') }))
      : [],
    uncoveredRules: strList(r.uncoveredRules),
    calls: typeof r.calls === 'number' ? r.calls : 0,
    error: typeof r.error === 'string' ? r.error : null,
    declaredDelay: clampRewardDelay(r.declaredDelay),
  };
}

export interface DryrunResult {
  ok: boolean;
  source: string | null;
  observations: number;
  steps: number;
  errors: { seq: number | null; message: string }[];
  rewardErrors: { seq: number | null; message: string }[];
  missingRules: string[];
  meanReward: number | null;
  actions: unknown[];
  error: string | null;
  /** decisions the policy marked `traded: true` (§12.1) */
  trades: number;
  /** decisions that carried both reasoning and signals (§12.1) */
  explained: number;
  /** reward delay the dry run used (the reward module's declaration when none was passed) */
  delay: number | null;
  /** different reward totals over the scored steps (1 = the reward function cannot tell good from bad decisions) */
  distinctRewards: number;
  /** §15.2: scored steps (= `steps`; observations beyond the reward delay) */
  scored: number;
  /** §15.2: "scored N of M" as the script reports it */
  summary: string;
  /** §15.2: reward totals of the hold decisions (traded false) — null when none was scored */
  holdRewards: RewardDistribution | null;
  /** §15.2: reward totals of the trade decisions (traded true) — null when none was scored */
  tradeRewards: RewardDistribution | null;
  /**
   * act() calls during which the order guard blocked at least one order (only LOCALCLAUDE_ACTION_MODE=live sends
   * orders); each also counts in `trades` as a trade intent
   */
  blockedOrders: number;
  /** per signal key of the decisions' `signals` (at most 24 keys) — distinct 1 = the signal never changed */
  signalStats: Record<string, SignalStat>;
}

/** How one decision signal behaved over the dry run's decisions. */
export interface SignalStat {
  /** distinct values (numbers rounded to 6 decimals); 1 = constant */
  distinct: number;
  /** every value was a number (not a boolean) */
  numeric: boolean;
  /** min / max of the numeric values (null without any) */
  min: number | null;
  max: number | null;
  /** up to 3 distinct values, first seen first */
  examples: (string | number | boolean | null)[];
}

const MAX_SIGNAL_STATS = 24;

function signalStatsOf(value: unknown): Record<string, SignalStat> {
  const out: Record<string, SignalStat> = {};
  if (!value || typeof value !== 'object' || Array.isArray(value)) return out;
  for (const [key, raw] of Object.entries(value as Record<string, unknown>)) {
    if (Object.keys(out).length >= MAX_SIGNAL_STATS) break;
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) continue;
    const s = raw as Record<string, unknown>;
    const examples = Array.isArray(s.examples)
      ? s.examples.filter((e): e is string | number | boolean | null => e === null || typeof e === 'string' || typeof e === 'boolean' || (typeof e === 'number' && Number.isFinite(e))).slice(0, 3)
      : [];
    out[key] = {
      distinct: typeof s.distinct === 'number' && Number.isFinite(s.distinct) ? s.distinct : 0,
      numeric: s.numeric === true,
      min: numOrNull(s.min),
      max: numOrNull(s.max),
      examples,
    };
  }
  return out;
}

/** Distribution of reward totals over a set of scored decisions. */
export interface RewardDistribution {
  count: number;
  distinct: number;
  min: number;
  max: number;
  mean: number;
}

function distributionOf(value: unknown): RewardDistribution | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  const d = value as Record<string, unknown>;
  const count = typeof d.count === 'number' ? d.count : 0;
  if (!(count > 0)) return null;
  return {
    count,
    distinct: typeof d.distinct === 'number' ? d.distinct : 0,
    min: numOrNull(d.min) ?? 0,
    max: numOrNull(d.max) ?? 0,
    mean: numOrNull(d.mean) ?? 0,
  };
}

/** "3 hold rewards: 0.25 … 1 (mean 0.4, 2 distinct)" — for the report footer (§15.2). */
export function describeRewardDistribution(label: string, d: RewardDistribution | null): string {
  if (!d) return `no ${label} rewards`;
  const r = (n: number) => String(Math.round(n * 10000) / 10000);
  return `${d.count} ${label} reward${d.count === 1 ? '' : 's'}: ${d.min === d.max ? r(d.min) : `${r(d.min)} … ${r(d.max)}`} (mean ${r(d.mean)}, ${d.distinct} distinct)`;
}

export async function runDryrun(opts: {
  runtime: LiveRuntime;
  workspace: string;
  policyDir: string;
  rewardFile: string | null;
  rulesFile: string;
  delay: number;
  dataFile: string;
  samplesFile: string;
  missing: 'zero' | 'null';
  timeoutMs: number;
  /** observations to run (default 20); the engine passes delay + 20 so a long reward delay still scores ~20 steps */
  count?: number;
  signal?: AbortSignal;
  env?: Record<string, string | undefined>;
}): Promise<DryrunResult> {
  const args = [
    '--policy', opts.policyDir,
    '--rules', opts.rulesFile,
    '--delay', String(opts.delay),
    '--data', opts.dataFile,
    '--samples', opts.samplesFile,
    '--missing', opts.missing,
  ];
  if (typeof opts.count === 'number' && Number.isFinite(opts.count) && opts.count > 0) args.push('--count', String(Math.floor(opts.count)));
  if (opts.rewardFile) args.push('--reward', opts.rewardFile);
  const env = { LOCALCLAUDE_PARAMS_PATH: paramsPathOf(opts.policyDir), ...opts.env };
  const res = await runHarnessTool({ runtime: opts.runtime, workspace: opts.workspace, tool: 'dryrun', args, timeoutMs: opts.timeoutMs, signal: opts.signal, env });
  const r = res.result;
  const issues = (v: unknown) =>
    Array.isArray(v)
      ? v
          .filter((e): e is Record<string, unknown> => !!e && typeof e === 'object')
          .map((e) => ({ seq: numOrNull(e.seq), message: String(e.message ?? '') }))
      : [];
  if (!r || res.timedOut || res.aborted) {
    return {
      ok: false,
      source: null,
      observations: 0,
      steps: 0,
      errors: [],
      rewardErrors: [],
      missingRules: [],
      meanReward: null,
      actions: [],
      error: oneShotProblem('The dry run', res, opts.timeoutMs),
      trades: 0,
      explained: 0,
      delay: null,
      distinctRewards: 0,
      scored: 0,
      summary: 'scored 0 of 0',
      holdRewards: null,
      tradeRewards: null,
      blockedOrders: 0,
      signalStats: {},
    };
  }
  const steps = typeof r.steps === 'number' ? r.steps : 0;
  const observations = typeof r.observations === 'number' ? r.observations : 0;
  return {
    ok: r.ok === true,
    source: typeof r.source === 'string' ? r.source : null,
    observations,
    steps,
    errors: issues(r.errors),
    rewardErrors: issues(r.rewardErrors),
    missingRules: strList(r.missingRules),
    meanReward: numOrNull(r.meanReward),
    actions: Array.isArray(r.actions) ? r.actions : [],
    error: typeof r.error === 'string' ? r.error : null,
    trades: typeof r.trades === 'number' ? r.trades : 0,
    explained: typeof r.explained === 'number' ? r.explained : 0,
    delay: numOrNull(r.delay),
    distinctRewards: typeof r.distinctRewards === 'number' ? r.distinctRewards : 0,
    scored: typeof r.scored === 'number' ? r.scored : steps,
    summary: typeof r.summary === 'string' ? r.summary : `scored ${steps} of ${observations}`,
    holdRewards: distributionOf(r.holdRewards),
    tradeRewards: distributionOf(r.tradeRewards),
    blockedOrders: typeof r.blockedOrders === 'number' && Number.isFinite(r.blockedOrders) ? r.blockedOrders : 0,
    signalStats: signalStatsOf(r.signalStats),
  };
}

// ───────────────────────────── history & evidence (§21.2) ─────────────────────────────

/** Default budget of one evidence run (history folders can hold hundreds of thousands of rows). */
export const EVIDENCE_TIMEOUT_MS = 600_000;

export interface EvidenceSource {
  id: string;
  episodes: number;
  rows: number;
}

/** What the `evidence` harness script measured (its last stdout line). */
export interface EvidenceResult {
  /** the script ran and wrote calibration.json + evidence.md */
  ok: boolean;
  sources: EvidenceSource[];
  findings: string[];
  /** signals ranked by lift (percentage points), best first */
  signals: { name: string; lift: number }[];
  /** the adapter produced history rows with outcomes (when history was given) and live rows (when observations were given) */
  adapterOk: boolean;
  adapterDetail: string;
  /** why the script could not measure (adapter failed to load, crash, timeout); null when it printed a result */
  error: string | null;
  /** EPISODE_SECONDS / SIDES the adapter declares (null / [] when it could not be loaded) */
  episodeSeconds: number | null;
  sides: string[];
  /** §21.6: episodes the train-only table (`outTrain`) was fitted on; null when none was requested / written */
  trainEpisodes: number | null;
  /**
   * §21.8: seconds from an episode's last live observation to the observation revealing its outcome (`outcomeLagSeconds`
   * of the script) — null when no live round with `at` timestamps was measured
   */
  outcomeLag: LiveOutcomeLag | null;
}

/** §21.6: share of every history source's episodes (time order) the train-only calibration is fitted on. */
export const HISTORY_TRAIN_FRACTION = 0.6;

export interface RunEvidenceOptions {
  runtime: LiveRuntime;
  workspace: string;
  /** absolute path of the builder's history_adapter.py|mjs */
  adapterFile: string;
  /** history sources as `{ id, path }` (absolute paths; a missing path is a soft problem the script reports) */
  history: { id: string; path: string }[];
  /** absolute path of a JSONL of `{seq, at, observation}` (or bare observations); null = no live rows */
  observationsFile: string | null;
  outJson: string;
  outMd: string;
  /** §21.6: also write the table fitted on the first `trainFraction` (default 0.6) of each history source + all live episodes */
  outTrain?: string | null;
  trainFraction?: number | null;
  buckets?: number;
  maxRows?: number;
  /** keep only live observations whose `at` is at or after this epoch ms (this run's own rows, §20.6) */
  since?: number | null;
  timeoutMs?: number;
  signal?: AbortSignal;
  env?: Record<string, string | undefined>;
}

/** Arguments of one evidence run (shared by the engine and the command rendered for the builder). */
export function evidenceArgs(
  opts: Pick<RunEvidenceOptions, 'adapterFile' | 'history' | 'observationsFile' | 'outJson' | 'outMd' | 'outTrain' | 'trainFraction' | 'buckets' | 'maxRows' | 'since'>,
): string[] {
  const args = ['--adapter', opts.adapterFile];
  for (const h of opts.history) args.push('--history', `${h.id}=${h.path}`);
  if (opts.observationsFile) args.push('--observations', opts.observationsFile);
  args.push('--out-json', opts.outJson, '--out-md', opts.outMd);
  if (opts.outTrain) {
    args.push('--out-train', opts.outTrain);
    if (typeof opts.trainFraction === 'number' && opts.trainFraction > 0 && opts.trainFraction < 1) args.push('--train-fraction', String(opts.trainFraction));
  }
  if (typeof opts.buckets === 'number' && opts.buckets > 0) args.push('--buckets', String(Math.floor(opts.buckets)));
  if (typeof opts.maxRows === 'number' && opts.maxRows > 0) args.push('--max-rows', String(Math.floor(opts.maxRows)));
  if (typeof opts.since === 'number' && Number.isFinite(opts.since) && opts.since > 0) args.push('--since', String(Math.floor(opts.since)));
  return args;
}

/**
 * Runs the `evidence` harness script over the history sources and the live observations through the builder's
 * adapter (SPEC-PHASE3.md §21.2). Never throws: a timeout, an abort, a missing interpreter or a crash become
 * `ok: false` with the reason in `error` (and `adapterOk: false`).
 */
export async function runEvidence(opts: RunEvidenceOptions): Promise<EvidenceResult> {
  const timeoutMs = opts.timeoutMs ?? EVIDENCE_TIMEOUT_MS;
  const fail = (error: string): EvidenceResult => ({
    ok: false,
    sources: [],
    findings: [],
    signals: [],
    adapterOk: false,
    adapterDetail: error,
    error,
    episodeSeconds: null,
    sides: [],
    trainEpisodes: null,
    outcomeLag: null,
  });
  let res: OneShotResult;
  try {
    res = await runHarnessTool({ runtime: opts.runtime, workspace: opts.workspace, tool: 'evidence', args: evidenceArgs(opts), timeoutMs, signal: opts.signal, env: opts.env });
  } catch (err) {
    return fail(`The evidence could not run: ${errorText(err)}`);
  }
  const r = res.result;
  if (!r || res.timedOut || res.aborted) return fail(oneShotProblem('The evidence run', res, timeoutMs));
  const sources: EvidenceSource[] = (Array.isArray(r.sources) ? r.sources : [])
    .filter((x): x is Record<string, unknown> => !!x && typeof x === 'object')
    .map((x) => ({ id: String(x.id ?? '').slice(0, 80), episodes: typeof x.episodes === 'number' ? x.episodes : 0, rows: typeof x.rows === 'number' ? x.rows : 0 }))
    .filter((x) => x.id);
  const signals = (Array.isArray(r.signals) ? r.signals : [])
    .filter((x): x is Record<string, unknown> => !!x && typeof x === 'object' && typeof x.name === 'string')
    .map((x) => ({ name: String(x.name).slice(0, 120), lift: numOrNull(x.lift) ?? 0 }));
  return {
    ok: r.ok === true,
    sources,
    findings: strList(r.findings).map((f) => f.slice(0, 300)).slice(0, 12),
    signals,
    adapterOk: r.adapterOk === true,
    adapterDetail: String(r.adapterDetail ?? '').slice(0, 1500),
    error: typeof r.error === 'string' && r.error.trim() ? r.error.trim() : null,
    episodeSeconds: numOrNull(r.episodeSeconds),
    sides: strList(r.sides),
    trainEpisodes: typeof r.trainEpisodes === 'number' && Number.isFinite(r.trainEpisodes) ? r.trainEpisodes : null,
    outcomeLag: sanitizeOutcomeLag(r.outcomeLagSeconds),
  };
}

// ───────────────────────────── history replay (§21.6) ─────────────────────────────

/** Default budget of one history replay (hundreds of episodes × their rows through the policy). */
export const HISTORY_REPLAY_TIMEOUT_MS = 600_000;
/** Default share of every history source's episodes the replay judges on: [HISTORY_TRAIN_FRACTION, 1). */
export const HISTORY_REPLAY_MAX_EPISODES = 400;

export interface HistoryReplaySource {
  id: string;
  episodes: number;
  trades: number;
  wins: number;
  extraTrades: number;
  unscoredTrades: number;
  returnPerDollar: number | null;
  total: number;
  perEpisode: number | null;
}

/** What the `history_replay` harness script measured (its last stdout line). */
export interface HistoryReplayResult {
  /** the replay ran over at least one episode with an outcome */
  ok: boolean;
  /** the adapter has synthetic_observation() — false means "history replay is not available for this run" */
  available: boolean;
  sources: HistoryReplaySource[];
  episodes: number;
  decisions: number;
  /** scored trades: the first `traded: true` decision of an episode that named a side with a price */
  trades: number;
  wins: number;
  winPct: number | null;
  /** later trades in an episode that already traded (a discipline problem) */
  extraTrades: number;
  /** traded decisions without a side or a price */
  unscoredTrades: number;
  /** orders (buys or sells) the round ended before FILL_DELAY_SECONDS passed — not filled, not scored (§21.9) */
  lateOrders: number;
  /** scored trades closed by a SELL before settlement, and the sum of their returns (bid × shares − 1 each) */
  earlyExits: number;
  earlyExitReturn: number;
  /** scored trades held to settlement (earlyExits + heldToSettlement = trades) */
  heldToSettlement: number;
  /** SELL decisions without an open position (ignored) */
  strayExits: number;
  /** the adapter's FILL_DELAY_SECONDS (0 = fills at the decision row) */
  fillDelaySeconds: number;
  /** synthetic_observation takes the 4th `position` parameter (the policy can see what it holds) */
  positionAware: boolean;
  total: number;
  /** mean return per $1 staked over the scored trades */
  returnPerDollar: number | null;
  /** total / episodes — what the policy earns per round, trades or not */
  returnPerEpisode: number | null;
  maxDrawdownPerDollar: number;
  bySide: Record<string, { trades: number; wins: number; returnPerDollar: number | null }>;
  byElapsedBucket: { bucket: string; from: number; to: number; trades: number; wins: number; returnPerDollar: number | null }[];
  errors: { episode: string | null; message: string }[];
  policyErrors: number;
  explained: number;
  slippage: number;
  /** the reward module's view of the same stream (only with `rewardFile`) */
  reward: { delay: number; steps: number; total: number; perEpisode: number | null; errors: number } | null;
  /** why nothing could be replayed (adapter / policy failed to load, no episodes, timeout); null when figures exist */
  error: string | null;
}

export interface HistoryReplayOptions {
  runtime: LiveRuntime;
  workspace: string;
  policyDir: string;
  adapterFile: string;
  history: { id: string; path: string }[];
  /** [from, to) share of each source's episodes in time order (defaults 0.6 … 1 — the part the train table did not see) */
  episodesFrom?: number | null;
  episodesTo?: number | null;
  maxEpisodes?: number | null;
  /** the train-only calibration the policy reads during the replay (LOCALCLAUDE_CALIBRATION_PATH); null = its default */
  calibrationFile?: string | null;
  rewardFile?: string | null;
  rulesFile?: string | null;
  delay?: number | null;
  /** names the policy uses for the adapter's sides, in order (null = the adapter's SIDES) */
  sides?: string[] | null;
  /** added to the price paid (default 0.01 — history prices are mids) */
  slippage?: number | null;
  timeoutMs?: number;
  signal?: AbortSignal;
  env?: Record<string, string | undefined>;
}

/** Arguments of one history replay (shared by the engine and the command rendered for the builder). */
export function historyReplayArgs(opts: Omit<HistoryReplayOptions, 'runtime' | 'workspace' | 'timeoutMs' | 'signal' | 'env'>): string[] {
  const args = ['--policy', opts.policyDir, '--adapter', opts.adapterFile];
  for (const h of opts.history) args.push('--history', `${h.id}=${h.path}`);
  const frac = (v: number | null | undefined) => typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= 1;
  if (frac(opts.episodesFrom)) args.push('--episodes-from', String(opts.episodesFrom));
  if (frac(opts.episodesTo)) args.push('--episodes-to', String(opts.episodesTo));
  if (typeof opts.maxEpisodes === 'number' && opts.maxEpisodes > 0) args.push('--max-episodes', String(Math.floor(opts.maxEpisodes)));
  if (opts.calibrationFile) args.push('--calibration', opts.calibrationFile);
  if (opts.rewardFile) {
    args.push('--reward', opts.rewardFile);
    if (opts.rulesFile) args.push('--rules', opts.rulesFile);
    if (typeof opts.delay === 'number' && Number.isFinite(opts.delay) && opts.delay >= 0) args.push('--delay', String(Math.floor(opts.delay)));
  }
  if (opts.sides?.length) args.push('--sides', opts.sides.join(','));
  if (typeof opts.slippage === 'number' && Number.isFinite(opts.slippage) && opts.slippage >= 0) args.push('--slippage', String(opts.slippage));
  return args;
}

function historyReplaySourcesOf(value: unknown): HistoryReplaySource[] {
  return (Array.isArray(value) ? value : [])
    .filter((x): x is Record<string, unknown> => !!x && typeof x === 'object')
    .map((x) => ({
      id: String(x.id ?? '').slice(0, 80),
      episodes: typeof x.episodes === 'number' ? x.episodes : 0,
      trades: typeof x.trades === 'number' ? x.trades : 0,
      wins: typeof x.wins === 'number' ? x.wins : 0,
      extraTrades: typeof x.extraTrades === 'number' ? x.extraTrades : 0,
      unscoredTrades: typeof x.unscoredTrades === 'number' ? x.unscoredTrades : 0,
      returnPerDollar: numOrNull(x.returnPerDollar),
      total: numOrNull(x.total) ?? 0,
      perEpisode: numOrNull(x.perEpisode),
    }))
    .filter((x) => x.id);
}

/**
 * Replays a policy version over the holdout part of the history sources through the adapter's
 * `synthetic_observation` (SPEC-PHASE3.md §21.6). Never throws: a timeout, an abort, a missing interpreter or a crash
 * become `ok: false` with the reason in `error`; an adapter without the function gives `available: false`.
 */
export async function runHistoryReplay(opts: HistoryReplayOptions): Promise<HistoryReplayResult> {
  const timeoutMs = opts.timeoutMs ?? HISTORY_REPLAY_TIMEOUT_MS;
  const empty = (error: string | null, available: boolean): HistoryReplayResult => ({
    ok: false,
    available,
    sources: [],
    episodes: 0,
    decisions: 0,
    trades: 0,
    wins: 0,
    winPct: null,
    extraTrades: 0,
    unscoredTrades: 0,
    lateOrders: 0,
    earlyExits: 0,
    earlyExitReturn: 0,
    heldToSettlement: 0,
    strayExits: 0,
    fillDelaySeconds: 0,
    positionAware: false,
    total: 0,
    returnPerDollar: null,
    returnPerEpisode: null,
    maxDrawdownPerDollar: 0,
    bySide: {},
    byElapsedBucket: [],
    errors: [],
    policyErrors: 0,
    explained: 0,
    slippage: opts.slippage ?? 0.01,
    reward: null,
    error,
  });
  const env = { LOCALCLAUDE_PARAMS_PATH: paramsPathOf(opts.policyDir), ...opts.env };
  let res: OneShotResult;
  try {
    res = await runHarnessTool({ runtime: opts.runtime, workspace: opts.workspace, tool: 'history_replay', args: historyReplayArgs(opts), timeoutMs, signal: opts.signal, env });
  } catch (err) {
    return empty(`The history replay could not run: ${errorText(err)}`, true);
  }
  const r = res.result;
  if (!r || res.timedOut || res.aborted) return empty(oneShotProblem('The history replay', res, timeoutMs), true);
  const bySide: HistoryReplayResult['bySide'] = {};
  if (r.bySide && typeof r.bySide === 'object' && !Array.isArray(r.bySide)) {
    for (const [side, raw] of Object.entries(r.bySide as Record<string, unknown>)) {
      if (!raw || typeof raw !== 'object') continue;
      const s = raw as Record<string, unknown>;
      bySide[side.slice(0, 40)] = { trades: typeof s.trades === 'number' ? s.trades : 0, wins: typeof s.wins === 'number' ? s.wins : 0, returnPerDollar: numOrNull(s.returnPerDollar) };
    }
  }
  const byElapsedBucket = (Array.isArray(r.byElapsedBucket) ? r.byElapsedBucket : [])
    .filter((x): x is Record<string, unknown> => !!x && typeof x === 'object')
    .map((x) => ({
      bucket: String(x.bucket ?? '').slice(0, 40),
      from: numOrNull(x.from) ?? 0,
      to: numOrNull(x.to) ?? 0,
      trades: typeof x.trades === 'number' ? x.trades : 0,
      wins: typeof x.wins === 'number' ? x.wins : 0,
      returnPerDollar: numOrNull(x.returnPerDollar),
    }));
  const errors = (Array.isArray(r.errors) ? r.errors : [])
    .filter((x): x is Record<string, unknown> => !!x && typeof x === 'object')
    .map((x) => ({ episode: x.episode === null || x.episode === undefined ? null : String(x.episode).slice(0, 120), message: String(x.message ?? '').slice(0, 600) }));
  const reward = r.reward && typeof r.reward === 'object' && !Array.isArray(r.reward) ? (r.reward as Record<string, unknown>) : null;
  return {
    ok: r.ok === true,
    available: r.available === true,
    sources: historyReplaySourcesOf(r.sources),
    episodes: typeof r.episodes === 'number' ? r.episodes : 0,
    decisions: typeof r.decisions === 'number' ? r.decisions : 0,
    trades: typeof r.trades === 'number' ? r.trades : 0,
    wins: typeof r.wins === 'number' ? r.wins : 0,
    winPct: numOrNull(r.winPct),
    extraTrades: typeof r.extraTrades === 'number' ? r.extraTrades : 0,
    unscoredTrades: typeof r.unscoredTrades === 'number' ? r.unscoredTrades : 0,
    lateOrders: typeof r.lateOrders === 'number' ? r.lateOrders : 0,
    earlyExits: typeof r.earlyExits === 'number' ? r.earlyExits : 0,
    earlyExitReturn: numOrNull(r.earlyExitReturn) ?? 0,
    heldToSettlement: typeof r.heldToSettlement === 'number' ? r.heldToSettlement : 0,
    strayExits: typeof r.strayExits === 'number' ? r.strayExits : 0,
    fillDelaySeconds: numOrNull(r.fillDelaySeconds) ?? 0,
    positionAware: r.positionAware === true,
    total: numOrNull(r.total) ?? 0,
    returnPerDollar: numOrNull(r.returnPerDollar),
    returnPerEpisode: numOrNull(r.returnPerEpisode),
    maxDrawdownPerDollar: numOrNull(r.maxDrawdownPerDollar) ?? 0,
    bySide,
    byElapsedBucket,
    errors,
    policyErrors: typeof r.policyErrors === 'number' ? r.policyErrors : 0,
    explained: typeof r.explained === 'number' ? r.explained : 0,
    slippage: numOrNull(r.slippage) ?? 0,
    reward: reward
      ? { delay: numOrNull(reward.delay) ?? 0, steps: typeof reward.steps === 'number' ? reward.steps : 0, total: numOrNull(reward.total) ?? 0, perEpisode: numOrNull(reward.perEpisode), errors: typeof reward.errors === 'number' ? reward.errors : 0 }
      : null,
    error: typeof r.error === 'string' && r.error.trim() ? r.error.trim() : null,
  };
}

/** "31 trades, 58 % wins, +0.012 per round over 243 rounds" — the figures of one history replay in plain words. */
export function describeHistoryReplay(r: Pick<HistoryReplayResult, 'episodes' | 'trades' | 'winPct' | 'returnPerEpisode'>): string {
  const signed = (n: number | null) => (n === null ? 'n/a' : `${n >= 0 ? '+' : '−'}${(Math.round(Math.abs(n) * 10000) / 10000).toString()}`);
  const wins = r.trades ? `, ${Math.round(r.winPct ?? 0)} % wins` : '';
  return `${r.trades} trade${r.trades === 1 ? '' : 's'}${wins}, ${signed(r.returnPerEpisode)} per round over ${r.episodes} round${r.episodes === 1 ? '' : 's'}`;
}

export interface ReferenceRewardInput {
  /** rule id that receives max(0, settled return) — the first "+" rule */
  plusRule: string;
  /** rule id that receives max(0, −settled return) — the first "−" rule */
  minusRule: string;
  /** every other rule id (they stay 0 in the reference reward) */
  otherRules: string[];
  /** REWARD_DELAY_STEPS to declare */
  delay: number;
}

/** First line of the files {@link renderReferenceReward} produces — how the engine recognises its own reward. */
export const REFERENCE_REWARD_MARKER = 'LocalClaude reference reward';

/**
 * The reference reward module and its tests (SPEC-PHASE3.md §21.2), rendered from the harness templates
 * (`reward_from_adapter.*`, `reward_test_from_adapter.*`) with the run's rule ids and reward delay filled in.
 */
export async function renderReferenceReward(runtime: LiveRuntime, input: ReferenceRewardInput): Promise<{ reward: string; test: string }> {
  const { reward: rewardTemplate, test: testTemplate, hash } = await referenceTemplates(runtime);
  const delay = Math.min(REWARD_DELAY_BOUNDS.max, Math.max(REWARD_DELAY_BOUNDS.min, Math.round(input.delay)));
  const ident = (id: string) => id.replace(/["'\\\n\r]/g, '_');
  const render = (text: string) =>
    text
      .replace(/__REWARD_DELAY_STEPS__/g, String(delay))
      .replace(/__PLUS_RULE__/g, ident(input.plusRule))
      .replace(/__MINUS_RULE__/g, ident(input.minusRule))
      .replace(/__OTHER_RULES__/g, JSON.stringify(input.otherRules.map(ident)));
  // §21.8: the template version the module was rendered from — a newer template re-renders an unchanged render
  const reward = render(rewardTemplate);
  const stamp = `${runtime === 'python' ? '#' : '//'} ${REFERENCE_TEMPLATE_STAMP}: ${hash}`;
  return { reward: `${reward}${reward.endsWith('\n') ? '' : '\n'}${stamp}\n`, test: render(testTemplate) };
}

/** Label of the last line of a rendered reference reward: the hash of the templates it was rendered from (§21.8). */
export const REFERENCE_TEMPLATE_STAMP = 'reference-template';

/** The reference reward templates of a runtime (line endings normalised) and a short hash of both. */
async function referenceTemplates(runtime: LiveRuntime): Promise<{ reward: string; test: string; hash: string }> {
  const [reward, test] = (
    await Promise.all([fsp.readFile(harnessAsset(runtime, 'reward_from_adapter'), 'utf8'), fsp.readFile(harnessAsset(runtime, 'reward_test_from_adapter'), 'utf8')])
  ).map((t) => t.replace(/\r\n/g, '\n'));
  const hash = createHash('sha256').update(reward).update('\0').update(test).digest('hex').slice(0, 16);
  return { reward, test, hash };
}

/**
 * The rule ids and REWARD_DELAY_STEPS a rendered reference reward carries (what {@link renderReferenceReward} was given),
 * or null when the source is not a reference reward or lacks one of them.
 */
export function referenceRewardInputOf(source: string): ReferenceRewardInput | null {
  const otherRules = referenceRewardOtherRules(source);
  if (otherRules === null) return null;
  const constant = (name: string) => new RegExp(`^[ \\t]*(?:export[ \\t]+const[ \\t]+)?${name}[ \\t]*=[ \\t]*(["'])(.*?)\\1`, 'm').exec(source)?.[2] ?? null;
  const plusRule = constant('PLUS_RULE');
  const minusRule = constant('MINUS_RULE');
  const delay = declaredRewardDelaySteps(source);
  if (plusRule === null || minusRule === null || delay === null) return null;
  return { plusRule, minusRule, otherRules, delay };
}

/**
 * §21.8: true when a reference reward was rendered from OLDER templates than the harness has now. A render stamped with
 * the template hash is outdated when the stamp differs (a builder may extend a current render — that is kept); an
 * unstamped (older) render when it differs from a fresh render with its own rule ids and delay. False for any reward
 * that is not a reference reward.
 */
export async function referenceRewardOutdated(runtime: LiveRuntime, source: string): Promise<boolean> {
  const input = referenceRewardInputOf(source);
  if (!input) return false;
  const text = source.replace(/\r\n/g, '\n');
  const stamp = new RegExp(`^(?:#|//) ${REFERENCE_TEMPLATE_STAMP}: ([0-9a-f]+)[ \\t]*$`, 'm').exec(text);
  if (stamp) return stamp[1] !== (await referenceTemplates(runtime)).hash;
  const fresh = (await renderReferenceReward(runtime, input)).reward.replace(new RegExp(`(?:#|//) ${REFERENCE_TEMPLATE_STAMP}: [0-9a-f]+\\n$`), '');
  return text.trimEnd() !== fresh.trimEnd();
}

/**
 * The rule ids a reference reward leaves at 0 by design (`OTHER_RULES = [...]` in its source), or null when the
 * source is not a reference reward. The reward tests report them as uncovered; the engine accepts exactly those.
 */
export function referenceRewardOtherRules(source: string): string[] | null {
  if (!source.slice(0, 400).includes(REFERENCE_REWARD_MARKER)) return null;
  const m = /OTHER_RULES\s*=\s*(\[[^\]]*\])/.exec(source);
  if (!m) return [];
  try {
    const parsed: unknown = JSON.parse(m[1].replace(/'/g, '"'));
    return Array.isArray(parsed) ? parsed.filter((x): x is string => typeof x === 'string') : [];
  } catch {
    return [];
  }
}

// ───────────────────────────── reference reward delay (§21.8) ─────────────────────────────

/** Measured live rounds the reference reward's delay relies on; with fewer it assumes up to one more episode. */
export const OUTCOME_LAG_MIN_ROUNDS = 3;

export interface ReferenceRewardDelayInput {
  /** the adapter's EPISODE_SECONDS (else the mission's); null = episodes have no fixed length */
  episodeSeconds: number | null;
  /** seconds between two observations */
  intervalSeconds: number;
  /** the outcome lag the evidence measured on this run's own rounds */
  outcomeLag: LiveOutcomeLag | null | undefined;
  /** the delay without an episode length (the configured rewardDelaySteps) */
  fallbackSteps: number;
}

export interface ReferenceRewardDelay {
  /** REWARD_DELAY_STEPS for the reference reward, within {@link REWARD_DELAY_BOUNDS} */
  delay: number;
  /** seconds after an episode's end the delay leaves for its outcome to be revealed; null without an episode length */
  lagSeconds: number | null;
  /** the lag was measured on at least OUTCOME_LAG_MIN_ROUNDS live rounds (false = one more episode assumed) */
  measured: boolean;
  /** the inputs it was computed from */
  episodeSeconds: number | null;
  outcomeLag: LiveOutcomeLag | null;
}

/**
 * §21.8: REWARD_DELAY_STEPS of the reference reward. A decision may come at the very start of an episode, and its
 * outcome is revealed only some time after the episode ends — so the delay covers one whole episode plus that lag
 * (measured: max(p95 + 60 s, max + 30 s); not measured yet: one more episode) plus 15 observations of margin.
 */
export function referenceRewardDelayOf(input: ReferenceRewardDelayInput): ReferenceRewardDelay {
  const clamp = (n: number) => Math.min(REWARD_DELAY_BOUNDS.max, Math.max(REWARD_DELAY_BOUNDS.min, Math.ceil(n)));
  const episode = input.episodeSeconds;
  const lag = input.outcomeLag ?? null;
  if (typeof episode !== 'number' || !Number.isFinite(episode) || episode <= 0) {
    return { delay: clamp(Math.max(1, input.fallbackSteps)), lagSeconds: null, measured: false, episodeSeconds: null, outcomeLag: lag };
  }
  const measured = !!lag && lag.n >= OUTCOME_LAG_MIN_ROUNDS;
  const lagSeconds = lag && measured ? Math.max(lag.p95 + 60, lag.max + 30) : episode;
  const steps = Math.ceil((episode + lagSeconds) / Math.max(0.05, input.intervalSeconds) - 1e-9) + 15;
  return { delay: clamp(steps), lagSeconds, measured, episodeSeconds: episode, outcomeLag: lag };
}

/**
 * What a reference reward delay covers, in words: "one round of 300 s plus 482 s for its outcome — outcomes are revealed
 * up to 451 s after a round ends (median 371 s), measured on 40 live rounds". Empty without an episode length.
 */
export function describeReferenceRewardDelay(d: ReferenceRewardDelay): string {
  if (d.episodeSeconds === null || d.lagSeconds === null) return '';
  const s = (n: number) => `${Math.round(n)} s`;
  const lag = d.outcomeLag;
  if (d.measured && lag) {
    return `one round of ${s(d.episodeSeconds)} plus ${s(d.lagSeconds)} for its outcome — outcomes are revealed up to ${s(lag.max)} after a round ends (median ${s(lag.p50)}), measured on ${lag.n} live rounds`;
  }
  const seen = lag && lag.n > 0 ? `only ${lag.n} live round${lag.n === 1 ? '' : 's'} measured so far` : 'not measured on live rounds yet';
  return `one round of ${s(d.episodeSeconds)} plus up to one more round for its outcome to be revealed — the outcome lag is ${seen}`;
}

/** The `REWARD_DELAY_STEPS = N` a reward module's source declares (Python or JS), or null when it declares none. */
export function declaredRewardDelaySteps(source: string): number | null {
  const m = /^[ \t]*(?:export[ \t]+)?(?:const[ \t]+|let[ \t]+|var[ \t]+)?REWARD_DELAY_STEPS(?:[ \t]*:[ \t]*\w+)?[ \t]*=[ \t]*(\d+)/m.exec(source);
  return m ? Number(m[1]) : null;
}
