import fs from 'node:fs';
import path from 'node:path';
import type { ModelInfo } from '../../shared/protocol';
import { DEFAULT_GPU_MEMORY_GB, GPU_FIT_FACTOR, PREFERRED_BUILDER_CONTEXT_WINDOW, formatContextK, pickModelForGpu, type RankedModel } from '../../shared/modelFit';
import type { AutopilotState, ReinforceConfig, ReinforceRun } from '../../shared/reinforce';
import type { AppliedInstruction, InstructionImpact } from '../../shared/reinforceThread';

/**
 * AUTOPILOT helpers shared by the GOAL engine, the LIVE engine and the service (SPEC-PHASE3.md §13): retry back-off,
 * model-failure classification and fallback builder selection, boot-time crash-loop guard, and the lenient
 * normalization of the §12.3 / §13 bookkeeping stored with a run.
 */

/** Retry back-off after a failed setup / improvement cycle / iteration: 1 → 3 → 8 → 15 min, then every 15 min. */
export const RETRY_BACKOFF_MS: readonly number[] = [60_000, 180_000, 480_000, 900_000];
/** Consecutive model-caused failures before the engine switches to a fallback builder model. */
export const MODEL_FAILURES_BEFORE_FALLBACK = 2;
/** VRAM assumed when the training environment does not report the GPU, and the share of it a model must fit in (shared/modelFit.ts). */
export { DEFAULT_GPU_MEMORY_GB, GPU_FIT_FACTOR };
/** Crash-loop guard: this many server starts within the window → autopilot runs stay paused with a notice. */
export const CRASH_LOOP_BOOTS = 3;
export const CRASH_LOOP_WINDOW_MS = 10 * 60_000;
/** Longest failing-output tail carried into the next builder prompt. */
export const FAILURE_TAIL_MAX_CHARS = 2500;
/** Applied instructions kept on a run (oldest dropped, with their counters). */
export const APPLIED_INSTRUCTIONS_MAX = 200;
export const BOOT_LOG_FILE = 'boot-log.json';

/** Stage keys used in `AutopilotState.retries` (per-version improve keys look like "improve:v4"). */
export type RetryStage = 'setup' | 'start' | 'iteration' | 'improve' | 'feed' | 'reward';

const STAGE_LABELS: Record<RetryStage, string> = {
  setup: 'setup',
  start: 'the live loop',
  iteration: 'the iteration',
  improve: 'the improvement cycle',
  feed: 'the feed repair',
  reward: 'the reward function repair',
};

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

/**
 * Autopilot is on when the config says so (runs stored before the field existed follow their YOLO setting) — and only
 * with YOLO: §13.1.1 relies on bypass builder / operator sessions (no permission prompts, `ask_user` auto-answered),
 * so a config that says autopilot without YOLO is treated as autopilot off (validate.ts normalizes it the same way).
 */
export function autopilotEnabled(config: Pick<ReinforceConfig, 'autopilot' | 'yolo'>): boolean {
  return config.yolo === true && (typeof config.autopilot === 'boolean' ? config.autopilot : true);
}

export function initialAutopilotState(): AutopilotState {
  return {
    retries: {},
    nextRetryAt: null,
    nextRetryReason: null,
    lastSelfHealAt: null,
    lastSelfHealText: null,
    resumedOnBootAt: null,
    fallbackBuilderModel: null,
    declaredRewardDelay: null,
  };
}

/** The run's autopilot bookkeeping, created on first use. */
export function autopilotStateOf(run: ReinforceRun): AutopilotState {
  if (!run.autopilotState) run.autopilotState = initialAutopilotState();
  return run.autopilotState;
}

/** Delay before retry number `failures + 1` (`failures` ≥ 1 = attempts that failed so far). */
export function retryDelayMs(failures: number, schedule: readonly number[] = RETRY_BACKOFF_MS): number {
  const steps = schedule.length ? schedule : RETRY_BACKOFF_MS;
  const index = Math.min(Math.max(1, Math.floor(failures)) - 1, steps.length - 1);
  return Math.max(0, steps[index]);
}

export function formatDelay(ms: number): string {
  if (ms >= 60_000) {
    const minutes = Math.round(ms / 60_000);
    return `${minutes} min`;
  }
  return `${Math.max(1, Math.round(ms / 1000))} s`;
}

export function stageLabel(stage: RetryStage | string): string {
  return (STAGE_LABELS as Record<string, string>)[stage] ?? stage;
}

/** Phase detail while a retry is pending, e.g. "Retrying setup in 3 min · attempt 3". */
export function retryDetail(stage: RetryStage | string, delayMs: number, attempt: number): string {
  return `Retrying ${stageLabel(stage)} in ${formatDelay(delayMs)} · attempt ${attempt}`;
}

/** The last `max` characters of a failing output (whole lines where possible). */
export function clipTail(text: string, max: number = FAILURE_TAIL_MAX_CHARS): string {
  const t = (text ?? '').replace(/\r\n/g, '\n').trim();
  if (t.length <= max) return t;
  const cut = t.slice(t.length - max);
  const nl = cut.indexOf('\n');
  return `…${nl > 0 && nl < 200 ? cut.slice(nl + 1) : cut}`;
}

export type ModelFailureKind = 'out_of_memory' | 'model_not_found' | 'unreachable' | 'empty_reply';

/**
 * Appended to a failure reason when the builder session produced neither text nor tool calls, so
 * {@link classifyModelFailure} counts the attempt as a model failure (§13.1.2 "repeated empty replies").
 */
export const EMPTY_REPLIES_NOTE = 'the builder produced repeated empty replies (no text and no tool calls)';

/** Ollama error classes that mean the builder MODEL failed (not the code it wrote). */
export function classifyModelFailure(text: string): ModelFailureKind | null {
  // Ollama quotes a rejected tool call's raw text (often a whole source file) — its words say nothing about the model.
  const t = (text ?? '').replace(/raw='[\s\S]*?', err=/g, "raw='…', err=");
  if (/out of memory|out_of_memory|cuda(?:malloc)? (?:error|failed)|insufficient (?:gpu )?memory|failed to allocate|not enough (?:memory|vram)/i.test(t)) return 'out_of_memory';
  if (/model[^\n]{0,60}(?:was )?not found|model_not_found|no such model|pull it with `ollama pull|not found in ollama/i.test(t)) return 'model_not_found';
  if (/can'?t reach ollama|cannot reach ollama|unreachable|lost the connection to ollama|econnrefused|did not respond within|ollama (?:is )?not running/i.test(t)) return 'unreachable';
  if (/repeated empty repl(?:y|ies)|empty (?:reply|replies|response|responses)|(?:returned|produced) (?:nothing|no (?:text|content))/i.test(t)) return 'empty_reply';
  return null;
}

export interface FallbackModelOptions {
  /** the configured builder model and any fallback that failed too */
  exclude: readonly string[];
  /** null → {@link DEFAULT_GPU_MEMORY_GB} */
  gpuMemoryGb: number | null;
  /** the num_ctx the builder runs with (default {@link PREFERRED_BUILDER_CONTEXT_WINDOW}); the KV cache is sized for it */
  contextWindow?: number;
}

/**
 * The installed tool-capable local (non-cloud) model to build with: the largest one that fits the GPU at the context
 * window (weights + KV cache + overhead ≤ 0.92 × VRAM, see shared/modelFit.ts) and isn't excluded — or, when nothing
 * fits, the smallest candidate (`fit.fits === false`, `fit.reason` says why). Null only when no candidate exists.
 */
export function selectFallbackModel(models: readonly ModelInfo[], opts: FallbackModelOptions): RankedModel | null {
  return pickModelForGpu(models, {
    gpuMemoryGb: opts.gpuMemoryGb,
    contextWindow: opts.contextWindow ?? PREFERRED_BUILDER_CONTEXT_WINDOW,
    exclude: opts.exclude,
  });
}

/** The thread / retry note after {@link selectFallbackModel} (`previous` = the model that failed repeatedly). */
export function fallbackSwitchNote(candidate: RankedModel | null, previous: string): string {
  if (!candidate) return ' No other installed tool-capable model is available, so the builder model stays.';
  const { model, fit } = candidate;
  if (fit.fits) {
    return ` Switched the builder to the fallback model \`${model.name}\` (${previous} failed repeatedly; ${fit.reason}).`;
  }
  return ` No installed tool-capable model fits the GPU at a ${formatContextK(fit.contextWindow)} window; switched the builder to the smallest one, \`${model.name}\` (${previous} failed repeatedly; ${fit.reason}).`;
}

// ───────────────────────────── boot-time crash-loop guard ─────────────────────────────

export interface BootRecord {
  /**
   * server starts inside the window that followed an UNCLEAN exit (a crash, a kill, a power cut), oldest first — this
   * start included unless the previous instance shut down cleanly
   */
  boots: number[];
  /** true when this start is the CRASH_LOOP_BOOTS-th unclean start within CRASH_LOOP_WINDOW_MS */
  crashLoop: boolean;
}

/** On-disk shape of `<dataDir>/reinforce/boot-log.json`. */
interface BootLogFile {
  boots: number[];
  /** the last server start */
  lastBootAt: number | null;
  /** set by {@link recordCleanShutdown}; a start whose previous instance shut down cleanly is not a crash */
  cleanShutdownAt: number | null;
}

function readBootLog(file: string, now: number): BootLogFile {
  try {
    const raw = JSON.parse(fs.readFileSync(file, 'utf8').replace(/^﻿/, '')) as Record<string, unknown>;
    if (!isPlainObject(raw)) return { boots: [], lastBootAt: null, cleanShutdownAt: null };
    const boots = Array.isArray(raw.boots) ? raw.boots.filter((b): b is number => typeof b === 'number' && Number.isFinite(b) && b <= now) : [];
    const lastBootAt = typeof raw.lastBootAt === 'number' && Number.isFinite(raw.lastBootAt) ? raw.lastBootAt : (boots[boots.length - 1] ?? null);
    const cleanShutdownAt = typeof raw.cleanShutdownAt === 'number' && Number.isFinite(raw.cleanShutdownAt) ? raw.cleanShutdownAt : null;
    return { boots, lastBootAt, cleanShutdownAt };
  } catch {
    return { boots: [], lastBootAt: null, cleanShutdownAt: null };
  }
}

function writeBootLog(file: string, log: BootLogFile): void {
  try {
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, `${JSON.stringify(log)}\n`, 'utf8');
  } catch {
    /* the guard degrades to "not a crash loop" when the log can't be written */
  }
}

/**
 * Records this server start in `<dataDir>/reinforce/boot-log.json` and tells whether the server is in a crash loop
 * (3 starts within 10 minutes whose previous instance did NOT shut down cleanly — a user restarting the app three
 * times after a settings change is not a crash loop, see {@link recordCleanShutdown}). Never throws: an unreadable
 * log counts as the first boot.
 */
export function recordBoot(file: string, now: number, opts: { windowMs?: number; boots?: number } = {}): BootRecord {
  const windowMs = opts.windowMs ?? CRASH_LOOP_WINDOW_MS;
  const limit = opts.boots ?? CRASH_LOOP_BOOTS;
  const previous = readBootLog(file, now);
  const cleanExit = previous.cleanShutdownAt !== null && previous.cleanShutdownAt >= (previous.lastBootAt ?? 0);
  const recent = previous.boots.filter((b) => now - b < windowMs);
  const boots = (cleanExit ? recent : [...recent, now]).sort((a, b) => a - b).slice(-Math.max(limit, 10));
  writeBootLog(file, { boots, lastBootAt: now, cleanShutdownAt: null });
  return { boots, crashLoop: !cleanExit && boots.filter((b) => now - b < windowMs).length >= limit };
}

/**
 * Marks a clean server shutdown in the boot log (called by the Reinforce service once its engines are down): the next
 * start does not count toward the crash-loop guard.
 */
export function recordCleanShutdown(file: string, now: number): void {
  const log = readBootLog(file, Number.MAX_SAFE_INTEGER);
  writeBootLog(file, { ...log, cleanShutdownAt: now });
}

// ───────────────────────────── stored-run normalization (lenient, never throws) ─────────────────────────────

const numOrNull = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const strOrNull = (v: unknown): string | null => (typeof v === 'string' && v ? v : null);

/** AutopilotState from a run file; null when nothing usable is stored. */
export function sanitizeStoredAutopilotState(raw: unknown): AutopilotState | null {
  if (!isPlainObject(raw)) return null;
  const retries: Record<string, number> = {};
  if (isPlainObject(raw.retries)) {
    for (const [k, v] of Object.entries(raw.retries)) {
      if (typeof k === 'string' && k && typeof v === 'number' && Number.isFinite(v) && v > 0) retries[k] = Math.floor(v);
    }
  }
  const declared = numOrNull(raw.declaredRewardDelay);
  return {
    retries,
    nextRetryAt: numOrNull(raw.nextRetryAt),
    nextRetryReason: strOrNull(raw.nextRetryReason),
    lastSelfHealAt: numOrNull(raw.lastSelfHealAt),
    lastSelfHealText: strOrNull(raw.lastSelfHealText),
    resumedOnBootAt: numOrNull(raw.resumedOnBootAt),
    fallbackBuilderModel: strOrNull(raw.fallbackBuilderModel),
    declaredRewardDelay: declared !== null && Number.isInteger(declared) && declared >= 1 && declared <= 5000 ? declared : null,
  };
}

export function sanitizeStoredAppliedInstructions(raw: unknown, fallbackAt: number): AppliedInstruction[] {
  if (!Array.isArray(raw)) return [];
  const seen = new Set<string>();
  const out: AppliedInstruction[] = [];
  for (const item of raw) {
    if (!isPlainObject(item) || typeof item.id !== 'string' || !item.id || typeof item.text !== 'string' || !item.text.trim() || seen.has(item.id)) continue;
    seen.add(item.id);
    const since = numOrNull(item.sinceVersion);
    out.push({
      id: item.id,
      text: item.text,
      appliedAt: numOrNull(item.appliedAt) ?? fallbackAt,
      appliedIn: typeof item.appliedIn === 'string' && item.appliedIn ? item.appliedIn : 'Run',
      sinceVersion: since !== null && since >= 1 ? Math.floor(since) : null,
    });
  }
  return out.slice(-APPLIED_INSTRUCTIONS_MAX);
}

/** Counters of stored applied instructions (unknown ids dropped, missing ones start at zero). */
export function sanitizeStoredInstructionImpact(raw: unknown, applied: readonly AppliedInstruction[]): InstructionImpact[] {
  const ids = new Set(applied.map((a) => a.id));
  const byId = new Map<string, InstructionImpact>();
  for (const item of Array.isArray(raw) ? raw : []) {
    if (!isPlainObject(item) || typeof item.instructionId !== 'string' || !ids.has(item.instructionId)) continue;
    byId.set(item.instructionId, {
      instructionId: item.instructionId,
      stepsSince: Math.max(0, Math.floor(numOrNull(item.stepsSince) ?? 0)),
      tradesSince: Math.max(0, Math.floor(numOrNull(item.tradesSince) ?? 0)),
      lastTradeAt: numOrNull(item.lastTradeAt),
    });
  }
  return applied.map((a) => byId.get(a.id) ?? { instructionId: a.id, stepsSince: 0, tradesSince: 0, lastTradeAt: null });
}

/**
 * Records instructions the engine consumed (§12.3): appends them to `run.appliedInstructions` (bounded) and creates
 * zeroed counters for LIVE runs (`sinceVersion` set). Instructions already recorded are left alone.
 */
export function recordAppliedInstructions(
  run: ReinforceRun,
  instructions: readonly { id: string; text: string }[],
  appliedIn: string,
  sinceVersion: number | null,
  now: number,
): void {
  if (!instructions.length) return;
  const applied = (run.appliedInstructions ??= []);
  const impact = (run.instructionImpact ??= []);
  const known = new Set(applied.map((a) => a.id));
  for (const i of instructions) {
    if (known.has(i.id)) continue;
    known.add(i.id);
    applied.push({ id: i.id, text: i.text, appliedAt: now, appliedIn, sinceVersion });
    if (sinceVersion !== null && !impact.some((x) => x.instructionId === i.id)) {
      impact.push({ instructionId: i.id, stepsSince: 0, tradesSince: 0, lastTradeAt: null });
    }
  }
  if (applied.length > APPLIED_INSTRUCTIONS_MAX) {
    const dropped = new Set(applied.splice(0, applied.length - APPLIED_INSTRUCTIONS_MAX).map((a) => a.id));
    run.instructionImpact = impact.filter((x) => !dropped.has(x.instructionId));
  }
}

/**
 * Bumps the §12.3 counters for one champion step: every instruction applied from `policyVersion` on counts the step,
 * and the trade when the policy reported one.
 */
export function bumpInstructionImpact(run: ReinforceRun, policyVersion: number, traded: boolean, at: number): void {
  const applied = run.appliedInstructions;
  if (!applied?.length) return;
  const impact = (run.instructionImpact ??= []);
  for (const a of applied) {
    if (a.sinceVersion === null || policyVersion < a.sinceVersion) continue;
    let counter = impact.find((x) => x.instructionId === a.id);
    if (!counter) {
      counter = { instructionId: a.id, stepsSince: 0, tradesSince: 0, lastTradeAt: null };
      impact.push(counter);
    }
    counter.stepsSince++;
    if (traded) {
      counter.tradesSince++;
      counter.lastTradeAt = at;
    }
  }
}
