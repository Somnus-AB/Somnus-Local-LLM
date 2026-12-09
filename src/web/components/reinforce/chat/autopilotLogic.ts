/**
 * Pure helpers for AUTOPILOT (SPEC-PHASE3.md §13.2) and decision visibility (§12.3) in the run chat: the autopilot
 * config patches, retry countdowns, the metrics-strip state, autopilot thread events and the per-instruction impact
 * line ("Applied in v4 · 0 trades since (312 steps)"). No React / DOM dependencies.
 */
import type { ReinforceRun } from '../../../../shared/protocol';
import type { AutopilotState, ReinforceConfig } from '../../../../shared/reinforce';
import type { AppliedInstruction, InstructionImpact, RunThreadEvent } from '../../../../shared/reinforceThread';
import { shortModelName } from '../../../lib/format';

/** One-line explanation shown next to every autopilot toggle. */
export const AUTOPILOT_EXPLANATION = 'runs alone — retries, self-heals, resumes after restarts; only STOP ends it';

/** Autopilot is on only when explicitly enabled (`config.autopilot === true`, §13.1). */
export function autopilotOn(config: Pick<ReinforceConfig, 'autopilot'> | null | undefined): boolean {
  return config?.autopilot === true;
}

/**
 * Config patch that turns autopilot on or off. Autopilot never waits for the user, so turning it on also turns YOLO
 * on (builder + operator sessions in bypass); turning it off leaves YOLO as it is.
 */
export function autopilotPatch(on: boolean): Partial<ReinforceConfig> {
  return on ? { autopilot: true, yolo: true } : { autopilot: false };
}

/** Config patch for a YOLO change: without YOLO a run waits for approvals, so autopilot goes off with it. */
export function yoloPatch(config: Pick<ReinforceConfig, 'autopilot'>, yolo: boolean): Partial<ReinforceConfig> {
  if (yolo) return { yolo: true };
  return autopilotOn(config) ? { yolo: false, autopilot: false } : { yolo: false };
}

// ───────────────────────────── time ─────────────────────────────

/** "2:40", "0:05", "1:02:03"; never negative. */
export function formatCountdown(ms: number): string {
  const total = Math.max(0, Math.ceil((Number.isFinite(ms) ? ms : 0) / 1000));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const p = (n: number) => String(n).padStart(2, '0');
  return h > 0 ? `${h}:${p(m)}:${p(s)}` : `${m}:${p(s)}`;
}

/** "12S", "3M", "2H", "1D" — compact elapsed time for HUD text. */
export function shortAgo(at: number, now: number): string {
  const s = Math.max(0, Math.floor((now - at) / 1000));
  if (s < 60) return `${s}S`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}M`;
  const h = Math.floor(m / 60);
  if (h < 48) return `${h}H`;
  return `${Math.floor(h / 24)}D`;
}

// ───────────────────────────── retries ─────────────────────────────

/** A retry that is more than this overdue is treated as stale bookkeeping (the engine clears it when it retries). */
export const RETRY_OVERDUE_MS = 2 * 60_000;

export interface PendingRetry {
  dueAt: number;
  /** ≤ 0 when due */
  msLeft: number;
  reason: string | null;
  /** consecutive failed attempts so far (highest stage counter) */
  failures: number;
}

/** Consecutive failed attempts recorded by the engine (highest per-stage counter). */
export function retryFailures(state: AutopilotState | null | undefined): number {
  const retries = state?.retries;
  if (!retries || typeof retries !== 'object') return 0;
  let max = 0;
  for (const value of Object.values(retries)) if (typeof value === 'number' && Number.isFinite(value)) max = Math.max(max, value);
  return max;
}

/** The scheduled retry of a running run, if any. */
export function pendingRetry(run: Pick<ReinforceRun, 'status' | 'autopilotState'>, now: number): PendingRetry | null {
  const state = run.autopilotState;
  if (!state || run.status !== 'running') return null;
  const dueAt = state.nextRetryAt;
  if (typeof dueAt !== 'number' || !Number.isFinite(dueAt)) return null;
  const msLeft = dueAt - now;
  if (msLeft < -RETRY_OVERDUE_MS) return null;
  return { dueAt, msLeft, reason: state.nextRetryReason?.trim() || null, failures: retryFailures(state) };
}

// ───────────────────────────── metrics strip ─────────────────────────────

/** Self-heals and boot resumes are worth a mention in the strip for this long. */
export const RECENT_AUTOPILOT_MS = 30 * 60_000;

export type AutopilotStripState = 'off' | 'on' | 'retry' | 'healed' | 'resumed';

export interface AutopilotStripView {
  state: AutopilotStripState;
  /** HUD text, e.g. "RETRY IN 2:40", "SELF-HEALED 3M AGO", "ON" */
  value: string;
  sub: string | null;
  tone: 'up' | 'warning' | null;
  /** Tooltip */
  title: string;
}

function truncate(text: string, max: number): string {
  const line = text.replace(/\s+/g, ' ').trim();
  return line.length <= max ? line : `${line.slice(0, max - 1).trimEnd()}…`;
}

/** What the metrics strip says about autopilot right now. */
export function autopilotStrip(run: Pick<ReinforceRun, 'status' | 'config' | 'autopilotState'>, now: number): AutopilotStripView {
  const on = autopilotOn(run.config);
  const state = run.autopilotState ?? null;
  const retry = pendingRetry(run, now);
  if (retry) {
    const value = retry.msLeft <= 1000 ? 'RETRY NOW' : `RETRY IN ${formatCountdown(retry.msLeft)}`;
    const failures = retry.failures > 0 ? `after ${retry.failures} failed ${retry.failures === 1 ? 'attempt' : 'attempts'}` : null;
    const sub = retry.reason ? truncate(retry.reason, 48) : failures;
    return {
      state: 'retry',
      value,
      sub,
      tone: 'warning',
      title: [retry.reason ?? 'The last attempt failed', failures, `next attempt ${new Date(retry.dueAt).toLocaleTimeString()}`]
        .filter(Boolean)
        .join(' · '),
    };
  }
  if (on && state?.lastSelfHealAt && now - state.lastSelfHealAt < RECENT_AUTOPILOT_MS && run.status === 'running') {
    return {
      state: 'healed',
      value: `SELF-HEALED ${shortAgo(state.lastSelfHealAt, now)} AGO`,
      sub: state.lastSelfHealText ? truncate(state.lastSelfHealText, 48) : null,
      tone: 'up',
      title: state.lastSelfHealText ?? 'The run repaired its feed or environment by itself',
    };
  }
  if (on && state?.resumedOnBootAt && now - state.resumedOnBootAt < RECENT_AUTOPILOT_MS && run.status === 'running') {
    return {
      state: 'resumed',
      value: `RESUMED ${shortAgo(state.resumedOnBootAt, now)} AGO`,
      sub: 'after the app restarted',
      tone: 'up',
      title: 'The run came back by itself when the app restarted',
    };
  }
  if (on) {
    const fallback = state?.fallbackBuilderModel ? shortModelName(state.fallbackBuilderModel) : null;
    return {
      state: 'on',
      value: 'ON',
      sub: fallback ? `builder → ${fallback}` : 'runs alone',
      tone: run.status === 'running' ? 'up' : null,
      title: fallback
        ? `Autopilot on — switched to the fallback builder model ${fallback} after repeated model failures`
        : `Autopilot on — ${AUTOPILOT_EXPLANATION}`,
    };
  }
  return {
    state: 'off',
    value: 'OFF',
    sub: 'pauses on failures',
    tone: null,
    title: 'Autopilot off — failures pause the run and questions wait for you. Turn it on in the header or in Settings.',
  };
}

// ───────────────────────────── thread events ─────────────────────────────

export type AutopilotEvent = Extract<RunThreadEvent, 'auto_resumed' | 'retry' | 'self_heal'>;

export function isAutopilotEvent(event: RunThreadEvent | null | undefined): event is AutopilotEvent {
  return event === 'auto_resumed' || event === 'retry' || event === 'self_heal';
}

export const AUTOPILOT_EVENT_LABELS: Record<AutopilotEvent, string> = {
  auto_resumed: 'Resumed after restart',
  retry: 'Retry',
  self_heal: 'Self-healed',
};

export interface AutopilotEventView {
  kind: AutopilotEvent;
  label: string;
  /** The reason as recorded by the engine ('' when the event has no text) */
  text: string;
  /** "2:40" while the next attempt of the latest retry is pending, null otherwise */
  countdown: string | null;
  /** "next attempt 14:32" (viewer's locale) when a retry is scheduled */
  dueText: string | null;
  tone: 'success' | 'warning';
}

/**
 * Render model of an autopilot thread event. `nextRetryAt` is only meaningful for the latest `retry` event of a
 * running run — older retry rows have already been retried.
 */
export function autopilotEventView(kind: AutopilotEvent, text: string, nextRetryAt: number | null, now: number): AutopilotEventView {
  const label = AUTOPILOT_EVENT_LABELS[kind];
  const body = text.trim();
  let countdown: string | null = null;
  let dueText: string | null = null;
  if (kind === 'retry' && nextRetryAt !== null && Number.isFinite(nextRetryAt) && nextRetryAt - now >= -RETRY_OVERDUE_MS) {
    countdown = nextRetryAt - now <= 1000 ? 'now' : formatCountdown(nextRetryAt - now);
    dueText = `next attempt ${new Date(nextRetryAt).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`;
  }
  return {
    kind,
    label,
    text: body.toLowerCase() === label.toLowerCase() ? '' : body,
    countdown,
    dueText,
    tone: kind === 'retry' ? 'warning' : 'success',
  };
}

// ───────────────────────────── instruction impact (§12.3) ─────────────────────────────

/** Client and server clocks may differ a little when matching an instruction by time. */
const MATCH_SKEW_MS = 10 * 60_000;

function normalizeText(text: string): string {
  return text.replace(/\s+/g, ' ').trim().toLowerCase();
}

/** The tracked entry of an applied user message: by id, else by text (case-insensitive) and time. */
export function appliedInstructionFor(
  run: Pick<ReinforceRun, 'appliedInstructions'>,
  entry: { id: string; text: string; at: number; appliedAt: number | null },
): AppliedInstruction | null {
  const list = Array.isArray(run.appliedInstructions) ? run.appliedInstructions : [];
  if (list.length === 0) return null;
  const byId = list.find((a) => a && a.id === entry.id);
  if (byId) return byId;
  const text = normalizeText(entry.text);
  return (
    list.find(
      (a) =>
        a &&
        typeof a.text === 'string' &&
        normalizeText(a.text) === text &&
        (entry.appliedAt === null || Math.abs(a.appliedAt - entry.appliedAt) <= MATCH_SKEW_MS) &&
        a.appliedAt >= entry.at - MATCH_SKEW_MS,
    ) ?? null
  );
}

export function impactFor(run: Pick<ReinforceRun, 'instructionImpact'>, instructionId: string): InstructionImpact | null {
  const list = Array.isArray(run.instructionImpact) ? run.instructionImpact : [];
  return list.find((i) => i && i.instructionId === instructionId) ?? null;
}

export interface InstructionImpactView {
  /** e.g. "Applied in v4 · 0 trades since (312 steps)" or "Applied in v4 · ✓ 3 trades since (1,204 steps)" */
  text: string;
  /** The champion traded at least once since the instruction applied */
  traded: boolean;
  tradesSince: number;
  stepsSince: number;
  lastTradeAt: number | null;
  /** Policy version the counters started at (live runs) */
  sinceVersion: number | null;
}

function count(n: number, singular: string, plural: string): string {
  return `${n.toLocaleString('en-US')} ${n === 1 ? singular : plural}`;
}

/** The live line under an applied instruction. Without counters (goal runs, older servers) only "Applied in …". */
export function instructionImpactView(applied: AppliedInstruction, impact: InstructionImpact | null): InstructionImpactView {
  const where = applied.sinceVersion !== null && applied.sinceVersion !== undefined ? `v${applied.sinceVersion}` : applied.appliedIn;
  const head = where ? `Applied in ${where}` : 'Applied';
  if (!impact) {
    return { text: head, traded: false, tradesSince: 0, stepsSince: 0, lastTradeAt: null, sinceVersion: applied.sinceVersion ?? null };
  }
  const trades = Math.max(0, Math.floor(impact.tradesSince));
  const steps = Math.max(0, Math.floor(impact.stepsSince));
  const since = `${count(trades, 'trade', 'trades')} since (${count(steps, 'step', 'steps')})`;
  return {
    text: trades > 0 ? `${head} · ✓ ${since}` : `${head} · ${since}`,
    traded: trades > 0,
    tradesSince: trades,
    stepsSince: steps,
    lastTradeAt: typeof impact.lastTradeAt === 'number' && Number.isFinite(impact.lastTradeAt) ? impact.lastTradeAt : null,
    sinceVersion: applied.sinceVersion ?? null,
  };
}
