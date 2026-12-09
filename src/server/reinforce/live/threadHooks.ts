import { randomUUID } from 'node:crypto';
import type { LivePolicyStatus, ReinforceRun } from '../../../shared/reinforce';
import type { PendingInstruction, RunThreadEntry, RunThreadEvent } from '../../../shared/reinforceThread';
import type { LiveDeps } from './types';

/**
 * Run-thread hooks of LIVE runs (SPEC-PHASE3.md §10.1): policy status changes and learning-cycle results are reported
 * through the optional `LiveDeps.onThreadEvent`, and user instructions waiting in `run.pendingInstructions` are consumed
 * by the next improvement cycle (the matching `user` thread entries are marked applied).
 */

/** Policy statuses that appear in the run thread (building / retired are not reported). */
export const REPORTED_POLICY_STATUSES: ReadonlySet<LivePolicyStatus> = new Set<LivePolicyStatus>([
  'candidate',
  'shadow',
  'champion',
  'rejected',
  'failed',
]);

const MAX_ENTRY_TEXT = 2000;

function clip(text: string): string {
  const t = text.trim();
  return t.length > MAX_ENTRY_TEXT ? `${t.slice(0, MAX_ENTRY_TEXT - 1)}…` : t;
}

export function newThreadEntryId(): string {
  return randomUUID().replace(/-/g, '').slice(0, 16);
}

export function policyThreadEntry(version: number, status: LivePolicyStatus, text: string, at: number): RunThreadEntry {
  return { id: newThreadEntryId(), at, kind: 'policy', version, status, text: clip(text) };
}

export function learningsThreadEntry(items: readonly string[], at: number): RunThreadEntry {
  return { id: newThreadEntryId(), at, kind: 'learnings', items: [...items] };
}

export function eventThreadEntry(event: RunThreadEvent, text: string, at: number): RunThreadEntry {
  return { id: newThreadEntryId(), at, kind: 'event', event, text: clip(text) };
}

/** Calls the optional hook; a throwing hook never disturbs the engine. */
export function reportThreadEntry(deps: Pick<LiveDeps, 'onThreadEvent'>, runId: string, entry: RunThreadEntry): void {
  const hook = deps.onThreadEvent;
  if (!hook) return;
  try {
    hook(runId, entry);
  } catch (err) {
    console.error(`[localclaude] live run ${runId}: thread hook failed: ${err instanceof Error ? err.message : String(err)}`);
  }
}

/** Usable pending instructions of a run (non-empty text), oldest first. Does not modify the run. */
export function pendingInstructionsOf(run: ReinforceRun): PendingInstruction[] {
  const list = Array.isArray(run.pendingInstructions) ? run.pendingInstructions : [];
  return list
    .filter(
      (p): p is PendingInstruction =>
        !!p && typeof p === 'object' && typeof p.id === 'string' && typeof p.text === 'string' && p.text.trim().length > 0,
    )
    .map((p) => ({ id: p.id, text: p.text.trim(), at: typeof p.at === 'number' ? p.at : 0 }))
    .sort((a, b) => a.at - b.at);
}

type UserEntry = Extract<RunThreadEntry, { kind: 'user' }>;

/**
 * Hands the instructions an improvement cycle consumed back to the queue when that cycle never produced an evaluated
 * version (builder crash, missing policy, interrupted by a pause / restart): the next cycle applies them again, their
 * §12.3 counters start over there, and the user entries show "pending" again instead of "applied in v4" for a v4
 * that never ran. Returns the number of instructions re-queued.
 */
export function requeueInstructionsOfVersion(run: ReinforceRun, version: number): number {
  const applied = Array.isArray(run.appliedInstructions) ? run.appliedInstructions : [];
  const taken = applied.filter((a) => a.sinceVersion === version);
  if (!taken.length) return 0;
  const ids = new Set(taken.map((a) => a.id));
  const pending = Array.isArray(run.pendingInstructions) ? run.pendingInstructions.filter((p) => !!p && !ids.has(p.id)) : [];
  for (const a of taken) pending.push({ id: a.id, text: a.text, at: a.appliedAt });
  run.pendingInstructions = pending.sort((x, y) => x.at - y.at);
  run.appliedInstructions = applied.filter((a) => !ids.has(a.id));
  run.instructionImpact = (Array.isArray(run.instructionImpact) ? run.instructionImpact : []).filter((i) => !ids.has(i.instructionId));
  const label = `Improvement cycle → v${version}`;
  for (const e of Array.isArray(run.thread) ? run.thread : []) {
    if (!e || e.kind !== 'user') continue;
    if (ids.has(e.id) || (e.appliedIn === label && taken.some((a) => a.text.trim() === e.text.trim()))) {
      e.appliedAt = null;
      e.appliedIn = null;
    }
  }
  return taken.length;
}

/**
 * Removes consumed instructions from `run.pendingInstructions` and marks the matching `user` thread entries applied
 * (`appliedAt`, `appliedIn`, e.g. "Improvement cycle → v3"). An instruction matches the user entry with the same id,
 * otherwise a still-pending user entry with the same text. Returns the number of thread entries marked.
 */
export function markInstructionsApplied(
  run: ReinforceRun,
  instructions: readonly PendingInstruction[],
  appliedIn: string,
  now: number,
): number {
  if (!instructions.length) return 0;
  const ids = new Set(instructions.map((i) => i.id));
  if (Array.isArray(run.pendingInstructions)) {
    run.pendingInstructions = run.pendingInstructions.filter((p) => !!p && !ids.has(p.id));
  }
  const users = (Array.isArray(run.thread) ? run.thread : []).filter((e): e is UserEntry => !!e && e.kind === 'user');
  let marked = 0;
  for (const instruction of instructions) {
    const entry =
      users.find((e) => e.id === instruction.id) ??
      users.find((e) => e.appliedAt === null && typeof e.text === 'string' && e.text.trim() === instruction.text.trim());
    if (!entry || entry.appliedAt !== null) continue;
    entry.appliedAt = now;
    entry.appliedIn = appliedIn;
    marked++;
  }
  return marked;
}
