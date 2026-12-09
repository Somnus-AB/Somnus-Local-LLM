import fs from 'node:fs';
import path from 'node:path';

/**
 * SPEC-PHASE3.md §22.1: the run publishes the champion's current decision — with the checklist of rules the policy
 * evaluated — to `.localclaude/live/decision.json`, so the environment's own UI (e.g. a trading desk) can show what the
 * policy is checking right now and why it bought or held. The file is small, rewritten every step, and git-excluded.
 */

/** One rule a policy evaluated this step: `ok` null = not evaluated (an earlier rule already decided). */
export interface PolicyCheck {
  rule: string;
  ok: boolean | null;
  value: string | number | boolean | null;
  need: string | null;
}

export interface DecisionSnapshot {
  at: number;
  seq: number;
  version: number | null;
  action: string | null;
  side: string | null;
  amount: number | null;
  traded: boolean;
  reasoning: string | null;
  signals: Record<string, unknown> | null;
  checks: PolicyCheck[] | null;
  error: string | null;
}

export interface LiveDecisionRecord {
  runId: string;
  title: string;
  updatedAt: number;
  mode: 'shadow' | 'live';
  championVersion: number | null;
  /** the episode length the mission declares (seconds), when it has one */
  episodeSeconds: number | null;
  current: DecisionSnapshot;
  /** the champion's last decision that traded (kept across steps) */
  lastTrade: DecisionSnapshot | null;
}

export const MAX_CHECKS = 24;
const MAX_TEXT = 160;

function clip(s: string, n = MAX_TEXT): string {
  const t = s.replace(/\s+/g, ' ').trim();
  return t.length > n ? `${t.slice(0, n - 1)}…` : t;
}

function scalar(v: unknown): string | number | boolean | null {
  if (typeof v === 'number') return Number.isFinite(v) ? Math.round(v * 1e6) / 1e6 : null;
  if (typeof v === 'boolean') return v;
  if (typeof v === 'string') return clip(v, 80);
  return null;
}

/** The `checks` a policy returned, sanitized: [{rule, ok, value, need}], at most {@link MAX_CHECKS}; null when absent. */
export function policyChecks(action: unknown): PolicyCheck[] | null {
  if (!action || typeof action !== 'object' || Array.isArray(action)) return null;
  const raw = (action as Record<string, unknown>).checks;
  if (!Array.isArray(raw)) return null;
  const out: PolicyCheck[] = [];
  for (const c of raw) {
    if (!c || typeof c !== 'object' || Array.isArray(c)) continue;
    const o = c as Record<string, unknown>;
    const name = [o.rule, o.name, o.label, o.check].find((x) => typeof x === 'string' && x.trim());
    if (typeof name !== 'string') continue;
    const ok = o.ok ?? o.pass ?? o.passed;
    out.push({
      rule: clip(name, 80),
      ok: typeof ok === 'boolean' ? ok : null,
      value: scalar(o.value),
      need: typeof o.need === 'string' && o.need.trim() ? clip(o.need, 80) : typeof o.need === 'number' ? String(scalar(o.need)) : null,
    });
    if (out.length >= MAX_CHECKS) break;
  }
  return out;
}

function flatSignals(signals: unknown): Record<string, unknown> | null {
  if (!signals || typeof signals !== 'object' || Array.isArray(signals)) return null;
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(signals as Record<string, unknown>).slice(0, 32)) out[clip(k, 60)] = scalar(v);
  return out;
}

/** The decision of one step as the UI shows it. */
export function decisionSnapshot(input: {
  at: number;
  seq: number;
  version: number | null;
  action: unknown;
  traded: boolean;
  reasoning: string | null;
  signals: unknown;
  error: string | null;
}): DecisionSnapshot {
  const a = input.action && typeof input.action === 'object' && !Array.isArray(input.action) ? (input.action as Record<string, unknown>) : null;
  const name = a ? [a.action, a.type, a.decision].find((x) => typeof x === 'string') : typeof input.action === 'string' ? input.action : null;
  const amount = a && typeof a.amount === 'number' && Number.isFinite(a.amount) ? a.amount : null;
  return {
    at: input.at,
    seq: input.seq,
    version: input.version,
    action: typeof name === 'string' ? clip(name, 40) : null,
    side: a && typeof a.side === 'string' ? clip(a.side, 40) : null,
    amount,
    traded: input.traded,
    reasoning: input.reasoning ? clip(input.reasoning, 300) : null,
    signals: flatSignals(input.signals),
    checks: policyChecks(input.action),
    error: input.error ? clip(input.error, 300) : null,
  };
}

/** Writes the record atomically (temp file + rename; a direct write when a reader holds the file on Windows). Never throws. */
export function writeDecisionFile(file: string, record: LiveDecisionRecord): void {
  const text = `${JSON.stringify(record, null, 1)}\n`;
  try {
    fs.mkdirSync(path.dirname(file), { recursive: true });
    const tmp = `${file}.${process.pid}.tmp`;
    fs.writeFileSync(tmp, text);
    try {
      fs.renameSync(tmp, file);
    } catch {
      fs.writeFileSync(file, text);
      fs.rmSync(tmp, { force: true });
    }
  } catch {
    // the decision file is a convenience for the environment's UI — never let it break a step
  }
}
