import { randomBytes } from 'node:crypto';
import type { BaseChange, BaseFact, BaseField, BaseProposal, LiveConfig, ReinforceRun, RewardRule } from '../../../shared/reinforce';

/**
 * SPEC-PHASE3.md §19 — the BASE of a LIVE run: the mission, the round length, the entries per round, the base facts
 * (looked up in the project docs and the observations, each with its source) and the reward rules. While the base is
 * locked (the default once a mission exists), only the user changes it: whatever the run itself would change — the
 * reward audit, the data check, the run operator, a builder — is recorded as a proposal and the run keeps working.
 * The user approves or rejects proposals whenever they like; every applied change lands in the change log.
 */

export const BASE_FIELDS: readonly BaseField[] = ['mission', 'episodeSeconds', 'maxEntriesPerEpisode', 'baseFacts', 'rewardRules'];
export const MAX_BASE_PROPOSALS = 100;
export const MAX_BASE_LOG = 200;

export const BASE_FIELD_LABELS: Record<BaseField, string> = {
  mission: 'Mission',
  episodeSeconds: 'Round length',
  maxEntriesPerEpisode: 'Entries per round',
  baseFacts: 'Base facts',
  rewardRules: 'Reward rules',
};

export function isBaseField(field: string): field is BaseField {
  return (BASE_FIELDS as readonly string[]).includes(field);
}

/**
 * The base is locked (default true) once there is one to protect: a mission or base facts. Reward rules alone do not
 * lock it — runs without a mission keep the §14.1 behaviour (the reward audit revises their rules itself).
 */
export function isBaseLocked(cfg: LiveConfig): boolean {
  if (cfg.baseLocked === false) return false;
  return !!cfg.mission?.trim() || !!cfg.baseFacts?.length;
}

function newId(): string {
  return `bp_${Date.now().toString(36)}${randomBytes(4).toString('hex')}`;
}

function clip(text: string, max: number): string {
  const t = String(text ?? '').replace(/\s+/g, ' ').trim();
  return t.length <= max ? t : `${t.slice(0, max - 1).trimEnd()}…`;
}

function stable(value: unknown): string {
  try {
    return JSON.stringify(value) ?? 'null';
  } catch {
    return String(value);
  }
}

/** Short text of a base value, for summaries and the log. */
export function describeBaseValue(field: BaseField, value: unknown): string {
  if (value === null || value === undefined || value === '') return '(none)';
  if (field === 'rewardRules' && Array.isArray(value)) {
    return (value as RewardRule[]).map((r) => `${r.sign === '-' ? '−' : '+'} ${r.description}`).join('; ') || '(none)';
  }
  if (field === 'baseFacts' && Array.isArray(value)) return (value as BaseFact[]).map((f) => f.text).join(' · ') || '(none)';
  if (field === 'episodeSeconds') return `${value} s`;
  if (typeof value === 'string') return clip(value, 160);
  return clip(stable(value), 160);
}

/** The value a base field currently has. */
export function baseValue(cfg: LiveConfig, field: BaseField): unknown {
  switch (field) {
    case 'mission':
      return cfg.mission ?? null;
    case 'episodeSeconds':
      return cfg.episodeSeconds ?? null;
    case 'maxEntriesPerEpisode':
      return cfg.maxEntriesPerEpisode ?? null;
    case 'baseFacts':
      return cfg.baseFacts ?? [];
    case 'rewardRules':
      return cfg.rewardRules;
  }
}

/** Base fields that differ between two configs (for logging the user's own edits). */
export function changedBaseFields(before: LiveConfig, after: LiveConfig): BaseField[] {
  return BASE_FIELDS.filter((f) => stable(baseValue(before, f)) !== stable(baseValue(after, f)));
}

/** Appends applied changes to the run's change log (capped). */
export function logBaseChanges(run: ReinforceRun, changes: readonly Omit<BaseChange, 'at'>[], now: number): void {
  if (!run.live || !changes.length) return;
  const log = (run.live.baseLog ??= []);
  for (const c of changes) log.push({ at: now, field: c.field, by: c.by, summary: clip(c.summary, 400) });
  if (log.length > MAX_BASE_LOG) log.splice(0, log.length - MAX_BASE_LOG);
}

/** One log line per changed base field between two configs ("Round length: 300 s → 900 s"). */
export function baseChangesBetween(before: LiveConfig, after: LiveConfig, by: string): Omit<BaseChange, 'at'>[] {
  return changedBaseFields(before, after).map((field) => ({
    field,
    by,
    summary: `${BASE_FIELD_LABELS[field]}: ${describeBaseValue(field, baseValue(before, field))} → ${describeBaseValue(field, baseValue(after, field))}`,
  }));
}

export interface ProposeInput {
  by: string;
  field: BaseField;
  /** the new value (null = a suggestion in words only) */
  proposed: unknown;
  summary: string;
  reason: string;
}

/**
 * Records a proposal (pending) unless an identical one is already pending, or the value is already in force.
 * Returns the proposal (new or the existing identical one), or null when nothing would change.
 */
export function proposeBaseChange(run: ReinforceRun, input: ProposeInput, now: number): BaseProposal | null {
  const cfg = run.config.live;
  if (!cfg || !run.live) return null;
  if (input.proposed !== null && input.proposed !== undefined && stable(baseValue(cfg, input.field)) === stable(input.proposed)) return null;
  const list = (run.live.baseProposals ??= []);
  const matches = (p: BaseProposal) =>
    p.field === input.field && stable(p.proposed) === stable(input.proposed ?? null) && (input.proposed !== null || p.summary === clip(input.summary, 300));
  const same = list.find((p) => p.status === 'pending' && matches(p));
  if (same) return same;
  // the user already said no to exactly this — it is not proposed again
  if (list.some((p) => p.status === 'rejected' && matches(p))) return null;
  const proposal: BaseProposal = {
    id: newId(),
    at: now,
    by: clip(input.by, 80),
    field: input.field,
    summary: clip(input.summary, 300),
    reason: clip(input.reason, 1500),
    proposed: input.proposed ?? null,
    status: 'pending',
    decidedAt: null,
  };
  list.push(proposal);
  if (list.length > MAX_BASE_PROPOSALS) {
    // drop the oldest DECIDED proposals first, pending ones only when nothing else is left
    while (list.length > MAX_BASE_PROPOSALS) {
      const i = list.findIndex((p) => p.status !== 'pending');
      list.splice(i >= 0 ? i : 0, 1);
    }
  }
  return proposal;
}

export class BaseProposalError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

/** A proposed value that fits the field (null when it does not — a suggestion in words cannot be applied). */
function applicableValue(field: BaseField, value: unknown): unknown {
  switch (field) {
    case 'mission':
      return typeof value === 'string' && value.trim() ? value.trim().slice(0, 4000) : null;
    case 'episodeSeconds':
      return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : null;
    case 'maxEntriesPerEpisode':
      return typeof value === 'number' && Number.isInteger(value) && value >= 1 ? value : null;
    case 'baseFacts':
    case 'rewardRules':
      return Array.isArray(value) && value.length ? value : null;
  }
}

/**
 * Approves (applies the value, logs it) or rejects a pending proposal. Throws BaseProposalError (404 unknown, 409
 * already decided, 400 a suggestion in words that cannot be applied — reject it and edit the base yourself).
 */
export function decideBaseProposal(run: ReinforceRun, proposalId: string, decision: 'approve' | 'reject', now: number): BaseProposal {
  const proposal = run.live?.baseProposals?.find((p) => p.id === proposalId);
  if (!proposal || !run.config.live) throw new BaseProposalError('Proposal not found.', 404);
  if (proposal.status !== 'pending') throw new BaseProposalError(`This proposal was already ${proposal.status}.`, 409);
  if (decision === 'reject') {
    proposal.status = 'rejected';
    proposal.decidedAt = now;
    return proposal;
  }
  const value = applicableValue(proposal.field, proposal.proposed);
  if (value === null) throw new BaseProposalError('This proposal is a suggestion in words — edit the base in SETTINGS yourself, then reject or keep it as a note.', 400);
  const before = run.config.live;
  const after: LiveConfig = { ...before, [proposal.field]: value } as LiveConfig;
  run.config = { ...run.config, live: after };
  proposal.status = 'approved';
  proposal.decidedAt = now;
  logBaseChanges(run, baseChangesBetween(before, after, `approved proposal from ${proposal.by}`), now);
  return proposal;
}

// ───────────────────────────── the data check (§19.3) ─────────────────────────────

/** The value at a dotted path of an observation (arrays by index: "rounds.0.outcome"). */
export function valueAtPath(value: unknown, dotted: string): unknown {
  let cur: unknown = value;
  for (const part of dotted.split('.')) {
    if (cur === null || cur === undefined) return undefined;
    if (Array.isArray(cur)) {
      const i = Number(part);
      cur = Number.isInteger(i) ? cur[i] : undefined;
    } else if (typeof cur === 'object') {
      cur = (cur as Record<string, unknown>)[part];
    } else {
      return undefined;
    }
  }
  return cur;
}

/**
 * Numeric leaf paths of an observation whose value equals `target` (or target × 1000 — milliseconds), shallow paths
 * first. Used to confirm a round length in the data ("config.roundSec = 300").
 */
export function pathsWithValue(value: unknown, target: number, limit = 5): { path: string; value: number }[] {
  const out: { path: string; value: number }[] = [];
  const walk = (v: unknown, p: string, depth: number): void => {
    if (out.length >= limit || depth > 6) return;
    if (typeof v === 'number') {
      if (v === target || v === target * 1000) out.push({ path: p, value: v });
      return;
    }
    if (Array.isArray(v)) return; // arrays hold series and books, not settings
    if (v && typeof v === 'object') for (const [k, child] of Object.entries(v as Record<string, unknown>)) walk(child, p ? `${p}.${k}` : k, depth + 1);
  };
  walk(value, '', 0);
  return out.sort((a, b) => a.path.split('.').length - b.path.split('.').length);
}

/**
 * Base facts whose evidence field no longer shows the value they were set with, on a live observation. Only
 * primitive values are compared; a path that is missing in this observation is not a contradiction.
 */
export function contradictedFacts(facts: readonly BaseFact[], observation: unknown): { fact: BaseFact; now: number | string | boolean }[] {
  const out: { fact: BaseFact; now: number | string | boolean }[] = [];
  for (const fact of facts) {
    if (!fact.evidencePath || fact.evidenceValue === null || fact.evidenceValue === undefined) continue;
    const now = valueAtPath(observation, fact.evidencePath);
    if (now === undefined || now === null || typeof now === 'object') continue;
    if (now !== fact.evidenceValue) out.push({ fact, now: now as number | string | boolean });
  }
  return out;
}

// ───────────────────────────── stored / REST values (normalization) ─────────────────────────────

export const MAX_BASE_FACTS = 20;
export const BASE_FACT_TEXT_MAX = 300;
export const BASE_FACT_SOURCE_MAX = 200;
const BASE_FACT_PATH_MAX = 200;

function plainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function factId(raw: unknown): string {
  return typeof raw === 'string' ? raw.trim().replace(/[^A-Za-z0-9_-]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 60) : '';
}

/**
 * Base facts from REST input or a stored run: null / undefined / not a list → null (none yet); otherwise the usable
 * entries (text required, ≤ 300 characters; source ≤ 200, default "you"; unique slug ids, generated "fact_<n>" when
 * missing), at most 20. Invalid entries are dropped. Idempotent.
 */
export function sanitizeBaseFacts(raw: unknown): BaseFact[] | null {
  if (!Array.isArray(raw)) return null;
  const used = new Set<string>();
  const out: BaseFact[] = [];
  for (const item of raw) {
    if (out.length >= MAX_BASE_FACTS) break;
    if (!plainObject(item) || typeof item.text !== 'string') continue;
    const text = clip(item.text, BASE_FACT_TEXT_MAX);
    if (!text) continue;
    const wanted = factId(item.id) || `fact_${out.length + 1}`;
    let id = wanted;
    for (let n = 2; used.has(id); n++) id = `${wanted}_${n}`;
    used.add(id);
    const source = typeof item.source === 'string' && item.source.trim() ? clip(item.source, BASE_FACT_SOURCE_MAX) : 'you';
    const path = typeof item.evidencePath === 'string' ? item.evidencePath.trim().slice(0, BASE_FACT_PATH_MAX) : '';
    const ev = item.evidenceValue;
    const evidenceValue =
      (typeof ev === 'number' && Number.isFinite(ev)) || typeof ev === 'boolean' ? ev : typeof ev === 'string' ? ev.slice(0, BASE_FACT_TEXT_MAX) : null;
    out.push({ id, text, source, verified: item.verified === true, evidencePath: path || null, evidenceValue });
  }
  return out;
}

/** Stored proposals (entries without id / a known field / status are dropped; newest last, at most 100); undefined when absent. */
export function sanitizeBaseProposals(raw: unknown): BaseProposal[] | undefined {
  if (!Array.isArray(raw)) return undefined;
  const out: BaseProposal[] = [];
  for (const p of raw) {
    if (!plainObject(p) || typeof p.id !== 'string' || !p.id.trim() || typeof p.field !== 'string' || !isBaseField(p.field)) continue;
    if (p.status !== 'pending' && p.status !== 'approved' && p.status !== 'rejected') continue;
    const at = typeof p.at === 'number' && Number.isFinite(p.at) ? p.at : 0;
    const decidedAt = p.status !== 'pending' && typeof p.decidedAt === 'number' && Number.isFinite(p.decidedAt) ? p.decidedAt : null;
    out.push({
      id: p.id.trim().slice(0, 64),
      at,
      by: clip(typeof p.by === 'string' ? p.by : '', 80) || 'run',
      field: p.field,
      summary: clip(typeof p.summary === 'string' ? p.summary : '', 300),
      reason: clip(typeof p.reason === 'string' ? p.reason : '', 1500),
      proposed: p.proposed === undefined ? null : p.proposed,
      status: p.status,
      decidedAt,
    });
  }
  return out.slice(-MAX_BASE_PROPOSALS);
}

/** Stored change log (entries without a known field are dropped; newest last, at most 200); undefined when absent. */
export function sanitizeBaseLog(raw: unknown): BaseChange[] | undefined {
  if (!Array.isArray(raw)) return undefined;
  const out: BaseChange[] = [];
  for (const c of raw) {
    if (!plainObject(c) || typeof c.field !== 'string' || !isBaseField(c.field)) continue;
    out.push({
      at: typeof c.at === 'number' && Number.isFinite(c.at) ? c.at : 0,
      field: c.field,
      by: clip(typeof c.by === 'string' ? c.by : '', 120) || 'unknown',
      summary: clip(typeof c.summary === 'string' ? c.summary : '', 400),
    });
  }
  return out.slice(-MAX_BASE_LOG);
}

/** The run-thread event of a decided proposal (approved reward rules → rules_changed, other approvals → config_changed). */
export function baseDecisionEvent(
  proposal: Pick<BaseProposal, 'by' | 'field' | 'summary'>,
  decision: 'approve' | 'reject',
): { event: 'rules_changed' | 'config_changed' | 'phase'; text: string } {
  if (decision === 'reject') return { event: 'phase', text: `Rejected base change from ${proposal.by}: ${proposal.summary}` };
  return {
    event: proposal.field === 'rewardRules' ? 'rules_changed' : 'config_changed',
    text: `Approved base change from ${proposal.by}: ${proposal.summary}`,
  };
}
