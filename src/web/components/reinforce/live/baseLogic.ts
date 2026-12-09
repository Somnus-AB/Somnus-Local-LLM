/**
 * Pure helpers for the BASE of a LIVE run (SPEC-PHASE3.md §19): the mission, the round length, the entries per round,
 * the base facts and the reward rules. Editing base facts in the forms, the dashboard's Base card (limits line,
 * proposed changes with their proposed values, change log). No React, DOM or store dependencies.
 */
import type { BaseChange, BaseFact, BaseField, BaseProposal, LiveConfig, LiveRunState, RewardRule } from '../../../../shared/reinforce';

const MINUS = '−';

/** Mirrors the server (reinforce/live/base.ts). */
export const BASE_LIMITS = {
  maxFacts: 20,
  factChars: 300,
  sourceChars: 200,
} as const;

export const BASE_FIELD_LABELS: Record<BaseField, string> = {
  mission: 'Mission',
  episodeSeconds: 'Round length',
  maxEntriesPerEpisode: 'Entries per round',
  baseFacts: 'Base facts',
  rewardRules: 'Reward rules',
};

/** Label of the lock switch (SETTINGS and the wizard). */
export const BASE_LOCK_LABEL = 'Locked — only you change the base; the run proposes changes instead';
/** Tooltip of a disabled APPROVE: the proposal has no value to apply. */
export const APPROVE_WORDS_HINT = 'A suggestion in words — edit the base in SETTINGS';
/** Source of facts the user wrote or edited. */
export const USER_FACT_SOURCE = 'you';

/** The base is locked unless the user switched it off (default on). */
export function baseLockOn(cfg: Pick<LiveConfig, 'baseLocked'> | null | undefined): boolean {
  return cfg?.baseLocked !== false;
}

// ───────────────────────────── editing base facts ─────────────────────────────

/** A new empty fact written by the user: `fact_<n>` with the first free n. */
export function newBaseFact(facts: readonly BaseFact[]): BaseFact {
  const ids = new Set(facts.map((f) => f.id));
  let n = facts.length + 1;
  while (ids.has(`fact_${n}`)) n++;
  return { id: `fact_${n}`, text: '', source: USER_FACT_SOURCE, verified: false };
}

export function addBaseFact(facts: readonly BaseFact[]): BaseFact[] {
  if (facts.length >= BASE_LIMITS.maxFacts) return [...facts];
  return [...facts, newBaseFact(facts)];
}

/**
 * The user edited a fact's text: it becomes theirs (source "you"), and — since the wording no longer is what the run
 * confirmed — unconfirmed without its evidence field.
 */
export function editBaseFactText(facts: readonly BaseFact[], id: string, text: string): BaseFact[] {
  return facts.map((f) =>
    f.id !== id || f.text === text ? f : { ...f, text, source: USER_FACT_SOURCE, verified: false, evidencePath: null, evidenceValue: null },
  );
}

export function removeBaseFact(facts: readonly BaseFact[], id: string): BaseFact[] {
  return facts.filter((f) => f.id !== id);
}

function oneLine(text: string, max: number): string {
  const t = text.replace(/\s+/g, ' ').trim();
  return t.length <= max ? t : `${t.slice(0, max - 1).trimEnd()}…`;
}

/**
 * Facts as they are saved: text collapsed to one line (≤ 300 characters), empty rows dropped, unique ids, at most 20.
 * null when none are left (no facts). Idempotent.
 */
export function sanitizeBaseFacts(facts: readonly BaseFact[] | null | undefined): BaseFact[] | null {
  if (!Array.isArray(facts)) return null;
  const used = new Set<string>();
  const out: BaseFact[] = [];
  for (const f of facts) {
    if (out.length >= BASE_LIMITS.maxFacts) break;
    if (!f || typeof f.text !== 'string') continue;
    const text = oneLine(f.text, BASE_LIMITS.factChars);
    if (!text) continue;
    const wanted = (typeof f.id === 'string' ? f.id.trim().replace(/[^A-Za-z0-9_-]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 60) : '') || `fact_${out.length + 1}`;
    let id = wanted;
    for (let n = 2; used.has(id); n++) id = `${wanted}_${n}`;
    used.add(id);
    const source = typeof f.source === 'string' && f.source.trim() ? oneLine(f.source, BASE_LIMITS.sourceChars) : USER_FACT_SOURCE;
    out.push({
      id,
      text,
      source,
      verified: f.verified === true,
      evidencePath: typeof f.evidencePath === 'string' && f.evidencePath.trim() ? f.evidencePath.trim() : null,
      evidenceValue: f.evidenceValue ?? null,
    });
  }
  return out.length ? out : null;
}

export interface FactMark {
  symbol: '✓' | '?';
  label: 'confirmed' | 'unconfirmed';
  title: string;
}

/** ✓ confirmed (found in the docs or the data) / ? unconfirmed (the model's reading, or written by you). */
export function factMark(fact: Pick<BaseFact, 'verified' | 'evidencePath' | 'evidenceValue'>): FactMark {
  if (fact.verified) {
    const evidence = fact.evidencePath ? ` (${fact.evidencePath} = ${JSON.stringify(fact.evidenceValue ?? null)})` : '';
    return { symbol: '✓', label: 'confirmed', title: `Confirmed in the docs or the data${evidence}` };
  }
  return { symbol: '?', label: 'unconfirmed', title: 'Not confirmed in the docs or the data' };
}

// ───────────────────────────── dashboard ─────────────────────────────

/** "300 s (5 min)", "90 s", "3600 s (1 h)". */
export function formatRoundLength(seconds: number): string {
  if (!Number.isFinite(seconds)) return '—';
  const s = Math.round(seconds * 100) / 100;
  if (s >= 3600 && s % 3600 === 0) return `${s} s (${s / 3600} h)`;
  if (s >= 60 && s % 60 === 0) return `${s} s (${s / 60} min)`;
  return `${s} s`;
}

/** "Round 300 s (5 min) · at most 1 entry per round" — null when neither limit is set. */
export function baseLimitsLine(cfg: Pick<LiveConfig, 'episodeSeconds' | 'maxEntriesPerEpisode'>): string | null {
  const parts: string[] = [];
  if (typeof cfg.episodeSeconds === 'number' && cfg.episodeSeconds > 0) parts.push(`Round ${formatRoundLength(cfg.episodeSeconds)}`);
  const max = cfg.maxEntriesPerEpisode;
  if (typeof max === 'number' && max >= 1) parts.push(`at most ${max} ${max === 1 ? 'entry' : 'entries'} per round`);
  return parts.length ? parts.join(' · ') : null;
}

export interface ProposedLine {
  /** reward rules: + / − ; otherwise null */
  sign: '+' | typeof MINUS | null;
  text: string;
}

export interface ProposedValueView {
  /** a suggestion in words: nothing that APPROVE could apply */
  words: boolean;
  lines: ProposedLine[];
}

function weightText(weight: unknown): string {
  return typeof weight === 'number' && Number.isFinite(weight) && weight !== 1 ? ` ×${Math.round(weight * 100) / 100}` : '';
}

/** The proposed value, readable: rules as "+ / − description" lines, facts as text lines, numbers plainly. */
export function proposedValueView(field: BaseField, proposed: unknown): ProposedValueView {
  if (proposed === null || proposed === undefined || proposed === '') return { words: true, lines: [] };
  if (field === 'rewardRules' && Array.isArray(proposed)) {
    const lines = (proposed as Partial<RewardRule>[])
      .filter((r) => r && typeof r.description === 'string')
      .map((r) => ({ sign: r.sign === '-' ? MINUS : '+', text: `${r.description}${weightText(r.weight)}` }) as ProposedLine);
    return { words: lines.length === 0, lines };
  }
  if (field === 'baseFacts' && Array.isArray(proposed)) {
    const lines = (proposed as Partial<BaseFact>[])
      .filter((f) => f && typeof f.text === 'string' && f.text.trim())
      .map((f) => ({ sign: null, text: (f.text as string).trim() }));
    return { words: lines.length === 0, lines };
  }
  if (typeof proposed === 'number') {
    if (field === 'episodeSeconds') return { words: false, lines: [{ sign: null, text: formatRoundLength(proposed) }] };
    if (field === 'maxEntriesPerEpisode') return { words: false, lines: [{ sign: null, text: `${proposed} per round` }] };
    return { words: false, lines: [{ sign: null, text: String(proposed) }] };
  }
  if (typeof proposed === 'string') return { words: false, lines: [{ sign: null, text: proposed.trim() }] };
  let text: string;
  try {
    text = JSON.stringify(proposed);
  } catch {
    text = String(proposed);
  }
  return { words: false, lines: [{ sign: null, text: oneLine(text, 600) }] };
}

/** APPROVE can apply the proposal (it carries a value). */
export function canApproveProposal(p: Pick<BaseProposal, 'proposed' | 'field'>): boolean {
  return !proposedValueView(p.field, p.proposed).words;
}

/** Pending proposals, newest first. */
export function pendingBaseProposals(live: Pick<LiveRunState, 'baseProposals'> | null | undefined): BaseProposal[] {
  return (live?.baseProposals ?? []).filter((p) => p.status === 'pending').sort((a, b) => b.at - a.at);
}

/** Approved and rejected proposals, most recently decided first. */
export function decidedBaseProposals(live: Pick<LiveRunState, 'baseProposals'> | null | undefined): BaseProposal[] {
  return (live?.baseProposals ?? []).filter((p) => p.status !== 'pending').sort((a, b) => (b.decidedAt ?? b.at) - (a.decidedAt ?? a.at));
}

/** Applied base changes, newest first. */
export function baseChangeLog(live: Pick<LiveRunState, 'baseLog'> | null | undefined): BaseChange[] {
  return [...(live?.baseLog ?? [])].sort((a, b) => b.at - a.at);
}

/** The dashboard shows the Base card when the run has any part of a base (or a history of one). */
export function hasBaseContent(cfg: LiveConfig | null | undefined, live: Pick<LiveRunState, 'baseProposals' | 'baseLog'> | null | undefined): boolean {
  if (!cfg) return false;
  return (
    !!cfg.mission?.trim() ||
    baseLimitsLine(cfg) !== null ||
    (cfg.baseFacts?.length ?? 0) > 0 ||
    (live?.baseProposals?.length ?? 0) > 0 ||
    (live?.baseLog?.length ?? 0) > 0
  );
}
