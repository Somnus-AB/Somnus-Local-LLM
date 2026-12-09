/**
 * Pure helpers for self-derived reward rules, the reward-alignment audit and rebuild events (SPEC-PHASE3.md §14):
 * the "no rules yet" hint, DERIVED tags and definitions, the derivation explanation line, audit verdict chips and the
 * render models of the `rules_derived` / `rules_changed` / `rebuilt` thread events. No React / DOM / store
 * dependencies.
 */
import type { LiveConfig, LiveRunState, ReinforceConfig, RewardRule } from '../../../../shared/reinforce';
import type { RunThreadEvent } from '../../../../shared/reinforceThread';
import { shortModelName } from '../../../lib/format';

/** Shown wherever a rule list is empty: rules are optional, the run works them out itself (§14.1). */
export const RULES_DERIVED_HINT =
  "No rules yet — they'll be worked out from your objective and the project when the run starts (you can add your own).";

/** Chat message DERIVE AGAIN sends (the operator / coordinator re-runs the derivation). */
export const DERIVE_AGAIN_MESSAGE = 'Work out the reward rules again from the objective and the project.';

/** Shown next to an audit that revised the rules and re-scored every version. */
export const REBASELINED_TEXT = 'rules revised — versions re-baselined';

// ───────────────────────────── rules ─────────────────────────────

export function isDerivedRule(rule: Pick<RewardRule, 'source'> | null | undefined): boolean {
  return rule?.source === 'derived';
}

/** A rule's "how it is measured" text (single line, trimmed), null when it has none. */
export function ruleDefinition(rule: Pick<RewardRule, 'definition'> | null | undefined): string | null {
  const d = rule?.definition;
  if (typeof d !== 'string') return null;
  const t = d.replace(/\s+/g, ' ').trim();
  return t || null;
}

function normText(text: string | null | undefined): string {
  return (text ?? '').replace(/\s+/g, ' ').trim();
}

/**
 * Derived rules whose text the user changed (description, sign or definition) become the user's own on save
 * (`source: 'user'`). Weight-only changes keep the DERIVED tag; other rules are returned as they are.
 */
export function markEditedRules(before: readonly RewardRule[], after: readonly RewardRule[]): RewardRule[] {
  const byId = new Map(before.map((r) => [r.id, r] as const));
  return after.map((rule) => {
    if (!isDerivedRule(rule)) return rule;
    const prev = byId.get(rule.id);
    const same =
      !!prev &&
      prev.sign === rule.sign &&
      normText(prev.description) === normText(rule.description) &&
      (ruleDefinition(prev) ?? '') === (ruleDefinition(rule) ?? '');
    return same ? rule : { ...rule, source: 'user' };
  });
}

/** The hint a LIVE draft shows when it has no rules (null for goal runs and runs with rules). */
export function draftRulesHint(config: Pick<ReinforceConfig, 'kind' | 'live'> | null | undefined): string | null {
  if (!config || config.kind !== 'live' || !config.live) return null;
  const rules = (config.live as Partial<LiveConfig>).rewardRules;
  return Array.isArray(rules) && rules.length > 0 ? null : RULES_DERIVED_HINT;
}

// ───────────────────────────── derivation explanation ─────────────────────────────

export interface DerivedRulesView {
  /** "Worked out from your objective + README.md, /api/trades · qwen3.6 · 14:02" */
  line: string;
  /** The judge's "I'll measure progress like this: …" paragraph ('' when none) */
  explanation: string;
  sources: string[];
  model: string | null;
  at: number;
}

/** Sources listed on the explanation line before "+N more". */
export const MAX_SHOWN_SOURCES = 3;

function clock(at: number, now: number): string {
  const d = new Date(at);
  const time = d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  if (d.toDateString() === new Date(now).toDateString()) return time;
  return `${d.toLocaleDateString([], { month: 'short', day: 'numeric' })} ${time}`;
}

/** Render model of `run.live.derivedRules`; null when the user wrote the rules (or the field is malformed). */
export function derivedRulesView(derived: LiveRunState['derivedRules'], now: number = Date.now()): DerivedRulesView | null {
  if (!derived || typeof derived !== 'object' || typeof derived.at !== 'number' || !Number.isFinite(derived.at)) return null;
  const sources = Array.isArray(derived.sources)
    ? derived.sources.filter((s): s is string => typeof s === 'string' && s.trim() !== '').map((s) => s.trim())
    : [];
  const shown = sources.slice(0, MAX_SHOWN_SOURCES);
  const more = sources.length - shown.length;
  const sourceText = shown.length > 0 ? `${shown.join(', ')}${more > 0 ? ` +${more} more` : ''}` : 'the project';
  const model = typeof derived.model === 'string' && derived.model.trim() ? shortModelName(derived.model.trim()) : null;
  const line = [`Worked out from your objective + ${sourceText}`, model, clock(derived.at, now)].filter(Boolean).join(' · ');
  return {
    line,
    explanation: typeof derived.explanation === 'string' ? derived.explanation.trim() : '',
    sources,
    model,
    at: derived.at,
  };
}

// ───────────────────────────── reward audit ─────────────────────────────

export type AuditVerdict = NonNullable<LiveRunState['rewardAudit']>['verdict'];
export type AuditTone = 'success' | 'danger' | 'default';

export interface RewardAuditView {
  verdict: 'ALIGNED' | 'DEGENERATE' | 'UNKNOWN';
  tone: AuditTone;
  note: string;
  rebaselined: boolean;
  at: number;
  /** One-line tooltip / aria text */
  title: string;
}

const AUDIT_TONES: Record<AuditVerdict, AuditTone> = { aligned: 'success', degenerate: 'danger', unknown: 'default' };

export function auditTone(verdict: AuditVerdict | string | null | undefined): AuditTone {
  return (verdict && AUDIT_TONES[verdict as AuditVerdict]) || 'default';
}

/** Render model of `run.live.rewardAudit`; null when no audit ran yet. */
export function rewardAuditView(audit: LiveRunState['rewardAudit'], now: number = Date.now()): RewardAuditView | null {
  if (!audit || typeof audit !== 'object' || typeof audit.verdict !== 'string') return null;
  const verdict = (audit.verdict in AUDIT_TONES ? audit.verdict : 'unknown') as AuditVerdict;
  const note = typeof audit.note === 'string' ? audit.note.trim() : '';
  const rebaselined = audit.rebaselined === true;
  const at = typeof audit.at === 'number' && Number.isFinite(audit.at) ? audit.at : 0;
  const upper = verdict.toUpperCase() as RewardAuditView['verdict'];
  const title = [`Reward audit: ${upper.toLowerCase()}`, note || null, rebaselined ? REBASELINED_TEXT : null, at ? clock(at, now) : null]
    .filter(Boolean)
    .join(' · ');
  return { verdict: upper, tone: AUDIT_TONES[verdict], note, rebaselined, at, title };
}

// ───────────────────────────── thread events ─────────────────────────────

export type RulesEvent = Extract<RunThreadEvent, 'rules_derived' | 'rules_changed'>;

export function isRulesEvent(event: RunThreadEvent | null | undefined): event is RulesEvent {
  return event === 'rules_derived' || event === 'rules_changed';
}

export function isRebuiltEvent(event: RunThreadEvent | null | undefined): event is 'rebuilt' {
  return event === 'rebuilt';
}

export interface RebuiltEventView {
  /** e.g. "btc-5m-paper-desk" when the engine's text names the process */
  process: string | null;
  /** number of changed files when the text says so */
  fileCount: number | null;
  /** file names the text lists (a trailing "…" is dropped and reported as `truncated`) */
  files: string[];
  truncated: boolean;
  /** the text as recorded ('' when empty) */
  text: string;
  /** "3 changed files: server.mjs, params.json" (falls back to the text) */
  summary: string;
}

/**
 * Parses the engine's rebuild text ("Rebuilt and restarted btc-5m-paper-desk to load 3 changed files (server.mjs, …)")
 * into a process name, file count and file names; unknown wordings keep the text as the summary.
 */
export function rebuiltEventView(text: string): RebuiltEventView {
  const body = (text ?? '').replace(/\s+/g, ' ').trim();
  let process: string | null = null;
  let fileCount: number | null = null;
  let files: string[] = [];
  let truncated = false;

  // "Rebuilt and restarted <name> to load …" — match the word closest to the name first.
  const named =
    /\brestarted\s+(.+?)\s+to\s+(?:load|pick up)\b/i.exec(body) ?? /\brebuilt\s+(.+?)\s+to\s+(?:load|pick up)\b/i.exec(body);
  if (named?.[1]) process = named[1].trim();
  const counted = /(\d+)\s+changed\s+files?(?:\s*\(([^)]*)\))?/i.exec(body);
  if (counted) {
    fileCount = Number(counted[1]);
    if (counted[2]) {
      for (const raw of counted[2].split(',')) {
        const name = raw.trim();
        if (!name) continue;
        if (name === '…' || name === '...' || /^(?:and\s+)?\d+\s+more$/i.test(name) || /^\+\d+/.test(name)) truncated = true;
        else files.push(name.replace(/[…]+$/g, '').trim());
      }
      files = files.filter(Boolean);
      if (/(?:…|\.\.\.)\s*$/.test(counted[2].trim())) truncated = true;
    }
  }
  const summary =
    fileCount !== null
      ? `${fileCount} changed ${fileCount === 1 ? 'file' : 'files'}${files.length > 0 ? `: ${files.join(', ')}${truncated ? ', …' : ''}` : ''}`
      : body;
  return { process, fileCount, files, truncated, text: body, summary };
}
