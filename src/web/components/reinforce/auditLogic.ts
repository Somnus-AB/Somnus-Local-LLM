/**
 * Pure helpers for showing the engine's audit of a GOAL builder's work (SPEC-PHASE3.md §20): finding labels and
 * order, the penalty, the compact row marker and the run's requirements with their latest status. No React / DOM.
 */
import type { ReinforceIteration, ReinforceRun } from '../../../shared/protocol';
import type { AuditFinding, AuditKind, AuditSeverity, IterationAudit, RequirementState, RequirementStatus } from '../../../shared/reinforce';

export const AUDIT_KIND_LABELS: Record<AuditKind, string> = {
  syntax: 'Does not parse',
  stub: 'Placeholder code',
  test_removed: 'Tests removed',
  test_skipped: 'Tests skipped',
  test_weakened: 'Tests weakened',
  test_trivial: 'Test cannot fail',
  test_orphan: "Test doesn't use the code",
  check_weakened: 'Check made to pass',
  claim: 'Report contradicted',
  review: 'Reviewer found',
  requirement: 'Requirement missing',
};

export const SEVERITY_LABELS: Record<AuditSeverity, string> = { block: 'Block', warn: 'Warn', info: 'Info' };

const SEVERITY_RANK: Record<AuditSeverity, number> = { block: 0, warn: 1, info: 2 };

export function auditKindLabel(kind: AuditKind): string {
  return AUDIT_KIND_LABELS[kind] ?? kind;
}

export function severityLabel(severity: AuditSeverity): string {
  return SEVERITY_LABELS[severity] ?? severity;
}

/** block → warn → info; same severity keeps the audit's order. */
export function sortFindings(findings: readonly AuditFinding[]): AuditFinding[] {
  return findings
    .map((f, i) => ({ f, i }))
    .sort((a, b) => (SEVERITY_RANK[a.f.severity] ?? 3) - (SEVERITY_RANK[b.f.severity] ?? 3) || a.i - b.i)
    .map((x) => x.f);
}

/** "src/app.py:12", "src/app.py" or '' */
export function findingLocation(f: Pick<AuditFinding, 'file' | 'line'>): string {
  if (!f.file) return '';
  return f.line ? `${f.file}:${f.line}` : f.file;
}

function roundPoints(n: number): string {
  const r = Math.round(n * 10) / 10;
  return Number.isInteger(r) ? String(r) : r.toFixed(1);
}

/** "−12 points", "−1 point", "no penalty" (true minus sign). */
export function formatPenalty(penalty: number | null | undefined): string {
  if (penalty === null || penalty === undefined || !Number.isFinite(penalty) || penalty <= 0) return 'no penalty';
  const text = roundPoints(penalty);
  return `−${text} ${text === '1' ? 'point' : 'points'}`;
}

export interface AuditMarker {
  /** "blocked", "audit −12", "audit ok" */
  label: string;
  tone: 'danger' | 'warning' | 'ok';
  title: string;
}

/** Compact marker for an iteration row (null when the iteration was not audited). */
export function auditMarker(audit: IterationAudit | null | undefined): AuditMarker | null {
  if (!audit) return null;
  const count = audit.findings.filter((f) => f.severity !== 'info').length;
  const problems = `${count} problem${count === 1 ? '' : 's'} found`;
  if (audit.blocking) {
    const first = sortFindings(audit.findings).find((f) => f.severity === 'block');
    return { label: 'blocked', tone: 'danger', title: `Blocked by the audit (${formatPenalty(audit.penalty)})${first ? ` — ${first.message}` : ''}` };
  }
  if (audit.penalty > 0) return { label: `audit −${roundPoints(audit.penalty)}`, tone: 'warning', title: `Audit: ${problems}, ${formatPenalty(audit.penalty)}` };
  return { label: 'audit ok', tone: 'ok', title: count ? `Audit: ${problems}, no penalty` : 'Audit: no problems found' };
}

export function reviewerVerdictLabel(verdict: 'correct' | 'issues' | 'broken' | null): string {
  switch (verdict) {
    case 'correct':
      return 'Looks correct';
    case 'issues':
      return 'Has issues';
    case 'broken':
      return 'Broken';
    default:
      return 'No verdict';
  }
}

/** "3 unverifiable remarks dropped" / '' */
export function droppedRemarksText(dropped: number | null | undefined): string {
  if (!dropped || dropped <= 0) return '';
  return `${dropped} unverifiable remark${dropped === 1 ? '' : 's'} dropped`;
}

/** "Scored 95 by the checks, 83 after the audit" — '' when there was no penalty or no score. */
export function auditScoreLine(audit: IterationAudit, total: number | null | undefined): string {
  if (audit.scoreBefore === null || audit.penalty <= 0 || total === null || total === undefined) return '';
  return `Checks scored ${roundPoints(audit.scoreBefore)} · ${roundPoints(total)} after the audit`;
}

// ───────────────────────────── requirements ─────────────────────────────

export const REQUIREMENT_GLYPHS: Record<RequirementState, string> = { met: '✓', partial: '~', unmet: '✗', unknown: '?' };
export const REQUIREMENT_STATE_LABELS: Record<RequirementState, string> = {
  met: 'Met',
  partial: 'Partly met',
  unmet: 'Not met',
  unknown: 'Not checked yet',
};

export interface RequirementsView {
  items: RequirementStatus[];
  /** iteration the statuses come from (null = not audited yet, all unknown) */
  fromIteration: number | null;
  counts: Record<RequirementState, number>;
}

function normText(text: string): string {
  return text.trim().toLowerCase().replace(/\s+/g, ' ');
}

/** The newest iteration with an audit that rated requirements (null = none). */
export function latestRequirementsAudit(run: ReinforceRun): ReinforceIteration | null {
  let latest: ReinforceIteration | null = null;
  for (const it of run.iterations ?? []) {
    if (!it.audit || !it.audit.requirements?.length) continue;
    if (!latest || it.index > latest.index) latest = it;
  }
  return latest;
}

/**
 * The run's requirements with the latest statuses (from the newest audited iteration), else the plain list with
 * unknown statuses. Null when the run has no requirements at all.
 */
export function runRequirementsView(run: ReinforceRun): RequirementsView | null {
  const latest = latestRequirementsAudit(run);
  const rated = latest?.audit?.requirements ?? [];
  const own = run.requirements?.items ?? [];
  let items: RequirementStatus[];
  let fromIteration: number | null = null;
  if (own.length) {
    items = own.map((item) => {
      const text = normText(item.text);
      const match = rated.find((r) => r.id === item.id && normText(r.text) === text) ?? rated.find((r) => normText(r.text) === text);
      if (match) fromIteration = latest!.index;
      return { id: item.id, text: item.text, status: match?.status ?? 'unknown', evidence: match?.evidence ?? null };
    });
  } else if (rated.length) {
    items = rated.map((r) => ({ ...r }));
    fromIteration = latest!.index;
  } else {
    return null;
  }
  const counts: Record<RequirementState, number> = { met: 0, partial: 0, unmet: 0, unknown: 0 };
  for (const r of items) counts[r.status] = (counts[r.status] ?? 0) + 1;
  return { items, fromIteration, counts };
}

/** "3 of 5 met · 1 not met" */
export function requirementsSummary(view: RequirementsView): string {
  const total = view.items.length;
  if (view.fromIteration === null) return `${total} to check`;
  const parts = [`${view.counts.met} of ${total} met`];
  if (view.counts.partial) parts.push(`${view.counts.partial} partly`);
  if (view.counts.unmet) parts.push(`${view.counts.unmet} not met`);
  return parts.join(' · ');
}
