import '../../styles/reinforce-audit.css';
import { memo, useMemo } from 'react';
import { clsx } from 'clsx';
import type { ReinforceRun } from '../../../shared/protocol';
import type { IterationAudit, RequirementStatus } from '../../../shared/reinforce';
import {
  REQUIREMENT_GLYPHS,
  REQUIREMENT_STATE_LABELS,
  auditKindLabel,
  auditMarker,
  auditScoreLine,
  droppedRemarksText,
  findingLocation,
  formatPenalty,
  requirementsSummary,
  reviewerVerdictLabel,
  runRequirementsView,
  severityLabel,
  sortFindings,
} from './auditLogic';

/** SPEC-PHASE3.md §20 — the engine's audit of a GOAL builder's work and the run's requirements. */

/** Compact marker on an iteration row: "BLOCKED", "AUDIT −12" or "AUDIT OK" (nothing when not audited). */
export function AuditMark({ audit }: { audit: IterationAudit | null | undefined }) {
  const marker = auditMarker(audit);
  if (!marker) return null;
  return (
    <span className={clsx('lc-rf-auditmark', `is-${marker.tone}`)} title={marker.title}>
      {marker.label}
    </span>
  );
}

/** ✓ / ~ / ✗ / ? list of requirements. */
export function RequirementList({ items }: { items: readonly RequirementStatus[] }) {
  return (
    <ul className="lc-rf-reqlist">
      {items.map((r) => (
        <li key={`${r.id}:${r.text}`} className={clsx('lc-rf-req', `is-${r.status}`)}>
          <span className="lc-rf-req-chip" title={REQUIREMENT_STATE_LABELS[r.status]} aria-label={REQUIREMENT_STATE_LABELS[r.status]}>
            {REQUIREMENT_GLYPHS[r.status]}
          </span>
          <span className="lc-rf-req-text">
            {r.text}
            {r.evidence && r.status !== 'unknown' && <span className="lc-rf-req-evidence">{r.evidence}</span>}
          </span>
        </li>
      ))}
    </ul>
  );
}

/** "Audit" section of an expanded iteration: penalty, BLOCKED badge, findings, requirements and the reviewer's pass. */
export const AuditSection = memo(function AuditSection({ audit, total }: { audit: IterationAudit; total: number | null }) {
  const findings = useMemo(() => sortFindings(audit.findings), [audit.findings]);
  const scoreLine = auditScoreLine(audit, total);
  const reviewer = audit.reviewer;
  const dropped = droppedRemarksText(reviewer?.dropped);
  const rated = audit.requirements.filter((r) => r.status !== 'unknown');
  const files = audit.files.length;

  return (
    <div className={clsx('lc-rf-block lc-rf-audit', audit.blocking && 'is-blocking')}>
      <div className="lc-rf-audit-head">
        <span className="lc-rf-block-label">Audit</span>
        <span className={clsx('lc-rf-audit-penalty', audit.penalty > 0 && 'is-penalty')}>{formatPenalty(audit.penalty)}</span>
        {audit.blocking && (
          <span className="lc-rf-audit-blocked" title="A proven problem: never kept as a new best, reverted to the best version">
            Blocked
          </span>
        )}
        {files > 0 && (
          <span className="lc-rf-mono-faint lc-rf-audit-files">
            {files} changed file{files === 1 ? '' : 's'} checked
          </span>
        )}
      </div>
      {scoreLine && <p className="lc-rf-mono-faint">{scoreLine}</p>}
      {findings.length === 0 ? (
        <p className="lc-rf-muted">No problems found.</p>
      ) : (
        <ul className="lc-rf-findings">
          {findings.map((f, i) => {
            const where = findingLocation(f);
            return (
              <li key={`${i}:${f.kind}:${where}`} className={clsx('lc-rf-finding', `is-${f.severity}`)}>
                <div className="lc-rf-finding-top">
                  <span className={clsx('lc-rf-sev', `is-${f.severity}`)}>{severityLabel(f.severity)}</span>
                  <span className="lc-rf-finding-kind">{auditKindLabel(f.kind)}</span>
                  {where && (
                    <span className="lc-rf-finding-loc" title={where}>
                      {where}
                    </span>
                  )}
                </div>
                <p className="lc-rf-finding-msg">{f.message}</p>
                {f.evidence && <code className="lc-rf-finding-evidence">{f.evidence}</code>}
              </li>
            );
          })}
        </ul>
      )}
      {rated.length > 0 && <RequirementList items={audit.requirements} />}
      {reviewer && (
        <div className="lc-rf-audit-reviewer">
          <div className="lc-rf-audit-reviewer-head">
            <span className="lc-rf-block-label">Reviewer</span>
            <span className={clsx('lc-rf-verdict', `is-${reviewer.verdict ?? 'none'}`)}>{reviewerVerdictLabel(reviewer.verdict)}</span>
            {reviewer.model && <span className="lc-rf-mono-faint">{reviewer.model}</span>}
          </div>
          {reviewer.summary.trim() && <p className="lc-rf-prose">{reviewer.summary}</p>}
          {dropped && <p className="lc-rf-mono-faint">{dropped}</p>}
        </div>
      )}
    </div>
  );
});

/** Requirements of a GOAL run with their latest status (newest audited iteration), else the plain list. */
export function RequirementsCard({ run }: { run: ReinforceRun }) {
  const view = useMemo(() => runRequirementsView(run), [run]);
  if (!view) return null;
  return (
    <section className="lc-rf-card lc-rf-reqcard" aria-label="Requirements">
      <header className="lc-rf-card-head">
        <span className="lc-rf-eyebrow">Requirements</span>
        <span className="lc-rf-card-meta">
          {requirementsSummary(view)}
          {view.fromIteration !== null ? ` · as of #${view.fromIteration}` : ''}
        </span>
      </header>
      <div className="lc-rf-reqcard-body">
        <RequirementList items={view.items} />
      </div>
    </section>
  );
}
