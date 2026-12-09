import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import type { AuditFinding, IterationAudit } from '../../src/shared/reinforce';
import * as audit from '../../src/web/components/reinforce/auditLogic';
import * as logic from '../../src/web/components/reinforce/reinforceLogic';
import { AuditMark, AuditSection, RequirementsCard } from '../../src/web/components/reinforce/AuditParts';
import { goalRun, iteration } from './reinforce-fixtures';

/** SPEC-PHASE3.md §20 — audit labels, markers, requirement statuses (pure helpers + static render). */

function finding(patch: Partial<AuditFinding> = {}): AuditFinding {
  return { kind: 'stub', severity: 'warn', file: 'src/app.py', line: 12, message: 'Placeholder code was added.', evidence: 'raise NotImplementedError', grounded: true, ...patch };
}

function makeAudit(patch: Partial<IterationAudit> = {}): IterationAudit {
  return {
    at: 1,
    files: ['src/app.py'],
    findings: [],
    penalty: 0,
    blocking: false,
    requirements: [],
    reviewer: null,
    scoreBefore: 80,
    ...patch,
  };
}

describe('audit labels and order', () => {
  it('names every finding kind in plain words and sorts block → warn → info', () => {
    expect(audit.auditKindLabel('test_removed')).toBe('Tests removed');
    expect(audit.auditKindLabel('check_weakened')).toBe('Check made to pass');
    expect(audit.auditKindLabel('claim')).toBe('Report contradicted');
    expect(Object.keys(audit.AUDIT_KIND_LABELS)).toHaveLength(11);
    expect(audit.severityLabel('block')).toBe('Block');
    const sorted = audit.sortFindings([
      finding({ severity: 'info', message: 'i' }),
      finding({ severity: 'warn', message: 'w1' }),
      finding({ severity: 'block', message: 'b' }),
      finding({ severity: 'warn', message: 'w2' }),
    ]);
    expect(sorted.map((f) => f.message)).toEqual(['b', 'w1', 'w2', 'i']);
    expect(audit.findingLocation(finding())).toBe('src/app.py:12');
    expect(audit.findingLocation(finding({ line: null }))).toBe('src/app.py');
    expect(audit.findingLocation(finding({ file: null }))).toBe('');
  });

  it('formats the penalty, the reviewer and the score line', () => {
    expect(audit.formatPenalty(12)).toBe('−12 points');
    expect(audit.formatPenalty(1)).toBe('−1 point');
    expect(audit.formatPenalty(4.25)).toBe('−4.3 points');
    expect(audit.formatPenalty(0)).toBe('no penalty');
    expect(audit.formatPenalty(null)).toBe('no penalty');
    expect(audit.reviewerVerdictLabel('broken')).toBe('Broken');
    expect(audit.reviewerVerdictLabel(null)).toBe('No verdict');
    expect(audit.droppedRemarksText(3)).toBe('3 unverifiable remarks dropped');
    expect(audit.droppedRemarksText(1)).toBe('1 unverifiable remark dropped');
    expect(audit.droppedRemarksText(0)).toBe('');
    expect(audit.auditScoreLine(makeAudit({ penalty: 12, scoreBefore: 80 }), 68)).toBe('Checks scored 80 · 68 after the audit');
    expect(audit.auditScoreLine(makeAudit({ penalty: 0 }), 80)).toBe('');
    expect(audit.auditScoreLine(makeAudit({ penalty: 5, scoreBefore: null }), null)).toBe('');
  });

  it('marks a row as blocked, penalized or clean', () => {
    expect(audit.auditMarker(null)).toBeNull();
    expect(audit.auditMarker(undefined)).toBeNull();
    expect(audit.auditMarker(makeAudit({ blocking: true, penalty: 19, findings: [finding({ severity: 'block', message: 'Tests deleted.' })] }))).toEqual({
      label: 'blocked',
      tone: 'danger',
      title: 'Blocked by the audit (−19 points) — Tests deleted.',
    });
    expect(audit.auditMarker(makeAudit({ penalty: 12, findings: [finding(), finding()] }))).toMatchObject({ label: 'audit −12', tone: 'warning', title: 'Audit: 2 problems found, −12 points' });
    expect(audit.auditMarker(makeAudit())).toMatchObject({ label: 'audit ok', tone: 'ok', title: 'Audit: no problems found' });
    expect(audit.auditMarker(makeAudit({ findings: [finding({ severity: 'info' })] }))?.title).toBe('Audit: no problems found');
  });
});

describe('run requirements', () => {
  const requirements = {
    basis: 'b',
    items: [
      { id: 'r1', text: 'Shows the status' },
      { id: 'r2', text: 'Has a refresh button' },
      { id: 'r3', text: 'Loads fast' },
    ],
    at: 1,
    model: 'judge',
  };

  it('shows the plain list before any audit and the newest audited statuses after', () => {
    const plain = audit.runRequirementsView(goalRun({ requirements }))!;
    expect(plain.fromIteration).toBeNull();
    expect(plain.items.map((r) => r.status)).toEqual(['unknown', 'unknown', 'unknown']);
    expect(audit.requirementsSummary(plain)).toBe('3 to check');

    const rated = (statuses: ('met' | 'partial' | 'unmet')[]) =>
      makeAudit({ requirements: requirements.items.map((r, i) => ({ ...r, status: statuses[i], evidence: statuses[i] === 'met' ? 'app.py' : null })) });
    const run = goalRun({
      requirements,
      iterations: [iteration(0), iteration(2, { audit: rated(['met', 'met', 'met']) }), iteration(1, { audit: rated(['met', 'unmet', 'partial']) }), iteration(3)],
    });
    expect(audit.latestRequirementsAudit(run)?.index).toBe(2);
    const view = audit.runRequirementsView(run)!;
    expect(view.fromIteration).toBe(2);
    expect(view.counts).toEqual({ met: 3, partial: 0, unmet: 0, unknown: 0 });
    expect(audit.requirementsSummary(view)).toBe('3 of 3 met');

    const older = audit.runRequirementsView(goalRun({ requirements, iterations: [iteration(1, { audit: rated(['met', 'unmet', 'partial']) })] }))!;
    expect(older.items.map((r) => r.status)).toEqual(['met', 'unmet', 'partial']);
    expect(audit.requirementsSummary(older)).toBe('1 of 3 met · 1 partly · 1 not met');
  });

  it('never applies a status of a requirement with another text, and falls back to the audit list', () => {
    const run = goalRun({
      requirements: { ...requirements, items: [{ id: 'r1', text: 'A new goal requirement' }] },
      iterations: [iteration(1, { audit: makeAudit({ requirements: [{ id: 'r1', text: 'Shows the status', status: 'met', evidence: null }] }) })],
    });
    const view = audit.runRequirementsView(run)!;
    expect(view.items[0]).toMatchObject({ text: 'A new goal requirement', status: 'unknown' });
    expect(view.fromIteration).toBeNull();

    const auditOnly = audit.runRequirementsView(goalRun({ iterations: [iteration(1, { audit: makeAudit({ requirements: [{ id: 'r1', text: 'Works', status: 'unmet', evidence: null }] }) })] }))!;
    expect(auditOnly.items).toEqual([{ id: 'r1', text: 'Works', status: 'unmet', evidence: null }]);
    expect(auditOnly.fromIteration).toBe(1);
    expect(audit.runRequirementsView(goalRun())).toBeNull();
  });
});

describe('score chart', () => {
  it('a blocked iteration never raises the best-so-far line', () => {
    const opts = { width: 400, height: 200, targetScore: 90, maxIterations: 3, running: false };
    const score = (total: number) => ({ total, results: [], judgeSummary: '', issues: [] });
    const its = [iteration(0, { score: score(0), kept: true }), iteration(1, { score: score(40), kept: true }), iteration(2, { score: score(70), kept: true, audit: makeAudit({ blocking: true }) })];
    const blockedChart = logic.buildScoreChart(its, opts);
    const plainChart = logic.buildScoreChart(its.map((it) => ({ ...it, audit: null })), opts);
    expect(plainChart.bestPath).toContain(`V${plainChart.points[2].y}`);
    expect(blockedChart.bestPath).not.toContain(`V${blockedChart.points[2].y}`);
  });
});

describe('audit views (static render)', () => {
  it('renders the audit section with penalty, BLOCKED, findings, requirements and the reviewer', () => {
    const html = renderToStaticMarkup(
      createElement(AuditSection, {
        audit: makeAudit({
          penalty: 19,
          blocking: true,
          findings: [finding(), finding({ severity: 'block', kind: 'test_removed', file: 'tests/test_app.py', line: null, message: 'The test file was deleted.', evidence: null })],
          requirements: [{ id: 'r1', text: 'Has a refresh button', status: 'unmet', evidence: null }],
          reviewer: { model: 'judge:latest', verdict: 'issues', summary: 'Refresh is missing.', dropped: 2 },
        }),
        total: 61,
      }),
    );
    expect(html).toContain('−19 points');
    expect(html).toContain('Blocked');
    expect(html.indexOf('The test file was deleted.')).toBeLessThan(html.indexOf('Placeholder code was added.')); // block first
    expect(html).toContain('Tests removed');
    expect(html).toContain('src/app.py:12');
    expect(html).toContain('<code class="lc-rf-finding-evidence">raise NotImplementedError</code>');
    expect(html).toContain('Has issues');
    expect(html).toContain('Refresh is missing.');
    expect(html).toContain('2 unverifiable remarks dropped');
    expect(html).toContain('Checks scored 80 · 61 after the audit');
    expect(html).toContain('✗');
  });

  it('renders the row marker and the requirements card', () => {
    expect(renderToStaticMarkup(createElement(AuditMark, { audit: makeAudit({ penalty: 8, findings: [finding(), finding()] }) }))).toContain('audit −8');
    expect(renderToStaticMarkup(createElement(AuditMark, { audit: null }))).toBe('');
    const card = renderToStaticMarkup(
      createElement(RequirementsCard, {
        run: goalRun({ requirements: { basis: 'b', items: [{ id: 'r1', text: 'Shows the status' }], at: 1, model: null } }),
      }),
    );
    expect(card).toContain('Requirements');
    expect(card).toContain('Shows the status');
    expect(card).toContain('1 to check');
    expect(renderToStaticMarkup(createElement(RequirementsCard, { run: goalRun() }))).toBe('');
  });
});
