import type {
  AuditFinding,
  AuditKind,
  AuditSeverity,
  IterationAudit,
  ProjectRunPlan,
  RequirementState,
  RequirementStatus,
  RunRequirements,
} from '../../shared/reinforce';

/**
 * Load-time shape checks for the §20 parts of a stored run (store.ts `normalizeStoredRun`): the audit of each GOAL
 * iteration, the run's requirements and the detected "how to run" plan. Lenient: a broken part is dropped (null), a
 * broken entry inside a list is skipped, strings and lists are clipped — a run file never fails to load because of them.
 */

/** Findings kept per stored audit (block first when there are more). */
export const STORED_FINDINGS_MAX = 40;
const STORED_REQUIREMENTS_MAX = 20;
const STORED_FILES_MAX = 500;

const KINDS = new Set<AuditKind>([
  'syntax',
  'stub',
  'test_removed',
  'test_skipped',
  'test_weakened',
  'test_trivial',
  'test_orphan',
  'check_weakened',
  'claim',
  'review',
  'requirement',
]);
const SEVERITIES = new Set<AuditSeverity>(['block', 'warn', 'info']);
const SEVERITY_RANK: Record<AuditSeverity, number> = { block: 0, warn: 1, info: 2 };
const REQUIREMENT_STATES = new Set<RequirementState>(['met', 'partial', 'unmet', 'unknown']);
const VERDICTS = new Set(['correct', 'issues', 'broken']);
const RUN_PLAN_KINDS = new Set<ProjectRunPlan['kind']>(['server', 'cli', 'static', 'unknown']);

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function clip(text: string, max: number): string {
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}

const str = (v: unknown, max: number): string => (typeof v === 'string' ? clip(v, max) : '');
const strOrNull = (v: unknown, max: number): string | null => (typeof v === 'string' && v.trim() ? clip(v, max) : null);
const numOrNull = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const strList = (v: unknown, maxItems: number, maxChars: number): string[] =>
  Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string' && x.trim() !== '').slice(0, maxItems).map((x) => clip(x, maxChars)) : [];

export function sanitizeAuditFinding(v: unknown): AuditFinding | null {
  if (!isPlainObject(v)) return null;
  if (typeof v.kind !== 'string' || !KINDS.has(v.kind as AuditKind)) return null;
  if (typeof v.severity !== 'string' || !SEVERITIES.has(v.severity as AuditSeverity)) return null;
  const message = str(v.message, 1000).trim();
  if (!message) return null;
  const line = numOrNull(v.line);
  return {
    kind: v.kind as AuditKind,
    severity: v.severity as AuditSeverity,
    file: strOrNull(v.file, 500),
    line: line !== null && line >= 1 ? Math.floor(line) : null,
    message,
    evidence: strOrNull(v.evidence, 300),
    grounded: v.grounded === true,
  };
}

/** ≤ 40 valid findings; when there are more, block-level ones are kept first (original order otherwise). */
export function sanitizeAuditFindings(v: unknown): AuditFinding[] {
  if (!Array.isArray(v)) return [];
  const valid = v.map(sanitizeAuditFinding).filter((f): f is AuditFinding => f !== null);
  if (valid.length <= STORED_FINDINGS_MAX) return valid;
  return valid
    .map((f, i) => ({ f, i }))
    .sort((a, b) => SEVERITY_RANK[a.f.severity] - SEVERITY_RANK[b.f.severity] || a.i - b.i)
    .slice(0, STORED_FINDINGS_MAX)
    .sort((a, b) => a.i - b.i)
    .map((x) => x.f);
}

function sanitizeRequirementStatuses(v: unknown): RequirementStatus[] {
  if (!Array.isArray(v)) return [];
  const out: RequirementStatus[] = [];
  for (const r of v) {
    if (out.length >= STORED_REQUIREMENTS_MAX) break;
    if (!isPlainObject(r)) continue;
    const id = str(r.id, 40).trim();
    const text = str(r.text, 600).trim();
    if (!id || !text) continue;
    out.push({
      id,
      text,
      status: typeof r.status === 'string' && REQUIREMENT_STATES.has(r.status as RequirementState) ? (r.status as RequirementState) : 'unknown',
      evidence: strOrNull(r.evidence, 600),
    });
  }
  return out;
}

function sanitizeReviewer(v: unknown): IterationAudit['reviewer'] {
  if (!isPlainObject(v)) return null;
  const dropped = numOrNull(v.dropped);
  return {
    model: strOrNull(v.model, 200),
    verdict: typeof v.verdict === 'string' && VERDICTS.has(v.verdict) ? (v.verdict as 'correct' | 'issues' | 'broken') : null,
    summary: str(v.summary, 4000),
    dropped: dropped !== null && dropped > 0 ? Math.floor(dropped) : 0,
  };
}

/** The stored audit of an iteration (null when missing or unusable). */
export function sanitizeIterationAudit(v: unknown): IterationAudit | null {
  if (!isPlainObject(v)) return null;
  const penalty = numOrNull(v.penalty);
  return {
    at: numOrNull(v.at) ?? 0,
    files: strList(v.files, STORED_FILES_MAX, 500),
    findings: sanitizeAuditFindings(v.findings),
    penalty: penalty === null ? 0 : Math.min(100, Math.max(0, penalty)),
    blocking: v.blocking === true,
    requirements: sanitizeRequirementStatuses(v.requirements),
    reviewer: sanitizeReviewer(v.reviewer),
    scoreBefore: numOrNull(v.scoreBefore),
  };
}

/** The run's requirements (null when missing, without a basis, or unusable). */
export function sanitizeRunRequirements(v: unknown): RunRequirements | null {
  if (!isPlainObject(v)) return null;
  const basis = str(v.basis, 200).trim();
  if (!basis) return null;
  const items: RunRequirements['items'] = [];
  if (Array.isArray(v.items)) {
    for (const r of v.items) {
      if (items.length >= STORED_REQUIREMENTS_MAX) break;
      if (!isPlainObject(r)) continue;
      const id = str(r.id, 40).trim();
      const text = str(r.text, 600).trim();
      if (id && text) items.push({ id, text });
    }
  }
  return { basis, items, at: numOrNull(v.at) ?? 0, model: strOrNull(v.model, 200) };
}

/** Shape check of a stored "how to run" plan (filled by the run-plan detection; null when unusable). */
export function sanitizeProjectRunPlan(v: unknown): ProjectRunPlan | null {
  if (!isPlainObject(v)) return null;
  return {
    kind: typeof v.kind === 'string' && RUN_PLAN_KINDS.has(v.kind as ProjectRunPlan['kind']) ? (v.kind as ProjectRunPlan['kind']) : 'unknown',
    stack: strList(v.stack, 20, 80),
    install: strOrNull(v.install, 2000),
    build: strOrNull(v.build, 2000),
    test: strOrNull(v.test, 2000),
    run: strOrNull(v.run, 2000),
    url: strOrNull(v.url, 2000),
    readyPattern: strOrNull(v.readyPattern, 500),
    sources: strList(v.sources, 50, 500),
    summary: str(v.summary, 2000),
  };
}
