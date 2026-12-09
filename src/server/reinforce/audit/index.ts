import { createHash } from 'node:crypto';
import type {
  AuditFinding,
  IterationAudit,
  ReinforceCheck,
  ReinforceCheckResult,
  RequirementStatus,
  RunRequirements,
} from '../../../shared/reinforce';
import type { OllamaClient } from '../../ollama/types';
import type { Git } from '../git';
import { abortError } from '../llm';
import { checkWeakenedFindings } from './checkScripts';
import { claimFindings } from './claims';
import { type CollectedChanges, collectChanges, listWorkspaceFiles } from './diff';
import { formatAudit } from './format';
import { deriveRequirementsImpl } from './requirements';
import { reviewerPass } from './reviewer';
import { stubFindings } from './stubs';
import { checkSyntaxImpl, syntaxFindings } from './syntax';
import { testIntegrityFindings } from './tests';
import { rethrowIfAbort } from './util';

/**
 * SPEC-PHASE3.md §20 — the builder audit: after a builder session the ENGINE checks the work itself instead of
 * trusting the builder's report or one model's opinion. Deterministic checks (syntax of changed files, placeholder
 * code, test integrity against the commit the iteration started from, check scripts made to pass trivially, claims in
 * the report that the workspace or the check results contradict) plus a reviewer model pass whose findings only count
 * when the code they quote is really in the file. GOAL runs turn findings into a score penalty and block gaming;
 * LIVE runs report them to the builder.
 *
 * PUBLIC API — the signatures below are a contract used by the GOAL and LIVE engines. Internals may change freely
 * (diff.ts, syntax.ts, stubs.ts, tests.ts, checkScripts.ts, claims.ts, reviewer.ts, requirements.ts, format.ts).
 */

/** Runs a short process (syntax checkers). Injected in tests; the default spawns it without a shell. */
export type AuditExec = (
  file: string,
  args: readonly string[],
  opts: { cwd: string; timeoutMs: number; signal?: AbortSignal },
) => Promise<{ code: number | null; stdout: string; stderr: string; timedOut: boolean }>;

export interface AuditInput {
  workspace: string;
  git: Git;
  /** the commit the iteration / session started from — files changed since it (working tree incl. untracked) are audited */
  fromCommit: string | null;
  /** the builder's final report (claims are checked against the workspace and the check results) */
  builderReport: string;
  goal: string;
  successCriteria: string;
  /** the run's requirements (the reviewer rates each); [] = none */
  requirements: readonly { id: string; text: string }[];
  /** the checks and their results of this evaluation ([] when not evaluated) */
  checks: readonly ReinforceCheck[];
  results: readonly ReinforceCheckResult[];
  /** null → no reviewer pass (deterministic findings only) */
  reviewer: { ollama: OllamaClient; model: string; keepAlive?: string | null; numCtx?: number } | null;
  signal?: AbortSignal;
  exec?: AuditExec;
  /** 'goal' (default): penalty + blocking · 'live': findings only — block-level ones are reported as warn, penalty 0 */
  mode?: 'goal' | 'live';
  /** workspace-relative paths the audit must not report on (engine-owned files, e.g. LIVE samples) */
  ignore?: readonly string[];
  now?: () => number;
  /** called when a part of the audit was skipped because it failed (diagnostics; optional) */
  onSkip?: (part: string, error: string) => void;
}

/** Points per finding and the cap (§20.2). */
export const AUDIT_PENALTY = { block: 15, warn: 4, groundedReview: 5, cap: 40 } as const;

/** At most this many findings per audit (block-level first). */
export const MAX_AUDIT_FINDINGS = 40;

/** penalty (0–40) and whether a block-level finding exists. */
export function auditPenalty(findings: readonly AuditFinding[]): { penalty: number; blocking: boolean } {
  let penalty = 0;
  let blocking = false;
  for (const f of findings) {
    if (f.severity === 'block') {
      blocking = true;
      penalty += AUDIT_PENALTY.block;
    } else if (f.severity === 'warn') {
      penalty += f.kind === 'review' ? AUDIT_PENALTY.groundedReview : AUDIT_PENALTY.warn;
    }
  }
  return { penalty: Math.min(AUDIT_PENALTY.cap, penalty), blocking };
}

const SEVERITY_ORDER: Record<AuditFinding['severity'], number> = { block: 0, warn: 1, info: 2 };

/** Dedupe, block → warn → info (stable), at most 40. */
export function finalizeFindings(findings: readonly AuditFinding[], mode: 'goal' | 'live' = 'goal'): AuditFinding[] {
  const seen = new Set<string>();
  const unique: AuditFinding[] = [];
  for (const raw of findings) {
    const f: AuditFinding = mode === 'live' && raw.severity === 'block' ? { ...raw, severity: 'warn' } : raw;
    const key = `${f.kind}|${f.file ?? ''}|${f.line ?? ''}|${f.message}`;
    if (seen.has(key)) continue;
    seen.add(key);
    unique.push(f);
  }
  return unique
    .map((f, i) => ({ f, i }))
    .sort((a, b) => SEVERITY_ORDER[a.f.severity] - SEVERITY_ORDER[b.f.severity] || a.i - b.i)
    .slice(0, MAX_AUDIT_FINDINGS)
    .map((x) => x.f);
}

/** Audits the work of one builder session. Never throws (except on abort); a failing part is skipped. */
export async function auditWork(input: AuditInput): Promise<IterationAudit> {
  const now = input.now ?? Date.now;
  const signal = input.signal;
  const mode = input.mode ?? 'goal';
  if (signal?.aborted) throw abortError();

  /** Runs one part; a non-abort failure skips it (fallback value). */
  async function part<T>(name: string, fallback: T, fn: () => Promise<T> | T): Promise<T> {
    try {
      return await fn();
    } catch (err) {
      rethrowIfAbort(err, signal);
      input.onSkip?.(name, err instanceof Error ? err.message : String(err));
      return fallback;
    }
  }

  const changes = await part<CollectedChanges>('changes', { files: [], comparable: false, skipped: [] }, () =>
    collectChanges({ workspace: input.workspace, git: input.git, fromCommit: input.fromCommit, ignore: input.ignore, signal }),
  );
  let workspaceFilesCache: string[] | null = null;
  const workspaceFiles = async () => (workspaceFilesCache ??= await listWorkspaceFiles(input.workspace, input.git));

  const deterministic: AuditFinding[] = [];
  const syntax = await part('syntax', { findings: [] as AuditFinding[], checked: [] as string[] }, () =>
    syntaxFindings({ workspace: input.workspace, files: changes.files, exec: input.exec, signal }),
  );
  deterministic.push(...syntax.findings);
  if (signal?.aborted) throw abortError();
  deterministic.push(...(await part('stubs', [] as AuditFinding[], () => stubFindings(changes.files))));
  deterministic.push(
    ...(await part('checks', [] as AuditFinding[], () =>
      checkWeakenedFindings({ files: changes.files, checks: input.checks, comparable: changes.comparable }),
    )),
  );
  deterministic.push(
    ...(await part('tests', [] as AuditFinding[], async () =>
      testIntegrityFindings({
        workspace: input.workspace,
        files: changes.files,
        comparable: changes.comparable,
        projectFiles: changes.files.some((f) => f.after !== null) ? await workspaceFiles() : [],
      }),
    )),
  );
  deterministic.push(
    ...(await part('claims', [] as AuditFinding[], async () =>
      claimFindings({
        workspace: input.workspace,
        report: input.builderReport,
        files: changes.files,
        checks: input.checks,
        results: input.results,
        workspaceFiles: input.builderReport.trim() ? await workspaceFiles() : [],
      }),
    )),
  );
  if (signal?.aborted) throw abortError();

  let requirements: RequirementStatus[] = input.requirements.map((r) => ({ id: r.id, text: r.text, status: 'unknown', evidence: null }));
  let reviewer: IterationAudit['reviewer'] = null;
  const findings = [...deterministic];
  if (input.reviewer) {
    const rv = input.reviewer;
    const outcome = await part('reviewer', null, () =>
      reviewerPass({
        ollama: rv.ollama,
        model: rv.model,
        keepAlive: rv.keepAlive,
        numCtx: rv.numCtx,
        signal,
        goal: input.goal,
        successCriteria: input.successCriteria,
        requirements: input.requirements,
        builderReport: input.builderReport,
        checks: input.checks,
        results: input.results,
        deterministic: finalizeFindings(deterministic, mode),
        files: changes.files,
      }),
    );
    if (outcome) {
      findings.push(...outcome.findings);
      requirements = outcome.requirements;
      reviewer = outcome.reviewer;
    } else {
      reviewer = { model: rv.model, verdict: null, summary: 'The reviewer gave no usable answer (the review failed).', dropped: 0 };
    }
  }

  const final = finalizeFindings(findings, mode);
  const { penalty, blocking } = auditPenalty(final);
  return {
    at: now(),
    files: changes.files.map((f) => f.path),
    findings: final,
    penalty: mode === 'live' ? 0 : penalty,
    blocking: mode === 'live' ? false : blocking,
    requirements,
    reviewer,
    scoreBefore: null,
  };
}

/** Stable hash of the goal and the success criteria (a changed goal derives the requirements again). */
export function requirementsBasis(goal: string, successCriteria: string): string {
  return createHash('sha256').update(`${goal.trim()}\n---\n${successCriteria.trim()}`).digest('hex').slice(0, 16);
}

/** 3–10 short, testable requirements from the goal (judge model; without one: the goal's sentences). Never throws except on abort. */
export async function deriveRequirements(input: {
  goal: string;
  successCriteria: string;
  ollama: OllamaClient | null;
  model: string;
  keepAlive?: string | null;
  signal?: AbortSignal;
  now?: () => number;
}): Promise<RunRequirements> {
  return deriveRequirementsImpl({
    goal: input.goal,
    successCriteria: input.successCriteria,
    ollama: input.ollama,
    model: input.model,
    keepAlive: input.keepAlive,
    signal: input.signal,
    basis: requirementsBasis(input.goal, input.successCriteria),
    at: input.now ?? Date.now,
  });
}

/**
 * The audit as a prompt section for the next builder / planner ("# Audit of iteration #3" — findings with file:line,
 * unmet requirements), at most `maxChars`. '' when there is nothing to report.
 */
export function formatAuditForPrompt(audit: IterationAudit | null | undefined, title: string, maxChars = 4000): string {
  return formatAudit(audit, title, maxChars);
}

/**
 * Syntax check of one file by its extension (.py, .js/.mjs/.cjs, .json …): null when there is no checker for the type,
 * else { ok, line, message }. Used by the audit and right after write_file / edit_file.
 */
export async function checkSyntax(
  absFile: string,
  opts: { workspace: string; exec?: AuditExec; signal?: AbortSignal; timeoutMs?: number },
): Promise<{ ok: boolean; line: number | null; message: string } | null> {
  const r = await checkSyntaxImpl(absFile, opts);
  if (!r) return null;
  if (r.ok) return { ok: true, line: null, message: r.message };
  const code = r.code ? ` — \`${r.code.length > 120 ? `${r.code.slice(0, 119)}…` : r.code}\`` : '';
  return { ok: false, line: r.line, message: `${r.message}${r.line ? ` (line ${r.line})` : ''}${code}` };
}

export { defaultAuditExec } from './exec';
export { changesText, groundFinding, locateQuote } from './reviewer';
export { isTestFile } from './util';
