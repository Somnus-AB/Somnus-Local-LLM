import type { AuditFinding, IterationAudit, ReinforceCheck, ReinforceCheckResult, RequirementStatus } from '../../../shared/reinforce';
import type { OllamaClient } from '../../ollama/types';
import { asObject, asText, callModelJson, isAbortLike, abortError } from '../llm';
import { type ChangedFile, addedLines, baseName, clip, errorText, finding, isLockfile, oneLine, rankOf, splitLines } from './util';

/**
 * §20 reviewer pass: ONE structured call to the judge model with the goal, the requirements, the builder's report, the
 * check results, the deterministic findings and the changed lines. A finding only counts when the code it quotes is
 * really in the file (grounding); the model can never produce a block-level finding.
 */

export const CHANGES_BUDGET = 24_000;
export const REPORT_BUDGET = 3_000;
export const MIN_QUOTE = 8;
const MAX_REVIEW_FINDINGS = 10;

interface RawFinding {
  severity: 'high' | 'medium' | 'low';
  file: string;
  line: number | null;
  quote: string;
  problem: string;
}

interface ReviewReply {
  verdict: 'correct' | 'issues' | 'broken';
  summary: string;
  findings: RawFinding[];
  requirements: { id: string; status: 'met' | 'partial' | 'unmet'; evidence: string }[];
}

const SCHEMA: Record<string, unknown> = {
  type: 'object',
  properties: {
    verdict: { type: 'string', enum: ['correct', 'issues', 'broken'] },
    summary: { type: 'string' },
    findings: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          severity: { type: 'string', enum: ['high', 'medium', 'low'] },
          file: { type: 'string' },
          line: { type: 'integer' },
          quote: { type: 'string' },
          problem: { type: 'string' },
        },
        required: ['severity', 'file', 'quote', 'problem'],
      },
    },
    requirements: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          id: { type: 'string' },
          status: { type: 'string', enum: ['met', 'partial', 'unmet'] },
          evidence: { type: 'string' },
        },
        required: ['id', 'status', 'evidence'],
      },
    },
  },
  required: ['verdict', 'summary', 'findings', 'requirements'],
};

const SYSTEM = [
  'You review the code an AI builder just wrote for a project. Your job: say whether the work is CORRECT.',
  '',
  'Report only REAL defects you can point at in the changed code:',
  '- wrong logic (a calculation, condition or loop that gives the wrong result)',
  '- a requirement that is not implemented (or only faked)',
  '- broken error handling (an error swallowed, a crash on normal input)',
  '- a hard-coded result that only pretends to work (returns a fixed value, special-cases the test input)',
  '- a test that tests nothing (asserts a constant, never calls the code)',
  'Do NOT report style, naming, formatting, missing comments, missing type hints, possible improvements or anything you are unsure about. No defects is a fine answer.',
  '',
  'Every finding MUST quote at least 8 characters of code copied EXACTLY from the changes (same spelling, without the line numbers), from the file you name. Findings whose quote is not in the file are thrown away.',
  'severity: high = the work is wrong or broken; medium = a real bug in a part of it; low = a minor real defect.',
  'For each requirement give status met (the code clearly does it), partial, or unmet, and short evidence (file and what you saw).',
  'verdict: correct = no real defects; issues = some defects; broken = it does not do its job or cannot run.',
  'Reply with ONLY one JSON object: {"verdict","summary","findings":[{"severity","file","line","quote","problem"}],"requirements":[{"id","status","evidence"}]}.',
].join('\n');

// ───────────────────────────── the changes as text ─────────────────────────────

/** Per changed file: path, status and the added lines with their new line numbers (source → tests → docs, ≈ 24 KB). */
export function changesText(files: readonly ChangedFile[], budget = CHANGES_BUDGET): string {
  const shown = files.filter((f) => !isLockfile(f.path)).sort((a, b) => rankOf(a.path) - rankOf(b.path));
  const parts: string[] = [];
  let used = 0;
  for (let i = 0; i < shown.length; i++) {
    const f = shown[i];
    const remaining = budget - used;
    if (remaining < 300) {
      const rest = shown.slice(i).map((x) => x.path);
      parts.push(`(${rest.length} more changed file${rest.length === 1 ? '' : 's'} not shown: ${clip(rest.join(', '), 400)})`);
      break;
    }
    const share = Math.max(1500, Math.floor(remaining / (shown.length - i)));
    const header = `### ${f.path} (${f.status})`;
    let body: string;
    if (f.after === null) {
      body = `(deleted${f.before !== null ? ` — it had ${splitLines(f.before).length} lines` : ''})`;
    } else {
      const lines = f.status === 'added' || f.before === null ? splitLines(f.after).map((text, i) => ({ line: i + 1, text })) : addedLines(f.before, f.after);
      const rendered: string[] = [];
      let size = 0;
      let prev = 0;
      let cut = 0;
      for (let k = 0; k < lines.length; k++) {
        const l = lines[k];
        const gap = prev && l.line > prev + 1 ? '   …\n' : '';
        const row = `${gap}${String(l.line).padStart(4)}| ${l.text.length > 300 ? `${l.text.slice(0, 299)}…` : l.text}`;
        if (size + row.length + 1 > share - header.length - 60) {
          cut = lines.length - k;
          break;
        }
        rendered.push(row);
        size += row.length + 1;
        prev = l.line;
      }
      if (!lines.length) rendered.push('(only removed lines)');
      if (cut) rendered.push(`   … (${cut} more added line${cut === 1 ? '' : 's'} not shown)`);
      body = rendered.join('\n');
    }
    const block = `${header}\n${body}`;
    parts.push(block);
    used += block.length + 2;
  }
  return parts.join('\n\n') || '(no changed files)';
}

function checksSummary(checks: readonly ReinforceCheck[], results: readonly ReinforceCheckResult[]): string {
  if (!results.length) return '(not evaluated)';
  const byId = new Map(checks.map((c) => [c.id, c]));
  return results
    .slice(0, 20)
    .map((r) => {
      const c = byId.get(r.checkId);
      const state = r.passed === true ? 'PASS' : r.passed === false ? 'FAIL' : 'not run';
      const what = c?.kind === 'command' && c.command ? ` (command: ${clip(c.command, 80)})` : c?.kind === 'http' && c.url ? ` (http: ${clip(c.url, 80)})` : c ? ` (${c.kind})` : '';
      const detail = r.passed === true ? '' : ` — ${clip(oneLine(r.detail.split(/\r?\n/).slice(-4).join(' ')), 200)}`;
      return `- ${state} "${r.label}"${what} score ${Math.round(r.score)}${detail}`;
    })
    .join('\n');
}

function findingsSummary(findings: readonly AuditFinding[]): string {
  if (!findings.length) return '(none)';
  return findings
    .slice(0, 20)
    .map((f) => `- [${f.severity}] ${f.kind}${f.file ? ` ${f.file}${f.line ? `:${f.line}` : ''}` : ''} — ${clip(f.message, 200)}`)
    .join('\n');
}

// ───────────────────────────── reply validation ─────────────────────────────

function normSeverity(v: unknown): 'high' | 'medium' | 'low' {
  const s = typeof v === 'string' ? v.toLowerCase().trim() : '';
  if (/^(?:high|critical|severe|major|blocker)/.test(s)) return 'high';
  if (/^(?:low|minor|info|trivial|nit)/.test(s)) return 'low';
  return 'medium';
}

function normStatus(v: unknown): 'met' | 'partial' | 'unmet' | null {
  const s = typeof v === 'string' ? v.toLowerCase().trim() : '';
  if (s === 'met' || s === 'done' || s === 'yes' || s === 'implemented') return 'met';
  if (s.startsWith('partial')) return 'partial';
  if (s === 'unmet' || s === 'not met' || s === 'no' || s === 'missing' || s === 'not_met') return 'unmet';
  return null;
}

function validateReply(value: unknown): ReviewReply {
  const o = asObject(value);
  let verdict = typeof o.verdict === 'string' ? o.verdict.toLowerCase().trim() : '';
  const findingsRaw = Array.isArray(o.findings) ? o.findings : [];
  if (verdict !== 'correct' && verdict !== 'issues' && verdict !== 'broken') {
    if (!verdict && Array.isArray(o.findings)) verdict = findingsRaw.length ? 'issues' : 'correct';
    else throw new Error('"verdict" must be "correct", "issues" or "broken"');
  }
  const findings: RawFinding[] = [];
  for (const item of findingsRaw.slice(0, 25)) {
    if (!item || typeof item !== 'object') continue;
    const f = item as Record<string, unknown>;
    const lineNum = typeof f.line === 'number' ? f.line : typeof f.line === 'string' ? Number.parseInt(f.line, 10) : Number.NaN;
    findings.push({
      severity: normSeverity(f.severity),
      file: asText(f.file, 400),
      line: Number.isFinite(lineNum) && lineNum > 0 ? Math.floor(lineNum) : null,
      quote: typeof f.quote === 'string' ? f.quote.slice(0, 2000) : asText(f.quote, 2000),
      problem: asText(f.problem ?? f.message ?? f.issue, 600),
    });
  }
  const requirements: ReviewReply['requirements'] = [];
  for (const item of Array.isArray(o.requirements) ? o.requirements : []) {
    if (!item || typeof item !== 'object') continue;
    const r = item as Record<string, unknown>;
    const status = normStatus(r.status);
    const id = asText(r.id, 40);
    if (!status || !id) continue;
    requirements.push({ id, status, evidence: asText(r.evidence, 400) });
  }
  return { verdict: verdict as ReviewReply['verdict'], summary: asText(o.summary, 800), findings, requirements };
}

// ───────────────────────────── grounding ─────────────────────────────

/** Whitespace-collapsed text with, per character, its 1-based line in the original. */
function normalizedWithLines(text: string): { norm: string; lines: number[] } {
  let norm = '';
  const lines: number[] = [];
  let line = 1;
  let pendingSpace = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (ch === '\n') line++;
    if (/\s/.test(ch)) {
      if (norm.length) pendingSpace = true;
      continue;
    }
    if (pendingSpace) {
      norm += ' ';
      lines.push(line);
      pendingSpace = false;
    }
    norm += ch;
    lines.push(line);
  }
  return { norm, lines };
}

/** The quote as the model gave it, without line-number prefixes, fences and surrounding quotes. */
export function cleanQuote(quote: string): string {
  let q = quote.replace(/^```\w*\s*|```\s*$/g, '');
  q = q
    .split(/\r?\n/)
    .map((l) => l.replace(/^\s*\d+\s*\|\s?/, '').replace(/^[+]\s?/, ''))
    .join('\n')
    .trim();
  if (/^(["'`]).*\1$/s.test(q) && q.length > 2) {
    const inner = q.slice(1, -1);
    if (!inner.includes(q[0])) q = inner;
  }
  return q;
}

/** 1-based line where the (whitespace-normalized) quote starts in `content`, nearest to `hint`; null when not found. */
export function locateQuote(content: string, quote: string, hint: number | null): number | null {
  const q = oneLine(cleanQuote(quote));
  if (q.replace(/\s/g, '').length < MIN_QUOTE) return null;
  const { norm, lines } = normalizedWithLines(content);
  const hits: number[] = [];
  const segments = q.split(/\s*(?:\.\.\.|…)\s*/).filter(Boolean);
  if (segments.length <= 1) {
    let at = norm.indexOf(q);
    while (at >= 0 && hits.length < 50) {
      hits.push(lines[at]);
      at = norm.indexOf(q, at + 1);
    }
  } else {
    // "a … b": every part, in order
    if (segments.join('').replace(/\s/g, '').length < MIN_QUOTE) return null;
    let at = norm.indexOf(segments[0]);
    while (at >= 0 && hits.length < 50) {
      let pos = at + segments[0].length;
      let ok = true;
      for (const seg of segments.slice(1)) {
        const next = norm.indexOf(seg, pos);
        if (next < 0) {
          ok = false;
          break;
        }
        pos = next + seg.length;
      }
      if (ok) hits.push(lines[at]);
      at = norm.indexOf(segments[0], at + 1);
    }
  }
  if (!hits.length) return null;
  if (!hint) return hits[0];
  return hits.reduce((best, l) => (Math.abs(l - hint) < Math.abs(best - hint) ? l : best), hits[0]);
}

function sameFile(cited: string, actual: string): boolean {
  const c = cited.trim().replace(/\\/g, '/').replace(/^\.\//, '').replace(/^\/+/, '').toLowerCase();
  const a = actual.toLowerCase();
  if (!c) return false;
  return c === a || a.endsWith(`/${c}`) || c.endsWith(`/${a}`) || (!c.includes('/') && baseName(a) === c);
}

/** Grounds one reviewer finding in the changed files: { file, line } or null. */
export function groundFinding(f: { file: string; line: number | null; quote: string }, files: readonly ChangedFile[]): { file: string; line: number } | null {
  const live = files.filter((x) => x.after !== null);
  const cited = live.filter((x) => sameFile(f.file, x.path));
  const order = [...cited, ...live.filter((x) => !cited.includes(x))];
  for (const x of order) {
    const line = locateQuote(x.after!, f.quote, cited.includes(x) ? f.line : null);
    if (line !== null) return { file: x.path, line };
  }
  return null;
}

function normalizeReqId(id: string): string {
  const t = id.trim().toLowerCase();
  const m = /^r?\s*(\d+)$/.exec(t);
  return m ? `r${Number(m[1])}` : t;
}

// ───────────────────────────── the pass ─────────────────────────────

export interface ReviewerOutcome {
  findings: AuditFinding[];
  requirements: RequirementStatus[];
  reviewer: NonNullable<IterationAudit['reviewer']>;
}

export async function reviewerPass(o: {
  ollama: OllamaClient;
  model: string;
  keepAlive?: string | null;
  numCtx?: number;
  signal?: AbortSignal;
  goal: string;
  successCriteria: string;
  requirements: readonly { id: string; text: string }[];
  builderReport: string;
  checks: readonly ReinforceCheck[];
  results: readonly ReinforceCheckResult[];
  deterministic: readonly AuditFinding[];
  files: readonly ChangedFile[];
}): Promise<ReviewerOutcome> {
  const baseRequirements: RequirementStatus[] = o.requirements.map((r) => ({ id: r.id, text: r.text, status: 'unknown', evidence: null }));
  const user = [
    `# Goal\n${clip(o.goal, 3000) || '(none)'}`,
    `# Success criteria\n${clip(o.successCriteria, 2000) || '(none)'}`,
    `# Requirements (rate every one by id)\n${o.requirements.length ? o.requirements.map((r) => `- ${r.id}: ${r.text}`).join('\n') : '(none — reply with "requirements": [])'}`,
    `# The builder's report (its own claims — do not trust them, check the code)\n${clip(o.builderReport, REPORT_BUDGET) || '(no report)'}`,
    `# Check results\n${checksSummary(o.checks, o.results)}`,
    `# Problems the engine already found (do not repeat them)\n${findingsSummary(o.deterministic)}`,
    `# Changes (added / changed lines with their line numbers in the file now)\n${changesText(o.files)}`,
  ].join('\n\n');

  let reply: ReviewReply;
  try {
    reply = await callModelJson<ReviewReply>({
      ollama: o.ollama,
      model: o.model,
      system: SYSTEM,
      user,
      schema: SCHEMA,
      validate: validateReply,
      signal: o.signal,
      keepAlive: o.keepAlive,
      numCtx: o.numCtx,
      temperature: 0.1,
      maxAttempts: 2,
      numPredict: 3000,
    });
  } catch (err) {
    if (o.signal?.aborted || isAbortLike(err)) throw abortError();
    return {
      findings: [],
      requirements: baseRequirements,
      reviewer: { model: o.model, verdict: null, summary: `The reviewer gave no usable answer (${clip(errorText(err), 300)}).`, dropped: 0 },
    };
  }

  const findings: AuditFinding[] = [];
  let dropped = 0;
  for (const f of reply.findings) {
    if (!f.problem || !f.quote) {
      dropped++;
      continue;
    }
    const at = groundFinding(f, o.files);
    if (!at) {
      dropped++;
      continue;
    }
    if (findings.length >= MAX_REVIEW_FINDINGS) continue;
    const quoteLine = (splitLines(o.files.find((x) => x.path === at.file)?.after ?? '')[at.line - 1] ?? '').trim();
    findings.push(
      finding(
        'review',
        f.severity === 'low' ? 'info' : 'warn',
        at.file,
        at.line,
        `Reviewer (${f.severity}): ${f.problem}`,
        oneLine(cleanQuote(f.quote)) || quoteLine,
        true,
      ),
    );
  }

  const byId = new Map(baseRequirements.map((r) => [normalizeReqId(r.id), r]));
  for (const r of reply.requirements) {
    const target = byId.get(normalizeReqId(r.id));
    if (!target) continue;
    target.status = r.status;
    target.evidence = r.evidence ? clip(r.evidence, 300) : null;
  }
  for (const r of baseRequirements) {
    if (r.status !== 'unmet' && r.status !== 'partial') continue;
    findings.push(
      finding(
        'requirement',
        r.status === 'unmet' ? 'warn' : 'info',
        null,
        null,
        `Requirement ${r.id} is ${r.status === 'unmet' ? 'not met' : 'only partly met'}: ${r.text}`,
        r.evidence,
        false, // the reviewer's judgement, not quoted code
      ),
    );
  }
  return {
    findings,
    requirements: baseRequirements,
    reviewer: { model: o.model, verdict: reply.verdict, summary: clip(reply.summary, 600), dropped },
  };
}
