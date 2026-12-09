import type { AuditFinding, IterationAudit } from '../../../shared/reinforce';
import { oneLine } from './util';

/**
 * The audit as a prompt section a weak builder model can act on: what it MUST fix first (block), then what it should
 * fix (warn), then the requirements not met yet, then minor notes — each with file:line.
 */
export function formatAudit(audit: IterationAudit | null | undefined, title: string, maxChars = 4000): string {
  if (!audit) return '';
  const reqs = audit.requirements.filter((r) => r.status === 'unmet' || r.status === 'partial');
  if (!audit.findings.length && !reqs.length) return '';

  const where = (f: AuditFinding) => (f.file ? `${f.file}${f.line ? `:${f.line}` : ''} — ` : '');
  const item = (f: AuditFinding) => {
    const ev = f.evidence ? oneLine(f.evidence) : '';
    return `- ${where(f)}${oneLine(f.message)}${ev ? `\n  code: \`${ev.length > 160 ? `${ev.slice(0, 159)}…` : ev}\`` : ''}`;
  };
  // requirement findings are shown in the requirements list (when it has them)
  const showReqFindings = !reqs.length;
  const pick = (sev: AuditFinding['severity']) => audit.findings.filter((f) => f.severity === sev && (showReqFindings || f.kind !== 'requirement'));
  const blocks = pick('block');
  const warns = pick('warn');
  const infos = pick('info');

  const sections: string[][] = [];
  if (blocks.length) {
    sections.push([
      `## MUST fix first (${blocks.length}) — this work is not kept until these are fixed`,
      ...blocks.map(item),
    ]);
  }
  if (warns.length) sections.push([`## Should fix (${warns.length})`, ...warns.map(item)]);
  if (reqs.length) {
    sections.push([
      `## Requirements not met yet (${reqs.length})`,
      ...reqs.map((r) => `- ${r.id} (${r.status === 'unmet' ? 'not met' : 'partly met'}): ${oneLine(r.text)}${r.evidence ? ` — ${oneLine(r.evidence)}` : ''}`),
    ]);
  }
  if (infos.length) sections.push([`## Worth checking (${infos.length})`, ...infos.map(item)]);

  const intro = blocks.length
    ? 'The engine checked your work itself (not your report). Fix the MUST items first.'
    : 'The engine checked your work itself (not your report).';
  const lines = [`# ${title}`, intro];
  const limit = Math.max(40, maxChars);
  const tail = '… (more not shown)';
  let size = lines.join('\n').length;
  let truncated = false;
  outer: for (const section of sections) {
    for (const line of section) {
      if (size + 1 + line.length > limit - tail.length - 1) {
        truncated = true;
        break outer;
      }
      lines.push(line);
      size += 1 + line.length;
    }
  }
  if (truncated) lines.push(tail);
  const text = lines.join('\n');
  return text.length <= maxChars ? text : `${text.slice(0, Math.max(0, maxChars - 1))}…`;
}
