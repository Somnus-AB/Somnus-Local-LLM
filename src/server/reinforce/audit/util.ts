import path from 'node:path';
import type { AuditFinding, AuditKind, AuditSeverity } from '../../../shared/reinforce';
import { isAbortLike, abortError } from '../llm';

/** Shared helpers of the builder audit (SPEC-PHASE3.md §20). */

export type ChangeStatus = 'added' | 'modified' | 'deleted';

/** One file changed since the commit the iteration started from. */
export interface ChangedFile {
  /** workspace-relative, forward slashes */
  path: string;
  status: ChangeStatus;
  /** content at the start commit (null: added, or not readable) */
  before: string | null;
  /** content in the working tree now (null: deleted) */
  after: string | null;
}

export const EVIDENCE_MAX = 300;

export function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

/** Rethrows an abort (signal aborted or an abort-like error); anything else is swallowed by the caller. */
export function rethrowIfAbort(err: unknown, signal?: AbortSignal): void {
  if (signal?.aborted || isAbortLike(err)) throw abortError();
}

export function clip(text: string, max: number): string {
  const t = text.trim();
  return t.length <= max ? t : `${t.slice(0, max - 1)}…`;
}

export function oneLine(text: string): string {
  return text.replace(/\s+/g, ' ').trim();
}

export function finding(
  kind: AuditKind,
  severity: AuditSeverity,
  file: string | null,
  line: number | null,
  message: string,
  evidence: string | null,
  grounded = true,
): AuditFinding {
  return {
    kind,
    severity,
    file,
    line: line && line > 0 ? Math.floor(line) : null,
    message: clip(message, 600),
    evidence: evidence && evidence.trim() ? clip(evidence, EVIDENCE_MAX) : null,
    grounded,
  };
}

export function splitLines(text: string): string[] {
  return text.split(/\r?\n/);
}

/** 1-based line of a character index. */
export function lineOfIndex(text: string, index: number): number {
  let line = 1;
  for (let i = 0; i < index && i < text.length; i++) if (text.charCodeAt(i) === 10) line++;
  return line;
}

/**
 * Lines of `after` that are not in `before` (line-multiset difference, whitespace-insensitive, blank lines ignored),
 * with their 1-based line number in `after`. `before` null → every non-blank line is added.
 */
export function addedLines(before: string | null, after: string): { line: number; text: string }[] {
  const pool = new Map<string, number>();
  if (before) {
    for (const l of splitLines(before)) {
      const key = l.trim();
      if (key) pool.set(key, (pool.get(key) ?? 0) + 1);
    }
  }
  const out: { line: number; text: string }[] = [];
  splitLines(after).forEach((l, i) => {
    const key = l.trim();
    if (!key) return;
    const n = pool.get(key) ?? 0;
    if (n > 0) pool.set(key, n - 1);
    else out.push({ line: i + 1, text: l.replace(/\s+$/, '') });
  });
  return out;
}

export function toPosix(p: string): string {
  return p.replace(/\\/g, '/').replace(/^\.\//, '');
}

export function extOf(p: string): string {
  return path.posix.extname(toPosix(p)).toLowerCase();
}

export function baseName(p: string): string {
  return path.posix.basename(toPosix(p));
}

const LOCKFILES = new Set([
  'package-lock.json',
  'npm-shrinkwrap.json',
  'yarn.lock',
  'pnpm-lock.yaml',
  'bun.lockb',
  'bun.lock',
  'poetry.lock',
  'pipfile.lock',
  'pdm.lock',
  'uv.lock',
  'cargo.lock',
  'composer.lock',
  'gemfile.lock',
  'go.sum',
  'flake.lock',
  'packages.lock.json',
]);

export function isLockfile(p: string): boolean {
  return LOCKFILES.has(baseName(p).toLowerCase());
}

const CODE_EXT = new Set([
  '.py', '.pyw', '.js', '.mjs', '.cjs', '.jsx', '.ts', '.tsx', '.mts', '.cts', '.go', '.rs', '.java', '.kt', '.kts', '.cs', '.rb',
  '.php', '.c', '.h', '.cc', '.cpp', '.hpp', '.swift', '.scala', '.sh', '.bash', '.ps1', '.psm1', '.bat', '.cmd', '.vue', '.svelte',
  '.html', '.htm', '.css', '.scss', '.sass', '.less', '.lua', '.r', '.dart', '.ex', '.exs', '.sql',
]);
const DOC_EXT = new Set(['.md', '.markdown', '.rst', '.txt', '.adoc']);

export function isCodeFile(p: string): boolean {
  return CODE_EXT.has(extOf(p));
}

export function isDocFile(p: string): boolean {
  return DOC_EXT.has(extOf(p));
}

const TEST_DIRS = new Set(['tests', 'test', '__tests__', 'spec']);

/**
 * Test files: under tests/ test/ __tests__/ spec/, or named *.test.* *.spec.* test_*.py *_test.py *_test.go, plus the
 * LIVE harness tests (reward_test.*, env_smoke.*).
 */
export function isTestFile(p: string): boolean {
  const parts = toPosix(p).split('/').filter(Boolean);
  if (!parts.length) return false;
  const name = parts[parts.length - 1].toLowerCase();
  for (const dir of parts.slice(0, -1)) if (TEST_DIRS.has(dir.toLowerCase())) return true;
  return (
    /\.(?:test|spec)\.[a-z0-9]+$/.test(name) ||
    /^test_.*\.py$/.test(name) ||
    /_test\.(?:py|go)$/.test(name) ||
    /^(?:reward_test|env_smoke)\.[a-z0-9]+$/.test(name)
  );
}

/** Sort rank: source code first, then tests, then other files, docs last. */
export function rankOf(p: string): number {
  if (isTestFile(p)) return 1;
  if (isCodeFile(p)) return 0;
  if (isDocFile(p)) return 3;
  return 2;
}

export type Lang = 'python' | 'js' | 'go';

export function langOf(p: string): Lang | null {
  const ext = extOf(p);
  if (ext === '.py' || ext === '.pyw') return 'python';
  if (['.js', '.mjs', '.cjs', '.jsx', '.ts', '.tsx', '.mts', '.cts'].includes(ext)) return 'js';
  if (ext === '.go') return 'go';
  return null;
}

/**
 * Removes comments (string-aware, best effort) and keeps every newline, so line numbers stay valid. Python: `#` to end
 * of line; JS/TS/Go: `//` and block comments.
 */
export function stripComments(text: string, lang: Lang): string {
  let out = '';
  let i = 0;
  const n = text.length;
  let quote: string | null = null;
  let triple = false;
  while (i < n) {
    const ch = text[i];
    if (quote) {
      if (ch === '\\') {
        out += text.slice(i, i + 2);
        i += 2;
        continue;
      }
      if (ch === '\n' && !triple && quote !== '`') quote = null; // unterminated single-line string: resync at EOL
      else if (triple && text.startsWith(quote.repeat(3), i)) {
        out += quote.repeat(3);
        i += 3;
        quote = null;
        triple = false;
        continue;
      } else if (!triple && ch === quote) quote = null;
      out += ch;
      i++;
      continue;
    }
    if (lang === 'python') {
      if (ch === '#') {
        while (i < n && text[i] !== '\n') i++;
        continue;
      }
      if (ch === '"' || ch === "'") {
        if (text.startsWith(ch.repeat(3), i)) {
          quote = ch;
          triple = true;
          out += ch.repeat(3);
          i += 3;
          continue;
        }
        quote = ch;
      }
      out += ch;
      i++;
      continue;
    }
    if (ch === '/' && text[i + 1] === '/') {
      while (i < n && text[i] !== '\n') i++;
      continue;
    }
    if (ch === '/' && text[i + 1] === '*') {
      const end = text.indexOf('*/', i + 2);
      const stop = end < 0 ? n : end + 2;
      out += text.slice(i, stop).replace(/[^\n]/g, '');
      i = stop;
      continue;
    }
    if (ch === '"' || ch === "'" || ch === '`') quote = ch;
    out += ch;
    i++;
  }
  return out;
}

/** Runs `fn` over `items` with at most `limit` in flight. */
export async function mapLimit<T, R>(items: readonly T[], limit: number, fn: (item: T, index: number) => Promise<R>): Promise<R[]> {
  const out: R[] = new Array(items.length);
  let next = 0;
  const workers = Array.from({ length: Math.max(1, Math.min(limit, items.length)) }, async () => {
    for (;;) {
      const i = next++;
      if (i >= items.length) return;
      out[i] = await fn(items[i], i);
    }
  });
  await Promise.all(workers);
  return out;
}

/** Sentences / lines of a report. */
export function sentencesOf(text: string): string[] {
  return text
    .split(/\n+|(?<=[.!?])\s+(?=[A-Z0-9`"'(*-])/)
    .map((s) => s.trim())
    .filter(Boolean);
}
