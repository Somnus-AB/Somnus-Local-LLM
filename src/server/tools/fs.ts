import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import readline from 'node:readline';
import fg from 'fast-glob';
import { createTwoFilesPatch } from 'diff';
import type { ToolDisplay } from '../../shared/protocol';
import type { ToolContext, ToolDefinition, ToolResult } from './types';
import { DEFAULT_IGNORE_DIRS, isIgnoredDirName, resolveInWorkspace, splitAbsoluteGlob, toDisplayPath } from './paths';
import {
  argBool,
  argInt,
  argString,
  errorMessage,
  formatBytes,
  oneLine,
  throwIfAborted,
  truncateMiddle,
} from './shell';
import { checkSyntax } from '../reinforce/audit';

type Args = Record<string, unknown>;
type Encoding = 'utf8' | 'utf16le';

const IS_WIN = process.platform === 'win32';
const MAX_LINE_CHARS = 2000;
const DEFAULT_READ_LIMIT = 2000;
const BINARY_SNIFF_BYTES = 8000;
const STREAM_READ_THRESHOLD = 32 * 1024 * 1024;
const MAX_EDIT_BYTES = 32 * 1024 * 1024;
const GREP_MAX_FILE_BYTES = 2 * 1024 * 1024;
const GREP_MAX_LINE_CHARS = 400;
const LIST_CAP = 400;
const GLOB_CAP = 200;
const MAX_DISPLAY_DIFF_CHARS = 300_000;

function fail(content: string, display: ToolDisplay | null = null): ToolResult {
  return { content, isError: true, display };
}

function outputBudget(ctx: ToolContext): number {
  return Math.max(2000, (ctx.maxOutputChars || 40_000) - 200);
}

// ───────────────────────────── text helpers ─────────────────────────────

export function toLF(text: string): string {
  return text.includes('\r\n') ? text.replace(/\r\n/g, '\n') : text;
}

export function detectEol(text: string): '\n' | '\r\n' {
  let crlf = 0;
  let lf = 0;
  for (let i = text.indexOf('\n'); i !== -1; i = text.indexOf('\n', i + 1)) {
    if (i > 0 && text.charCodeAt(i - 1) === 13) crlf++;
    else lf++;
  }
  return crlf > lf ? '\r\n' : '\n';
}

function convertEol(text: string, eol: '\n' | '\r\n'): string {
  const lf = toLF(text);
  return eol === '\r\n' ? lf.replace(/\n/g, '\r\n') : lf;
}

function countLines(text: string): number {
  if (text === '') return 0;
  const lf = toLF(text);
  const n = lf.split('\n').length;
  return lf.endsWith('\n') ? n - 1 : n;
}

function splitLinesForDisplay(text: string): string[] {
  const lines = toLF(text).split('\n');
  if (lines.length > 1 && lines[lines.length - 1] === '') lines.pop();
  return lines;
}

function formatNumberedLine(n: number, line: string): string {
  const clipped =
    line.length > MAX_LINE_CHARS ? `${line.slice(0, MAX_LINE_CHARS)}… [line truncated: ${line.length} characters]` : line;
  return `${String(n).padStart(6)}\t${clipped}`;
}

function numberedSnippet(lines: string[], fromLine: number, toLine: number): string {
  const a = Math.max(1, fromLine);
  const b = Math.min(lines.length, toLine);
  const out: string[] = [];
  for (let i = a; i <= b; i++) out.push(formatNumberedLine(i, lines[i - 1]));
  return out.join('\n');
}

function lineNumberAt(text: string, index: number): number {
  let n = 1;
  for (let i = text.indexOf('\n'); i !== -1 && i < index; i = text.indexOf('\n', i + 1)) n++;
  return n;
}

interface TextFileData {
  text: string;
  bom: boolean;
  encoding: Encoding;
  eol: '\n' | '\r\n';
}

/** Decode a file buffer; null when it looks binary. Handles UTF-8 (with/without BOM) and UTF-16 LE with BOM. */
function decodeBuffer(buf: Buffer): TextFileData | null {
  if (buf.length >= 2 && buf[0] === 0xff && buf[1] === 0xfe) {
    const text = buf.subarray(2).toString('utf16le');
    return { text, bom: true, encoding: 'utf16le', eol: detectEol(text) };
  }
  if (buf.length >= 2 && buf[0] === 0xfe && buf[1] === 0xff) return null;
  if (buf.subarray(0, BINARY_SNIFF_BYTES).includes(0)) return null;
  const bom = buf.length >= 3 && buf[0] === 0xef && buf[1] === 0xbb && buf[2] === 0xbf;
  const text = (bom ? buf.subarray(3) : buf).toString('utf8');
  return { text, bom, encoding: 'utf8', eol: detectEol(text) };
}

function encodeText(text: string, bom: boolean, encoding: Encoding): Buffer {
  if (encoding === 'utf16le') {
    const body = Buffer.from(text, 'utf16le');
    return bom ? Buffer.concat([Buffer.from([0xff, 0xfe]), body]) : body;
  }
  const body = Buffer.from(text, 'utf8');
  return bom ? Buffer.concat([Buffer.from([0xef, 0xbb, 0xbf]), body]) : body;
}

function isNotFound(err: unknown): boolean {
  const code = (err as NodeJS.ErrnoException | null)?.code;
  return code === 'ENOENT' || code === 'ENOTDIR';
}

async function statOrNull(abs: string): Promise<fs.Stats | null> {
  try {
    return await fsp.stat(abs);
  } catch (err) {
    if (isNotFound(err)) return null;
    throw err;
  }
}

function writeErrorMessage(disp: string, err: unknown): string {
  const code = (err as NodeJS.ErrnoException | null)?.code;
  let hint = '';
  if (code === 'EBUSY' || code === 'EPERM' || code === 'EACCES') {
    hint = ' The file may be read-only, locked by another program (editor, running process, antivirus), or you lack permission.';
  }
  return `Error: could not write ${disp}: ${errorMessage(err)}.${hint}`;
}

// ───────────────────────────── similarity & suggestions ─────────────────────────────

function bigrams(s: string): Map<string, number> {
  const text = s.replace(/\s+/g, ' ').slice(0, 500);
  const map = new Map<string, number>();
  for (let i = 0; i < text.length - 1; i++) {
    const g = text.slice(i, i + 2);
    map.set(g, (map.get(g) ?? 0) + 1);
  }
  return map;
}

function diceFromGrams(a: Map<string, number>, b: Map<string, number>, rawA: string, rawB: string): number {
  if (rawA === rawB) return 1;
  if (a.size === 0 || b.size === 0) return rawA.trim() === rawB.trim() ? 1 : 0;
  let inter = 0;
  let totalA = 0;
  let totalB = 0;
  for (const v of a.values()) totalA += v;
  for (const v of b.values()) totalB += v;
  const [small, large] = a.size <= b.size ? [a, b] : [b, a];
  for (const [g, count] of small) {
    const other = large.get(g);
    if (other) inter += Math.min(count, other);
  }
  return (2 * inter) / (totalA + totalB);
}

function nameSimilarity(wanted: string, candidate: string): number {
  const a = wanted.toLowerCase();
  const b = candidate.toLowerCase();
  if (a === b) return 1;
  const stem = (s: string) => s.replace(/\.[^.]*$/, '');
  if (stem(a) && stem(a) === stem(b)) return 0.9;
  if (a.length >= 3 && b.length >= 3 && (a.includes(b) || b.includes(a))) return 0.7;
  return diceFromGrams(bigrams(a), bigrams(b), a, b);
}

function ignoreGlobsFor(pattern: string): string[] {
  const segments = pattern.split('/');
  return DEFAULT_IGNORE_DIRS.filter((d) => !segments.includes(d)).map((d) => `**/${d}/**`);
}

function withTimeout<T>(promise: Promise<T>, ms: number): Promise<T | null> {
  return new Promise<T | null>((resolve) => {
    const timer = setTimeout(() => resolve(null), ms);
    promise.then(
      (value) => {
        clearTimeout(timer);
        resolve(value);
      },
      () => {
        clearTimeout(timer);
        resolve(null);
      },
    );
  });
}

async function similarPathSuggestions(abs: string, ctx: ToolContext): Promise<string[]> {
  const results: string[] = [];
  const seen = new Set<string>();
  const add = (p: string) => {
    const key = IS_WIN ? p.toLowerCase() : p;
    if (seen.has(key) || results.length >= 5) return;
    seen.add(key);
    results.push(p);
  };
  const dir = path.dirname(abs);
  const base = path.basename(abs);
  try {
    const entries = await fsp.readdir(dir, { withFileTypes: true });
    entries
      .map((e) => ({ e, score: nameSimilarity(base, e.name) }))
      .filter((x) => x.score >= 0.5)
      .sort((x, y) => y.score - x.score)
      .slice(0, 5)
      .forEach(({ e }) => add(toDisplayPath(ctx.workspace, path.join(dir, e.name)) + (e.isDirectory() ? '/' : '')));
  } catch {
    /* parent directory missing */
  }
  if (results.length < 5 && ctx.workspace && base) {
    const found = await withTimeout(
      fg(`**/${fg.escapePath(base)}`, {
        cwd: ctx.workspace,
        dot: true,
        onlyFiles: false,
        ignore: ignoreGlobsFor(''),
        deep: 12,
        suppressErrors: true,
        caseSensitiveMatch: false,
        followSymbolicLinks: false,
      }),
      2000,
    );
    for (const rel of (found ?? []).slice(0, 10)) add(toDisplayPath(ctx.workspace, path.join(ctx.workspace, rel)));
  }
  return results;
}

async function notFoundMessage(kind: 'File' | 'Directory' | 'Path', abs: string, ctx: ToolContext, given: string): Promise<string> {
  const disp = toDisplayPath(ctx.workspace, abs);
  let msg = `Error: ${kind.toLowerCase() === 'path' ? 'path' : kind.toLowerCase()} not found: ${disp}`;
  const parent = path.dirname(abs);
  if (!fs.existsSync(parent)) msg += ` (its directory ${toDisplayPath(ctx.workspace, parent)} does not exist either)`;
  msg += '.';
  const suggestions = await similarPathSuggestions(abs, ctx);
  if (suggestions.length) {
    msg += `\nDid you mean:\n${suggestions.map((s) => `  ${s}`).join('\n')}`;
  } else {
    msg += '\nUse list_directory or glob to find the right path.';
    if (!path.isAbsolute(given)) msg += ` Relative paths are resolved against the project root (${ctx.workspace}).`;
  }
  return msg;
}

// ───────────────────────────── diff ─────────────────────────────

function wholeFileDiff(displayPath: string, a: string, b: string): string {
  const al = a === '' ? [] : a.replace(/\n$/, '').split('\n');
  const bl = b === '' ? [] : b.replace(/\n$/, '').split('\n');
  const lines = [
    `--- ${displayPath}`,
    `+++ ${displayPath}`,
    `@@ -${al.length ? 1 : 0},${al.length} +${bl.length ? 1 : 0},${bl.length} @@`,
    ...al.map((l) => `-${l}`),
    ...bl.map((l) => `+${l}`),
  ];
  return lines.join('\n') + '\n';
}

export function makeDiff(displayPath: string, oldText: string, newText: string): { diff: string; added: number; removed: number } {
  const a = toLF(oldText);
  const b = toLF(newText);
  let diff: string | undefined;
  try {
    diff = createTwoFilesPatch(displayPath, displayPath, a, b, undefined, undefined, { context: 3, timeout: 3000 });
  } catch {
    diff = undefined;
  }
  if (diff === undefined) diff = wholeFileDiff(displayPath, a, b);
  let added = 0;
  let removed = 0;
  let inHunks = false;
  for (const line of diff.split('\n')) {
    if (line.startsWith('@@')) {
      inHunks = true;
      continue;
    }
    if (!inHunks) continue;
    if (line.startsWith('+')) added++;
    else if (line.startsWith('-')) removed++;
  }
  if (diff.length > MAX_DISPLAY_DIFF_CHARS) {
    const cut = diff.lastIndexOf('\n', MAX_DISPLAY_DIFF_CHARS);
    diff = diff.slice(0, cut > 0 ? cut + 1 : MAX_DISPLAY_DIFF_CHARS);
  }
  return { diff, added, removed };
}

// ───────────────────────────── read_file ─────────────────────────────

function resolveStartLine(offset: number, total: number): number {
  if (offset < 0) return Math.max(1, total + offset + 1);
  return Math.max(1, offset);
}

function renderRead(
  disp: string,
  getLine: (lineNo: number) => string,
  start: number,
  requestedEnd: number,
  total: number,
  ctx: ToolContext,
): ToolResult {
  const budget = outputBudget(ctx);
  const out: string[] = [];
  let used = 0;
  let last = start - 1;
  for (let i = start; i <= requestedEnd; i++) {
    const line = formatNumberedLine(i, getLine(i));
    if (out.length > 0 && used + line.length + 1 > budget) break;
    out.push(line);
    used += line.length + 1;
    last = i;
  }
  let content = out.join('\n');
  if (start > 1 || last < total) {
    const how = last < total ? `use offset=${last + 1} to read more` : 'use offset/limit to read a specific part';
    content += `\n\n(showing lines ${start}-${last} of ${total} — ${how})`;
  }
  return { content, display: { kind: 'read', path: disp, startLine: start, endLine: last, totalLines: total } };
}

async function readLargeFile(abs: string, disp: string, offset: number, limit: number, ctx: ToolContext): Promise<ToolResult> {
  const handle = await fsp.open(abs, 'r');
  try {
    const sniff = Buffer.alloc(BINARY_SNIFF_BYTES);
    const { bytesRead } = await handle.read(sniff, 0, BINARY_SNIFF_BYTES, 0);
    if (sniff.subarray(0, bytesRead).includes(0)) {
      return fail(`Error: ${disp} appears to be a binary file; read_file only reads text files.`);
    }
  } finally {
    await handle.close();
  }
  const scan = async (collect: (lineNo: number, line: string) => boolean): Promise<number> => {
    const stream = fs.createReadStream(abs, { encoding: 'utf8' });
    const rl = readline.createInterface({ input: stream, crlfDelay: Infinity });
    let n = 0;
    try {
      for await (const raw of rl) {
        n++;
        const line = n === 1 ? raw.replace(/^﻿/, '') : raw;
        if (!collect(n, line)) break;
        if (n % 5000 === 0) throwIfAborted(ctx.signal);
      }
    } finally {
      rl.close();
      stream.destroy();
    }
    return n;
  };
  let total = -1;
  if (offset < 0) total = await scan(() => true);
  const window = new Map<number, string>();
  let start = total >= 0 ? resolveStartLine(offset, total) : resolveStartLine(offset, 0);
  let end = start + limit - 1;
  const counted = await scan((n, line) => {
    if (n >= start && n <= end) window.set(n, line);
    return true;
  });
  total = counted;
  if (total === 0) return { content: '(file is empty)', display: { kind: 'read', path: disp, startLine: 0, endLine: 0, totalLines: 0 } };
  if (start > total) return fail(`Error: offset ${offset} is past the end of ${disp} (${total} lines).`);
  end = Math.min(end, total);
  start = Math.max(1, start);
  return renderRead(disp, (n) => window.get(n) ?? '', start, end, total, ctx);
}

export const readFileTool: ToolDefinition<Args> = {
  name: 'read_file',
  description:
    'Read a text file. Returns numbered lines like `cat -n` (the line numbers are NOT part of the file). ' +
    'Returns up to 2000 lines per call; use offset/limit to page through longer files. Always read a file before editing it.',
  parameters: {
    type: 'object',
    properties: {
      path: { type: 'string', description: 'File path relative to the project root (e.g. "src/index.ts") or absolute.' },
      offset: { type: 'integer', description: '1-based line number to start reading from (default 1).' },
      limit: { type: 'integer', description: 'Maximum number of lines to return (default 2000).' },
    },
    required: ['path'],
  },
  permission: 'read',
  allowedInPlanMode: true,
  describe: (args) => `Read ${oneLine(args?.path ?? '')}`,
  async execute(args, ctx): Promise<ToolResult> {
    const given = (argString(args.path) ?? '').trim();
    if (!given) return fail('Error: "path" is required, e.g. {"path": "src/index.ts"}.');
    const abs = resolveInWorkspace(ctx.workspace, given);
    const disp = toDisplayPath(ctx.workspace, abs);
    let st: fs.Stats | null;
    try {
      st = await statOrNull(abs);
    } catch (err) {
      return fail(`Error: cannot access ${disp}: ${errorMessage(err)}`);
    }
    if (!st) return fail(await notFoundMessage('File', abs, ctx, given));
    if (st.isDirectory()) return fail(`Error: ${disp} is a directory, not a file. Use list_directory to see its contents.`);
    const limit = argInt(args.limit, DEFAULT_READ_LIMIT, 1, 1_000_000);
    const offset = argInt(args.offset, 1, -1_000_000_000, 1_000_000_000);

    try {
      if (st.size > STREAM_READ_THRESHOLD) return await readLargeFile(abs, disp, offset, limit, ctx);
      const data = decodeBuffer(await fsp.readFile(abs));
      if (!data) {
        return fail(`Error: ${disp} appears to be a binary file (${formatBytes(st.size)}); read_file only reads text files.`);
      }
      if (data.text.length === 0) {
        return { content: '(file is empty)', display: { kind: 'read', path: disp, startLine: 0, endLine: 0, totalLines: 0 } };
      }
      const lines = splitLinesForDisplay(data.text);
      const total = lines.length;
      const start = resolveStartLine(offset, total);
      if (start > total) return fail(`Error: offset ${offset} is past the end of ${disp} (${total} lines).`);
      const end = Math.min(total, start + limit - 1);
      return renderRead(disp, (n) => lines[n - 1], start, end, total, ctx);
    } catch (err) {
      if ((err as Error)?.name === 'AbortError') throw err;
      return fail(`Error: could not read ${disp}: ${errorMessage(err)}`);
    }
  },
};

// ───────────────────────────── write_file ─────────────────────────────

interface FileChangePlan {
  abs: string;
  disp: string;
  created: boolean;
  oldText: string;
  newText: string;
  bom: boolean;
  encoding: Encoding;
  notes: string[];
  occurrences: number;
  firstLine: number;
  lastLine: number;
}

async function planWrite(args: Args, ctx: ToolContext): Promise<FileChangePlan | { error: string }> {
  const given = (argString(args.path) ?? '').trim();
  if (!given) return { error: 'Error: "path" is required, e.g. {"path": "src/app.ts", "content": "..."}.' };
  let content: string;
  if (typeof args.content === 'string') content = args.content;
  else if (args.content === undefined || args.content === null) {
    return { error: 'Error: "content" is required (the complete file content as a string).' };
  } else if (typeof args.content === 'object') content = JSON.stringify(args.content, null, 2) + '\n';
  else content = String(args.content);

  const abs = resolveInWorkspace(ctx.workspace, given);
  const disp = toDisplayPath(ctx.workspace, abs);
  let st: fs.Stats | null;
  try {
    st = await statOrNull(abs);
  } catch (err) {
    return { error: `Error: cannot access ${disp}: ${errorMessage(err)}` };
  }
  if (st?.isDirectory()) return { error: `Error: ${disp} is a directory; write_file needs a file path.` };
  if (!st) {
    return {
      abs,
      disp,
      created: true,
      oldText: '',
      newText: content,
      bom: false,
      encoding: 'utf8',
      notes: [],
      occurrences: 1,
      firstLine: 1,
      lastLine: Math.max(1, countLines(content)),
    };
  }
  if (st.size > MAX_EDIT_BYTES) return { error: `Error: ${disp} is too large to rewrite (${formatBytes(st.size)}).` };
  const data = decodeBuffer(await fsp.readFile(abs));
  if (!data) return { error: `Error: ${disp} is a binary file; refusing to overwrite it with text.` };
  const newText = data.text.includes('\n') ? convertEol(content, data.eol) : content;
  return {
    abs,
    disp,
    created: false,
    oldText: data.text,
    newText,
    bom: data.bom,
    encoding: data.encoding,
    notes: [],
    occurrences: 1,
    firstLine: 1,
    lastLine: Math.max(1, countLines(newText)),
  };
}

/**
 * SPEC-PHASE3.md §20: a quick syntax check of the file just written (Python, JavaScript, JSON …) so the model sees a
 * broken file right away instead of at the next run. '' when the file parses, has no checker, or the check fails to run.
 */
export async function syntaxNote(abs: string, ctx: Pick<ToolContext, 'workspace' | 'signal'>): Promise<string> {
  try {
    const res = await checkSyntax(abs, { workspace: ctx.workspace, signal: ctx.signal, timeoutMs: 15_000 });
    if (!res || res.ok) return '';
    return `\n\nSyntax check FAILED${res.line ? ` at line ${res.line}` : ''}: ${res.message.trim().slice(0, 600)}\nFix this before you continue — the file does not run as it is.`;
  } catch {
    return '';
  }
}

async function applyPlan(plan: FileChangePlan): Promise<string | null> {
  try {
    await fsp.mkdir(path.dirname(plan.abs), { recursive: true });
    await fsp.writeFile(plan.abs, encodeText(plan.newText, plan.bom, plan.encoding));
    return null;
  } catch (err) {
    return writeErrorMessage(plan.disp, err);
  }
}

function diffDisplay(plan: FileChangePlan): { display: ToolDisplay; added: number; removed: number } {
  const d = makeDiff(plan.disp, plan.oldText, plan.newText);
  return {
    display: { kind: 'diff', path: plan.disp, diff: d.diff, added: d.added, removed: d.removed, created: plan.created },
    added: d.added,
    removed: d.removed,
  };
}

export const writeFileTool: ToolDefinition<Args> = {
  name: 'write_file',
  description:
    'Create a new file, or completely replace the content of an existing file. Parent directories are created automatically. ' +
    'To change part of an existing file, prefer edit_file. The line endings and BOM of an existing file are preserved.',
  parameters: {
    type: 'object',
    properties: {
      path: { type: 'string', description: 'File path relative to the project root (e.g. "src/utils/math.ts") or absolute.' },
      content: { type: 'string', description: 'The complete new content of the file.' },
    },
    required: ['path', 'content'],
  },
  permission: 'edit',
  allowedInPlanMode: false,
  describe: (args) => `Write ${oneLine(args?.path ?? '')}`,
  async preview(args, ctx) {
    const plan = await planWrite(args, ctx);
    if ('error' in plan) return null;
    return diffDisplay(plan).display;
  },
  async execute(args, ctx): Promise<ToolResult> {
    const plan = await planWrite(args, ctx);
    if ('error' in plan) return fail(plan.error);
    if (!plan.created && plan.oldText === plan.newText) {
      return { content: `No changes: ${plan.disp} already has exactly this content.`, display: null };
    }
    const { display, added, removed } = diffDisplay(plan);
    const writeError = await applyPlan(plan);
    if (writeError) return fail(writeError);
    const content = plan.created
      ? `Created ${plan.disp} (${countLines(plan.newText)} lines)`
      : `Updated ${plan.disp} (+${added} −${removed} lines)`;
    return { content: content + (await syntaxNote(plan.abs, ctx)), display };
  },
};

// ───────────────────────────── edit_file ─────────────────────────────

interface EditRange {
  start: number;
  end: number;
  replacement: string;
}

type MatchMode = 'exact' | 'line-endings' | 'trailing-whitespace' | 'indentation';

function findAllExact(haystack: string, needle: string): number[] {
  const out: number[] = [];
  if (!needle) return out;
  for (let i = haystack.indexOf(needle); i !== -1; i = haystack.indexOf(needle, i + needle.length)) out.push(i);
  return out;
}

/** LF-normalized text plus a map from normalized offsets to raw offsets (a CRLF's "\n" maps to its "\r"). */
function lfIndexMap(raw: string): { norm: string; map: Int32Array } {
  const map = new Int32Array(raw.length + 1);
  const parts: string[] = [];
  let j = 0;
  let segStart = 0;
  for (let i = 0; i < raw.length; i++) {
    if (raw.charCodeAt(i) === 13 && raw.charCodeAt(i + 1) === 10) {
      parts.push(raw.slice(segStart, i));
      map[j++] = i;
      i++;
      segStart = i;
      continue;
    }
    map[j++] = i;
  }
  parts.push(raw.slice(segStart));
  map[j] = raw.length;
  return { norm: parts.join(''), map };
}

interface LineSpan {
  start: number;
  end: number;
  next: number;
}

function lineSpans(raw: string): LineSpan[] {
  const spans: LineSpan[] = [];
  let start = 0;
  for (;;) {
    const nl = raw.indexOf('\n', start);
    if (nl === -1) {
      spans.push({ start, end: raw.length, next: raw.length });
      break;
    }
    const end = nl > start && raw.charCodeAt(nl - 1) === 13 ? nl - 1 : nl;
    spans.push({ start, end, next: nl + 1 });
    start = nl + 1;
  }
  return spans;
}

function leadingWhitespace(s: string): string {
  return /^[ \t]*/.exec(s)?.[0] ?? '';
}

function reindent(newLF: string, oldLines: string[], fileLine: (k: number) => string): string {
  const k0 = oldLines.findIndex((l) => l.trim() !== '');
  if (k0 === -1) return newLF;
  const oldIndent = leadingWhitespace(oldLines[k0]);
  const fileIndent = leadingWhitespace(fileLine(k0));
  if (oldIndent === fileIndent) return newLF;
  const spacesOnly = !/\t/.test(oldIndent + fileIndent);
  return newLF
    .split('\n')
    .map((line) => {
      if (line.trim() === '') return line;
      const indent = leadingWhitespace(line);
      if (spacesOnly && !indent.includes('\t')) {
        const width = Math.max(0, indent.length + fileIndent.length - oldIndent.length);
        return ' '.repeat(width) + line.slice(indent.length);
      }
      if (line.startsWith(oldIndent)) return fileIndent + line.slice(oldIndent.length);
      return line;
    })
    .join('\n');
}

function fuzzyRanges(raw: string, oldStr: string, newStr: string, eol: '\n' | '\r\n', level: 'trailing-whitespace' | 'indentation'): EditRange[] {
  let oldLF = toLF(oldStr);
  let trailingNewline = false;
  if (oldLF.endsWith('\n')) {
    oldLF = oldLF.slice(0, -1);
    trailingNewline = true;
  }
  const oldLines = oldLF.split('\n');
  if (oldLines.every((l) => l.trim() === '')) return [];
  const norm = level === 'trailing-whitespace' ? (s: string) => s.replace(/\s+$/, '') : (s: string) => s.trim();
  const target = oldLines.map(norm);
  const spans = lineSpans(raw);
  const cache: (string | undefined)[] = new Array(spans.length);
  const fileNorm = (i: number): string => (cache[i] ??= norm(raw.slice(spans[i].start, spans[i].end)));
  const m = target.length;
  const ranges: EditRange[] = [];
  for (let i = 0; i + m <= spans.length; ) {
    let ok = true;
    for (let k = 0; k < m; k++) {
      if (fileNorm(i + k) !== target[k]) {
        ok = false;
        break;
      }
    }
    if (!ok) {
      i++;
      continue;
    }
    const first = spans[i];
    const last = spans[i + m - 1];
    let replacement = toLF(newStr);
    if (level === 'indentation') {
      const base = i;
      replacement = reindent(replacement, oldLines, (k) => raw.slice(spans[base + k].start, spans[base + k].end));
    }
    ranges.push({ start: first.start, end: trailingNewline ? last.next : last.end, replacement: convertEol(replacement, eol) });
    i += m;
  }
  return ranges;
}

function findRanges(raw: string, oldStr: string, newStr: string, eol: '\n' | '\r\n'): { ranges: EditRange[]; mode: MatchMode } {
  const replacement = convertEol(newStr, eol);
  const exact = findAllExact(raw, oldStr);
  if (exact.length) {
    return { ranges: exact.map((start) => ({ start, end: start + oldStr.length, replacement })), mode: 'exact' };
  }
  if (raw.includes('\r') || oldStr.includes('\r')) {
    const { norm, map } = lfIndexMap(raw);
    const oldLF = toLF(oldStr);
    const hits = findAllExact(norm, oldLF);
    if (hits.length) {
      return {
        ranges: hits.map((h) => ({ start: map[h], end: map[h + oldLF.length], replacement })),
        mode: 'line-endings',
      };
    }
  }
  const trailing = fuzzyRanges(raw, oldStr, newStr, eol, 'trailing-whitespace');
  if (trailing.length) return { ranges: trailing, mode: 'trailing-whitespace' };
  const indentation = fuzzyRanges(raw, oldStr, newStr, eol, 'indentation');
  if (indentation.length) return { ranges: indentation, mode: 'indentation' };
  return { ranges: [], mode: 'exact' };
}

const LINE_NUMBER_PREFIX = /^ *\d+\t/;

function stripLineNumberPrefixes(s: string): string | null {
  const lines = toLF(s).split('\n');
  const nonEmpty = lines.filter((l) => l !== '');
  if (!nonEmpty.length || !nonEmpty.every((l) => LINE_NUMBER_PREFIX.test(l))) return null;
  return lines.map((l) => l.replace(LINE_NUMBER_PREFIX, '')).join('\n');
}

function mostSimilarRegion(raw: string, oldStr: string): { line: number; length: number; score: number } | null {
  const fileLines = toLF(raw).split('\n');
  const window = toLF(oldStr)
    .replace(/\n$/, '')
    .split('\n')
    .slice(0, 8)
    .map((l) => l.trim());
  const k0 = window.findIndex((l) => l !== '');
  if (k0 === -1) return null;
  const windowGrams = window.map(bigrams);
  const anchorGrams = windowGrams[k0];
  const anchor = window[k0];
  // 1) shortlist lines similar to the first non-empty line of old_string
  const candidates: { i: number; score: number }[] = [];
  for (let j = 0; j < fileLines.length; j++) {
    const line = fileLines[j].trim();
    if (!line) continue;
    const score = diceFromGrams(anchorGrams, bigrams(line), anchor, line);
    if (score <= 0.2) continue;
    candidates.push({ i: j - k0, score });
  }
  candidates.sort((a, b) => b.score - a.score);
  // 2) score whole windows for the best candidates
  let best: { line: number; score: number } | null = null;
  for (const c of candidates.slice(0, 60)) {
    if (c.i < 0) continue;
    let total = 0;
    for (let k = 0; k < window.length; k++) {
      const fileLine = (fileLines[c.i + k] ?? '').trim();
      const want = window[k];
      total += want === '' && fileLine === '' ? 1 : diceFromGrams(windowGrams[k], bigrams(fileLine), want, fileLine);
    }
    const score = total / window.length;
    if (!best || score > best.score) best = { line: c.i + 1, score };
  }
  if (!best || best.score < 0.3) return null;
  return { line: best.line, length: window.length, score: best.score };
}

function notFoundInFileMessage(disp: string, raw: string, oldStr: string): string {
  let msg =
    `Error: old_string was not found in ${disp}. It must match the file exactly, including whitespace, indentation and line breaks ` +
    `(and without the line-number prefixes that read_file shows).`;
  const region = mostSimilarRegion(raw, oldStr);
  if (region) {
    const lines = splitLinesForDisplay(raw);
    const from = Math.max(1, region.line - 4);
    const to = Math.min(lines.length, region.line + region.length - 1 + 4);
    msg += `\n\nThe most similar region is around line ${region.line} (lines ${from}-${to}):\n${numberedSnippet(lines, from, to)}`;
    msg += '\n\nCopy the exact text from the file into old_string and try again.';
  } else {
    msg += '\nNothing similar was found. Use read_file to see the current content of the file.';
  }
  return msg;
}

function formatLineList(numbers: number[]): string {
  const shown = numbers.slice(0, 20).join(', ');
  return numbers.length > 20 ? `${shown}, …` : shown;
}

async function planEdit(args: Args, ctx: ToolContext): Promise<FileChangePlan | { error: string }> {
  const given = (argString(args.path) ?? '').trim();
  if (!given) return { error: 'Error: "path" is required.' };
  const oldStr = argString(args.old_string);
  const newStr = argString(args.new_string);
  if (oldStr === undefined) return { error: 'Error: "old_string" is required (use "" to create a new file).' };
  if (newStr === undefined) return { error: 'Error: "new_string" is required (use "" to delete the matched text).' };
  const replaceAll = argBool(args.replace_all, false);
  const abs = resolveInWorkspace(ctx.workspace, given);
  const disp = toDisplayPath(ctx.workspace, abs);
  if (oldStr === newStr) {
    return { error: `Error: old_string and new_string are identical, so there is nothing to change in ${disp}.` };
  }

  let st: fs.Stats | null;
  try {
    st = await statOrNull(abs);
  } catch (err) {
    return { error: `Error: cannot access ${disp}: ${errorMessage(err)}` };
  }
  if (!st) {
    if (oldStr === '') {
      return {
        abs,
        disp,
        created: true,
        oldText: '',
        newText: newStr,
        bom: false,
        encoding: 'utf8',
        notes: [],
        occurrences: 1,
        firstLine: 1,
        lastLine: Math.max(1, countLines(newStr)),
      };
    }
    return {
      error:
        (await notFoundMessage('File', abs, ctx, given)) +
        '\nTo create a new file, use write_file (or edit_file with an empty old_string).',
    };
  }
  if (st.isDirectory()) return { error: `Error: ${disp} is a directory, not a file.` };
  if (st.size > MAX_EDIT_BYTES) return { error: `Error: ${disp} is too large to edit (${formatBytes(st.size)}).` };
  const data = decodeBuffer(await fsp.readFile(abs));
  if (!data) return { error: `Error: ${disp} appears to be a binary file and can't be edited as text.` };
  const raw = data.text;

  if (oldStr === '') {
    if (raw.trim() === '') {
      return {
        abs,
        disp,
        created: false,
        oldText: raw,
        newText: newStr,
        bom: data.bom,
        encoding: data.encoding,
        notes: [],
        occurrences: 1,
        firstLine: 1,
        lastLine: Math.max(1, countLines(newStr)),
      };
    }
    return {
      error:
        `Error: old_string is empty, but ${disp} already has content (${countLines(raw)} lines). ` +
        'To insert text, use an existing nearby line as old_string and repeat it in new_string together with the new text. To replace the whole file, use write_file.',
    };
  }

  const eol = data.eol;
  const notes: string[] = [];
  let { ranges, mode } = findRanges(raw, oldStr, newStr, eol);
  if (!ranges.length) {
    const strippedOld = stripLineNumberPrefixes(oldStr);
    if (strippedOld !== null && strippedOld !== '') {
      const strippedNew = stripLineNumberPrefixes(newStr) ?? newStr;
      const retry = findRanges(raw, strippedOld, strippedNew, eol);
      if (retry.ranges.length) {
        ranges = retry.ranges;
        mode = retry.mode;
        notes.push('Note: removed read_file line-number prefixes from old_string/new_string before matching.');
      }
    }
  }
  if (!ranges.length) return { error: notFoundInFileMessage(disp, raw, oldStr) };
  if (ranges.length > 1 && !replaceAll) {
    const lineNumbers = ranges.map((r) => lineNumberAt(raw, r.start));
    return {
      error:
        `Error: found ${ranges.length} matches of old_string in ${disp} (at lines ${formatLineList(lineNumbers)}). ` +
        'Include more surrounding lines in old_string so it matches exactly one place, or set replace_all to true to replace every occurrence.',
    };
  }
  if (mode === 'trailing-whitespace') notes.push('Note: old_string matched after ignoring trailing whitespace differences.');
  if (mode === 'indentation') {
    notes.push(
      'Note: old_string only matched after ignoring indentation; new_string was re-indented to fit the file. Check the updated region below.',
    );
  }

  let out = '';
  let last = 0;
  let firstStart = -1;
  let firstEnd = -1;
  for (const r of ranges) {
    out += raw.slice(last, r.start);
    if (firstStart < 0) {
      firstStart = out.length;
      firstEnd = out.length + r.replacement.length;
    }
    out += r.replacement;
    last = r.end;
  }
  out += raw.slice(last);
  const firstLine = lineNumberAt(out, firstStart);
  const lastLine = firstEnd > firstStart ? lineNumberAt(out, firstEnd - 1) : firstLine;
  return {
    abs,
    disp,
    created: false,
    oldText: raw,
    newText: out,
    bom: data.bom,
    encoding: data.encoding,
    notes,
    occurrences: ranges.length,
    firstLine,
    lastLine,
  };
}

export const editFileTool: ToolDefinition<Args> = {
  name: 'edit_file',
  description:
    'Replace text in an existing file. old_string must match the file content exactly — every space, tab, indentation level and line break — ' +
    'and must occur only once (include enough surrounding lines to make it unique), unless replace_all is true. ' +
    "Never include read_file's line-number prefixes. Read the file first. " +
    'Example: {"path": "src/server.js", "old_string": "const port = 3000;", "new_string": "const port = process.env.PORT || 3000;"}. ' +
    'An empty old_string creates a new file.',
  parameters: {
    type: 'object',
    properties: {
      path: { type: 'string', description: 'File path relative to the project root or absolute.' },
      old_string: { type: 'string', description: 'Exact existing text to replace (copied from the file, including indentation).' },
      new_string: { type: 'string', description: 'The replacement text (use "" to delete old_string).' },
      replace_all: { type: 'boolean', description: 'Replace every occurrence of old_string instead of requiring exactly one (default false).' },
    },
    required: ['path', 'old_string', 'new_string'],
  },
  permission: 'edit',
  allowedInPlanMode: false,
  describe: (args) => `Edit ${oneLine(args?.path ?? '')}`,
  async preview(args, ctx) {
    const plan = await planEdit(args, ctx);
    if ('error' in plan) return null;
    return diffDisplay(plan).display;
  },
  async execute(args, ctx): Promise<ToolResult> {
    const plan = await planEdit(args, ctx);
    if ('error' in plan) return fail(plan.error);
    const { display, added, removed } = diffDisplay(plan);
    const writeError = await applyPlan(plan);
    if (writeError) return fail(writeError);
    const note = await syntaxNote(plan.abs, ctx);
    if (plan.created) return { content: `Created ${plan.disp} (${countLines(plan.newText)} lines)${note}`, display };
    const lines = splitLinesForDisplay(plan.newText);
    const from = Math.max(1, plan.firstLine - 3);
    const to = Math.min(lines.length, plan.lastLine + 3, from + 80);
    const occurrences = plan.occurrences === 1 ? '1 occurrence' : `${plan.occurrences} occurrences`;
    const parts = [`Edited ${plan.disp}: replaced ${occurrences} (+${added} −${removed} lines).`, ...plan.notes];
    if (lines.length > 0 && plan.newText !== '') {
      parts.push(
        `${plan.occurrences > 1 ? 'First updated region' : 'Updated region'} (lines ${from}-${to}):\n${numberedSnippet(lines, from, to)}`,
      );
    }
    return { content: parts.join('\n') + note, display };
  },
};

// ───────────────────────────── list_directory ─────────────────────────────

interface TreeNode {
  name: string;
  abs: string;
  isDir: boolean;
  note?: string;
  children?: TreeNode[];
  itemCount?: number;
}

async function readDirSorted(abs: string): Promise<TreeNode[]> {
  const entries = await fsp.readdir(abs, { withFileTypes: true });
  const nodes = await Promise.all(
    entries.map(async (e): Promise<TreeNode> => {
      const full = path.join(abs, e.name);
      let isDir = e.isDirectory();
      let note: string | undefined;
      if (e.isSymbolicLink()) {
        try {
          isDir = (await fsp.stat(full)).isDirectory();
          if (isDir) note = 'symlink';
        } catch {
          note = 'broken link';
        }
      }
      return { name: e.name, abs: full, isDir, note };
    }),
  );
  nodes.sort((a, b) => {
    if (a.isDir !== b.isDir) return a.isDir ? -1 : 1;
    const cmp = a.name.localeCompare(b.name, undefined, { sensitivity: 'base', numeric: true });
    return cmp !== 0 ? cmp : a.name < b.name ? -1 : a.name > b.name ? 1 : 0;
  });
  return nodes;
}

async function buildTree(rootAbs: string, depth: number, signal: AbortSignal): Promise<{ nodes: TreeNode[]; count: number; truncated: boolean }> {
  let count = 0;
  let truncated = false;
  const take = (nodes: TreeNode[]): TreeNode[] => {
    if (count + nodes.length > LIST_CAP) {
      truncated = true;
      const keep = Math.max(0, LIST_CAP - count);
      count += keep;
      return nodes.slice(0, keep);
    }
    count += nodes.length;
    return nodes;
  };
  const top = take(await readDirSorted(rootAbs));
  let level = top;
  for (let d = 2; d <= depth && !truncated; d++) {
    throwIfAborted(signal);
    const next: TreeNode[] = [];
    for (const node of level) {
      if (truncated) break;
      if (!node.isDir || node.note || isIgnoredDirName(node.name)) continue;
      let kids: TreeNode[];
      try {
        kids = await readDirSorted(node.abs);
      } catch {
        node.note = 'unreadable';
        continue;
      }
      node.children = take(kids);
      if (node.children.length < kids.length) node.note = `${kids.length - node.children.length} more not shown`;
      next.push(...node.children);
    }
    level = next;
  }
  if (!truncated) {
    // directories at the depth limit: show how many items they contain
    for (const node of level) {
      if (!node.isDir || node.note || node.children || isIgnoredDirName(node.name)) continue;
      try {
        node.itemCount = (await fsp.readdir(node.abs)).length;
      } catch {
        node.note = 'unreadable';
      }
    }
  }
  return { nodes: top, count, truncated };
}

function renderTree(nodes: TreeNode[], indent: string, out: string[]): void {
  for (const n of nodes) {
    if (n.isDir) {
      let label = `${indent}${n.name}/`;
      if (isIgnoredDirName(n.name) && !n.note) label += ' (ignored)';
      else if (n.note) label += ` (${n.note})`;
      else if (n.children && n.children.length === 0) label += ' (empty)';
      else if (n.itemCount !== undefined) label += n.itemCount === 0 ? ' (empty)' : ` (${n.itemCount} items)`;
      out.push(label);
      if (n.children) renderTree(n.children, indent + '  ', out);
    } else {
      out.push(`${indent}${n.name}${n.note ? ` (${n.note})` : ''}`);
    }
  }
}

export const listDirectoryTool: ToolDefinition<Args> = {
  name: 'list_directory',
  description:
    'List files and folders as an indented tree (folders end with "/"). Dependency and build folders such as node_modules, .git and dist are shown but not expanded.',
  parameters: {
    type: 'object',
    properties: {
      path: { type: 'string', description: 'Directory to list, relative to the project root (default ".").' },
      depth: { type: 'integer', description: 'How many levels to show: 1 = direct children only (default 2, max 5).' },
    },
  },
  permission: 'read',
  allowedInPlanMode: true,
  describe: (args) => `List ${oneLine(args?.path ?? '.') || '.'}`,
  async execute(args, ctx): Promise<ToolResult> {
    const given = (argString(args.path) ?? '').trim() || '.';
    const abs = resolveInWorkspace(ctx.workspace, given);
    const disp = toDisplayPath(ctx.workspace, abs);
    const depth = argInt(args.depth, 2, 1, 5);
    let st: fs.Stats | null;
    try {
      st = await statOrNull(abs);
    } catch (err) {
      return fail(`Error: cannot access ${disp}: ${errorMessage(err)}`);
    }
    if (!st) return fail(await notFoundMessage('Directory', abs, ctx, given));
    if (!st.isDirectory()) return fail(`Error: ${disp} is a file, not a directory. Use read_file to read it.`);
    let tree: { nodes: TreeNode[]; count: number; truncated: boolean };
    try {
      tree = await buildTree(abs, depth, ctx.signal);
    } catch (err) {
      if ((err as Error)?.name === 'AbortError') throw err;
      return fail(`Error: could not list ${disp}: ${errorMessage(err)}`);
    }
    const display: ToolDisplay = { kind: 'list', path: disp, count: tree.count, truncated: tree.truncated };
    if (tree.nodes.length === 0) return { content: `${disp} is an empty directory.`, display };
    const lines: string[] = [];
    renderTree(tree.nodes, '', lines);
    let content = lines.join('\n');
    if (tree.truncated) {
      content += `\n\n(listing truncated at ${LIST_CAP} entries — list a subdirectory or use a smaller depth)`;
    }
    return { content: truncateMiddle(content, outputBudget(ctx), 0.8), display };
  },
};

// ───────────────────────────── glob ─────────────────────────────

function normalizePattern(pattern: string): string {
  let p = pattern.trim();
  if (IS_WIN) p = p.replace(/\\/g, '/');
  while (p.startsWith('./')) p = p.slice(2);
  return p;
}

async function runGlob(pattern: string, cwd: string): Promise<fg.Entry[]> {
  return fg(pattern, {
    cwd,
    dot: true,
    onlyFiles: true,
    ignore: ignoreGlobsFor(pattern),
    stats: true,
    suppressErrors: true,
    followSymbolicLinks: false,
    caseSensitiveMatch: !IS_WIN,
    unique: true,
  });
}

export const globTool: ToolDefinition<Args> = {
  name: 'glob',
  description:
    'Find files by name with a glob pattern; returns matching paths, most recently modified first. ' +
    '`*` matches within one folder, `**` matches any number of folders. Examples: "**/*.ts", "src/**/*.test.js", "**/package.json".',
  parameters: {
    type: 'object',
    properties: {
      pattern: { type: 'string', description: 'Glob pattern, e.g. "**/*.tsx" or "src/components/*.vue".' },
      path: { type: 'string', description: 'Directory to search in, relative to the project root (default: the project root).' },
    },
    required: ['pattern'],
  },
  permission: 'read',
  allowedInPlanMode: true,
  describe: (args) => `Find ${oneLine(args?.pattern ?? '')}`,
  async execute(args, ctx): Promise<ToolResult> {
    const rawPattern = argString(args.pattern) ?? '';
    let pattern = normalizePattern(rawPattern);
    if (!pattern) return fail('Error: "pattern" is required, e.g. {"pattern": "**/*.ts"}.');
    const givenPath = (argString(args.path) ?? '').trim();
    let baseAbs = givenPath ? resolveInWorkspace(ctx.workspace, givenPath) : path.resolve(ctx.workspace);
    const absolute = splitAbsoluteGlob(pattern);
    if (absolute) {
      baseAbs = path.resolve(absolute.base);
      pattern = absolute.pattern || '*';
    }
    const baseDisp = toDisplayPath(ctx.workspace, baseAbs);
    let st: fs.Stats | null;
    try {
      st = await statOrNull(baseAbs);
    } catch (err) {
      return fail(`Error: cannot access ${baseDisp}: ${errorMessage(err)}`);
    }
    if (!st) return fail(await notFoundMessage('Directory', baseAbs, ctx, givenPath || baseAbs));
    if (!st.isDirectory()) return fail(`Error: ${baseDisp} is a file, not a directory.`);

    let entries: fg.Entry[];
    try {
      entries = await runGlob(pattern, baseAbs);
    } catch (err) {
      return fail(`Error: invalid glob pattern "${rawPattern}": ${errorMessage(err)}`);
    }
    let note = '';
    if (!entries.length && !pattern.includes('/') && !pattern.startsWith('**')) {
      const recursive = `**/${pattern}`;
      const retry = await runGlob(recursive, baseAbs).catch(() => [] as fg.Entry[]);
      if (retry.length) {
        entries = retry;
        note = `(Nothing matched "${pattern}" at the top level, so this shows matches for "${recursive}".)\n`;
      }
    }
    if (!entries.length) {
      return {
        content: `No files match "${pattern}" in ${baseDisp}.`,
        display: { kind: 'list', path: pattern, count: 0, truncated: false },
      };
    }
    entries.sort((a, b) => (b.stats?.mtimeMs ?? 0) - (a.stats?.mtimeMs ?? 0) || (a.path < b.path ? -1 : 1));
    const total = entries.length;
    const shown = entries.slice(0, GLOB_CAP).map((e) => toDisplayPath(ctx.workspace, path.join(baseAbs, e.path)));
    let content = note + shown.join('\n');
    if (total > GLOB_CAP) {
      content += `\n\n(${total} files matched; showing the ${GLOB_CAP} most recently modified — use a more specific pattern)`;
    }
    return {
      content: truncateMiddle(content, outputBudget(ctx), 0.8),
      display: { kind: 'list', path: pattern, count: total, truncated: total > GLOB_CAP },
    };
  },
};

// ───────────────────────────── grep ─────────────────────────────

type GrepMode = 'files_with_matches' | 'content' | 'count';

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function clipGrepLine(line: string): string {
  const trimmed = line.replace(/\s+$/, '');
  return trimmed.length > GREP_MAX_LINE_CHARS ? `${trimmed.slice(0, GREP_MAX_LINE_CHARS)}…` : trimmed;
}

function parseGrepMode(raw: unknown): GrepMode | null {
  const s = (argString(raw) ?? '').trim().toLowerCase();
  if (!s) return 'files_with_matches';
  if (s === 'files_with_matches' || s === 'files' || s === 'files_with_match' || s === 'filenames') return 'files_with_matches';
  if (s === 'content' || s === 'lines') return 'content';
  if (s === 'count' || s === 'counts') return 'count';
  return null;
}

export const grepTool: ToolDefinition<Args> = {
  name: 'grep',
  description:
    'Search file contents with a JavaScript regular expression. Skips node_modules/.git/build folders, binary files and files over 2 MB. ' +
    'output_mode "files_with_matches" (default) lists matching files; "content" shows matching lines as `path:line: text`; "count" shows match counts per file. ' +
    'Example: {"pattern": "TODO|FIXME", "glob": "*.ts", "output_mode": "content"}.',
  parameters: {
    type: 'object',
    properties: {
      pattern: { type: 'string', description: 'Regular expression (JavaScript syntax), e.g. "useState" or "class \\w+Service".' },
      path: { type: 'string', description: 'File or directory to search, relative to the project root (default: the project root).' },
      glob: { type: 'string', description: 'Only search files whose path matches this glob, e.g. "*.ts" or "src/**/*.{js,jsx}".' },
      case_insensitive: { type: 'boolean', description: 'Ignore letter case (default false).' },
      output_mode: {
        type: 'string',
        enum: ['files_with_matches', 'content', 'count'],
        description: '"files_with_matches" (default), "content" or "count".',
      },
      context: { type: 'integer', description: 'Lines of context before and after each match, 0-5 (content mode only).' },
      max_results: { type: 'integer', description: 'Stop after this many results: matching lines in content mode, files otherwise (default 100).' },
    },
    required: ['pattern'],
  },
  permission: 'read',
  allowedInPlanMode: true,
  describe: (args) => `Search ${oneLine(args?.pattern ?? '')}`,
  async execute(args, ctx): Promise<ToolResult> {
    const rawPattern = argString(args.pattern) ?? '';
    if (rawPattern === '') return fail('Error: "pattern" is required, e.g. {"pattern": "TODO"}.');
    let pattern = rawPattern;
    let caseInsensitive = argBool(args.case_insensitive, false);
    if (pattern.startsWith('(?i)')) {
      pattern = pattern.slice(4);
      caseInsensitive = true;
    }
    const mode = parseGrepMode(args.output_mode);
    if (!mode) return fail('Error: output_mode must be one of "files_with_matches", "content" or "count".');
    const context = mode === 'content' ? argInt(args.context, 0, 0, 5) : 0;
    const maxResults = argInt(args.max_results, 100, 1, 5000);
    const flags = caseInsensitive ? 'i' : '';
    let regex: RegExp;
    let regexError: string | null = null;
    try {
      regex = new RegExp(pattern, flags);
    } catch (err) {
      regexError = errorMessage(err);
      regex = new RegExp(escapeRegExp(pattern), flags);
    }

    const givenPath = (argString(args.path) ?? '').trim();
    const target = givenPath ? resolveInWorkspace(ctx.workspace, givenPath) : path.resolve(ctx.workspace);
    const targetDisp = toDisplayPath(ctx.workspace, target);
    let st: fs.Stats | null;
    try {
      st = await statOrNull(target);
    } catch (err) {
      return fail(`Error: cannot access ${targetDisp}: ${errorMessage(err)}`);
    }
    if (!st) return fail(await notFoundMessage('Path', target, ctx, givenPath));

    const globArg = normalizePattern(argString(args.glob) ?? '');
    let files: string[];
    if (st.isFile()) {
      files = st.size <= GREP_MAX_FILE_BYTES ? [target] : [];
    } else {
      let g = globArg || '**/*';
      if (!g.includes('/')) g = `**/${g}`;
      let entries: fg.Entry[];
      try {
        entries = await runGlob(g, target);
      } catch (err) {
        return fail(`Error: invalid glob "${globArg}": ${errorMessage(err)}`);
      }
      files = entries
        .filter((e) => (e.stats?.size ?? 0) <= GREP_MAX_FILE_BYTES)
        .map((e) => e.path)
        .sort()
        .map((p) => path.join(target, p));
    }

    const out: string[] = [];
    let matchCount = 0;
    let fileCount = 0;
    let truncated = false;
    const BATCH = 32;
    outer: for (let i = 0; i < files.length; i += BATCH) {
      throwIfAborted(ctx.signal);
      const batch = files.slice(i, i + BATCH);
      const buffers = await Promise.all(batch.map((f) => fsp.readFile(f).catch(() => null)));
      for (let b = 0; b < batch.length; b++) {
        const buf = buffers[b];
        if (!buf) continue;
        const data = decodeBuffer(buf);
        if (!data) continue;
        const disp = toDisplayPath(ctx.workspace, batch[b]);
        const lines = data.text.split(/\r?\n/);
        if (lines.length > 1 && lines[lines.length - 1] === '') lines.pop();
        const isLastFile = i + b + 1 >= files.length;

        if (mode === 'files_with_matches') {
          if (!lines.some((l) => regex.test(l))) continue;
          fileCount++;
          matchCount++;
          out.push(disp);
          if (fileCount >= maxResults) {
            truncated = !isLastFile;
            break outer;
          }
          continue;
        }

        if (mode === 'count') {
          let c = 0;
          for (const l of lines) if (regex.test(l)) c++;
          if (!c) continue;
          fileCount++;
          matchCount += c;
          out.push(`${disp}: ${c}`);
          if (fileCount >= maxResults) {
            truncated = !isLastFile;
            break outer;
          }
          continue;
        }

        const hits: number[] = [];
        for (let li = 0; li < lines.length; li++) if (regex.test(lines[li])) hits.push(li);
        if (!hits.length) continue;
        fileCount++;
        let allowed = hits;
        if (matchCount + hits.length > maxResults) {
          allowed = hits.slice(0, maxResults - matchCount);
          truncated = true;
        }
        matchCount += allowed.length;
        const hitSet = new Set(allowed);
        const groups: [number, number][] = [];
        for (const h of allowed) {
          const s = Math.max(0, h - context);
          const e = Math.min(lines.length - 1, h + context);
          const lastGroup = groups[groups.length - 1];
          if (lastGroup && s <= lastGroup[1] + 1) lastGroup[1] = Math.max(lastGroup[1], e);
          else groups.push([s, e]);
        }
        for (const [s, e] of groups) {
          if (context > 0 && out.length) out.push('--');
          for (let li = s; li <= e; li++) {
            const text = clipGrepLine(lines[li]);
            out.push(hitSet.has(li) ? `${disp}:${li + 1}: ${text}` : `${disp}-${li + 1}- ${text}`);
          }
        }
        if (matchCount >= maxResults) {
          if (!isLastFile) truncated = true;
          break outer;
        }
      }
    }

    const shownPattern = `/${pattern}/${flags}`;
    const where = targetDisp + (globArg && !st.isFile() ? ` (files matching ${globArg})` : '');
    const display: ToolDisplay = {
      kind: 'search',
      pattern: rawPattern,
      path: targetDisp,
      matches: matchCount,
      files: fileCount,
      truncated,
    };
    if (regexError && matchCount === 0) {
      return fail(
        `Error: invalid regular expression "${rawPattern}": ${regexError}. A literal search for the same text found no matches either. ` +
          'Escape special characters such as ( ) [ ] { } . * + ? | \\ with a backslash, or simplify the pattern.',
        display,
      );
    }
    if (matchCount === 0) {
      return { content: `No matches for ${shownPattern} in ${where}.`, display };
    }
    const header =
      mode === 'files_with_matches'
        ? `Found ${fileCount} file${fileCount === 1 ? '' : 's'} matching ${shownPattern}:`
        : `Found ${matchCount} match${matchCount === 1 ? '' : 'es'} in ${fileCount} file${fileCount === 1 ? '' : 's'}:`;
    const parts: string[] = [];
    if (regexError) {
      parts.push(`Note: "${rawPattern}" is not a valid JavaScript regular expression (${regexError}), so it was searched as literal text.`);
    }
    parts.push(header, out.join('\n'));
    if (truncated) {
      parts.push(`(Results limited to max_results=${maxResults}. Narrow the search with path or glob, or raise max_results.)`);
    }
    return { content: truncateMiddle(parts.join('\n'), outputBudget(ctx), 0.8), display };
  },
};
