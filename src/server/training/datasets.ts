import { createHash } from 'node:crypto';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import readline from 'node:readline';
import fg from 'fast-glob';
import type {
  ChatExample,
  DatasetExamplesPage,
  DatasetInfo,
  DatasetKind,
  DatasetSource,
  PreferenceExample,
  ServerEvent,
  Session,
} from '../../shared/protocol';
import { withFsRetry } from '../config';
import type { OllamaClient } from '../ollama/types';
import { HttpError } from '../security';
import { detectSchema, isValidRepoId, mapRow, validateMapping, type HfClient, type TrainingExample } from './hf';
import { CLAUDE_IMPORT_DEFAULTS, importClaudeChats } from './claudeImport';
import { chatJson, chatText } from './llm';
import type { SessionLookup } from './types';
import {
  NearDuplicateFilter,
  TRAINING_ID_RE,
  chunkText,
  clampNumber,
  createThrottle,
  estimateTokens,
  isAbortError,
  isPlainObject,
  mapLimit,
  newTrainingId,
  normalizeForDedupe,
  readJsonSync,
  removePath,
  throwIfAborted,
  truncateText,
  writeJson,
} from './util';

/**
 * Datasets (SPEC-PHASE3.md §5.2 "datasets.ts"): `<training>/datasets/<id>/{dataset.json,examples.jsonl}`, JSONL
 * validation and the builders per source (folder, chat sessions, Hugging Face, synthetic, URLs, upload, manual).
 */

export type { TrainingExample } from './hf';

export const MAX_EXAMPLE_CHARS = 200_000;
export const MAX_FOLDER_FILE_BYTES = 1024 * 1024;
export const MAX_FOLDER_FILES = 2000;
export const MAX_BUILD_CHUNKS = 500;
export const MAX_HF_ROWS = 100_000;
export const MAX_SYNTHETIC = 5000;
export const MAX_URL_BYTES = 5 * 1024 * 1024;
export const HF_PAGE = 100;
export const INTERRUPTED_BUILD = 'The build was interrupted when Somnus closed. Examples added before that were kept.';

// ───────────────────────────── example validation ─────────────────────────────

const ROLES = new Set(['system', 'user', 'assistant']);

export function isChatExample(ex: TrainingExample): ex is ChatExample {
  return Array.isArray((ex as ChatExample).messages);
}

/** Strict check of the canonical chat format; returns the example or an error message. */
export function validateChatExample(value: unknown): ChatExample | string {
  if (!isPlainObject(value) || !Array.isArray(value.messages)) return 'expected {"messages": [{"role", "content"}, …]}';
  const messages: ChatExample['messages'] = [];
  let chars = 0;
  for (let i = 0; i < value.messages.length; i++) {
    const m = value.messages[i];
    if (!isPlainObject(m)) return `message ${i + 1} is not an object`;
    if (typeof m.role !== 'string' || !ROLES.has(m.role)) return `message ${i + 1} has an invalid role (use system, user or assistant)`;
    if (typeof m.content !== 'string') return `message ${i + 1} has no text content`;
    if (!m.content.trim()) return `message ${i + 1} is empty`;
    if (m.role === 'system' && i > 0) return `message ${i + 1}: a system message is only allowed first`;
    chars += m.content.length;
    messages.push({ role: m.role as ChatExample['messages'][number]['role'], content: m.content });
  }
  const turns = messages.filter((m) => m.role !== 'system');
  if (turns.length < 2) return 'needs at least one user and one assistant message';
  if (turns[0].role !== 'user') return 'the conversation must start with a user message (after an optional system message)';
  if (turns[turns.length - 1].role !== 'assistant') return 'the conversation must end with an assistant message';
  if (chars > MAX_EXAMPLE_CHARS) return `the example is too long (${chars} characters, limit ${MAX_EXAMPLE_CHARS})`;
  return { messages };
}

export function validatePreferenceExample(value: unknown): PreferenceExample | string {
  if (!isPlainObject(value)) return 'expected {"prompt", "chosen", "rejected"}';
  const { prompt, chosen, rejected } = value;
  if (typeof prompt !== 'string' || typeof chosen !== 'string' || typeof rejected !== 'string') {
    return 'expected string fields "prompt", "chosen" and "rejected"';
  }
  if (!prompt.trim() || !chosen.trim() || !rejected.trim()) return '"prompt", "chosen" and "rejected" must not be empty';
  if (chosen.trim() === rejected.trim()) return '"chosen" and "rejected" are identical';
  if (prompt.length + chosen.length + rejected.length > MAX_EXAMPLE_CHARS) return 'the example is too long';
  return { prompt, chosen, rejected };
}

/**
 * Validates one row for a dataset of `kind`. Canonical rows are checked strictly; other common layouts
 * (prompt/response, instruction/output, question/answer, conversations, chosen/rejected) are auto-mapped.
 */
export function normalizeExample(value: unknown, kind: DatasetKind): { ok: true; example: TrainingExample } | { ok: false; error: string } {
  if (!isPlainObject(value)) return { ok: false, error: 'each example must be a JSON object' };
  if (kind === 'chat') {
    if (Array.isArray(value.messages) && value.messages.some((m) => isPlainObject(m) && 'role' in m)) {
      const res = validateChatExample(value);
      return typeof res === 'string' ? { ok: false, error: res } : { ok: true, example: res };
    }
  } else if (typeof value.prompt === 'string' && typeof value.chosen === 'string' && typeof value.rejected === 'string') {
    const res = validatePreferenceExample(value);
    return typeof res === 'string' ? { ok: false, error: res } : { ok: true, example: res };
  }
  const schema = detectSchema(Object.keys(value), value);
  if (schema) {
    const mapped = mapRow(value, schema, kind);
    if (mapped) {
      if (exampleChars(mapped) > MAX_EXAMPLE_CHARS) return { ok: false, error: 'the example is too long' };
      return { ok: true, example: mapped };
    }
  }
  return {
    ok: false,
    error:
      kind === 'chat'
        ? 'expected {"messages": [{"role": "user", "content": …}, {"role": "assistant", "content": …}]} (or prompt/response, instruction/output, question/answer fields)'
        : 'expected {"prompt": …, "chosen": …, "rejected": …}',
  };
}

export interface JsonlParseResult {
  examples: TrainingExample[];
  /** first problems (≤ maxErrors) with 1-based line numbers */
  errors: { line: number; message: string }[];
  invalid: number;
  total: number;
}

/** Parses JSONL (or a JSON array) into validated examples of `kind`. */
export function parseJsonl(text: string, kind: DatasetKind, maxErrors = 20): JsonlParseResult {
  const result: JsonlParseResult = { examples: [], errors: [], invalid: 0, total: 0 };
  const body = text.replace(/^﻿/, '');
  const fail = (line: number, message: string) => {
    result.invalid++;
    if (result.errors.length < maxErrors) result.errors.push({ line, message });
  };
  const trimmed = body.trim();
  if (trimmed.startsWith('[')) {
    try {
      const arr = JSON.parse(trimmed) as unknown;
      if (Array.isArray(arr)) {
        arr.forEach((item, i) => {
          result.total++;
          const res = normalizeExample(item, kind);
          if (res.ok) result.examples.push(res.example);
          else fail(i + 1, res.error);
        });
        return result;
      }
    } catch {
      /* not a JSON array — treat as JSONL */
    }
  }
  const lines = body.split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line) continue;
    result.total++;
    let value: unknown;
    try {
      value = JSON.parse(line);
    } catch (err) {
      fail(i + 1, `invalid JSON (${(err as Error).message})`);
      continue;
    }
    const res = normalizeExample(value, kind);
    if (res.ok) result.examples.push(res.example);
    else fail(i + 1, res.error);
  }
  return result;
}

export function exampleChars(ex: TrainingExample): number {
  if (isChatExample(ex)) return ex.messages.reduce((n, m) => n + m.content.length, 0);
  return ex.prompt.length + ex.chosen.length + ex.rejected.length;
}

/** First user message (chat) or prompt (preference). */
export function examplePrompt(ex: TrainingExample): string {
  if (!isChatExample(ex)) return ex.prompt;
  return ex.messages.find((m) => m.role === 'user')?.content ?? '';
}

/** The assistant reply to the first user message (chat) or the chosen answer (preference). */
export function exampleResponse(ex: TrainingExample): string | null {
  if (!isChatExample(ex)) return ex.chosen;
  const first = ex.messages.findIndex((m) => m.role === 'user');
  const reply = ex.messages.slice(first + 1).find((m) => m.role !== 'system');
  return reply?.role === 'assistant' ? reply.content : null;
}

/** Preference examples become prompt → chosen conversations. */
export function toChatExample(ex: TrainingExample): ChatExample {
  if (isChatExample(ex)) return ex;
  return { messages: [{ role: 'user', content: ex.prompt }, { role: 'assistant', content: ex.chosen }] };
}

export function exampleKey(ex: TrainingExample): string {
  if (isChatExample(ex)) return normalizeForDedupe(ex.messages.map((m) => `${m.role}:${m.content}`).join('\n'));
  return normalizeForDedupe(`${ex.prompt}\n${ex.chosen}\n${ex.rejected}`);
}

/**
 * Stable duplicate key of an example: sha1 (hex) of its normalized text (roles + contents, or prompt/chosen/rejected;
 * case, whitespace and punctuation ignored). Used by DatasetStore.exampleHashes/appendExamples (data collectors).
 */
export function exampleHash(ex: TrainingExample): string {
  return createHash('sha1').update(exampleKey(ex)).digest('hex');
}

// ───────────────────────────── source validation ─────────────────────────────

export const DEFAULT_TEXT_GLOB = '**/*.{md,mdx,markdown,txt,rst,adoc,org,tex,html,htm,csv,json,yaml,yml,toml,py,ipynb,ts,tsx,js,jsx,mjs,cjs,java,kt,go,rs,c,h,cc,cpp,hpp,cs,rb,php,swift,scala,sql,sh,ps1,lua,r,jl,dart,vue,svelte,css,scss}';

function badRequest(message: string): HttpError {
  return new HttpError(400, message);
}

function reqString(v: unknown, field: string, max = 2000): string {
  if (typeof v !== 'string' || !v.trim()) throw badRequest(`"${field}" is required.`);
  if (v.length > max) throw badRequest(`"${field}" is too long (max ${max} characters).`);
  return v.trim();
}

function isHttpUrl(value: string): boolean {
  try {
    const u = new URL(value);
    return u.protocol === 'http:' || u.protocol === 'https:';
  } catch {
    return false;
  }
}

/** Validates a DatasetSource from a request body (HttpError 400). Paths are checked for existence. */
export function validateSource(raw: unknown, kind: DatasetKind): DatasetSource {
  if (!isPlainObject(raw) || typeof raw.kind !== 'string') throw badRequest('"source.kind" is required.');
  switch (raw.kind) {
    case 'folder': {
      const p = reqString(raw.path, 'path', 4096);
      if (!path.isAbsolute(p)) throw badRequest('The folder path must be absolute.');
      let stat: fs.Stats;
      try {
        stat = fs.statSync(p);
      } catch {
        throw badRequest(`Folder not found: ${p}`);
      }
      if (!stat.isDirectory()) throw badRequest(`Not a folder: ${p}`);
      const include = typeof raw.include === 'string' && raw.include.trim() ? raw.include.trim().slice(0, 1000) : '';
      return {
        kind: 'folder',
        path: path.resolve(p),
        include,
        teacherModel: reqString(raw.teacherModel, 'teacherModel', 200),
        pairsPerChunk: Math.round(clampNumber(raw.pairsPerChunk, 1, 10, 3)),
      };
    }
    case 'sessions': {
      if (kind !== 'chat') throw badRequest('Chat sessions can only be added to chat datasets.');
      if (!Array.isArray(raw.sessionIds) || raw.sessionIds.length === 0) throw badRequest('"sessionIds" must list at least one session.');
      const ids = [...new Set(raw.sessionIds.filter((s): s is string => typeof s === 'string' && /^[\w-]{1,100}$/.test(s)))];
      if (ids.length === 0) throw badRequest('"sessionIds" contains no valid session ids.');
      return { kind: 'sessions', sessionIds: ids.slice(0, 1000) };
    }
    case 'claude': {
      if (kind !== 'chat') throw badRequest('Claude Code chats can only be added to chat datasets.');
      const projects = Array.isArray(raw.projects)
        ? [...new Set(raw.projects.filter((p): p is string => typeof p === 'string' && /^[\w.-]{1,200}$/.test(p)))].slice(0, 500)
        : [];
      const sinceDays = raw.sinceDays === null || raw.sinceDays === undefined ? null : Math.round(clampNumber(raw.sinceDays, 1, 3650, 365));
      return {
        kind: 'claude',
        projects,
        includeThinking: raw.includeThinking !== false,
        sinceDays,
        maxExamples: Math.round(clampNumber(raw.maxExamples, 1, 50_000, CLAUDE_IMPORT_DEFAULTS.maxExamples)),
      };
    }
    case 'huggingface': {
      const repo = reqString(raw.repo, 'repo', 200);
      if (!isValidRepoId(repo)) throw badRequest(`"${repo}" is not a valid Hugging Face dataset id.`);
      let mapping: Record<string, string> | null = null;
      if (raw.mapping !== undefined && raw.mapping !== null) {
        if (!isPlainObject(raw.mapping)) throw badRequest('"mapping" must be an object of field → column.');
        mapping = {};
        for (const [k, v] of Object.entries(raw.mapping)) {
          if (typeof v === 'string' && v) mapping[k] = v;
        }
        if (Object.keys(mapping).length === 0) mapping = null;
        else {
          try {
            validateMapping(mapping, kind, null);
          } catch (err) {
            throw badRequest((err as Error).message);
          }
        }
      }
      return {
        kind: 'huggingface',
        repo,
        config: typeof raw.config === 'string' && raw.config.trim() ? raw.config.trim() : null,
        split: typeof raw.split === 'string' && raw.split.trim() ? raw.split.trim() : 'train',
        maxRows: Math.round(clampNumber(raw.maxRows, 1, MAX_HF_ROWS, 1000)),
        mapping,
      };
    }
    case 'synthetic':
      return {
        kind: 'synthetic',
        topic: reqString(raw.topic, 'topic', 4000),
        teacherModel: reqString(raw.teacherModel, 'teacherModel', 200),
        count: Math.round(clampNumber(raw.count, 1, MAX_SYNTHETIC, 100)),
      };
    case 'urls': {
      if (!Array.isArray(raw.urls)) throw badRequest('"urls" must be a list of http(s) URLs.');
      const urls = [...new Set(raw.urls.filter((u): u is string => typeof u === 'string').map((u) => u.trim()).filter(Boolean))];
      const bad = urls.find((u) => !isHttpUrl(u));
      if (bad) throw badRequest(`Not an http(s) URL: ${bad}`);
      if (urls.length === 0) throw badRequest('"urls" must list at least one URL.');
      if (urls.length > 50) throw badRequest('At most 50 URLs per source.');
      return {
        kind: 'urls',
        urls,
        teacherModel: reqString(raw.teacherModel, 'teacherModel', 200),
        pairsPerChunk: Math.round(clampNumber(raw.pairsPerChunk, 1, 10, 3)),
      };
    }
    case 'upload':
      return { kind: 'upload', filename: typeof raw.filename === 'string' && raw.filename.trim() ? path.basename(raw.filename.trim()).slice(0, 255) : 'upload.jsonl' };
    case 'manual':
      return { kind: 'manual' };
    case 'collector':
      throw badRequest('Collector sources are added by data collectors. Use POST /api/training/collectors to describe the data you want.');
    default:
      throw badRequest(`Unknown source kind "${String(raw.kind)}".`);
  }
}

// ───────────────────────────── text helpers ─────────────────────────────

const ENTITIES: Record<string, string> = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ', mdash: '—', ndash: '–', hellip: '…', copy: '©', reg: '®', laquo: '«', raquo: '»', rsquo: '’', lsquo: '‘', rdquo: '”', ldquo: '“' };

function decodeEntities(text: string): string {
  return text.replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/gi, (whole, code: string) => {
    if (code[0] === '#') {
      const n = code[1].toLowerCase() === 'x' ? parseInt(code.slice(2), 16) : parseInt(code.slice(1), 10);
      return Number.isFinite(n) && n > 0 && n < 0x110000 ? String.fromCodePoint(n) : whole;
    }
    return ENTITIES[code.toLowerCase()] ?? whole;
  });
}

/** Readable text from an HTML page (scripts, styles, navigation and markup removed). */
export function htmlToPlainText(html: string): { title: string | null; text: string } {
  const titleMatch = /<title[^>]*>([\s\S]*?)<\/title>/i.exec(html);
  const title = titleMatch ? decodeEntities(titleMatch[1]).replace(/\s+/g, ' ').trim() || null : null;
  const text = decodeEntities(
    html
      .replace(/<!--[\s\S]*?-->/g, ' ')
      .replace(/<(script|style|noscript|svg|template|iframe|nav|footer|aside|form|head)\b[\s\S]*?<\/\1\s*>/gi, ' ')
      .replace(/<br\s*\/?>/gi, '\n')
      .replace(/<li\b[^>]*>/gi, '\n- ')
      .replace(/<\/(p|div|section|article|li|ul|ol|h[1-6]|tr|table|pre|blockquote|header|main)\s*>/gi, '\n\n')
      .replace(/<(td|th)\b[^>]*>/gi, ' ')
      .replace(/<[^>]+>/g, ' '),
  )
    .replace(/[ \t\f\v ]+/g, ' ')
    .replace(/ *\n */g, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
  return { title, text };
}

export function looksBinary(buf: Buffer): boolean {
  const n = Math.min(buf.length, 8000);
  for (let i = 0; i < n; i++) if (buf[i] === 0) return true;
  return false;
}

export const FOLDER_IGNORE = [
  '**/node_modules/**',
  '**/.git/**',
  '**/dist/**',
  '**/build/**',
  '**/.venv/**',
  '**/venv/**',
  '**/__pycache__/**',
  '**/.localclaude/**',
  '**/.next/**',
  '**/coverage/**',
  '**/*.min.js',
  '**/package-lock.json',
  '**/yarn.lock',
  '**/pnpm-lock.yaml',
];

/** Splits a list of globs at commas, semicolons and newlines that are not inside `{…}` alternations. */
export function splitGlobList(list: string): string[] {
  const out: string[] = [];
  let depth = 0;
  let current = '';
  for (const ch of list) {
    if (ch === '{') depth++;
    else if (ch === '}') depth = Math.max(0, depth - 1);
    if (depth === 0 && (ch === ',' || ch === ';' || ch === '\n' || ch === '\r')) {
      out.push(current);
      current = '';
      continue;
    }
    current += ch;
  }
  out.push(current);
  return out.map((p) => p.trim().replace(/\\/g, '/')).filter(Boolean);
}

/** Text files under `root` matching `include` (comma/newline separated globs), each ≤ 1 MB. */
export async function collectFolderFiles(root: string, include: string, maxFiles = MAX_FOLDER_FILES): Promise<{ rel: string; text: string }[]> {
  const patterns = splitGlobList(include || DEFAULT_TEXT_GLOB);
  const entries = await fg(patterns, {
    cwd: root,
    onlyFiles: true,
    dot: false,
    ignore: FOLDER_IGNORE,
    followSymbolicLinks: false,
    suppressErrors: true,
    caseSensitiveMatch: false,
  });
  entries.sort();
  const out: { rel: string; text: string }[] = [];
  for (const rel of entries) {
    if (out.length >= maxFiles) break;
    const full = path.join(root, rel);
    try {
      const stat = await fsp.stat(full);
      if (stat.size === 0 || stat.size > MAX_FOLDER_FILE_BYTES) continue;
      const buf = await fsp.readFile(full);
      if (looksBinary(buf)) continue;
      const text = buf.toString('utf8').replace(/^﻿/, '');
      if (text.trim()) out.push({ rel, text });
    } catch {
      /* unreadable — skip */
    }
  }
  return out;
}

/** User/assistant text turns of a chat or code session as chat examples (long conversations are windowed). */
export function sessionToExamples(session: Session, maxChars = 12_000): ChatExample[] {
  const turns: { user: string; assistant: string }[] = [];
  let user: string | null = null;
  let assistant: string | null = null;
  const flush = () => {
    if (user && assistant) turns.push({ user, assistant });
    user = null;
    assistant = null;
  };
  for (const m of session.messages) {
    if (m.role === 'user') {
      flush();
      user = m.content.trim() || null;
    } else if (m.role === 'assistant') {
      if (m.aborted || !m.content.trim()) continue;
      assistant = m.content.trim();
    }
  }
  flush();
  const examples: ChatExample[] = [];
  let current: ChatExample['messages'] = [];
  let chars = 0;
  for (const t of turns) {
    const size = t.user.length + t.assistant.length;
    if (current.length > 0 && chars + size > maxChars) {
      examples.push({ messages: current });
      current = [];
      chars = 0;
    }
    if (size > MAX_EXAMPLE_CHARS) continue;
    current.push({ role: 'user', content: t.user }, { role: 'assistant', content: t.assistant });
    chars += size;
  }
  if (current.length > 0) examples.push({ messages: current });
  return examples;
}

// ───────────────────────────── teacher generation ─────────────────────────────

export interface GenerateOptions {
  signal?: AbortSignal;
}

const QA_SYSTEM =
  'You create high-quality training data for fine-tuning a language model. Follow the requested JSON structure exactly and write in the language of the source text.';

/** Teacher-generated question/answer pairs grounded in `chunk`. Preference datasets also get a worse answer. */
export async function generateQaPairs(
  ollama: OllamaClient,
  model: string,
  chunk: string,
  count: number,
  kind: DatasetKind,
  opts: GenerateOptions = {},
): Promise<TrainingExample[]> {
  const n = Math.max(1, Math.min(10, Math.round(count)));
  const itemProps: Record<string, unknown> =
    kind === 'preference'
      ? { question: { type: 'string' }, good_answer: { type: 'string' }, bad_answer: { type: 'string' } }
      : { question: { type: 'string' }, answer: { type: 'string' } };
  const schema = {
    type: 'object',
    properties: { pairs: { type: 'array', items: { type: 'object', properties: itemProps, required: Object.keys(itemProps) } } },
    required: ['pairs'],
  };
  const instructions =
    kind === 'preference'
      ? `Write ${n} diverse questions a user might ask that the text below answers. For each, give "good_answer" (accurate, complete, well explained, grounded in the text) and "bad_answer" (plausible but worse: a subtle factual mistake, missing key details or unhelpful).`
      : `Write ${n} diverse question-answer pairs a user might ask about the subject of the text below. Questions must be self-contained (never say "the text" or "the document"). Answers must be accurate, complete, well structured and grounded in the text.`;
  const content = `${instructions}\nReply as JSON: {"pairs": [...]}.\n\nTEXT:\n<<<\n${chunk}\n>>>`;
  return chatJson(
    ollama,
    model,
    [
      { role: 'system', content: QA_SYSTEM },
      { role: 'user', content },
    ],
    schema,
    {
      signal: opts.signal,
      temperature: 0.4,
      numCtx: 8192,
      validate: (value) => {
        if (!isPlainObject(value) || !Array.isArray(value.pairs)) return null;
        const out: TrainingExample[] = [];
        for (const p of value.pairs) {
          if (!isPlainObject(p)) continue;
          const q = typeof p.question === 'string' ? p.question.trim() : '';
          if (!q) continue;
          if (kind === 'preference') {
            const good = typeof p.good_answer === 'string' ? p.good_answer.trim() : '';
            const bad = typeof p.bad_answer === 'string' ? p.bad_answer.trim() : '';
            if (good && bad && good !== bad) out.push({ prompt: q, chosen: good, rejected: bad });
          } else {
            const a = typeof p.answer === 'string' ? p.answer.trim() : '';
            if (a) out.push({ messages: [{ role: 'user', content: q }, { role: 'assistant', content: a }] });
          }
        }
        return out.length > 0 ? out.slice(0, n) : null;
      },
    },
  );
}

const DIFFICULTIES = ['easy', 'medium', 'hard', 'expert'];

/**
 * Diverse, deduplicated user prompts about `topic` (batches of ≤ 20). `skills` rotate as the focus of each batch.
 * Stops when `count` is reached or three batches in a row add nothing new.
 */
export async function generateSyntheticPrompts(
  ollama: OllamaClient,
  model: string,
  topic: string,
  count: number,
  opts: GenerateOptions & { skills?: string[]; existing?: string[]; onProgress?(generated: number): void } = {},
): Promise<string[]> {
  const filter = new NearDuplicateFilter(0.8);
  for (const e of opts.existing ?? []) filter.add(e);
  const prompts: string[] = [];
  const maxBatches = Math.ceil(count / 20) * 3 + 2;
  let fruitless = 0;
  const schema = { type: 'object', properties: { prompts: { type: 'array', items: { type: 'string' } } }, required: ['prompts'] };
  for (let batch = 0; batch < maxBatches && prompts.length < count && fruitless < 3; batch++) {
    throwIfAborted(opts.signal);
    const n = Math.min(20, count - prompts.length);
    const skill = opts.skills && opts.skills.length > 0 ? opts.skills[batch % opts.skills.length] : null;
    const difficulty = DIFFICULTIES[batch % DIFFICULTIES.length];
    const recent = prompts.slice(-25).map((p) => `- ${truncateText(p.replace(/\s+/g, ' '), 160)}`);
    const content = [
      `Write ${n} diverse, realistic requests a user could send to an AI assistant about: ${topic}`,
      skill ? `Focus this batch on the sub-skill: ${skill}.` : '',
      `Difficulty: mostly ${difficulty}. Vary the format (questions, tasks, problems to solve, explanations, edge cases).`,
      'Every request must be self-contained and answerable without extra files or context.',
      recent.length ? `Do not repeat or paraphrase these existing requests:\n${recent.join('\n')}` : '',
      'Reply as JSON: {"prompts": ["…", …]}.',
    ]
      .filter(Boolean)
      .join('\n');
    let batchPrompts: string[];
    try {
      batchPrompts = await chatJson(ollama, model, [{ role: 'user', content }], schema, {
        signal: opts.signal,
        temperature: 0.9,
        validate: (value) => {
          if (!isPlainObject(value) || !Array.isArray(value.prompts)) return null;
          const list = value.prompts.filter((p): p is string => typeof p === 'string').map((p) => p.trim()).filter((p) => p.length >= 8);
          return list.length ? list : null;
        },
      });
    } catch (err) {
      if (isAbortError(err)) throw err;
      fruitless++;
      continue;
    }
    let added = 0;
    for (const p of batchPrompts) {
      if (prompts.length >= count) break;
      if (filter.add(p)) {
        prompts.push(p);
        added++;
      }
    }
    fruitless = added === 0 ? fruitless + 1 : 0;
    opts.onProgress?.(prompts.length);
  }
  return prompts;
}

const ANSWER_SYSTEM =
  'You are a world-class expert assistant. Give an excellent answer: correct, complete, well structured and as concise as the task allows. Answer directly without meta commentary.';

export async function teacherAnswer(ollama: OllamaClient, model: string, prompt: string, opts: GenerateOptions & { system?: string } = {}): Promise<string> {
  return chatText(
    ollama,
    model,
    [
      { role: 'system', content: opts.system?.trim() ? `${ANSWER_SYSTEM}\n\n${opts.system.trim()}` : ANSWER_SYSTEM },
      { role: 'user', content: prompt },
    ],
    { signal: opts.signal, temperature: 0.6, numPredict: 2048, numCtx: 8192 },
  );
}

/** A plausible but clearly worse answer (the "rejected" side of a synthetic preference pair). */
export async function flawedAnswer(ollama: OllamaClient, model: string, prompt: string, good: string, opts: GenerateOptions = {}): Promise<string> {
  return chatText(
    ollama,
    model,
    [
      {
        role: 'system',
        content:
          'You write deliberately weaker answers for preference training data. The answer must look plausible but be worse than the reference: include a subtle mistake, skip important details or be vague. Never mention that it is flawed.',
      },
      { role: 'user', content: `Request:\n${prompt}\n\nGood reference answer (write a worse one):\n${truncateText(good, 6000)}` },
    ],
    { signal: opts.signal, temperature: 0.8, numPredict: 1024, numCtx: 8192 },
  );
}

// ───────────────────────────── builders ─────────────────────────────

export interface DatasetBuildDeps {
  ollama(): OllamaClient;
  hf: HfClient;
  fetch: typeof fetch;
  sessions: SessionLookup;
  /** where Claude Code keeps its transcripts (default ~/.claude/projects; tests) */
  claudeProjectsRoot?: string;
}

export interface BuildContext {
  kind: DatasetKind;
  signal: AbortSignal;
  deps: DatasetBuildDeps;
  progress(fraction: number | null, detail: string): void;
  /** Appends examples (exact duplicates within this build are skipped); returns how many were added. */
  add(examples: TrainingExample[]): Promise<number>;
}

async function requireTeacher(ctx: BuildContext, model: string): Promise<OllamaClient> {
  const ollama = ctx.deps.ollama();
  const info = await ollama.getModel(model).catch(() => null);
  if (!info) throw new Error(`The teacher model "${model}" is not installed in Ollama.`);
  return ollama;
}

/** Fetches a URL as text (HTML → readable text). */
export async function fetchUrlText(fetchFn: typeof fetch, url: string, signal: AbortSignal): Promise<{ title: string | null; text: string }> {
  const timeout = AbortSignal.timeout(30_000);
  const res = await fetchFn(url, {
    signal: AbortSignal.any([signal, timeout]),
    headers: { accept: 'text/html,text/plain,text/markdown,application/json;q=0.9,*/*;q=0.5', 'user-agent': 'Somnus-Train/1.0' },
    redirect: 'follow',
  });
  if (!res.ok) throw new Error(`${url} returned HTTP ${res.status}.`);
  const type = (res.headers.get('content-type') ?? '').toLowerCase();
  if (type && !/text\/|json|xml|markdown/.test(type)) throw new Error(`${url} is not a text page (${type.split(';')[0]}).`);
  const length = Number(res.headers.get('content-length') ?? 0);
  if (length > MAX_URL_BYTES) throw new Error(`${url} is too large (${Math.round(length / 1024 / 1024)} MB).`);
  const body = (await res.text()).slice(0, MAX_URL_BYTES);
  if (type.includes('html') || /^\s*<(!doctype|html)/i.test(body)) return htmlToPlainText(body);
  return { title: null, text: body.trim() };
}

async function qaFromChunks(ctx: BuildContext, chunks: { label: string; text: string }[], teacher: string, pairsPerChunk: number, base: number, span: number): Promise<void> {
  const ollama = await requireTeacher(ctx, teacher);
  let done = 0;
  let failures = 0;
  let lastError: string | null = null;
  await mapLimit(
    chunks,
    2,
    async (chunk) => {
      try {
        const examples = await generateQaPairs(ollama, teacher, `${chunk.label}\n\n${chunk.text}`, pairsPerChunk, ctx.kind, { signal: ctx.signal });
        await ctx.add(examples);
      } catch (err) {
        if (isAbortError(err) || ctx.signal.aborted) throw err;
        failures++;
        lastError = (err as Error).message;
      }
      done++;
      ctx.progress(base + (span * done) / chunks.length, `Generated Q&A for ${done} / ${chunks.length} chunks${failures ? ` (${failures} failed)` : ''}`);
    },
    ctx.signal,
  );
  if (failures === chunks.length && chunks.length > 0) throw new Error(`The teacher could not generate examples: ${lastError ?? 'unknown error'}`);
}

export async function buildFromSource(ctx: BuildContext, source: DatasetSource): Promise<void> {
  switch (source.kind) {
    case 'folder': {
      ctx.progress(0, `Reading files in ${source.path}`);
      const files = await collectFolderFiles(source.path, source.include);
      throwIfAborted(ctx.signal);
      if (files.length === 0) throw new Error(`No readable text files matched in ${source.path}.`);
      let chunks = files.flatMap((f) => chunkText(f.text).map((text) => ({ label: `File: ${f.rel}`, text })));
      const total = chunks.length;
      if (chunks.length > MAX_BUILD_CHUNKS) chunks = chunks.slice(0, MAX_BUILD_CHUNKS);
      ctx.progress(0.05, `${files.length} files · ${total} chunks${total > chunks.length ? ` (using the first ${chunks.length})` : ''}`);
      await qaFromChunks(ctx, chunks, source.teacherModel, source.pairsPerChunk, 0.05, 0.95);
      return;
    }
    case 'sessions': {
      let i = 0;
      let missing = 0;
      for (const id of source.sessionIds) {
        throwIfAborted(ctx.signal);
        const session = ctx.deps.sessions.get(id);
        if (!session) missing++;
        else await ctx.add(sessionToExamples(session));
        i++;
        ctx.progress(i / source.sessionIds.length, `Read ${i} / ${source.sessionIds.length} sessions${missing ? ` (${missing} not found)` : ''}`);
      }
      if (missing === source.sessionIds.length) throw new Error('None of the selected sessions exist anymore.');
      return;
    }
    case 'claude': {
      ctx.progress(0, 'Looking for Claude Code transcripts');
      const stats = await importClaudeChats(source, (examples) => ctx.add(examples), {
        root: ctx.deps.claudeProjectsRoot,
        signal: ctx.signal,
        progress: (fraction, detail) => ctx.progress(fraction, detail),
      });
      if (stats.files === 0) throw new Error('No Claude Code transcripts found for the selected projects.');
      if (stats.examples === 0) throw new Error(`Read ${stats.files} transcripts but found no completed turns to learn from.`);
      const cut = Object.entries(stats.cutAtTools).sort((a, b) => b[1] - a[1]);
      const cutTotal = cut.reduce((n, [, c]) => n + c, 0);
      ctx.progress(
        1,
        `${stats.files} transcripts · ${stats.prompts} prompts · ${stats.episodes} completed turns · ${stats.toolCalls} tool calls · ${stats.examples} examples` +
          (stats.redactions ? ` · ${stats.redactions} secrets redacted` : '') +
          (stats.skippedInterrupted ? ` · ${stats.skippedInterrupted} interrupted turns skipped` : '') +
          (cutTotal
            ? ` · ${cutTotal} turns cut at tools Somnus doesn't have (${cut
                .slice(0, 3)
                .map(([n, c]) => `${n.replace(/^mcp__[^_]+__/, '')} ${c}`)
                .join(', ')})`
            : ''),
      );
      return;
    }
    case 'huggingface': {
      const { hf } = ctx.deps;
      let config = source.config;
      if (!config) {
        ctx.progress(0, `Reading splits of ${source.repo}`);
        const splits = await hf.splits(source.repo, ctx.signal);
        const pick =
          splits.find((s) => s.config === 'default' && s.split === source.split) ?? splits.find((s) => s.split === source.split) ?? null;
        if (!pick) throw new Error(`${source.repo} has no split "${source.split}". Available: ${splits.map((s) => `${s.config}/${s.split}`).join(', ') || 'none'}.`);
        config = pick.config;
      }
      let offset = 0;
      let read = 0;
      let skipped = 0;
      let spec: ReturnType<typeof detectSchema> | Record<string, string> | null = source.mapping;
      let total: number | null = null;
      while (read < source.maxRows) {
        throwIfAborted(ctx.signal);
        const length = Math.min(HF_PAGE, source.maxRows - read);
        const page = await hf.rows(source.repo, config, source.split, offset, length, ctx.signal);
        if (total === null) total = page.total;
        if (page.rows.length === 0) break;
        if (!spec) {
          spec = detectSchema(page.columns, page.rows[0]);
          if (!spec) {
            throw new Error(`Could not detect how to map the columns of ${source.repo} (${page.columns.join(', ')}). Choose a column mapping.`);
          }
        } else if (source.mapping && offset === 0) {
          validateMapping(source.mapping, ctx.kind, page.columns);
        }
        const examples: TrainingExample[] = [];
        for (const row of page.rows) {
          const ex = mapRow(row, spec, ctx.kind);
          if (ex && exampleChars(ex) <= MAX_EXAMPLE_CHARS) examples.push(ex);
          else skipped++;
        }
        await ctx.add(examples);
        read += page.rows.length;
        offset += page.rows.length;
        const target = total !== null ? Math.min(total, source.maxRows) : source.maxRows;
        ctx.progress(Math.min(1, read / Math.max(1, target)), `Imported ${read} / ${target} rows${skipped ? ` (${skipped} skipped)` : ''}`);
        if (total !== null && offset >= total) break;
        if (page.rows.length < length) break;
      }
      if (read > 0 && skipped === read) {
        throw new Error(`None of the ${read} rows of ${source.repo} could be converted to ${ctx.kind} examples. Check the column mapping.`);
      }
      return;
    }
    case 'synthetic': {
      const ollama = await requireTeacher(ctx, source.teacherModel);
      ctx.progress(0, 'Writing prompts');
      const prompts = await generateSyntheticPrompts(ollama, source.teacherModel, source.topic, source.count, {
        signal: ctx.signal,
        onProgress: (n) => ctx.progress(0.3 * (n / source.count), `Wrote ${n} / ${source.count} prompts`),
      });
      if (prompts.length === 0) throw new Error('The teacher did not produce any prompts.');
      let done = 0;
      let failures = 0;
      await mapLimit(
        prompts,
        2,
        async (prompt) => {
          try {
            const answer = await teacherAnswer(ollama, source.teacherModel, prompt, { signal: ctx.signal });
            if (answer) {
              if (ctx.kind === 'preference') {
                const worse = await flawedAnswer(ollama, source.teacherModel, prompt, answer, { signal: ctx.signal });
                if (worse && worse !== answer) await ctx.add([{ prompt, chosen: answer, rejected: worse }]);
              } else {
                await ctx.add([{ messages: [{ role: 'user', content: prompt }, { role: 'assistant', content: answer }] }]);
              }
            }
          } catch (err) {
            if (isAbortError(err) || ctx.signal.aborted) throw err;
            failures++;
          }
          done++;
          ctx.progress(0.3 + 0.7 * (done / prompts.length), `Answered ${done} / ${prompts.length} prompts${failures ? ` (${failures} failed)` : ''}`);
        },
        ctx.signal,
      );
      if (failures === prompts.length) throw new Error('The teacher failed to answer the prompts.');
      return;
    }
    case 'urls': {
      const chunks: { label: string; text: string }[] = [];
      const errors: string[] = [];
      let i = 0;
      for (const url of source.urls) {
        throwIfAborted(ctx.signal);
        ctx.progress((0.2 * i) / source.urls.length, `Fetching ${url}`);
        try {
          const page = await fetchUrlText(ctx.deps.fetch, url, ctx.signal);
          for (const text of chunkText(page.text)) chunks.push({ label: `Source: ${page.title ? `${page.title} (${url})` : url}`, text });
        } catch (err) {
          if (ctx.signal.aborted) throw err;
          errors.push((err as Error).message);
        }
        i++;
      }
      if (chunks.length === 0) throw new Error(`No text could be read from the URLs${errors.length ? `: ${errors[0]}` : '.'}`);
      await qaFromChunks(ctx, chunks.slice(0, MAX_BUILD_CHUNKS), source.teacherModel, source.pairsPerChunk, 0.2, 0.8);
      return;
    }
    case 'upload':
    case 'manual':
    case 'collector':
      // examples of these sources arrive through upload / the editor / a data collector, not a build
      return;
  }
}

// ───────────────────────────── store ─────────────────────────────

export interface DatasetStoreOptions {
  /** <training>/datasets */
  dir: string;
  emit(event: ServerEvent): void;
  /** dataset_updated throttle during builds (ms), default 500 */
  eventThrottleMs?: number;
}

function sanitizeInfo(raw: unknown, id: string): DatasetInfo | null {
  if (!isPlainObject(raw) || raw.id !== id) return null;
  const now = Date.now();
  return {
    id,
    name: typeof raw.name === 'string' && raw.name ? raw.name : id,
    description: typeof raw.description === 'string' ? raw.description : '',
    kind: raw.kind === 'preference' ? 'preference' : 'chat',
    createdAt: typeof raw.createdAt === 'number' ? raw.createdAt : now,
    updatedAt: typeof raw.updatedAt === 'number' ? raw.updatedAt : now,
    examples: typeof raw.examples === 'number' && raw.examples >= 0 ? raw.examples : 0,
    tokensEstimate: typeof raw.tokensEstimate === 'number' && raw.tokensEstimate >= 0 ? raw.tokensEstimate : 0,
    sources: Array.isArray(raw.sources) ? (raw.sources.filter((s) => isPlainObject(s) && typeof s.kind === 'string') as DatasetSource[]) : [],
    building: raw.building === true,
    buildProgress: typeof raw.buildProgress === 'number' ? raw.buildProgress : null,
    buildDetail: typeof raw.buildDetail === 'string' ? raw.buildDetail : null,
    error: typeof raw.error === 'string' ? raw.error : null,
  };
}

/** Streams the non-empty lines of a JSONL file. */
async function forEachLine(file: string, onLine: (line: string, index: number) => boolean | void): Promise<void> {
  let stream: fs.ReadStream;
  try {
    await fsp.access(file);
    stream = fs.createReadStream(file, { encoding: 'utf8' });
  } catch {
    return;
  }
  const rl = readline.createInterface({ input: stream, crlfDelay: Infinity });
  let index = 0;
  try {
    for await (const raw of rl) {
      const line = raw.trim();
      if (!line) continue;
      if (onLine(line, index++) === false) break;
    }
  } finally {
    rl.close();
    stream.destroy();
  }
}

export class DatasetStore {
  private readonly items = new Map<string, DatasetInfo>();
  private readonly locks = new Map<string, Promise<unknown>>();
  private readonly builds = new Map<string, { controller: AbortController; done: Promise<void> }>();
  private readonly throttles = new Map<string, ReturnType<typeof createThrottle>>();
  private readonly saves = new Map<string, Promise<void>>();
  private closed = false;

  constructor(private readonly opts: DatasetStoreOptions) {}

  dirOf(id: string): string {
    return path.join(this.opts.dir, id);
  }

  examplesFile(id: string): string {
    return path.join(this.dirOf(id), 'examples.jsonl');
  }

  /** Loads every dataset; builds that were running are marked interrupted (examples written so far are kept). */
  load(): void {
    fs.mkdirSync(this.opts.dir, { recursive: true });
    for (const name of fs.readdirSync(this.opts.dir)) {
      if (!TRAINING_ID_RE.test(name) || !name.startsWith('ds_')) continue;
      const info = sanitizeInfo(readJsonSync(path.join(this.opts.dir, name, 'dataset.json')), name);
      if (!info) continue;
      this.items.set(name, info);
      if (info.building) {
        info.building = false;
        info.buildProgress = null;
        info.buildDetail = null;
        info.error = INTERRUPTED_BUILD;
        void this.withLock(name, () => this.recount(name)).catch(() => {});
      }
    }
  }

  list(): DatasetInfo[] {
    return [...this.items.values()].sort((a, b) => b.createdAt - a.createdAt).map((d) => structuredClone(d));
  }

  get(id: string): DatasetInfo | undefined {
    const d = this.items.get(id);
    return d ? structuredClone(d) : undefined;
  }

  has(id: string): boolean {
    return this.items.has(id);
  }

  require(id: string): DatasetInfo {
    const d = this.get(id);
    if (!d) throw new HttpError(404, 'Dataset not found.');
    return d;
  }

  isBuilding(id: string): boolean {
    return this.builds.has(id);
  }

  private info(id: string): DatasetInfo {
    const d = this.items.get(id);
    if (!d) throw new HttpError(404, 'Dataset not found.');
    return d;
  }

  private withLock<T>(id: string, fn: () => Promise<T>): Promise<T> {
    const prev = this.locks.get(id) ?? Promise.resolve();
    const run = prev.catch(() => {}).then(fn);
    const tail = run.catch(() => {});
    this.locks.set(id, tail);
    void tail.then(() => {
      if (this.locks.get(id) === tail) this.locks.delete(id);
    });
    return run;
  }

  private persist(id: string): Promise<void> {
    const info = this.items.get(id);
    if (!info) return Promise.resolve();
    const snapshot = structuredClone(info);
    const prev = this.saves.get(id) ?? Promise.resolve();
    const next = prev
      .catch(() => {})
      .then(() => (this.items.has(id) ? writeJson(path.join(this.dirOf(id), 'dataset.json'), snapshot) : undefined))
      .catch((err) => console.error(`[localclaude] could not save dataset ${id}:`, (err as Error).message));
    this.saves.set(id, next);
    return next;
  }

  private emitNow(id: string): void {
    const info = this.items.get(id);
    if (info) this.opts.emit({ type: 'dataset_updated', dataset: structuredClone(info) });
  }

  private throttleFor(id: string) {
    let t = this.throttles.get(id);
    if (!t) {
      t = createThrottle(this.opts.eventThrottleMs ?? 500, () => this.emitNow(id));
      this.throttles.set(id, t);
    }
    return t;
  }

  /** Persists and emits (immediately, or throttled during builds). */
  private touch(id: string, throttled = false): Promise<void> {
    const info = this.items.get(id);
    if (!info) return Promise.resolve();
    info.updatedAt = Date.now();
    if (throttled) this.throttleFor(id).schedule();
    else {
      this.throttles.get(id)?.cancel();
      this.emitNow(id);
    }
    return this.persist(id);
  }

  async create(raw: unknown): Promise<DatasetInfo> {
    if (this.closed) throw new HttpError(503, 'Somnus is shutting down.');
    if (!isPlainObject(raw)) throw badRequest('Request body must be a JSON object.');
    const name = reqString(raw.name, 'name', 120);
    const description = typeof raw.description === 'string' ? raw.description.trim().slice(0, 4000) : '';
    if (raw.kind !== 'chat' && raw.kind !== 'preference') throw badRequest('"kind" must be "chat" or "preference".');
    const now = Date.now();
    const info: DatasetInfo = {
      id: newTrainingId('ds'),
      name,
      description,
      kind: raw.kind,
      createdAt: now,
      updatedAt: now,
      examples: 0,
      tokensEstimate: 0,
      sources: [],
      building: false,
      buildProgress: null,
      buildDetail: null,
      error: null,
    };
    await fsp.mkdir(this.dirOf(info.id), { recursive: true });
    await fsp.writeFile(this.examplesFile(info.id), '', 'utf8');
    this.items.set(info.id, info);
    await this.touch(info.id);
    return structuredClone(info);
  }

  async delete(id: string): Promise<boolean> {
    if (!this.items.has(id)) return false;
    await this.cancelBuild(id);
    await this.withLock(id, async () => {
      this.items.delete(id);
      this.throttles.get(id)?.cancel();
      this.throttles.delete(id);
      await (this.saves.get(id) ?? Promise.resolve());
      this.saves.delete(id);
      await removePath(this.dirOf(id));
    });
    this.opts.emit({ type: 'dataset_deleted', datasetId: id });
    return true;
  }

  async page(id: string, offset: number, limit: number): Promise<DatasetExamplesPage> {
    const info = this.info(id);
    const start = Math.max(0, Math.floor(offset));
    const count = Math.max(1, Math.min(500, Math.floor(limit)));
    const examples: TrainingExample[] = [];
    await this.withLock(id, () =>
      forEachLine(this.examplesFile(id), (line, index) => {
        if (index < start) return;
        if (examples.length >= count) return false;
        try {
          examples.push(JSON.parse(line) as TrainingExample);
        } catch {
          examples.push({ messages: [] });
        }
      }),
    );
    return { offset: start, limit: count, total: info.examples, examples };
  }

  /** Every valid example of a dataset (in file order). */
  async readAll(id: string): Promise<TrainingExample[]> {
    const info = this.info(id);
    const out: TrainingExample[] = [];
    await this.withLock(id, () =>
      forEachLine(this.examplesFile(id), (line) => {
        try {
          const res = normalizeExample(JSON.parse(line), info.kind);
          if (res.ok) out.push(res.example);
        } catch {
          /* corrupt line — skip */
        }
      }),
    );
    return out;
  }

  /** Appends examples; returns the number written. */
  async append(id: string, examples: TrainingExample[], opts: { throttled?: boolean } = {}): Promise<number> {
    if (examples.length === 0) return 0;
    return this.withLock(id, () => this.appendUnlocked(id, examples, opts.throttled ?? false));
  }

  /** Writes examples and updates the counts. Call inside the dataset lock. */
  private async appendUnlocked(id: string, examples: TrainingExample[], throttled: boolean): Promise<number> {
    const info = this.info(id);
    if (examples.length === 0) return 0;
    const text = examples.map((e) => JSON.stringify(e)).join('\n') + '\n';
    await withFsRetry(() => fsp.appendFile(this.examplesFile(id), text, 'utf8'));
    info.examples += examples.length;
    info.tokensEstimate += estimateTokens(examples.reduce((n, e) => n + exampleChars(e), 0));
    await this.touch(id, throttled);
    return examples.length;
  }

  private async readHashes(id: string): Promise<Set<string>> {
    const hashes = new Set<string>();
    await forEachLine(this.examplesFile(id), (line) => {
      try {
        hashes.add(exampleHash(JSON.parse(line) as TrainingExample));
      } catch {
        /* corrupt line — it can't be a duplicate of anything */
      }
    });
    return hashes;
  }

  /** exampleHash() of every example in the dataset (data collectors dedupe new examples against it). */
  async exampleHashes(id: string): Promise<Set<string>> {
    this.info(id);
    return this.withLock(id, () => this.readHashes(id));
  }

  /**
   * Appends examples produced outside a build (data collectors, SPEC-PHASE3 §10.2) and records `source` once.
   * Rows that aren't valid for the dataset kind are skipped, and so are exact duplicates (same exampleHash) of
   * existing examples or of each other — the returned DatasetInfo carries the real counts. Emits dataset_updated.
   */
  async appendExamples(id: string, examples: TrainingExample[], source: DatasetSource): Promise<DatasetInfo> {
    if (this.closed) throw new HttpError(503, 'Somnus is shutting down.');
    const info = this.info(id);
    if (!Array.isArray(examples)) throw badRequest('"examples" must be a list.');
    if (!isPlainObject(source) || typeof source.kind !== 'string') throw badRequest('"source.kind" is required.');
    if (source.kind === 'collector' && (typeof source.collectorId !== 'string' || !source.collectorId)) {
      throw badRequest('A collector source needs a "collectorId".');
    }
    const valid: TrainingExample[] = [];
    for (const value of examples) {
      const res = normalizeExample(value, info.kind);
      if (res.ok) valid.push(res.example);
    }
    await this.withLock(id, async () => {
      const current = this.info(id);
      if (valid.length > 0) {
        const seen = await this.readHashes(id);
        const fresh = valid.filter((e) => {
          const hash = exampleHash(e);
          if (seen.has(hash)) return false;
          seen.add(hash);
          return true;
        });
        await this.appendUnlocked(id, fresh, false);
      }
      if (!current.sources.some((s) => sameSource(s, source))) current.sources.push(structuredClone(source));
      await this.touch(id);
    });
    return this.require(id);
  }

  /** Validates request examples (HttpError 400 naming the first bad one) and appends them. */
  async addExamples(id: string, raw: unknown): Promise<DatasetInfo> {
    const info = this.info(id);
    if (!Array.isArray(raw) || raw.length === 0) throw badRequest('"examples" must be a non-empty list.');
    if (raw.length > 10_000) throw badRequest('At most 10000 examples per request.');
    const examples: TrainingExample[] = [];
    raw.forEach((value, i) => {
      const res = normalizeExample(value, info.kind);
      if (!res.ok) throw badRequest(`Example ${i + 1}: ${res.error}.`);
      examples.push(res.example);
    });
    await this.append(id, examples);
    await this.withLock(id, async () => {
      const current = this.info(id);
      if (!current.sources.some((s) => s.kind === 'manual')) {
        current.sources.push({ kind: 'manual' });
        await this.touch(id);
      }
    });
    return this.require(id);
  }

  /** Imports JSONL text (invalid lines are skipped and summarized; 400 when nothing is usable). */
  async importJsonl(id: string, text: string, filename: string): Promise<DatasetInfo> {
    const info = this.info(id);
    if (this.builds.has(id)) throw new HttpError(409, 'Wait until the current build finishes.');
    const parsed = parseJsonl(text, info.kind);
    if (parsed.examples.length === 0) {
      const first = parsed.errors.slice(0, 3).map((e) => `line ${e.line}: ${e.message}`).join('; ');
      throw badRequest(parsed.total === 0 ? 'The file is empty.' : `No valid ${info.kind} examples found (${first}).`);
    }
    await this.append(id, parsed.examples);
    await this.withLock(id, async () => {
      const current = this.info(id);
      current.sources.push({ kind: 'upload', filename: path.basename(filename || 'upload.jsonl').slice(0, 255) });
      current.error = null;
      current.buildDetail =
        parsed.invalid > 0
          ? `Imported ${parsed.examples.length} examples from ${filename}; skipped ${parsed.invalid} invalid line${parsed.invalid === 1 ? '' : 's'} (${parsed.errors
              .slice(0, 2)
              .map((e) => `line ${e.line}: ${e.message}`)
              .join('; ')}).`
          : `Imported ${parsed.examples.length} examples from ${filename}.`;
      await this.touch(id);
    });
    return this.require(id);
  }

  async deleteExample(id: string, index: number): Promise<DatasetInfo> {
    this.info(id);
    if (this.builds.has(id)) throw new HttpError(409, 'Wait until the current build finishes before deleting examples.');
    if (!Number.isInteger(index) || index < 0) throw new HttpError(404, 'Example not found.');
    await this.withLock(id, async () => {
      const info = this.info(id);
      if (index >= info.examples) throw new HttpError(404, 'Example not found.');
      await this.rewrite(id, (_line, i) => i !== index);
      await this.touch(id);
    });
    return this.require(id);
  }

  /** Rewrites examples.jsonl keeping lines for which `keep` is true; recounts. Call inside the lock. */
  private async rewrite(id: string, keep: (line: string, index: number) => boolean): Promise<void> {
    const info = this.info(id);
    const file = this.examplesFile(id);
    const tmp = `${file}.${process.pid}.${Date.now()}.tmp`;
    const out = fs.createWriteStream(tmp, { encoding: 'utf8' });
    let examples = 0;
    let chars = 0;
    try {
      await forEachLine(file, (line, index) => {
        if (!keep(line, index)) return;
        out.write(`${line}\n`);
        examples++;
        try {
          chars += exampleChars(JSON.parse(line) as TrainingExample);
        } catch {
          chars += line.length;
        }
      });
      await new Promise<void>((resolve, reject) => out.end((err?: Error | null) => (err ? reject(err) : resolve())));
      await withFsRetry(() => fsp.rename(tmp, file));
    } catch (err) {
      out.destroy();
      await fsp.rm(tmp, { force: true }).catch(() => {});
      throw err;
    }
    info.examples = examples;
    info.tokensEstimate = estimateTokens(chars);
  }

  private async recount(id: string): Promise<void> {
    const info = this.items.get(id);
    if (!info) return;
    let examples = 0;
    let chars = 0;
    await forEachLine(this.examplesFile(id), (line) => {
      examples++;
      try {
        chars += exampleChars(JSON.parse(line) as TrainingExample);
      } catch {
        chars += line.length;
      }
    });
    info.examples = examples;
    info.tokensEstimate = estimateTokens(chars);
    await this.persist(id);
  }

  /** Records a source and starts its build in the background (manual sources are only recorded). */
  async addSource(id: string, raw: unknown, deps: DatasetBuildDeps): Promise<DatasetInfo> {
    if (this.closed) throw new HttpError(503, 'Somnus is shutting down.');
    const info = this.info(id);
    const source = validateSource(raw, info.kind);
    if (source.kind === 'upload') throw badRequest('Upload JSONL files with POST /api/training/datasets/:id/upload.');
    if (source.kind === 'manual') {
      await this.withLock(id, async () => {
        const current = this.info(id);
        if (!current.sources.some((s) => s.kind === 'manual')) current.sources.push(source);
        await this.touch(id);
      });
      return this.require(id);
    }
    if (this.builds.has(id)) throw new HttpError(409, 'This dataset is already being built. Wait for it to finish or delete it.');
    const controller = new AbortController();
    info.sources.push(source);
    info.building = true;
    info.buildProgress = 0;
    info.buildDetail = 'Starting…';
    info.error = null;
    await this.touch(id);
    const seen = new Set<string>();
    let added = 0;
    const ctx: BuildContext = {
      kind: info.kind,
      signal: controller.signal,
      deps,
      progress: (fraction, detail) => {
        const current = this.items.get(id);
        if (!current || controller.signal.aborted) return;
        current.buildProgress = fraction === null ? null : Math.max(0, Math.min(1, fraction));
        current.buildDetail = detail;
        void this.touch(id, true);
      },
      add: async (examples) => {
        throwIfAborted(controller.signal);
        const fresh = examples.filter((e) => {
          const key = exampleKey(e);
          if (seen.has(key)) return false;
          seen.add(key);
          return true;
        });
        const n = await this.append(id, fresh, { throttled: true });
        added += n;
        return n;
      },
    };
    const done = (async () => {
      let error: string | null = null;
      try {
        await buildFromSource(ctx, source);
      } catch (err) {
        error = controller.signal.aborted || isAbortError(err) ? 'Build cancelled.' : (err as Error).message || 'The build failed.';
      }
      this.builds.delete(id);
      await this.withLock(id, async () => {
        const current = this.items.get(id);
        if (!current) return;
        current.building = false;
        current.buildProgress = null;
        current.error = error;
        current.buildDetail = `Added ${added} example${added === 1 ? '' : 's'} from ${describeSource(source)}.`;
        await this.touch(id);
      });
    })();
    this.builds.set(id, { controller, done });
    return this.require(id);
  }

  async cancelBuild(id: string): Promise<void> {
    const build = this.builds.get(id);
    if (!build) return;
    build.controller.abort();
    await build.done.catch(() => {});
  }

  async shutdown(): Promise<void> {
    this.closed = true;
    await Promise.allSettled([...this.builds.keys()].map((id) => this.cancelBuild(id)));
    for (const t of this.throttles.values()) t.flush();
    await Promise.allSettled([...this.saves.values()]);
  }
}

/** Same source entry (collectors by id; other kinds by value). */
export function sameSource(a: DatasetSource, b: DatasetSource): boolean {
  if (a.kind === 'collector' && b.kind === 'collector') return a.collectorId === b.collectorId;
  return a.kind === b.kind && JSON.stringify(a) === JSON.stringify(b);
}

export function describeSource(source: DatasetSource): string {
  switch (source.kind) {
    case 'folder':
      return `folder ${source.path}`;
    case 'sessions':
      return `${source.sessionIds.length} chat session${source.sessionIds.length === 1 ? '' : 's'}`;
    case 'claude':
      return source.projects.length === 0 ? 'Claude Code chats (all projects)' : `Claude Code chats (${source.projects.length} project${source.projects.length === 1 ? '' : 's'})`;
    case 'huggingface':
      return `Hugging Face ${source.repo}`;
    case 'synthetic':
      return `synthetic data about "${truncateText(source.topic, 60)}"`;
    case 'urls':
      return `${source.urls.length} URL${source.urls.length === 1 ? '' : 's'}`;
    case 'upload':
      return source.filename;
    case 'manual':
      return 'manual entry';
    case 'collector':
      return `data collector ${source.collectorId}`;
  }
}

/** Loads the examples of several datasets for training: chat conversations and preference pairs separately. */
export async function loadTrainingExamples(store: DatasetStore, ids: string[]): Promise<{ chat: ChatExample[]; preference: PreferenceExample[] }> {
  const chat: ChatExample[] = [];
  const preference: PreferenceExample[] = [];
  for (const id of ids) {
    if (!store.has(id)) throw new Error(`Dataset ${id} no longer exists.`);
    for (const ex of await store.readAll(id)) {
      if (isChatExample(ex)) chat.push(ex);
      else preference.push(ex);
    }
  }
  return { chat, preference };
}
