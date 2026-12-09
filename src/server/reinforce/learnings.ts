import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import { pathKey, writeFileAtomic } from '../config';

/**
 * Learnings memory (SPEC-PHASE3.md §4.2): lessons learned by Reinforce runs, stored as Markdown bullet lists.
 *  - project: `<workspace>/.localclaude/LEARNINGS.md` (≤ 40 lessons)
 *  - global:  `<dataDir>/learnings/GLOBAL.md` (lessons marked general, ≤ 60)
 * Duplicates (same normalized text, or token Jaccard similarity ≥ 0.8) are merged; the oldest lessons are dropped
 * when a file is full. The code system prompt includes both files via {@link buildLessonsPromptSection}.
 */

export const PROJECT_LESSONS_MAX = 40;
export const GLOBAL_LESSONS_MAX = 60;
export const RUN_LESSONS_MAX = 40;
export const LESSONS_PROMPT_MAX_BYTES = 6 * 1024;
export const DUPLICATE_JACCARD = 0.8;
export const LESSONS_PROMPT_HEADING = '# Lessons learned (from previous runs)';

const MIN_LESSON_CHARS = 6;
const MAX_LESSON_CHARS = 300;
const MAX_FILE_BYTES = 256 * 1024;

export function projectLearningsFile(workspace: string): string {
  return path.join(workspace, '.localclaude', 'LEARNINGS.md');
}

export function globalLearningsFile(dataDir: string): string {
  return path.join(dataDir, 'learnings', 'GLOBAL.md');
}

/** One-line, trimmed lesson text without bullet markers or wrapping quotes; null when unusable. */
export function cleanLesson(raw: unknown): string | null {
  if (typeof raw !== 'string') return null;
  let t = raw.replace(/\s+/g, ' ').trim();
  t = t.replace(/^(?:[-*•+]|\d{1,3}[.)])\s+/, '').trim();
  t = t.replace(/^["'“”‘’`]+|["'“”‘’`]+$/g, '').trim();
  if (t.length < MIN_LESSON_CHARS) return null;
  if (t.length > MAX_LESSON_CHARS) t = `${t.slice(0, MAX_LESSON_CHARS - 1).trimEnd()}…`;
  return t;
}

/** Normalized comparison key: lower case, letters and digits only, single spaces. */
export function lessonKey(text: string): string {
  return text
    .normalize('NFKC')
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, ' ')
    .trim();
}

export function lessonTokens(text: string): Set<string> {
  const key = lessonKey(text);
  return new Set(key ? key.split(' ') : []);
}

export function jaccard(a: ReadonlySet<string>, b: ReadonlySet<string>): number {
  if (a.size === 0 && b.size === 0) return 1;
  let intersection = 0;
  for (const token of a) if (b.has(token)) intersection++;
  const union = a.size + b.size - intersection;
  return union === 0 ? 0 : intersection / union;
}

export function isDuplicateLesson(a: string, b: string): boolean {
  const ka = lessonKey(a);
  const kb = lessonKey(b);
  if (!ka || !kb) return false;
  if (ka === kb) return true;
  return jaccard(lessonTokens(a), lessonTokens(b)) >= DUPLICATE_JACCARD;
}

/**
 * Merges `incoming` into `existing` (oldest first). A duplicate of an existing lesson refreshes it (moves it to the
 * end) instead of being added. Keeps at most `max` lessons by dropping the oldest. Returns the merged list and the
 * lessons that are new (and survived the cap).
 */
export function mergeLessons(
  existing: readonly string[],
  incoming: readonly unknown[],
  max: number,
): { lessons: string[]; added: string[] } {
  const lessons: string[] = [];
  for (const raw of existing) {
    const l = cleanLesson(raw);
    if (l && !lessons.some((e) => isDuplicateLesson(e, l))) lessons.push(l);
  }
  const added: string[] = [];
  for (const raw of incoming) {
    const l = cleanLesson(raw);
    if (!l) continue;
    const idx = lessons.findIndex((e) => isDuplicateLesson(e, l));
    if (idx >= 0) {
      const [kept] = lessons.splice(idx, 1);
      lessons.push(kept);
      continue;
    }
    lessons.push(l);
    added.push(l);
  }
  const limit = Math.max(0, Math.floor(max));
  while (lessons.length > limit) {
    const dropped = lessons.shift()!;
    const i = added.indexOf(dropped);
    if (i >= 0) added.splice(i, 1);
  }
  return { lessons, added };
}

/** Bullet lines (`- lesson` / `* lesson`) of a learnings Markdown file. */
export function parseLearningsMarkdown(text: string): string[] {
  const out: string[] = [];
  for (const line of text.replace(/^﻿/, '').split(/\r?\n/)) {
    const m = /^\s*[-*]\s+(.+?)\s*$/.exec(line);
    if (!m) continue;
    const l = cleanLesson(m[1]);
    if (l) out.push(l);
  }
  return out;
}

export function renderLearningsMarkdown(kind: 'project' | 'global', lessons: readonly string[]): string {
  const title = kind === 'project' ? '# Lessons learned' : '# Lessons learned (general)';
  const note =
    kind === 'project'
      ? '<!-- Maintained by Somnus AI DevTool Reinforce runs in this project. One lesson per bullet; edit or delete freely. -->'
      : '<!-- General lessons from Somnus AI DevTool Reinforce runs, shared by all projects. One lesson per bullet; edit or delete freely. -->';
  return `${title}\n\n${note}\n\n${lessons.map((l) => `- ${l}`).join('\n')}${lessons.length ? '\n' : ''}`;
}

function readHead(file: string): string | null {
  let fd: number;
  try {
    fd = fs.openSync(file, 'r');
  } catch {
    return null;
  }
  try {
    const size = fs.fstatSync(fd).size;
    const len = Math.min(size, MAX_FILE_BYTES);
    const buf = Buffer.alloc(len);
    fs.readSync(fd, buf, 0, len, 0);
    return buf.toString('utf8');
  } catch {
    return null;
  } finally {
    fs.closeSync(fd);
  }
}

export function readLessonsSync(file: string): string[] {
  const text = readHead(file);
  return text ? parseLearningsMarkdown(text) : [];
}

export async function readLessons(file: string): Promise<string[]> {
  try {
    const text = await fsp.readFile(file, 'utf8');
    return parseLearningsMarkdown(text.length > MAX_FILE_BYTES ? text.slice(0, MAX_FILE_BYTES) : text);
  } catch {
    return [];
  }
}

const fileLocks = new Map<string, Promise<unknown>>();

/** Serializes read-modify-write cycles per file (several runs may learn at the same time). */
function withFileLock<T>(file: string, fn: () => Promise<T>): Promise<T> {
  const key = pathKey(file);
  const previous = fileLocks.get(key) ?? Promise.resolve();
  const next = previous.catch(() => undefined).then(fn);
  fileLocks.set(key, next);
  next
    .finally(() => {
      if (fileLocks.get(key) === next) fileLocks.delete(key);
    })
    .catch(() => undefined);
  return next;
}

async function updateLessonsFile(
  file: string,
  kind: 'project' | 'global',
  incoming: readonly string[],
  max: number,
): Promise<string[]> {
  if (!incoming.length) return [];
  return withFileLock(file, async () => {
    const existing = await readLessons(file);
    const { lessons, added } = mergeLessons(existing, incoming, max);
    const unchanged = lessons.length === existing.length && lessons.every((l, i) => l === existing[i]);
    if (!unchanged) await writeFileAtomic(file, renderLearningsMarkdown(kind, lessons));
    return added;
  });
}

export interface LessonInput {
  text: string;
  /** true → also stored in the global file (useful beyond this project) */
  general: boolean;
}

/** Merges lessons into the project file (all) and the global file (general ones). Returns the newly added lessons. */
export async function recordLessons(opts: {
  workspace: string | null;
  dataDir: string | null;
  lessons: readonly LessonInput[];
}): Promise<{ project: string[]; global: string[] }> {
  const all = opts.lessons.map((l) => l.text);
  const general = opts.lessons.filter((l) => l.general).map((l) => l.text);
  const project = opts.workspace
    ? await updateLessonsFile(projectLearningsFile(opts.workspace), 'project', all, PROJECT_LESSONS_MAX)
    : [];
  const global = opts.dataDir
    ? await updateLessonsFile(globalLearningsFile(opts.dataDir), 'global', general, GLOBAL_LESSONS_MAX)
    : [];
  return { project, global };
}

function bytes(text: string): number {
  return Buffer.byteLength(text, 'utf8');
}

/** Picks the newest lessons that fit `budget` bytes (as `- lesson\n` lines), returned in their original order. */
function pickNewest(lessons: readonly string[], budget: number): string[] {
  const chosen: number[] = [];
  let used = 0;
  for (let i = lessons.length - 1; i >= 0; i--) {
    const cost = bytes(`- ${lessons[i]}\n`);
    if (used + cost > budget) continue;
    used += cost;
    chosen.push(i);
  }
  return chosen.sort((a, b) => a - b).map((i) => lessons[i]);
}

/**
 * The "# Lessons learned (from previous runs)" section for the code system prompt (≤ `maxBytes`, default 6 KB):
 * project lessons first, then general lessons that are not already covered. Null when there are none.
 */
export function buildLessonsPromptSection(
  workspace: string | null,
  dataDir: string | null,
  maxBytes: number = LESSONS_PROMPT_MAX_BYTES,
): string | null {
  const project = workspace ? readLessonsSync(projectLearningsFile(workspace)) : [];
  const global = (dataDir ? readLessonsSync(globalLearningsFile(dataDir)) : []).filter(
    (g) => !project.some((p) => isDuplicateLesson(p, g)),
  );
  if (!project.length && !global.length) return null;
  const intro = `${LESSONS_PROMPT_HEADING}\nLessons from earlier autonomous runs. Apply them when they are relevant to the task.`;
  const projectHeading = '\n\n## This project\n';
  const globalHeading = '\n\n## General\n';
  let budget = maxBytes - bytes(intro);
  const parts = [intro];
  if (project.length && budget > bytes(projectHeading) + 10) {
    const picked = pickNewest(project, budget - bytes(projectHeading));
    if (picked.length) {
      const block = `${projectHeading}${picked.map((l) => `- ${l}`).join('\n')}`;
      parts.push(block);
      budget -= bytes(block) + 1;
    }
  }
  if (global.length && budget > bytes(globalHeading) + 10) {
    const picked = pickNewest(global, budget - bytes(globalHeading));
    if (picked.length) parts.push(`${globalHeading}${picked.map((l) => `- ${l}`).join('\n')}`);
  }
  return parts.length > 1 ? parts.join('') : null;
}
