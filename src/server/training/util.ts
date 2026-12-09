import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import { randomBytes } from 'node:crypto';
import { withFsRetry, writeFileAtomic } from '../config';

/** Small helpers shared by the training modules (SPEC-PHASE3.md §5.2). */

// ───────────────────────────── ids ─────────────────────────────

export const TRAINING_ID_RE = /^(?:ds|job)_[a-f0-9]{12}$/;

export function newTrainingId(prefix: 'ds' | 'job'): string {
  return `${prefix}_${randomBytes(6).toString('hex')}`;
}

// ───────────────────────────── json files ─────────────────────────────

export function readJsonSync<T>(file: string): T | null {
  try {
    return JSON.parse(fs.readFileSync(file, 'utf8').replace(/^﻿/, '')) as T;
  } catch {
    return null;
  }
}

export async function readJson<T>(file: string): Promise<T | null> {
  try {
    return JSON.parse((await fsp.readFile(file, 'utf8')).replace(/^﻿/, '')) as T;
  } catch {
    return null;
  }
}

export function writeJson(file: string, value: unknown): Promise<void> {
  return writeFileAtomic(file, JSON.stringify(value, null, 2) + '\n');
}

/** Recursive delete with Windows lock retries. Never throws for a missing path. */
export async function removePath(target: string): Promise<void> {
  await withFsRetry(() => fsp.rm(target, { recursive: true, force: true, maxRetries: 3, retryDelay: 100 }));
}

export function exists(p: string): boolean {
  try {
    fs.accessSync(p);
    return true;
  } catch {
    return false;
  }
}

// ───────────────────────────── async ─────────────────────────────

export function abortError(message = 'Aborted'): DOMException {
  return new DOMException(message, 'AbortError');
}

export function isAbortError(err: unknown): boolean {
  if (!err || typeof err !== 'object') return false;
  const e = err as { name?: unknown; code?: unknown };
  return e.name === 'AbortError' || e.code === 'ABORT_ERR' || (e.name === 'OllamaError' && e.code === 'aborted');
}

export function throwIfAborted(signal: AbortSignal | undefined): void {
  if (signal?.aborted) throw abortError();
}

export function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(abortError());
      return;
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(abortError());
    };
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

/** Runs `fn` over items with at most `limit` in flight; results keep input order. Stops early on abort. */
export async function mapLimit<T, R>(
  items: readonly T[],
  limit: number,
  fn: (item: T, index: number) => Promise<R>,
  signal?: AbortSignal,
): Promise<R[]> {
  const results = new Array<R>(items.length);
  let next = 0;
  const workers = Array.from({ length: Math.max(1, Math.min(limit, items.length)) }, async () => {
    while (next < items.length) {
      throwIfAborted(signal);
      const i = next++;
      results[i] = await fn(items[i], i);
    }
  });
  await Promise.all(workers);
  return results;
}

/** Leading + trailing throttle: `fn` runs at most once per `ms`; the last schedule() within a window always runs. */
export function createThrottle(ms: number, fn: () => void): { schedule(): void; flush(): void; cancel(): void } {
  let last = 0;
  let timer: NodeJS.Timeout | null = null;
  const run = () => {
    timer = null;
    last = Date.now();
    fn();
  };
  return {
    schedule() {
      if (timer) return;
      const wait = last + ms - Date.now();
      if (wait <= 0) run();
      else {
        timer = setTimeout(run, wait);
        timer.unref?.();
      }
    },
    flush() {
      if (timer) {
        clearTimeout(timer);
        run();
      }
    },
    cancel() {
      if (timer) clearTimeout(timer);
      timer = null;
    },
  };
}

// ───────────────────────────── text ─────────────────────────────

/** Token estimate used everywhere in Train: chars / 3.5. */
export function estimateTokens(chars: number): number {
  return Math.ceil(Math.max(0, chars) / 3.5);
}

/** Lower-case, collapse whitespace and punctuation — for exact-duplicate detection. */
export function normalizeForDedupe(text: string): string {
  return text
    .toLowerCase()
    .replace(/[\s\p{P}\p{S}]+/gu, ' ')
    .trim();
}

export function tokenSet(text: string): Set<string> {
  return new Set(normalizeForDedupe(text).split(' ').filter(Boolean));
}

export function jaccard(a: Set<string>, b: Set<string>): number {
  if (a.size === 0 && b.size === 0) return 1;
  let inter = 0;
  const [small, large] = a.size <= b.size ? [a, b] : [b, a];
  for (const t of small) if (large.has(t)) inter++;
  return inter / (a.size + b.size - inter);
}

/** Dedupe helper: exact normalized match or Jaccard ≥ threshold against everything seen so far. */
export class NearDuplicateFilter {
  private readonly exact = new Set<string>();
  private readonly sets: Set<string>[] = [];

  constructor(private readonly threshold = 0.8) {}

  /** True (and remembered) when `text` is new. */
  add(text: string): boolean {
    const norm = normalizeForDedupe(text);
    if (!norm || this.exact.has(norm)) return false;
    const set = tokenSet(norm);
    for (const other of this.sets) {
      if (jaccard(set, other) >= this.threshold) return false;
    }
    this.exact.add(norm);
    this.sets.push(set);
    return true;
  }

  has(text: string): boolean {
    return this.exact.has(normalizeForDedupe(text));
  }

  get size(): number {
    return this.exact.size;
  }
}

/** Deterministic Fisher–Yates shuffle (mulberry32). */
export function seededShuffle<T>(items: readonly T[], seed: number): T[] {
  const out = items.slice();
  let s = seed >>> 0 || 1;
  const rand = () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

/** ~1500 tokens per chunk. */
export const DEFAULT_CHUNK_CHARS = 5250;

/** Splits text into chunks ≤ maxChars at paragraph, then line, then hard boundaries. Empty chunks are dropped. */
export function chunkText(text: string, maxChars = DEFAULT_CHUNK_CHARS): string[] {
  const normalized = text.replace(/\r\n/g, '\n').trim();
  if (!normalized) return [];
  if (normalized.length <= maxChars) return [normalized];
  const pieces: string[] = [];
  const pushPiece = (piece: string) => {
    if (piece.length <= maxChars) {
      pieces.push(piece);
      return;
    }
    const lines = piece.split('\n');
    if (lines.length > 1) {
      for (const line of lines) pushPiece(line);
      return;
    }
    for (let i = 0; i < piece.length; i += maxChars) pieces.push(piece.slice(i, i + maxChars));
  };
  for (const para of normalized.split(/\n{2,}/)) pushPiece(para);
  const chunks: string[] = [];
  let current = '';
  for (const piece of pieces) {
    const joiner = current ? '\n\n' : '';
    if (current.length + joiner.length + piece.length > maxChars && current) {
      chunks.push(current);
      current = piece;
    } else {
      current += joiner + piece;
    }
  }
  if (current.trim()) chunks.push(current);
  return chunks.map((c) => c.trim()).filter(Boolean);
}

export function truncateText(text: string, max: number): string {
  return text.length > max ? `${text.slice(0, Math.max(0, max - 1))}…` : text;
}

/** Keeps the last `maxLines` lines of appended text. */
export class LineTail {
  private lines: string[] = [];
  private partial = '';

  constructor(private readonly maxLines = 300) {}

  push(text: string): void {
    if (!text) return;
    const parts = (this.partial + text.replace(/\r\n/g, '\n')).split('\n');
    this.partial = parts.pop() ?? '';
    for (const p of parts) this.lines.push(p);
    if (this.lines.length > this.maxLines * 2) this.lines = this.lines.slice(-this.maxLines);
  }

  toString(): string {
    const all = this.partial ? [...this.lines, this.partial] : this.lines;
    return all.slice(-this.maxLines).join('\n');
  }

  static from(text: string, maxLines = 300): LineTail {
    const tail = new LineTail(maxLines);
    tail.push(text);
    return tail;
  }
}

export function clampNumber(value: unknown, min: number, max: number, fallback: number): number {
  const n = typeof value === 'number' ? value : typeof value === 'string' && value.trim() ? Number(value) : Number.NaN;
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, n));
}

export function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

export function round1(n: number): number {
  return Math.round(n * 10) / 10;
}

/** Folder size on disk (best effort). */
export async function folderSize(dir: string): Promise<number> {
  let total = 0;
  const walk = async (d: string) => {
    let entries: fs.Dirent[];
    try {
      entries = await fsp.readdir(d, { withFileTypes: true });
    } catch {
      return;
    }
    for (const e of entries) {
      const full = path.join(d, e.name);
      if (e.isDirectory()) await walk(full);
      else {
        try {
          total += (await fsp.stat(full)).size;
        } catch {
          /* ignore */
        }
      }
    }
  };
  await walk(dir);
  return total;
}
