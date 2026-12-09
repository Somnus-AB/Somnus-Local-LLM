import fs from 'node:fs';
import fsp from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import type { Readable } from 'node:stream';
import express, { type Router } from 'express';
import fg from 'fast-glob';
import type { BrowseEntry, BrowseResult, FileSuggestion } from '../../shared/protocol';
import { pathKey } from '../config';
import { HttpError } from '../security';

/** Folder browsing for the workspace picker and fast @-mention file suggestions (SPEC.md §5.4). */

export function queryString(v: unknown): string | undefined {
  if (typeof v === 'string') return v;
  if (Array.isArray(v) && typeof v[0] === 'string') return v[0];
  return undefined;
}

function expandHome(p: string): string {
  if (p === '~') return os.homedir();
  if (p.startsWith('~/') || p.startsWith('~\\')) return path.join(os.homedir(), p.slice(2));
  return p;
}

function resolveUserPath(p: string): string {
  let s = expandHome(p.trim());
  if (/^[a-zA-Z]:$/.test(s)) s += path.sep;
  return path.resolve(s);
}

// ───────────────────────────── browse ─────────────────────────────

const ROOTS_TTL_MS = 10000;
let rootsCache: { at: number; roots: string[] } | null = null;

/** Drive roots on Windows (probing A:–Z:), ["/"] elsewhere. */
export function listRoots(): string[] {
  if (process.platform !== 'win32') return ['/'];
  const now = Date.now();
  if (rootsCache && now - rootsCache.at < ROOTS_TTL_MS) return rootsCache.roots;
  const roots: string[] = [];
  for (let code = 65; code <= 90; code++) {
    const root = `${String.fromCharCode(code)}:\\`;
    try {
      if (fs.existsSync(root)) roots.push(root);
    } catch {
      /* ignore */
    }
  }
  rootsCache = { at: now, roots };
  return roots;
}

const WINDOWS_HIDDEN_ROOT_DIRS = new Set(['system volume information', 'config.msi', 'recovery']);

/** Lists the sub-directories of a folder. `undefined` → home; `''` → drive roots. */
export async function browseDirectory(rawPath: string | undefined): Promise<BrowseResult> {
  const home = os.homedir();
  const roots = listRoots();
  if (rawPath === '') {
    return {
      path: '',
      parent: null,
      entries: roots.map((r) => ({ name: r, path: r, isDirectory: true })),
      roots,
      home,
    };
  }
  const target = rawPath === undefined ? home : resolveUserPath(rawPath);
  let stat: fs.Stats;
  try {
    stat = await fsp.stat(target);
  } catch {
    throw new HttpError(404, `Folder not found: ${target}`);
  }
  if (!stat.isDirectory()) throw new HttpError(400, `Not a folder: ${target}`);
  let dirents: fs.Dirent[];
  try {
    dirents = await fsp.readdir(target, { withFileTypes: true });
  } catch (err) {
    const code = (err as NodeJS.ErrnoException).code;
    throw new HttpError(code === 'EACCES' || code === 'EPERM' ? 403 : 500, `Can't read folder ${target} (${code ?? 'error'}).`);
  }
  const parentDir = path.dirname(target);
  const isRoot = parentDir === target;
  const entries: BrowseEntry[] = [];
  await Promise.all(
    dirents.map(async (d) => {
      if (process.platform === 'win32' && isRoot) {
        if (d.name.startsWith('$') || WINDOWS_HIDDEN_ROOT_DIRS.has(d.name.toLowerCase())) return;
      }
      const full = path.join(target, d.name);
      let isDir = d.isDirectory();
      if (!isDir && d.isSymbolicLink()) {
        try {
          isDir = (await fsp.stat(full)).isDirectory();
        } catch {
          isDir = false;
        }
      }
      if (isDir) entries.push({ name: d.name, path: full, isDirectory: true });
    }),
  );
  entries.sort((a, b) => a.name.localeCompare(b.name, undefined, { sensitivity: 'base', numeric: true }));
  return { path: target, parent: isRoot ? null : parentDir, entries, roots, home };
}

// ───────────────────────────── suggest ─────────────────────────────

export const SUGGEST_IGNORED_DIRS = [
  '.git',
  'node_modules',
  'dist',
  'build',
  'out',
  '.next',
  '.nuxt',
  '.venv',
  'venv',
  '__pycache__',
  'target',
  '.cache',
  'coverage',
  '.turbo',
  '.idea',
  '.vs',
];
const IGNORE_GLOBS = SUGGEST_IGNORED_DIRS.flatMap((d) => [`**/${d}`, `**/${d}/**`]);
export const MAX_SCANNED_ENTRIES = 20000;
const MAX_SCAN_MS = 4000;
const CACHE_TTL_MS = 10000;
const MAX_CACHED_WORKSPACES = 16;
export const MAX_SUGGESTIONS = 50;

export interface IndexedEntry {
  /** workspace-relative, forward slashes, no trailing slash */
  path: string;
  lower: string;
  baseLower: string;
  isDirectory: boolean;
  depth: number;
}

export interface FileIndex {
  entries: IndexedEntry[];
  truncated: boolean;
  builtAt: number;
}

/** Walks a workspace with fast-glob (ignoring heavy dirs), stopping at `maxEntries` or `maxMs`. Never rejects. */
export function scanWorkspace(
  workspace: string,
  opts: { maxEntries?: number; maxMs?: number } = {},
): Promise<FileIndex> {
  const maxEntries = opts.maxEntries ?? MAX_SCANNED_ENTRIES;
  const maxMs = opts.maxMs ?? MAX_SCAN_MS;
  return new Promise((resolve) => {
    const entries: IndexedEntry[] = [];
    let truncated = false;
    let settled = false;
    let stream: Readable;
    const finish = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve({ entries, truncated, builtAt: Date.now() });
    };
    const stop = () => {
      if (settled) return;
      truncated = true;
      try {
        stream?.destroy();
      } catch {
        /* ignore */
      }
      finish();
    };
    const timer = setTimeout(stop, maxMs);
    timer.unref?.();
    try {
      stream = fg.stream('**', {
        cwd: workspace,
        dot: true,
        onlyFiles: false,
        markDirectories: true,
        followSymbolicLinks: false,
        suppressErrors: true,
        ignore: IGNORE_GLOBS,
      }) as unknown as Readable;
    } catch {
      finish();
      return;
    }
    stream.on('data', (chunk: string | Buffer) => {
      if (settled) return;
      const raw = String(chunk).replace(/\\/g, '/');
      const isDirectory = raw.endsWith('/');
      const rel = isDirectory ? raw.slice(0, -1) : raw;
      if (!rel) return;
      const slash = rel.lastIndexOf('/');
      let depth = 0;
      for (let i = 0; i < rel.length; i++) if (rel.charCodeAt(i) === 47) depth++;
      const lower = rel.toLowerCase();
      entries.push({ path: rel, lower, baseLower: lower.slice(slash + 1), isDirectory, depth });
      if (entries.length >= maxEntries) stop();
    });
    stream.once('end', finish);
    stream.once('close', finish);
    stream.once('error', finish);
  });
}

function fuzzyScore(text: string, q: string): number {
  let from = 0;
  let last = -1;
  let gaps = 0;
  for (let i = 0; i < q.length; i++) {
    const idx = text.indexOf(q[i], from);
    if (idx < 0) return 0;
    if (last >= 0 && idx !== last + 1) gaps += Math.min(idx - last - 1, 20);
    last = idx;
    from = idx + 1;
  }
  return Math.max(1, 300 - gaps * 4 - Math.floor((text.length - q.length) / 8));
}

function scoreEntry(e: IndexedEntry, q: string): number {
  let s: number;
  if (e.lower === q) s = 1000;
  else if (e.baseLower === q) s = 950;
  else if (e.baseLower.startsWith(q)) s = 850;
  else if (e.lower.startsWith(q)) s = 800;
  else {
    const bi = e.baseLower.indexOf(q);
    if (bi >= 0) s = 700 - Math.min(bi, 50);
    else {
      const pi = e.lower.indexOf(q);
      s = pi >= 0 ? 500 - Math.min(pi, 100) : fuzzyScore(e.lower, q);
    }
  }
  if (s <= 0) return 0;
  return Math.max(1, s - Math.min(e.depth * 2, 40));
}

function compareStrings(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

/** Ranks index entries for a query: exact › basename prefix › substring › fuzzy subsequence; shallow & short first. */
export function rankSuggestions(entries: IndexedEntry[], rawQuery: string, limit = MAX_SUGGESTIONS): FileSuggestion[] {
  const q = rawQuery
    .trim()
    .replace(/^@/, '')
    .replace(/^"+|"+$/g, '')
    .replace(/\\/g, '/')
    .replace(/^\.\//, '')
    .toLowerCase();
  let picked: IndexedEntry[];
  if (!q) {
    // No query: the shallowest entries, folders first.
    picked = [];
    const byDepth = new Map<number, IndexedEntry[]>();
    for (const e of entries) {
      if (e.depth > 3) continue;
      let bucket = byDepth.get(e.depth);
      if (!bucket) byDepth.set(e.depth, (bucket = []));
      bucket.push(e);
    }
    for (const depth of [...byDepth.keys()].sort((a, b) => a - b)) {
      const bucket = byDepth.get(depth)!;
      bucket.sort((a, b) => Number(b.isDirectory) - Number(a.isDirectory) || compareStrings(a.lower, b.lower));
      for (const e of bucket) {
        picked.push(e);
        if (picked.length >= limit) break;
      }
      if (picked.length >= limit) break;
    }
  } else {
    const scored: { e: IndexedEntry; s: number }[] = [];
    for (const e of entries) {
      const s = scoreEntry(e, q);
      if (s > 0) scored.push({ e, s });
    }
    scored.sort((a, b) => b.s - a.s || a.e.path.length - b.e.path.length || compareStrings(a.e.lower, b.e.lower));
    picked = scored.slice(0, limit).map((x) => x.e);
  }
  return picked.map((e) => ({ path: e.path, isDirectory: e.isDirectory }));
}

/** Per-workspace cache of scanned file lists (TTL 10 s; concurrent requests share one scan). */
export class SuggestIndex {
  private readonly cache = new Map<string, { builtAt: number | null; promise: Promise<FileIndex> }>();

  constructor(private readonly ttlMs = CACHE_TTL_MS) {}

  get(workspace: string): Promise<FileIndex> {
    const key = pathKey(workspace);
    const now = Date.now();
    const hit = this.cache.get(key);
    if (hit && (hit.builtAt === null || now - hit.builtAt < this.ttlMs)) return hit.promise;
    const entry: { builtAt: number | null; promise: Promise<FileIndex> } = {
      builtAt: null,
      promise: scanWorkspace(workspace),
    };
    entry.promise.then((idx) => {
      entry.builtAt = idx.builtAt;
    });
    this.cache.delete(key);
    this.cache.set(key, entry);
    while (this.cache.size > MAX_CACHED_WORKSPACES) {
      const oldest = this.cache.keys().next().value;
      if (oldest === undefined) break;
      this.cache.delete(oldest);
    }
    return entry.promise;
  }

  clear(): void {
    this.cache.clear();
  }
}

export function createFsRouter(): Router {
  const router = express.Router();
  const index = new SuggestIndex();

  router.get('/fs/browse', async (req, res) => {
    res.json(await browseDirectory(queryString(req.query.path)));
  });

  router.get('/fs/suggest', async (req, res) => {
    const workspace = queryString(req.query.workspace);
    if (!workspace || !workspace.trim()) throw new HttpError(400, 'workspace is required.');
    const dir = resolveUserPath(workspace);
    let isDir = false;
    try {
      isDir = (await fsp.stat(dir)).isDirectory();
    } catch {
      isDir = false;
    }
    if (!isDir) throw new HttpError(400, `Folder not found: ${dir}`);
    const idx = await index.get(dir);
    res.json(rankSuggestions(idx.entries, queryString(req.query.q) ?? ''));
  });

  return router;
}
