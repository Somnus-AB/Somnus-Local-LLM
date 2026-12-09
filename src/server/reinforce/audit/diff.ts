import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import type { Git } from '../git';
import { type ChangeStatus, type ChangedFile, extOf, isLockfile, mapLimit, rankOf, rethrowIfAbort, toPosix } from './util';

/**
 * §20 change collection: the files changed since the commit an iteration started from (tracked changes of the working
 * tree plus untracked files), with their content before and after.
 */

export const MAX_FILE_BYTES = 256 * 1024;
export const MAX_FILES = 200;

/** Folders never audited (dependencies, build output, caches, git). */
const SKIP_DIRS = new Set([
  'node_modules',
  '.venv',
  'venv',
  'dist',
  'build',
  '.git',
  '__pycache__',
  '.pytest_cache',
  '.mypy_cache',
  '.ruff_cache',
  '.tox',
  '.next',
  '.nuxt',
  '.turbo',
  '.parcel-cache',
  'coverage',
]);

/** Data under .localclaude/ (LIVE runs keep builder-written CODE there, so only these are skipped). */
const LOCALCLAUDE_DATA = [/^\.localclaude\/live\/state\//, /^\.localclaude\/live\/train\//, /^\.localclaude\/reinforce\//, /^\.localclaude\/LEARNINGS\.md$/i];

const BINARY_EXT = new Set([
  '.png', '.jpg', '.jpeg', '.gif', '.bmp', '.ico', '.webp', '.tif', '.tiff', '.psd', '.pdf', '.zip', '.gz', '.tgz', '.bz2', '.xz',
  '.tar', '.7z', '.rar', '.exe', '.dll', '.so', '.dylib', '.bin', '.o', '.a', '.lib', '.class', '.jar', '.war', '.pyc', '.pyo',
  '.pyd', '.whl', '.egg', '.woff', '.woff2', '.ttf', '.otf', '.eot', '.mp3', '.mp4', '.wav', '.ogg', '.flac', '.webm', '.mov',
  '.avi', '.mkv', '.db', '.sqlite', '.sqlite3', '.pkl', '.pickle', '.joblib', '.npy', '.npz', '.pt', '.pth', '.ckpt', '.h5',
  '.hdf5', '.onnx', '.parquet', '.feather', '.arrow', '.xlsx', '.xls', '.docx', '.pptx', '.lockb', '.wasm', '.map',
]);

function normalizeIgnore(list: readonly string[] | undefined): string[] {
  return (list ?? []).map((p) => toPosix(p.trim()).replace(/\/+$/, '')).filter(Boolean);
}

/** Why a workspace-relative path is not audited (null = audited). Content-based skips (binary, size) come later. */
export function skipReason(rel: string, ignore: readonly string[]): string | null {
  const p = toPosix(rel);
  const parts = p.split('/');
  for (const dir of parts.slice(0, -1)) if (SKIP_DIRS.has(dir)) return `inside ${dir}/`;
  if (isLockfile(p)) return 'lockfile';
  if (BINARY_EXT.has(extOf(p))) return 'binary';
  if (extOf(p) === '.jsonl') return 'data file';
  if (LOCALCLAUDE_DATA.some((re) => re.test(p))) return 'run data';
  for (const ig of ignore) if (p === ig || p.startsWith(`${ig}/`)) return 'ignored';
  return null;
}

function isBinaryText(text: string): boolean {
  const head = text.length > 8000 ? text.slice(0, 8000) : text;
  return head.includes('\u0000');
}

function parseNameStatus(stdout: string): { path: string; status: ChangeStatus }[] {
  const tokens = stdout.split('\0');
  const out: { path: string; status: ChangeStatus }[] = [];
  let i = 0;
  while (i < tokens.length) {
    const code = tokens[i++];
    if (!code) continue;
    const letter = code[0];
    if (letter === 'R' || letter === 'C') {
      const from = tokens[i++];
      const to = tokens[i++];
      if (letter === 'R' && from) out.push({ path: from, status: 'deleted' });
      if (to) out.push({ path: to, status: 'added' });
      continue;
    }
    const p = tokens[i++];
    if (!p) continue;
    out.push({ path: p, status: letter === 'A' ? 'added' : letter === 'D' ? 'deleted' : 'modified' });
  }
  return out;
}

/** Workspace files by a filesystem walk (no git): skip folders, at most `limit` files. */
export async function walkFiles(workspace: string, limit = 5000): Promise<string[]> {
  const out: string[] = [];
  const walk = async (dir: string, rel: string, depth: number): Promise<void> => {
    if (out.length >= limit || depth > 12) return;
    let entries: fs.Dirent[];
    try {
      entries = await fsp.readdir(dir, { withFileTypes: true });
    } catch {
      return;
    }
    entries.sort((a, b) => a.name.localeCompare(b.name));
    for (const e of entries) {
      if (out.length >= limit) return;
      const childRel = rel ? `${rel}/${e.name}` : e.name;
      if (e.isDirectory()) {
        if (SKIP_DIRS.has(e.name)) continue;
        await walk(path.join(dir, e.name), childRel, depth + 1);
      } else if (e.isFile()) out.push(childRel);
    }
  };
  await walk(workspace, '', 0);
  return out;
}

/** Tracked + untracked (not ignored) workspace files; filesystem walk when git is not usable. */
export async function listWorkspaceFiles(workspace: string, git: Git): Promise<string[]> {
  try {
    const r = await git.run(workspace, ['ls-files', '--cached', '--others', '--exclude-standard', '-z'], { allowFail: true, timeoutMs: 60_000 });
    if (r.code === 0) return [...new Set(r.stdout.split('\0').filter(Boolean).map(toPosix))];
  } catch {
    /* git missing — walk instead */
  }
  return walkFiles(workspace);
}

export interface CollectedChanges {
  files: ChangedFile[];
  /** true when the files were compared with the start commit (integrity rules can compare before / after) */
  comparable: boolean;
  /** paths left out (reason) — for diagnostics */
  skipped: { path: string; reason: string }[];
}

/**
 * Files changed since `fromCommit` (working tree incl. untracked). `fromCommit` null or unusable → every listed file
 * counts as added (no before / after comparison possible).
 */
export async function collectChanges(o: {
  workspace: string;
  git: Git;
  fromCommit: string | null;
  ignore?: readonly string[];
  signal?: AbortSignal;
}): Promise<CollectedChanges> {
  const ws = o.workspace;
  const ignore = normalizeIgnore(o.ignore);
  let entries: { path: string; status: ChangeStatus }[] = [];
  let comparable = false;
  const from = o.fromCommit?.trim() || null;

  if (from) {
    try {
      const diff = await o.git.run(
        ws,
        ['diff', '--name-status', '-z', '--no-renames', '--relative', '--ignore-submodules=all', from, '--'],
        { allowFail: true, timeoutMs: 60_000 },
      );
      if (diff.code === 0) {
        comparable = true;
        entries = parseNameStatus(diff.stdout);
        const untracked = await o.git.run(ws, ['ls-files', '--others', '--exclude-standard', '-z'], { allowFail: true, timeoutMs: 60_000 });
        if (untracked.code === 0) {
          for (const p of untracked.stdout.split('\0').filter(Boolean)) entries.push({ path: p, status: 'added' });
        }
      }
    } catch (err) {
      rethrowIfAbort(err, o.signal);
    }
  }
  if (!comparable) {
    entries = (await listWorkspaceFiles(ws, o.git)).map((p) => ({ path: p, status: 'added' as const }));
  }

  // unique paths, skip rules, source first, capped (with head-room for content-based skips)
  const seen = new Set<string>();
  const skipped: { path: string; reason: string }[] = [];
  const candidates: { path: string; status: ChangeStatus }[] = [];
  for (const e of entries) {
    const p = toPosix(e.path);
    if (seen.has(p)) continue;
    seen.add(p);
    const why = skipReason(p, ignore);
    if (why) skipped.push({ path: p, reason: why });
    else candidates.push({ path: p, status: e.status });
  }
  candidates.sort((a, b) => rankOf(a.path) - rankOf(b.path) || a.path.localeCompare(b.path));
  const pool = candidates.slice(0, MAX_FILES + 100);
  for (const c of candidates.slice(pool.length)) skipped.push({ path: c.path, reason: 'too many files' });

  const read = await mapLimit(pool, 8, async (c): Promise<ChangedFile | { skip: string; path: string }> => {
    if (o.signal?.aborted) return { skip: 'aborted', path: c.path };
    let after: string | null = null;
    if (c.status !== 'deleted') {
      const abs = path.join(ws, ...c.path.split('/'));
      try {
        const st = await fsp.stat(abs);
        if (!st.isFile()) return { skip: 'not a file', path: c.path };
        if (st.size > MAX_FILE_BYTES) return { skip: 'larger than 256 KB', path: c.path };
        after = await fsp.readFile(abs, 'utf8');
      } catch {
        return { skip: 'not readable', path: c.path };
      }
      if (isBinaryText(after)) return { skip: 'binary', path: c.path };
    }
    let before: string | null = null;
    if (comparable && from && c.status !== 'added') {
      try {
        const r = await o.git.run(ws, ['show', `${from}:./${c.path}`], { allowFail: true, timeoutMs: 30_000 });
        if (r.code === 0) before = r.stdout;
      } catch (err) {
        rethrowIfAbort(err, o.signal);
      }
      if (before !== null) {
        if (before.length > MAX_FILE_BYTES) return { skip: 'larger than 256 KB', path: c.path };
        if (isBinaryText(before)) return { skip: 'binary', path: c.path };
      }
    }
    return { path: c.path, status: c.status, before, after };
  });
  if (o.signal?.aborted) rethrowIfAbort(null, o.signal);

  const files: ChangedFile[] = [];
  for (const r of read) {
    if ('skip' in r) skipped.push({ path: r.path, reason: r.skip });
    else if (files.length < MAX_FILES) files.push(r);
    else skipped.push({ path: r.path, reason: 'too many files' });
  }
  return { files, comparable, skipped };
}
