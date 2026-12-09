import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

/** Directories skipped (listed but never expanded/searched) by list_directory, glob and grep. SPEC §7. */
export const DEFAULT_IGNORE_DIRS: readonly string[] = [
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

const IGNORE_SET = new Set(DEFAULT_IGNORE_DIRS);

export function isIgnoredDirName(name: string): boolean {
  return IGNORE_SET.has(name);
}

function pathApi(platform: NodeJS.Platform): typeof path.posix {
  return platform === 'win32' ? path.win32 : path.posix;
}

function stripWrappingQuotes(s: string): string {
  if (s.length >= 2) {
    const first = s[0];
    const last = s[s.length - 1];
    if ((first === '"' && last === '"') || (first === "'" && last === "'") || (first === '`' && last === '`')) {
      return s.slice(1, -1).trim();
    }
  }
  return s;
}

/**
 * Resolve a path given by the model/user against the workspace.
 * - relative paths resolve against the workspace
 * - `~` / `~/x` expand to the home directory
 * - absolute paths are kept
 * - win32 extras: Git-Bash style `/c/Users/x` → `C:\Users\x`; a root-relative path like `/src/app.ts` that does not
 *   exist on the drive root is treated as workspace-relative (a very common model mistake).
 */
export function resolveInWorkspace(workspace: string, p: string): string {
  let s = stripWrappingQuotes(String(p ?? '').trim());
  if (s.startsWith('file://')) {
    try {
      s = fileURLToPath(s);
    } catch {
      /* keep as typed */
    }
  }
  if (s === '' || s === '.') return path.resolve(workspace);
  if (s === '~') return os.homedir();
  if (s.startsWith('~/') || s.startsWith('~\\')) return path.resolve(os.homedir(), s.slice(2));

  if (process.platform === 'win32') {
    const msys = /^\/([a-zA-Z])(?:\/(.*))?$/.exec(s);
    if (msys) {
      const root = `${msys[1].toUpperCase()}:\\`;
      if (fs.existsSync(root)) return path.resolve(root, msys[2] ?? '');
    }
    if (/^[\\/](?![\\/])/.test(s)) {
      const onDriveRoot = path.resolve(workspace, s);
      if (!fs.existsSync(onDriveRoot)) {
        const inWorkspace = path.resolve(workspace, s.replace(/^[\\/]+/, ''));
        if (fs.existsSync(inWorkspace) || fs.existsSync(path.dirname(inWorkspace))) return inWorkspace;
      }
      return onDriveRoot;
    }
  }
  return path.resolve(workspace, s);
}

/**
 * True when `child` is `parent` itself or lies below it. Case-insensitive on win32, and never confuses
 * `C:\foo` with `C:\foobar`.
 */
export function isInside(parent: string, child: string, platform: NodeJS.Platform = process.platform): boolean {
  if (!parent || !child) return false;
  const api = pathApi(platform);
  let p = api.resolve(parent);
  let c = api.resolve(child);
  if (platform === 'win32') {
    p = p.toLowerCase();
    c = c.toLowerCase();
  }
  if (p === c) return true;
  const prefix = p.endsWith(api.sep) ? p : p + api.sep;
  return c.startsWith(prefix);
}

/** Workspace-relative with forward slashes when inside the workspace ('.' for the root), absolute otherwise. */
export function toDisplayPath(workspace: string, absPath: string): string {
  const abs = workspace ? path.resolve(workspace, absPath) : path.resolve(absPath);
  if (workspace && isInside(workspace, abs)) {
    const rel = path.relative(path.resolve(workspace), abs);
    return rel === '' ? '.' : rel.split(path.sep).join('/');
  }
  return abs;
}

/** Characters that make a path segment a glob pattern. */
export const GLOB_CHARS = /[*?[\]{}()!]/;

/**
 * Split an absolute glob pattern into its static base directory and the remaining pattern,
 * e.g. `C:/proj/src/**\/*.ts` → { base: 'C:/proj/src', pattern: '**\/*.ts' }. Returns null for relative patterns.
 */
export function splitAbsoluteGlob(pattern: string): { base: string; pattern: string } | null {
  const normalized = process.platform === 'win32' ? pattern.replace(/\\/g, '/') : pattern;
  const isAbs = path.isAbsolute(normalized) || /^[a-zA-Z]:\//.test(normalized);
  if (!isAbs) return null;
  const segments = normalized.split('/');
  const idx = segments.findIndex((seg) => GLOB_CHARS.test(seg));
  if (idx === -1) {
    const base = segments.slice(0, -1).join('/') || '/';
    return { base: /^[a-zA-Z]:$/.test(base) ? base + '/' : base, pattern: segments[segments.length - 1] ?? '' };
  }
  let base = segments.slice(0, idx).join('/');
  if (base === '') base = '/';
  if (/^[a-zA-Z]:$/.test(base)) base += '/';
  return { base, pattern: segments.slice(idx).join('/') };
}
