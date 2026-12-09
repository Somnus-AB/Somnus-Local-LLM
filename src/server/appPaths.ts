import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

/**
 * Locates the app's own folders at runtime — the same way from the TypeScript sources (`src/server/*.ts` via tsx or
 * vitest), from the esbuild bundle (`dist/server/*.js`) and from the Electron shell — by walking up to the folder
 * whose package.json is this app's. Python helpers (`python/`) and Node resources (`resources/`) live there.
 */

const PACKAGE_NAME = 'localclaude';

let rootCache: string | null | undefined;
let versionCache: string | undefined;

function moduleDir(): string | null {
  try {
    return path.dirname(fileURLToPath(import.meta.url));
  } catch {
    return null;
  }
}

function isAppRoot(dir: string): boolean {
  try {
    const pkg = JSON.parse(fs.readFileSync(path.join(dir, 'package.json'), 'utf8').replace(/^﻿/, '')) as { name?: unknown };
    return pkg.name === PACKAGE_NAME;
  } catch {
    return false;
  }
}

/** Inside a packaged Electron app, files that must exist on disk are in `app.asar.unpacked` next to `app.asar`. */
function unpackedVariant(dir: string): string {
  const marker = `${path.sep}app.asar`;
  const idx = dir.indexOf(marker);
  if (idx < 0 || dir.slice(idx, idx + marker.length + '.unpacked'.length) === `${marker}.unpacked`) return dir;
  const candidate = `${dir.slice(0, idx + marker.length)}.unpacked${dir.slice(idx + marker.length)}`;
  return fs.existsSync(candidate) ? candidate : dir;
}

/** Walks up from each start folder and returns the first app root found (null when none). */
export function findAppRoot(startDirs?: readonly string[]): string | null {
  const useCache = !startDirs;
  if (useCache && rootCache !== undefined) return rootCache;
  const starts = startDirs ? [...startDirs] : [moduleDir(), process.cwd()].filter((d): d is string => !!d);
  let found: string | null = null;
  for (const start of starts) {
    let dir = path.resolve(start);
    for (;;) {
      if (isAppRoot(dir)) {
        found = dir;
        break;
      }
      const parent = path.dirname(dir);
      if (parent === dir) break;
      dir = parent;
    }
    if (found) break;
  }
  if (useCache) rootCache = found;
  return found;
}

/**
 * Absolute path of `<app root>/<segments…>` when it exists (for a file `marker` inside it when given), else null.
 * E.g. `resolveAppDir(['python'], 'localclaude_train/__init__.py')`.
 */
export function resolveAppDir(segments: readonly string[], marker?: string, startDirs?: readonly string[]): string | null {
  const root = findAppRoot(startDirs);
  if (!root) return null;
  const dir = unpackedVariant(path.join(root, ...segments));
  try {
    if (!fs.statSync(dir).isDirectory()) return null;
    if (marker && !fs.existsSync(path.join(dir, marker))) return null;
  } catch {
    return null;
  }
  return dir;
}

/** `<app>/python` (training helpers `localclaude_train` and the LIVE harness `localclaude_live`), or null. */
export function pythonRootDir(startDirs?: readonly string[]): string | null {
  return resolveAppDir(['python'], path.join('localclaude_train', '__init__.py'), startDirs);
}

/** `<app>/resources` (e.g. the Node LIVE harness in `resources/live-node`), or null. */
export function resourcesDir(startDirs?: readonly string[]): string | null {
  return resolveAppDir(['resources'], undefined, startDirs);
}

/** The app version from package.json ('0.0.0' when it can't be read). */
export function appVersion(): string {
  if (versionCache !== undefined) return versionCache;
  const root = findAppRoot();
  let version = '0.0.0';
  if (root) {
    try {
      const pkg = JSON.parse(fs.readFileSync(path.join(root, 'package.json'), 'utf8').replace(/^﻿/, '')) as { version?: unknown };
      if (typeof pkg.version === 'string' && pkg.version.trim()) version = pkg.version.trim();
    } catch {
      /* keep the fallback */
    }
  }
  versionCache = version;
  return version;
}
