// Startup helpers for the desktop launcher: decide whether the app must be (re)built before starting, and run npm.
// Pure Node (no Electron imports) so it can be tested with plain `node`.
import { spawn } from 'node:child_process';
import { existsSync, readdirSync, statSync } from 'node:fs';
import path from 'node:path';

/** Inputs whose changes require a rebuild of dist/. */
const WATCHED = ['src', 'package.json', 'vite.config.ts', 'tsconfig.json', 'scripts/build-server.mjs'];
const SKIP_DIRS = new Set(['node_modules', '.git', 'dist']);

/** @param {string} p @returns {number} newest mtime (ms) of a file or anything below a directory */
function newestMtime(p) {
  let st;
  try {
    st = statSync(p);
  } catch {
    return 0;
  }
  if (!st.isDirectory()) return st.mtimeMs;
  let newest = st.mtimeMs; // a directory's mtime changes when files are added/removed
  let entries = [];
  try {
    entries = readdirSync(p, { withFileTypes: true });
  } catch {
    return newest;
  }
  for (const entry of entries) {
    if (SKIP_DIRS.has(entry.name)) continue;
    const m = newestMtime(path.join(p, entry.name));
    if (m > newest) newest = m;
  }
  return newest;
}

/**
 * @param {string} root repository root
 * @returns {{ install: boolean; build: boolean; reason: string }}
 */
export function checkBuild(root) {
  if (!existsSync(path.join(root, 'node_modules'))) {
    return { install: true, build: true, reason: 'Dependencies are not installed yet' };
  }
  const outputs = ['dist/server/app.js', 'dist/server/index.js', 'dist/web/index.html'].map((p) => path.join(root, p));
  if (outputs.some((o) => !existsSync(o))) return { install: false, build: true, reason: 'No build found' };
  const builtAt = Math.min(...outputs.map((o) => statSync(o).mtimeMs));
  const changedAt = Math.max(...WATCHED.map((w) => newestMtime(path.join(root, w))));
  if (changedAt > builtAt + 1000) return { install: false, build: true, reason: 'The source changed since the last build' };
  return { install: false, build: false, reason: 'Up to date' };
}

/**
 * Runs `npm <args>` in `root`. Resolves on exit code 0, rejects with the output tail otherwise.
 * @param {string} root
 * @param {string[]} args
 * @param {(line: string) => void} [onLine]
 * @returns {Promise<void>}
 */
export function runNpm(root, args, onLine) {
  return new Promise((resolve, reject) => {
    const env = { ...process.env, FORCE_COLOR: '0', NO_COLOR: '1', CI: '1' };
    delete env.ELECTRON_RUN_AS_NODE;
    const isWin = process.platform === 'win32';
    const child = spawn(isWin ? 'npm.cmd' : 'npm', args, { cwd: root, env, shell: isWin, windowsHide: true });
    /** @type {string[]} */
    const tail = [];
    let partial = '';
    const onData = (/** @type {Buffer} */ chunk) => {
      const text = partial + chunk.toString('utf8');
      const lines = text.split(/\r?\n/);
      partial = lines.pop() ?? '';
      for (const line of lines) {
        if (!line.trim()) continue;
        tail.push(line);
        if (tail.length > 60) tail.shift();
        onLine?.(line);
      }
    };
    child.stdout.on('data', onData);
    child.stderr.on('data', onData);
    child.on('error', (err) => reject(new Error(`Could not run npm (${err.message}). Is Node.js installed?`)));
    child.on('close', (code) => {
      if (partial.trim()) tail.push(partial);
      if (code === 0) resolve();
      else reject(new Error(`npm ${args.join(' ')} failed (exit code ${code}).\n\n${tail.slice(-25).join('\n')}`));
    });
  });
}
