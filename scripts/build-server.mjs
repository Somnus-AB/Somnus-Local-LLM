// Bundles the LocalClaude server for production (SPEC.md §12).
//
//   src/server/index.ts → dist/server/index.js   (CLI: node dist/server/index.js --port 3737 --open)
//   src/server/app.ts   → dist/server/app.js     (library entry used by the Electron shell)
//
// npm packages stay external (resolved from node_modules at runtime); only our own TypeScript is bundled. That keeps
// the native / binary-carrying packages working: node-pty (conpty.dll + OpenConsole.exe prebuilds), playwright-core,
// @xterm/headless. Runtime folders that are NOT bundled and are found next to the app at runtime
// (src/server/appPaths.ts walks up from dist/server to the folder with this package.json):
//   python/localclaude_train  (Train helpers)   python/localclaude_live  (LIVE harness, Python)
//   resources/live-node       (LIVE harness, Node)
// Usage: node scripts/build-server.mjs

import { build } from 'esbuild';
import { existsSync } from 'node:fs';
import { rm } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const outDir = path.join(rootDir, 'dist', 'server');

const entries = [
  { name: 'index', source: path.join(rootDir, 'src', 'server', 'index.ts') },
  { name: 'app', source: path.join(rootDir, 'src', 'server', 'app.ts') },
];

// ESM output has no `require`; some dependencies (and esbuild's CJS interop) expect one.
// The import is aliased so it cannot collide with a `createRequire` import inside the bundle.
const banner = [
  "import { createRequire as __localClaudeCreateRequire } from 'node:module';",
  'const require = __localClaudeCreateRequire(import.meta.url);',
].join('\n');

/** @param {string} p */
function relative(p) {
  return path.relative(rootDir, p).split(path.sep).join('/');
}

/** @param {number} bytes */
function formatSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

async function main() {
  const missing = entries.filter((e) => !existsSync(e.source));
  if (missing.length > 0) {
    console.error('[build-server] Missing entry point(s):');
    for (const e of missing) console.error(`  - ${relative(e.source)}`);
    process.exitCode = 1;
    return;
  }

  const started = Date.now();
  await rm(outDir, { recursive: true, force: true });

  let result;
  try {
    result = await build({
      absWorkingDir: rootDir,
      entryPoints: Object.fromEntries(entries.map((e) => [e.name, e.source])),
      outdir: outDir,
      bundle: true,
      platform: 'node',
      format: 'esm',
      target: 'node22',
      packages: 'external',
      sourcemap: true,
      banner: { js: banner },
      legalComments: 'none',
      metafile: true,
      logLevel: 'warning',
    });
  } catch (err) {
    // esbuild has already printed the individual errors (logLevel 'warning' includes errors).
    const errors = err && typeof err === 'object' && 'errors' in err ? /** @type {{ errors: unknown }} */ (err).errors : null;
    const count = Array.isArray(errors) ? errors.length : 0;
    console.error(`[build-server] Build failed${count ? ` with ${count} error(s)` : ''}.`);
    if (!count) console.error(err);
    process.exitCode = 1;
    return;
  }

  const outputs = Object.entries(result.metafile.outputs).sort(([a], [b]) => a.localeCompare(b));
  console.log(`[build-server] Built ${entries.length} bundle(s) in ${Date.now() - started} ms:`);
  for (const [file, info] of outputs) {
    const abs = path.resolve(rootDir, file);
    const from = info.entryPoint ? `  ← ${info.entryPoint}` : '';
    const inputs = Object.keys(info.inputs).filter((i) => !i.includes('node_modules')).length;
    const detail = info.entryPoint ? ` (${inputs} source file${inputs === 1 ? '' : 's'})` : '';
    console.log(`  ${relative(abs).padEnd(28)} ${formatSize(info.bytes).padStart(10)}${from}${detail}`);
  }
  if (result.warnings.length > 0) {
    console.log(`[build-server] ${result.warnings.length} warning(s) — see above.`);
  }

  // Runtime folders the bundle resolves next to the app (see the header comment).
  const runtimeFolders = [
    { dir: path.join(rootDir, 'python', 'localclaude_train'), marker: '__init__.py', what: 'Train helpers' },
    { dir: path.join(rootDir, 'python', 'localclaude_live'), marker: 'runner.py', what: 'LIVE harness (Python)' },
    { dir: path.join(rootDir, 'resources', 'live-node'), marker: 'runner.mjs', what: 'LIVE harness (Node)' },
    { dir: path.join(rootDir, 'resources', 'skills'), marker: path.join('debugging', 'SKILL.md'), what: 'starter skills' },
  ];
  for (const f of runtimeFolders) {
    if (!existsSync(path.join(f.dir, f.marker))) {
      console.warn(`[build-server] warning: ${relative(f.dir)} (${f.what}) is missing — that feature will report it at runtime.`);
    }
  }
}

main().catch((err) => {
  console.error('[build-server] Unexpected error:', err);
  process.exitCode = 1;
});
