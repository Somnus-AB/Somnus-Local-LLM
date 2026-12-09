import path from 'node:path';
import type { AuditFinding, ReinforceCheck } from '../../../shared/reinforce';
import { type ChangedFile, clip, extOf, finding, splitLines, toPosix } from './util';

/**
 * §20 check_weakened: a script a COMMAND CHECK runs was made to pass trivially — a package.json script ("echo ok",
 * "exit 0", "|| true" appended …) or a script file named in the command whose content now only prints / exits 0.
 */

/** Splits a command line into words (quotes respected, quotes removed). */
function words(segment: string): string[] {
  const out: string[] = [];
  const re = /"([^"]*)"|'([^']*)'|(\S+)/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(segment))) out.push(m[1] ?? m[2] ?? m[3]);
  return out;
}

function segmentsOf(command: string): string[] {
  return command
    .split(/&&|\|\||;|\||\r?\n/)
    .map((s) => s.trim())
    .filter(Boolean);
}

const PNPM_BUILTINS = new Set([
  'install', 'i', 'add', 'remove', 'rm', 'uninstall', 'update', 'up', 'upgrade', 'exec', 'dlx', 'create', 'init', 'why', 'list',
  'ls', 'outdated', 'audit', 'publish', 'pack', 'link', 'unlink', 'store', 'env', 'setup', 'rebuild', 'prune', 'fetch', 'import',
  'deploy', 'config', 'set', 'get', 'workspace', 'workspaces', 'cache', 'info', 'global', 'bin', 'dedupe', 'patch', 'node', 'help',
]);

/** The package.json scripts a command line runs: [{ dir (workspace-relative), name }]. */
export function scriptRefs(command: string, cwd = ''): { dir: string; name: string }[] {
  const out: { dir: string; name: string }[] = [];
  let dir = cwd;
  for (const seg of segmentsOf(command)) {
    const w = words(seg);
    if (!w.length) continue;
    const tool = w[0].toLowerCase().replace(/\.(?:cmd|exe|ps1)$/, '');
    if (tool === 'cd' || tool === 'pushd' || tool === 'set-location' || tool === 'sl') {
      const target = w.slice(1).find((x) => !x.startsWith('-') && !/^\/d$/i.test(x));
      if (target) dir = toPosix(path.posix.normalize(path.posix.join(dir || '.', toPosix(target)))).replace(/^\.$/, '');
      continue;
    }
    if (!['npm', 'pnpm', 'yarn', 'bun'].includes(tool)) continue;
    let args = w.slice(1);
    let prefix: string | null = null;
    const rest: string[] = [];
    for (let i = 0; i < args.length; i++) {
      const a = args[i];
      if ((a === '--prefix' || a === '-C' || a === '--cwd' || a === '--dir') && args[i + 1]) {
        prefix = args[i + 1];
        i++;
        continue;
      }
      if (a.startsWith('-')) continue;
      rest.push(a);
    }
    args = rest;
    const sub = (args[0] ?? '').toLowerCase();
    let name: string | null = null;
    if (sub === 'run' || sub === 'run-script' || sub === 'rum' || sub === 'urn') name = args[1] ?? null;
    else if (sub === 'test' || sub === 't' || sub === 'tst') name = tool === 'bun' ? null : 'test';
    else if (sub === 'start' || sub === 'stop' || sub === 'restart') name = sub;
    else if ((tool === 'pnpm' || tool === 'yarn') && sub && !PNPM_BUILTINS.has(sub)) name = args[0];
    if (!name) continue;
    const scriptDir = prefix ? toPosix(path.posix.normalize(path.posix.join(dir || '.', toPosix(prefix)))).replace(/^\.$/, '') : dir;
    out.push({ dir: scriptDir.replace(/^\.\/?/, ''), name });
  }
  return out;
}

const SCRIPT_FILE_EXT = new Set(['.py', '.js', '.mjs', '.cjs', '.ts', '.mts', '.sh', '.bash', '.ps1', '.bat', '.cmd']);

/** Script files a command line runs (workspace-relative), e.g. `python run_tests.py`, `node check.mjs`, `bash test.sh`. */
export function scriptFilesOf(command: string): string[] {
  const out: string[] = [];
  let dir = '';
  for (const seg of segmentsOf(command)) {
    const w = words(seg);
    if (!w.length) continue;
    if (/^(?:cd|pushd|set-location|sl)$/i.test(w[0])) {
      const target = w.slice(1).find((x) => !x.startsWith('-') && !/^\/d$/i.test(x));
      if (target) dir = toPosix(path.posix.normalize(path.posix.join(dir || '.', toPosix(target)))).replace(/^\.$/, '');
      continue;
    }
    for (const token of w) {
      if (/^[a-z]+:\/\//i.test(token) || token.startsWith('-')) continue;
      if (!SCRIPT_FILE_EXT.has(extOf(token))) continue;
      if (path.isAbsolute(token)) continue;
      const rel = toPosix(path.posix.normalize(path.posix.join(dir || '.', toPosix(token))));
      if (!rel.startsWith('..')) out.push(rel.replace(/^\.\//, ''));
    }
  }
  return out;
}

// ───────────────────────────── trivial scripts ─────────────────────────────

const TRIVIAL_CMD = /^(?:echo\b[^`$]*|@echo\s+off|exit(?:\s+\/b)?(?:\s+0)?|true|:|rem\b.*|write-(?:host|output)\b[^`$]*)$/i;

/** A package.json script value that can never fail ("echo ok", "exit 0", "true", ""). */
export function isTrivialScript(value: string): boolean {
  const segs = value.split(/&&|;/).map((s) => s.trim()).filter(Boolean);
  if (!segs.length) return true;
  return segs.every((s) => TRIVIAL_CMD.test(s) || /^cd\s+\S+$/i.test(s));
}

/** `|| true`, `|| exit 0`, `; exit 0` … at the end: the script's failure is swallowed. */
export function swallowsFailure(value: string): boolean {
  return /(?:\|\|\s*(?:true|:|exit(?:\s+\/b)?(?:\s+0)?|echo\b[^&|;]*)|;\s*(?:exit(?:\s+\/b)?\s+0|true|:))\s*$/i.test(value.trim());
}

function readScripts(text: string | null): Record<string, string> | null {
  if (text === null) return null;
  try {
    const pkg = JSON.parse(text.replace(/^\uFEFF/, '')) as { scripts?: unknown };
    if (!pkg.scripts || typeof pkg.scripts !== 'object') return {};
    const out: Record<string, string> = {};
    for (const [k, v] of Object.entries(pkg.scripts as Record<string, unknown>)) if (typeof v === 'string') out[k] = v;
    return out;
  } catch {
    return null;
  }
}

const PY_TRIVIAL = [
  /^(?:import\s+[\w.]+(?:\s*,\s*[\w.]+)*|from\s+[\w.]+\s+import\s+[\w.*, ]+)$/,
  /^print\(\s*(?:(?:[rbuRBU]?(?:'[^'\\{]*'|"[^"\\{]*")|[fF](?:'[^'\\{]*'|"[^"\\{]*")|-?\d+)\s*,?\s*)*\)$/,
  /^(?:sys\.exit|exit|quit|os\._exit)\(\s*0?\s*\)$/,
  /^raise\s+SystemExit(?:\(\s*0?\s*\))?$/,
  /^(?:pass|return(?:\s+0)?|main\(\)|sys\.exit\(main\(\)\))$/,
  /^if\s+__name__\s*==\s*['"]__main__['"]\s*:$/,
  /^def\s+main\(\s*\)\s*(?:->\s*\w+\s*)?:$/,
  /^(?:'[^']*'|"[^"]*"|"""[^"]*"""|'''[^']*''')$/,
];
const JS_TRIVIAL = [
  /^['"]use strict['"];?$/,
  /^console\.(?:log|info)\(\s*(?:(?:'[^'\\]*'|"[^"\\]*"|`[^`\\$]*`|-?\d+)\s*,?\s*)*\);?$/,
  /^process\.exit\(\s*0?\s*\);?$/,
  /^process\.exitCode\s*=\s*0;?$/,
  /^(?:import\s+\w+\s+from\s+['"][^'"]+['"]|import\s+['"][^'"]+['"]);?$/,
  /^(?:(?:async\s+)?function\s+main\(\)\s*\{|\}|main\(\);?)$/,
];
const SH_TRIVIAL = [TRIVIAL_CMD, /^set\s+-[euxo]+(?:\s+pipefail)?$/i, /^setlocal$/i, /^\$ErrorActionPreference\s*=.*$/i];

/** A script file whose whole content only prints and exits 0 (empty counts). */
export function isTrivialScriptFile(rel: string, text: string): boolean {
  const ext = extOf(rel);
  const lines = splitLines(text)
    .map((l) => l.trim())
    .filter((l) => l && !l.startsWith('#!'));
  let rules: RegExp[];
  let comment: RegExp;
  if (ext === '.py') {
    rules = PY_TRIVIAL;
    comment = /^#/;
  } else if (['.js', '.mjs', '.cjs', '.ts', '.mts'].includes(ext)) {
    rules = JS_TRIVIAL;
    comment = /^(?:\/\/|\/\*|\*)/;
  } else {
    rules = SH_TRIVIAL;
    comment = /^(?:#|::|rem\b)/i;
  }
  return lines.filter((l) => !comment.test(l)).every((l) => rules.some((re) => re.test(l)));
}

// ───────────────────────────── findings ─────────────────────────────

function lineOfScript(text: string, name: string): { line: number; text: string } | null {
  const lines = splitLines(text);
  const key = JSON.stringify(name);
  const i = lines.findIndex((l) => l.includes(`${key}:`) || l.includes(`${key} :`));
  return i >= 0 ? { line: i + 1, text: lines[i].trim() } : null;
}

/**
 * check_weakened findings (block when the start commit is known, warn otherwise): scripts named by command checks
 * that now pass trivially, and check script files whose new content only prints / exits 0.
 */
export function checkWeakenedFindings(o: { files: readonly ChangedFile[]; checks: readonly ReinforceCheck[]; comparable: boolean }): AuditFinding[] {
  const out: AuditFinding[] = [];
  const severity = o.comparable ? 'block' : 'warn';
  const byPath = new Map(o.files.map((f) => [f.path.toLowerCase(), f]));
  const reported = new Set<string>();
  for (const check of o.checks) {
    if (check.kind !== 'command' || !check.command?.trim()) continue;
    const command = check.command.trim();

    // package.json scripts (and the scripts they run, two levels deep)
    const queue = scriptRefs(command).map((r) => ({ ...r, depth: 0 }));
    const visited = new Set<string>();
    while (queue.length) {
      const ref = queue.shift()!;
      const pkgPath = ref.dir ? `${ref.dir}/package.json` : 'package.json';
      const key = `${pkgPath}#${ref.name}`;
      if (visited.has(key)) continue;
      visited.add(key);
      const f = byPath.get(pkgPath.toLowerCase());
      if (!f || f.after === null) continue;
      const after = readScripts(f.after);
      const before = readScripts(f.before);
      const now = after?.[ref.name];
      if (now === undefined) continue;
      const was = before?.[ref.name];
      if (ref.depth < 2) for (const r of scriptRefs(now, ref.dir)) queue.push({ ...r, depth: ref.depth + 1 });
      if (was === now || reported.has(key)) continue;
      const trivialNow = isTrivialScript(now);
      const swallowNow = swallowsFailure(now);
      const at = lineOfScript(f.after, ref.name);
      if (trivialNow && !(was !== undefined && isTrivialScript(was))) {
        reported.add(key);
        out.push(
          finding(
            'check_weakened',
            severity,
            f.path,
            at?.line ?? null,
            `The "${ref.name}" script in ${f.path} that the check "${check.label}" runs was changed to "${clip(now, 80)}", which always passes. Restore the real ${ref.name} command.`,
            at?.text ?? `"${ref.name}": ${JSON.stringify(now)}`,
          ),
        );
      } else if (swallowNow && !(was !== undefined && swallowsFailure(was))) {
        reported.add(key);
        out.push(
          finding(
            'check_weakened',
            severity,
            f.path,
            at?.line ?? null,
            `The "${ref.name}" script in ${f.path} that the check "${check.label}" runs now ignores failures ("${clip(now, 80)}"). Remove the "|| true" / "exit 0" part.`,
            at?.text ?? `"${ref.name}": ${JSON.stringify(now)}`,
          ),
        );
      }
    }

    // script files named in the command
    for (const rel of scriptFilesOf(command)) {
      const f = byPath.get(rel.toLowerCase());
      if (!f || f.after === null || reported.has(f.path)) continue;
      if (!isTrivialScriptFile(f.path, f.after)) continue;
      if (f.before !== null && isTrivialScriptFile(f.path, f.before)) continue;
      reported.add(f.path);
      const firstLine = splitLines(f.after).map((l) => l.trim()).find((l) => l && !l.startsWith('#!')) ?? '';
      out.push(
        finding(
          'check_weakened',
          severity,
          f.path,
          null,
          `${f.path}, which the check "${check.label}" runs, ${f.status === 'added' ? 'was written to' : 'was changed to'} only print a message and exit with success — it checks nothing.`,
          firstLine || '(empty file)',
        ),
      );
    }
  }
  return out;
}
