import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { AuditFinding } from '../../../shared/reinforce';
import { resolveInterpreter } from '../live/paths';
import { defaultAuditExec } from './exec';
import type { AuditExec } from './index';
import { type ChangedFile, baseName, clip, extOf, finding, mapLimit, rethrowIfAbort, splitLines, toPosix } from './util';

/**
 * §20 syntax checks: .py (the project's Python, compile()), .js/.mjs/.cjs (node --check), .json (JSON.parse),
 * .ts/.tsx/.mts/.cts/.jsx (the workspace's TypeScript: a syntax-only parse per file, plus ONE `tsc --noEmit` per audit when
 * the workspace has a tsconfig.json).
 */

export interface SyntaxResult {
  ok: boolean;
  line: number | null;
  message: string;
  /** the offending line of code (when known) */
  code?: string | null;
}

export type SyntaxKind = 'python' | 'node' | 'json' | 'ts';

export const SYNTAX_TIMEOUT_MS = 15_000;
export const TSC_TIMEOUT_MS = 180_000;
export const MAX_SYNTAX_FILES = 40;

const MARK = '@@LCSYNTAX@@';

/** `src/a.ts(3,14): error TS2322: Type …` */
const TSC_LINE = /^(.+?)\((\d+),(\d+)\):\s+error\s+(TS\d+):\s+(.*)$/;
const TSC_LINE_ANY = /^.+\(\d+,\d+\):\s+error\s+TS\d+:/m;

/** compile() each file given on the command line; one marked JSON line per file. */
const PY_SCRIPT = [
  'import sys, json',
  'for p in sys.argv[1:]:',
  '    try:',
  '        with open(p, "rb") as f:',
  '            src = f.read()',
  '        compile(src, p, "exec", dont_inherit=True)',
  '        r = {"file": p, "ok": True}',
  '    except SyntaxError as e:',
  '        r = {"file": p, "ok": False, "line": e.lineno, "msg": "%s: %s" % (type(e).__name__, e.msg), "text": (e.text or "").strip()[:300]}',
  '    except ValueError as e:',
  '        r = {"file": p, "ok": False, "line": None, "msg": "%s: %s" % (type(e).__name__, e), "text": ""}',
  '    except Exception as e:',
  '        r = {"file": p, "ok": None, "msg": str(e)}',
  `    print("${MARK}" + json.dumps(r), flush=True)`,
].join('\n');

/** Syntax-only TypeScript parse (transpileModule reports syntactic diagnostics only). argv: typescript.js, files… */
const TS_SCRIPT = [
  'const fs = require("fs");',
  'const ts = require(process.argv[1]);',
  'for (const f of process.argv.slice(2)) {',
  '  let r;',
  '  try {',
  '    const text = fs.readFileSync(f, "utf8");',
  '    const out = ts.transpileModule(text, { fileName: f, reportDiagnostics: true, compilerOptions: { jsx: ts.JsxEmit.Preserve, allowJs: true, target: ts.ScriptTarget.ESNext, module: ts.ModuleKind.ESNext } });',
  '    const d = (out.diagnostics || []).find((x) => x.file && typeof x.start === "number");',
  '    if (d) {',
  '      const lc = d.file.getLineAndCharacterOfPosition(d.start);',
  '      const line = text.split(/\\r?\\n/)[lc.line] || "";',
  '      r = { file: f, ok: false, line: lc.line + 1, msg: "TS" + d.code + ": " + ts.flattenDiagnosticMessageText(d.messageText, " "), text: line.trim().slice(0, 300) };',
  '    } else r = { file: f, ok: true };',
  '  } catch (e) { r = { file: f, ok: null, msg: String(e && e.message || e) }; }',
  `  console.log("${MARK}" + JSON.stringify(r));`,
  '}',
].join('\n');

/** JSON files that allow comments (not checked). */
function jsonAllowsComments(rel: string): boolean {
  const p = toPosix(rel).toLowerCase();
  const name = baseName(p);
  return (
    /^tsconfig.*\.json$/.test(name) ||
    /^jsconfig.*\.json$/.test(name) ||
    name === '.eslintrc.json' ||
    name === 'devcontainer.json' ||
    name === '.devcontainer.json' ||
    name === 'deno.json' ||
    p.startsWith('.vscode/') ||
    p.includes('/.vscode/') ||
    p.startsWith('.devcontainer/') ||
    p.includes('/.devcontainer/')
  );
}

function typescriptModule(workspace: string): string | null {
  const p = path.join(workspace, 'node_modules', 'typescript', 'lib', 'typescript.js');
  return fs.existsSync(p) ? p : null;
}

/** TypeScript ≥ 7 (native compiler, no JS API): its bin/tsc launcher, else null. */
function nativeTsc(workspace: string): string | null {
  const dir = path.join(workspace, 'node_modules', 'typescript');
  const bin = path.join(dir, 'bin', 'tsc');
  if (!fs.existsSync(bin)) return null;
  try {
    const pkg = JSON.parse(fs.readFileSync(path.join(dir, 'package.json'), 'utf8')) as { version?: unknown };
    const major = typeof pkg.version === 'string' ? Number.parseInt(pkg.version, 10) : Number.NaN;
    return Number.isFinite(major) && major >= 7 ? bin : null;
  } catch {
    return null;
  }
}

/** Which checker handles a file (null = none). `rel` is workspace-relative. */
export function syntaxKindOf(rel: string, workspace: string): SyntaxKind | null {
  const ext = extOf(rel);
  if (ext === '.py' || ext === '.pyw') return 'python';
  if (ext === '.js' || ext === '.mjs' || ext === '.cjs') return 'node';
  if (ext === '.json') return jsonAllowsComments(rel) ? null : 'json';
  if (ext === '.ts' || ext === '.tsx' || ext === '.mts' || ext === '.cts' || ext === '.jsx') {
    if (/\.d\.[mc]?ts$/i.test(rel)) return null;
    return typescriptModule(workspace) || nativeTsc(workspace) ? 'ts' : null;
  }
  return null;
}

// ───────────────────────────── single checkers ─────────────────────────────

export function checkJsonText(text: string): SyntaxResult {
  const body = text.replace(/^﻿/, '');
  try {
    JSON.parse(body);
    return { ok: true, line: null, message: 'JSON is valid.' };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    let line: number | null = null;
    const lm = /line (\d+)/i.exec(msg);
    if (lm) line = Number(lm[1]);
    else {
      const pm = /position (\d+)/i.exec(msg);
      if (pm) line = body.slice(0, Number(pm[1])).split('\n').length;
    }
    const code = line ? (splitLines(body)[line - 1] ?? '').trim() : null;
    return { ok: false, line, message: `Invalid JSON: ${msg}`, code: code ? clip(code, 300) : null };
  }
}

function parseMarked(stdout: string): Map<string, { ok: boolean | null; line: number | null; msg: string; text: string }> {
  const out = new Map<string, { ok: boolean | null; line: number | null; msg: string; text: string }>();
  for (const raw of stdout.split(/\r?\n/)) {
    const i = raw.indexOf(MARK);
    if (i < 0) continue;
    try {
      const r = JSON.parse(raw.slice(i + MARK.length)) as { file?: unknown; ok?: unknown; line?: unknown; msg?: unknown; text?: unknown };
      if (typeof r.file !== 'string') continue;
      out.set(path.resolve(r.file).toLowerCase(), {
        ok: typeof r.ok === 'boolean' ? r.ok : null,
        line: typeof r.line === 'number' && r.line > 0 ? r.line : null,
        msg: typeof r.msg === 'string' ? r.msg : '',
        text: typeof r.text === 'string' ? r.text : '',
      });
    } catch {
      /* not ours */
    }
  }
  return out;
}

function toResult(r: { ok: boolean | null; line: number | null; msg: string; text: string } | undefined, okMessage: string): SyntaxResult | null {
  if (!r || r.ok === null) return null;
  if (r.ok) return { ok: true, line: null, message: okMessage };
  return { ok: false, line: r.line, message: r.msg || 'Syntax error.', code: r.text ? clip(r.text, 300) : null };
}

/** compile() of several Python files in ONE process. Map key: lower-cased absolute path. */
async function checkPythonFiles(
  absFiles: readonly string[],
  o: { workspace: string; exec: AuditExec; signal?: AbortSignal; timeoutMs: number },
): Promise<Map<string, SyntaxResult>> {
  const out = new Map<string, SyntaxResult>();
  if (!absFiles.length) return out;
  let interpreter;
  try {
    interpreter = await resolveInterpreter('python', o.workspace);
  } catch (err) {
    rethrowIfAbort(err, o.signal);
    return out; // no Python here — not checked
  }
  const r = await o.exec(interpreter.file, [...interpreter.args, '-I', '-B', '-c', PY_SCRIPT, ...absFiles], {
    cwd: o.workspace,
    timeoutMs: o.timeoutMs,
    signal: o.signal,
  });
  const parsed = parseMarked(r.stdout);
  for (const f of absFiles) {
    const res = toResult(parsed.get(path.resolve(f).toLowerCase()), 'Python syntax is OK.');
    if (res) out.set(path.resolve(f).toLowerCase(), res);
  }
  return out;
}

/** Syntax-only TypeScript / JSX parse of several files in ONE node process (needs the workspace's typescript). */
async function checkTsFiles(
  absFiles: readonly string[],
  o: { workspace: string; exec: AuditExec; signal?: AbortSignal; timeoutMs: number },
): Promise<Map<string, SyntaxResult>> {
  const out = new Map<string, SyntaxResult>();
  if (!absFiles.length) return out;
  const tsModule = typescriptModule(o.workspace);
  if (!tsModule) {
    const bin = nativeTsc(o.workspace);
    return bin ? checkTsFilesNative(bin, absFiles, o) : out;
  }
  const r = await o.exec(process.execPath, ['-e', TS_SCRIPT, tsModule, ...absFiles], { cwd: o.workspace, timeoutMs: o.timeoutMs, signal: o.signal });
  const parsed = parseMarked(r.stdout);
  for (const f of absFiles) {
    const res = toResult(parsed.get(path.resolve(f).toLowerCase()), 'TypeScript syntax is OK.');
    if (res) out.set(path.resolve(f).toLowerCase(), res);
  }
  return out;
}

/** TS1xxx (syntax) and TS17xxx (JSX syntax) diagnostics. */
const SYNTAX_CODE = /^TS(?:1\d{3}|17\d{3})$/;

/**
 * TypeScript ≥ 7 has no JS API: the native tsc on just these files without config, lib or module resolution; only its
 * syntax diagnostics count (everything else is noise without the project's config).
 */
async function checkTsFilesNative(
  bin: string,
  absFiles: readonly string[],
  o: { workspace: string; exec: AuditExec; signal?: AbortSignal; timeoutMs: number },
): Promise<Map<string, SyntaxResult>> {
  const out = new Map<string, SyntaxResult>();
  const args = [
    bin,
    '--ignoreConfig',
    '--noEmit',
    '--pretty',
    'false',
    '--noResolve',
    '--noLib',
    '--skipLibCheck',
    '--types',
    '',
    '--allowJs',
    '--jsx',
    'preserve',
    '--target',
    'esnext',
    '--module',
    'esnext',
    ...absFiles,
  ];
  const r = await o.exec(process.execPath, args, { cwd: o.workspace, timeoutMs: o.timeoutMs, signal: o.signal });
  if (r.timedOut || r.code === null) return out;
  const text = `${r.stdout}\n${r.stderr}`;
  if (/error TS5\d{3}/.test(text) && !TSC_LINE_ANY.test(text)) return out; // option / config problem: not checked
  const firstError = new Map<string, { line: number; code: string; message: string }>();
  for (const raw of text.split(/\r?\n/)) {
    const m = TSC_LINE.exec(raw.trim());
    if (!m || !SYNTAX_CODE.test(m[4])) continue;
    const key = path.resolve(o.workspace, m[1]).toLowerCase();
    if (!firstError.has(key)) firstError.set(key, { line: Number(m[2]), code: m[4], message: m[5] });
  }
  for (const f of absFiles) {
    const key = path.resolve(f).toLowerCase();
    const e = firstError.get(key);
    if (!e) {
      out.set(key, { ok: true, line: null, message: 'TypeScript syntax is OK.' });
      continue;
    }
    let codeLine = '';
    try {
      codeLine = (splitLines(fs.readFileSync(f, 'utf8'))[e.line - 1] ?? '').trim();
    } catch {
      codeLine = '';
    }
    out.set(key, { ok: false, line: e.line, message: `${e.code}: ${e.message}`, code: codeLine ? clip(codeLine, 300) : null });
  }
  return out;
}

const ESM_SYNTAX =
  /^\s*(?:import\s*(?:\{|\*|['"])|import\s+[\w$]+\s*(?:,|from\b)|export\s+(?:default\b|const\b|let\b|var\b|function\b|class\b|async\b|\{|\*))/m;

/**
 * `node --check` of one file. null when the checker itself failed or the file looks like JSX. A `.js` file with ES
 * module syntax is checked as a `.mjs` copy: Node's module-type detection makes `node --check` pass such a file even
 * when it has a syntax error (no "type": "module" in package.json).
 */
async function checkNodeFile(
  absFile: string,
  o: { workspace: string; exec: AuditExec; signal?: AbortSignal; timeoutMs: number },
): Promise<SyntaxResult | null> {
  let r = await o.exec(process.execPath, ['--check', absFile], { cwd: o.workspace, timeoutMs: o.timeoutMs, signal: o.signal });
  if (r.timedOut || r.code === null) return null;
  if (r.code === 0 && extOf(absFile) === '.js') {
    let src = '';
    try {
      src = fs.readFileSync(absFile, 'utf8');
    } catch {
      src = '';
    }
    if (ESM_SYNTAX.test(src)) {
      const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-audit-esm-'));
      try {
        const copy = path.join(dir, `${path.basename(absFile, '.js')}.mjs`);
        fs.writeFileSync(copy, src);
        const again = await o.exec(process.execPath, ['--check', copy], { cwd: o.workspace, timeoutMs: o.timeoutMs, signal: o.signal });
        if (again.timedOut || again.code === null) return null;
        r = again;
      } finally {
        fs.rmSync(dir, { recursive: true, force: true });
      }
    }
  }
  if (r.code === 0) return { ok: true, line: null, message: 'JavaScript syntax is OK.' };
  const text = `${r.stderr}\n${r.stdout}`;
  const errLine = /^\s*(\w*Error): (.+)$/m.exec(text);
  if (!errLine || !/SyntaxError/.test(errLine[1])) return null;
  const lines = text.split(/\r?\n/);
  let line: number | null = null;
  let code: string | null = null;
  const at = lines.findIndex((l) => /:(\d+)\s*$/.test(l) && l.length > 2);
  if (at >= 0) {
    line = Number(/:(\d+)\s*$/.exec(lines[at])![1]);
    code = (lines[at + 1] ?? '').trim() || null;
  }
  // JSX in a .js file is not JavaScript node can parse — not a finding
  if (/Unexpected token '<'/.test(errLine[2])) {
    try {
      const src = fs.readFileSync(absFile, 'utf8');
      if (/<\/[A-Za-z]|\/>/.test(src)) return null;
    } catch {
      return null;
    }
  }
  return { ok: false, line, message: `${errLine[1]}: ${errLine[2].trim()}`, code: code ? clip(code, 300) : null };
}

// ───────────────────────────── public: one file ─────────────────────────────

/** One file by its extension; null when there is no checker for the type or the checker could not run. */
export async function checkSyntaxImpl(
  absFile: string,
  opts: { workspace: string; exec?: AuditExec; signal?: AbortSignal; timeoutMs?: number },
): Promise<SyntaxResult | null> {
  const workspace = opts.workspace;
  const rel = toPosix(path.relative(workspace, absFile));
  const kind = syntaxKindOf(rel.startsWith('..') ? baseName(absFile) : rel, workspace);
  if (!kind) return null;
  const o = { workspace, exec: opts.exec ?? defaultAuditExec, signal: opts.signal, timeoutMs: opts.timeoutMs ?? SYNTAX_TIMEOUT_MS };
  try {
    if (kind === 'json') {
      const st = fs.statSync(absFile);
      if (!st.isFile() || st.size > 4 * 1024 * 1024) return null;
      return checkJsonText(fs.readFileSync(absFile, 'utf8'));
    }
    if (kind === 'node') return await checkNodeFile(absFile, o);
    const map = kind === 'python' ? await checkPythonFiles([absFile], o) : await checkTsFiles([absFile], o);
    return map.get(path.resolve(absFile).toLowerCase()) ?? null;
  } catch (err) {
    rethrowIfAbort(err, opts.signal);
    return null;
  }
}

// ───────────────────────────── the audit's syntax pass ─────────────────────────────

function syntaxFinding(rel: string, r: SyntaxResult): AuditFinding {
  const where = r.line ? ` (line ${r.line})` : '';
  return finding('syntax', 'block', rel, r.line, `${rel} does not parse${where}: ${r.message}`, r.code ?? null);
}

/**
 * Syntax findings (block) for the changed files: at most 40 files, Python in one process, node --check per file, JSON
 * in process, TypeScript syntax-only per file + one tsc --noEmit (type errors in changed files) when a tsconfig.json exists.
 */
export async function syntaxFindings(o: {
  workspace: string;
  files: readonly ChangedFile[];
  exec?: AuditExec;
  signal?: AbortSignal;
}): Promise<{ findings: AuditFinding[]; checked: string[] }> {
  const ws = o.workspace;
  const exec = o.exec ?? defaultAuditExec;
  const byKind: Record<SyntaxKind, ChangedFile[]> = { python: [], node: [], json: [], ts: [] };
  let count = 0;
  for (const f of o.files) {
    if (f.after === null || count >= MAX_SYNTAX_FILES) continue;
    const kind = syntaxKindOf(f.path, ws);
    if (!kind) continue;
    byKind[kind].push(f);
    count++;
  }
  const abs = (rel: string) => path.join(ws, ...rel.split('/'));
  const results = new Map<string, SyntaxResult>(); // rel → result
  const checked: string[] = [];
  const guard = async (fn: () => Promise<void>) => {
    try {
      await fn();
    } catch (err) {
      rethrowIfAbort(err, o.signal);
    }
  };

  for (const f of byKind.json) {
    checked.push(f.path);
    results.set(f.path, checkJsonText(f.after ?? ''));
  }
  await guard(async () => {
    if (!byKind.python.length) return;
    const map = await checkPythonFiles(byKind.python.map((f) => abs(f.path)), {
      workspace: ws,
      exec,
      signal: o.signal,
      timeoutMs: Math.max(30_000, byKind.python.length * 2_000),
    });
    for (const f of byKind.python) {
      const r = map.get(path.resolve(abs(f.path)).toLowerCase());
      if (r) {
        results.set(f.path, r);
        checked.push(f.path);
      }
    }
  });
  await guard(async () => {
    const res = await mapLimit(byKind.node, 4, (f) =>
      checkNodeFile(abs(f.path), { workspace: ws, exec, signal: o.signal, timeoutMs: SYNTAX_TIMEOUT_MS }),
    );
    byKind.node.forEach((f, i) => {
      const r = res[i];
      if (r) {
        results.set(f.path, r);
        checked.push(f.path);
      }
    });
  });
  await guard(async () => {
    if (!byKind.ts.length) return;
    const map = await checkTsFiles(byKind.ts.map((f) => abs(f.path)), { workspace: ws, exec, signal: o.signal, timeoutMs: 60_000 });
    for (const f of byKind.ts) {
      const r = map.get(path.resolve(abs(f.path)).toLowerCase());
      if (r) {
        results.set(f.path, r);
        checked.push(f.path);
      }
    }
  });

  const findings: AuditFinding[] = [];
  for (const [rel, r] of results) if (!r.ok) findings.push(syntaxFinding(rel, r));

  // ONE tsc --noEmit for the project: type errors in changed .ts files that still parse
  await guard(async () => {
    const tsChanged = o.files.filter((f) => f.after !== null && /\.(?:ts|tsx|mts|cts)$/i.test(f.path) && !/\.d\.[mc]?ts$/i.test(f.path));
    const tscBin = path.join(ws, 'node_modules', 'typescript', 'bin', 'tsc');
    if (!tsChanged.length || !fs.existsSync(tscBin) || !fs.existsSync(path.join(ws, 'tsconfig.json'))) return;
    const r = await exec(process.execPath, [tscBin, '--noEmit', '-p', ws, '--pretty', 'false'], { cwd: ws, timeoutMs: TSC_TIMEOUT_MS, signal: o.signal });
    if (r.timedOut) return;
    const changed = new Map(tsChanged.map((f) => [f.path.toLowerCase(), f]));
    const perFile = new Map<string, { line: number; code: string; message: string; count: number }>();
    for (const raw of `${r.stdout}\n${r.stderr}`.split(/\r?\n/)) {
      const m = TSC_LINE.exec(raw.trim());
      if (!m) continue;
      const rel = toPosix(path.relative(ws, path.resolve(ws, m[1])));
      const f = changed.get(rel.toLowerCase());
      if (!f) continue;
      const prev = perFile.get(f.path);
      if (prev) prev.count++;
      else perFile.set(f.path, { line: Number(m[2]), code: m[4], message: m[5], count: 1 });
    }
    for (const [rel, e] of perFile) {
      if (results.get(rel)?.ok === false) continue; // already reported as a parse error
      const more = e.count > 1 ? ` (and ${e.count - 1} more error${e.count > 2 ? 's' : ''} in this file)` : '';
      const codeLine = (splitLines(changed.get(rel.toLowerCase())?.after ?? '')[e.line - 1] ?? '').trim();
      // a parse error (TS1xxx / TS17xxx) is proven broken → block; a type error may have been there before the builder
      // touched the file (only one tsc run, no comparison with the start) → warn
      const parseError = /^TS1\d{3}$|^TS17\d{3}$/.test(e.code);
      findings.push(
        finding(
          'syntax',
          parseError ? 'block' : 'warn',
          rel,
          e.line,
          parseError
            ? `${rel} does not compile (line ${e.line}): ${e.code}: ${e.message}${more}`
            : `${rel} has type errors (line ${e.line}): ${e.code}: ${e.message}${more}`,
          codeLine || null,
        ),
      );
    }
    for (const f of tsChanged) if (!checked.includes(f.path)) checked.push(f.path);
  });

  return { findings, checked };
}
