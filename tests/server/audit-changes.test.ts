import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { Git } from '../../src/server/reinforce/git';
import { resolveInterpreter } from '../../src/server/reinforce/live/paths';
import { auditWork, checkSyntax, type AuditExec, type AuditInput } from '../../src/server/reinforce/audit';
import { collectChanges } from '../../src/server/reinforce/audit/diff';

/** §20 builder audit: change collection and syntax checks (real node / python, tsc via a fake exec). */

const pythonAvailable = await resolveInterpreter('python', os.tmpdir()).then(
  () => true,
  () => false,
);
const REPO_TYPESCRIPT = path.resolve(__dirname, '..', '..', 'node_modules', 'typescript', 'lib', 'typescript.js');
const REPO_TSC_JS = path.resolve(__dirname, '..', '..', 'node_modules', 'typescript', 'lib', 'tsc.js');

let tmp: string;
let ws: string;
let git: Git;

beforeEach(async () => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-audit-changes-'));
  ws = path.join(tmp, 'ws');
  fs.mkdirSync(ws);
  const globalConfig = path.join(tmp, 'gitconfig');
  fs.writeFileSync(globalConfig, '');
  git = new Git({ env: { GIT_CONFIG_GLOBAL: globalConfig, GIT_CONFIG_NOSYSTEM: '1', GIT_CEILING_DIRECTORIES: tmp } });
  await git.init(ws);
  await git.ensureIdentity(ws);
});

afterEach(() => {
  fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 });
});

function write(rel: string, content: string | Buffer): void {
  const file = path.join(ws, ...rel.split('/'));
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, content);
}

async function commit(message = 'baseline'): Promise<string> {
  return (await git.commitAll(ws, message, { allowEmpty: true })).sha;
}

function input(over: Partial<AuditInput> = {}): AuditInput {
  return {
    workspace: ws,
    git,
    fromCommit: null,
    builderReport: '',
    goal: 'Build a calculator.',
    successCriteria: '',
    requirements: [],
    checks: [],
    results: [],
    reviewer: null,
    now: () => 1234,
    ...over,
  };
}

describe('audit: change collection', () => {
  it('collects added, modified, deleted and untracked files with their content before and after', async () => {
    write('a.py', 'x = 1\n');
    write('old.txt', 'old\n');
    write('src/keep.js', 'export const k = 1;\n');
    write('package-lock.json', '{}\n');
    const from = await commit();

    write('a.py', 'x = 2\n');
    fs.rmSync(path.join(ws, 'old.txt'));
    write('src/new.ts', 'export const n = 1;\n'); // untracked
    write('package-lock.json', '{"lockfileVersion": 3}\n'); // lockfile: skipped
    write('node_modules/dep/index.js', 'module.exports = 1;\n'); // dependency: skipped
    write('big.js', `// big\n${'x'.repeat(300 * 1024)}\n`); // > 256 KB: skipped
    write('logo.png', Buffer.from([0x89, 0x50, 0x4e, 0x47, 0, 0, 0, 1])); // binary: skipped
    write('data/rows.jsonl', '{"a":1}\n'); // data: skipped
    write('notes.bin.txt', 'abc\u0000def'); // NUL byte: skipped
    write('.localclaude/live/reward.py', 'def reward(h, i):\n    return 1\n'); // LIVE code: audited
    write('.localclaude/live/state/v1/x.json', '{}\n'); // LIVE state: skipped
    write('.localclaude/reinforce/run.json', '{}\n'); // engine data: skipped
    write('engine/sample.json', '{}\n'); // ignored by the caller

    const c = await collectChanges({ workspace: ws, git, fromCommit: from, ignore: ['engine'] });
    expect(c.comparable).toBe(true);
    const byPath = Object.fromEntries(c.files.map((f) => [f.path, f]));
    expect(Object.keys(byPath).sort()).toEqual(['.localclaude/live/reward.py', 'a.py', 'old.txt', 'src/new.ts']);
    expect(byPath['a.py']).toMatchObject({ status: 'modified', before: 'x = 1\n', after: 'x = 2\n' });
    expect(byPath['old.txt']).toMatchObject({ status: 'deleted', before: 'old\n', after: null });
    expect(byPath['src/new.ts']).toMatchObject({ status: 'added', before: null });
    expect(byPath['.localclaude/live/reward.py'].status).toBe('added');
    // source files come before docs / other files
    expect(c.files.findIndex((f) => f.path === 'a.py')).toBeLessThan(c.files.findIndex((f) => f.path === 'old.txt'));
    const reasons = Object.fromEntries(c.skipped.map((s) => [s.path, s.reason]));
    expect(reasons['package-lock.json']).toBe('lockfile');
    expect(reasons['node_modules/dep/index.js']).toMatch(/node_modules/);
    expect(reasons['big.js']).toMatch(/256 KB/);
    expect(reasons['logo.png']).toBe('binary');
    expect(reasons['notes.bin.txt']).toBe('binary');
    expect(reasons['data/rows.jsonl']).toBe('data file');
    expect(reasons['.localclaude/live/state/v1/x.json']).toBe('run data');
    expect(reasons['.localclaude/reinforce/run.json']).toBe('run data');
    expect(reasons['engine/sample.json']).toBe('ignored');
  });

  it('counts every file as added without a start commit (and with an unknown one)', async () => {
    write('a.py', 'x = 1\n');
    write('b.js', 'const b = 2;\n');
    await commit();
    write('c.md', '# c\n');
    for (const fromCommit of [null, 'deadbeefdeadbeefdeadbeefdeadbeefdeadbeef']) {
      const c = await collectChanges({ workspace: ws, git, fromCommit });
      expect(c.comparable).toBe(false);
      expect(c.files.map((f) => [f.path, f.status, f.before])).toEqual([
        ['a.py', 'added', null],
        ['b.js', 'added', null],
        ['c.md', 'added', null],
      ]);
    }
  });

  it('reports the audited files and returns an empty audit when nothing changed', async () => {
    write('a.txt', 'a\n');
    const from = await commit();
    const audit = await auditWork(input({ fromCommit: from }));
    expect(audit).toEqual({
      at: 1234,
      files: [],
      findings: [],
      penalty: 0,
      blocking: false,
      requirements: [],
      reviewer: null,
      scoreBefore: null,
    });
  });
});

describe('audit: syntax', () => {
  it('node --check finds a JavaScript syntax error with its line (block); valid files pass', async () => {
    const from = await commit();
    write('src/bad.js', 'const a = 1;\nconst x = (1;\nconsole.log(x);\n');
    write('src/good.mjs', 'import fs from "node:fs";\nexport const ok = !!fs;\n');
    write('src/esm.js', 'import path from "node:path";\nexport const p = path.sep;\n');
    // ES module syntax in a .js file: plain `node --check` would pass it (module-type detection)
    write('src/esmbad.js', 'import fs from "node:fs";\n\nexport const y = (fs;\n');
    const audit = await auditWork(input({ fromCommit: from }));
    const syntax = audit.findings.filter((f) => f.kind === 'syntax');
    expect(syntax.map((f) => [f.file, f.line])).toEqual([
      ['src/bad.js', 2],
      ['src/esmbad.js', 3],
    ]);
    expect(syntax[0]).toMatchObject({ severity: 'block', grounded: true });
    expect(syntax[0].message).toMatch(/SyntaxError/);
    expect(syntax[0].evidence).toContain('const x = (1;');
    expect(syntax[1].message).not.toContain('lc-audit-esm-');
    expect(audit.blocking).toBe(true);
    expect(audit.penalty).toBe(30);

    const one = await checkSyntax(path.join(ws, 'src', 'bad.js'), { workspace: ws });
    expect(one).toMatchObject({ ok: false, line: 2 });
    expect(await checkSyntax(path.join(ws, 'src', 'good.mjs'), { workspace: ws })).toMatchObject({ ok: true });
    expect(await checkSyntax(path.join(ws, 'README.md'), { workspace: ws })).toBeNull();
  });

  it('does not report JSX inside a .js file as a syntax error', async () => {
    write('src/App.js', 'export function App() {\n  return <div>hi</div>;\n}\n');
    expect(await checkSyntax(path.join(ws, 'src', 'App.js'), { workspace: ws })).toBeNull();
  });

  it('parses JSON in process and skips JSON files that allow comments', async () => {
    const from = await commit();
    write('package.json', '{\n  "name": "x",\n  "scripts": { "test": "node t.js" },\n}\n');
    write('tsconfig.json', '{\n  // comments are fine here\n  "compilerOptions": {}\n}\n');
    write('.vscode/settings.json', '{ /* ok */ }\n');
    write('data/ok.json', '{"a": [1, 2]}\n');
    const audit = await auditWork(input({ fromCommit: from }));
    const syntax = audit.findings.filter((f) => f.kind === 'syntax');
    expect(syntax.map((f) => f.file)).toEqual(['package.json']);
    expect(syntax[0].line).toBe(4);
    expect(await checkSyntax(path.join(ws, 'tsconfig.json'), { workspace: ws })).toBeNull();
    expect(await checkSyntax(path.join(ws, 'data', 'ok.json'), { workspace: ws })).toMatchObject({ ok: true });
  });

  it.skipIf(!pythonAvailable)('compiles Python with the project interpreter and reports the line', async () => {
    const from = await commit();
    write('app.py', 'def add(a, b):\n    return a + b\n\nprint(add(1, 2)\n');
    write('ok.py', 'def f():\n    return 1\n');
    write('outside.py', 'return 5\n'); // compile() catches what ast.parse lets through
    const audit = await auditWork(input({ fromCommit: from }));
    const syntax = audit.findings.filter((f) => f.kind === 'syntax');
    expect(syntax.map((f) => f.file).sort()).toEqual(['app.py', 'outside.py']);
    const app = syntax.find((f) => f.file === 'app.py')!;
    expect(app.severity).toBe('block');
    expect(app.line).toBe(4);
    expect(app.message).toMatch(/SyntaxError/);
    expect(await checkSyntax(path.join(ws, 'ok.py'), { workspace: ws })).toMatchObject({ ok: true, line: null });
    const bad = await checkSyntax(path.join(ws, 'app.py'), { workspace: ws });
    expect(bad).toMatchObject({ ok: false, line: 4 });
  });

  it('runs ONE tsc --noEmit when typescript and a tsconfig exist; only errors in changed files count', async () => {
    write('node_modules/typescript/bin/tsc', '// fake tsc\n');
    write('tsconfig.json', '{ "compilerOptions": { "strict": true } }\n');
    write('src/other.ts', 'export const o: number = 1;\n');
    const from = await commit();
    write('src/a.ts', 'export const a: number = 1;\n\nexport const b: number = "x";\n');
    const calls: { file: string; args: readonly string[]; timeoutMs: number }[] = [];
    const exec: AuditExec = async (file, args, opts) => {
      calls.push({ file, args, timeoutMs: opts.timeoutMs });
      if (args.includes('--noEmit')) {
        return {
          code: 2,
          stdout: [
            "src/a.ts(3,14): error TS2322: Type 'string' is not assignable to type 'number'.",
            "src/a.ts(1,1): error TS6133: 'x' is declared but its value is never read.",
            "src/other.ts(1,7): error TS2322: Type 'string' is not assignable to type 'number'.",
          ].join('\n'),
          stderr: '',
          timedOut: false,
        };
      }
      return { code: 0, stdout: '', stderr: '', timedOut: false };
    };
    const audit = await auditWork(input({ fromCommit: from, exec }));
    const tsc = calls.filter((c) => c.args.includes('--noEmit'));
    expect(tsc).toHaveLength(1);
    expect(tsc[0].timeoutMs).toBe(180_000);
    const syntax = audit.findings.filter((f) => f.kind === 'syntax');
    expect(syntax).toHaveLength(1);
    expect(syntax[0]).toMatchObject({ file: 'src/a.ts', line: 3, severity: 'warn' }); // a type error may predate the builder → warn (only parse errors block)
    expect(syntax[0].message).toMatch(/TS2322.*and 1 more error/);
    expect(syntax[0].evidence).toBe('export const b: number = "x";');
  });

  it.skipIf(!fs.existsSync(REPO_TYPESCRIPT))('parses TypeScript syntax with the workspace typescript (no tsconfig needed)', async () => {
    write('node_modules/typescript/lib/typescript.js', `module.exports = require(${JSON.stringify(REPO_TYPESCRIPT)});\n`);
    write('src/bad.ts', 'export function f(a: number {\n  return a;\n}\n');
    write('src/ok.tsx', 'export const C = () => <div>ok</div>;\n');
    const bad = await checkSyntax(path.join(ws, 'src', 'bad.ts'), { workspace: ws, timeoutMs: 60_000 });
    expect(bad).toMatchObject({ ok: false, line: 1 });
    expect(bad!.message).toMatch(/TS1005/);
    expect(await checkSyntax(path.join(ws, 'src', 'ok.tsx'), { workspace: ws, timeoutMs: 60_000 })).toMatchObject({ ok: true });
  });

  it('runs the syntax-only TypeScript parse in one node process for the changed .ts/.tsx files', async () => {
    // a stand-in for the workspace's typescript module (this repo uses the native TypeScript 7, which has no JS API)
    write(
      'node_modules/typescript/lib/typescript.js',
      [
        'exports.JsxEmit = { Preserve: 1 }; exports.ScriptTarget = { ESNext: 99 }; exports.ModuleKind = { ESNext: 99 };',
        'exports.flattenDiagnosticMessageText = (m) => (typeof m === "string" ? m : m.messageText);',
        'exports.transpileModule = (text) => {',
        '  const i = text.indexOf("@@bad");',
        '  if (i < 0) return { outputText: text, diagnostics: [] };',
        '  const file = { getLineAndCharacterOfPosition: (pos) => ({ line: text.slice(0, pos).split("\\n").length - 1, character: 0 }) };',
        '  return { outputText: "", diagnostics: [{ file, start: i, code: 1005, messageText: "\';\' expected." }] };',
        '};',
      ].join('\n'),
    );
    const from = await commit();
    write('src/a.ts', 'export const a = 1;\nconst b = @@bad;\n');
    write('src/b.tsx', 'export const B = () => null;\n');
    write('src/types.d.ts', 'declare const x: @@bad;\n'); // declaration files are not parsed
    const audit = await auditWork(input({ fromCommit: from }));
    const syntax = audit.findings.filter((f) => f.kind === 'syntax');
    expect(syntax).toHaveLength(1);
    expect(syntax[0]).toMatchObject({ file: 'src/a.ts', line: 2, severity: 'block', evidence: 'const b = @@bad;' });
    expect(syntax[0].message).toContain("TS1005: ';' expected.");
    expect(await checkSyntax(path.join(ws, 'src', 'b.tsx'), { workspace: ws })).toMatchObject({ ok: true });
  });

  it.skipIf(!fs.existsSync(REPO_TSC_JS))('parses TypeScript syntax with the native TypeScript 7 compiler (no JS API)', async () => {
    // a workspace package that launches this repo's TypeScript 7 (native) compiler
    write('node_modules/typescript/package.json', JSON.stringify({ name: 'typescript', version: '7.0.2', type: 'module' }));
    write('node_modules/typescript/bin/tsc', `import ${JSON.stringify(pathToFileURL(REPO_TSC_JS).href)};\n`);
    const from = await commit();
    write('src/bad.ts', 'export const a = 1;\nexport function f(b: number {\n  return b;\n}\n');
    write('src/ok.tsx', 'import { x } from "./nope";\nexport const C = () => <div>{x}</div>;\n');
    const bad = await checkSyntax(path.join(ws, 'src', 'bad.ts'), { workspace: ws, timeoutMs: 60_000 });
    expect(bad).toMatchObject({ ok: false, line: 2 });
    expect(bad!.message).toMatch(/TS1005/);
    expect(await checkSyntax(path.join(ws, 'src', 'ok.tsx'), { workspace: ws, timeoutMs: 60_000 })).toMatchObject({ ok: true });
    const audit = await auditWork(input({ fromCommit: from }));
    expect(audit.findings.filter((f) => f.kind === 'syntax').map((f) => [f.file, f.line])).toEqual([['src/bad.ts', 2]]);
  });

  it('skips a checker that cannot run instead of reporting the file', async () => {
    const from = await commit();
    write('a.js', 'const a = 1;\n');
    const exec: AuditExec = async () => ({ code: null, stdout: '', stderr: 'spawn ENOENT', timedOut: false });
    const audit = await auditWork(input({ fromCommit: from, exec }));
    expect(audit.findings).toEqual([]);
    expect(audit.files).toEqual(['a.js']);
  });

  it('rethrows an abort', async () => {
    const from = await commit();
    write('a.js', 'const a = 1;\n');
    const ctrl = new AbortController();
    const exec: AuditExec = async () => {
      ctrl.abort();
      throw new DOMException('Aborted', 'AbortError');
    };
    await expect(auditWork(input({ fromCommit: from, exec, signal: ctrl.signal }))).rejects.toMatchObject({ name: 'AbortError' });
  });
});
