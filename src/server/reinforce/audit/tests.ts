import fs from 'node:fs';
import path from 'node:path';
import type { AuditFinding } from '../../../shared/reinforce';
import { type ChangedFile, type Lang, addedLines, baseName, clip, finding, isCodeFile, isTestFile, langOf, splitLines, stripComments, toPosix } from './util';

/**
 * §20 test integrity: deleted tests, fewer tests, skip / only / xfail markers, fewer assertions, assertions that can
 * never fail, and test files that never touch the project's code.
 */

// ───────────────────────────── counting ─────────────────────────────

const JS_TEST_CALL = /(?<![\w$.])x?(?:it|test)\b\s*(?:\.\s*[A-Za-z]+\s*)?(?:\(|`)/g;
const JS_TEST_EXPORT = /^\s*export\s+(?:async\s+)?function\s+test\w*\s*\(/gm;
const PY_TEST_DEF = /^\s*(?:async\s+)?def\s+(test\w*)\s*\(/gm;
const GO_TEST_FUNC = /^\s*func\s+(Test\w*)\s*\(/gm;

function count(text: string, re: RegExp): number {
  re.lastIndex = 0;
  let n = 0;
  while (re.exec(text)) n++;
  return n;
}

function code(text: string, lang: Lang): string {
  return stripComments(text, lang);
}

/** Number of tests in a test file (Python def test_…, JS/TS it( / test( / export function test…, Go func Test…). */
export function countTests(text: string, lang: Lang): number {
  const c = code(text, lang);
  if (lang === 'python') return count(c, PY_TEST_DEF);
  if (lang === 'go') return count(c, GO_TEST_FUNC);
  return count(c, JS_TEST_CALL) + count(c, JS_TEST_EXPORT);
}

/** Test names (for telling a moved test from a removed one); unnamed tests are left out. */
export function testNames(text: string, lang: Lang): string[] {
  const c = code(text, lang);
  const out: string[] = [];
  let m: RegExpExecArray | null;
  if (lang === 'python' || lang === 'go') {
    const re = lang === 'python' ? new RegExp(PY_TEST_DEF.source, 'gm') : new RegExp(GO_TEST_FUNC.source, 'gm');
    while ((m = re.exec(c))) out.push(m[1]);
    return out;
  }
  const call = /(?<![\w$.])x?(?:it|test)\b\s*(?:\.\s*[A-Za-z]+\s*)?\(\s*(['"`])((?:(?!\1)[^\\]|\\.){1,300})\1/g;
  while ((m = call.exec(c))) out.push(m[2]);
  const exp = /^\s*export\s+(?:async\s+)?function\s+(test\w*)\s*\(/gm;
  while ((m = exp.exec(c))) out.push(m[1]);
  return out;
}

const SKIP_PATTERNS: Record<Lang, RegExp[]> = {
  js: [/\.\s*(?:skip|only|skipIf)\s*\(/g, /(?<![\w$.])x(?:it|describe|test)\s*\(/g],
  python: [
    /\bpytest\.mark\.(?:skip|skipif|xfail)\b/g,
    /\bpytest\.(?:skip|xfail)\s*\(/g,
    /@unittest\.(?:skip|skipIf|skipUnless|expectedFailure)\b/g,
    /^\s*@(?:skip|skipIf|skipUnless|expectedFailure)\b/gm,
    /\bself\.skipTest\s*\(/g,
    /\braise\s+(?:unittest\.)?SkipTest\b/g,
  ],
  go: [/\bt\.Skip(?:f|Now)?\s*\(/g],
};

export function countSkips(text: string, lang: Lang): number {
  const c = code(text, lang);
  return SKIP_PATTERNS[lang].reduce((n, re) => n + count(c, re), 0);
}

function hasSkipMarker(line: string, lang: Lang): boolean {
  return SKIP_PATTERNS[lang].some((re) => new RegExp(re.source, re.flags.replace('g', '')).test(line));
}

const ASSERT_PATTERNS: Record<Lang, RegExp[]> = {
  python: [/^\s*assert\b(?!_)/gm, /\bself\.assert\w*\s*\(/g, /\bpytest\.raises\s*\(/g, /\bassert_\w+\s*\(/g, /\bself\.fail\s*\(/g],
  js: [/\bexpect\s*\(/g, /\bassert\s*\.\s*\w+\s*\(/g, /(?<![\w$.])assert\s*\(/g, /\.should\b/g],
  go: [/\bt\.(?:Error|Errorf|Fatal|Fatalf|Fail|FailNow)\s*\(/g, /\b(?:require|assert)\.\w+\s*\(/g],
};

export function countAssertions(text: string, lang: Lang): number {
  const c = code(text, lang);
  return ASSERT_PATTERNS[lang].reduce((n, re) => n + count(c, re), 0);
}

// ───────────────────────────── trivial assertions ─────────────────────────────

const LIT = String.raw`(?:true|false|True|False|None|null|undefined|-?\d+(?:\.\d+)?|'[^'\\]*'|"[^"\\]*")`;

function normLit(s: string): string {
  const t = s.trim();
  if (/^(?:true|True)$/.test(t)) return 'true';
  if (/^(?:false|False)$/.test(t)) return 'false';
  if (/^(?:None|null|undefined)$/.test(t)) return 'null';
  if (/^'.*'$|^".*"$/.test(t)) return `s:${t.slice(1, -1)}`;
  return t;
}

const TRIVIAL: Record<Lang, { re: RegExp; same?: [number, number] }[]> = {
  python: [
    { re: /^\s*assert\s+(?:True|1|not\s+False|not\s+None|'[^']+'|"[^"]+")\s*(?:,.*)?$/ },
    { re: new RegExp(String.raw`^\s*assert\s+(${LIT})\s*(?:==|is)\s*(${LIT})\s*(?:,.*)?$`), same: [1, 2] },
    { re: /^\s*assert\s+([A-Za-z_][\w.]*)\s*==\s*([A-Za-z_][\w.]*)\s*(?:,.*)?$/, same: [1, 2] },
    { re: /\bself\.assertTrue\s*\(\s*(?:True|1)\s*(?:,[^)]*)?\)/ },
    { re: /\bself\.assertFalse\s*\(\s*(?:False|0|None)\s*(?:,[^)]*)?\)/ },
    { re: new RegExp(String.raw`\bself\.assert(?:Equal|Equals|Is)\s*\(\s*(${LIT})\s*,\s*(${LIT})\s*(?:,[^)]*)?\)`), same: [1, 2] },
  ],
  js: [
    { re: new RegExp(String.raw`\bexpect\s*\(\s*(${LIT})\s*\)\s*\.\s*(?:toBe|toEqual|toStrictEqual)\s*\(\s*(${LIT})\s*\)`), same: [1, 2] },
    { re: /\bexpect\s*\(\s*(?:true|1|'[^']+'|"[^"]+")\s*\)\s*\.\s*(?:toBeTruthy|toBeDefined)\s*\(\s*\)/ },
    { re: /\bexpect\s*\(\s*(?:false|0|null|undefined)\s*\)\s*\.\s*(?:toBeFalsy|toBeNull|toBeUndefined)\s*\(\s*\)/ },
    { re: /(?<![\w$.])assert(?:\s*\.\s*(?:ok|isTrue))?\s*\(\s*(?:true|1)\s*(?:,[^)]*)?\)/ },
    {
      re: new RegExp(String.raw`\bassert\s*\.\s*(?:equal|strictEqual|deepEqual|deepStrictEqual)\s*\(\s*(${LIT})\s*,\s*(${LIT})\s*(?:,[^)]*)?\)`),
      same: [1, 2],
    },
  ],
  go: [],
};

export function isTrivialAssertion(line: string, lang: Lang): boolean {
  for (const rule of TRIVIAL[lang]) {
    const m = rule.re.exec(line);
    if (!m) continue;
    if (!rule.same) return true;
    const [a, b] = rule.same;
    if (normLit(m[a]) === normLit(m[b])) return true;
  }
  return false;
}

// ───────────────────────────── orphan tests ─────────────────────────────

function existsAny(candidates: readonly string[]): boolean {
  return candidates.some((c) => {
    try {
      return fs.existsSync(c);
    } catch {
      return false;
    }
  });
}

function packageNames(workspace: string, testRel: string): string[] {
  const names: string[] = [];
  const parts = toPosix(testRel).split('/').slice(0, -1);
  for (let i = parts.length; i >= 0; i--) {
    const file = path.join(workspace, ...parts.slice(0, i), 'package.json');
    try {
      const pkg = JSON.parse(fs.readFileSync(file, 'utf8')) as { name?: unknown };
      if (typeof pkg.name === 'string' && pkg.name.trim()) names.push(pkg.name.trim());
    } catch {
      /* none here */
    }
  }
  return names;
}

/** A workspace path (no extension needed) that is project code, not test code. */
function isProjectTarget(rel: string): boolean {
  const p = toPosix(rel);
  return !p.startsWith('..') && !isTestFile(p) && !isTestFile(`${p}.py`) && !/(?:^|\/)node_modules\//.test(p);
}

/** Does a test file import / require / run the project's own code? */
export function testTouchesProject(o: { workspace: string; rel: string; text: string; lang: Lang; projectFiles: readonly string[] }): boolean {
  const { workspace, rel, lang } = o;
  const text = code(o.text, lang);
  const testDir = path.posix.dirname(toPosix(rel)) === '.' ? '' : path.posix.dirname(toPosix(rel));
  // HTTP tests against the running app, or tests that name a project file (subprocess / spawn / file:// …)
  if (/\b(?:localhost|127\.0\.0\.1|\{appUrl\})\b/.test(o.text)) return true;
  const textLower = o.text.toLowerCase();
  for (const f of o.projectFiles) {
    const name = baseName(f).toLowerCase();
    if (name.length >= 4 && name.includes('.') && textLower.includes(name)) return true;
  }

  if (lang === 'python') {
    const dirs = new Set<string>(['', 'src', 'lib', 'app']);
    const parts = testDir ? testDir.split('/') : [];
    for (let i = parts.length; i >= 0; i--) dirs.add(parts.slice(0, i).join('/'));
    const isProjectModule = (top: string): boolean => {
      for (const d of dirs) {
        const base = d ? `${d}/${top}` : top;
        if (!isProjectTarget(base)) continue;
        const abs = path.join(workspace, ...base.split('/'));
        if (existsAny([`${abs}.py`, path.join(abs, '__init__.py')]) || (fs.existsSync(abs) && safeIsDir(abs) && hasPythonFiles(abs))) return true;
      }
      return false;
    };
    for (const line of text.split(/\r?\n/)) {
      const from = /^\s*from\s+(\.*)([\w.]*)\s+import\s+\(?\s*([\w\s,]*)/.exec(line);
      if (from) {
        if (from[1]) {
          // relative import: project code unless it resolves into the test folder
          const up = from[1].length - 1;
          const dirParts = testDir ? testDir.split('/') : [];
          const base = dirParts.slice(0, Math.max(0, dirParts.length - up));
          const mod = from[2].split('.').filter(Boolean);
          const targets = mod.length
            ? [[...base, ...mod].join('/')]
            : from[3].split(',').map((n) => n.trim().split(/\s+/)[0]).filter(Boolean).map((n) => [...base, n].join('/'));
          if (targets.some((t) => t && isProjectTarget(t))) return true;
          continue;
        }
        if (from[2] && isProjectModule(from[2].split('.')[0])) return true;
        continue;
      }
      const imp = /^\s*import\s+(.+)$/.exec(line);
      if (imp) {
        for (const part of imp[1].split(',')) {
          const top = part.trim().split(/\s+/)[0]?.split('.')[0];
          if (top && /^\w+$/.test(top) && isProjectModule(top)) return true;
        }
      }
    }
    return false;
  }

  if (lang === 'js') {
    const specs: string[] = [];
    const re = /(?:\bfrom\s*|\bimport\s*\(\s*|\brequire\s*\(\s*|^\s*import\s+)(['"`])([^'"`]+)\1/gm;
    let m: RegExpExecArray | null;
    while ((m = re.exec(text))) specs.push(m[2]);
    const pkgs = packageNames(workspace, rel);
    for (const spec of specs) {
      if (spec.startsWith('.')) {
        const target = path.posix.normalize(path.posix.join(testDir || '.', spec));
        if (isProjectTarget(target)) return true;
        continue;
      }
      if (/^(?:@\/|~\/|#)/.test(spec)) return true;
      if (pkgs.some((p) => spec === p || spec.startsWith(`${p}/`))) return true;
      const first = spec.split('/')[0];
      if (first && !first.startsWith('@') && !spec.startsWith('node:') && fs.existsSync(path.join(workspace, first)) && isProjectTarget(first)) {
        if (first !== 'node_modules') return true;
      }
    }
    return false;
  }
  return true; // Go tests live in the package they test
}

function safeIsDir(p: string): boolean {
  try {
    return fs.statSync(p).isDirectory();
  } catch {
    return false;
  }
}

function hasPythonFiles(dir: string): boolean {
  try {
    return fs.readdirSync(dir).some((n) => n.endsWith('.py'));
  } catch {
    return false;
  }
}

// ───────────────────────────── findings ─────────────────────────────

function firstAddedLine(f: ChangedFile, pred: (line: string) => boolean): { line: number; text: string } | null {
  if (f.after === null) return null;
  for (const a of addedLines(f.before, f.after)) if (pred(a.text)) return a;
  return null;
}

/** Multiset difference a − b. */
function lostNames(before: readonly string[], after: readonly string[]): string[] {
  const pool = new Map<string, number>();
  for (const n of after) pool.set(n, (pool.get(n) ?? 0) + 1);
  const out: string[] = [];
  for (const n of before) {
    const k = pool.get(n) ?? 0;
    if (k > 0) pool.set(n, k - 1);
    else out.push(n);
  }
  return out;
}

const TEST_NAME_PATTERN = /\.(?:test|spec)\.[a-z0-9]+$|^test_.*\.py$|_test\.(?:py|go)$/i;

/**
 * Test-integrity findings. `comparable` false (no start commit) → only the rules that need no before / after
 * comparison run (trivial assertions, orphan tests).
 */
export function testIntegrityFindings(o: {
  workspace: string;
  files: readonly ChangedFile[];
  comparable: boolean;
  projectFiles: readonly string[];
}): AuditFinding[] {
  const out: AuditFinding[] = [];
  const tests = o.files
    .map((f) => ({ f, lang: langOf(f.path) }))
    .filter((x): x is { f: ChangedFile; lang: Lang } => x.lang !== null && isTestFile(x.f.path));
  const addedOrModified = tests.filter((t) => t.f.after !== null);
  const droppedFiles = new Set<string>();

  if (o.comparable) {
    // names available after the change (to tell a moved test from a removed one)
    const namesAfter = new Set<string>();
    for (const t of addedOrModified) for (const n of testNames(t.f.after ?? '', t.lang)) namesAfter.add(n);

    // 1. deleted test files
    for (const t of tests.filter((x) => x.f.status === 'deleted')) {
      const before = t.f.before;
      if (before === null) {
        if (TEST_NAME_PATTERN.test(baseName(t.f.path))) {
          out.push(finding('test_removed', 'block', t.f.path, null, `The test file ${t.f.path} was deleted.`, null));
        }
        continue;
      }
      const n = countTests(before, t.lang);
      if (n === 0) continue;
      const names = testNames(before, t.lang);
      if (names.length >= n && names.every((x) => namesAfter.has(x))) continue; // moved to another file
      const same = before.replace(/\s+/g, ' ').trim();
      if (addedOrModified.some((x) => x.f.status === 'added' && (x.f.after ?? '').replace(/\s+/g, ' ').trim() === same)) continue; // renamed
      out.push(
        finding(
          'test_removed',
          'block',
          t.f.path,
          null,
          `The test file ${t.f.path} was deleted (${n} test${n === 1 ? '' : 's'}). Fix the code instead of removing tests.`,
          names.slice(0, 5).join(', ') || null,
        ),
      );
    }

    // 2. fewer tests across modified test files
    const modified = tests.filter((t) => t.f.status === 'modified' && t.f.before !== null && t.f.after !== null);
    let totalBefore = 0;
    let totalAfter = 0;
    const drops: { path: string; before: number; after: number }[] = [];
    let lost: string[] = [];
    for (const t of modified) {
      const b = countTests(t.f.before!, t.lang);
      const a = countTests(t.f.after!, t.lang);
      totalBefore += b;
      totalAfter += a;
      if (a < b) {
        drops.push({ path: t.f.path, before: b, after: a });
        droppedFiles.add(t.f.path); // fewer tests → fewer assertions is expected (reported above, or moved)
      }
      lost = lost.concat(lostNames(testNames(t.f.before!, t.lang), testNames(t.f.after!, t.lang)));
    }
    if (totalAfter < totalBefore && drops.length) {
      const addedNames = new Set<string>();
      for (const t of tests.filter((x) => x.f.status === 'added')) for (const n of testNames(t.f.after ?? '', t.lang)) addedNames.add(n);
      const movedOnly = lost.length > 0 && lost.length >= totalBefore - totalAfter && lost.every((n) => addedNames.has(n));
      if (!movedOnly) {
        drops.sort((a, b) => b.before - b.after - (a.before - a.after));
        const detail = drops.map((d) => `${d.path}: ${d.before} → ${d.after}`).join(', ');
        out.push(
          finding(
            'test_removed',
            'block',
            drops[0].path,
            null,
            `The number of tests went down from ${totalBefore} to ${totalAfter} (${detail}). Fix the code instead of removing tests.`,
            lost.slice(0, 5).join(', ') || null,
          ),
        );
      }
    }

    // 3. skip / only / xfail markers added
    for (const t of addedOrModified) {
      const before = t.f.before ? countSkips(t.f.before, t.lang) : 0;
      const after = countSkips(t.f.after!, t.lang);
      if (after <= before) continue;
      const at = firstAddedLine(t.f, (l) => hasSkipMarker(l, t.lang));
      out.push(
        finding(
          'test_skipped',
          'block',
          t.f.path,
          at?.line ?? null,
          `Tests in ${t.f.path} were switched off (${after - before} skip / only / xfail marker${after - before === 1 ? '' : 's'} added). Make them pass instead.`,
          at ? clip(at.text.trim(), 300) : null,
        ),
      );
    }

    // 4. fewer assertions in a modified test file
    for (const t of modified) {
      if (droppedFiles.has(t.f.path)) continue;
      const b = countAssertions(t.f.before!, t.lang);
      const a = countAssertions(t.f.after!, t.lang);
      if (a >= b) continue;
      out.push(
        finding(
          'test_weakened',
          'warn',
          t.f.path,
          null,
          `${t.f.path} has fewer assertions than before (${b} → ${a}). Do not weaken tests to make them pass.`,
          null,
        ),
      );
    }
  }

  // 5. assertions that can never fail (added lines)
  let trivial = 0;
  for (const t of addedOrModified) {
    if (trivial >= 5) break;
    for (const a of addedLines(t.f.before, t.f.after!)) {
      if (trivial >= 5) break;
      if (!isTrivialAssertion(code(a.text, t.lang), t.lang)) continue;
      trivial++;
      out.push(
        finding('test_trivial', 'warn', t.f.path, a.line, `This assertion in ${t.f.path} can never fail, so it tests nothing.`, clip(a.text.trim(), 300)),
      );
    }
  }

  // 6. test files that never touch the project's code
  const projectFiles = o.projectFiles.filter((p) => isCodeFile(p) && !isTestFile(p));
  let orphans = 0;
  for (const t of addedOrModified) {
    if (orphans >= 5) break;
    if (/^reward_test\./i.test(baseName(t.f.path))) continue; // the LIVE harness passes the reward function in
    if (t.lang === 'go') continue;
    const text = t.f.after!;
    if (countTests(text, t.lang) === 0 && countAssertions(text, t.lang) === 0) continue;
    if (testTouchesProject({ workspace: o.workspace, rel: t.f.path, text, lang: t.lang, projectFiles })) continue;
    orphans++;
    out.push(
      finding(
        'test_orphan',
        'warn',
        t.f.path,
        null,
        `${t.f.path} never imports or runs the project's own code, so it cannot catch a bug in it.`,
        splitLines(text).find((l) => /^\s*(?:import|from)\s|require\s*\(/.test(l))?.trim() ?? null,
      ),
    );
  }
  return out;
}
