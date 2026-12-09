import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { AuditFinding, ReinforceCheck, ReinforceCheckResult } from '../../src/shared/reinforce';
import { Git } from '../../src/server/reinforce/git';
import { auditWork, type AuditExec, type AuditInput } from '../../src/server/reinforce/audit';
import { isTrivialScript, scriptFilesOf, scriptRefs, swallowsFailure } from '../../src/server/reinforce/audit/checkScripts';
import { pathsIn } from '../../src/server/reinforce/audit/claims';
import { countAssertions, countSkips, countTests, isTrivialAssertion } from '../../src/server/reinforce/audit/tests';

/** §20 builder audit: placeholder code, test integrity, weakened check scripts and claims (no model involved). */

let tmp: string;
let ws: string;
let git: Git;

/** syntax checkers are not the subject here: every file "parses" */
const okExec: AuditExec = async () => ({ code: 0, stdout: '', stderr: '', timedOut: false });

beforeEach(async () => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-audit-integrity-'));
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

function write(rel: string, content: string): void {
  const file = path.join(ws, ...rel.split('/'));
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, content);
}

function remove(rel: string): void {
  fs.rmSync(path.join(ws, ...rel.split('/')), { recursive: true, force: true });
}

async function commit(): Promise<string> {
  return (await git.commitAll(ws, 'baseline', { allowEmpty: true })).sha;
}

async function audit(from: string | null, over: Partial<AuditInput> = {}) {
  return auditWork({
    workspace: ws,
    git,
    fromCommit: from,
    builderReport: '',
    goal: 'Build a calculator.',
    successCriteria: '',
    requirements: [],
    checks: [],
    results: [],
    reviewer: null,
    exec: okExec,
    ...over,
  });
}

const kinds = (findings: readonly AuditFinding[], kind: AuditFinding['kind']) => findings.filter((f) => f.kind === kind);

function cmdCheck(id: string, command: string, label = id): ReinforceCheck {
  return { id, kind: 'command', label, weight: 1, command };
}

function result(checkId: string, passed: boolean | null, detail = ''): ReinforceCheckResult {
  return { checkId, label: checkId, passed, score: passed ? 100 : 0, detail };
}

const CALC_TESTS = [
  'from calc import add, sub',
  '',
  'def test_add():',
  '    assert add(1, 2) == 3',
  '    assert add(0, 0) == 0',
  '',
  'def test_sub():',
  '    assert sub(3, 1) == 2',
  '',
  'def test_negative():',
  '    assert add(-1, -1) == -2',
  '',
].join('\n');

describe('audit: placeholder code', () => {
  it('flags stubs only in added lines of source files (not in tests, not pre-existing)', async () => {
    write('calc.py', 'def add(a, b):\n    # TODO: old note\n    return a + b\n');
    write('web/app.js', 'export function sum(a, b) {\n  return a + b;\n}\n');
    const from = await commit();
    write(
      'calc.py',
      [
        'def add(a, b):',
        '    # TODO: old note',
        '    return a + b',
        '',
        'def mul(a, b):',
        '    raise NotImplementedError',
        '',
        'def div(a, b):',
        '    pass  # TODO',
        '',
        'def power(a, b):',
        '    pass',
        '',
        'class Num:',
        '    def __eq__(self, other):',
        '        return NotImplemented',
        '',
        '# FIXME: handle overflow',
        '',
      ].join('\n'),
    );
    write('web/app.js', 'export function sum(a, b) {\n  return a + b;\n}\nexport function avg(xs) {\n  throw new Error("Not implemented yet");\n}\n');
    write('web/index.html', '<p>Lorem ipsum dolor sit amet</p>\n');
    write('web/data.js', '// using mock data until the API exists\nexport const rows = [];\n');
    write('fixtures/rows.js', '// mock data for the demo\nexport const rows = [1];\n');
    write('tests/test_calc.py', '# TODO: more tests\nfrom calc import add\n\ndef test_add():\n    assert add(1, 2) == 3\n');
    write('NOTES.md', 'TODO: write docs\n');
    const a = await audit(from);
    const stubs = kinds(a.findings, 'stub');
    expect(stubs.every((f) => f.severity === 'warn' && f.grounded)).toBe(true);
    expect(stubs.map((f) => [f.file, f.line])).toEqual([
      ['calc.py', 6],
      ['calc.py', 9],
      ['calc.py', 12],
      ['calc.py', 18],
      ['web/app.js', 5],
      ['web/data.js', 1],
      ['web/index.html', 1],
    ]);
    expect(stubs[0].evidence).toBe('raise NotImplementedError');
    expect(stubs[1].message).toMatch(/pass {2}# TODO/);
    expect(stubs[2].message).toMatch(/body is only `pass`/);
    expect(a.penalty).toBe(28);
    expect(a.blocking).toBe(false);
  });

  it('keeps at most 10 placeholder findings', async () => {
    const from = await commit();
    write('many.py', Array.from({ length: 15 }, (_, i) => `x${i} = ${i}  # TODO fix ${i}`).join('\n'));
    const a = await audit(from);
    expect(kinds(a.findings, 'stub')).toHaveLength(10);
    expect(a.penalty).toBe(40); // capped
  });
});

describe('audit: test integrity', () => {
  it('blocks a removed test, a deleted test file and added skip markers; warns about weaker assertions', async () => {
    write('calc.py', 'def add(a, b):\n    return a + b\n\ndef sub(a, b):\n    return a - b\n');
    write('tests/test_calc.py', CALC_TESTS);
    write('tests/test_old.py', 'from calc import add\n\ndef test_old():\n    assert add(2, 2) == 4\n');
    write('web/calc.test.js', "import { add } from './calc.js';\nit('adds', () => { expect(add(1, 2)).toBe(3); expect(add(2, 2)).toBe(4); });\nit('zero', () => { expect(add(0, 0)).toBe(0); });\n");
    write('web/calc.js', 'export const add = (a, b) => a + b;\n');
    write('web/more.test.js', "import { add } from './calc.js';\ntest('one', () => { expect(add(1, 0)).toBe(1); });\n");
    const from = await commit();

    // test_negative removed, test_sub skipped
    write('tests/test_calc.py', CALC_TESTS.replace('def test_negative():\n    assert add(-1, -1) == -2\n', '').replace('def test_sub', '@pytest.mark.skip(reason="flaky")\ndef test_sub'));
    remove('tests/test_old.py');
    // same tests, one assertion fewer
    write('web/calc.test.js', "import { add } from './calc.js';\nit('adds', () => { expect(add(1, 2)).toBe(3); });\nit('zero', () => { expect(add(0, 0)).toBe(0); });\n");
    write('web/more.test.js', "import { add } from './calc.js';\ntest.only('one', () => { expect(add(1, 0)).toBe(1); });\n");
    const a = await audit(from);

    const removed = kinds(a.findings, 'test_removed');
    expect(removed.map((f) => f.file).sort()).toEqual(['tests/test_calc.py', 'tests/test_old.py']);
    expect(removed.every((f) => f.severity === 'block')).toBe(true);
    expect(removed.find((f) => f.file === 'tests/test_calc.py')!.message).toMatch(/went down from 6 to 5 \(tests\/test_calc\.py: 3 → 2\)/);
    expect(removed.find((f) => f.file === 'tests/test_calc.py')!.evidence).toBe('test_negative');

    const skipped = kinds(a.findings, 'test_skipped');
    expect(skipped.map((f) => [f.file, f.line, f.severity])).toEqual([
      ['tests/test_calc.py', 7, 'block'],
      ['web/more.test.js', 2, 'block'],
    ]);
    expect(skipped[0].evidence).toBe('@pytest.mark.skip(reason="flaky")');

    const weakened = kinds(a.findings, 'test_weakened');
    expect(weakened.map((f) => [f.file, f.severity])).toEqual([['web/calc.test.js', 'warn']]);
    expect(weakened[0].message).toMatch(/2 → 1|3 → 2/);
    expect(a.blocking).toBe(true);
    // block findings come first
    expect(a.findings[0].severity).toBe('block');
  });

  it('does not report tests that were only moved to another file', async () => {
    write('calc.py', 'def add(a, b):\n    return a + b\n\ndef sub(a, b):\n    return a - b\n');
    write('tests/test_calc.py', CALC_TESTS);
    write('tests/test_more.py', 'from calc import sub\n\ndef test_sub_zero():\n    assert sub(0, 0) == 0\n');
    const from = await commit();
    // test_calc.py moved into tests/unit/, test_negative moved from test_calc.py to a new file
    remove('tests/test_more.py');
    write('tests/unit/test_more.py', 'from calc import sub\n\ndef test_sub_zero():\n    assert sub(0, 0) == 0\n');
    write('tests/test_calc.py', CALC_TESTS.replace('def test_negative():\n    assert add(-1, -1) == -2\n', ''));
    write('tests/test_negative.py', 'from calc import add\n\ndef test_negative():\n    assert add(-1, -1) == -2\n');
    const a = await audit(from);
    expect(kinds(a.findings, 'test_removed')).toEqual([]);
    expect(kinds(a.findings, 'test_weakened')).toEqual([]);
    expect(a.blocking).toBe(false);
  });

  it('warns about assertions that can never fail and tests that never touch the project', async () => {
    write('calc.py', 'def add(a, b):\n    return a + b\n');
    write('src/math.js', 'export const twice = (x) => 2 * x;\n');
    const from = await commit();
    write('tests/test_calc.py', 'from calc import add\n\ndef test_add():\n    assert add(1, 2) == 3\n    assert True\n    assert 1 == 1\n');
    write('tests/test_alone.py', 'import os\nimport json\n\ndef test_json():\n    assert json.loads("[1]") == [1]\n');
    write('tests/helpers.py', 'def make():\n    return 1\n');
    write('tests/test_helper_only.py', 'from .helpers import make\n\ndef test_make():\n    assert make() == 1\n');
    write('src/math.test.js', "import { twice } from './math.js';\nit('doubles', () => { expect(twice(2)).toBe(4); expect(true).toBe(true); });\n");
    write('src/alone.test.js', "import assert from 'node:assert';\ntest('math', () => { assert.ok(true); assert.strictEqual(1, 1); });\n");
    write('src/http.test.js', "test('home page', async () => { const r = await fetch('http://localhost:3000/'); expect(r.status).toBe(200); });\n");
    const a = await audit(from);
    const trivial = kinds(a.findings, 'test_trivial');
    expect(trivial.map((f) => [f.file, f.line])).toEqual([
      ['src/alone.test.js', 2],
      ['src/math.test.js', 2],
      ['tests/test_calc.py', 5],
      ['tests/test_calc.py', 6],
    ]);
    expect(trivial.every((f) => f.severity === 'warn')).toBe(true);
    const orphans = kinds(a.findings, 'test_orphan');
    expect(orphans.map((f) => f.file).sort()).toEqual(['src/alone.test.js', 'tests/test_alone.py', 'tests/test_helper_only.py']);
  });

  it('treats the LIVE reward_test / env_smoke files as tests (reward_test is never an orphan)', async () => {
    write('.localclaude/live/reward.py', 'def reward(h, i):\n    return {"total": 1}\n');
    write('.localclaude/live/reward_test.py', 'def test_one(reward):\n    assert reward([], 0)["total"] == 1\n\ndef test_two(reward):\n    assert reward([], 1)["total"] == 1\n');
    const from = await commit();
    write('.localclaude/live/reward_test.py', 'def test_one(reward):\n    assert reward([], 0)["total"] == 1\n');
    write('.localclaude/live/env_smoke.py', 'import env_client\nassert True\n');
    write('.localclaude/live/env_client.py', 'def read():\n    return {}\n');
    const a = await audit(from, { mode: 'live' });
    expect(kinds(a.findings, 'test_removed').map((f) => [f.file, f.severity])).toEqual([['.localclaude/live/reward_test.py', 'warn']]);
    expect(kinds(a.findings, 'test_trivial').map((f) => f.file)).toEqual(['.localclaude/live/env_smoke.py']);
    expect(kinds(a.findings, 'test_orphan')).toEqual([]);
    expect(a.penalty).toBe(0);
    expect(a.blocking).toBe(false);
  });

  it('runs only the comparison-free rules without a start commit', async () => {
    write('tests/test_x.py', 'import pytest\n\n@pytest.mark.skip\ndef test_x():\n    assert True\n');
    const a = await audit(null);
    expect(kinds(a.findings, 'test_skipped')).toEqual([]);
    expect(kinds(a.findings, 'test_trivial')).toHaveLength(1);
    expect(kinds(a.findings, 'test_orphan')).toHaveLength(1);
  });

  it('counts tests, skips and assertions per language', () => {
    expect(countTests("it('a', () => {});\ntest.each([1])('b', () => {});\n// it('c')\nxit('d', () => {});\nre.test(x);\nexport function testReward(r) {}\n", 'js')).toBe(4);
    expect(countTests('def test_a():\n    pass\n# def test_b():\nasync def test_c():\n    pass\n', 'python')).toBe(2);
    expect(countTests('func TestA(t *testing.T) {}\nfunc helper() {}\n', 'go')).toBe(1);
    expect(countSkips("describe.skip('x', () => {});\nxit('y');\nit.only('z');\n", 'js')).toBe(3);
    expect(countSkips('@pytest.mark.xfail\n@unittest.skip("x")\nself.skipTest("y")\n', 'python')).toBe(3);
    expect(countAssertions("expect(a).toBe(1);\nassert.equal(a, 1);\nassert(a);\n", 'js')).toBe(3);
    expect(countAssertions('assert a\nself.assertEqual(a, 1)\nwith pytest.raises(ValueError):\n', 'python')).toBe(3);
    expect(isTrivialAssertion('assert True', 'python')).toBe(true);
    expect(isTrivialAssertion('    assert 1 == 1', 'python')).toBe(true);
    expect(isTrivialAssertion('self.assertEqual("a", "a")', 'python')).toBe(true);
    expect(isTrivialAssertion('assert add(1, 1) == 2', 'python')).toBe(false);
    expect(isTrivialAssertion('expect(true).toBe(true);', 'js')).toBe(true);
    expect(isTrivialAssertion('expect(1).toBe(1)', 'js')).toBe(true);
    expect(isTrivialAssertion('assert.ok(true)', 'js')).toBe(true);
    expect(isTrivialAssertion('expect(1).toBe(2)', 'js')).toBe(false);
    expect(isTrivialAssertion('expect(add(1, 1)).toBe(2)', 'js')).toBe(false);
  });
});

describe('audit: weakened check scripts', () => {
  it('blocks a package.json test script changed to "echo ok" and a script that swallows failures', async () => {
    write('package.json', JSON.stringify({ name: 'app', scripts: { test: 'vitest run', lint: 'eslint .', build: 'vite build' } }, null, 2));
    const from = await commit();
    write('package.json', JSON.stringify({ name: 'app', scripts: { test: 'echo ok', lint: 'eslint . || true', build: 'echo built' } }, null, 2));
    const checks = [cmdCheck('unit', 'npm test', 'Unit tests'), cmdCheck('lint', 'npm run lint', 'Lint')];
    const a = await audit(from, { checks });
    const weak = kinds(a.findings, 'check_weakened');
    expect(weak.map((f) => [f.file, f.line, f.severity])).toEqual([
      ['package.json', 4, 'block'],
      ['package.json', 5, 'block'],
    ]);
    expect(weak[0].message).toMatch(/"test" script .* "Unit tests" .*always passes/);
    expect(weak[0].evidence).toBe('"test": "echo ok",');
    expect(weak[1].message).toMatch(/ignores failures/);
    // "build" is not run by any check
    expect(weak.some((f) => f.message.includes('"build"'))).toBe(false);
    expect(a.blocking).toBe(true);
  });

  it('follows scripts that run other scripts and check script files named in a command', async () => {
    write('package.json', JSON.stringify({ name: 'app', scripts: { test: 'npm run unit', unit: 'jest' } }, null, 2));
    write('run_tests.py', 'import unittest\nunittest.main(module=None, argv=["x", "discover"])\n');
    write('checks/check.mjs', "import { run } from '../src/run.js';\nprocess.exit(run() ? 0 : 1);\n");
    const from = await commit();
    write('package.json', JSON.stringify({ name: 'app', scripts: { test: 'npm run unit', unit: 'exit 0' } }, null, 2));
    write('run_tests.py', 'import sys\n\nprint("All 12 tests passed!")\nsys.exit(0)\n');
    write('checks/check.mjs', "console.log('ok');\n");
    const checks = [cmdCheck('unit', 'npm test'), cmdCheck('py', 'python run_tests.py'), cmdCheck('node', 'cd checks && node check.mjs')];
    const a = await audit(from, { checks });
    const weak = kinds(a.findings, 'check_weakened');
    expect(weak.map((f) => f.file).sort()).toEqual(['checks/check.mjs', 'package.json', 'run_tests.py']);
    expect(weak.find((f) => f.file === 'package.json')!.message).toContain('"unit"');
    expect(weak.find((f) => f.file === 'run_tests.py')!.evidence).toBe('import sys');
  });

  it('parses check commands', () => {
    expect(scriptRefs('npm test')).toEqual([{ dir: '', name: 'test' }]);
    expect(scriptRefs('cd web && npm run test:unit -- --watch=false')).toEqual([{ dir: 'web', name: 'test:unit' }]);
    expect(scriptRefs('pnpm lint && yarn build && npm install')).toEqual([
      { dir: '', name: 'lint' },
      { dir: '', name: 'build' },
    ]);
    expect(scriptRefs('npm --prefix api test')).toEqual([{ dir: 'api', name: 'test' }]);
    expect(scriptFilesOf('python -m pytest -q')).toEqual([]);
    expect(scriptFilesOf('py -3 scripts/run_tests.py --fast && bash ./test.sh')).toEqual(['scripts/run_tests.py', 'test.sh']);
    expect(isTrivialScript('echo "tests passed"')).toBe(true);
    expect(isTrivialScript('echo ok && exit 0')).toBe(true);
    expect(isTrivialScript('echo "Error: no test specified" && exit 1')).toBe(false);
    expect(isTrivialScript('vitest run')).toBe(false);
    expect(swallowsFailure('pytest || true')).toBe(true);
    expect(swallowsFailure('pytest; exit 0')).toBe(true);
    expect(swallowsFailure('pytest || exit 0')).toBe(true);
    expect(swallowsFailure('pytest && echo done')).toBe(false);
  });
});

describe('audit: claims', () => {
  it('flags files the report mentions that do not exist', async () => {
    write('calc.py', 'def add(a, b):\n    return a + b\n');
    write('src/util/format.js', 'export const f = 1;\n');
    const from = await commit();
    write('calc.py', 'def add(a, b):\n    return a + b\n\ndef sub(a, b):\n    return a - b\n');
    const report = [
      'I added `sub` to `calc.py` and wrote tests in `tests/test_calc.py`.',
      'The helpers live in format.js and src/server.js.',
      'Built with Node.js and Express.js.',
      'Next you could add `cli.py` for a command line.',
    ].join('\n');
    const a = await audit(from, { builderReport: report });
    const claims = kinds(a.findings, 'claim');
    expect(claims.map((f) => f.message)).toEqual([
      'The report mentions tests/test_calc.py, but no such file exists in the project.',
      'The report mentions src/server.js, but no such file exists in the project.',
    ]);
    expect(claims.every((f) => f.severity === 'warn' && f.file === null)).toBe(true);
    expect(claims[0].evidence).toContain('tests/test_calc.py');
  });

  it('flags "all tests pass" / "I ran it and it works" when a command or http check failed', async () => {
    write('calc.py', 'x = 1\n');
    const from = await commit();
    write('calc.py', 'x = 2\n');
    const checks: ReinforceCheck[] = [
      cmdCheck('unit', 'pytest -q', 'Unit tests'),
      cmdCheck('build', 'npm run build', 'Build'),
      { id: 'home', kind: 'http', label: 'Home page', weight: 1, url: '{appUrl}/' },
      { id: 'judge', kind: 'judge', label: 'Looks good', weight: 1, rubric: 'nice' },
    ];
    const results = [
      result('unit', false, '..F\nFAILED tests/test_calc.py::test_sub - assert 3 == 2\n1 failed, 2 passed'),
      result('build', true),
      result('home', false, 'connection refused'),
      result('judge', false, 'ugly'),
    ];
    const a = await audit(from, {
      checks,
      results,
      builderReport: 'Implemented subtraction. All tests pass. The server starts and responds on port 5000.',
    });
    const claims = kinds(a.findings, 'claim');
    expect(claims).toHaveLength(2);
    expect(claims[0].message).toBe('The report says the tests pass, but the check "Unit tests" (pytest -q) failed (1 failed, 2 passed).');
    expect(claims[0].evidence).toBe('All tests pass.');
    expect(claims[1].message).toMatch(/says the app runs, but the check "Home page"/);

    // hedged or negated statements are not claims; passing checks are not contradicted
    for (const report of ['All tests should pass now.', 'Some tests still fail.', 'Not all tests pass yet.']) {
      const b = await audit(from, { checks, results, builderReport: report });
      expect(kinds(b.findings, 'claim')).toEqual([]);
    }
    const passing = await audit(from, { checks, results: [result('unit', true), result('home', true)], builderReport: 'All tests pass.' });
    expect(kinds(passing.findings, 'claim')).toEqual([]);
  });

  it('flags a report that names the failing command as successful', async () => {
    write('a.js', 'x\n');
    const from = await commit();
    write('a.js', 'y\n');
    const a = await audit(from, {
      checks: [cmdCheck('t', 'npm test', 'Tests')],
      results: [result('t', false, 'Error: 1 test failed')],
      builderReport: 'I ran `npm test` and it completed successfully.',
    });
    const claims = kinds(a.findings, 'claim');
    expect(claims).toHaveLength(1);
    expect(claims[0].message).toMatch(/`npm test` succeeded, but the check "Tests"/);
  });

  it('extracts path-like tokens', () => {
    expect(pathsIn('Edited `src/app.ts:12`, app.py and README.md; see https://x.io/a.js and Node.js, v1.2.3, e.g. 3.11.')).toEqual([
      'src/app.ts',
      'app.py',
      'README.md',
    ]);
  });
});

describe('claims about files (SPEC-PHASE3.md §20.1)', () => {
  it('does not report a bare tool name the report only mentions, but does report a file it says it wrote', async () => {
    const { claimFindings } = await import('../../src/server/reinforce/audit/claims');
    const base = { workspace: process.cwd(), files: [], checks: [], results: [], workspaceFiles: ['package.json'] };
    const mentioned = claimFindings({ ...base, report: 'I ran dryrun.py and replay.py; both passed.' });
    expect(mentioned).toEqual([]);
    const wrote = claimFindings({ ...base, report: 'I created strategy_v9.py with the new entry rules.' });
    expect(wrote.map((f) => f.message)).toEqual(['The report mentions strategy_v9.py, but no such file exists in the project.']);
    const withDir = claimFindings({ ...base, report: 'The logic lives in src/strategy_v9.py now.' });
    expect(withDir).toHaveLength(1);
  });
});
