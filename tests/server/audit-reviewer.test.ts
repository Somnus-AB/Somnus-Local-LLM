import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { AuditFinding, IterationAudit } from '../../src/shared/reinforce';
import type { OllamaChatRequest, OllamaClient } from '../../src/server/ollama/types';
import { Git } from '../../src/server/reinforce/git';
import {
  AUDIT_PENALTY,
  auditPenalty,
  auditWork,
  changesText,
  deriveRequirements,
  formatAuditForPrompt,
  locateQuote,
  requirementsBasis,
  type AuditExec,
  type AuditInput,
} from '../../src/server/reinforce/audit';

/** §20 builder audit: the reviewer model pass (grounding), requirements, penalty and the prompt section. */

let tmp: string;
let ws: string;
let git: Git;

const okExec: AuditExec = async () => ({ code: 0, stdout: '', stderr: '', timedOut: false });

function fakeOllama(replies: unknown[], requests: OllamaChatRequest[] = []): OllamaClient {
  let i = 0;
  return {
    baseUrl: 'http://fake',
    chat: async (req: OllamaChatRequest) => {
      requests.push(req);
      const reply = replies[Math.min(i++, replies.length - 1)];
      if (reply instanceof Error) throw reply;
      return {
        content: typeof reply === 'string' ? reply : JSON.stringify(reply),
        thinking: '',
        toolCalls: [],
        doneReason: 'stop',
        promptEvalCount: 1,
        evalCount: 1,
        evalDurationNs: 1,
      };
    },
  } as unknown as OllamaClient;
}

beforeEach(async () => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-audit-reviewer-'));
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

async function commit(): Promise<string> {
  return (await git.commitAll(ws, 'baseline', { allowEmpty: true })).sha;
}

const REQUIREMENTS = [
  { id: 'r1', text: 'Adding two numbers returns their sum' },
  { id: 'r2', text: 'Dividing by zero shows an error message' },
  { id: 'r3', text: 'The CLI prints the result' },
];

const CALC = [
  'def add(a, b):',
  '    return a + b',
  '',
  'def div(a, b):',
  '    return a / b',
  '',
  'def average(xs):',
  '    return sum(xs) / 3',
  '',
].join('\n');

function input(from: string | null, over: Partial<AuditInput> = {}): AuditInput {
  return {
    workspace: ws,
    git,
    fromCommit: from,
    builderReport: 'I implemented add, div and average in calc.py.',
    goal: 'Build a calculator module with add, div and average.',
    successCriteria: 'Division by zero is handled.',
    requirements: REQUIREMENTS,
    checks: [],
    results: [],
    reviewer: null,
    exec: okExec,
    now: () => 99,
    ...over,
  };
}

describe('audit: reviewer pass', () => {
  it('keeps grounded findings (fixing file and line), drops ungrounded ones and maps the requirements', async () => {
    write('README.md', '# calc\n');
    const from = await commit();
    write('calc.py', CALC);
    write('tests/test_calc.py', 'from calc import add\n\ndef test_add():\n    assert add(1, 2) == 3\n');
    const requests: OllamaChatRequest[] = [];
    const ollama = fakeOllama(
      [
        {
          verdict: 'issues',
          summary: 'average divides by a constant and div by zero is unhandled.',
          findings: [
            // right quote, wrong line → line corrected
            { severity: 'high', file: 'calc.py', line: 2, quote: 'return sum(xs) / 3', problem: 'average always divides by 3 instead of len(xs).' },
            // wrong file cited → found in calc.py
            { severity: 'medium', file: 'main.py', line: 40, quote: '  4| def div(a, b):\n  5|     return a / b', problem: 'div crashes on b == 0.' },
            // invented code → dropped
            { severity: 'high', file: 'calc.py', line: 9, quote: 'raise ValueError("bad input")', problem: 'raises on valid input' },
            // too short to ground → dropped
            { severity: 'low', file: 'calc.py', line: 1, quote: 'a + b', problem: 'nothing' },
            // low → info
            { severity: 'low', file: 'tests/test_calc.py', quote: 'assert add(1, 2) == 3', problem: 'only one case is tested.' },
          ],
          requirements: [
            { id: 'r1', status: 'met', evidence: 'calc.py add returns a + b' },
            { id: 'R2', status: 'unmet', evidence: 'div has no zero check' },
            { id: 'r9', status: 'unmet', evidence: 'unknown id' },
          ],
        },
      ],
      requests,
    );
    const audit = await auditWork(input(from, { reviewer: { ollama, model: 'judge:7b', keepAlive: '5m', numCtx: 8192 } }));

    expect(requests).toHaveLength(1);
    const req = requests[0];
    expect(req.model).toBe('judge:7b');
    expect(req.format).toBeTypeOf('object');
    expect(req.options?.temperature).toBeLessThanOrEqual(0.2);
    const user = String(req.messages[1].content);
    expect(user).toContain('- r2: Dividing by zero shows an error message');
    expect(user).toContain('### calc.py (added)');
    expect(user).toContain('   8|     return sum(xs) / 3');
    expect(user.indexOf('### calc.py')).toBeLessThan(user.indexOf('### tests/test_calc.py'));
    expect(user).toContain('I implemented add, div and average in calc.py.');

    expect(audit.reviewer).toEqual({ model: 'judge:7b', verdict: 'issues', summary: 'average divides by a constant and div by zero is unhandled.', dropped: 2 });
    const review = audit.findings.filter((f) => f.kind === 'review');
    expect(review.map((f) => [f.file, f.line, f.severity, f.grounded])).toEqual([
      ['calc.py', 8, 'warn', true],
      ['calc.py', 4, 'warn', true],
      ['tests/test_calc.py', 4, 'info', true],
    ]);
    expect(review[0].message).toContain('average always divides by 3');
    expect(review[0].evidence).toBe('return sum(xs) / 3');
    expect(review[1].evidence).toBe('def div(a, b): return a / b');

    expect(audit.requirements).toEqual([
      { id: 'r1', text: REQUIREMENTS[0].text, status: 'met', evidence: 'calc.py add returns a + b' },
      { id: 'r2', text: REQUIREMENTS[1].text, status: 'unmet', evidence: 'div has no zero check' },
      { id: 'r3', text: REQUIREMENTS[2].text, status: 'unknown', evidence: null },
    ]);
    const req2 = audit.findings.filter((f) => f.kind === 'requirement');
    expect(req2).toHaveLength(1);
    expect(req2[0]).toMatchObject({ severity: 'warn', file: null });
    expect(req2[0].message).toContain('r2');
    // the model never produces block; 2 grounded review warns (5 each) + 1 requirement warn (4)
    expect(audit.findings.some((f) => f.severity === 'block')).toBe(false);
    expect(audit.penalty).toBe(2 * AUDIT_PENALTY.groundedReview + AUDIT_PENALTY.warn);
    expect(audit.blocking).toBe(false);
    expect(audit.files.sort()).toEqual(['calc.py', 'tests/test_calc.py']);
  });

  it('a partly met requirement is info', async () => {
    const from = await commit();
    write('calc.py', CALC);
    const ollama = fakeOllama([{ verdict: 'correct', summary: 'fine', findings: [], requirements: [{ id: 'r3', status: 'partial', evidence: 'prints only sums' }] }]);
    const audit = await auditWork(input(from, { reviewer: { ollama, model: 'judge' } }));
    expect(audit.findings).toEqual([
      expect.objectContaining({ kind: 'requirement', severity: 'info', message: expect.stringContaining('only partly met') }),
    ]);
    expect(audit.penalty).toBe(0);
  });

  it('still returns the deterministic audit when the reviewer gives no usable answer', async () => {
    const from = await commit();
    write('calc.py', `${CALC}\n# TODO: handle zero\n`);
    const ollama = fakeOllama(['I think the code looks fine overall!', 'Still not JSON, sorry.']);
    const audit = await auditWork(input(from, { reviewer: { ollama, model: 'judge' } }));
    expect(audit.reviewer).toMatchObject({ model: 'judge', verdict: null, dropped: 0 });
    expect(audit.reviewer!.summary).toMatch(/^The reviewer gave no usable answer \(/);
    expect(audit.findings.map((f) => f.kind)).toEqual(['stub']);
    expect(audit.requirements.every((r) => r.status === 'unknown')).toBe(true);
    expect(audit.penalty).toBe(AUDIT_PENALTY.warn);

    const failing = fakeOllama([new Error('connection refused')]);
    const b = await auditWork(input(from, { reviewer: { ollama: failing, model: 'judge' } }));
    expect(b.reviewer?.verdict).toBeNull();
    expect(b.reviewer?.summary).toContain('connection refused');
    expect(b.findings.map((f) => f.kind)).toEqual(['stub']);
  });

  it('rethrows an abort during the reviewer pass', async () => {
    const from = await commit();
    write('calc.py', CALC);
    const ctrl = new AbortController();
    const ollama = {
      baseUrl: 'http://fake',
      chat: async () => {
        ctrl.abort();
        throw new DOMException('Aborted', 'AbortError');
      },
    } as unknown as OllamaClient;
    await expect(auditWork(input(from, { reviewer: { ollama, model: 'judge' }, signal: ctrl.signal }))).rejects.toMatchObject({ name: 'AbortError' });
  });

  it('locates whitespace-normalized quotes (also "a … b") nearest to the hinted line', () => {
    const text = 'x = 1\nif x:\n    y = compute( x )\n\n\nz = 2\nif x:\n    y = compute( x )\n';
    expect(locateQuote(text, 'y = compute(  x )', null)).toBe(3);
    expect(locateQuote(text, 'y   =   compute( x )', 8)).toBe(8);
    expect(locateQuote(text, 'if x:\n y = compute( x )', 7)).toBe(7);
    expect(locateQuote(text, 'x = 1\nif x: … z = 2', null)).toBe(1);
    expect(locateQuote(text, '`y = compute( x )`', null)).toBe(3);
    expect(locateQuote(text, 'y = compute(x)', null)).toBeNull(); // not exactly the code
    expect(locateQuote(text, 'z = 2', null)).toBeNull(); // shorter than 8 characters
  });

  it('renders the changes source first within the budget, lockfiles never', () => {
    const files = [
      { path: 'README.md', status: 'modified' as const, before: '# a\n', after: '# a\nmore docs\n' },
      { path: 'tests/test_a.py', status: 'added' as const, before: null, after: 'def test_a():\n    assert f() == 1\n' },
      { path: 'package-lock.json', status: 'modified' as const, before: '{}', after: '{"a":1}' },
      { path: 'src/a.py', status: 'modified' as const, before: 'def f():\n    return 0\n', after: 'def f():\n    return 1\n' },
      { path: 'old.py', status: 'deleted' as const, before: 'x = 1\n', after: null },
    ];
    const text = changesText(files);
    expect(text.indexOf('### src/a.py (modified)')).toBe(0);
    expect(text).toContain('   2|     return 1');
    expect(text).not.toContain('return 0');
    expect(text.indexOf('### tests/test_a.py')).toBeLessThan(text.indexOf('### README.md'));
    expect(text).toContain('### old.py (deleted)');
    expect(text).not.toContain('package-lock');
    const big = changesText([{ path: 'big.py', status: 'added', before: null, after: Array.from({ length: 4000 }, (_, i) => `x${i} = ${i}`).join('\n') }], 2000);
    expect(big.length).toBeLessThan(2100);
    expect(big).toMatch(/more added lines not shown/);
  });
});

describe('audit: penalty, live mode and the prompt section', () => {
  const f = (severity: AuditFinding['severity'], kind: AuditFinding['kind'] = 'stub'): AuditFinding => ({
    kind,
    severity,
    file: 'a.py',
    line: 1,
    message: `${kind} ${severity}`,
    evidence: null,
    grounded: true,
  });

  it('computes the penalty and the blocking flag', () => {
    expect(auditPenalty([])).toEqual({ penalty: 0, blocking: false });
    expect(auditPenalty([f('block', 'syntax'), f('warn'), f('warn', 'review'), f('info'), f('info', 'review')])).toEqual({ penalty: 24, blocking: true });
    expect(auditPenalty([f('block'), f('block'), f('block')])).toEqual({ penalty: 40, blocking: true });
  });

  it('live mode reports block-level findings as warn, with no penalty and no blocking', async () => {
    write('app.js', 'const a = 1;\n');
    const from = await commit();
    write('app.js', 'const a = (1;\n');
    const goal = await auditWork(input(from, { exec: undefined, requirements: [], builderReport: '' }));
    expect(goal.findings[0]).toMatchObject({ kind: 'syntax', severity: 'block' });
    expect(goal).toMatchObject({ penalty: 15, blocking: true });
    const live = await auditWork(input(from, { exec: undefined, requirements: [], builderReport: '', mode: 'live' }));
    expect(live.findings[0]).toMatchObject({ kind: 'syntax', severity: 'warn' });
    expect(live).toMatchObject({ penalty: 0, blocking: false, scoreBefore: null, at: 99 });
  });

  it('formats the audit for the next prompt: MUST fix first, then warn, then requirements', () => {
    const audit: IterationAudit = {
      at: 1,
      files: ['a.py'],
      findings: [
        { kind: 'stub', severity: 'warn', file: 'a.py', line: 7, message: 'Placeholder code was added.', evidence: 'raise NotImplementedError', grounded: true },
        { kind: 'syntax', severity: 'block', file: 'b.py', line: 3, message: 'b.py does not parse.', evidence: 'def f(', grounded: true },
        { kind: 'requirement', severity: 'warn', file: null, line: null, message: 'Requirement r2 is not met.', evidence: null, grounded: false },
        { kind: 'review', severity: 'info', file: 'a.py', line: 2, message: 'Reviewer (low): minor.', evidence: null, grounded: true },
      ],
      penalty: 23,
      blocking: true,
      requirements: [
        { id: 'r1', text: 'Adds numbers', status: 'met', evidence: 'a.py' },
        { id: 'r2', text: 'Handles zero', status: 'unmet', evidence: 'no check in div' },
      ],
      reviewer: null,
      scoreBefore: 80,
    };
    const text = formatAuditForPrompt(audit, 'Audit of iteration #3');
    expect(text.startsWith('# Audit of iteration #3\n')).toBe(true);
    const must = text.indexOf('MUST fix');
    const syntax = text.indexOf('b.py:3 — b.py does not parse.');
    const stub = text.indexOf('a.py:7 — Placeholder code was added.');
    const req = text.indexOf('r2 (not met): Handles zero — no check in div');
    const info = text.indexOf('a.py:2 — Reviewer (low): minor.');
    expect(must).toBeGreaterThan(0);
    expect(must).toBeLessThan(syntax);
    expect(syntax).toBeLessThan(stub);
    expect(stub).toBeLessThan(req);
    expect(req).toBeLessThan(info);
    expect(text).toContain('`raise NotImplementedError`');
    expect(text).not.toContain('Requirement r2 is not met.'); // shown once, in the requirements list
    expect(text).not.toContain('r1');

    const short = formatAuditForPrompt(audit, 'Audit', 120);
    expect(short.length).toBeLessThanOrEqual(120);
    expect(formatAuditForPrompt(null, 'x')).toBe('');
    expect(formatAuditForPrompt({ ...audit, findings: [], requirements: [{ id: 'r1', text: 'x', status: 'met', evidence: null }] }, 'x')).toBe('');
    const reqOnly = formatAuditForPrompt({ ...audit, findings: [], blocking: false }, 'Audit');
    expect(reqOnly).toContain('r2 (not met)');
    expect(reqOnly).not.toContain('MUST');
  });
});

describe('audit: requirements', () => {
  it('derives 3–10 short, distinct requirements with the model', async () => {
    const requests: OllamaChatRequest[] = [];
    const long = `The calculator ${'really '.repeat(40)}works.`;
    const ollama = fakeOllama(
      [
        {
          requirements: [
            '- Adding two numbers returns their sum',
            'adding two numbers returns their sum.',
            'Dividing by zero shows an error message',
            long,
            'The CLI prints the result',
          ],
        },
      ],
      requests,
    );
    const r = await deriveRequirements({ goal: 'Build a calculator CLI.', successCriteria: 'Handles division by zero.', ollama, model: 'judge', now: () => 5 });
    expect(r.model).toBe('judge');
    expect(r.at).toBe(5);
    expect(r.basis).toBe(requirementsBasis('Build a calculator CLI.', 'Handles division by zero.'));
    expect(r.items.map((i) => i.id)).toEqual(['r1', 'r2', 'r3', 'r4']);
    expect(r.items[0].text).toBe('Adding two numbers returns their sum');
    expect(r.items[2].text.length).toBeLessThanOrEqual(200);
    expect(r.items[2].text.endsWith('…')).toBe(true);
    expect(String(requests[0].messages[1].content)).toContain('Handles division by zero.');
  });

  it('falls back to the goal sentences without a model or with an unusable answer', async () => {
    const goal = 'Build a calculator.\n- It adds numbers\n- It divides numbers. It never crashes!';
    const none = await deriveRequirements({ goal, successCriteria: '', ollama: null, model: '', now: () => 1 });
    expect(none.model).toBeNull();
    expect(none.items).toEqual([
      { id: 'r1', text: 'Build a calculator.' },
      { id: 'r2', text: 'It adds numbers' },
      { id: 'r3', text: 'It divides numbers.' },
      { id: 'r4', text: 'It never crashes!' },
    ]);
    const tooFew = fakeOllama([{ requirements: ['Only one'] }]);
    const bad = await deriveRequirements({ goal, successCriteria: '', ollama: tooFew, model: 'judge' });
    expect(bad.model).toBeNull();
    expect(bad.items).toEqual(none.items);
  });

  it('rethrows an abort', async () => {
    const ctrl = new AbortController();
    ctrl.abort();
    await expect(
      deriveRequirements({ goal: 'x y z.', successCriteria: '', ollama: fakeOllama([{ requirements: [] }]), model: 'judge', signal: ctrl.signal }),
    ).rejects.toMatchObject({ name: 'AbortError' });
  });
});
