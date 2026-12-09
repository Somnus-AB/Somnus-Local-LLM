import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { ReinforceIteration, ReinforceRun } from '../../src/shared/protocol';
import type { AuditFinding, IterationAudit, ProjectRunPlan } from '../../src/shared/reinforce';
import { defaultSettings } from '../../src/server/config';
import { auditIssueLines, blockReason, describeFinding, unmetRequirements } from '../../src/server/reinforce/engine';
import {
  STORED_FINDINGS_MAX,
  sanitizeIterationAudit,
  sanitizeProjectRunPlan,
  sanitizeRunRequirements,
} from '../../src/server/reinforce/auditPersist';
import {
  BUILDING_AND_RUNNING,
  auditSections,
  blockedAttemptAfter,
  buildBuilderPrompt,
  buildPlanningPrompt,
  buildReflectionPrompt,
  formatRequirementsSection,
  requirementStatuses,
  runPlanSection,
} from '../../src/server/reinforce/prompts';
import { ReinforceStore, initialEngineState, normalizeStoredRun } from '../../src/server/reinforce/store';
import { normalizeReinforceConfig } from '../../src/server/reinforce/validate';

/** SPEC-PHASE3.md §20 wiring: prompts with requirements / audit / run plan, persistence of audits, engine helpers. */

let tmp: string;
let ws: string;

beforeEach(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-rf-audit-'));
  ws = path.join(tmp, 'project');
  fs.mkdirSync(ws);
});

afterEach(() => {
  fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 });
});

function finding(patch: Partial<AuditFinding> = {}): AuditFinding {
  return { kind: 'stub', severity: 'warn', file: 'src/app.py', line: 12, message: 'Placeholder code was added.', evidence: 'raise NotImplementedError', grounded: true, ...patch };
}

function audit(patch: Partial<IterationAudit> = {}): IterationAudit {
  return {
    at: 5,
    files: ['src/app.py', 'tests/test_app.py'],
    findings: [finding()],
    penalty: 4,
    blocking: false,
    requirements: [
      { id: 'r1', text: 'Shows the status of every service', status: 'met', evidence: 'src/app.py:render()' },
      { id: 'r2', text: 'Has a refresh button', status: 'unmet', evidence: null },
    ],
    reviewer: { model: 'judge:latest', verdict: 'issues', summary: 'The refresh button is missing.', dropped: 2 },
    scoreBefore: 84,
    ...patch,
  };
}

function iteration(index: number, patch: Partial<ReinforceIteration> = {}): ReinforceIteration {
  return {
    index,
    startedAt: 1,
    endedAt: 2,
    phase: 'done',
    plan: `Plan ${index}`,
    sessionId: null,
    builderReport: '',
    score: { total: 80, results: [{ checkId: 'j', label: 'Meets the goal', passed: null, score: 80, detail: '' }], judgeSummary: '', issues: [] },
    delta: null,
    kept: true,
    commit: `c${index}`,
    learnings: [],
    screenshots: [],
    error: null,
    ...patch,
  };
}

const RUN_PLAN: ProjectRunPlan = {
  kind: 'server',
  stack: ['python', 'flask'],
  install: 'pip install -r requirements.txt',
  build: null,
  test: 'python -m pytest',
  run: 'python app.py',
  url: 'http://127.0.0.1:5000',
  readyPattern: 'Running on',
  sources: ['requirements.txt', 'README.md'],
  summary: 'Python (Flask) · run python app.py → http://127.0.0.1:5000 · tests python -m pytest',
};

function makeRun(patch: Partial<ReinforceRun> = {}): ReinforceRun {
  const config = normalizeReinforceConfig(
    {
      goal: 'Build a status page',
      workspace: ws,
      builderModel: 'builder:latest',
      judgeModel: 'judge:latest',
      checks: [{ id: 'j', kind: 'judge', label: 'Meets the goal', rubric: 'Does what the goal says' }],
    },
    defaultSettings(),
  );
  return {
    id: 'a1b2c3d4e5f60718',
    title: 'Status page',
    createdAt: 1,
    updatedAt: 2,
    config,
    status: 'running',
    phase: 'planning',
    phaseDetail: null,
    branch: null,
    iterations: [iteration(0), iteration(1, { audit: audit() })],
    bestIteration: 1,
    bestScore: 80,
    learnings: [],
    stopReason: null,
    requirements: {
      basis: 'b1',
      items: [
        { id: 'r1', text: 'Shows the status of every service' },
        { id: 'r2', text: 'Has a refresh button' },
        { id: 'r3', text: 'Loads in under a second' },
      ],
      at: 3,
      model: 'judge:latest',
    },
    runPlan: RUN_PLAN,
    ...patch,
  };
}

const SETTINGS = { enableBrowserTools: false, enableVisionTools: false };

describe('§20 prompts', () => {
  it('matches requirement statuses by id and text, never a stale status of another goal', () => {
    const run = makeRun();
    expect(requirementStatuses(run, run.iterations[1].audit).map((r) => [r.id, r.status])).toEqual([
      ['r1', 'met'],
      ['r2', 'unmet'],
      ['r3', 'unknown'],
    ]);
    const regoaled = makeRun({ requirements: { basis: 'b2', items: [{ id: 'r1', text: 'Something else' }], at: 4, model: null } });
    expect(requirementStatuses(regoaled, regoaled.iterations[1].audit)[0].status).toBe('unknown');
    expect(requirementStatuses(makeRun({ requirements: null }), audit())).toEqual([]);
    expect(formatRequirementsSection([])).toBe('');
    expect(formatRequirementsSection(requirementStatuses(run, null))).toContain('- ? Has a refresh button');
  });

  it('the builder prompt has the requirements, the audit, how to run the project and the building rules', () => {
    const run = makeRun();
    const text = buildBuilderPrompt({ run, iteration: iteration(2, { phase: 'building', endedAt: null }), current: run.iterations[1], settings: SETTINGS, differentApproach: false });
    expect(text).toContain('# Requirements');
    expect(text).toContain('- ✓ Shows the status of every service (src/app.py:render())');
    expect(text).toContain('- ✗ Has a refresh button');
    expect(text).toContain('- ? Loads in under a second');
    expect(text).toContain('# Audit of iteration #1 — fix these first');
    expect(text).toContain('Placeholder code was added.');
    expect(text).toContain('# How to run this project\nPython (Flask) · run python app.py');
    expect(text).toContain('- Test: `python -m pytest`');
    expect(text).toContain('- URL: http://127.0.0.1:5000');
    expect(text).toContain(BUILDING_AND_RUNNING);
    expect(text).toMatch(/Never delete, skip or weaken tests or check scripts/);
    expect(text).toMatch(/RUN what you built yourself/);
    expect(text).toContain('how you verified it: the exact commands you ran and what they printed');
    // order: requirements before the plan, the rules right before the numbered instructions
    expect(text.indexOf('# Requirements')).toBeLessThan(text.indexOf('# Plan for this iteration'));
    expect(text.indexOf('# Building and running')).toBeLessThan(text.indexOf('# Instructions'));
  });

  it('a project without requirements, audit or run plan still gets the building rules', () => {
    const run = makeRun({ requirements: null, runPlan: null, iterations: [iteration(0)] });
    const text = buildBuilderPrompt({ run, iteration: iteration(1, { phase: 'building', endedAt: null }), current: run.iterations[0], settings: SETTINGS, differentApproach: false });
    expect(text).not.toContain('# Requirements');
    expect(text).not.toContain('# Audit of');
    expect(text).not.toContain('# How to run this project');
    expect(text).toContain('# Building and running');
    expect(text).toContain('If the project folder is new or empty');
    expect(runPlanSection(null)).toBe('');
    expect(runPlanSection({ ...RUN_PLAN, summary: '', install: null, test: null, run: null, url: null })).toBe('');
  });

  it('a reverted blocked attempt is shown to the next planner and builder', () => {
    const blocked = iteration(2, {
      kept: false,
      audit: audit({ findings: [finding({ kind: 'test_removed', severity: 'block', file: 'tests/test_app.py', line: null, message: 'The test file was deleted.' })], penalty: 15, blocking: true }),
    });
    const run = makeRun({ iterations: [iteration(0), iteration(1, { audit: audit() }), blocked, iteration(3, { phase: 'planning', endedAt: null })] });
    expect(blockedAttemptAfter(run, run.iterations[1])?.index).toBe(2);
    expect(blockedAttemptAfter(run, blocked)).toBeNull();
    const sections = auditSections(run, run.iterations[1], 3000);
    expect(sections).toContain('# Audit of iteration #1 — fix these first');
    expect(sections).toContain('# Iteration #2 was reverted because of these proven problems — do not repeat them');
    expect(sections).toContain('The test file was deleted.');

    const plan = buildPlanningPrompt({ run, iterationIndex: 3, current: run.iterations[1], lessons: [], differentApproach: false });
    expect(plan.user).toContain('Iteration #2 was reverted');
    expect(plan.user).toContain('- ✗ Has a refresh button');
    expect(plan.user).toContain('Not done yet: 1 — plan the work for them.');
    expect(plan.user).toContain('and every requirement met');
    expect(plan.system).toMatch(/Never plan to delete, skip or weaken tests/);
  });

  it('the reflection prompt explains a blocked iteration and shows its audit', () => {
    const blocked = iteration(2, {
      kept: false,
      audit: audit({ findings: [finding({ kind: 'check_weakened', severity: 'block', file: 'package.json', line: 7, message: 'The test script was replaced with "exit 0".' })], penalty: 15, blocking: true }),
    });
    const run = makeRun({ iterations: [iteration(0), iteration(1), blocked] });
    const prompt = buildReflectionPrompt({ run, iteration: blocked, bestBefore: 80, improved: false, reverted: true, lessons: [] });
    expect(prompt.user).toContain("The engine's audit proved problems in the work");
    expect(prompt.user).toContain('reverted to the best version');
    expect(prompt.user).toContain('# Audit of iteration #2 (−15 points, blocked)');
    expect(prompt.user).toContain('The test script was replaced with "exit 0".');
  });
});

describe('§20 engine helpers', () => {
  it('turns block / warn findings into score issues, block first, at most five', () => {
    const a = audit({
      findings: [
        finding({ severity: 'info', message: 'info only' }),
        finding({ severity: 'warn', message: 'w1' }),
        finding({ severity: 'block', kind: 'syntax', file: 'a.py', line: 3, message: 'b1' }),
        ...Array.from({ length: 6 }, (_, i) => finding({ severity: 'warn', file: null, line: null, message: `w${i + 2}` })),
      ],
    });
    const lines = auditIssueLines(a);
    expect(lines).toHaveLength(5);
    expect(lines[0]).toBe('Audit: a.py:3 — b1');
    expect(lines[1]).toBe('Audit: src/app.py:12 — w1');
    expect(lines.some((l) => l.includes('info only'))).toBe(false);
    expect(describeFinding(finding({ file: 'x.js', line: null, message: 'm' }))).toBe('x.js — m');
    expect(blockReason(a)).toBe('a.py:3 — b1');
    expect(blockReason(audit({ findings: [] }))).toBe('the audit found a proven problem');
  });

  it('counts unmet requirements only when a reviewer rated them', () => {
    expect(unmetRequirements(iteration(1, { audit: audit() }))).toEqual(['Has a refresh button']);
    expect(unmetRequirements(iteration(1, { audit: audit({ reviewer: null }) }))).toBeNull();
    expect(unmetRequirements(iteration(1))).toBeNull();
    expect(unmetRequirements(null)).toBeNull();
  });
});

describe('§20 persistence', () => {
  it('keeps iteration audits, requirements and the run plan across a restart', async () => {
    const dataDir = path.join(tmp, 'data');
    const first = new ReinforceStore(dataDir, { debounceMs: 5 });
    first.load();
    const run = makeRun({ status: 'paused', phase: 'paused' });
    first.put({ run, engine: initialEngineState() });
    await first.flush(run.id);
    await first.close();

    const second = new ReinforceStore(dataDir, { debounceMs: 5 });
    second.load();
    const loaded = second.get(run.id)!.run;
    expect(loaded.iterations[1].audit).toEqual(audit());
    expect(loaded.iterations[0].audit).toBeUndefined();
    expect(loaded.requirements).toEqual(run.requirements);
    expect(loaded.runPlan).toEqual(RUN_PLAN);
    await second.close();
  });

  it('sanitizes stored audits: invalid findings dropped, at most 40 (block first), numbers and shapes checked', () => {
    const many = [
      ...Array.from({ length: 45 }, (_, i) => ({ ...finding({ message: `warn ${i}` }) })),
      { ...finding({ severity: 'block', message: 'the block one' }) },
      { kind: 'nonsense', severity: 'warn', message: 'x' },
      { kind: 'stub', severity: 'fatal', message: 'x' },
      { kind: 'stub', severity: 'warn', message: '' },
      'not an object',
    ];
    const clean = sanitizeIterationAudit({
      at: 'yesterday',
      files: ['a.py', 7, ''],
      findings: many,
      penalty: 'lots',
      blocking: 'yes',
      requirements: [{ id: 'r1', text: 'Works', status: 'met', evidence: 'a.py' }, { id: 'r2', text: 'Fast', status: 'great' }, { id: '', text: 'no id' }],
      reviewer: { model: 'm', verdict: 'amazing', summary: 3, dropped: -2 },
      scoreBefore: Number.NaN,
    })!;
    expect(clean.findings).toHaveLength(STORED_FINDINGS_MAX);
    expect(clean.findings.some((f) => f.message === 'the block one')).toBe(true);
    expect(clean.findings.at(-1)?.message).toBe('the block one'); // original order kept
    expect(clean).toMatchObject({ at: 0, files: ['a.py'], penalty: 0, blocking: false, scoreBefore: null });
    expect(clean.requirements).toEqual([
      { id: 'r1', text: 'Works', status: 'met', evidence: 'a.py' },
      { id: 'r2', text: 'Fast', status: 'unknown', evidence: null },
    ]);
    expect(clean.reviewer).toEqual({ model: 'm', verdict: null, summary: '', dropped: 0 });
    expect(sanitizeIterationAudit(null)).toBeNull();
    expect(sanitizeIterationAudit([1])).toBeNull();
    expect(sanitizeIterationAudit({ penalty: 99_999 })?.penalty).toBe(100);
    const line = sanitizeIterationAudit({ findings: [{ ...finding(), line: 0 }, { ...finding(), line: 4.7 }] })!;
    expect(line.findings.map((f) => f.line)).toEqual([null, 4]);
  });

  it('sanitizes stored requirements and run plans', () => {
    expect(sanitizeRunRequirements({ items: [{ id: 'r1', text: 'x' }] })).toBeNull(); // no basis
    expect(sanitizeRunRequirements({ basis: 'b', items: [{ id: 'r1', text: 'x' }, { id: 'r2' }, null], at: 'x', model: 5 })).toEqual({
      basis: 'b',
      items: [{ id: 'r1', text: 'x' }],
      at: 0,
      model: null,
    });
    expect(sanitizeProjectRunPlan('npm start')).toBeNull();
    expect(sanitizeProjectRunPlan({ kind: 'rocket', stack: ['node', 3], run: 'npm start', summary: 'Node' })).toEqual({
      kind: 'unknown',
      stack: ['node'],
      install: null,
      build: null,
      test: null,
      run: 'npm start',
      url: null,
      readyPattern: null,
      sources: [],
      summary: 'Node',
    });
  });

  it('a stored run with broken §20 parts still loads', () => {
    const run = makeRun();
    const raw = JSON.parse(JSON.stringify({ version: 1, run, engine: initialEngineState() }));
    raw.run.requirements = 'nope';
    raw.run.runPlan = 42;
    raw.run.iterations[1].audit = 'broken';
    const entry = normalizeStoredRun(raw, run.id, 0);
    expect(entry.run.requirements).toBeUndefined();
    expect(entry.run.runPlan).toBeUndefined();
    expect(entry.run.iterations[1].audit).toBeUndefined();
    expect(entry.run.iterations).toHaveLength(2);
  });
});

describe('the operator sees the audit (SPEC-PHASE3.md §20)', () => {
  it('lists the latest audit and the open requirements in the run brief', async () => {
    const { buildRunBrief } = await import('../../src/server/reinforce/operator');
    const run = makeRun({ iterations: [iteration(0), iteration(1, { audit: audit() }), iteration(2)] });
    const brief = buildRunBrief(run, { states: [] });
    expect(brief).toContain('- Audit of #1: −4 points · reviewer: issues');
    expect(brief).toContain('  - [warn] src/app.py:12 — Placeholder code was added.');
    expect(brief).toContain('- Requirements: 1 of 2 met · open: Has a refresh button (unmet)');

    const blocked = makeRun({ iterations: [iteration(1, { audit: audit({ blocking: true, findings: [finding({ kind: 'test_removed', severity: 'block', message: 'tests/test_app.py was deleted.' })] }) })] });
    expect(buildRunBrief(blocked, { states: [] })).toContain('- Audit of #1: BLOCKED (proven problems — reverted / not the best)');

    const fresh = makeRun({ iterations: [], requirements: { basis: 'x', items: [{ id: 'r1', text: 'Shows the status' }], at: 1, model: null } });
    expect(buildRunBrief(fresh, { states: [] })).toContain('- Requirements (not rated yet): Shows the status');
  });
});
