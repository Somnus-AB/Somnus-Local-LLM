import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import {
  DecisionError,
  PolicyRunner,
  RewarderProcess,
  activeHarnessPids,
  killAllHarnessProcesses,
  runDryrun,
  runHarnessTool,
  runReplay,
  runRewardTest,
} from '../../src/server/reinforce/live/harness';
import { LiveHarnessError, resolveInterpreter, type LiveRuntime } from '../../src/server/reinforce/live/paths';
import { delayedRewardSource, explainedPolicySource } from './live-explained-fixtures';
import { policyFileName, rewardFileName, rewardTestSource, writeFile, writeToyHarnessFiles, sineObservations, type ToyFiles } from './live-fixtures';

/**
 * LIVE harness (SPEC-PHASE3.md §9.1) with the real Python and Node hosts on a toy environment: a noisy sine wave where
 * the policy predicts whether the next value goes up or down; + for a correct prediction, − for a wrong one.
 */

let root: string;
/** Interpreters on this machine (Python >= 3.10 is optional; its suite is skipped without it). */
const available: Record<LiveRuntime, boolean> = {
  python: await resolveInterpreter('python', os.tmpdir()).then(() => true, () => false),
  node: await resolveInterpreter('node', os.tmpdir()).then(() => true, () => false),
};

beforeAll(() => {
  root = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-live-harness-'));
});

afterAll(async () => {
  await killAllHarnessProcesses();
  fs.rmSync(root, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
});

const RULES = [
  { id: 'correct', sign: '+' as const, weight: 1 },
  { id: 'wrong', sign: '-' as const, weight: 1 },
];

describe.for(['python', 'node'] as const)('live harness (%s)', (runtime) => {
  let files: ToyFiles;

  beforeAll(() => {
    if (!available[runtime]) return;
    files = writeToyHarnessFiles(path.join(root, runtime), runtime);
    const rows = sineObservations(200, 7).map((observation, i) => JSON.stringify({ seq: i + 1, at: 1000 + i, observation }));
    fs.writeFileSync(files.observations, `${rows.join('\n')}\n`);
    fs.writeFileSync(files.samples, `${sineObservations(20, 3).map((o) => JSON.stringify(o)).join('\n')}\n`);
  });

  function runner(version: 1 | 2, opts: { timeoutMs?: number; actionMode?: 'shadow' | 'live' } = {}): PolicyRunner {
    return new PolicyRunner({
      runtime,
      workspace: files.dir,
      version,
      policyDir: files.policyDir(version),
      stateDir: path.join(files.dir, 'state', `v${version}-${Math.random().toString(16).slice(2, 8)}`),
      actionMode: opts.actionMode ?? 'shadow',
      decisionTimeoutMs: opts.timeoutMs ?? 10_000,
    });
  }

  it.skipIf(!available[runtime])('hosts a policy: act, policy errors, learn and save on shutdown (action mode passed through)', async () => {
    const r = runner(1, { actionMode: 'live' });
    try {
      await r.start();
      expect(r.canLearn).toBe(true);
      expect(await r.act(1, { t: 1, value: 0.2 })).toMatchObject({ action: { direction: 'up' } });
      const failure = await r.act(2, { t: 2, boom: true }).then(
        () => null,
        (err: unknown) => err,
      );
      expect(failure).toBeInstanceOf(DecisionError);
      expect((failure as DecisionError).timedOut).toBe(false);
      expect((failure as DecisionError).message).toMatch(/boom/);
      r.learn(1, { t: 1, value: 0.2 }, { direction: 'up' }, 1);
      expect(await r.act(3, { t: 3, value: 0.3 })).toMatchObject({ action: { direction: 'up' } });
      expect(r.restarts).toBe(0);
    } finally {
      await r.stop({ save: true, timeoutMs: 5000 });
    }
    const stateDirs = fs.readdirSync(path.join(files.dir, 'state')).map((d) => path.join(files.dir, 'state', d));
    const saved = stateDirs
      .map((d) => path.join(d, 'state.json'))
      .filter((f) => fs.existsSync(f))
      .map((f) => JSON.parse(fs.readFileSync(f, 'utf8')) as { acted: number; learned: number; mode: string });
    expect(saved).toContainEqual({ acted: 2, learned: 1, mode: 'live' });
    expect(r.alive).toBe(false);
  });

  it.skipIf(!available[runtime])('restarts the runner after a decision timeout and keeps deciding', async () => {
    const r = runner(1, { timeoutMs: 1200 });
    try {
      await r.start();
      const firstPid = r.pid;
      expect(firstPid).toBeGreaterThan(0);
      const started = Date.now();
      const failure = await r.act(1, { t: 1, hang: true }).then(
        () => null,
        (err: unknown) => err,
      );
      expect(failure).toBeInstanceOf(DecisionError);
      expect((failure as DecisionError).timedOut).toBe(true);
      expect((failure as DecisionError).message).toMatch(/timed out.*restarted/);
      expect(Date.now() - started).toBeLessThan(8000);
      expect(r.restarts).toBe(1);
      expect(await r.act(2, { t: 2, value: 0.5 })).toMatchObject({ action: { direction: 'up' } });
      expect(r.pid).not.toBe(firstPid);
    } finally {
      await r.stop({ save: false });
    }
  });

  it.skipIf(!available[runtime])('refuses to start a policy that does not load', async () => {
    const broken = path.join(files.dir, 'policies', 'broken');
    fs.mkdirSync(broken, { recursive: true });
    fs.writeFileSync(
      path.join(broken, runtime === 'python' ? 'policy.py' : 'policy.mjs'),
      runtime === 'python' ? 'raise RuntimeError("cannot load me")\n' : 'throw new Error("cannot load me");\n',
    );
    const r = new PolicyRunner({
      runtime,
      workspace: files.dir,
      version: 9,
      policyDir: broken,
      stateDir: path.join(files.dir, 'state', 'broken'),
      actionMode: 'shadow',
      decisionTimeoutMs: 5000,
    });
    await expect(r.start()).rejects.toThrow(/cannot load me/);
    await r.stop();
  });

  it.skipIf(!available[runtime])('scores delayed rewards with signs and weights applied by the harness', async () => {
    const rewarder = new RewarderProcess({ runtime, workspace: files.dir, rewardFile: files.reward });
    try {
      await rewarder.start();
      // delay 2: the outcome of step t is the last observation of the history
      const history = [
        { seq: 10, observation: { t: 10, value: 0.1 }, action: { direction: 'up' } },
        { seq: 11, observation: { t: 11, value: 0.05 }, action: { direction: 'down' } },
        { seq: 12, observation: { t: 12, value: 0.4 }, action: { direction: 'down' } },
      ];
      const good = await rewarder.score({ history, t: 0, rules: RULES, missing: 'zero' });
      expect(good.total).toBe(1);
      expect(good.breakdown).toEqual({ correct: 1, wrong: 0 });
      const weighted = await rewarder.score({
        history,
        t: 1,
        rules: [
          { id: 'correct', sign: '+', weight: 2 },
          { id: 'wrong', sign: '-', weight: 0.5 },
          { id: 'bonus', sign: '+', weight: 3 },
        ],
        missing: 'null',
      });
      expect(weighted.total).toBe(-0.5);
      expect(weighted.breakdown).toEqual({ correct: 0, wrong: -0.5, bonus: null });
      expect(weighted.missing).toEqual(['bonus']);
      await expect(
        rewarder.score({ history: [{ seq: 1, observation: {}, action: null }, { seq: 2, observation: {}, action: null }], t: 0, rules: RULES, missing: 'zero' }),
      ).rejects.toThrow(LiveHarnessError);
      // the reward host survives a failing reward call
      expect((await rewarder.score({ history, t: 0, rules: RULES, missing: 'zero' })).total).toBe(1);
      expect(rewarder.restarts).toBe(0);
    } finally {
      await rewarder.stop();
    }
  });

  it.skipIf(!available[runtime])('replays policies walk-forward on recorded data: momentum beats always-up', async () => {
    const common = {
      runtime,
      workspace: files.dir,
      rewardFile: files.reward,
      dataFile: files.observations,
      from: 41,
      to: 200,
      delay: 1,
      rulesFile: files.rules,
      missing: 'zero' as const,
      timeoutMs: 60_000,
    };
    const stepsOut = path.join(files.dir, 'evals', 'v2.jsonl');
    const [baseline, momentum] = await Promise.all([
      runReplay({ ...common, policyDir: files.policyDir(1) }),
      runReplay({ ...common, policyDir: files.policyDir(2), stepsOut }),
    ]);
    expect(baseline.decisions).toBe(160);
    expect(baseline.steps).toBe(159);
    expect(baseline.errors).toBe(0);
    expect(momentum.steps).toBe(159);
    expect(momentum.meanReward).not.toBeNull();
    expect(baseline.meanReward).not.toBeNull();
    expect(momentum.meanReward!).toBeGreaterThan(0.4);
    expect(Math.abs(baseline.meanReward!)).toBeLessThan(0.35);
    expect(momentum.positiveRate!).toBeGreaterThan(0.7);
    const lines = fs.readFileSync(stepsOut, 'utf8').trim().split('\n');
    expect(lines).toHaveLength(159);
    expect(JSON.parse(lines[0])).toMatchObject({ seq: 41, breakdown: { correct: expect.any(Number), wrong: expect.any(Number) } });
    await expect(runReplay({ ...common, policyDir: path.join(files.dir, 'policies', 'missing') })).rejects.toThrow(/Replay failed/);
  });

  it.skipIf(!available[runtime])('runs the reward tests and reports rules no test covers', async () => {
    const ok = await runRewardTest({
      runtime,
      workspace: files.dir,
      rewardFile: files.reward,
      testsFile: files.rewardTest,
      rulesFile: files.rules,
      allowNull: false,
      timeoutMs: 60_000,
    });
    expect(ok).toMatchObject({ ok: true, tests: 2, passed: 2, failed: [], uncoveredRules: [], error: null });
    const partial = await runRewardTest({
      runtime,
      workspace: files.dir,
      rewardFile: files.reward,
      testsFile: files.partialRewardTest,
      rulesFile: files.rules,
      allowNull: false,
      timeoutMs: 60_000,
    });
    expect(partial.ok).toBe(false);
    expect(partial.uncoveredRules).toEqual(['wrong']);
    expect(partial.failed).toEqual([{ name: expect.stringMatching(/fails/i), error: expect.stringMatching(/expected a miss/) }]);
  });

  it.skipIf(!available[runtime])('dry-runs sample observations through policy and reward', async () => {
    const dry = await runDryrun({
      runtime,
      workspace: files.dir,
      policyDir: files.policyDir(2),
      rewardFile: files.reward,
      rulesFile: files.rules,
      delay: 1,
      dataFile: path.join(files.dir, 'no-observations-yet.jsonl'),
      samplesFile: files.samples,
      missing: 'zero',
      timeoutMs: 60_000,
    });
    expect(dry).toMatchObject({ ok: true, source: 'samples', observations: 20, steps: 19, errors: [], rewardErrors: [], missingRules: [] });
    expect(dry.meanReward).not.toBeNull();
    const broken = await runDryrun({
      runtime,
      workspace: files.dir,
      policyDir: files.policyDir(1),
      rewardFile: files.reward,
      rulesFile: files.rules,
      delay: 1,
      dataFile: path.join(files.dir, 'no-observations-yet.jsonl'),
      samplesFile: path.join(files.dir, 'no-samples.jsonl'),
      missing: 'zero',
      timeoutMs: 60_000,
    });
    expect(broken.ok).toBe(false);
    expect(broken.error).toMatch(/No observations/);
  });

  // ───────── decision visibility (§12.1) and rewarder-declared delays (§13.1.6) ─────────

  it.skipIf(!available[runtime])('passes reasoning, signals and traded through the runner; policies without them stay plain', async () => {
    const explained = path.join(files.dir, 'policies', 'v3');
    writeFile(path.join(explained, policyFileName(runtime)), explainedPolicySource(runtime));
    const r = new PolicyRunner({
      runtime,
      workspace: files.dir,
      version: 3,
      policyDir: explained,
      stateDir: path.join(files.dir, 'state', 'v3-explained'),
      actionMode: 'shadow',
      decisionTimeoutMs: 10_000,
    });
    try {
      await r.start();
      const first = await r.act(1, { t: 1, value: 0.2 });
      expect(first).toMatchObject({ action: { direction: 'down' }, traded: false });
      expect(first.reasoning).toMatch(/^Rise 0\.000 below the 0\.05 threshold — holding$/);
      expect(first.signals).toEqual({ rise: 0, streak: 0, min_rise: 0.05, regime: 'down' });
      const second = await r.act(2, { t: 2, value: 0.5 });
      expect(second).toMatchObject({ action: { direction: 'up' }, reasoning: 'Rise 0.300 clears the 0.05 threshold — buying up', traded: true });
      expect(second.signals).toEqual({ rise: 0.3, streak: 1, min_rise: 0.05, regime: 'up' });
      // the action itself is passed on unchanged (learn() and the reward function see what act() returned)
      expect((second.action as Record<string, unknown>).traded).toBe(true);
      expect((second.action as Record<string, unknown>).reasoning).toBe(second.reasoning);
    } finally {
      await r.stop({ save: false });
    }
    const plain = runner(1);
    try {
      await plain.start();
      expect(await plain.act(1, { t: 1, value: 0.2 })).toEqual({ action: { direction: 'up' }, ms: expect.any(Number), reasoning: null, signals: null, traded: false });
    } finally {
      await plain.stop({ save: false });
    }
  });

  it.skipIf(!available[runtime])('reports the reward delay a reward module declares (ready message, reward tests, replay and dry run defaults)', async () => {
    const delayed = path.join(files.dir, 'delayed', rewardFileName(runtime));
    writeFile(delayed, delayedRewardSource(runtime, 7));
    const delayedTests = path.join(files.dir, 'delayed', `reward_test.${runtime === 'python' ? 'py' : 'mjs'}`);
    writeFile(delayedTests, rewardTestSource(runtime, 'full'));
    const rewarder = new RewarderProcess({ runtime, workspace: files.dir, rewardFile: delayed });
    try {
      await rewarder.start();
      expect(rewarder.declaredDelay).toBe(7);
      const history = Array.from({ length: 8 }, (_, i) => ({ seq: 10 + i, observation: { t: 10 + i, value: i / 10 }, action: { direction: 'up' } }));
      expect((await rewarder.score({ history, t: 0, rules: RULES, missing: 'zero' })).total).toBe(1);
    } finally {
      await rewarder.stop();
    }
    const plain = new RewarderProcess({ runtime, workspace: files.dir, rewardFile: files.reward });
    try {
      await plain.start();
      expect(plain.declaredDelay).toBeNull();
    } finally {
      await plain.stop();
    }
    const judge = new RewarderProcess({ runtime, workspace: files.dir, rewardFile: null });
    try {
      await judge.start();
      expect(judge.declaredDelay).toBeNull();
    } finally {
      await judge.stop();
    }
    // out-of-range declarations are clamped
    const huge = path.join(files.dir, 'huge', rewardFileName(runtime));
    writeFile(huge, delayedRewardSource(runtime, 99_999));
    const clamped = new RewarderProcess({ runtime, workspace: files.dir, rewardFile: huge });
    try {
      await clamped.start();
      expect(clamped.declaredDelay).toBe(5000);
    } finally {
      await clamped.stop();
    }

    const tests = await runRewardTest({ runtime, workspace: files.dir, rewardFile: delayed, testsFile: delayedTests, rulesFile: files.rules, allowNull: false, timeoutMs: 60_000 });
    expect(tests).toMatchObject({ ok: true, tests: 2, declaredDelay: 7 });
    const plainTests = await runRewardTest({ runtime, workspace: files.dir, rewardFile: files.reward, testsFile: files.rewardTest, rulesFile: files.rules, allowNull: false, timeoutMs: 60_000 });
    expect(plainTests.declaredDelay).toBeNull();

    // without --delay the tools use the declared delay (the engine always passes one explicitly)
    const replay = await runHarnessTool({
      runtime,
      workspace: files.dir,
      tool: 'replay',
      args: ['--policy', files.policyDir(2), '--reward', delayed, '--data', files.observations, '--from', '1', '--to', '40', '--rules', files.rules],
      timeoutMs: 60_000,
    });
    expect(replay.result).toMatchObject({ decisions: 40, steps: 33, delay: 7 });
    const dry = await runHarnessTool({
      runtime,
      workspace: files.dir,
      tool: 'dryrun',
      args: ['--policy', files.policyDir(2), '--reward', delayed, '--rules', files.rules, '--samples', files.samples],
      timeoutMs: 60_000,
    });
    expect(dry.result).toMatchObject({ ok: true, observations: 20, steps: 13, delay: 7 });
    const explicit = await runReplay({ runtime, workspace: files.dir, policyDir: files.policyDir(2), rewardFile: delayed, dataFile: files.observations, from: 1, to: 40, delay: 2, rulesFile: files.rules, missing: 'zero', timeoutMs: 60_000 });
    expect(explicit).toMatchObject({ decisions: 40, steps: 38, delay: 2 });
  });

  it.skipIf(!available[runtime])('replay and dry run count trades and explained decisions and keep the explanation on step lines', async () => {
    const explained = path.join(files.dir, 'policies', 'v3');
    writeFile(path.join(explained, policyFileName(runtime)), explainedPolicySource(runtime));
    const stepsOut = path.join(files.dir, 'evals', 'v3.jsonl');
    const replay = await runReplay({
      runtime,
      workspace: files.dir,
      policyDir: explained,
      rewardFile: files.reward,
      dataFile: files.observations,
      from: 1,
      to: 60,
      delay: 1,
      rulesFile: files.rules,
      missing: 'zero',
      stepsOut,
      timeoutMs: 60_000,
    });
    expect(replay.decisions).toBe(60);
    expect(replay.explained).toBe(60);
    expect(replay.trades).toBeGreaterThan(5);
    expect(replay.trades).toBeLessThan(60);
    expect(replay.delay).toBe(1);
    const lines = fs.readFileSync(stepsOut, 'utf8').trim().split('\n').map((l) => JSON.parse(l) as Record<string, unknown>);
    expect(lines).toHaveLength(59);
    expect(lines[0]).toMatchObject({ seq: 1, traded: false, reasoning: expect.stringMatching(/holding$/), signals: { rise: 0, streak: 0, min_rise: 0.05, regime: 'down' } });
    expect(lines.some((l) => l.traded === true && /buying up$/.test(String(l.reasoning)))).toBe(true);
    const dry = await runDryrun({
      runtime,
      workspace: files.dir,
      policyDir: explained,
      rewardFile: files.reward,
      rulesFile: files.rules,
      delay: 1,
      dataFile: path.join(files.dir, 'no-observations-yet.jsonl'),
      samplesFile: files.samples,
      missing: 'zero',
      timeoutMs: 60_000,
    });
    expect(dry).toMatchObject({ ok: true, observations: 20, steps: 19, explained: 20, delay: 1 });
    expect(dry.trades).toBeGreaterThan(0);
    const plainDry = await runDryrun({
      runtime,
      workspace: files.dir,
      policyDir: files.policyDir(2),
      rewardFile: files.reward,
      rulesFile: files.rules,
      delay: 1,
      dataFile: path.join(files.dir, 'no-observations-yet.jsonl'),
      samplesFile: files.samples,
      missing: 'zero',
      timeoutMs: 60_000,
    });
    expect(plainDry).toMatchObject({ ok: true, explained: 0, trades: 0 });
  });

  it.skipIf(!available[runtime])('passes params.json to the policy (LOCALCLAUDE_PARAMS_PATH) and re-reads it while the runner is alive (§14.2)', async () => {
    const dir = path.join(files.dir, 'policies', 'params');
    const paramsFile = path.join(dir, 'params.json');
    writeFile(path.join(dir, policyFileName(runtime)), paramsPolicySource(runtime));
    writeFile(paramsFile, JSON.stringify({ threshold: 1 }));
    const r = new PolicyRunner({
      runtime,
      workspace: files.dir,
      version: 7,
      policyDir: dir,
      stateDir: path.join(files.dir, 'state', 'params'),
      actionMode: 'shadow',
      decisionTimeoutMs: 10_000,
      env: { LOCALCLAUDE_PARAMS_REFRESH_SECONDS: '0.2' },
    });
    try {
      await r.start();
      expect(await r.act(1, { t: 1 })).toMatchObject({ action: { params: { threshold: 1 }, reloads: 0, path: paramsFile } });
      await new Promise((resolve) => setTimeout(resolve, 250));
      writeFile(paramsFile, JSON.stringify({ threshold: 2 }));
      let seq = 2;
      let latest: { action: unknown } | null = null;
      const started = Date.now();
      for (;;) {
        latest = await r.act(seq++, { t: seq });
        const action = latest.action as { params: { threshold: number } };
        if (action.params.threshold === 2) break;
        if (Date.now() - started > 10_000) throw new Error('params.json was not re-read');
        await new Promise((resolve) => setTimeout(resolve, 100));
      }
      expect(latest!.action).toMatchObject({ params: { threshold: 2 }, reloads: 1 });
      expect(r.restarts).toBe(0);
    } finally {
      await r.stop({ save: false });
    }
    // the one-shot tools pass the same path: the replayed policy sees the current params
    const stepsOut = path.join(files.dir, 'evals', 'params.jsonl');
    const replay = await runReplay({
      runtime,
      workspace: files.dir,
      policyDir: dir,
      rewardFile: files.reward,
      dataFile: files.observations,
      from: 1,
      to: 20,
      delay: 1,
      rulesFile: files.rules,
      missing: 'zero',
      timeoutMs: 60_000,
      stepsOut,
    });
    expect(replay.decisions).toBe(20);
    const first = JSON.parse(fs.readFileSync(stepsOut, 'utf8').split('\n')[0]) as { action: { params: unknown } };
    expect(first.action.params).toEqual({ threshold: 2 });
  });

  it.skipIf(!available[runtime])('reports the objective metric and per-rule statistics of a replay when the reward exports objective_metric (§14.1)', async () => {
    const metricReward = path.join(files.dir, `reward_metric.${runtime === 'python' ? 'py' : 'mjs'}`);
    writeFile(metricReward, metricRewardSource(runtime));
    const common = { runtime, workspace: files.dir, dataFile: files.observations, from: 41, to: 120, delay: 1, rulesFile: files.rules, missing: 'zero' as const, timeoutMs: 60_000 };
    const withMetric = await runReplay({ ...common, policyDir: files.policyDir(2), rewardFile: metricReward });
    expect(withMetric.steps).toBe(79);
    expect(withMetric.objectiveSteps).toBe(79);
    // the metric is +1 / −1 per step exactly like the toy total (weights 1), so the means agree
    expect(withMetric.objectiveMetric).toBeCloseTo(withMetric.meanReward!, 6);
    expect(withMetric.ruleStats).toEqual({ correct: { meanAbs: expect.any(Number), distinct: 2 }, wrong: { meanAbs: expect.any(Number), distinct: 2 } });
    expect(withMetric.ruleStats!.correct.meanAbs + withMetric.ruleStats!.wrong.meanAbs).toBeCloseTo(1, 6);
    const plain = await runReplay({ ...common, policyDir: files.policyDir(2), rewardFile: files.reward });
    expect(plain.objectiveMetric).toBeNull();
    expect(plain.objectiveSteps).toBe(0);
  });

  it.skipIf(!available[runtime])('leaves no harness process behind', () => {
    expect(activeHarnessPids()).toEqual([]);
  });
});

/** A policy that echoes its params (constructor argument + attribute) and counts on_params / onParams reloads. */
function paramsPolicySource(runtime: LiveRuntime): string {
  if (runtime === 'python') {
    return [
      'import os',
      '',
      '',
      'class Policy:',
      '    def __init__(self, state_dir, params=None):',
      '        self.state_dir = state_dir',
      '        self.params = params',
      '        self.reloads = 0',
      '',
      '    def on_params(self, params):',
      '        self.reloads += 1',
      '',
      '    def act(self, observation):',
      '        return {"direction": "up", "params": self.params, "reloads": self.reloads, "path": os.environ.get("LOCALCLAUDE_PARAMS_PATH")}',
      '',
    ].join('\n');
  }
  return [
    'export function createPolicy(stateDir, params) {',
    '  const policy = {',
    '    params,',
    '    reloads: 0,',
    '    onParams() {',
    '      policy.reloads++;',
    '    },',
    '    act() {',
    "      return { direction: 'up', params: policy.params, reloads: policy.reloads, path: process.env.LOCALCLAUDE_PARAMS_PATH };",
    '    },',
    '  };',
    '  return policy;',
    '}',
    '',
  ].join('\n');
}

/** The toy reward plus objective_metric(): +1 for a correct prediction, −1 for a wrong one. */
function metricRewardSource(runtime: LiveRuntime): string {
  if (runtime === 'python') {
    return [
      'def _ok(history, t):',
      '    step = history[t]',
      '    later = history[-1]',
      '    went_up = later["observation"]["value"] >= step["observation"]["value"]',
      '    action = step.get("action") or {}',
      '    return (action.get("direction") == "up") == went_up',
      '',
      '',
      'def reward(history, t):',
      '    ok = _ok(history, t)',
      '    return {"breakdown": {"correct": 1 if ok else 0, "wrong": 0 if ok else 1}}',
      '',
      '',
      'def objective_metric(history, t):',
      '    return 1.0 if _ok(history, t) else -1.0',
      '',
    ].join('\n');
  }
  return [
    'function ok(history, t) {',
    '  const step = history[t];',
    '  const later = history[history.length - 1];',
    '  const wentUp = later.observation.value >= step.observation.value;',
    "  return ((step.action && step.action.direction) === 'up') === wentUp;",
    '}',
    'export function reward(history, t) {',
    '  const good = ok(history, t);',
    '  return { breakdown: { correct: good ? 1 : 0, wrong: good ? 0 : 1 } };',
    '}',
    'export function objective_metric(history, t) {',
    '  return ok(history, t) ? 1 : -1;',
    '}',
    '',
  ].join('\n');
}
