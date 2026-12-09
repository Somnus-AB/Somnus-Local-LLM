import { describe, expect, it } from 'vitest';
import type { ReinforceRun, Session } from '../../src/shared/protocol';
import type { LivePolicyVersion, LiveRunState, LiveStep, RewardRule } from '../../src/shared/reinforce';
import {
  LIVE_STEP_CAP,
  ROLLING_WINDOW,
  addRule,
  buildCreateLiveRunRequest,
  buildRewardChart,
  canLearnNow,
  defaultLiveDraft,
  deriveLiveTitle,
  describeFeed,
  extendSeries,
  formatAgo,
  formatCompact,
  formatIn,
  formatReward,
  isRewardSourcePath,
  issuesForStep,
  livePipeline,
  mergeSteps,
  needsRewardApproval,
  newerMetrics,
  nextRuleId,
  niceTicks,
  observationFields,
  parseHeaders,
  patchFeed,
  patchLive,
  previewJson,
  reconstructFiles,
  rulesChange,
  rulesFormula,
  sanitizeRules,
  selectFeedKind,
  toLiveMetrics,
  validateLiveDraft,
  validateRules,
  versionAction,
  versionReplayDelta,
  type LiveWizardDraft,
  type RewardPoint,
} from '../../src/web/components/reinforce/live/liveLogic';

const INIT = { workspace: '', builderModel: 'qwen3.6:latest', effort: 'medium' as const, contextWindow: 32768 };

function filledDraft(): LiveWizardDraft {
  let d = defaultLiveDraft(INIT);
  d = patchLive(d, {
    objective: 'predict whether the next price is higher',
    rewardRules: [
      { id: 'r1', sign: '+', description: 'the predicted direction was right', weight: 2 },
      { id: 'r2', sign: '-', description: 'the predicted direction was wrong', weight: 1 },
    ],
  });
  d = patchFeed(d, 'poll_command', { command: 'python price.py' });
  return { ...d, workspace: 'C:\\work\\trader' };
}

function step(seq: number, reward: number | null, extra: Partial<LiveStep> = {}): LiveStep {
  return {
    seq,
    at: 1_000 + seq,
    observation: { price: seq },
    action: 'up',
    reward,
    breakdown: reward === null ? [] : [{ ruleId: 'r1', value: reward }],
    policyVersion: 1,
    shadow: null,
    error: null,
    ...extra,
  };
}

function metrics(steps: number, extra: Partial<LiveRunState['metrics']> = {}): LiveRunState['metrics'] {
  return {
    steps,
    totalReward: 0,
    meanReward: null,
    rollingReward: null,
    positiveRate: null,
    lastObservationAt: null,
    feedStatus: 'running',
    feedError: null,
    ...extra,
  };
}

function version(v: number, status: LivePolicyVersion['status'], extra: Partial<LivePolicyVersion> = {}): LivePolicyVersion {
  return {
    version: v,
    createdAt: 1,
    status,
    path: `.localclaude/live/policies/v${v}`,
    sessionId: `s${v}`,
    commit: null,
    approach: '',
    summary: '',
    replayReward: null,
    baselineReplayReward: null,
    shadowReward: null,
    shadowSteps: 0,
    liveReward: null,
    liveSteps: 0,
    learnings: [],
    error: null,
    ...extra,
  };
}

function liveRun(over: Partial<ReinforceRun> = {}, liveOver: Partial<LiveRunState> = {}): ReinforceRun {
  const draft = filledDraft();
  const req = buildCreateLiveRunRequest(draft, true);
  return {
    id: 'run1',
    title: 'Trader',
    createdAt: 1,
    updatedAt: 2,
    config: { ...req.config, yolo: false },
    status: 'running',
    phase: 'live',
    phaseDetail: null,
    branch: 'reinforce/run1',
    iterations: [],
    bestIteration: null,
    bestScore: null,
    learnings: [],
    stopReason: null,
    live: {
      championVersion: 2,
      challengerVersion: null,
      versions: [version(1, 'retired'), version(2, 'champion'), version(3, 'rejected')],
      metrics: metrics(100),
      recentSteps: [],
      rewardSeries: [],
      rewardFunctionPath: '.localclaude/live/reward.py',
      rewardFunctionApproved: true,
      lastLearnAt: null,
      nextLearnAt: null,
      learning: false,
      ...liveOver,
    },
    ...over,
  };
}

describe('wizard draft validation & request building', () => {
  it('reports the missing inputs per step for a fresh draft', () => {
    const issues = validateLiveDraft(defaultLiveDraft(INIT));
    expect(issuesForStep(issues, 0).map((i) => i.field)).toEqual(['objective']);
    expect(issuesForStep(issues, 1).map((i) => i.field)).toEqual(['feed.command']);
    // §14.1: a fresh draft has no rules and that is fine — the run works them out at start.
    expect(defaultLiveDraft(INIT).live.rewardRules).toEqual([]);
    expect(issuesForStep(issues, 2)).toEqual([]);
    expect(issuesForStep(issues, 5).map((i) => i.field)).toEqual(['workspace']);
  });

  it('accepts a complete draft and builds a live create request', () => {
    const draft = filledDraft();
    expect(validateLiveDraft(draft, [])).toEqual([]);
    const req = buildCreateLiveRunRequest(draft, true);
    expect(req.start).toBe(true);
    expect(req.title).toBe('Predict whether the next price is higher');
    expect(req.config.kind).toBe('live');
    expect(req.config.goal).toBe('predict whether the next price is higher');
    expect(req.config.checks).toEqual([]);
    expect(req.config.live?.feed).toEqual({ kind: 'poll_command', command: 'python price.py' });
    expect(req.config.live?.actionMode).toBe('shadow');
    expect(req.config.live?.rewardRules.map((r) => r.id)).toEqual(['r1', 'r2']);
    expect(req.config.successCriteria).toContain('the predicted direction was right');
    expect(req.config.maxIterations).toBe(100);
  });

  it('requires the explicit acknowledgement for live action mode and drops it when leaving live mode', () => {
    let d = patchLive(filledDraft(), { actionMode: 'live' });
    expect(validateLiveDraft(d).map((i) => i.field)).toEqual(['liveAcknowledged']);
    expect(buildCreateLiveRunRequest(d, true).config.live?.actionMode).toBe('shadow');
    d = { ...d, liveAcknowledged: true };
    expect(validateLiveDraft(d)).toEqual([]);
    expect(buildCreateLiveRunRequest(d, true).config.live?.actionMode).toBe('live');
    d = patchLive(d, { actionMode: 'shadow' });
    expect(d.liveAcknowledged).toBe(false);
  });

  it('keeps typed inputs per feed kind when switching sources', () => {
    let d = filledDraft();
    d = selectFeedKind(d, 'http');
    d = patchFeed(d, 'http', { url: 'https://api.example.com/p', method: 'POST', body: '{"a":1}', jsonPath: 'data.price' });
    d = selectFeedKind(d, 'poll_command');
    expect(d.live.feed).toEqual({ kind: 'poll_command', command: 'python price.py' });
    d = { ...selectFeedKind(d, 'http'), httpHeadersText: 'Accept: application/json\nX-Key: abc' };
    const live = buildCreateLiveRunRequest(d, false).config.live!;
    expect(live.feed).toEqual({
      kind: 'http',
      url: 'https://api.example.com/p',
      method: 'POST',
      headers: { Accept: 'application/json', 'X-Key': 'abc' },
      body: '{"a":1}',
      jsonPath: 'data.price',
    });
    expect(describeFeed(live.feed)).toBe('POST https://api.example.com/p → data.price');
  });

  it('validates http urls, headers, llm policy models and numeric ranges', () => {
    let d = selectFeedKind(filledDraft(), 'http');
    d = patchFeed(d, 'http', { url: 'ftp://nope' });
    d = { ...d, httpHeadersText: 'not a header' };
    d = patchLive(d, { policyKind: 'llm', learnEveryObservations: 10, evaluationWindow: 20 });
    const fields = validateLiveDraft(d, [
      { name: 'qwen3.6:latest' } as never,
    ]).map((i) => i.field);
    expect(fields).toEqual(expect.arrayContaining(['feed.url', 'feed.headers', 'policyModel', 'learnEveryObservations', 'evaluationWindow']));
    const withModel = patchLive(d, { policyModel: 'missing:1b' });
    expect(validateLiveDraft(withModel, [{ name: 'qwen3.6:latest' } as never]).find((i) => i.field === 'policyModel')?.message).toBe(
      'missing:1b is not installed.',
    );
  });

  it('derives short titles from objectives', () => {
    expect(deriveLiveTitle('Learn how to route tickets to the right team.')).toBe('Route tickets to the right team');
    const long = deriveLiveTitle('keep the api latency low while also balancing the database pool sizes and cache', 40);
    expect(long.length).toBeLessThanOrEqual(40);
    expect(long.endsWith('…')).toBe(true);
  });

  it('parses headers', () => {
    expect(parseHeaders('A: 1\n\nB-C:  two words ')).toEqual({ headers: { A: '1', 'B-C': 'two words' }, errors: [] });
    expect(parseHeaders('oops').errors).toHaveLength(1);
  });
});

describe('reward rules', () => {
  it('generates unique ids and sanitizes rules', () => {
    const rules: RewardRule[] = [
      { id: 'r1', sign: '+', description: '  right  call ', weight: 0.01 },
      { id: 'r1', sign: '-', description: 'wrong', weight: 500 },
      { id: '9bad', sign: '+', description: 'x', weight: Number.NaN },
      { id: 'r2', sign: '+', description: 'y', weight: 1.26 },
    ];
    const clean = sanitizeRules(rules);
    expect(clean.map((r) => r.id)).toEqual(['r1', 'r3', 'r4', 'r2']);
    expect(clean.map((r) => r.weight)).toEqual([0.1, 100, 1, 1.3]);
    expect(clean[0].description).toBe('right call');
    expect(nextRuleId(clean)).toBe('r5');
    expect(addRule(clean, '-').at(-1)).toEqual({ id: 'r5', sign: '-', description: '', weight: 1 });
  });

  it('classifies rule changes and renders the formula', () => {
    const base: RewardRule[] = [
      { id: 'r1', sign: '+', description: 'a', weight: 2 },
      { id: 'r2', sign: '-', description: 'b', weight: 1 },
    ];
    expect(rulesChange(base, base.map((r) => ({ ...r })))).toBe('none');
    expect(rulesChange(base, [{ ...base[0], weight: 3 }, base[1]])).toBe('weights');
    expect(rulesChange(base, [{ ...base[0], sign: '-' }, base[1]])).toBe('structure');
    expect(rulesChange(base, [base[0]])).toBe('structure');
    expect(rulesFormula(base)).toBe('reward = 2 × r1 − 1 × r2');
    expect(validateRules([{ id: 'r1', sign: '+', description: ' ', weight: 0 }]).map((i) => i.field)).toEqual(['rule:r1', 'ruleWeight:r1']);
  });
});

describe('step, metrics and series merging', () => {
  it('appends new steps, fills in rewards and never reverts a known reward', () => {
    const a = mergeSteps([], [step(1, null), step(2, null)]);
    expect(a.map((s) => s.seq)).toEqual([1, 2]);
    const b = mergeSteps(a, [step(1, 0.5), step(3, null)]);
    expect(b.map((s) => [s.seq, s.reward])).toEqual([
      [1, 0.5],
      [2, null],
      [3, null],
    ]);
    const c = mergeSteps(b, [step(1, null)]);
    expect(c).toBe(b);
    expect(mergeSteps(b, [step(2, null)])).toBe(b);
    expect(mergeSteps(b, [{ nope: true }, null])).toBe(b);
  });

  it('sorts out-of-order batches and caps to the newest steps', () => {
    const merged = mergeSteps([step(5, 1)], [step(3, 1), step(4, 1)]);
    expect(merged.map((s) => s.seq)).toEqual([3, 4, 5]);
    const many = Array.from({ length: LIVE_STEP_CAP + 20 }, (_, i) => step(i, 1));
    const capped = mergeSteps([], many);
    expect(capped).toHaveLength(LIVE_STEP_CAP);
    expect(capped[0].seq).toBe(20);
  });

  it('keeps the newer metrics snapshot', () => {
    const current = metrics(10);
    expect(newerMetrics(null, current)).toBe(current);
    expect(newerMetrics(current, metrics(9, { feedStatus: 'idle' }))).toBe(current);
    expect(newerMetrics(current, metrics(10))).toBe(current);
    expect(newerMetrics(current, metrics(10, { feedStatus: 'stalled' })).feedStatus).toBe('stalled');
    expect(toLiveMetrics({ steps: 'x' })).toBeNull();
    expect(toLiveMetrics({ steps: 3, feedStatus: 'weird' })?.feedStatus).toBe('idle');
  });

  it('extends the reward series with rolling means', () => {
    const base: RewardPoint[] = [{ at: 1, seq: 1, reward: 1, rolling: 1, version: 1 }];
    expect(extendSeries(base, [step(1, 1)], null)).toBe(base);
    const next = extendSeries(base, [step(1, 1), step(2, 3), step(3, null), step(4, -1)], null);
    expect(next.map((p) => [p.seq, p.reward, p.rolling])).toEqual([
      [1, 1, 1],
      [2, 3, 2],
      [4, -1, 1],
    ]);
    const hinted = extendSeries(base, [step(2, 3)], 1.75);
    expect(hinted.at(-1)?.rolling).toBe(1.75);
    const long = extendSeries([], Array.from({ length: ROLLING_WINDOW + 10 }, (_, i) => step(i, i < 10 ? 100 : 0)), null);
    expect(long.at(-1)?.rolling).toBe(0);
  });
});

describe('reward chart', () => {
  it('renders an empty model without points', () => {
    const model = buildRewardChart([], [], { width: 600, height: 240, window: null });
    expect(model.count).toBe(0);
    expect(model.bars).toEqual([]);
    expect(model.rollingPath).toBe('');
  });

  it('draws +/- bars, version markers and the shadow line', () => {
    const series: RewardPoint[] = [
      { at: 1, seq: 1, reward: 1, rolling: 1, version: 1 },
      { at: 2, seq: 2, reward: -2, rolling: -0.5, version: 1 },
      { at: 3, seq: 3, reward: 3, rolling: 0.67, version: 2 },
    ];
    const steps = [
      step(2, -2, { shadow: { version: 3, action: 'down', reward: 2 } }),
      step(3, 3, { shadow: { version: 3, action: 'up', reward: 1 } }),
    ];
    const model = buildRewardChart(series, steps, { width: 600, height: 240, window: null });
    expect(model.count).toBe(3);
    expect(model.bars).toHaveLength(3);
    expect(model.bars[0].posY).not.toBeNull();
    expect(model.bars[0].negY).toBeNull();
    expect(model.bars[1].negY).not.toBeNull();
    expect(model.bars[1].negY!).toBeGreaterThan(model.zeroY);
    expect(model.markers.map((m) => m.version)).toEqual([2]);
    expect(model.shadowVersion).toBe(3);
    expect(model.shadowPath).toMatch(/^M/);
    expect(model.rollingPath.split('L')).toHaveLength(3);
    expect(model.yTicks.some((t) => t.value === 0)).toBe(true);
  });

  it('buckets many points into at most one bar per 3 px and honours the window', () => {
    const series: RewardPoint[] = Array.from({ length: 5000 }, (_, i) => ({
      at: i,
      seq: i,
      reward: i % 2 ? 1 : -1,
      rolling: 0,
      version: 1,
    }));
    const model = buildRewardChart(series, [], { width: 700, height: 240, window: null });
    const plotW = model.plot.right - model.plot.left;
    expect(model.bars.length).toBeLessThanOrEqual(Math.floor(plotW / 3));
    expect(model.bars.every((b) => b.posY !== null && b.negY !== null)).toBe(true);
    const windowed = buildRewardChart(series, [], { width: 700, height: 240, window: 200 });
    expect(windowed.count).toBe(200);
    expect(windowed.points[0].seqFrom).toBe(4800);
  });

  it('computes nice ticks', () => {
    expect(niceTicks(0, 10, 5).values).toEqual([0, 2, 4, 6, 8, 10]);
    expect(niceTicks(-1.3, 2.2, 4).values).toEqual([-1, 0, 1, 2]);
  });
});

describe('formatting', () => {
  it('formats rewards, counts and times', () => {
    expect(formatReward(0.5)).toBe('+0.50');
    expect(formatReward(-3.14159)).toBe('−3.14');
    expect(formatReward(12.34)).toBe('+12.3');
    expect(formatReward(0)).toBe('0.00');
    expect(formatReward(null)).toBe('—');
    expect(formatReward(250, false)).toBe('250');
    expect(formatCompact(950)).toBe('950');
    expect(formatCompact(1234)).toBe('1.2k');
    expect(formatCompact(2_500_000)).toBe('2.5M');
    expect(formatAgo(null, 10_000)).toBe('never');
    expect(formatAgo(7_000, 10_000)).toBe('3 s ago');
    expect(formatAgo(0, 180_000)).toBe('3 min ago');
    expect(formatIn(500)).toBe('now');
    expect(formatIn(12_000)).toBe('in 12 s');
    expect(formatIn(250_000)).toBe('in 4 min 10 s');
    expect(previewJson({ a: 1, b: 'x' })).toBe('{"a":1,"b":"x"}');
    expect(previewJson('hello world', 6)).toBe('hello…');
    expect(observationFields({ price: 1, tags: ['a'] })).toEqual([
      { key: 'price', type: 'number', sample: '1' },
      { key: 'tags', type: 'array(1)', sample: '["a"]' },
    ]);
  });
});

describe('run helpers', () => {
  it('offers promote for newer and rollback for older versions while running or paused', () => {
    const run = liveRun();
    const [v1, v2, v3] = run.live!.versions;
    expect(versionAction(run, v1)).toBe('rollback');
    expect(versionAction(run, v2)).toBeNull();
    expect(versionAction(run, v3)).toBe('promote');
    expect(versionAction(liveRun({ status: 'stopped' }), v3)).toBeNull();
    expect(versionAction(run, version(4, 'building'))).toBeNull();
    expect(versionReplayDelta(version(4, 'candidate', { replayReward: 1.2, baselineReplayReward: 1 }))?.pct).toBeCloseTo(20);
    expect(versionReplayDelta(version(4, 'candidate', { replayReward: 1, baselineReplayReward: 0 }))).toEqual({ abs: 1, pct: null });
  });

  it('knows when learning or approval is possible', () => {
    expect(canLearnNow(liveRun()).ok).toBe(true);
    expect(canLearnNow(liveRun({ status: 'paused' })).ok).toBe(false);
    expect(canLearnNow(liveRun({}, { learning: true })).reason).toMatch(/already/);
    const pending = liveRun({}, { rewardFunctionApproved: false });
    expect(needsRewardApproval(pending)).toBe(true);
    expect(canLearnNow(pending).ok).toBe(false);
    expect(needsRewardApproval({ ...pending, config: { ...pending.config, yolo: true } })).toBe(false);
    expect(needsRewardApproval(liveRun({ status: 'stopped' }, { rewardFunctionApproved: false }))).toBe(false);
  });

  it('highlights the active pipeline step', () => {
    const steps = livePipeline(liveRun({ phase: 'improving' }));
    expect(steps.find((s) => s.state === 'active')?.id).toBe('improving');
    expect(steps.find((s) => s.id === 'setup')?.state).toBe('done');
    expect(livePipeline(liveRun({ status: 'draft', phase: 'setup' }, { versions: [] })).every((s) => s.state === 'idle')).toBe(true);
  });
});

describe('reward source reconstruction', () => {
  function session(messages: Session['messages']): Session {
    return { id: 's', messages } as Session;
  }
  const call = (id: string, name: string, args: Record<string, unknown>) => ({
    id: `m${id}`,
    role: 'assistant' as const,
    content: '',
    thinking: '',
    toolCalls: [{ id, name, arguments: args }],
  });
  const result = (id: string, status: 'ok' | 'error') => ({ id: `t${id}`, role: 'tool' as const, toolCallId: id, toolName: 'x', content: '', status });

  it('replays successful writes and edits of the reward files', () => {
    const s = session([
      call('1', 'write_file', { path: 'C:\\work\\trader\\.localclaude\\live\\reward.py', content: 'def reward():\n    return 1\n' }),
      result('1', 'ok'),
      call('2', 'edit_file', { path: '.localclaude/live/reward.py', old_string: 'return 1', new_string: 'return 2' }),
      result('2', 'ok'),
      call('3', 'edit_file', { path: '.localclaude/live/reward.py', old_string: 'return 2', new_string: 'return 3' }),
      result('3', 'error'),
      call('4', 'write_file', { path: '.localclaude/live/reward_test.py', content: 'def test(): pass' }),
      result('4', 'ok'),
      call('5', 'write_file', { path: 'src/other.py', content: 'x' }),
      result('5', 'ok'),
    ] as unknown as Session['messages']);
    const files = reconstructFiles([s], (p) => isRewardSourcePath(p, '.localclaude/live/reward.py'));
    expect(files).toEqual([
      { path: '.localclaude/live/reward.py', content: 'def reward():\n    return 2\n', complete: true },
      { path: '.localclaude/live/reward_test.py', content: 'def test(): pass', complete: true },
    ]);
  });

  it('marks files whose edits cannot be replayed as incomplete', () => {
    const s = session([
      call('1', 'edit_file', { path: '.localclaude/live/reward.mjs', old_string: 'a', new_string: 'b' }),
      result('1', 'ok'),
    ] as unknown as Session['messages']);
    expect(reconstructFiles([s], (p) => isRewardSourcePath(p, null))).toEqual([
      { path: '.localclaude/live/reward.mjs', content: '', complete: false },
    ]);
    expect(isRewardSourcePath('src/reward.py', null)).toBe(false);
  });
});
