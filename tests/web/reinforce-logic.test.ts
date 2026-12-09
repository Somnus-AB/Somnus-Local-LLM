import { describe, expect, it, vi } from 'vitest';
import type { ReinforceRun } from '../../src/shared/protocol';
import { isReinforceRun } from '../../src/web/api/reinforceApi';
import * as logic from '../../src/web/components/reinforce/reinforceLogic';
import { config, goalRun, liveRun, liveState, metrics } from './reinforce-fixtures';

vi.mock('../../src/web/api/rest', () => ({ api: {}, request: vi.fn(), ApiError: class extends Error {} }));
vi.mock('../../src/web/api/ws', () => ({
  socket: {
    connect: vi.fn(),
    send: vi.fn(),
    onEvent: vi.fn(() => () => {}),
    onStatus: vi.fn(() => () => {}),
    isConnected: vi.fn(() => false),
  },
}));

describe('phases', () => {
  it('labels LIVE phases and maps them onto the HUD ring', () => {
    expect(logic.phaseLabel('live')).toBe('Live');
    expect(logic.phaseLabel('improving')).toBe('Improving');
    expect(logic.phaseLabel('shadowing')).toBe('Shadowing');
    expect(logic.hudLabelForPhase('improving')).toBe('build');
    expect(logic.hudLabelForPhase('shadowing')).toBe('test');
    expect(logic.hudLabelForPhase('live')).toBeNull();
    expect(logic.pipelineIndex('live')).toBe(-1);
  });
});

describe('run kinds & summaries', () => {
  it('detects the kind of runs, configs and summaries', () => {
    expect(logic.runKind(goalRun())).toBe('goal');
    expect(logic.runKind(liveRun())).toBe('live');
    expect(logic.runKind({ kind: 'live' })).toBe('live');
    expect(logic.runKind({})).toBe('goal');
    expect(logic.runKind(null)).toBe('goal');
    expect(logic.isLiveRun(logic.toRunSummary(liveRun()))).toBe(true);
  });

  it('summarizes goal runs like the server (baseline not counted)', () => {
    const summary = logic.toRunSummary(goalRun());
    expect(summary).toMatchObject({ id: 'run_goal', kind: 'goal', iterations: 2, bestScore: 72.5, workspace: 'C:\\work\\todo' });
    expect('liveReward' in summary).toBe(false);
  });

  it('summarizes LIVE runs with versions, rolling reward and champion', () => {
    expect(logic.toRunSummary(liveRun())).toMatchObject({ kind: 'live', iterations: 3, liveReward: 0.42, championVersion: 2 });
    expect(logic.toRunSummary(liveRun({ live: null }))).toMatchObject({ iterations: 0, liveReward: null, championVersion: null });
  });

  it('upsertRunSummary keeps the array when equal and reacts to LIVE fields', () => {
    const list = [logic.toRunSummary(liveRun())];
    expect(logic.upsertRunSummary(list, logic.toRunSummary(liveRun()))).toBe(list);
    const changed = logic.toRunSummary(liveRun({ live: liveState({ metrics: metrics({ rollingReward: -0.1 }) }) }));
    const next = logic.upsertRunSummary(list, changed);
    expect(next).not.toBe(list);
    expect(next[0].liveReward).toBe(-0.1);
    expect(logic.upsertRunSummary(list, { ...list[0], championVersion: 3 })).not.toBe(list);
  });

  it('summaryFigures shows score for goal runs and signed reward for LIVE runs', () => {
    expect(logic.summaryFigures(logic.toRunSummary(goalRun()))).toEqual({
      kind: 'goal',
      value: '72.5',
      valueLabel: 'Best score',
      tone: null,
      detail: '2 it',
    });
    expect(logic.summaryFigures(logic.toRunSummary(liveRun()))).toEqual({
      kind: 'live',
      value: '+0.42',
      valueLabel: 'Rolling reward',
      tone: 'up',
      detail: 'v2 · 3 versions',
    });
    const negative = { ...logic.toRunSummary(liveRun()), liveReward: -2, championVersion: null, iterations: 1 };
    expect(logic.summaryFigures(negative)).toMatchObject({ value: '−2', tone: 'down', detail: 'no champion · 1 version' });
  });
});

describe('formatReward', () => {
  it('formats signed rewards compactly', () => {
    expect(logic.formatReward(0.4217)).toBe('+0.42');
    expect(logic.formatReward(-1.3)).toBe('−1.3');
    expect(logic.formatReward(0)).toBe('±0');
    expect(logic.formatReward(0.001)).toBe('±0');
    expect(logic.formatReward(10)).toBe('+10');
    expect(logic.formatReward(12.345)).toBe('+12.3');
    expect(logic.formatReward(100)).toBe('+100');
    expect(logic.formatReward(-250.6)).toBe('−251');
    expect(logic.formatReward(null)).toBe('—');
    expect(logic.formatReward(Number.NaN)).toBe('—');
  });
});

describe('config & run normalization', () => {
  it('an automatically chosen builder gets a model that fits the GPU and at least a 64K window', () => {
    const GB = 1024 ** 3;
    const base = {
      family: 'qwen',
      quantization: 'Q4_K_M',
      capabilities: { completion: true, tools: true, thinking: true, vision: false },
      isCloud: false,
      modifiedAt: '',
      supportedEfforts: ['off', 'low', 'medium', 'high'] as const,
    };
    const installed = [
      { ...base, name: 'qwen3.6:latest', parameterSize: '36B', sizeBytes: 22.3 * GB, contextLength: 262144, supportedEfforts: [...base.supportedEfforts] },
      { ...base, name: 'gpt-oss:latest', parameterSize: '20.9B', sizeBytes: 12.8 * GB, contextLength: 131072, architecture: { layers: 24, kvHeads: 8, headDim: 64 }, supportedEfforts: ['low', 'medium', 'high'] as const },
      { ...base, name: 'small:latest', parameterSize: '4B', sizeBytes: 2.5 * GB, contextLength: 40960, supportedEfforts: [...base.supportedEfforts] },
    ] as unknown as import('../../src/shared/protocol').ModelInfo[];
    const settings = { defaultCodeModel: null, defaultContextWindow: 32768, defaultEffort: 'medium', recentWorkspaces: [] } as unknown as import('../../src/shared/protocol').GlobalSettings;
    // no default configured → the largest model that fits 20 GB at 64K, and the window goes up to 64K
    expect(logic.defaultBuilder(settings, installed, 20)).toMatchObject({ builderModel: 'gpt-oss:latest', contextWindow: 65536 });
    expect(logic.defaultReinforceConfig(settings, installed, 20)).toMatchObject({ builderModel: 'gpt-oss:latest', contextWindow: 65536 });
    // a model that cannot do 64K gets its own maximum
    expect(logic.defaultBuilder(settings, [installed[2]], 20)).toMatchObject({ builderModel: 'small:latest', contextWindow: 40960 });
    // a configured default keeps the user's window
    const configured = { ...settings, defaultCodeModel: 'qwen3.6:latest' };
    expect(logic.defaultBuilder(configured, installed, 20)).toMatchObject({ builderModel: 'qwen3.6:latest', contextWindow: 32768 });
    // a larger user default is kept for automatic picks too (and the fit is judged at that window: on 20 GB gpt-oss
    // no longer fits at 128K, so the small model with its 40K maximum is chosen; on 48 GB qwen3.6 fits at 128K)
    expect(logic.defaultBuilder({ ...settings, defaultContextWindow: 131072 }, installed, 20)).toMatchObject({ builderModel: 'small:latest', contextWindow: 40960 });
    expect(logic.defaultBuilder({ ...settings, defaultContextWindow: 131072 }, installed, 48)).toMatchObject({ builderModel: 'qwen3.6:latest', contextWindow: 131072 });
    // no models yet → nothing chosen, the plain default window
    expect(logic.defaultBuilder(settings, [], 20)).toMatchObject({ builderModel: '', contextWindow: 32768 });
  });

  it('defaults new GOAL configs to kind goal and preserves kind/live when normalizing', () => {
    expect(logic.defaultReinforceConfig(null, []).kind).toBe('goal');
    expect(logic.normalizeConfig(config()).kind).toBe('goal');
    const live = liveRun().config;
    const normalized = logic.normalizeConfig(live);
    expect(normalized.kind).toBe('live');
    expect(normalized.live).toBe(live.live);
    expect('live' in logic.normalizeConfig(config())).toBe(false);
  });

  it('normalizeRun fills missing arrays and keeps valid runs as-is', () => {
    const run = goalRun();
    expect(logic.normalizeRun(run)).toBe(run);
    const partial = { ...liveRun(), iterations: undefined, learnings: undefined } as unknown as ReinforceRun;
    const fixed = logic.normalizeRun(partial);
    expect(fixed.iterations).toEqual([]);
    expect(fixed.learnings).toEqual([]);
  });

  it('isReinforceRun accepts LIVE payloads without iterations but not goal payloads', () => {
    expect(isReinforceRun(goalRun())).toBe(true);
    expect(isReinforceRun({ ...liveRun(), iterations: undefined })).toBe(true);
    expect(isReinforceRun({ ...goalRun(), iterations: undefined })).toBe(false);
    expect(isReinforceRun({ ...liveRun(), iterations: undefined, live: null })).toBe(false);
    expect(isReinforceRun(null)).toBe(false);
  });
});
