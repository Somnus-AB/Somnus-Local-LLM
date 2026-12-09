import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { ModelInfo } from '../../src/shared/protocol';
import type { ReinforceRun } from '../../src/shared/reinforce';
import { defaultSettings } from '../../src/server/config';
import {
  APPLIED_INSTRUCTIONS_MAX,
  DEFAULT_GPU_MEMORY_GB,
  RETRY_BACKOFF_MS,
  autopilotEnabled,
  bumpInstructionImpact,
  classifyModelFailure,
  clipTail,
  recordAppliedInstructions,
  recordBoot,
  recordCleanShutdown,
  retryDelayMs,
  retryDetail,
  sanitizeStoredAppliedInstructions,
  sanitizeStoredAutopilotState,
  sanitizeStoredInstructionImpact,
  selectFallbackModel,
} from '../../src/server/reinforce/autopilot';
import { buildRunBrief, operatorInstructions } from '../../src/server/reinforce/operator';
import { initialLiveState, normalizeStoredRun } from '../../src/server/reinforce/store';
import { normalizeReinforceConfig, sanitizeStoredConfig } from '../../src/server/reinforce/validate';
import { draftRun, parsePolicyDir } from '../../src/server/reinforce/coordinator';

/** SPEC-PHASE3.md §13 helpers, defaults and the operator brief — no engine involved. */

function model(name: string, gb: number, extra: Partial<ModelInfo> = {}): ModelInfo {
  return {
    name,
    family: 'fake',
    parameterSize: `${gb}B`,
    quantization: 'Q4_K_M',
    sizeBytes: Math.round(gb * 1024 ** 3),
    contextLength: 8192,
    capabilities: { completion: true, tools: true, thinking: false, vision: false },
    isCloud: false,
    modifiedAt: '',
    supportedEfforts: [],
    ...extra,
  };
}

function liveRun(over: Partial<ReinforceRun> = {}): ReinforceRun {
  const settings = defaultSettings();
  const config = normalizeReinforceConfig(
    {
      kind: 'live',
      workspace: os.tmpdir(),
      builderModel: 'builder:latest',
      live: { objective: 'trade well', feed: { kind: 'agent_built', description: 'desk' }, rewardRules: [{ sign: '+', description: 'profit' }] },
    },
    settings,
  );
  const now = Date.now();
  return {
    id: 'a'.repeat(16),
    title: 'Desk',
    createdAt: now,
    updatedAt: now,
    config,
    status: 'running',
    phase: 'live',
    phaseDetail: null,
    branch: null,
    iterations: [],
    bestIteration: null,
    bestScore: null,
    learnings: [],
    stopReason: null,
    live: initialLiveState(),
    thread: [],
    pendingInstructions: [],
    ...over,
  };
}

describe('autopilot helpers', () => {
  it('backs off 1 → 3 → 8 → 15 min and then every 15 min, unlimited', () => {
    expect(RETRY_BACKOFF_MS).toEqual([60_000, 180_000, 480_000, 900_000]);
    expect([1, 2, 3, 4, 5, 40].map((n) => retryDelayMs(n))).toEqual([60_000, 180_000, 480_000, 900_000, 900_000, 900_000]);
    expect(retryDelayMs(0)).toBe(60_000);
    expect(retryDelayMs(2, [100, 250])).toBe(250);
    expect(retryDetail('setup', 180_000, 3)).toBe('Retrying setup in 3 min · attempt 3');
    expect(retryDetail('improve', 45_000, 2)).toBe('Retrying the improvement cycle in 45 s · attempt 2');
  });

  it('recognises failures caused by the model itself', () => {
    expect(classifyModelFailure('Ollama ran out of memory running "qwen3:32b" (CUDA error)')).toBe('out_of_memory');
    expect(classifyModelFailure('Model "builder:latest" was not found in Ollama. Pull it with `ollama pull builder:latest`')).toBe('model_not_found');
    expect(classifyModelFailure("Can't reach Ollama at http://127.0.0.1:11434. Is it running?")).toBe('unreachable');
    expect(classifyModelFailure('The model returned an empty reply twice')).toBe('empty_reply');
    expect(classifyModelFailure('The setup did not pass verification: reward_test failed')).toBeNull();
    expect(classifyModelFailure('The builder did not create policy.py')).toBeNull();
    // a whole source file quoted in a rejected tool call says nothing about the model
    const quoted = "Ollama error: error parsing tool call: raw='{\"content\": \"# ECONNREFUSED means unreachable; out of memory; model not found\n\"}', err=invalid character";
    expect(classifyModelFailure(quoted)).toBeNull();
    expect(classifyModelFailure(`${quoted}. Can't reach Ollama at http://127.0.0.1:11434.`)).toBe('unreachable');
  });

  it('picks the largest installed tool-capable local model that fits the GPU at the context window and is not the failed one', () => {
    const models = [
      model('builder:latest', 12),
      model('huge:latest', 25),
      model('big-tool:latest', 15),
      model('mid-tool', 9),
      model('notool:latest', 14, { capabilities: { completion: true, tools: false, thinking: false, vision: false } }),
      model('remote:cloud', 16, { isCloud: true }),
    ];
    // default 20 GB × 0.92 = 18.4 GB budget; the KV cache is sized for the window (8K here — the models' maximum)
    const pick = selectFallbackModel(models, { exclude: ['builder:latest'], gpuMemoryGb: null });
    expect(pick?.model.name).toBe('big-tool:latest');
    expect(pick?.fit).toMatchObject({ fits: true, estimatedGb: 16.5, contextWindow: 8192 });
    expect(DEFAULT_GPU_MEMORY_GB).toBe(20);
    // a smaller GPU → a smaller model; ':latest' and case do not matter for the exclusion
    expect(selectFallbackModel(models, { exclude: ['BUILDER'], gpuMemoryGb: 12 })?.model.name).toBe('mid-tool');
    // the fallback itself failed too → the next candidate
    expect(selectFallbackModel(models, { exclude: ['builder:latest', 'big-tool:latest'], gpuMemoryGb: null })?.model.name).toBe('mid-tool');
    // nothing left that fits → the smallest remaining candidate, flagged; no candidate at all → null
    const none = selectFallbackModel(models, { exclude: ['builder:latest', 'big-tool', 'mid-tool'], gpuMemoryGb: null });
    expect(none?.model.name).toBe('huge:latest');
    expect(none?.fit.fits).toBe(false);
    expect(selectFallbackModel(models, { exclude: ['builder', 'huge', 'big-tool', 'mid-tool'], gpuMemoryGb: null })).toBeNull();
    expect(selectFallbackModel([], { exclude: [], gpuMemoryGb: null })).toBeNull();
    // a big window costs KV cache: at 64K a 15 GB / 15B model with a 64K maximum no longer fits 20 GB
    const wide = models.map((m) => ({ ...m, contextLength: 65536 }));
    expect(selectFallbackModel(wide, { exclude: ['builder:latest'], gpuMemoryGb: null, contextWindow: 65536 })?.model.name).toBe('mid-tool');
    expect(selectFallbackModel(wide, { exclude: ['builder:latest'], gpuMemoryGb: null, contextWindow: 8192 })?.model.name).toBe('big-tool:latest');
  });

  it('clips failing output to its tail', () => {
    const long = Array.from({ length: 400 }, (_, i) => `line ${i}`).join('\n');
    const tail = clipTail(long, 200);
    expect(tail.length).toBeLessThanOrEqual(201);
    expect(tail.startsWith('…')).toBe(true);
    expect(tail.endsWith('line 399')).toBe(true);
    expect(clipTail('short')).toBe('short');
  });
});

describe('crash-loop guard (boot-log.json)', () => {
  let tmp: string;
  beforeEach(() => {
    tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-boot-'));
  });
  afterEach(() => {
    fs.rmSync(tmp, { recursive: true, force: true });
  });

  it('flags the third server start within 10 minutes and forgets old starts', () => {
    const file = path.join(tmp, 'reinforce', 'boot-log.json');
    const t0 = 1_700_000_000_000;
    expect(recordBoot(file, t0)).toEqual({ boots: [t0], crashLoop: false });
    expect(recordBoot(file, t0 + 60_000).crashLoop).toBe(false);
    const third = recordBoot(file, t0 + 120_000);
    expect(third.crashLoop).toBe(true);
    expect(third.boots).toEqual([t0, t0 + 60_000, t0 + 120_000]);
    expect(JSON.parse(fs.readFileSync(file, 'utf8'))).toEqual({ boots: third.boots, lastBootAt: t0 + 120_000, cleanShutdownAt: null });
    // once every earlier start is older than 10 minutes only the new start counts
    const later = recordBoot(file, t0 + 13 * 60_000);
    expect(later).toEqual({ boots: [t0 + 13 * 60_000], crashLoop: false });
    // a corrupt log counts as the first boot
    fs.writeFileSync(file, '{not json');
    expect(recordBoot(file, t0 + 14 * 60_000).crashLoop).toBe(false);
  });

  it('does not count a start after a clean shutdown as a crash', () => {
    const file = path.join(tmp, 'reinforce', 'boot-log.json');
    const t0 = 1_700_000_000_000;
    recordBoot(file, t0);
    recordBoot(file, t0 + 60_000);
    // the user restarts the app after a settings change: the previous instance shut down cleanly
    recordCleanShutdown(file, t0 + 90_000);
    expect(JSON.parse(fs.readFileSync(file, 'utf8')).cleanShutdownAt).toBe(t0 + 90_000);
    const clean = recordBoot(file, t0 + 120_000);
    expect(clean).toEqual({ boots: [t0, t0 + 60_000], crashLoop: false });
    expect(JSON.parse(fs.readFileSync(file, 'utf8'))).toEqual({ boots: [t0, t0 + 60_000], lastBootAt: t0 + 120_000, cleanShutdownAt: null });
    // the instance then crashes: that start counts, and three unclean starts within the window are a crash loop
    const crash = recordBoot(file, t0 + 150_000);
    expect(crash).toEqual({ boots: [t0, t0 + 60_000, t0 + 150_000], crashLoop: true });
    // a clean-shutdown marker older than the last start does not count (the last instance crashed)
    recordCleanShutdown(file, t0 + 100_000);
    expect(recordBoot(file, t0 + 180_000).crashLoop).toBe(true);
  });
});

describe('instruction impact counters (§12.3)', () => {
  it('counts the champion steps and trades from sinceVersion on and survives a promotion', () => {
    const run = liveRun();
    recordAppliedInstructions(run, [{ id: 'u1', text: 'Trade more' }], 'Improvement cycle → v2', 2, 1000);
    expect(run.appliedInstructions).toEqual([{ id: 'u1', text: 'Trade more', appliedAt: 1000, appliedIn: 'Improvement cycle → v2', sinceVersion: 2 }]);
    expect(run.instructionImpact).toEqual([{ instructionId: 'u1', stepsSince: 0, tradesSince: 0, lastTradeAt: null }]);
    // v1 (the old champion) still acts while v2 is evaluated: nothing counts yet
    bumpInstructionImpact(run, 1, true, 1001);
    expect(run.instructionImpact![0]).toMatchObject({ stepsSince: 0, tradesSince: 0 });
    // v2 promoted → its steps count, trades only when the policy reported one
    bumpInstructionImpact(run, 2, false, 1002);
    bumpInstructionImpact(run, 2, true, 1003);
    bumpInstructionImpact(run, 3, false, 1004); // a later champion keeps counting
    expect(run.instructionImpact![0]).toEqual({ instructionId: 'u1', stepsSince: 3, tradesSince: 1, lastTradeAt: 1003 });
    // recorded twice → once; goal runs (sinceVersion null) get no counters
    recordAppliedInstructions(run, [{ id: 'u1', text: 'Trade more' }], 'Improvement cycle → v3', 3, 2000);
    recordAppliedInstructions(run, [{ id: 'g1', text: 'Add tests' }], 'Iteration 2', null, 2000);
    expect(run.appliedInstructions).toHaveLength(2);
    expect(run.instructionImpact).toHaveLength(1);
    // bounded
    for (let i = 0; i < APPLIED_INSTRUCTIONS_MAX + 5; i++) recordAppliedInstructions(run, [{ id: `x${i}`, text: 'x' }], 'v9', 9, 3000);
    expect(run.appliedInstructions).toHaveLength(APPLIED_INSTRUCTIONS_MAX);
    expect(run.appliedInstructions!.some((a) => a.id === 'u1')).toBe(false);
    expect(run.instructionImpact!.some((i) => i.instructionId === 'u1')).toBe(false);
  });

  it('normalizes stored bookkeeping leniently', () => {
    expect(sanitizeStoredAutopilotState(null)).toBeNull();
    expect(
      sanitizeStoredAutopilotState({ retries: { setup: 2, bad: 'x', zero: 0 }, nextRetryAt: 5, declaredRewardDelay: 9000, fallbackBuilderModel: '', resumedOnBootAt: 'no' }),
    ).toEqual({
      retries: { setup: 2 },
      nextRetryAt: 5,
      nextRetryReason: null,
      lastSelfHealAt: null,
      lastSelfHealText: null,
      resumedOnBootAt: null,
      fallbackBuilderModel: null,
      declaredRewardDelay: null,
    });
    const applied = sanitizeStoredAppliedInstructions([{ id: 'a', text: 'A', sinceVersion: 2 }, { id: 'a', text: 'dup' }, { text: 'no id' }, { id: 'b', text: 'B', appliedAt: 7, appliedIn: 'Iteration 1' }], 99);
    expect(applied).toEqual([
      { id: 'a', text: 'A', appliedAt: 99, appliedIn: 'Run', sinceVersion: 2 },
      { id: 'b', text: 'B', appliedAt: 7, appliedIn: 'Iteration 1', sinceVersion: null },
    ]);
    expect(sanitizeStoredInstructionImpact([{ instructionId: 'a', stepsSince: 4, tradesSince: -1 }, { instructionId: 'zzz', stepsSince: 1 }], applied)).toEqual([
      { instructionId: 'a', stepsSince: 4, tradesSince: 0, lastTradeAt: null },
      { instructionId: 'b', stepsSince: 0, tradesSince: 0, lastTradeAt: null },
    ]);
    const stored = normalizeStoredRun(
      {
        version: 1,
        run: {
          ...liveRun(),
          autopilotState: { retries: { 'improve:v4': 1 }, fallbackBuilderModel: 'small:latest', declaredRewardDelay: 12 },
          appliedInstructions: [{ id: 'a', text: 'A', sinceVersion: 2, appliedAt: 1, appliedIn: 'v2' }],
          instructionImpact: [{ instructionId: 'a', stepsSince: 3, tradesSince: 1, lastTradeAt: 2 }],
          live: { ...initialLiveState(), versions: [{ version: 1, status: 'champion', signalSummary: [{ name: 'edge', role: 'entry', weight: 0.5 }, { role: 'nameless' }] }], recentSteps: [{ seq: 1, reasoning: 'why', signals: { edge: 1, nested: { x: 1 } } }] },
        },
      },
      'a'.repeat(16),
      0,
    );
    expect(stored.run.autopilotState).toMatchObject({ retries: { 'improve:v4': 1 }, fallbackBuilderModel: 'small:latest', declaredRewardDelay: 12 });
    expect(stored.run.appliedInstructions).toHaveLength(1);
    expect(stored.run.instructionImpact).toEqual([{ instructionId: 'a', stepsSince: 3, tradesSince: 1, lastTradeAt: 2 }]);
    expect(stored.run.live!.versions[0].signalSummary).toEqual([{ name: 'edge', role: 'entry', weight: 0.5 }]);
    expect(stored.run.live!.recentSteps[0]).toMatchObject({ reasoning: 'why', signals: { edge: 1 } });
  });
});

describe('Library collections on a run', () => {
  const settings = { ...defaultSettings(), defaultCodeModel: 'coder:latest' };
  it('keeps a short list of ids, refuses bad ones, and survives a reload', () => {
    const base = { goal: 'Build it', workspace: os.tmpdir(), checks: [] };
    expect(normalizeReinforceConfig(base, settings).libraryIds).toBeUndefined();
    expect(normalizeReinforceConfig({ ...base, libraryIds: ['a', 'a', 'b'] }, settings).libraryIds).toEqual(['a', 'b']);
    expect(normalizeReinforceConfig({ ...base, libraryIds: [] }, settings).libraryIds).toBeUndefined();
    expect(() => normalizeReinforceConfig({ ...base, libraryIds: 'a' }, settings)).toThrow(/libraryIds/);
    expect(() => normalizeReinforceConfig({ ...base, libraryIds: new Array(11).fill(0).map((_, i) => `c${i}`) }, settings)).toThrow(/libraryIds/);
    const stored = sanitizeStoredConfig({ ...normalizeReinforceConfig(base, settings), libraryIds: ['x', 7, 'x', 'y'] });
    expect(stored?.libraryIds).toEqual(['x', 'y']);
  });
});

describe('autopilot defaults (§13.1 / §13.1.5)', () => {
  const settings = { ...defaultSettings(), defaultCodeModel: 'coder:latest' };

  it('follows YOLO in both kinds and keeps the stop budgets empty', () => {
    const goal = normalizeReinforceConfig({ goal: 'Build it', workspace: os.tmpdir(), checks: [] }, settings);
    expect(goal).toMatchObject({ yolo: true, autopilot: true, maxMinutes: null });
    const careful = normalizeReinforceConfig({ goal: 'Build it', workspace: os.tmpdir(), checks: [], yolo: false }, settings);
    expect(careful).toMatchObject({ yolo: false, autopilot: false });
    // autopilot is only effective with YOLO (§13.1.1: bypass sessions, ask_user auto-answered) — the web client applies the same rule
    const explicit = normalizeReinforceConfig({ goal: 'Build it', workspace: os.tmpdir(), checks: [], yolo: false, autopilot: true }, settings);
    expect(explicit.autopilot).toBe(false);
    expect(normalizeReinforceConfig({ goal: 'Build it', workspace: os.tmpdir(), checks: [], yolo: true, autopilot: true }, settings).autopilot).toBe(true);
    expect(() => normalizeReinforceConfig({ goal: 'x', workspace: os.tmpdir(), autopilot: 'yes' }, settings)).toThrow(/config\.autopilot/);
    const live = normalizeReinforceConfig(
      { kind: 'live', workspace: os.tmpdir(), live: { objective: 'o', feed: { kind: 'agent_built', description: 'd' }, rewardRules: [{ sign: '+', description: 'p' }] } },
      settings,
    );
    expect(live).toMatchObject({ autopilot: true, maxMinutes: null });
    expect(live.live).toMatchObject({ maxPolicyVersions: null, rewardDelayAuto: true });
    expect(normalizeReinforceConfig({ ...live, live: { ...live.live, rewardDelayAuto: false } }, settings).live!.rewardDelayAuto).toBe(false);
  });

  it('treats stored runs without the field as autopilot only when YOLO was on', () => {
    const base = { goal: 'g', workspace: 'C:/x', kind: 'goal' };
    expect(sanitizeStoredConfig({ ...base, yolo: true })!.autopilot).toBe(true);
    expect(sanitizeStoredConfig({ ...base, yolo: false })!.autopilot).toBe(false);
    expect(sanitizeStoredConfig({ ...base, yolo: true, autopilot: false })!.autopilot).toBe(false);
    expect(sanitizeStoredConfig({ ...base, yolo: false, autopilot: true })!.autopilot).toBe(false);
    expect(sanitizeStoredConfig({ ...base, kind: 'live', live: { rewardDelayAuto: false } })!.live!.rewardDelayAuto).toBe(false);
    expect(autopilotEnabled({ yolo: true })).toBe(true);
    expect(autopilotEnabled({ yolo: true, autopilot: false })).toBe(false);
    expect(autopilotEnabled({ yolo: false, autopilot: true })).toBe(false);
    expect(autopilotEnabled({ yolo: false })).toBe(false);
  });

  it('drafts created from chat run alone by default', async () => {
    const draft = await draftRun({ text: 'Build a status page for my project', workspace: '', kind: 'goal', settings, ollama: null, model: '' });
    expect(draft.config).toMatchObject({ yolo: true, autopilot: true, maxMinutes: null });
    expect(draft.reply).toMatch(/Autopilot on: runs alone/);
  });

  it('maps "keep learning code under rl/" to the policy folder of a live draft', async () => {
    expect(parsePolicyDir('Keep learning code under rl/ and never touch server.mjs')).toBe('rl');
    expect(parsePolicyDir('Policy code lives in `src/agents`.')).toBe('src/agents');
    expect(parsePolicyDir('learning code must live inside ./ml/policies/')).toBe('ml/policies');
    expect(parsePolicyDir('trade the desk profitably')).toBe('');
    expect(parsePolicyDir('learning code under ../elsewhere')).toBe('');
    const draft = await draftRun({
      text: 'Learn how to trade the paper desk at http://127.0.0.1:8787/api/state every 5 seconds. + profit, - loss. Keep learning code under rl/.',
      workspace: os.tmpdir(),
      kind: 'live',
      settings,
      ollama: null,
      model: '',
    });
    expect(draft.config.live?.policyDir).toBe('rl');
  });
});

describe('operator brief (§13.1.7 / §12.3)', () => {
  it('shows the autopilot state, the instruction impact table and the champion signals', () => {
    const run = liveRun();
    const now = 10_000_000;
    run.autopilotState = {
      retries: { setup: 2, 'improve:v3': 1 },
      nextRetryAt: now + 150_000,
      nextRetryReason: 'Setup failed: reward tests failed',
      lastSelfHealAt: now - 90_000,
      lastSelfHealText: 'The feed stalled — restarting the feed.',
      resumedOnBootAt: now - 600_000,
      fallbackBuilderModel: 'big-tool:latest',
      declaredRewardDelay: 12,
    };
    run.live!.championVersion = 2;
    run.live!.versions = [
      {
        version: 2,
        createdAt: now,
        status: 'champion',
        path: '.localclaude/live/policies/v2',
        sessionId: null,
        commit: null,
        approach: 'edge',
        summary: '',
        replayReward: 0.4,
        baselineReplayReward: 0.1,
        shadowReward: null,
        shadowSteps: 0,
        liveReward: null,
        liveSteps: 0,
        learnings: [],
        error: null,
        signalSummary: [
          { name: 'edge_pct', role: 'entry filter: only above 3%', weight: 0.7 },
          { name: 'momentum', role: 'direction agreement', weight: null },
        ],
      },
    ];
    run.appliedInstructions = [{ id: 'u1', text: 'Buy on 3% edges', appliedAt: now - 1000, appliedIn: 'Improvement cycle → v2', sinceVersion: 2 }];
    run.instructionImpact = [{ instructionId: 'u1', stepsSince: 312, tradesSince: 0, lastTradeAt: null }];
    const brief = buildRunBrief(run, { states: [], now });
    expect(brief).toContain('## Autopilot');
    expect(brief).toContain('- On — retries failed cycles');
    expect(brief).toContain('Failed attempts: setup ×2, improve:v3 ×1');
    expect(brief).toMatch(/Next retry in 3 min — Setup failed: reward tests failed/);
    expect(brief).toContain('Fallback builder model in use: `big-tool:latest` (configured: `builder:latest`)');
    expect(brief).toMatch(/Last self-heal 90 s ago: The feed stalled/);
    expect(brief).toMatch(/Resumed automatically after a restart 10 min ago/);
    expect(brief).toContain('Reward delay declared by the reward module: 12 steps (in use)');
    expect(brief).toContain('## Instruction impact');
    expect(brief).toContain('"Buy on 3% edges" — applied in Improvement cycle → v2 (since v2) — 312 steps since, 0 trades (none yet)');
    expect(brief).toContain('## Champion v2 — signals it trades on');
    expect(brief).toContain('edge_pct');
    expect(operatorInstructions(run)).toMatch(/The run is on AUTOPILOT/);

    run.instructionImpact = [{ instructionId: 'u1', stepsSince: 400, tradesSince: 2, lastTradeAt: now - 30_000 }];
    run.config.autopilot = false;
    run.config.live!.rewardDelayAuto = false;
    const off = buildRunBrief(run, { states: [], now });
    expect(off).toContain('- Off — the run pauses after a restart');
    expect(off).toContain('400 steps since, 2 trades (last 30 s ago)');
    expect(off).toContain('12 steps (not used — the configured 1 applies)');
    expect(operatorInstructions(run)).not.toMatch(/AUTOPILOT/);
  });
});
