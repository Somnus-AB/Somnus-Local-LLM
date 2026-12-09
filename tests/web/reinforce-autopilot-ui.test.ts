import { describe, expect, it, vi } from 'vitest';
import type { AutopilotState, LivePolicyVersion, SignalSummaryEntry } from '../../src/shared/reinforce';
import type { AppliedInstruction, InstructionImpact } from '../../src/shared/reinforceThread';
import * as auto from '../../src/web/components/reinforce/chat/autopilotLogic';
import * as chat from '../../src/web/components/reinforce/chat/threadLogic';
import * as live from '../../src/web/components/reinforce/live/liveLogic';
import * as signals from '../../src/web/components/reinforce/live/signalsView';
import * as logic from '../../src/web/components/reinforce/reinforceLogic';
import { config, goalRun, liveConfig, liveRun, liveState, step, version } from './reinforce-fixtures';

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

function autopilotState(patch: Partial<AutopilotState> = {}): AutopilotState {
  return {
    retries: {},
    nextRetryAt: null,
    nextRetryReason: null,
    lastSelfHealAt: null,
    lastSelfHealText: null,
    resumedOnBootAt: null,
    fallbackBuilderModel: null,
    declaredRewardDelay: null,
    ...patch,
  };
}

const NOW = 1_700_000_000_000;

describe('autopilot config patches', () => {
  it('turns YOLO on with autopilot and autopilot off with YOLO', () => {
    expect(auto.autopilotOn(config())).toBe(false);
    expect(auto.autopilotOn(config({ autopilot: true }))).toBe(true);
    expect(auto.autopilotPatch(true)).toEqual({ autopilot: true, yolo: true });
    expect(auto.autopilotPatch(false)).toEqual({ autopilot: false });
    expect(auto.yoloPatch(config({ autopilot: true }), false)).toEqual({ yolo: false, autopilot: false });
    expect(auto.yoloPatch(config(), false)).toEqual({ yolo: false });
    expect(auto.yoloPatch(config({ autopilot: true }), true)).toEqual({ yolo: true });
  });

  it('defaults new runs to autopilot and keeps the field through normalization', () => {
    expect(logic.defaultReinforceConfig(null, []).autopilot).toBe(true);
    expect(logic.normalizeConfig(config({ autopilot: true })).autopilot).toBe(true);
    expect(logic.normalizeConfig(config({ autopilot: true, yolo: false })).autopilot).toBe(false);
    expect('autopilot' in logic.normalizeConfig(config())).toBe(false);
    expect(chat.fieldLabel('autopilot')).toBe('Autopilot');
    expect(chat.fieldLabel('live.rewardDelayAuto')).toBe('Reward delay from reward module');
    expect(chat.isHotField('autopilot')).toBe(true);
    expect(chat.isHotField('live.rewardDelayAuto')).toBe(true);
  });

  it('keeps the LIVE wizard draft consistent and writes autopilot + rewardDelayAuto into the config', () => {
    const init = { workspace: 'C:\\work\\desk', builderModel: 'qwen3.6:latest', effort: 'medium' as const, contextWindow: 32768 };
    let draft = live.defaultLiveDraft(init);
    expect(draft.autopilot).toBe(true);
    expect(draft.live.rewardDelayAuto).toBe(true);
    draft = live.patchAutonomy(draft, { yolo: false });
    expect(draft).toMatchObject({ yolo: false, autopilot: false });
    draft = live.patchAutonomy(draft, { autopilot: true });
    expect(draft).toMatchObject({ yolo: true, autopilot: true });
    expect(live.patchAutonomy(draft, { autopilot: true })).toBe(draft);

    draft = live.patchLive(draft, { objective: 'trade the paper desk', rewardRules: [{ id: 'r1', sign: '+', description: 'won', weight: 1 }], rewardDelayAuto: false });
    draft = live.patchFeed(draft, 'poll_command', { command: 'python feed.py' });
    const cfg = live.buildLiveReinforceConfig(draft);
    expect(cfg.autopilot).toBe(true);
    expect(cfg.live?.rewardDelayAuto).toBe(false);
    expect(live.buildLiveReinforceConfig({ ...draft, yolo: false }).autopilot).toBe(false);

    // Editing an existing run shows what the config says: no field = off; the PATCH diff lists Autopilot.
    const base = live.draftFromConfig(liveRun().config, init);
    expect(base.autopilot).toBe(false);
    const on = live.draftFromConfig({ ...liveRun().config, autopilot: true }, init);
    expect(on.autopilot).toBe(true);
    const patch = live.buildLivePatch(base, { ...base, autopilot: true });
    expect(patch.changed).toContain('Autopilot');
    expect(patch.request.config?.autopilot).toBe(true);
  });
});

describe('countdowns & the metrics strip', () => {
  it('formats countdowns and short elapsed times', () => {
    expect(auto.formatCountdown(160_000)).toBe('2:40');
    expect(auto.formatCountdown(4_200)).toBe('0:05');
    expect(auto.formatCountdown(3_723_000)).toBe('1:02:03');
    expect(auto.formatCountdown(-5_000)).toBe('0:00');
    expect(auto.formatCountdown(Number.NaN)).toBe('0:00');
    expect(auto.shortAgo(NOW - 12_000, NOW)).toBe('12S');
    expect(auto.shortAgo(NOW - 3 * 60_000, NOW)).toBe('3M');
    expect(auto.shortAgo(NOW - 5 * 3_600_000, NOW)).toBe('5H');
  });

  it('shows RETRY IN, SELF-HEALED, RESUMED, ON and OFF', () => {
    const run = liveRun({ config: config({ kind: 'live', live: liveConfig(), autopilot: true }) });
    const retrying = { ...run, autopilotState: autopilotState({ nextRetryAt: NOW + 160_000, nextRetryReason: 'builder crashed', retries: { setup: 2 } }) };
    expect(auto.autopilotStrip(retrying, NOW)).toMatchObject({ state: 'retry', value: 'RETRY IN 2:40', sub: 'builder crashed', tone: 'warning' });
    expect(auto.autopilotStrip({ ...retrying, autopilotState: autopilotState({ nextRetryAt: NOW - 500, retries: { setup: 1 } }) }, NOW)).toMatchObject({
      state: 'retry',
      value: 'RETRY NOW',
      sub: 'after 1 failed attempt',
    });
    // A retry that is long overdue is stale bookkeeping, not a countdown.
    expect(auto.autopilotStrip({ ...retrying, autopilotState: autopilotState({ nextRetryAt: NOW - auto.RETRY_OVERDUE_MS - 1 }) }, NOW).state).toBe('on');
    expect(auto.pendingRetry({ ...retrying, status: 'paused' }, NOW)).toBeNull();

    const healed = { ...run, autopilotState: autopilotState({ lastSelfHealAt: NOW - 3 * 60_000, lastSelfHealText: 'feed restarted' }) };
    expect(auto.autopilotStrip(healed, NOW)).toMatchObject({ state: 'healed', value: 'SELF-HEALED 3M AGO', sub: 'feed restarted', tone: 'up' });
    expect(auto.autopilotStrip({ ...healed, autopilotState: autopilotState({ lastSelfHealAt: NOW - auto.RECENT_AUTOPILOT_MS }) }, NOW).state).toBe('on');

    const resumed = { ...run, autopilotState: autopilotState({ resumedOnBootAt: NOW - 45_000 }) };
    expect(auto.autopilotStrip(resumed, NOW)).toMatchObject({ state: 'resumed', value: 'RESUMED 45S AGO' });

    const fallback = { ...run, autopilotState: autopilotState({ fallbackBuilderModel: 'qwen3:8b' }) };
    expect(auto.autopilotStrip(fallback, NOW)).toMatchObject({ state: 'on', value: 'ON', sub: 'builder → qwen3:8b', tone: 'up' });
    expect(auto.autopilotStrip({ ...run, status: 'paused' }, NOW)).toMatchObject({ state: 'on', tone: null });
    expect(auto.autopilotStrip(liveRun(), NOW)).toMatchObject({ state: 'off', value: 'OFF', sub: 'pauses on failures', tone: null });
  });

  it('counts consecutive failures from the per-stage retry counters', () => {
    expect(auto.retryFailures(autopilotState({ retries: { setup: 2, 'improve:v4': 1 } }))).toBe(2);
    expect(auto.retryFailures(null)).toBe(0);
  });
});

describe('autopilot thread events', () => {
  it('labels auto_resumed / retry / self_heal distinctly and counts down the latest retry', () => {
    expect(auto.isAutopilotEvent('retry')).toBe(true);
    expect(auto.isAutopilotEvent('paused')).toBe(false);
    expect(chat.EVENT_LABELS.self_heal).toBe('Self-healed');
    expect(chat.eventTone('retry')).toBe('warning');
    expect(chat.eventTone('auto_resumed')).toBe('success');

    const retry = auto.autopilotEventView('retry', 'Setup failed: no policy.py after 3 nudges', NOW + 160_000, NOW);
    expect(retry).toMatchObject({ kind: 'retry', label: 'Retry', text: 'Setup failed: no policy.py after 3 nudges', countdown: '2:40', tone: 'warning' });
    expect(retry.dueText).toMatch(/^next attempt /);
    expect(auto.autopilotEventView('retry', 'x', NOW + 500, NOW).countdown).toBe('now');
    // Older retry rows (no nextRetryAt) and non-retry events never count down.
    expect(auto.autopilotEventView('retry', 'x', null, NOW).countdown).toBeNull();
    expect(auto.autopilotEventView('self_heal', 'Feed restarted after a 2 min stall', NOW + 60_000, NOW)).toMatchObject({
      label: 'Self-healed',
      countdown: null,
      tone: 'success',
    });
    // The event text that only repeats the label is dropped.
    expect(auto.autopilotEventView('auto_resumed', 'Resumed after restart', null, NOW).text).toBe('');

    const run = liveRun({
      thread: [
        { id: 'r1', at: 1, kind: 'event', event: 'retry', text: 'first' },
        { id: 'h1', at: 2, kind: 'event', event: 'self_heal', text: 'feed restarted' },
        { id: 'r2', at: 3, kind: 'event', event: 'retry', text: 'second' },
      ],
    });
    const items = chat.buildChatItems(run);
    expect(items.map((i) => (i.kind === 'event' ? i.event : i.kind))).toEqual(['retry', 'self_heal', 'retry']);
    expect(items[0]).toMatchObject({ label: 'Retry', tone: 'warning' });
  });
});

describe('instruction impact line', () => {
  const applied: AppliedInstruction = { id: 'u1', text: 'Buy when the edge is above 3%', appliedAt: 5000, appliedIn: 'Improvement cycle → v4', sinceVersion: 4 };

  it('says "0 trades since" and flips to ✓ once the champion traded', () => {
    expect(auto.instructionImpactView(applied, { instructionId: 'u1', stepsSince: 312, tradesSince: 0, lastTradeAt: null })).toMatchObject({
      text: 'Applied in v4 · 0 trades since (312 steps)',
      traded: false,
      sinceVersion: 4,
    });
    expect(auto.instructionImpactView(applied, { instructionId: 'u1', stepsSince: 1204, tradesSince: 1, lastTradeAt: 9000 })).toMatchObject({
      text: 'Applied in v4 · ✓ 1 trade since (1,204 steps)',
      traded: true,
      lastTradeAt: 9000,
    });
    expect(auto.instructionImpactView(applied, { instructionId: 'u1', stepsSince: 40, tradesSince: 3, lastTradeAt: 9000 }).text).toBe(
      'Applied in v4 · ✓ 3 trades since (40 steps)',
    );
    // Goal runs have no version anchor and no counters.
    expect(auto.instructionImpactView({ ...applied, sinceVersion: null, appliedIn: 'Iteration 4' }, null).text).toBe('Applied in Iteration 4');
  });

  it('finds the tracked instruction by id, else by text and time', () => {
    const impact: InstructionImpact = { instructionId: 'u1', stepsSince: 10, tradesSince: 0, lastTradeAt: null };
    const run = liveRun({ appliedInstructions: [applied], instructionImpact: [impact] });
    expect(auto.appliedInstructionFor(run, { id: 'u1', text: 'x', at: 1, appliedAt: 5000 })).toBe(applied);
    expect(auto.appliedInstructionFor(run, { id: 'other', text: ' buy when the   edge is above 3% ', at: 4000, appliedAt: 5000 })).toBe(applied);
    expect(auto.appliedInstructionFor(run, { id: 'other', text: 'something else', at: 4000, appliedAt: 5000 })).toBeNull();
    expect(auto.impactFor(run, 'u1')).toBe(impact);
    expect(auto.impactFor(run, 'nope')).toBeNull();
    expect(auto.appliedInstructionFor(goalRun(), { id: 'u1', text: 'x', at: 1, appliedAt: null })).toBeNull();
  });
});

describe('decision signals in the step stream', () => {
  it('carries reasoning and signals through the wire validation and merges', () => {
    const raw = { ...step(7, null), reasoning: '  Up edge 4.2% clears the 3% threshold,\n momentum agrees ', signals: { edge_pct: 4.2, threshold_pct: 3, momentum: 'up', ok: true, nested: { x: 1 }, bad: Number.NaN } };
    const parsed = live.toLiveStep(raw)!;
    expect(parsed.reasoning).toBe('Up edge 4.2% clears the 3% threshold, momentum agrees');
    expect(parsed.signals).toEqual({ edge_pct: 4.2, threshold_pct: 3, momentum: 'up', ok: true });
    // Older logs have neither field and stay plain steps.
    const plain = live.toLiveStep(step(1, 0.5))!;
    expect('reasoning' in plain).toBe(false);
    expect('signals' in plain).toBe(false);

    const merged = live.mergeSteps([], [raw]);
    const rewarded = live.mergeSteps(merged, [step(7, 1)]);
    expect(rewarded[0]).toMatchObject({ reward: 1, reasoning: parsed.reasoning, signals: parsed.signals });
    expect(live.mergeSteps(rewarded, [{ ...step(7, 1), reasoning: parsed.reasoning, signals: parsed.signals }])).toBe(rewarded);
    expect(live.mergeSteps(rewarded, [{ ...step(7, 1), reasoning: 'changed my mind' }])[0].reasoning).toBe('changed my mind');
  });

  it('formats a signals table with numbers, ✓/✗ booleans and threshold crossings marked', () => {
    const rows = live.signalRows({ edge_pct: 4.2, threshold_pct: 3, momentum: 'up', book_imbalance: 0.18, confident: true, flat: false, size: 1500, max_size: 1000, down_edge: 1.1 });
    const byKey = Object.fromEntries(rows.map((r) => [r.key, r]));
    expect(byKey.edge_pct).toMatchObject({ value: '4.2', kind: 'number', crossed: true, thresholdKey: 'threshold_pct' });
    expect(byKey.down_edge).toMatchObject({ value: '1.1', crossed: false });
    expect(byKey.threshold_pct).toMatchObject({ value: '3', crossed: false, thresholdKey: null });
    expect(byKey.momentum).toMatchObject({ value: 'up', kind: 'string', crossed: false });
    expect(byKey.confident).toMatchObject({ value: '✓', kind: 'boolean' });
    expect(byKey.flat).toMatchObject({ value: '✗', kind: 'boolean' });
    expect(byKey.size).toMatchObject({ value: '1,500', crossed: true, thresholdKey: 'max_size' });
    expect(byKey.book_imbalance).toMatchObject({ value: '0.18', crossed: false });
    expect(live.signalRows(null)).toEqual([]);
    // A bare "threshold" applies to every plain numeric signal.
    expect(live.signalRows({ score: 0.9, threshold: 0.5, other: 0.2 }).map((r) => r.crossed)).toEqual([true, false, false]);
    expect(live.formatSignalValue(-0.000123)).toBe('−0.000123');
    expect(live.formatSignalValue(123456)).toBe('123,456');
    expect(live.formatSignalValue(12.3456)).toBe('12.35');
  });

  it('filters trades by the action object the policy returned', () => {
    const traded = { ...step(3, 1), action: { side: 'buy', amount: 5, traded: true } };
    const held = { ...step(4, 0), action: { side: 'hold', traded: false } };
    expect(live.stepTraded(traded)).toBe(true);
    expect(live.stepTraded(held)).toBe(false);
    expect(live.stepTraded(step(5, 0))).toBe(false);
    expect(live.filterSteps([traded, held, step(5, 0)], 'trades').map((s) => s.seq)).toEqual([3]);
  });
});

describe('policy version signal summaries', () => {
  const sig = (name: string, role = '', weight: number | null = null): SignalSummaryEntry => ({ name, role, weight });
  const v = (n: number, status: LivePolicyVersion['status'], signalSummary: SignalSummaryEntry[] | null | undefined) => ({
    ...version(n, status),
    ...(signalSummary === undefined ? {} : { signalSummary }),
  });

  it('renders "What changed" between consecutive versions, including null summaries', () => {
    const v1 = v(1, 'retired', [sig('edge_pct', 'entry filter', 0.6), sig('momentum', 'confirmation', 0.4)]);
    const v2 = v(2, 'champion', [sig('edge_pct', 'entry filter', 0.7), sig('book_imbalance', 'size', 0.3)]);
    const v3 = v(3, 'rejected', null);
    const v4 = v(4, 'candidate', undefined);
    const versions = [v4, v3, v2, v1];

    expect(signals.versionChange(versions, v1)).toBeNull();
    const c2 = signals.versionChange(versions, v2)!;
    expect(c2).toMatchObject({ fromVersion: 1, known: true, same: false });
    expect(c2.lines.join(' ')).toMatch(/Added book_imbalance/);
    expect(c2.lines.join(' ')).toMatch(/Dropped momentum/);
    expect(c2.lines.join(' ')).toMatch(/Re-weighted edge_pct/);

    // A rejected version without a summary is still explained against the champion.
    const c3 = signals.versionChange(versions, v3)!;
    expect(c3).toMatchObject({ fromVersion: 2, known: true, same: false });
    expect(c3.lines).toHaveLength(1);
    expect(c3.lines[0]).toMatch(/No signal summary for this version/);

    // Neither side reported anything: nothing to compare.
    expect(signals.versionChange(versions, v4)).toEqual({ fromVersion: 3, lines: [], known: false, same: false });

    // First summary ever, and an unchanged one.
    expect(signals.versionChange([v3, v4], v4)).toEqual({ fromVersion: 3, lines: [], known: false, same: false });
    const v5 = v(5, 'candidate', [sig('edge_pct', 'entry filter', 0.7), sig('book_imbalance', 'size', 0.3)]);
    expect(signals.versionChange([v5, v4], v5)!.lines[0]).toMatch(/first time/);
    expect(signals.versionChange([v5, v2], v5)).toMatchObject({ fromVersion: 2, lines: [], known: true, same: true });
  });

  it('cleans summary entries and labels weights', () => {
    expect(signals.summaryEntries(null)).toEqual([]);
    expect(signals.summaryEntries([sig('  edge_pct ', ' filter ', 0.6), { name: '', role: 'x', weight: 1 }, sig('edge_pct', 'dup', 1)])).toEqual([
      { name: 'edge_pct', role: 'filter', weight: 0.6 },
    ]);
    expect(signals.signalWeightLabel(0.6)).toBe('×0.6');
    expect(signals.signalWeightLabel(null)).toBe('');
    expect(signals.previousVersion([version(3, 'rejected'), version(1, 'retired')], version(3, 'rejected'))?.version).toBe(1);
  });

  it('keeps the champion summary on the run state fixture untouched', () => {
    const state = liveState();
    expect(state.versions.every((x) => x.signalSummary === undefined)).toBe(true);
  });
});
