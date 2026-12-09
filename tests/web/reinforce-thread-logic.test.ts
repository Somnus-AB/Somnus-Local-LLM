import { describe, expect, it, vi } from 'vitest';
import type { ReinforceRun } from '../../src/shared/protocol';
import type { RunThreadEntry } from '../../src/shared/reinforceThread';
import { statusText } from '../../src/web/components/messages/statusText';
import * as chat from '../../src/web/components/reinforce/chat/threadLogic';
import { config, goalRun, iteration, liveConfig, liveRun, liveState, version } from './reinforce-fixtures';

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

const user = (id: string, at: number, text: string, patch: Partial<Extract<RunThreadEntry, { kind: 'user' }>> = {}) =>
  ({ id, at, kind: 'user', text, appliedAt: null, appliedIn: null, ...patch }) as RunThreadEntry;

describe('thread', () => {
  it('reconstructs a thread for runs created before run chats', () => {
    const run = goalRun({
      status: 'completed',
      stopReason: 'Target reached',
      updatedAt: 9000,
      iterations: [iteration(0), iteration(1, { learnings: ['Run npm test first'] })],
    });
    const thread = chat.effectiveThread(run);
    expect(thread.map((e) => e.kind)).toEqual(['event', 'iteration', 'iteration', 'iteration', 'iteration', 'learnings', 'event']);
    expect(thread[thread.length - 1]).toMatchObject({ kind: 'event', event: 'completed', text: 'Target reached' });

    const live = chat.effectiveThread(liveRun({ thread: [] }));
    expect(live.filter((e) => e.kind === 'policy').map((e) => (e as { version: number }).version)).toEqual([1, 2, 3]);
  });

  it('renders one card per iteration at its finished entry and a thin row for its start', () => {
    const run = goalRun({
      iterations: [iteration(0), iteration(1, { plan: 'Add tests\nmore' }), iteration(2, { endedAt: null })],
      thread: [
        { id: 'e1', at: 1, kind: 'event', event: 'started', text: 'Run started' },
        { id: 'i1s', at: 2, kind: 'iteration', index: 1, stage: 'started' },
        user('u1', 3, 'Use dark mode'),
        { id: 'i1f', at: 4, kind: 'iteration', index: 1, stage: 'finished' },
        { id: 'i2s', at: 5, kind: 'iteration', index: 2, stage: 'started' },
        { id: 'l1', at: 6, kind: 'learnings', items: [] },
      ],
    });
    const items = chat.buildChatItems(run);
    expect(items.map((i) => i.kind)).toEqual(['event', 'event', 'user', 'iteration', 'iteration']);
    expect(items[1]).toMatchObject({ kind: 'event', text: 'Iteration #1 started · Add tests' });
    expect(items[3]).toMatchObject({ kind: 'iteration', index: 1, key: 'i1f' });
    expect(items[4]).toMatchObject({ kind: 'iteration', index: 2, key: 'i2s' });
    expect(items[0]).toMatchObject({ label: 'Started', tone: 'default' });
  });

  it('shows each policy version once, at its latest status', () => {
    const run = liveRun({
      thread: [
        { id: 'p1', at: 1, kind: 'policy', version: 3, status: 'candidate', text: 'v3 is a candidate' },
        { id: 'p2', at: 2, kind: 'policy', version: 3, status: 'rejected', text: 'v3 rejected (replay 0.1 vs 0.4)' },
      ],
    });
    const items = chat.buildChatItems(run);
    expect(items).toHaveLength(2);
    expect(items[0]).toMatchObject({ kind: 'event', text: 'v3 is a candidate' });
    expect(items[1]).toMatchObject({ kind: 'policy', version: 3, status: 'rejected' });
    expect((items[1] as { policy: unknown }).policy).toMatchObject({ version: 3 });
  });

  it('marks user messages applied, pending or answered', () => {
    const run = goalRun({
      pendingInstructions: [{ id: 'u2', text: 'Add a footer', at: 20 }],
      thread: [
        user('u1', 10, 'Use dark mode', { appliedAt: 15, appliedIn: 'Iteration 4' }),
        user('u2', 20, 'add a footer'),
        user('u3', 30, 'What is the score?'),
        { id: 'c3', at: 31, kind: 'coordinator', text: '72.5', replyTo: 'u3', configPatch: null, patchState: null },
        user('u4', 40, 'Stop using jQuery'),
        { id: 'c4', at: 41, kind: 'coordinator', text: '', replyTo: 'u4', configPatch: null, patchState: null, pending: true },
      ],
    });
    const states = chat
      .buildChatItems(run)
      .filter((i) => i.kind === 'user')
      .map((i) => (i as { state: chat.UserEntryState }).state);
    expect(states).toEqual(['applied', 'pending', null, 'pending']);
  });

  it('keeps unconfirmed outbox messages at the end and hides confirmed ones', () => {
    const now = 1_000_000;
    const outbox: chat.OutboxMessage[] = [
      { id: 'm1', text: 'add  tests', at: now, status: 'sending', error: null },
      { id: 'm2', text: 'add tests', at: now + 1, status: 'sending', error: null },
      { id: 'm3', text: 'failed one', at: now, status: 'failed', error: 'offline' },
    ];
    const thread = [user('u1', now + 5, 'add tests')];
    expect(chat.unconfirmedOutbox(outbox, thread).map((m) => m.id)).toEqual(['m2', 'm3']);
    const items = chat.buildChatItems(goalRun({ thread }), outbox);
    expect(items.slice(-2).map((i) => i.kind)).toEqual(['outbox', 'outbox']);
  });
});

describe('patches & settings rules', () => {
  it('describes proposals against the current config', () => {
    const cfg = config();
    const fields = chat.describePatch({ maxIterations: 12, maxMinutes: null, judgeModel: null }, cfg, true);
    expect(fields).toEqual([
      { key: 'maxIterations', label: 'Max iterations', from: '8', to: '12', unchanged: false },
      { key: 'maxMinutes', label: 'Time budget', from: 'no limit', to: 'no limit', unchanged: true },
      { key: 'judgeModel', label: 'Judge model', from: 'same as builder', to: 'same as builder', unchanged: true },
    ]);
    const live = liveRun().config;
    const liveFields = chat.describePatch({ live: { ...live.live!, intervalSeconds: 10 }, goal: 'x' }, live, false);
    // `goal` only mirrors the objective on LIVE runs, so it isn't listed twice.
    expect(liveFields.map((f) => f.key)).toEqual(['live.intervalSeconds']);
    expect(liveFields[0]).toMatchObject({ label: 'Interval', to: '10 s', from: null });
    expect(chat.patchKeys({ live: { ...live.live!, actionMode: 'live' } }, live)).toEqual(['live.actionMode']);
    expect(chat.patchEnablesLiveActions({ live: { ...live.live!, actionMode: 'live' } }, live)).toBe(true);
  });

  it('allows only hot fields while running and never workspace/feed/runtime after the draft', () => {
    expect(chat.fieldAvailability('draft', 'workspace').disabled).toBe(false);
    expect(chat.fieldAvailability('running', 'maxIterations').disabled).toBe(false);
    expect(chat.fieldAvailability('running', 'live.rewardRules').disabled).toBe(false);
    expect(chat.fieldAvailability('running', 'live.actionMode')).toEqual({ disabled: true, reason: 'Pause the run to change this' });
    expect(chat.fieldAvailability('paused', 'live.actionMode').disabled).toBe(false);
    expect(chat.fieldAvailability('paused', 'workspace')).toEqual({ disabled: true, reason: 'Needs a new run' });
    expect(chat.fieldAvailability('completed', 'live.feed').disabled).toBe(true);
    expect(chat.refusedKeys('running', ['goal', 'live.runtime', 'live.policyKind'])).toEqual(['live.runtime', 'live.policyKind']);
  });

  it('diffs edits and builds a PATCH with the merged LIVE config and mirrored goal', () => {
    const base = liveRun().config;
    const next = { ...base, maxMinutes: 30, live: { ...base.live!, objective: 'Predict better', intervalSeconds: 2 } };
    const edits = chat.diffEdits(base, next)!;
    expect(edits).toEqual({ config: { maxMinutes: 30 }, live: { objective: 'Predict better', intervalSeconds: 2 } });
    expect(chat.applyEdits(base, edits)).toEqual(next);
    const keys = chat.editedKeys(base, edits);
    expect(keys).toEqual(['maxMinutes', 'live.objective', 'live.intervalSeconds']);
    const patch = chat.buildConfigPatch(base, next, keys);
    expect(patch).toEqual({ maxMinutes: 30, live: { ...liveConfig(), objective: 'Predict better', intervalSeconds: 2 }, goal: 'Predict better' });
    expect(chat.diffEdits(base, { ...base })).toBeNull();
    expect(chat.editedKeys(base, { config: { maxMinutes: base.maxMinutes }, live: {} })).toEqual([]);
  });

  it('reports edit problems only for changed fields and what a draft still needs', () => {
    const cfg = config({ goal: '', workspace: '' });
    expect(chat.editIssues(cfg, ['maxIterations'], [])).toEqual([]);
    expect(chat.editIssues(cfg, ['goal'], [])).toEqual(['Describe the goal.']);
    expect(chat.draftIssues(cfg, [])).toEqual(['Describe the goal.', 'Choose a project folder.']);
    const live = liveRun().config;
    expect(chat.draftIssues(live, [])).toEqual([]);
    // §14.1: an empty rule list never blocks START (the run derives its rules); malformed rules still do.
    const incomplete = { ...live, workspace: '', live: { ...live.live!, rewardRules: [], feed: { kind: 'agent_built' as const, description: '' } } };
    expect(chat.draftIssues(incomplete, [])).toEqual(['Choose a project folder.', 'Describe where the data comes from.']);
    const malformed = { ...live, live: { ...live.live!, rewardRules: [{ id: 'r1', sign: '+' as const, description: ' ', weight: 1 }] } };
    expect(chat.draftIssues(malformed, [])).toEqual(['Describe every rule, or remove the empty one.']);
  });

  it('labels fields and formats values', () => {
    expect(chat.fieldLabel('live.learnEveryMinutes')).toBe('Learn every M minutes');
    expect(chat.formatFieldValue('live.maxPolicyVersions', null)).toBe('unlimited');
    expect(chat.formatFieldValue('yolo', true)).toBe('on');
    expect(chat.formatFieldValue('checks', config().checks)).toBe('1 · Judge “Meets the goal”');
    expect(chat.formatFieldValue('live.rewardRules', liveConfig().rewardRules)).toBe('+ direction right ×1');
  });
});

describe('controls, metrics & activity', () => {
  it('turns STOP into STOPPING and FORCE STOP after the grace period', () => {
    expect(chat.chatControls('draft', null, 0)).toMatchObject({ start: true, stop: null, remove: true });
    expect(chat.chatControls('running', null, 0)).toMatchObject({ pause: true, stop: 'stop', forceStop: true, remove: false });
    const request = { action: 'stop' as const, at: 1000 };
    expect(chat.chatControls('running', request, 2000)).toMatchObject({ stop: 'stopping', pause: false });
    expect(chat.chatControls('running', request, 1000 + chat.STOP_GRACE_MS)).toMatchObject({ stop: 'force' });
    expect(chat.chatControls('running', { action: 'pause', at: 1 }, 2)).toMatchObject({ pause: true, pausing: true });
    expect(chat.chatControls('paused', null, 0)).toMatchObject({ resume: true, stop: 'stop', forceStop: false });
    expect(chat.chatControls('failed', null, 0)).toMatchObject({ startAgain: true, stop: null });
  });

  it('summarizes goal metrics', () => {
    const run = goalRun({
      bestScore: 81,
      bestIteration: 2,
      iterations: [
        iteration(0, { score: { total: 40, results: [], judgeSummary: '', issues: [] } }),
        iteration(1, { score: { total: 81, results: [], judgeSummary: '', issues: [] }, delta: 41 }),
        iteration(2, { score: { total: 78.26, results: [], judgeSummary: '', issues: [] }, delta: -2.74 }),
        iteration(3, { endedAt: null }),
      ],
    });
    expect(chat.goalMetrics(run)).toEqual({
      best: '81',
      bestSub: '#2',
      last: '78.3',
      lastDelta: '−2.7',
      lastTone: 'down',
      iteration: 3,
      maxIterations: 8,
      target: '90',
      reached: false,
    });
  });

  it('draws sparklines with a zero line when the range crosses zero', () => {
    const { path, zeroY } = chat.sparkline([-1, 1], 102, 22);
    expect(path).toBe('M1 21 L101 1');
    expect(zeroY).toBe(11);
    expect(chat.sparkline([1], 100, 20).path).toBe('');
    expect(chat.sparkline(Array.from({ length: 1000 }, (_, i) => i), 100, 20, 50).path.split('L')).toHaveLength(51);
  });

  it('sums running spans of LIVE runs from lifecycle events', () => {
    const run = liveRun({
      status: 'running',
      thread: [
        { id: 'a', at: 1000, kind: 'event', event: 'started', text: '' },
        { id: 'b', at: 4000, kind: 'event', event: 'paused', text: '' },
        { id: 'c', at: 10_000, kind: 'event', event: 'resumed', text: '' },
      ],
    });
    expect(chat.runElapsedMs(run, 12_000)).toBe(5000);
  });

  it('describes what a running run is doing', () => {
    const run = goalRun({ phase: 'building', iterations: [iteration(0), iteration(5, { endedAt: null, sessionId: 's5' })] });
    const runtime = {
      sessionId: 's5',
      running: true,
      status: 'running_tool' as const,
      statusDetail: 'npm test',
      pendingPermission: null,
      pendingQuestion: null,
      startedAt: 1,
    };
    expect(chat.activityView(run, runtime)).toEqual({
      title: 'Building iteration 5',
      detail: statusText('running_tool', 'npm test', 0),
      sessionId: 's5',
      waiting: false,
      label: 'Iteration #5',
    });
    const waiting = chat.activityView(run, { ...runtime, pendingPermission: {} as never });
    expect(waiting).toMatchObject({ waiting: true, detail: 'Waiting for your approval' });
    expect(chat.activityView(goalRun({ status: 'paused' }), null)).toBeNull();

    const building = version(4, 'building');
    building.sessionId = 'b4';
    const live = liveRun({ phase: 'improving', live: liveState({ versions: [version(2, 'champion'), building] }) });
    expect(chat.activityView(live, null)).toMatchObject({ title: 'Improving · building policy v4', sessionId: 'b4' });
  });

  it('guesses the run kind from a description', () => {
    expect(chat.guessKind('Every 10 seconds read the price. + when right')).toBe('live');
    expect(chat.guessKind('Learn to route tickets, − when reassigned')).toBe('live');
    expect(chat.guessKind('Build a todo app with tests')).toBe('goal');
  });
});

it('never renders an empty chat for a partial run payload', () => {
  const run = { ...goalRun(), thread: [null, { id: 'x' }] } as unknown as ReinforceRun;
  expect(chat.buildChatItems(run).length).toBeGreaterThan(0);
});
