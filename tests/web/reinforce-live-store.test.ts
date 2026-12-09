import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { ReinforceRun, ServerEvent } from '../../src/shared/protocol';
import type { LiveRunState, LiveStep } from '../../src/shared/reinforce';

const liveApiMock = vi.hoisted(() => ({
  create: vi.fn(),
  learnNow: vi.fn(),
  promote: vi.fn(),
  rollback: vi.fn(),
  approveReward: vi.fn(),
  updateRules: vi.fn(),
  steps: vi.fn(),
  testFeed: vi.fn(),
  rewardSource: vi.fn(),
}));

const socketState = vi.hoisted(() => ({
  eventListeners: [] as ((e: unknown) => void)[],
  statusListeners: [] as ((connected: boolean) => void)[],
}));

const socketMock = vi.hoisted(() => ({
  connect: vi.fn(),
  send: vi.fn(),
  onEvent: vi.fn((cb: (e: unknown) => void) => {
    socketState.eventListeners.push(cb);
    return () => {
      socketState.eventListeners = socketState.eventListeners.filter((x) => x !== cb);
    };
  }),
  onStatus: vi.fn((cb: (connected: boolean) => void) => {
    socketState.statusListeners.push(cb);
    return () => {
      socketState.statusListeners = socketState.statusListeners.filter((x) => x !== cb);
    };
  }),
  isConnected: vi.fn(() => true),
}));

const toastMock = vi.hoisted(() => vi.fn());

vi.mock('../../src/web/api/ws', () => ({ socket: socketMock }));
vi.mock('../../src/web/api/reinforceLiveApi', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../src/web/api/reinforceLiveApi')>()),
  reinforceLiveApi: liveApiMock,
}));
vi.mock('../../src/web/state/store', () => ({ useApp: { getState: () => ({ addToast: toastMock }) } }));
vi.mock('../../src/web/state/reinforceStore', async () => {
  const { create } = await import('zustand');
  const useReinforce = create<{ runs: Record<string, ReinforceRun>; init: () => Promise<void>; loadRun: () => Promise<null> }>()(() => ({
    runs: {},
    init: async () => {},
    loadRun: async () => null,
  }));
  return {
    useReinforce,
    applyRun: (run: ReinforceRun) => useReinforce.setState((s) => ({ runs: { ...s.runs, [run.id]: run } })),
  };
});

import { resetLiveStoreForTests, selectLiveData, useLive } from '../../src/web/state/liveStore';
import { applyRun, useReinforce } from '../../src/web/state/reinforceStore';

function emit(e: ServerEvent): void {
  for (const cb of [...socketState.eventListeners]) cb(e);
}

function step(seq: number, reward: number | null, extra: Partial<LiveStep> = {}): LiveStep {
  return {
    seq,
    at: 1000 + seq,
    observation: { v: seq },
    action: 'a',
    reward,
    breakdown: [],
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

function liveRun(id: string, live: Partial<LiveRunState> = {}, over: Partial<ReinforceRun> = {}): ReinforceRun {
  return {
    id,
    title: id,
    createdAt: 1,
    updatedAt: 2,
    config: {
      kind: 'live',
      goal: 'g',
      workspace: 'C:\\w',
      successCriteria: '',
      checks: [],
      appStartCommand: null,
      appUrl: null,
      appReadyPattern: null,
      builderModel: 'm',
      judgeModel: null,
      effort: 'medium',
      contextWindow: 32768,
      maxIterations: 100,
      maxMinutes: null,
      targetScore: 90,
      patience: 3,
      stepsPerIteration: 40,
      yolo: true,
      keepBest: true,
      live: null,
    },
    status: 'running',
    phase: 'live',
    phaseDetail: null,
    branch: null,
    iterations: [],
    bestIteration: null,
    bestScore: null,
    learnings: [],
    stopReason: null,
    live: {
      championVersion: 1,
      challengerVersion: null,
      versions: [],
      metrics: metrics(0),
      recentSteps: [],
      rewardSeries: [],
      rewardFunctionPath: null,
      rewardFunctionApproved: false,
      lastLearnAt: null,
      nextLearnAt: null,
      learning: false,
      ...live,
    },
    ...over,
  };
}

beforeEach(() => {
  resetLiveStoreForTests();
  useReinforce.setState({ runs: {} });
  socketState.eventListeners = [];
  socketState.statusListeners = [];
  for (const fn of Object.values(liveApiMock)) fn.mockReset();
  toastMock.mockReset();
  useLive.getState().init();
});

afterEach(() => {
  resetLiveStoreForTests();
});

describe('liveStore events', () => {
  it('ingests reinforce_live_steps batches with metrics and extends the reward series', () => {
    emit({ type: 'reinforce_live_steps', runId: 'r1', steps: [step(1, null), step(2, null)], metrics: metrics(2) });
    emit({ type: 'reinforce_live_steps', runId: 'r1', steps: [step(1, 2)], metrics: metrics(3, { rollingReward: 2 }) });
    const data = selectLiveData('r1')(useLive.getState());
    expect(data.steps.map((s) => [s.seq, s.reward])).toEqual([
      [1, 2],
      [2, null],
    ]);
    expect(data.metrics?.steps).toBe(3);
    expect(data.series.map((p) => [p.seq, p.reward, p.rolling])).toEqual([[1, 2, 2]]);
    expect(data.lastBatchAt).not.toBeNull();
  });

  it('keeps references stable for unchanged batches and returns a shared empty object for unknown runs', () => {
    emit({ type: 'reinforce_live_steps', runId: 'r1', steps: [step(1, 1)], metrics: metrics(1) });
    const before = useLive.getState().data.r1;
    emit({ type: 'reinforce_live_steps', runId: 'r1', steps: [step(1, 1)], metrics: metrics(1) });
    expect(useLive.getState().data.r1).toBe(before);
    expect(selectLiveData('nope')(useLive.getState())).toBe(selectLiveData('other')(useLive.getState()));
  });

  it('merges run snapshots from the reinforce store and ignores stale metrics', () => {
    emit({ type: 'reinforce_live_steps', runId: 'r1', steps: [step(5, 1)], metrics: metrics(5) });
    applyRun(
      liveRun('r1', {
        metrics: metrics(4, { feedStatus: 'idle' }),
        recentSteps: [step(3, -1), step(4, 1)],
        rewardSeries: [
          { at: 1, seq: 3, reward: -1, rolling: -1, version: 1 },
          { at: 2, seq: 4, reward: 1, rolling: 0, version: 1 },
        ],
      }),
    );
    const data = useLive.getState().data.r1;
    expect(data.steps.map((s) => s.seq)).toEqual([3, 4, 5]);
    expect(data.metrics?.steps).toBe(5);
    expect(data.metrics?.feedStatus).toBe('running');
    expect(data.seriesBase.map((p) => p.seq)).toEqual([3, 4]);
    expect(data.series.map((p) => p.seq)).toEqual([3, 4, 5]);
  });

  it('ignores goal runs and forgets deleted runs', () => {
    applyRun({ ...liveRun('g1'), config: { ...liveRun('g1').config, kind: 'goal' } });
    expect(useLive.getState().data.g1).toBeUndefined();
    emit({ type: 'reinforce_live_steps', runId: 'r1', steps: [step(1, 1)], metrics: metrics(1) });
    emit({ type: 'reinforce_deleted', runId: 'r1' });
    expect(useLive.getState().data.r1).toBeUndefined();
    emit({ type: 'reinforce_live_steps', runId: 'r1', steps: [step(2, 1)], metrics: metrics(2) });
    expect(useLive.getState().data.r1).toBeUndefined();
  });
});

describe('liveStore history paging', () => {
  it('guesses the newest page from the metrics and corrects the offset with the real total', async () => {
    emit({ type: 'reinforce_live_steps', runId: 'r1', steps: [step(1, 1)], metrics: metrics(120) });
    liveApiMock.steps.mockImplementation(async (_id: string, offset: number, limit: number) => ({
      offset,
      limit,
      total: 130,
      steps: Array.from({ length: limit }, (_, i) => step(offset + limit - i, 1)),
    }));
    await useLive.getState().loadHistory('r1', 0);
    expect(liveApiMock.steps.mock.calls.map((c) => [c[1], c[2]])).toEqual([
      [70, 50],
      [80, 50],
    ]);
    const h = useLive.getState().history.r1;
    expect(h).toMatchObject({ pageIndex: 0, offset: 80, limit: 50, total: 130, loading: false, error: null });
    expect(h.steps[0].seq).toBeLessThan(h.steps[h.steps.length - 1].seq);

    liveApiMock.steps.mockClear();
    await useLive.getState().loadHistory('r1', 9);
    expect(liveApiMock.steps.mock.calls.map((c) => [c[1], c[2]])).toEqual([
      [0, 1],
      [0, 30],
    ]);
    expect(useLive.getState().history.r1.pageIndex).toBe(2);

    useLive.getState().closeHistory('r1');
    expect(useLive.getState().history.r1).toBeUndefined();
  });

  it('records history errors', async () => {
    liveApiMock.steps.mockRejectedValue(new Error('boom'));
    await useLive.getState().loadHistory('r1', 0);
    expect(useLive.getState().history.r1).toMatchObject({ loading: false, error: 'boom' });
  });
});

describe('liveStore actions', () => {
  it('promotes a version, applies the returned run and toasts', async () => {
    const updated = liveRun('r1', { championVersion: 3 });
    liveApiMock.promote.mockResolvedValue(updated);
    const pending = useLive.getState().promote('r1', 3);
    expect(useLive.getState().busy.r1).toBe('promote');
    await expect(pending).resolves.toBe(true);
    expect(liveApiMock.promote).toHaveBeenCalledWith('r1', 3);
    expect(useReinforce.getState().runs.r1).toBe(updated);
    expect(useLive.getState().busy.r1).toBeUndefined();
    expect(toastMock).toHaveBeenCalledWith('success', 'V3 is the champion now.');
  });

  it('refuses concurrent actions and reports failures', async () => {
    let resolve: (run: ReinforceRun) => void = () => {};
    liveApiMock.learnNow.mockReturnValue(new Promise<ReinforceRun>((r) => (resolve = r)));
    const first = useLive.getState().learnNow('r1');
    await expect(useLive.getState().approveReward('r1')).resolves.toBe(false);
    resolve(liveRun('r1'));
    await expect(first).resolves.toBe(true);

    liveApiMock.updateRules.mockRejectedValue(new Error('Rules are invalid'));
    await expect(useLive.getState().updateRules('r1', [])).resolves.toBe(false);
    expect(toastMock).toHaveBeenLastCalledWith('error', "Couldn't save the reward rules: Rules are invalid");
  });

  it('sanitizes test feed results and validates created runs', async () => {
    liveApiMock.testFeed.mockResolvedValue({ ok: true, observations: [1, 2, 3, 4], error: '', elapsedMs: 'x' });
    await expect(useLive.getState().testFeed({ feed: { kind: 'poll_command', command: 'x' }, workspace: 'C:\\w' })).resolves.toEqual({
      ok: true,
      observations: [1, 2, 3],
      error: null,
      elapsedMs: 0,
    });

    liveApiMock.create.mockResolvedValue({ id: 'x', config: { kind: 'goal' }, iterations: [] });
    await expect(useLive.getState().createRun({ config: liveRun('x').config })).rejects.toThrow('Unexpected response');

    const created = liveRun('r9', { recentSteps: [step(1, 1)] });
    liveApiMock.create.mockResolvedValue(created);
    await expect(useLive.getState().createRun({ config: created.config, start: true })).resolves.toBe(created);
    expect(useReinforce.getState().runs.r9).toBe(created);
    expect(useLive.getState().data.r9.steps).toHaveLength(1);
  });

  it('keeps the wizard draft', () => {
    expect(useLive.getState().draft).toBeNull();
    useLive.getState().setDraft(null);
    expect(useLive.getState().draft).toBeNull();
  });
});
