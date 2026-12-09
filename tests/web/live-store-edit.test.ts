import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { ReinforceRun, ServerEvent } from '../../src/shared/protocol';

const liveApiMock = vi.hoisted(() => ({
  create: vi.fn(),
  update: vi.fn(),
  learnNow: vi.fn(),
  promote: vi.fn(),
  rollback: vi.fn(),
  approveReward: vi.fn(),
  updateRules: vi.fn(),
  steps: vi.fn(),
  testFeed: vi.fn(),
  rewardSource: vi.fn(),
}));

const listeners = vi.hoisted(() => ({ events: [] as ((e: unknown) => void)[] }));

vi.mock('../../src/web/api/ws', () => ({
  socket: {
    connect: vi.fn(),
    send: vi.fn(),
    onEvent: vi.fn((cb: (e: unknown) => void) => {
      listeners.events.push(cb);
      return () => {
        listeners.events = listeners.events.filter((x) => x !== cb);
      };
    }),
    onStatus: vi.fn(() => () => {}),
    isConnected: vi.fn(() => true),
  },
}));
vi.mock('../../src/web/api/reinforceLiveApi', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../src/web/api/reinforceLiveApi')>()),
  reinforceLiveApi: liveApiMock,
}));
vi.mock('../../src/web/state/store', () => ({ useApp: { getState: () => ({ addToast: vi.fn() }) } }));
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

import { defaultLiveDraft, draftFromConfig, type LiveEditDraft } from '../../src/web/components/reinforce/live/liveLogic';
import { resetLiveStoreForTests, useLive } from '../../src/web/state/liveStore';
import { useReinforce } from '../../src/web/state/reinforceStore';

const INIT = { workspace: '', builderModel: 'm', effort: 'medium' as const, contextWindow: 32768 };

function liveRun(id: string, over: Partial<ReinforceRun> = {}): ReinforceRun {
  const config = { ...defaultLiveDraft(INIT) };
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
      live: { ...config.live, objective: 'g' },
    },
    status: 'paused',
    phase: 'paused',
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
      metrics: {
        steps: 0,
        totalReward: 0,
        meanReward: null,
        rollingReward: null,
        positiveRate: null,
        lastObservationAt: null,
        feedStatus: 'idle',
        feedError: null,
      },
      recentSteps: [],
      rewardSeries: [],
      rewardFunctionPath: null,
      rewardFunctionApproved: false,
      lastLearnAt: null,
      nextLearnAt: null,
      learning: false,
    },
    ...over,
  };
}

function editOf(run: ReinforceRun): LiveEditDraft {
  const base = draftFromConfig(run.config, INIT, { title: run.title });
  return { base, draft: base, baseKey: 'k' };
}

function emit(e: ServerEvent): void {
  for (const cb of [...listeners.events]) cb(e);
}

beforeEach(() => {
  resetLiveStoreForTests();
  useReinforce.setState({ runs: {} });
  listeners.events = [];
  for (const fn of Object.values(liveApiMock)) fn.mockReset();
  useLive.getState().init();
});

afterEach(() => {
  resetLiveStoreForTests();
});

describe('liveStore settings editing', () => {
  it('saves settings with PATCH and applies the returned run', async () => {
    const saved = liveRun('r1', { title: 'Renamed' });
    liveApiMock.update.mockResolvedValue(saved);
    const req = { title: 'Renamed', config: { live: { intervalSeconds: 2 } as never } };
    await expect(useLive.getState().saveRun('r1', req)).resolves.toBe(saved);
    expect(liveApiMock.update).toHaveBeenCalledWith('r1', req);
    expect(useReinforce.getState().runs.r1).toBe(saved);
    expect(useLive.getState().data.r1).toBeDefined();
  });

  it('rejects unexpected responses and passes server errors through', async () => {
    liveApiMock.update.mockResolvedValueOnce({ id: 'r1', config: { kind: 'goal' }, iterations: [] });
    await expect(useLive.getState().saveRun('r1', { title: 'x' })).rejects.toThrow('Unexpected response');
    liveApiMock.update.mockResolvedValueOnce(liveRun('other'));
    await expect(useLive.getState().saveRun('r1', { title: 'x' })).rejects.toThrow('Unexpected response');
    liveApiMock.update.mockRejectedValueOnce(new Error('Pause or stop the run before changing its settings.'));
    await expect(useLive.getState().saveRun('r1', { title: 'x' })).rejects.toThrow('Pause or stop');
    expect(useReinforce.getState().runs.r1).toBeUndefined();
  });

  it('tracks what the new-run draft was seeded from', () => {
    const a = defaultLiveDraft(INIT);
    const b = { ...a, title: 'b' };
    useLive.getState().setDraft(a, 'seed-1');
    expect(useLive.getState().draftSeed).toBe('seed-1');
    useLive.getState().setDraft(b);
    expect(useLive.getState()).toMatchObject({ draft: b, draftSeed: 'seed-1' });
    useLive.getState().setDraft(b, null);
    expect(useLive.getState().draftSeed).toBeNull();
    useLive.getState().setDraft(a, 'seed-2');
    useLive.getState().setDraft(null);
    expect(useLive.getState()).toMatchObject({ draft: null, draftSeed: null });
  });

  it('keeps edit forms per run and forgets them when the run is deleted', () => {
    const edit = editOf(liveRun('r1'));
    useLive.getState().setEditDraft('r1', edit);
    useLive.getState().setEditDraft('r2', editOf(liveRun('r2')));
    const before = useLive.getState().editDrafts;
    useLive.getState().setEditDraft('r1', edit);
    expect(useLive.getState().editDrafts).toBe(before);

    useLive.getState().setEditDraft('r2', null);
    expect(Object.keys(useLive.getState().editDrafts)).toEqual(['r1']);

    emit({ type: 'reinforce_deleted', runId: 'r1' });
    expect(useLive.getState().editDrafts).toEqual({});
  });
});
