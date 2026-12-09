import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { DataCollector } from '../../src/shared/collector';
import type { DatasetInfo } from '../../src/shared/training';

const apiMock = vi.hoisted(() => ({
  getEnv: vi.fn(),
  listDatasets: vi.fn(),
  listJobs: vi.fn(),
  getDataset: vi.fn(),
  deleteDataset: vi.fn(),
  getJob: vi.fn(),
  listCollectors: vi.fn(),
  createCollector: vi.fn(),
  getCollector: vi.fn(),
  updateCollector: vi.fn(),
  approveCollector: vi.fn(),
  runCollector: vi.fn(),
  stopCollector: vi.fn(),
  reviseCollector: vi.fn(),
  deleteCollector: vi.fn(),
  getCollectorSession: vi.fn(),
}));

const socketMock = vi.hoisted(() => ({
  onEvent: vi.fn(() => () => {}),
  onStatus: vi.fn(() => () => {}),
  send: vi.fn(),
  isConnected: vi.fn(() => true),
}));

const appMock = vi.hoisted(() => ({
  toasts: [] as { level: string; message: string }[],
  openTrainViewCalls: [] as { view: string; id: string | null }[],
}));

vi.mock('../../src/web/api/trainingApi', () => ({ trainingApi: apiMock }));
vi.mock('../../src/web/api/ws', () => ({ socket: socketMock }));
vi.mock('../../src/web/state/store', async () => {
  const { create } = await import('zustand');
  const useSectionRoute = create<{ reinforceRunId: string | null; trainView: 'overview' | 'datasets' | 'jobs' | 'compare'; trainItemId: string | null }>()(
    () => ({ reinforceRunId: null, trainView: 'overview', trainItemId: null }),
  );
  return {
    useSectionRoute,
    openTrainView: (view: 'overview' | 'datasets' | 'jobs' | 'compare', id: string | null = null) => {
      appMock.openTrainViewCalls.push({ view, id });
      useSectionRoute.setState({ trainView: view, trainItemId: view === 'jobs' || view === 'datasets' ? id : null });
    },
    useApp: {
      getState: () => ({
        section: 'train',
        addToast: (level: string, message: string) => appMock.toasts.push({ level, message }),
      }),
    },
  };
});

function collector(id: string, extra: Partial<DataCollector> = {}): DataCollector {
  return {
    id,
    datasetId: 'd1',
    description: 'PostgreSQL questions and expert answers',
    status: 'planning',
    statusDetail: null,
    plan: null,
    urls: [],
    folder: `C:\\data\\datasets\\d1\\collector`,
    runtime: 'python',
    entrypoint: null,
    builderModel: 'qwen3.6:latest',
    teacherModel: 'qwen3.6:latest',
    sessionId: null,
    schedule: { everyHours: 24, nextRunAt: null },
    maxItemsPerRun: 200,
    pairsPerItem: 2,
    runs: [],
    totalItems: 0,
    totalExamples: 0,
    createdAt: 1,
    updatedAt: 1,
    error: null,
    ...extra,
  };
}

function dataset(id: string, createdAt = 1): DatasetInfo {
  return {
    id,
    name: id,
    description: '',
    kind: 'chat',
    createdAt,
    updatedAt: createdAt,
    examples: 0,
    tokensEstimate: 0,
    sources: [],
    building: false,
    buildProgress: null,
    buildDetail: null,
    error: null,
  };
}

function deferred<T>() {
  let resolve!: (v: T) => void;
  let reject!: (e: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

async function loadStore() {
  vi.resetModules();
  appMock.toasts = [];
  appMock.openTrainViewCalls = [];
  return import('../../src/web/state/trainingStore');
}

beforeEach(() => {
  for (const fn of Object.values(apiMock)) fn.mockReset();
  apiMock.getEnv.mockResolvedValue(null);
  apiMock.listDatasets.mockResolvedValue([]);
  apiMock.listJobs.mockResolvedValue([]);
  apiMock.listCollectors.mockResolvedValue([]);
});

describe('collector store — loading', () => {
  it('loads collectors with the Train section, newest first, skipping invalid rows', async () => {
    apiMock.listCollectors.mockResolvedValue([collector('old', { createdAt: 1 }), { nope: true }, collector('new', { createdAt: 9 })]);
    const { useTraining } = await loadStore();
    await useTraining.getState().init();
    const s = useTraining.getState();
    expect(s.collectors.map((c) => c.id)).toEqual(['new', 'old']);
    expect(s).toMatchObject({ collectorsLoaded: true, collectorsLoading: false, collectorsError: null });
  });

  it('a failing collectors endpoint degrades to an inline error without failing Train', async () => {
    apiMock.listCollectors.mockRejectedValue(new Error('Not found: GET /api/training/collectors'));
    apiMock.listDatasets.mockResolvedValue([dataset('d1')]);
    const { useTraining } = await loadStore();
    await useTraining.getState().init();
    let s = useTraining.getState();
    expect(s.loaded).toBe(true);
    expect(s.loadError).toBeNull();
    expect(s.datasets).toHaveLength(1);
    expect(s.collectorsError).toBe('Not found: GET /api/training/collectors');
    expect(s.collectorsLoaded).toBe(false);

    apiMock.listCollectors.mockResolvedValue([collector('c1')]);
    await useTraining.getState().loadCollectors();
    s = useTraining.getState();
    expect(s.collectorsError).toBeNull();
    expect(s.collectors.map((c) => c.id)).toEqual(['c1']);
  });

  it('keeps updates that arrive while the list request is in flight', async () => {
    const { useTraining, handleTrainingEvent } = await loadStore();
    const pending = deferred<DataCollector[]>();
    apiMock.listCollectors.mockReturnValue(pending.promise);
    const load = useTraining.getState().loadCollectors();
    handleTrainingEvent({ type: 'collector_updated', collector: collector('stale', { status: 'idle', updatedAt: 50 }) });
    handleTrainingEvent({ type: 'collector_updated', collector: collector('fresh', { createdAt: 7, updatedAt: 7 }) });
    pending.resolve([collector('stale', { status: 'running', updatedAt: 10 })]);
    await load;
    const s = useTraining.getState();
    expect(s.collectors.map((c) => c.id)).toEqual(['fresh', 'stale']);
    expect(s.collectors.find((c) => c.id === 'stale')?.status).toBe('idle');
  });

  it('mergeCollectorList prefers newer local copies and keeps touched ones', async () => {
    const { mergeCollectorList } = await loadStore();
    const local = [collector('a', { updatedAt: 9, status: 'idle' }), collector('gone'), collector('touched', { createdAt: 3 })];
    const incoming = [collector('a', { updatedAt: 2, status: 'running' }), collector('b', { createdAt: 2 })];
    const merged = mergeCollectorList(local, incoming, new Set(['touched']));
    expect(merged.map((c) => c.id)).toEqual(['touched', 'b', 'a']);
    expect(merged.find((c) => c.id === 'a')?.status).toBe('idle');
  });
});

describe('collector store — events', () => {
  it('applies collector_updated in order and ignores out-of-date copies', async () => {
    const { useTraining, handleTrainingEvent, selectCollectorForDataset, selectActiveCollectorCount } = await loadStore();
    handleTrainingEvent({ type: 'collector_updated', collector: collector('c1', { status: 'awaiting_approval', updatedAt: 5 }) });
    handleTrainingEvent({ type: 'collector_updated', collector: collector('c1', { status: 'planning', updatedAt: 3 }) });
    expect(useTraining.getState().collectors[0].status).toBe('awaiting_approval');
    handleTrainingEvent({ type: 'collector_updated', collector: collector('c1', { status: 'building', updatedAt: 6 }) });
    expect(selectCollectorForDataset(useTraining.getState(), 'd1')?.status).toBe('building');
    expect(selectCollectorForDataset(useTraining.getState(), 'nope')).toBeNull();
    expect(selectActiveCollectorCount(useTraining.getState())).toBe(1);
    // malformed payloads are ignored
    handleTrainingEvent({ type: 'collector_updated', collector: { id: 'x' } as unknown as DataCollector });
    expect(useTraining.getState().collectors).toHaveLength(1);
  });

  it('collector_deleted removes it for good', async () => {
    const { useTraining, handleTrainingEvent } = await loadStore();
    handleTrainingEvent({ type: 'collector_updated', collector: collector('c1') });
    handleTrainingEvent({ type: 'collector_deleted', collectorId: 'c1' });
    expect(useTraining.getState().collectors).toEqual([]);
    handleTrainingEvent({ type: 'collector_updated', collector: collector('c1', { updatedAt: 99 }) });
    expect(useTraining.getState().collectors).toEqual([]);
  });

  it('deleting a dataset removes its collectors', async () => {
    const { useTraining, handleTrainingEvent } = await loadStore();
    handleTrainingEvent({ type: 'dataset_updated', dataset: dataset('d1') });
    handleTrainingEvent({ type: 'collector_updated', collector: collector('c1') });
    handleTrainingEvent({ type: 'collector_updated', collector: collector('c2', { datasetId: 'd2' }) });
    handleTrainingEvent({ type: 'dataset_deleted', datasetId: 'd1' });
    expect(useTraining.getState().collectors.map((c) => c.id)).toEqual(['c2']);
    handleTrainingEvent({ type: 'collector_updated', collector: collector('c1', { updatedAt: 50 }) });
    expect(useTraining.getState().collectors.map((c) => c.id)).toEqual(['c2']);
  });
});

describe('collector store — actions', () => {
  it('createCollector stores it, fetches a new dataset and opens it', async () => {
    apiMock.createCollector.mockResolvedValue(collector('c1', { datasetId: 'dNew' }));
    apiMock.getDataset.mockResolvedValue(dataset('dNew', 4));
    const { useTraining } = await loadStore();
    const req = { description: 'PostgreSQL questions and expert answers', datasetName: 'PostgreSQL questions and expert answers' };
    const created = await useTraining.getState().createCollector(req);
    expect(apiMock.createCollector).toHaveBeenCalledWith(req);
    expect(created?.id).toBe('c1');
    const s = useTraining.getState();
    expect(s.collectors.map((c) => c.id)).toEqual(['c1']);
    expect(s.datasets.map((d) => d.id)).toEqual(['dNew']);
    expect(appMock.openTrainViewCalls.at(-1)).toEqual({ view: 'datasets', id: 'dNew' });
    expect(s.datasetId).toBe('dNew');
  });

  it('createCollector does not refetch a known dataset; failures toast and return null', async () => {
    const { useTraining, handleTrainingEvent } = await loadStore();
    handleTrainingEvent({ type: 'dataset_updated', dataset: dataset('d1') });
    apiMock.createCollector.mockResolvedValue(collector('c1'));
    await useTraining.getState().createCollector({ description: 'more data please', datasetId: 'd1' });
    expect(apiMock.getDataset).not.toHaveBeenCalled();

    apiMock.createCollector.mockRejectedValue(new Error('No teacher model installed'));
    expect(await useTraining.getState().createCollector({ description: 'more data please' })).toBeNull();
    expect(appMock.toasts.at(-1)).toEqual({ level: 'error', message: "Couldn't start the data collector: No teacher model installed" });
  });

  it('approve / run / revise / update call the API, apply the result and track busy state', async () => {
    const { useTraining, handleTrainingEvent, selectCollectorBusy } = await loadStore();
    handleTrainingEvent({ type: 'collector_updated', collector: collector('c1', { status: 'awaiting_approval', updatedAt: 2 }) });

    const approve = deferred<DataCollector>();
    apiMock.approveCollector.mockReturnValue(approve.promise);
    const pending = useTraining.getState().approveCollector('c1', ['s1', 's2']);
    expect(apiMock.approveCollector).toHaveBeenCalledWith('c1', ['s1', 's2']);
    expect(selectCollectorBusy(useTraining.getState(), 'c1')).toBe('approve');
    // a second action waits for the first
    expect(await useTraining.getState().runCollector('c1')).toBe(false);
    expect(apiMock.runCollector).not.toHaveBeenCalled();
    approve.resolve(collector('c1', { status: 'building', updatedAt: 3 }));
    expect(await pending).toBe(true);
    expect(useTraining.getState().collectors[0].status).toBe('building');
    expect(selectCollectorBusy(useTraining.getState(), 'c1')).toBeNull();

    apiMock.reviseCollector.mockResolvedValue(collector('c1', { status: 'building', updatedAt: 4 }));
    expect(await useTraining.getState().reviseCollector('c1', '   ')).toBe(false);
    expect(await useTraining.getState().reviseCollector('c1', '  also collect comments ')).toBe(true);
    expect(apiMock.reviseCollector).toHaveBeenCalledWith('c1', 'also collect comments');

    apiMock.updateCollector.mockResolvedValue(collector('c1', { schedule: { everyHours: 6, nextRunAt: 100 }, updatedAt: 5 }));
    expect(await useTraining.getState().updateCollector('c1', { everyHours: 6 })).toBe(true);
    expect(apiMock.updateCollector).toHaveBeenCalledWith('c1', { everyHours: 6 });
    expect(useTraining.getState().collectors[0].schedule.everyHours).toBe(6);

    expect(await useTraining.getState().approveCollector('c1', [])).toBe(false);
    expect(apiMock.approveCollector).toHaveBeenCalledTimes(1);
  });

  it('stop is allowed while another action is in flight; failures toast', async () => {
    const { useTraining, handleTrainingEvent, selectCollectorBusy } = await loadStore();
    handleTrainingEvent({ type: 'collector_updated', collector: collector('c1', { status: 'idle', entrypoint: 'collector.py' }) });
    const runCall = deferred<DataCollector>();
    apiMock.runCollector.mockReturnValue(runCall.promise);
    apiMock.stopCollector.mockResolvedValue(collector('c1', { status: 'stopped', updatedAt: 9 }));
    const running = useTraining.getState().runCollector('c1');
    expect(await useTraining.getState().stopCollector('c1')).toBe(true);
    expect(useTraining.getState().collectors[0].status).toBe('stopped');
    runCall.resolve(collector('c1', { status: 'running', updatedAt: 8 }));
    expect(await running).toBe(true);
    // the older run response doesn't overwrite the stop
    expect(useTraining.getState().collectors[0].status).toBe('stopped');
    expect(selectCollectorBusy(useTraining.getState(), 'c1')).toBeNull();

    apiMock.runCollector.mockRejectedValue(new Error('busy'));
    expect(await useTraining.getState().runCollector('c1')).toBe(false);
    expect(appMock.toasts.at(-1)).toEqual({ level: 'error', message: "Couldn't start the collector: busy" });
  });

  it('deleteCollector removes it locally only when the server agrees', async () => {
    const { useTraining, handleTrainingEvent } = await loadStore();
    handleTrainingEvent({ type: 'collector_updated', collector: collector('c1') });
    apiMock.deleteCollector.mockRejectedValueOnce(new Error('nope'));
    expect(await useTraining.getState().deleteCollector('c1')).toBe(false);
    expect(useTraining.getState().collectors).toHaveLength(1);
    apiMock.deleteCollector.mockResolvedValue({ ok: true });
    expect(await useTraining.getState().deleteCollector('c1')).toBe(true);
    expect(useTraining.getState().collectors).toEqual([]);
    expect(useTraining.getState().collectorBusy).toEqual({});
  });
});
