import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { BaseModelCatalog, DatasetInfo, TrainingJob } from '../../src/shared/training';

const apiMock = vi.hoisted(() => ({
  getEnv: vi.fn(),
  refreshEnv: vi.fn(),
  setupEnv: vi.fn(),
  listDatasets: vi.fn(),
  createDataset: vi.fn(),
  getDataset: vi.fn(),
  deleteDataset: vi.fn(),
  addSource: vi.fn(),
  getExamples: vi.fn(),
  addExamples: vi.fn(),
  deleteExample: vi.fn(),
  uploadJsonl: vi.fn(),
  searchHfDatasets: vi.fn(),
  hfDatasetInfo: vi.fn(),
  searchHfModels: vi.fn(),
  getBaseModels: vi.fn(),
  listJobs: vi.fn(),
  createJob: vi.fn(),
  getJob: vi.fn(),
  stopJob: vi.fn(),
  resumeJob: vi.fn(),
  deleteJob: vi.fn(),
  getSamples: vi.fn(),
  compare: vi.fn(),
}));

const socketMock = vi.hoisted(() => ({
  onEvent: vi.fn(() => () => {}),
  onStatus: vi.fn(() => () => {}),
  send: vi.fn(),
  isConnected: vi.fn(() => true),
}));

const appMock = vi.hoisted(() => ({
  toasts: [] as { level: string; message: string }[],
  section: 'train' as string,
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
      appMock.section = 'train';
      useSectionRoute.setState({ trainView: view, trainItemId: view === 'jobs' || view === 'datasets' ? id : null });
    },
    useApp: {
      getState: () => ({
        section: appMock.section,
        addToast: (level: string, message: string) => appMock.toasts.push({ level, message }),
      }),
    },
  };
});

type StoreModule = typeof import('../../src/web/state/trainingStore');

function job(id: string, createdAt: number, extra: Partial<TrainingJob> = {}): TrainingJob {
  return {
    id,
    createdAt,
    updatedAt: createdAt,
    config: {
      name: `model-${id}`,
      method: 'lora',
      baseModel: 'auto',
      datasetIds: [],
      evalDatasetId: null,
      device: 'auto',
      hyper: { epochs: 1, learningRate: 2e-4, loraRank: 16, loraAlpha: 32, batchSize: 2, gradAccum: 8, maxSeqLen: 2048 },
      quantize: 'q4_K_M',
      systemPrompt: '',
      rl: null,
    },
    status: 'running',
    phase: 'training',
    phaseDetail: null,
    progress: null,
    metrics: [],
    rounds: [],
    evals: [],
    outputModel: null,
    artifactsDir: '',
    logTail: '',
    error: null,
    ...extra,
  };
}

function dataset(id: string, createdAt: number): DatasetInfo {
  return {
    id,
    name: id,
    description: '',
    kind: 'chat',
    createdAt,
    updatedAt: createdAt,
    examples: 3,
    tokensEstimate: 100,
    sources: [],
    building: false,
    buildProgress: null,
    buildDetail: null,
    error: null,
  };
}

const CATALOG: BaseModelCatalog = { gpuMemoryGb: 20, recommendedId: null, options: [], notTrainable: [], suggestedTeachers: [] };

async function loadStore(): Promise<StoreModule> {
  vi.resetModules();
  appMock.toasts = [];
  appMock.openTrainViewCalls = [];
  appMock.section = 'train';
  return import('../../src/web/state/trainingStore');
}

beforeEach(() => {
  for (const fn of Object.values(apiMock)) fn.mockReset();
  apiMock.getEnv.mockResolvedValue(null);
  apiMock.listDatasets.mockResolvedValue([]);
  apiMock.listJobs.mockResolvedValue([]);
});

describe('training store — pure helpers', () => {
  it('trimIncludedLog removes live chunks the new tail already contains', async () => {
    const { trimIncludedLog } = await loadStore();
    expect(trimIncludedLog('', 'a\n')).toBe('a\n');
    expect(trimIncludedLog('x\na\nb\n', 'a\nb\n')).toBe('');
    expect(trimIncludedLog('x\na\n', 'a\nb\n')).toBe('b\n');
    expect(trimIncludedLog('x\n', 'a\nb\n')).toBe('a\nb\n');
  });

  it('routeSelection and toggleCompareModel', async () => {
    const { routeSelection, toggleCompareModel } = await loadStore();
    expect(routeSelection({ trainView: 'jobs', trainItemId: 'j1' })).toEqual({ tab: 'jobs', datasetId: null, jobId: 'j1' });
    expect(routeSelection({ trainView: 'datasets', trainItemId: 'd1' })).toEqual({ tab: 'datasets', datasetId: 'd1', jobId: null });
    expect(routeSelection({ trainView: 'compare', trainItemId: 'x' })).toEqual({ tab: 'compare', datasetId: null, jobId: null });
    expect(toggleCompareModel(['a', 'b'], 'c')).toEqual(['a', 'b', 'c']);
    expect(toggleCompareModel(['a', 'b', 'c'], 'd')).toEqual(['a', 'b', 'c']);
    expect(toggleCompareModel(['a', 'b', 'c'], 'b')).toEqual(['a', 'c']);
  });
});

describe('training store — loading & events', () => {
  it('loads env, datasets and jobs sorted newest first', async () => {
    apiMock.listJobs.mockResolvedValue([job('old', 1), job('new', 5)]);
    apiMock.listDatasets.mockResolvedValue([dataset('d-old', 1), dataset('d-new', 9), { bogus: true }]);
    const { useTraining } = await loadStore();
    await useTraining.getState().init();
    const s = useTraining.getState();
    expect(s.loaded).toBe(true);
    expect(s.jobs.map((j) => j.id)).toEqual(['new', 'old']);
    expect(s.datasets.map((d) => d.id)).toEqual(['d-new', 'd-old']);
    expect(socketMock.onEvent).toHaveBeenCalled();
  });

  it('keeps live log chunks until a job update includes them', async () => {
    const { useTraining, handleTrainingEvent, selectJobLog } = await loadStore();
    handleTrainingEvent({ type: 'training_updated', job: job('j', 1, { logTail: 'start\n' }) });
    handleTrainingEvent({ type: 'training_log', jobId: 'j', chunk: 'step 1\n' });
    handleTrainingEvent({ type: 'training_log', jobId: 'j', chunk: 'step 2\n' });
    expect(selectJobLog(useTraining.getState(), 'j')).toBe('start\nstep 1\nstep 2\n');
    handleTrainingEvent({ type: 'training_updated', job: job('j', 1, { logTail: 'start\nstep 1\n' }) });
    expect(useTraining.getState().liveLogs.j).toBe('step 2\n');
    handleTrainingEvent({ type: 'training_updated', job: job('j', 1, { logTail: 'start\nstep 1\nstep 2\n' }) });
    expect(useTraining.getState().liveLogs.j).toBeUndefined();
    handleTrainingEvent({ type: 'training_log', jobId: 'env', chunk: 'installing torch\n' });
    expect(useTraining.getState().envLog).toBe('installing torch\n');
  });

  it('removes a deleted dataset everywhere (list, selection, wizard draft, compare)', async () => {
    const { useTraining, handleTrainingEvent } = await loadStore();
    handleTrainingEvent({ type: 'dataset_updated', dataset: dataset('d1', 1) });
    useTraining.getState().openDataset('d1');
    expect(useTraining.getState().datasetId).toBe('d1');
    useTraining.getState().openWizard({ method: 'lora' });
    const draft = {
      method: 'lora',
      name: 'x',
      nameTouched: false,
      baseModel: 'auto',
      baseGated: null,
      baseParamsB: null,
      datasetIds: ['d1'],
      evalDatasetId: 'd1',
      device: 'auto',
      hyper: job('x', 0).config.hyper,
      quantize: 'q4_K_M',
      systemPrompt: '',
      rl: { objective: '', teacherModel: '', judgeModel: '', sources: { huggingface: true, synthetic: true, urls: [], folder: null }, rounds: 4, promptsPerRound: 150, samplesPerPrompt: 4, evalSize: 40, targetScore: 90, algorithm: 'rft+dpo' },
      teacherTouched: false,
    } as const;
    useTraining.getState().setWizardDraft({ ...draft, datasetIds: [...draft.datasetIds], rl: { ...draft.rl, sources: { ...draft.rl.sources, urls: [] } } });
    useTraining.getState().setCompare({ datasetId: 'd1' });
    useTraining.getState().openDataset('d1');
    handleTrainingEvent({ type: 'dataset_deleted', datasetId: 'd1' });
    const s = useTraining.getState();
    expect(s.datasets).toEqual([]);
    expect(s.datasetId).toBeNull();
    expect(s.wizard?.draft?.datasetIds).toEqual([]);
    expect(s.wizard?.draft?.evalDatasetId).toBeNull();
    expect(s.compare.datasetId).toBeNull();
    // a late update for the deleted dataset is ignored
    handleTrainingEvent({ type: 'dataset_updated', dataset: dataset('d1', 1) });
    expect(useTraining.getState().datasets).toEqual([]);
  });
});

describe('training store — navigation', () => {
  it('delegates navigation to the section route and mirrors it', async () => {
    apiMock.getJob.mockResolvedValue(job('remote', 3));
    const { useTraining } = await loadStore();
    await useTraining.getState().init();
    useTraining.getState().setTab('compare');
    expect(useTraining.getState().tab).toBe('compare');
    useTraining.getState().openJob('remote');
    expect(appMock.openTrainViewCalls.at(-1)).toEqual({ view: 'jobs', id: 'remote' });
    expect(useTraining.getState()).toMatchObject({ tab: 'jobs', jobId: 'remote', datasetId: null });
    await vi.waitFor(() => expect(useTraining.getState().jobs.map((j) => j.id)).toContain('remote'));
    // clicking the active tab returns to the list
    useTraining.getState().setTab('jobs');
    expect(useTraining.getState().jobId).toBeNull();
  });

  it('opens the wizard at the right step and closes it after creating a job', async () => {
    apiMock.createJob.mockResolvedValue(job('created', 7));
    const { useTraining } = await loadStore();
    useTraining.getState().openWizard({ method: 'rl', objective: 'SQL' });
    expect(useTraining.getState().wizard).toMatchObject({ step: 'data', draft: null });
    expect(useTraining.getState().tab).toBe('jobs');
    useTraining.getState().openWizard();
    expect(useTraining.getState().wizard?.step).toBe('method');
    const created = await useTraining.getState().createJob(job('x', 0).config);
    expect(created?.id).toBe('created');
    expect(useTraining.getState().wizard).toBeNull();
    expect(useTraining.getState().jobId).toBe('created');
  });

  it('deleting the open job returns to the list', async () => {
    apiMock.deleteJob.mockResolvedValue({ ok: true });
    const { useTraining, handleTrainingEvent } = await loadStore();
    handleTrainingEvent({ type: 'training_updated', job: job('j', 1) });
    useTraining.getState().openJob('j');
    expect(await useTraining.getState().deleteJob('j')).toBe(true);
    expect(useTraining.getState().jobs).toEqual([]);
    expect(useTraining.getState().jobId).toBeNull();
    handleTrainingEvent({ type: 'training_updated', job: job('j', 1) });
    expect(useTraining.getState().jobs).toEqual([]);
  });

  it('resumes a job and reports a refused resume', async () => {
    const { useTraining, handleTrainingEvent } = await loadStore();
    handleTrainingEvent({ type: 'training_updated', job: job('j', 1, { status: 'failed', error: 'CUDA out of memory', resumable: { stage: 'sft', step: 100 } }) });
    apiMock.resumeJob.mockResolvedValueOnce(job('j', 1, { status: 'queued', phase: 'queued' }));
    expect(await useTraining.getState().resumeJob('j')).toBe(true);
    expect(apiMock.resumeJob).toHaveBeenCalledWith('j');
    expect(useTraining.getState().jobs[0]).toMatchObject({ status: 'queued', error: null });
    apiMock.resumeJob.mockRejectedValueOnce(new Error('nothing to continue from'));
    expect(await useTraining.getState().resumeJob('j')).toBe(false);
    expect(appMock.toasts.at(-1)).toEqual({ level: 'error', message: "Couldn't continue the job: nothing to continue from" });
  });
});

describe('training store — base models & compare', () => {
  it('caches the base-model catalog unless forced and reports errors', async () => {
    apiMock.getBaseModels.mockResolvedValue(CATALOG);
    const { useTraining } = await loadStore();
    await useTraining.getState().loadBaseModels();
    await useTraining.getState().loadBaseModels();
    expect(apiMock.getBaseModels).toHaveBeenCalledTimes(1);
    expect(useTraining.getState().baseModels).toEqual(CATALOG);
    apiMock.getBaseModels.mockRejectedValue(new Error('HF unreachable'));
    await useTraining.getState().loadBaseModels(true);
    expect(useTraining.getState().baseModelsError).toBe('HF unreachable');
    expect(useTraining.getState().baseModels).toEqual(CATALOG);
  });

  it('runs comparisons with prompts or a dataset and ignores discarded results', async () => {
    const { useTraining } = await loadStore();
    const s = useTraining.getState();
    s.setCompare({ models: ['a', 'b'], judgeModel: 'judge' });
    apiMock.compare.mockResolvedValue([{ prompt: 'p', outputs: [{ model: 'a', text: 'x', score: 50 }] }]);
    await useTraining.getState().runCompare(['p']);
    expect(apiMock.compare).toHaveBeenLastCalledWith({ models: ['a', 'b'], prompts: ['p'], judgeModel: 'judge' });
    expect(useTraining.getState().compare).toMatchObject({ running: false, resultModels: ['a', 'b'] });
    expect(useTraining.getState().compare.results).toHaveLength(1);

    useTraining.getState().setCompare({ source: 'dataset', datasetId: 'd1', judgeModel: '' });
    let resolve: (v: unknown) => void = () => {};
    apiMock.compare.mockReturnValue(new Promise((r) => (resolve = r)));
    const pending = useTraining.getState().runCompare([]);
    expect(apiMock.compare).toHaveBeenLastCalledWith({ models: ['a', 'b'], evalDatasetId: 'd1', judgeModel: null });
    expect(useTraining.getState().compare.running).toBe(true);
    useTraining.getState().clearCompareResults();
    resolve([{ prompt: 'late', outputs: [] }]);
    await pending;
    expect(useTraining.getState().compare).toMatchObject({ running: false, results: null });

    apiMock.compare.mockRejectedValue(new Error('judge failed'));
    await useTraining.getState().runCompare([]);
    expect(useTraining.getState().compare.error).toBe('judge failed');
  });
});
