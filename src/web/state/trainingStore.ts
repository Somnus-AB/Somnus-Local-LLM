import { create } from 'zustand';
import type { CreateCollectorRequest, DataCollector, UpdateCollectorRequest } from '../../shared/collector';
import type { ServerEvent } from '../../shared/protocol';
import type {
  BaseModelCatalog,
  ChatExample,
  CompareResult,
  CreateDatasetRequest,
  DatasetInfo,
  DatasetSource,
  PreferenceExample,
  TrainingEnvStatus,
  TrainingJob,
  TrainingJobConfig,
} from '../../shared/training';
import { trainingApi } from '../api/trainingApi';
import { socket } from '../api/ws';
import { collectorOfDataset, isCollectorActive, isDataCollector } from '../components/train/collector/collectorLogic';
import { initialWizardStep, type WizardDraft, type WizardPrefill, type WizardStepId } from '../components/train/trainLogic';
import { errorMessage } from '../lib/format';
import { openTrainView, useApp, useSectionRoute, type SectionRouteState } from './store';

/**
 * Train section store (SPEC-PHASE3.md §3 / §5.3 / §9.2 / §10.2): environment status, datasets, data collectors, jobs,
 * live logs, the base-model catalog, the job wizard and the compare workspace. Subscribes to `socket.onEvent` itself
 * and loads via REST.
 *
 * Navigation (sub-tab and selected dataset/job) is owned by the app store's section route (`useSectionRoute`,
 * `openTrainView` → `#/train`, `#/train/datasets[/<id>]`, `#/train/jobs[/<id>]`, `#/train/compare`); this store mirrors
 * it as `tab` / `datasetId` / `jobId` so Train components read one place.
 */

export type TrainTab = 'overview' | 'datasets' | 'jobs' | 'compare';

export interface WizardState {
  prefill: WizardPrefill | null;
  /** null until the wizard component builds it from the prefill (it needs models/settings) */
  draft: WizardDraft | null;
  step: WizardStepId;
}

export interface CompareState {
  /** 2–3 Ollama models */
  models: string[];
  /** 'prompts' → ad-hoc prompts text; 'dataset' → prompts from an eval dataset */
  source: 'prompts' | 'dataset';
  promptsText: string;
  datasetId: string | null;
  /** '' → no judge scores */
  judgeModel: string;
  running: boolean;
  error: string | null;
  results: CompareResult[] | null;
  /** models of the last finished comparison (columns of `results`) */
  resultModels: string[];
  startedAt: number | null;
}

/** A REST call in flight for a data collector */
export type CollectorAction = 'update' | 'approve' | 'run' | 'stop' | 'revise' | 'delete';

/** Cap for live log chunks received since the last `training_updated` of a job (characters) */
export const LIVE_LOG_CAP = 200_000;
/** Cap for the environment setup log (characters) */
export const ENV_LOG_CAP = 400_000;
/** The base-model catalog is re-fetched after this long (the server caches HF lookups for 24 h) */
export const CATALOG_MAX_AGE_MS = 5 * 60_000;
export const COMPARE_MAX_MODELS = 3;

// ───────────────────────────── pure helpers ─────────────────────────────

function capTail(text: string, cap: number): string {
  if (text.length <= cap) return text;
  let start = text.length - cap;
  const newline = text.indexOf('\n', start);
  if (newline >= 0 && newline - start < 2000) start = newline + 1;
  return text.slice(start);
}

/**
 * Part of `live` (chunks received since the previous job update) that the new `base` log tail does not end with yet.
 * Chunks are compared at line boundaries, so a tail that already contains them doesn't show lines twice.
 */
export function trimIncludedLog(base: string, live: string): string {
  if (!live) return '';
  if (!base) return live;
  if (base.endsWith(live)) return '';
  let k = live.lastIndexOf('\n', live.length - 2);
  while (k >= 0) {
    if (base.endsWith(live.slice(0, k + 1))) return live.slice(k + 1);
    if (k === 0) break;
    k = live.lastIndexOf('\n', k - 1);
  }
  return live;
}

export function isTrainingJob(v: unknown): v is TrainingJob {
  const j = v as TrainingJob | null;
  return (
    !!j &&
    typeof j === 'object' &&
    typeof j.id === 'string' &&
    !!j.config &&
    typeof j.config === 'object' &&
    Array.isArray(j.metrics) &&
    Array.isArray(j.rounds)
  );
}

export function isDatasetInfo(v: unknown): v is DatasetInfo {
  const d = v as DatasetInfo | null;
  return !!d && typeof d === 'object' && typeof d.id === 'string' && typeof d.examples === 'number' && Array.isArray(d.sources);
}

export function isBaseModelCatalog(v: unknown): v is BaseModelCatalog {
  const c = v as BaseModelCatalog | null;
  return !!c && typeof c === 'object' && Array.isArray(c.options) && Array.isArray(c.notTrainable) && Array.isArray(c.suggestedTeachers);
}

function byCreatedDesc<T extends { createdAt: number }>(a: T, b: T): number {
  return b.createdAt - a.createdAt;
}

export function upsertById<T extends { id: string; createdAt: number }>(list: T[], item: T): T[] {
  const idx = list.findIndex((x) => x.id === item.id);
  if (idx >= 0) {
    if (list[idx] === item) return list;
    const next = list.slice();
    next[idx] = item;
    return next;
  }
  return [...list, item].sort(byCreatedDesc);
}

/**
 * Collector list after a GET /collectors response: the response decides membership, but a local copy that is newer
 * (a `collector_updated` that arrived while the request was in flight) wins, and collectors created or updated locally
 * during the request (`touched`) are kept even when the response predates them.
 */
export function mergeCollectorList(local: DataCollector[], incoming: DataCollector[], touched: ReadonlySet<string> = new Set()): DataCollector[] {
  const byId = new Map(local.map((c) => [c.id, c]));
  const out: DataCollector[] = [];
  const seen = new Set<string>();
  for (const c of incoming) {
    if (seen.has(c.id)) continue;
    seen.add(c.id);
    const mine = byId.get(c.id);
    out.push(mine && mine.updatedAt > c.updatedAt ? mine : c);
  }
  for (const c of local) if (!seen.has(c.id) && touched.has(c.id)) out.push(c);
  return out.sort(byCreatedDesc);
}

function withoutKey<T>(record: Record<string, T>, key: string): Record<string, T> {
  if (!(key in record)) return record;
  const next = { ...record };
  delete next[key];
  return next;
}

/** Sub-tab and selection of the Train section derived from the app's section route. */
export function routeSelection(r: Pick<SectionRouteState, 'trainView' | 'trainItemId'>): { tab: TrainTab; datasetId: string | null; jobId: string | null } {
  return {
    tab: r.trainView,
    datasetId: r.trainView === 'datasets' ? r.trainItemId : null,
    jobId: r.trainView === 'jobs' ? r.trainItemId : null,
  };
}

/** Compare model list after toggling `model` (max 3, order kept). */
export function toggleCompareModel(models: string[], model: string, max = COMPARE_MAX_MODELS): string[] {
  if (models.includes(model)) return models.filter((m) => m !== model);
  if (models.length >= max) return models;
  return [...models, model];
}

// ───────────────────────────── store ─────────────────────────────

export interface TrainingState {
  loaded: boolean;
  loading: boolean;
  loadError: string | null;
  env: TrainingEnvStatus | null;
  /** A REST call on the environment is in flight */
  envBusy: 'refresh' | 'setup' | null;
  /** Environment setup output (training_log jobId 'env') */
  envLog: string;
  /** Sorted by createdAt desc */
  datasets: DatasetInfo[];
  /** Sorted by createdAt desc */
  jobs: TrainingJob[];
  /** jobId → log chunks received since the job's last `training_updated` (shown after job.logTail) */
  liveLogs: Record<string, string>;

  /** Data collectors (SPEC-PHASE3.md §10.2), sorted by createdAt desc */
  collectors: DataCollector[];
  /** GET /collectors succeeded at least once */
  collectorsLoaded: boolean;
  collectorsLoading: boolean;
  /** Last collectors load error — shown inline in DATASETS with a retry; never blocks the rest of Train */
  collectorsError: string | null;
  /** collectorId → action in flight */
  collectorBusy: Record<string, CollectorAction>;

  baseModels: BaseModelCatalog | null;
  baseModelsLoading: boolean;
  baseModelsError: string | null;
  baseModelsAt: number | null;

  /** Mirrors of the section route (see module doc) */
  tab: TrainTab;
  datasetId: string | null;
  jobId: string | null;
  wizard: WizardState | null;
  compare: CompareState;

  init(): Promise<void>;
  reload(): Promise<void>;
  refreshEnv(): Promise<void>;
  setupEnv(device: 'auto' | 'gpu' | 'cpu'): Promise<boolean>;
  /** Loads the base-model catalog (cached for CATALOG_MAX_AGE_MS unless `force`) */
  loadBaseModels(force?: boolean): Promise<void>;

  createDataset(req: CreateDatasetRequest): Promise<DatasetInfo | null>;
  deleteDataset(id: string): Promise<boolean>;
  addSource(id: string, source: DatasetSource): Promise<boolean>;
  addExamples(id: string, examples: (ChatExample | PreferenceExample)[]): Promise<boolean>;
  deleteExample(id: string, index: number): Promise<boolean>;
  uploadJsonl(id: string, filename: string, text: string): Promise<boolean>;

  /** GET /collectors (errors land in `collectorsError`) */
  loadCollectors(): Promise<void>;
  /** "Describe the data you want" → a planning collector; opens its dataset. null on failure (toast shown). */
  createCollector(req: CreateCollectorRequest): Promise<DataCollector | null>;
  updateCollector(id: string, patch: UpdateCollectorRequest): Promise<boolean>;
  approveCollector(id: string, approvedSourceIds: string[]): Promise<boolean>;
  runCollector(id: string): Promise<boolean>;
  stopCollector(id: string): Promise<boolean>;
  reviseCollector(id: string, instruction: string): Promise<boolean>;
  /** Deletes the collector; the dataset and its examples stay */
  deleteCollector(id: string): Promise<boolean>;

  loadJob(id: string): Promise<TrainingJob | null>;
  createJob(config: TrainingJobConfig): Promise<TrainingJob | null>;
  stopJob(id: string): Promise<boolean>;
  /** Continues a stopped/failed LoRA job from its last checkpoint */
  resumeJob(id: string): Promise<boolean>;
  deleteJob(id: string): Promise<boolean>;

  setTab(tab: TrainTab): void;
  openDataset(id: string | null): void;
  openJob(id: string | null): void;
  /** Opens the new-job wizard on the JOBS tab (a new prefill replaces any open draft) */
  openWizard(prefill?: WizardPrefill): void;
  setWizardDraft(draft: WizardDraft): void;
  setWizardStep(step: WizardStepId): void;
  closeWizard(): void;

  /** Opens COMPARE, optionally preselecting models */
  openCompare(models?: string[]): void;
  setCompare(patch: Partial<Pick<CompareState, 'models' | 'source' | 'promptsText' | 'datasetId' | 'judgeModel'>>): void;
  runCompare(prompts: string[]): Promise<void>;
  clearCompareResults(): void;
}

const hasWindow = typeof window !== 'undefined';

let initPromise: Promise<void> | null = null;
let listenersInstalled = false;
let sawDisconnect = false;
let compareSeq = 0;
const deletedJobIds = new Set<string>();
const deletedDatasetIds = new Set<string>();
const deletedCollectorIds = new Set<string>();
/** Collectors created/updated locally while GET /collectors is in flight (kept when the response predates them) */
const collectorsTouchedDuringLoad = new Set<string>();

function toast(level: 'error' | 'success' | 'info' | 'warning', message: string): void {
  try {
    useApp.getState().addToast(level, message);
  } catch {
    // the app store is unavailable (tests without it) — nothing else to do
  }
}

const initialSelection = routeSelection(useSectionRoute.getState());

export const EMPTY_COMPARE: CompareState = {
  models: [],
  source: 'prompts',
  promptsText: '',
  datasetId: null,
  judgeModel: '',
  running: false,
  error: null,
  results: null,
  resultModels: [],
  startedAt: null,
};

export const useTraining = create<TrainingState>()((set, get) => ({
  loaded: false,
  loading: false,
  loadError: null,
  env: null,
  envBusy: null,
  envLog: '',
  datasets: [],
  jobs: [],
  liveLogs: {},
  collectors: [],
  collectorsLoaded: false,
  collectorsLoading: false,
  collectorsError: null,
  collectorBusy: {},
  baseModels: null,
  baseModelsLoading: false,
  baseModelsError: null,
  baseModelsAt: null,
  tab: initialSelection.tab,
  datasetId: initialSelection.datasetId,
  jobId: initialSelection.jobId,
  wizard: null,
  compare: EMPTY_COMPARE,

  init() {
    installListeners();
    if (!initPromise) {
      initPromise = get()
        .reload()
        .then(() => {
          if (!get().loaded) initPromise = null;
        });
    }
    return initPromise;
  },

  async reload() {
    if (get().loading) return;
    set({ loading: true });
    // Collectors load on their own: a missing/failing collectors endpoint must not fail the Train section.
    const collectorsLoad = get().loadCollectors();
    const [envR, datasetsR, jobsR] = await Promise.allSettled([
      trainingApi.getEnv(),
      trainingApi.listDatasets(),
      trainingApi.listJobs(),
    ]);
    const patch: Partial<TrainingState> = { loading: false };
    const failures: string[] = [];
    if (envR.status === 'fulfilled' && envR.value) {
      patch.env = envR.value;
      const gb = envR.value.gpuMemoryGb;
      if (typeof gb === 'number' && gb > 0 && gb !== useApp.getState().gpuMemoryGb) useApp.setState({ gpuMemoryGb: gb });
    } else if (envR.status === 'rejected') failures.push(errorMessage(envR.reason));
    if (datasetsR.status === 'fulfilled' && Array.isArray(datasetsR.value)) {
      patch.datasets = datasetsR.value.filter((d) => isDatasetInfo(d) && !deletedDatasetIds.has(d.id)).sort(byCreatedDesc);
    } else if (datasetsR.status === 'rejected') failures.push(errorMessage(datasetsR.reason));
    if (jobsR.status === 'fulfilled' && Array.isArray(jobsR.value)) {
      patch.jobs = jobsR.value.filter((j) => isTrainingJob(j) && !deletedJobIds.has(j.id)).sort(byCreatedDesc);
      patch.liveLogs = {};
    } else if (jobsR.status === 'rejected') failures.push(errorMessage(jobsR.reason));
    const anyOk = envR.status === 'fulfilled' || datasetsR.status === 'fulfilled' || jobsR.status === 'fulfilled';
    patch.loaded = get().loaded || anyOk;
    patch.loadError = failures.length > 0 ? failures[0] : null;
    set(patch);
    await collectorsLoad;
    // A deep link to a job that isn't in the list (e.g. created by another client since): fetch it.
    const { jobId, jobs } = get();
    if (anyOk && jobId && !jobs.some((j) => j.id === jobId) && !deletedJobIds.has(jobId)) void loadJobQuiet(jobId);
  },

  async refreshEnv() {
    if (get().envBusy) return;
    set({ envBusy: 'refresh' });
    try {
      const env = await trainingApi.refreshEnv();
      if (env) set({ env });
    } catch (err) {
      toast('error', `Couldn't check the training environment: ${errorMessage(err)}`);
    } finally {
      set({ envBusy: null });
    }
  },

  async setupEnv(device) {
    if (get().envBusy) return false;
    set({ envBusy: 'setup', envLog: '' });
    try {
      const env = await trainingApi.setupEnv(device);
      if (env && typeof env === 'object' && 'ready' in env) set({ env });
      return true;
    } catch (err) {
      toast('error', `Couldn't start the environment setup: ${errorMessage(err)}`);
      return false;
    } finally {
      set({ envBusy: null });
    }
  },

  async loadBaseModels(force = false) {
    const s = get();
    if (s.baseModelsLoading) return;
    if (!force && s.baseModels && s.baseModelsAt !== null && Date.now() - s.baseModelsAt < CATALOG_MAX_AGE_MS) return;
    set({ baseModelsLoading: true });
    try {
      const catalog = await trainingApi.getBaseModels();
      if (!isBaseModelCatalog(catalog)) throw new Error('Unexpected response from the server.');
      set({ baseModels: catalog, baseModelsError: null, baseModelsAt: Date.now() });
    } catch (err) {
      set({ baseModelsError: errorMessage(err) });
    } finally {
      set({ baseModelsLoading: false });
    }
  },

  async createDataset(req) {
    try {
      const dataset = await trainingApi.createDataset(req);
      if (!isDatasetInfo(dataset)) throw new Error('Unexpected response from the server.');
      set((s) => ({ datasets: upsertById(s.datasets, dataset) }));
      get().openDataset(dataset.id);
      return dataset;
    } catch (err) {
      toast('error', `Couldn't create the dataset: ${errorMessage(err)}`);
      return null;
    }
  },

  async deleteDataset(id) {
    try {
      await trainingApi.deleteDataset(id);
    } catch (err) {
      toast('error', `Couldn't delete the dataset: ${errorMessage(err)}`);
      return false;
    }
    removeDatasetLocal(id);
    return true;
  },

  async addSource(id, source) {
    try {
      const dataset = await trainingApi.addSource(id, source);
      if (isDatasetInfo(dataset)) set((s) => ({ datasets: upsertById(s.datasets, dataset) }));
      return true;
    } catch (err) {
      toast('error', `Couldn't add the source: ${errorMessage(err)}`);
      return false;
    }
  },

  async addExamples(id, examples) {
    try {
      const dataset = await trainingApi.addExamples(id, examples);
      if (isDatasetInfo(dataset)) set((s) => ({ datasets: upsertById(s.datasets, dataset) }));
      return true;
    } catch (err) {
      toast('error', `Couldn't add the example: ${errorMessage(err)}`);
      return false;
    }
  },

  async deleteExample(id, index) {
    try {
      const dataset = await trainingApi.deleteExample(id, index);
      if (isDatasetInfo(dataset)) set((s) => ({ datasets: upsertById(s.datasets, dataset) }));
      return true;
    } catch (err) {
      toast('error', `Couldn't delete the example: ${errorMessage(err)}`);
      return false;
    }
  },

  async uploadJsonl(id, filename, text) {
    try {
      const dataset = await trainingApi.uploadJsonl(id, filename, text);
      if (isDatasetInfo(dataset)) set((s) => ({ datasets: upsertById(s.datasets, dataset) }));
      return true;
    } catch (err) {
      toast('error', `Upload failed: ${errorMessage(err)}`);
      return false;
    }
  },

  async loadCollectors() {
    if (get().collectorsLoading) return;
    collectorsTouchedDuringLoad.clear();
    set({ collectorsLoading: true });
    try {
      const list = await trainingApi.listCollectors();
      if (!Array.isArray(list)) throw new Error('Unexpected response from the server.');
      const incoming = list.filter((c): c is DataCollector => isDataCollector(c) && !deletedCollectorIds.has(c.id));
      set((s) => ({
        collectors: mergeCollectorList(s.collectors, incoming, collectorsTouchedDuringLoad),
        collectorsLoaded: true,
        collectorsError: null,
      }));
    } catch (err) {
      set({ collectorsError: errorMessage(err) });
    } finally {
      collectorsTouchedDuringLoad.clear();
      set({ collectorsLoading: false });
    }
  },

  async createCollector(req) {
    try {
      const collector = await trainingApi.createCollector(req);
      if (!isDataCollector(collector)) throw new Error('Unexpected response from the server.');
      applyCollector(collector);
      if (!get().datasets.some((d) => d.id === collector.datasetId)) await loadDatasetQuiet(collector.datasetId);
      get().openDataset(collector.datasetId);
      return collector;
    } catch (err) {
      toast('error', `Couldn't start the data collector: ${errorMessage(err)}`);
      return null;
    }
  },

  updateCollector(id, patch) {
    return collectorCall(id, 'update', () => trainingApi.updateCollector(id, patch), "Couldn't save the collector settings");
  },

  approveCollector(id, approvedSourceIds) {
    if (approvedSourceIds.length === 0) {
      toast('warning', 'Approve at least one source.');
      return Promise.resolve(false);
    }
    return collectorCall(id, 'approve', () => trainingApi.approveCollector(id, approvedSourceIds), "Couldn't approve the plan");
  },

  runCollector(id) {
    return collectorCall(id, 'run', () => trainingApi.runCollector(id), "Couldn't start the collector");
  },

  stopCollector(id) {
    return collectorCall(id, 'stop', () => trainingApi.stopCollector(id), "Couldn't stop the collector");
  },

  reviseCollector(id, instruction) {
    const text = instruction.trim();
    if (!text) return Promise.resolve(false);
    return collectorCall(id, 'revise', () => trainingApi.reviseCollector(id, text), "Couldn't send the change to the collector");
  },

  async deleteCollector(id) {
    const ok = await collectorCall(id, 'delete', () => trainingApi.deleteCollector(id), "Couldn't delete the collector");
    if (ok) removeCollectorLocal(id);
    return ok;
  },

  async loadJob(id) {
    try {
      const job = await trainingApi.getJob(id);
      if (!isTrainingJob(job) || deletedJobIds.has(job.id)) return null;
      applyJob(job);
      return job;
    } catch (err) {
      toast('error', `Couldn't load the job: ${errorMessage(err)}`);
      return null;
    }
  },

  async createJob(config) {
    try {
      const job = await trainingApi.createJob(config);
      if (!isTrainingJob(job)) throw new Error('Unexpected response from the server.');
      applyJob(job);
      set({ wizard: null });
      get().openJob(job.id);
      return job;
    } catch (err) {
      toast('error', `Couldn't start training: ${errorMessage(err)}`);
      return null;
    }
  },

  async stopJob(id) {
    try {
      const res = await trainingApi.stopJob(id);
      if (isTrainingJob(res)) applyJob(res);
      return true;
    } catch (err) {
      toast('error', `Couldn't stop the job: ${errorMessage(err)}`);
      return false;
    }
  },

  async resumeJob(id) {
    try {
      const res = await trainingApi.resumeJob(id);
      if (isTrainingJob(res)) applyJob(res);
      return true;
    } catch (err) {
      toast('error', `Couldn't continue the job: ${errorMessage(err)}`);
      return false;
    }
  },

  async deleteJob(id) {
    try {
      await trainingApi.deleteJob(id);
    } catch (err) {
      toast('error', `Couldn't delete the job: ${errorMessage(err)}`);
      return false;
    }
    removeJobLocal(id);
    return true;
  },

  setTab(tab) {
    const s = get();
    if (s.tab === tab) {
      // Clicking the active tab returns to its list.
      if (tab === 'datasets' && s.datasetId) openTrainView('datasets', null);
      else if (tab === 'jobs' && s.jobId) openTrainView('jobs', null);
      else if (tab === 'jobs' && s.wizard) set({ wizard: null });
      else if (useApp.getState().section !== 'train') openTrainView(tab, null);
      return;
    }
    openTrainView(tab, null);
  },

  openDataset(id) {
    openTrainView('datasets', id);
  },

  openJob(id) {
    openTrainView('jobs', id);
    if (id && !get().jobs.some((j) => j.id === id) && !deletedJobIds.has(id)) void get().loadJob(id);
  },

  openWizard(prefill) {
    set({ wizard: { prefill: prefill ?? null, draft: null, step: initialWizardStep(prefill) } });
    openTrainView('jobs', null);
  },

  setWizardDraft(draft) {
    set((s) => (s.wizard && s.wizard.draft !== draft ? { wizard: { ...s.wizard, draft } } : s));
  },

  setWizardStep(step) {
    set((s) => (s.wizard && s.wizard.step !== step ? { wizard: { ...s.wizard, step } } : s));
  },

  closeWizard() {
    if (get().wizard) set({ wizard: null });
  },

  openCompare(models) {
    if (models && models.length > 0) {
      const unique = [...new Set(models.filter(Boolean))].slice(0, COMPARE_MAX_MODELS);
      set((s) => ({ compare: { ...s.compare, models: unique } }));
    }
    openTrainView('compare', null);
  },

  setCompare(patch) {
    set((s) => ({ compare: { ...s.compare, ...patch } }));
  },

  async runCompare(prompts) {
    const s = get();
    const c = s.compare;
    if (c.running) return;
    const models = c.models.slice(0, COMPARE_MAX_MODELS);
    const seq = ++compareSeq;
    set({ compare: { ...c, running: true, error: null, startedAt: Date.now() } });
    try {
      const results = await trainingApi.compare({
        models,
        ...(c.source === 'dataset' ? { evalDatasetId: c.datasetId } : { prompts }),
        judgeModel: c.judgeModel || null,
      });
      if (seq !== compareSeq) return;
      if (!Array.isArray(results)) throw new Error('Unexpected response from the server.');
      set((st) => ({ compare: { ...st.compare, running: false, results, resultModels: models, error: null } }));
    } catch (err) {
      if (seq !== compareSeq) return;
      set((st) => ({ compare: { ...st.compare, running: false, error: errorMessage(err) } }));
    }
  },

  clearCompareResults() {
    compareSeq++;
    set((s) => ({ compare: { ...s.compare, running: false, results: null, resultModels: [], error: null, startedAt: null } }));
  },
}));

// ───────────────────────────── internals ─────────────────────────────

function get(): TrainingState {
  return useTraining.getState();
}

function set(partial: Partial<TrainingState> | ((s: TrainingState) => Partial<TrainingState> | TrainingState)): void {
  useTraining.setState(partial);
}

async function loadJobQuiet(id: string): Promise<void> {
  try {
    const job = await trainingApi.getJob(id);
    if (isTrainingJob(job)) applyJob(job);
  } catch {
    // The detail view shows "doesn't exist anymore" for unknown ids.
  }
}

async function loadDatasetQuiet(id: string): Promise<void> {
  try {
    const dataset = await trainingApi.getDataset(id);
    if (isDatasetInfo(dataset) && !deletedDatasetIds.has(dataset.id)) set((s) => ({ datasets: upsertById(s.datasets, dataset) }));
  } catch {
    // `dataset_updated` brings it; the detail view shows "Loading dataset…" meanwhile.
  }
}

function applyJob(job: TrainingJob): void {
  if (deletedJobIds.has(job.id)) return;
  set((s) => {
    const live = s.liveLogs[job.id];
    const rest = live ? trimIncludedLog(job.logTail ?? '', live) : '';
    return {
      jobs: upsertById(s.jobs, job),
      liveLogs: rest ? (rest === live ? s.liveLogs : { ...s.liveLogs, [job.id]: rest }) : withoutKey(s.liveLogs, job.id),
    };
  });
}

/** Upserts a collector unless it was deleted or the local copy is newer (out-of-order REST response vs. event). */
function applyCollector(collector: DataCollector): void {
  if (deletedCollectorIds.has(collector.id) || deletedDatasetIds.has(collector.datasetId)) return;
  if (get().collectorsLoading) collectorsTouchedDuringLoad.add(collector.id);
  set((s) => {
    const existing = s.collectors.find((c) => c.id === collector.id);
    if (existing && existing.updatedAt > collector.updatedAt) return s;
    return { collectors: upsertById(s.collectors, collector) };
  });
}

/** Runs a collector REST action with a busy flag; the response (a DataCollector) is applied. */
async function collectorCall(id: string, action: CollectorAction, call: () => Promise<unknown>, failure: string): Promise<boolean> {
  const current = get().collectorBusy[id];
  // Stop is always allowed; other actions wait for the one in flight.
  if (current && action !== 'stop') return false;
  if (current === 'stop') return false;
  set((s) => ({ collectorBusy: { ...s.collectorBusy, [id]: action } }));
  try {
    const result = await call();
    if (isDataCollector(result)) applyCollector(result);
    return true;
  } catch (err) {
    toast('error', `${failure}: ${errorMessage(err)}`);
    return false;
  } finally {
    set((s) => (s.collectorBusy[id] === action ? { collectorBusy: withoutKey(s.collectorBusy, id) } : s));
  }
}

function removeCollectorLocal(id: string): void {
  deletedCollectorIds.add(id);
  const s = get();
  const patch: Partial<TrainingState> = {};
  if (s.collectors.some((c) => c.id === id)) patch.collectors = s.collectors.filter((c) => c.id !== id);
  if (id in s.collectorBusy) patch.collectorBusy = withoutKey(s.collectorBusy, id);
  if (patch.collectors || patch.collectorBusy) set(patch);
}

function removeJobLocal(id: string): void {
  deletedJobIds.add(id);
  const s = get();
  set({
    jobs: s.jobs.some((j) => j.id === id) ? s.jobs.filter((j) => j.id !== id) : s.jobs,
    liveLogs: withoutKey(s.liveLogs, id),
  });
  if (s.jobId === id) openTrainView('jobs', null, { replace: true });
}

function removeDatasetLocal(id: string): void {
  deletedDatasetIds.add(id);
  const s = get();
  if (s.datasets.some((d) => d.id === id)) set({ datasets: s.datasets.filter((d) => d.id !== id) });
  // A collector writes into exactly one dataset — it goes with it.
  for (const c of s.collectors) if (c.datasetId === id) removeCollectorLocal(c.id);
  if (s.datasetId === id) openTrainView('datasets', null, { replace: true });
  const wizard = get().wizard;
  if (wizard?.draft) {
    const draft = wizard.draft;
    if (draft.datasetIds.includes(id) || draft.evalDatasetId === id) {
      set({
        wizard: {
          ...wizard,
          draft: {
            ...draft,
            datasetIds: draft.datasetIds.filter((x) => x !== id),
            evalDatasetId: draft.evalDatasetId === id ? null : draft.evalDatasetId,
          },
        },
      });
    }
  }
  const compare = get().compare;
  if (compare.datasetId === id) set({ compare: { ...compare, datasetId: null } });
}

/** Mirror the section route into this store (and fetch a deep-linked job that isn't loaded). */
export function syncRouteSelection(r: Pick<SectionRouteState, 'trainView' | 'trainItemId'>): void {
  const next = routeSelection(r);
  const s = get();
  if (s.tab !== next.tab || s.datasetId !== next.datasetId || s.jobId !== next.jobId) set(next);
  if (next.jobId && s.loaded && !get().jobs.some((j) => j.id === next.jobId) && !deletedJobIds.has(next.jobId)) {
    void loadJobQuiet(next.jobId);
  }
}

useSectionRoute.subscribe((r, prev) => {
  if (r.trainView !== prev.trainView || r.trainItemId !== prev.trainItemId) syncRouteSelection(r);
});

export function handleTrainingEvent(e: ServerEvent): void {
  switch (e.type) {
    case 'training_env': {
      if (!e.status || typeof e.status !== 'object') return;
      const prevGpu = get().env?.gpuMemoryGb ?? null;
      set({ env: e.status });
      const catalog = get().baseModels;
      // A newly detected GPU changes which base models fit: refresh the catalog the UI already uses.
      if (catalog && (e.status.gpuMemoryGb ?? null) !== prevGpu && (e.status.gpuMemoryGb ?? null) !== catalog.gpuMemoryGb) {
        void get().loadBaseModels(true);
      }
      return;
    }
    case 'training_updated': {
      if (isTrainingJob(e.job)) applyJob(e.job);
      return;
    }
    case 'training_log': {
      if (typeof e.chunk !== 'string' || !e.chunk) return;
      if (e.jobId === 'env') {
        set((s) => ({ envLog: capTail(s.envLog + e.chunk, ENV_LOG_CAP) }));
        return;
      }
      if (deletedJobIds.has(e.jobId)) return;
      set((s) => ({ liveLogs: { ...s.liveLogs, [e.jobId]: capTail((s.liveLogs[e.jobId] ?? '') + e.chunk, LIVE_LOG_CAP) } }));
      return;
    }
    case 'dataset_updated': {
      const d = e.dataset;
      if (!isDatasetInfo(d) || deletedDatasetIds.has(d.id)) return;
      set((s) => ({ datasets: upsertById(s.datasets, d) }));
      return;
    }
    case 'dataset_deleted': {
      removeDatasetLocal(e.datasetId);
      return;
    }
    case 'collector_updated': {
      if (isDataCollector(e.collector)) applyCollector(e.collector);
      return;
    }
    case 'collector_deleted': {
      if (typeof e.collectorId === 'string') removeCollectorLocal(e.collectorId);
      return;
    }
    default:
      return;
  }
}

function installListeners(): void {
  if (listenersInstalled) return;
  listenersInstalled = true;
  socket.onEvent(handleTrainingEvent);
  socket.onStatus((connected) => {
    if (!connected) {
      sawDisconnect = true;
      return;
    }
    if (sawDisconnect && get().loaded) {
      sawDisconnect = false;
      void get().reload();
      if (get().baseModels) void get().loadBaseModels(true);
    }
  });
  if (hasWindow) syncRouteSelection(useSectionRoute.getState());
}

// ───────────────────────────── selectors (primitives or existing references) ─────────────────────────────

export function selectJob(s: TrainingState, id: string | null): TrainingJob | null {
  return id ? (s.jobs.find((j) => j.id === id) ?? null) : null;
}

export function selectDataset(s: TrainingState, id: string | null): DatasetInfo | null {
  return id ? (s.datasets.find((d) => d.id === id) ?? null) : null;
}

/** Job log tail plus live chunks (a string — stable for zustand equality). */
export function selectJobLog(s: TrainingState, id: string | null): string {
  const job = selectJob(s, id);
  if (!job) return '';
  const live = s.liveLogs[job.id];
  return live ? (job.logTail ?? '') + live : (job.logTail ?? '');
}

/** Queued + running jobs (drives the running indicators of the Train section). */
export function selectActiveJobCount(s: TrainingState): number {
  let n = 0;
  for (const j of s.jobs) if (j.status === 'running' || j.status === 'queued') n++;
  return n;
}

export function selectSetupRunning(s: TrainingState): boolean {
  return !!s.env?.setupRunning;
}

export function selectCollector(s: TrainingState, id: string | null): DataCollector | null {
  return id ? (s.collectors.find((c) => c.id === id) ?? null) : null;
}

/** The (newest) collector that fills a dataset. */
export function selectCollectorForDataset(s: TrainingState, datasetId: string | null): DataCollector | null {
  return datasetId ? collectorOfDataset(s.collectors, datasetId) : null;
}

export function selectCollectorBusy(s: TrainingState, id: string): CollectorAction | null {
  return s.collectorBusy[id] ?? null;
}

/** Collectors planning, building, running or converting right now. */
export function selectActiveCollectorCount(s: TrainingState): number {
  let n = 0;
  for (const c of s.collectors) if (isCollectorActive(c.status)) n++;
  return n;
}
