import type {
  ApproveCollectorRequest,
  CreateCollectorRequest,
  DataCollector,
  ReviseCollectorRequest,
  UpdateCollectorRequest,
} from '../../shared/collector';
import { CLIENT_HEADER, type Session } from '../../shared/protocol';
import type {
  AddDatasetExamplesRequest,
  AddDatasetSourceRequest,
  ClaudeProjectInfo,
  BaseModelCatalog,
  ChatExample,
  CompareRequest,
  CompareResult,
  CreateDatasetRequest,
  CreateTrainingJobRequest,
  DatasetExamplesPage,
  DatasetInfo,
  DatasetSource,
  HfDatasetHit,
  HfDatasetInfo,
  HfModelHit,
  PreferenceExample,
  SetupTrainingEnvRequest,
  TrainingEnvStatus,
  TrainingJob,
  TrainingJobConfig,
  TrainingSample,
} from '../../shared/training';
import { request } from './rest';

/** REST client for the Train section (SPEC-PHASE3.md §5.1, prefix /api/training). */

const BASE = '/api/training';
const enc = encodeURIComponent;

/** Error thrown by `uploadText` (same message semantics as rest.ts: the server's `{ error }` when present). */
export class TrainingUploadError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = 'TrainingUploadError';
  }
}

/** POST a raw text body (JSONL upload). rest.ts `request` always JSON-encodes, so this sends text/plain itself. */
async function uploadText<T>(path: string, text: string): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, {
      method: 'POST',
      headers: {
        [CLIENT_HEADER]: '1',
        Accept: 'application/json',
        'Content-Type': 'text/plain; charset=utf-8',
      },
      body: text,
      cache: 'no-store',
    });
  } catch {
    throw new TrainingUploadError("Can't reach the Somnus server. Is it running?", 0);
  }
  const raw = await res.text().catch(() => '');
  let data: unknown = null;
  if (raw) {
    try {
      data = JSON.parse(raw);
    } catch {
      data = null;
    }
  }
  if (!res.ok) {
    const message =
      data && typeof data === 'object' && typeof (data as { error?: unknown }).error === 'string'
        ? (data as { error: string }).error
        : res.statusText || `Upload failed (HTTP ${res.status})`;
    throw new TrainingUploadError(message, res.status);
  }
  return data as T;
}

export const trainingApi = {
  // ── environment ──
  getEnv: () => request<TrainingEnvStatus>('GET', `${BASE}/env`),
  refreshEnv: () => request<TrainingEnvStatus>('POST', `${BASE}/env/refresh`),
  /** Starts (or resumes) the environment setup; output streams as `training_log` with jobId 'env'. */
  setupEnv: (device: SetupTrainingEnvRequest['device']) =>
    request<TrainingEnvStatus>('POST', `${BASE}/env/setup`, { device } satisfies SetupTrainingEnvRequest),

  // ── datasets ──
  listDatasets: () => request<DatasetInfo[]>('GET', `${BASE}/datasets`),
  createDataset: (req: CreateDatasetRequest) => request<DatasetInfo>('POST', `${BASE}/datasets`, req),
  getDataset: (id: string) => request<DatasetInfo>('GET', `${BASE}/datasets/${enc(id)}`),
  deleteDataset: (id: string) => request<unknown>('DELETE', `${BASE}/datasets/${enc(id)}`),
  /** Starts a build; progress arrives as `dataset_updated`. */
  addSource: (id: string, source: DatasetSource) =>
    request<DatasetInfo>('POST', `${BASE}/datasets/${enc(id)}/sources`, { source } satisfies AddDatasetSourceRequest),
  /** `source` narrows the page to one source (`exampleSourceKey`: a source kind or `collector:<id>`). */
  getExamples: (id: string, offset: number, limit: number, source?: string | null) =>
    request<DatasetExamplesPage>(
      'GET',
      `${BASE}/datasets/${enc(id)}/examples?offset=${Math.max(0, Math.floor(offset))}&limit=${Math.max(1, Math.floor(limit))}${
        source ? `&source=${enc(source)}` : ''
      }`,
    ),
  addExamples: (id: string, examples: (ChatExample | PreferenceExample)[]) =>
    request<DatasetInfo>('POST', `${BASE}/datasets/${enc(id)}/examples`, { examples } satisfies AddDatasetExamplesRequest),
  deleteExample: (id: string, index: number) =>
    request<unknown>('DELETE', `${BASE}/datasets/${enc(id)}/examples/${Math.max(0, Math.floor(index))}`),
  /** JSONL text body; the original file name travels in `?filename=`. */
  uploadJsonl: (id: string, filename: string, text: string) =>
    uploadText<DatasetInfo>(`${BASE}/datasets/${enc(id)}/upload?filename=${enc(filename)}`, text),

  // ── Claude Code chats ──
  claudeProjects: () => request<ClaudeProjectInfo[]>('GET', `${BASE}/claude/projects`),

  // ── Hugging Face ──
  searchHfDatasets: (q: string) => request<HfDatasetHit[]>('GET', `${BASE}/hf/datasets?q=${enc(q)}`),
  /** `config`/`split` select which subset the columns & preview describe (the first one when omitted). */
  hfDatasetInfo: (repo: string, config?: string | null, split?: string | null) => {
    const params = new URLSearchParams();
    if (config) params.set('config', config);
    if (split) params.set('split', split);
    const qs = params.toString();
    return request<HfDatasetInfo>('GET', `${BASE}/hf/datasets/${enc(repo)}/info${qs ? `?${qs}` : ''}`);
  },
  searchHfModels: (q: string) => request<HfModelHit[]>('GET', `${BASE}/hf/models?q=${enc(q)}`),

  // ── base models (SPEC-PHASE3.md §9.2) ──
  /** Curated trainable base models with VRAM fit, installed-Ollama matches and suggested teachers. */
  getBaseModels: () => request<BaseModelCatalog>('GET', `${BASE}/base-models`),

  // ── jobs ──
  listJobs: () => request<TrainingJob[]>('GET', `${BASE}/jobs`),
  createJob: (config: TrainingJobConfig) =>
    request<TrainingJob>('POST', `${BASE}/jobs`, { config } satisfies CreateTrainingJobRequest),
  getJob: (id: string) => request<TrainingJob>('GET', `${BASE}/jobs/${enc(id)}`),
  stopJob: (id: string) => request<unknown>('POST', `${BASE}/jobs/${enc(id)}/stop`),
  /** Continues a stopped/failed LoRA job from its last checkpoint (`job.resumable`). */
  resumeJob: (id: string) => request<TrainingJob>('POST', `${BASE}/jobs/${enc(id)}/resume`),
  deleteJob: (id: string) => request<unknown>('DELETE', `${BASE}/jobs/${enc(id)}`),
  getSamples: (id: string, round?: number | null) =>
    request<TrainingSample[]>(
      'GET',
      `${BASE}/jobs/${enc(id)}/samples${round !== undefined && round !== null ? `?round=${Math.floor(round)}` : ''}`,
    ),

  // ── compare ──
  compare: (req: CompareRequest) => request<CompareResult[]>('POST', `${BASE}/compare`, req),

  // ── data collectors (SPEC-PHASE3.md §10.2, prefix /api/training/collectors) ──
  listCollectors: () => request<DataCollector[]>('GET', `${BASE}/collectors`),
  /** Returns the collector in 'planning'; the plan arrives via `collector_updated`. */
  createCollector: (req: CreateCollectorRequest) => request<DataCollector>('POST', `${BASE}/collectors`, req),
  getCollector: (id: string) => request<DataCollector>('GET', `${BASE}/collectors/${enc(id)}`),
  updateCollector: (id: string, patch: UpdateCollectorRequest) =>
    request<DataCollector>('PATCH', `${BASE}/collectors/${enc(id)}`, patch),
  approveCollector: (id: string, approvedSourceIds: string[]) =>
    request<DataCollector>('POST', `${BASE}/collectors/${enc(id)}/approve`, { approvedSourceIds } satisfies ApproveCollectorRequest),
  runCollector: (id: string) => request<DataCollector>('POST', `${BASE}/collectors/${enc(id)}/run`),
  stopCollector: (id: string) => request<DataCollector>('POST', `${BASE}/collectors/${enc(id)}/stop`),
  reviseCollector: (id: string, instruction: string) =>
    request<DataCollector>('POST', `${BASE}/collectors/${enc(id)}/revise`, { instruction } satisfies ReviseCollectorRequest),
  /** Keeps the dataset and its examples. */
  deleteCollector: (id: string) => request<{ ok: true }>('DELETE', `${BASE}/collectors/${enc(id)}`),
  /** The hidden code session that builds / revises a collector (read-only transcript). */
  getCollectorSession: (sessionId: string) => request<Session>('GET', `/api/sessions/${enc(sessionId)}?includeChildren=1`),
};

export type TrainingApi = typeof trainingApi;
