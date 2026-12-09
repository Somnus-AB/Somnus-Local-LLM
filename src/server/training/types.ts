import path from 'node:path';
import type {
  CreateSessionRequest,
  GlobalSettings,
  ModelInfo,
  PermissionMode,
  ServerEvent,
  Session,
  SessionSummary,
  TrainingEnvStatus,
  TrainingJob,
  TrainingMethod,
  TrainingMetricPoint,
  TrainingPhase,
} from '../../shared/protocol';
import type { RunInput, RunOutcome } from '../agent/types';
import type { OllamaClient } from '../ollama/types';
import type { CollectorDeps, CollectorService } from './collector';
import type { DatasetStore } from './datasets';
import type { HfClient } from './hf';
import type { OllamaOps } from './ollamaOps';
import type { PythonRunner } from './python';

/** Shared types of the Train backend (SPEC-PHASE3.md §5.2, §9.2). */

export interface TrainingPaths {
  /** <dataDir>/training */
  root: string;
  venv: string;
  llamaCpp: string;
  datasets: string;
  jobs: string;
  /** HF_HOME */
  hfCache: string;
  envSetupLog: string;
  envStatusFile: string;
  /** verified base-model catalog cache (24 h) */
  baseModelsCache: string;
}

export function trainingPaths(dataDir: string): TrainingPaths {
  const root = path.join(path.resolve(dataDir), 'training');
  return {
    root,
    venv: path.join(root, 'venv'),
    llamaCpp: path.join(root, 'llama.cpp'),
    datasets: path.join(root, 'datasets'),
    jobs: path.join(root, 'jobs'),
    hfCache: path.join(root, 'hf-cache'),
    envSetupLog: path.join(root, 'env-setup.log'),
    envStatusFile: path.join(root, 'env-status.json'),
    baseModelsCache: path.join(root, 'base-models-cache.json'),
  };
}

export interface SessionLookup {
  get(id: string): Session | undefined;
}

/** What Train needs from the session store: reading chat sessions (datasets) and creating hidden collector sessions. */
export interface TrainingSessionStore extends SessionLookup {
  create(req: CreateSessionRequest, settings: GlobalSettings): Session;
  save(session: Session, opts?: { touch?: boolean }): void;
  flush(id: string): Promise<void>;
  summary(session: Session): SessionSummary;
}

/** What data collectors need from the run manager (src/server/runs.ts RunManager satisfies it). */
export interface TrainingRunManager {
  runAndWait(sessionId: string, input: RunInput, opts?: { maxAgentTurns?: number; permissionMode?: PermissionMode }): Promise<RunOutcome>;
  abort(sessionId: string): boolean;
  forceStop(sessionId: string): boolean;
}

/**
 * Dependencies of createTrainingService (src/server/app.ts, from the Services container):
 * `{ dataDir: services.dataDir, getSettings: () => services.getSettings(), getOllama: () => services.getOllama(),
 *    broadcast: (e) => services.hub.broadcast(e), sessions: services.store, runs: services.runs }`
 * The optional members are test seams.
 */
export interface TrainingServiceDeps {
  dataDir: string;
  getSettings(): GlobalSettings;
  getOllama(): OllamaClient;
  broadcast(event: ServerEvent): void;
  /** `services.store` */
  sessions: TrainingSessionStore;
  /** `services.runs` — builder turns of data collectors */
  runs: TrainingRunManager;
  /** data collector service factory (default: ./collector createCollectorService) */
  createCollectorService?(deps: CollectorDeps): CollectorService;
  /** default: venv python via python.ts */
  pythonRunner?: PythonRunner;
  /** default: Ollama CLI + REST */
  ollamaOps?: OllamaOps;
  /** default: Hugging Face over the network */
  hfClient?: HfClient;
  /** used for URL dataset sources */
  fetch?: typeof fetch;
  /** default: resolvePythonDir() */
  pythonDir?: string | null;
  /** override job runners per method (tests) */
  runners?: Partial<Record<TrainingMethod, JobRunner>>;
  /** event throttle for training_updated (ms), default 1000 */
  jobEventThrottleMs?: number;
  /** don't probe Python / the GPU automatically (tests) */
  disableAutoEnvProbe?: boolean;
  /** GPU memory used by the base-model catalog (default: environment status / system GPU detection) */
  getVramGb?(): Promise<number | null>;
  /** base-model verification cache lifetime (ms), default 24 h */
  baseModelCacheTtlMs?: number;
}

/** What job runners need from the environment manager. */
export interface JobEnv {
  status(): TrainingEnvStatus;
  refresh(): Promise<TrainingEnvStatus>;
  /** llama.cpp convert_hf_to_gguf.py when installed */
  converterPath(): string | null;
}

export interface JobContext {
  readonly job: TrainingJob;
  /** <training>/jobs/<id> (== job.artifactsDir) */
  readonly dir: string;
  readonly paths: TrainingPaths;
  readonly signal: AbortSignal;
  readonly ollama: OllamaClient;
  readonly ops: OllamaOps;
  readonly python: PythonRunner;
  readonly hf: HfClient;
  readonly fetch: typeof fetch;
  readonly datasets: DatasetStore;
  readonly env: JobEnv;
  readonly sessions: SessionLookup;
  settings(): GlobalSettings;
  /** Installed Ollama models (fresh list). */
  models(): Promise<ModelInfo[]>;
  /** Best installed teacher / judge models, largest capable first (see baseModels.rankTeachers). */
  suggestTeachers(): Promise<string[]>;
  /** Sets phase (+ detail/progress when given), persists and emits. */
  setPhase(phase: TrainingPhase, detail?: string | null, progress?: number | null): void;
  setProgress(progress: number | null, detail?: string | null): void;
  addMetric(point: Omit<TrainingMetricPoint, 'time'> & { time?: number }): void;
  /** Call after mutating ctx.job directly (rounds, evals, …): persists (throttled) and emits. */
  changed(): void;
  /** Appends to train.log, logTail and streams training_log. */
  log(text: string): void;
  /** Unloads Ollama models to free VRAM (logged). */
  unloadOllama(): Promise<void>;
  saveNow(): Promise<void>;
}

export type JobRunner = (ctx: JobContext) => Promise<void>;
