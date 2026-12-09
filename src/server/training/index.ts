import fs from 'node:fs';
import path from 'node:path';
import type { Router } from 'express';
import type { Session } from '../../shared/protocol';
import { BaseModelCatalogService } from './baseModels';
import { createCollectorService, type CollectorDeps, type CollectorService } from './collector';
import { DatasetStore, type DatasetBuildDeps } from './datasets';
import { EnvManager } from './env';
import { createHfClient } from './hf';
import { JobManager } from './jobs';
import { runLoraJob } from './lora';
import { runModelfileJob } from './modelfile';
import { createOllamaOps } from './ollamaOps';
import { buildPythonEnv, createPythonRunner, resolvePythonDir, venvPython } from './python';
import { runRlJob } from './rl';
import { createTrainingRouter } from './router';
import { trainingPaths, type TrainingServiceDeps } from './types';

/**
 * Train service entry point (SPEC-PHASE3.md §5, §9.2, §10.2).
 *
 * Wiring (src/server/app.ts):
 *   const training = createTrainingService({
 *     dataDir: services.dataDir,
 *     getSettings: () => services.getSettings(),
 *     getOllama: () => services.getOllama(),
 *     broadcast: (event) => services.hub.broadcast(event),
 *     sessions: services.store,
 *     runs: services.runs,
 *   });
 *   app.use('/api', apiGuard, express.json({ limit: '25mb' }), createApiRouter(services), training.router, …);
 *   // on close, BEFORE services.close(): await training.shutdown();
 *
 * Every route of `training.router` starts with `/training` (mounted under `/api`), including the data collectors
 * (`/training/collectors`, S-collector's router). Creating the service loads datasets and jobs (jobs that were running
 * become stopped "Interrupted by restart.") and re-arms collector schedules (`collectors.recover()`).
 */

export type { TrainingServiceDeps, TrainingRunManager, TrainingSessionStore } from './types';

export interface TrainingService {
  router: Router;
  /** Stops data collectors, running jobs (they become stopped "Interrupted by restart."), dataset builds and the env setup. */
  shutdown(): Promise<void>;
  env: EnvManager;
  datasets: DatasetStore;
  jobs: JobManager;
  catalog: BaseModelCatalogService;
  collectors: CollectorService;
  /**
   * VRAM of the discrete GPU the training environment sees, in GB (null without one or before the probe ran). Reinforce
   * sizes its fallback builder model with it (SPEC-PHASE3 §13.1.2).
   */
  getVramGb(): Promise<number | null>;
}

/** Hidden Code session that builds / revises a data collector (Session.origin = collector; persisted; summary broadcast). */
export function createCollectorSession(
  deps: Pick<TrainingServiceDeps, 'sessions' | 'getSettings' | 'broadcast'>,
  opts: { title: string; workspace: string; collectorId: string; datasetId: string; model: string },
): Session {
  const workspace = path.resolve(opts.workspace);
  fs.mkdirSync(workspace, { recursive: true });
  const session = deps.sessions.create(
    {
      mode: 'code',
      workspace,
      title: opts.title,
      settings: { model: opts.model, permissionMode: 'bypass' },
    },
    deps.getSettings(),
  );
  session.origin = { kind: 'collector', collectorId: opts.collectorId, datasetId: opts.datasetId };
  deps.sessions.save(session, { touch: false });
  void deps.sessions.flush(session.id).catch(() => undefined);
  try {
    deps.broadcast({ type: 'session_updated', summary: deps.sessions.summary(session) });
  } catch {
    /* a broadcast failure must not fail the collector */
  }
  return session;
}

export function createTrainingService(deps: TrainingServiceDeps): TrainingService {
  const paths = trainingPaths(deps.dataDir);
  fs.mkdirSync(paths.root, { recursive: true });
  const pythonDir = deps.pythonDir !== undefined ? deps.pythonDir : resolvePythonDir();
  const python =
    deps.pythonRunner ??
    createPythonRunner({
      python: () => venvPython(paths.venv),
      pythonDir: pythonDir ?? '',
      env: () =>
        buildPythonEnv({
          pythonDir: pythonDir ?? '',
          hfHome: paths.hfCache,
          hfToken: deps.getSettings().huggingfaceToken || null,
        }),
    });
  const env = new EnvManager({
    paths,
    pythonDir,
    python,
    emitStatus: (status) => deps.broadcast({ type: 'training_env', status }),
    emitLog: (chunk) => deps.broadcast({ type: 'training_log', jobId: 'env', chunk }),
    ...(deps.disableAutoEnvProbe ? { detectGpu: async () => null, findPython: () => null } : {}),
  });
  const ops = deps.ollamaOps ?? createOllamaOps({ baseUrl: () => deps.getOllama().baseUrl });
  const hf = deps.hfClient ?? createHfClient({ token: () => deps.getSettings().huggingfaceToken });
  const fetchFn = deps.fetch ?? fetch;

  const datasets = new DatasetStore({ dir: paths.datasets, emit: (e) => deps.broadcast(e) });
  datasets.load();

  const getVramGb =
    deps.getVramGb ??
    (async () => {
      const status = env.status();
      if ((status.device === 'rocm' || status.device === 'cuda') && status.gpuMemoryGb) return status.gpuMemoryGb;
      const gpu = await env.systemGpuInfo();
      return gpu && !gpu.integrated && (gpu.vendor === 'amd' || gpu.vendor === 'nvidia') ? gpu.memoryGb : null;
    });
  const catalog = new BaseModelCatalogService({
    hf,
    listModels: () => deps.getOllama().listModels(),
    getVramGb,
    hfHome: paths.hfCache,
    cacheFile: paths.baseModelsCache,
    ttlMs: deps.baseModelCacheTtlMs,
  });

  const jobs = new JobManager({
    paths,
    emit: (e) => deps.broadcast(e),
    getSettings: () => deps.getSettings(),
    getOllama: () => deps.getOllama(),
    ops,
    python,
    hf,
    fetch: fetchFn,
    datasets,
    env,
    sessions: deps.sessions,
    runners: { modelfile: runModelfileJob, lora: runLoraJob, rl: runRlJob, ...deps.runners },
    resolveAutoBaseModel: async () => (await catalog.resolveAuto()).id,
    suggestTeachers: () => catalog.suggestTeachers(),
    eventThrottleMs: deps.jobEventThrottleMs,
  });
  jobs.load();

  const collectorDeps: CollectorDeps = {
    getOllama: () => deps.getOllama(),
    getSettings: () => deps.getSettings(),
    broadcast: (event) => deps.broadcast(event),
    dataDir: () => path.resolve(deps.dataDir),
    runs: {
      runAndWait: (sessionId, input, opts) => deps.runs.runAndWait(sessionId, input, opts),
      abort: (sessionId) => deps.runs.abort(sessionId),
      forceStop: (sessionId) => deps.runs.forceStop(sessionId),
    },
    createChildSession: (opts) => createCollectorSession(deps, opts),
    datasets: {
      get: (id) => datasets.get(id),
      create: (req) => datasets.create(req),
      appendExamples: (id, examples, source) => datasets.appendExamples(id, examples, source),
      exampleHashes: (id) => datasets.exampleHashes(id),
    },
    hfSearchDatasets: (query, limit) => hf.searchDatasets(query, limit),
  };
  const collectors = (deps.createCollectorService ?? createCollectorService)(collectorDeps);
  try {
    collectors.recover();
  } catch (err) {
    console.error('[localclaude] could not restore data collectors:', (err as Error).message);
  }

  const buildDeps: DatasetBuildDeps = { ollama: () => deps.getOllama(), hf, fetch: fetchFn, sessions: deps.sessions };
  const router = createTrainingRouter({
    env,
    datasets,
    jobs,
    hf,
    catalog,
    buildDeps,
    getOllama: () => deps.getOllama(),
    autoEnvProbe: !deps.disableAutoEnvProbe,
    collectors: collectors.router,
  });

  let closing: Promise<void> | null = null;
  return {
    router,
    env,
    datasets,
    jobs,
    catalog,
    collectors,
    getVramGb,
    shutdown() {
      if (!closing) {
        closing = (async () => {
          // Collectors first: a collector run may still append examples to a dataset.
          await collectors.shutdown().catch((err) => console.error('[localclaude] could not stop data collectors:', (err as Error).message));
          await jobs.shutdown();
          await datasets.shutdown();
          await env.shutdown();
        })();
      }
      return closing;
    },
  };
}
