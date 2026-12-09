import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import type {
  GlobalSettings,
  RLConfig,
  ServerEvent,
  TrainingHyper,
  TrainingJob,
  TrainingJobConfig,
  TrainingMethod,
  TrainingSample,
} from '../../shared/protocol';
import type { OllamaClient } from '../ollama/types';
import { HttpError } from '../security';
import type { DatasetStore } from './datasets';
import { isValidRepoId, type HfClient } from './hf';
import { defaultHyper, loraResumePoint } from './lora';
import { OLLAMA_MODEL_NAME_RE, unloadAllModels, type OllamaOps } from './ollamaOps';
import type { PythonRunner } from './python';
import { slugModelName } from './rl';
import type { JobContext, JobEnv, JobRunner, SessionLookup, TrainingPaths } from './types';
import {
  LineTail,
  TRAINING_ID_RE,
  abortError,
  clampNumber,
  createThrottle,
  isAbortError,
  isPlainObject,
  newTrainingId,
  readJson,
  readJsonSync,
  removePath,
  sleep,
  writeJson,
} from './util';

/**
 * Training jobs (SPEC-PHASE3.md §5.2 "jobs.ts"): validation, a queue (one GPU job — LoRA / RL — at a time;
 * Specialize jobs run concurrently), persistence in `<training>/jobs/<id>/job.json` + `train.log`, throttled
 * `training_updated` (≤ 1/s) and `training_log` events, stop (kills the Python tree and cancels Ollama calls via
 * the abort signal) and restart recovery (active jobs become stopped "Interrupted by restart.").
 */

export const MAX_METRIC_POINTS = 2000;
export const INTERRUPTED_BY_RESTART = 'Interrupted by restart.';
export const GPU_METHODS: readonly TrainingMethod[] = ['lora', 'rl'];
export const AUTO = 'auto';

// ───────────────────────────── config ─────────────────────────────

export function defaultRlConfig(objective: string): RLConfig {
  return {
    objective,
    teacherModel: AUTO,
    judgeModel: AUTO,
    sources: { huggingface: true, synthetic: true, urls: [], folder: null },
    rounds: 4,
    promptsPerRound: 150,
    samplesPerPrompt: 4,
    evalSize: 40,
    targetScore: 90,
    algorithm: 'rft+dpo',
  };
}

/** Automatic "Become the best at …" (§9.2): only the objective is needed; base model and teacher resolve at start. */
export function autoRlJobConfig(objective: string): TrainingJobConfig {
  return {
    name: slugModelName(objective),
    method: 'rl',
    baseModel: AUTO,
    datasetIds: [],
    evalDatasetId: null,
    device: 'auto',
    hyper: defaultHyper('rl'),
    quantize: 'q4_K_M',
    systemPrompt: '',
    rl: defaultRlConfig(objective),
  };
}

function bad(message: string): HttpError {
  return new HttpError(400, message);
}

function normalizeHyper(raw: unknown, method: TrainingMethod): TrainingHyper {
  const d = defaultHyper(method);
  const h = isPlainObject(raw) ? raw : {};
  return {
    epochs: clampNumber(h.epochs, 0.1, 50, d.epochs),
    learningRate: clampNumber(h.learningRate, 1e-7, 1e-2, d.learningRate),
    loraRank: Math.round(clampNumber(h.loraRank, 1, 256, d.loraRank)),
    loraAlpha: Math.round(clampNumber(h.loraAlpha, 1, 512, d.loraAlpha)),
    batchSize: Math.round(clampNumber(h.batchSize, 1, 64, d.batchSize)),
    gradAccum: Math.round(clampNumber(h.gradAccum, 1, 256, d.gradAccum)),
    maxSeqLen: Math.round(clampNumber(h.maxSeqLen, 128, 32768, d.maxSeqLen)),
  };
}

function normalizeRl(raw: unknown, requireObjective: boolean): RLConfig {
  const r = isPlainObject(raw) ? raw : {};
  const objective = typeof r.objective === 'string' ? r.objective.trim().slice(0, 4000) : '';
  if (requireObjective && !objective) throw bad('Describe what the model should become the best at ("rl.objective").');
  const d = defaultRlConfig(objective);
  const modelName = (v: unknown) => (typeof v === 'string' && v.trim() && v.trim().toLowerCase() !== AUTO ? v.trim().slice(0, 200) : AUTO);
  const s = isPlainObject(r.sources) ? r.sources : {};
  const urls = Array.isArray(s.urls) ? [...new Set(s.urls.filter((u): u is string => typeof u === 'string').map((u) => u.trim()).filter(Boolean))] : [];
  for (const u of urls) {
    let ok = false;
    try {
      ok = ['http:', 'https:'].includes(new URL(u).protocol);
    } catch {
      ok = false;
    }
    if (!ok) throw bad(`Not an http(s) URL: ${u}`);
  }
  if (urls.length > 20) throw bad('At most 20 URLs.');
  let folder: string | null = null;
  if (typeof s.folder === 'string' && s.folder.trim()) {
    folder = s.folder.trim();
    if (!path.isAbsolute(folder) || !fs.existsSync(folder) || !fs.statSync(folder).isDirectory()) throw bad(`Folder not found: ${folder}`);
  }
  const algorithm = r.algorithm === 'rft' || r.algorithm === 'dpo' || r.algorithm === 'rft+dpo' ? r.algorithm : d.algorithm;
  const teacherModel = modelName(r.teacherModel);
  const judgeRaw = modelName(r.judgeModel);
  return {
    objective,
    teacherModel,
    judgeModel: judgeRaw,
    sources: {
      huggingface: typeof s.huggingface === 'boolean' ? s.huggingface : d.sources.huggingface,
      synthetic: typeof s.synthetic === 'boolean' ? s.synthetic : d.sources.synthetic,
      urls,
      folder,
    },
    rounds: Math.round(clampNumber(r.rounds, 1, 20, d.rounds)),
    promptsPerRound: Math.round(clampNumber(r.promptsPerRound, 5, 2000, d.promptsPerRound)),
    samplesPerPrompt: Math.round(clampNumber(r.samplesPerPrompt, 2, 16, d.samplesPerPrompt)),
    evalSize: Math.round(clampNumber(r.evalSize, 5, 500, d.evalSize)),
    targetScore: clampNumber(r.targetScore, 1, 100, d.targetScore),
    algorithm,
  };
}

/** Validates and normalizes a job config from a request (HttpError 400). "auto" values stay until the job starts. */
export function validateJobConfig(raw: unknown, ctx: { datasetExists(id: string): boolean }): TrainingJobConfig {
  if (!isPlainObject(raw)) throw bad('"config" must be an object.');
  const method = raw.method;
  if (method !== 'modelfile' && method !== 'lora' && method !== 'rl') throw bad('"method" must be "modelfile", "lora" or "rl".');
  const rl = method === 'rl' ? normalizeRl(raw.rl, true) : isPlainObject(raw.rl) ? normalizeRl(raw.rl, false) : null;

  let name = typeof raw.name === 'string' ? raw.name.trim().toLowerCase() : '';
  if (!name && rl?.objective) name = slugModelName(rl.objective);
  if (!name) throw bad('Choose a name for the new model.');
  if (name.includes(':')) throw bad('Use a model name without a tag (e.g. "sql-expert").');
  if (name.length > 60 || !OLLAMA_MODEL_NAME_RE.test(name)) throw bad('The model name may only contain lowercase letters, digits, ".", "_" and "-" (max 60).');

  let baseModel = typeof raw.baseModel === 'string' ? raw.baseModel.trim() : '';
  if (method === 'modelfile') {
    if (!baseModel || baseModel.toLowerCase() === AUTO) throw bad('Choose an installed Ollama model as the base.');
    if (baseModel.length > 200) throw bad('The base model name is too long.');
  } else if (!baseModel || baseModel.toLowerCase() === AUTO) {
    baseModel = AUTO;
  } else if (!path.isAbsolute(baseModel) && !(isValidRepoId(baseModel) && baseModel.includes('/'))) {
    throw bad(`"${baseModel}" is not a Hugging Face model id (owner/name).`);
  }

  const datasetIds = Array.isArray(raw.datasetIds) ? [...new Set(raw.datasetIds.filter((d): d is string => typeof d === 'string'))] : [];
  if (datasetIds.length > 50) throw bad('At most 50 datasets.');
  for (const id of datasetIds) if (!ctx.datasetExists(id)) throw bad(`Dataset ${id} was not found.`);
  if (method === 'lora' && datasetIds.length === 0) throw bad('Choose at least one dataset to fine-tune on.');
  const evalDatasetId = typeof raw.evalDatasetId === 'string' && raw.evalDatasetId ? raw.evalDatasetId : null;
  if (evalDatasetId && !ctx.datasetExists(evalDatasetId)) throw bad(`Dataset ${evalDatasetId} was not found.`);

  const systemPrompt = typeof raw.systemPrompt === 'string' ? raw.systemPrompt.trim() : '';
  if (systemPrompt.length > 20_000) throw bad('The system prompt is too long (max 20000 characters).');
  if (method === 'modelfile' && datasetIds.length === 0 && !systemPrompt) throw bad('Add a system prompt or choose a dataset to specialize the model with.');
  if (rl && method === 'rl') {
    const s = rl.sources;
    if (!s.huggingface && !s.synthetic && s.urls.length === 0 && !s.folder && datasetIds.length === 0) throw bad('Choose at least one data source.');
  }
  return {
    name,
    method,
    baseModel,
    datasetIds,
    evalDatasetId,
    device: raw.device === 'gpu' || raw.device === 'cpu' ? raw.device : 'auto',
    hyper: normalizeHyper(raw.hyper, method),
    quantize: raw.quantize === 'q8_0' || raw.quantize === 'f16' ? raw.quantize : 'q4_K_M',
    systemPrompt,
    rl,
  };
}

/** Resolves when `promise` settles or after `ms` (the timer never keeps the process alive). */
function settleWithin(promise: Promise<unknown>, ms: number): Promise<void> {
  return new Promise((resolve) => {
    const timer = setTimeout(resolve, ms);
    timer.unref?.();
    const done = () => {
      clearTimeout(timer);
      resolve();
    };
    promise.then(done, done);
  });
}

/** Keeps the newest 500 points and halves the density of older ones until ≤ max. */
export function downsampleMetrics<T>(points: T[], max = MAX_METRIC_POINTS): T[] {
  if (points.length <= max) return points;
  const keepTail = Math.min(500, Math.floor(max / 2));
  let head = points.slice(0, points.length - keepTail);
  const tail = points.slice(points.length - keepTail);
  while (head.length + tail.length > max) head = head.filter((_, i) => i % 2 === 0);
  return [...head, ...tail];
}

function sanitizeJob(raw: unknown, id: string, dir: string): TrainingJob | null {
  if (!isPlainObject(raw) || raw.id !== id || !isPlainObject(raw.config)) return null;
  const now = Date.now();
  const statuses = ['queued', 'running', 'completed', 'failed', 'stopped'];
  return {
    id,
    createdAt: typeof raw.createdAt === 'number' ? raw.createdAt : now,
    updatedAt: typeof raw.updatedAt === 'number' ? raw.updatedAt : now,
    config: raw.config as unknown as TrainingJobConfig,
    status: statuses.includes(raw.status as string) ? (raw.status as TrainingJob['status']) : 'failed',
    phase: typeof raw.phase === 'string' ? (raw.phase as TrainingJob['phase']) : 'failed',
    phaseDetail: typeof raw.phaseDetail === 'string' ? raw.phaseDetail : null,
    progress: typeof raw.progress === 'number' ? raw.progress : null,
    metrics: Array.isArray(raw.metrics) ? (raw.metrics as TrainingJob['metrics']) : [],
    rounds: Array.isArray(raw.rounds) ? (raw.rounds as TrainingJob['rounds']) : [],
    evals: Array.isArray(raw.evals) ? (raw.evals as TrainingJob['evals']) : [],
    outputModel: typeof raw.outputModel === 'string' ? raw.outputModel : null,
    artifactsDir: dir,
    logTail: typeof raw.logTail === 'string' ? raw.logTail : '',
    error: typeof raw.error === 'string' ? raw.error : null,
  };
}

// ───────────────────────────── manager ─────────────────────────────

export interface JobManagerOptions {
  paths: TrainingPaths;
  emit(event: ServerEvent): void;
  getSettings(): GlobalSettings;
  getOllama(): OllamaClient;
  ops: OllamaOps;
  python: PythonRunner;
  hf: HfClient;
  fetch: typeof fetch;
  datasets: DatasetStore;
  env: JobEnv;
  sessions: SessionLookup;
  runners: Record<TrainingMethod, JobRunner>;
  /** "auto" base model → Hugging Face repo id */
  resolveAutoBaseModel(): Promise<string>;
  suggestTeachers(): Promise<string[]>;
  /** training_updated throttle (ms), default 1000 */
  eventThrottleMs?: number;
  /** job.json save throttle (ms), default 2000 */
  saveThrottleMs?: number;
}

interface ActiveJob {
  controller: AbortController;
  done: Promise<void>;
  tail: LineTail;
  pendingLog: string[];
  fileLog: string[];
  fileWrite: Promise<void>;
  emitThrottle: ReturnType<typeof createThrottle>;
  saveThrottle: ReturnType<typeof createThrottle>;
  logThrottle: ReturnType<typeof createThrottle>;
  fileThrottle: ReturnType<typeof createThrottle>;
  stopMessage: string | null;
  interrupted: boolean;
}

export class JobManager {
  private readonly jobs = new Map<string, TrainingJob>();
  private readonly active = new Map<string, ActiveJob>();
  private readonly queue: string[] = [];
  private readonly saves = new Map<string, Promise<void>>();
  private closed = false;

  constructor(private readonly opts: JobManagerOptions) {}

  dirOf(id: string): string {
    return path.join(this.opts.paths.jobs, id);
  }

  /** Loads jobs; queued/running ones (the previous process ended) become stopped. */
  load(): void {
    fs.mkdirSync(this.opts.paths.jobs, { recursive: true });
    for (const name of fs.readdirSync(this.opts.paths.jobs)) {
      if (!TRAINING_ID_RE.test(name) || !name.startsWith('job_')) continue;
      const dir = this.dirOf(name);
      const job = sanitizeJob(readJsonSync(path.join(dir, 'job.json')), name, dir);
      if (!job) continue;
      if (job.status === 'running' || job.status === 'queued') {
        job.error = job.status === 'running' ? INTERRUPTED_BY_RESTART : 'Not started: Somnus restarted before this job ran.';
        job.status = 'stopped';
        job.phase = 'stopped';
        job.phaseDetail = null;
        job.progress = null;
        this.jobs.set(name, job);
        void this.persist(job);
      } else {
        this.jobs.set(name, job);
      }
    }
  }

  list(): TrainingJob[] {
    return [...this.jobs.values()].sort((a, b) => b.createdAt - a.createdAt).map((j) => this.snapshot(j));
  }

  get(id: string): TrainingJob | undefined {
    const job = this.jobs.get(id);
    return job ? this.snapshot(job) : undefined;
  }

  require(id: string): TrainingJob {
    const job = this.get(id);
    if (!job) throw new HttpError(404, 'Training job not found.');
    return job;
  }

  isActive(id: string): boolean {
    return this.active.has(id);
  }

  private snapshot(job: TrainingJob): TrainingJob {
    const state = this.active.get(job.id);
    if (state) job.logTail = state.tail.toString();
    const copy = structuredClone(job);
    delete copy.resumable;
    if (!state && this.canResumeStatus(job)) copy.resumable = loraResumePoint(this.dirOf(job.id));
    return copy;
  }

  private canResumeStatus(job: TrainingJob): boolean {
    return (job.status === 'stopped' || job.status === 'failed') && job.config.method === 'lora';
  }

  /**
   * Re-queues a stopped or failed LoRA job in its own folder: finished stages are kept and the interrupted one
   * continues from its newest checkpoint (saved every 50 steps), so a run cut off by a stop, a restart or an
   * out-of-memory error does not start over. Nothing runs unless someone asked for it through this call.
   */
  async resume(id: string): Promise<TrainingJob> {
    if (this.closed) throw new HttpError(503, 'Somnus is shutting down.');
    const job = this.jobs.get(id);
    if (!job) throw new HttpError(404, 'Training job not found.');
    if (this.active.has(id) || job.status === 'queued' || job.status === 'running') throw new HttpError(409, 'This job is already queued or running.');
    if (job.status === 'completed') throw new HttpError(409, 'This job has already finished.');
    if (job.config.method !== 'lora') throw new HttpError(400, 'Only LoRA fine-tune jobs can be continued. Start this job again instead.');
    const point = loraResumePoint(this.dirOf(id));
    if (!point) {
      throw new HttpError(
        409,
        'This job stopped before its first checkpoint was saved (one is saved every 50 training steps), so there is nothing to continue from. Start a new job with the same settings instead.',
      );
    }
    const clash = [...this.jobs.values()].find((j) => j.id !== id && (j.status === 'queued' || j.status === 'running') && j.config.name === job.config.name);
    if (clash) throw new HttpError(409, `A job that creates "${job.config.name}" is already queued or running.`);

    job.status = 'queued';
    job.phase = 'queued';
    job.phaseDetail = null;
    job.progress = null;
    job.error = null;
    job.updatedAt = Date.now();
    this.queue.push(id);
    this.pump();
    if (job.status === 'queued') job.phaseDetail = 'Waiting for the current GPU training job to finish.';
    await this.persist(job);
    this.emitJob(job);
    return this.snapshot(job);
  }

  private persist(job: TrainingJob): Promise<void> {
    const data = this.snapshot(job);
    const prev = this.saves.get(job.id) ?? Promise.resolve();
    const next = prev
      .catch(() => {})
      .then(() => (this.jobs.has(job.id) ? writeJson(path.join(this.dirOf(job.id), 'job.json'), data) : undefined))
      .catch((err) => console.error(`[localclaude] could not save training job ${job.id}:`, (err as Error).message));
    this.saves.set(job.id, next);
    return next;
  }

  private emitJob(job: TrainingJob): void {
    if (this.jobs.has(job.id)) this.opts.emit({ type: 'training_updated', job: this.snapshot(job) });
  }

  async create(raw: unknown): Promise<TrainingJob> {
    if (this.closed) throw new HttpError(503, 'Somnus is shutting down.');
    const config = validateJobConfig(raw, { datasetExists: (id) => this.opts.datasets.has(id) });
    const clash = [...this.jobs.values()].find((j) => (j.status === 'queued' || j.status === 'running') && j.config.name === config.name);
    if (clash) throw new HttpError(409, `A job that creates "${config.name}" is already queued or running.`);
    const id = newTrainingId('job');
    const dir = this.dirOf(id);
    await fsp.mkdir(dir, { recursive: true });
    const now = Date.now();
    const job: TrainingJob = {
      id,
      createdAt: now,
      updatedAt: now,
      config,
      status: 'queued',
      phase: 'queued',
      phaseDetail: null,
      progress: null,
      metrics: [],
      rounds: [],
      evals: [],
      outputModel: null,
      artifactsDir: dir,
      logTail: '',
      error: null,
    };
    this.jobs.set(id, job);
    this.queue.push(id);
    this.pump();
    if (job.status === 'queued') job.phaseDetail = 'Waiting for the current GPU training job to finish.';
    await this.persist(job);
    this.emitJob(job);
    return this.snapshot(job);
  }

  private gpuBusy(): boolean {
    for (const id of this.active.keys()) {
      const job = this.jobs.get(id);
      if (job && GPU_METHODS.includes(job.config.method)) return true;
    }
    return false;
  }

  private pump(): void {
    if (this.closed) return;
    for (let i = 0; i < this.queue.length; ) {
      const job = this.jobs.get(this.queue[i]);
      if (!job || job.status !== 'queued') {
        this.queue.splice(i, 1);
        continue;
      }
      if (GPU_METHODS.includes(job.config.method) && this.gpuBusy()) {
        i++;
        continue;
      }
      this.queue.splice(i, 1);
      this.start(job);
    }
  }

  private start(job: TrainingJob): void {
    const id = job.id;
    const logFile = path.join(this.dirOf(id), 'train.log');
    const state: ActiveJob = {
      controller: new AbortController(),
      done: Promise.resolve(),
      tail: LineTail.from(job.logTail),
      pendingLog: [],
      fileLog: [],
      fileWrite: Promise.resolve(),
      emitThrottle: createThrottle(this.opts.eventThrottleMs ?? 1000, () => this.emitJob(job)),
      saveThrottle: createThrottle(this.opts.saveThrottleMs ?? 2000, () => void this.persist(job)),
      logThrottle: createThrottle(250, () => {
        if (state.pendingLog.length === 0) return;
        this.opts.emit({ type: 'training_log', jobId: id, chunk: state.pendingLog.splice(0).join('') });
      }),
      fileThrottle: createThrottle(500, () => {
        if (state.fileLog.length === 0) return;
        const chunk = state.fileLog.splice(0).join('');
        state.fileWrite = state.fileWrite.then(() => fsp.appendFile(logFile, chunk, 'utf8').catch(() => {}));
      }),
      stopMessage: null,
      interrupted: false,
    };
    job.status = 'running';
    job.phase = 'preparing';
    job.phaseDetail = null;
    job.progress = null;
    job.error = null;
    this.active.set(id, state);
    state.done = this.run(job, state).finally(async () => {
      state.emitThrottle.cancel();
      state.saveThrottle.cancel();
      state.logThrottle.flush();
      state.fileThrottle.flush();
      await state.fileWrite;
      job.logTail = state.tail.toString();
      this.active.delete(id);
      await this.persist(job);
      this.emitJob(job);
      this.pump();
    });
  }

  private context(job: TrainingJob, state: ActiveJob): JobContext {
    const opts = this.opts;
    const changed = () => {
      job.updatedAt = Date.now();
      state.emitThrottle.schedule();
      state.saveThrottle.schedule();
    };
    const log = (text: string) => {
      if (!text) return;
      const chunk = text.endsWith('\n') ? text : `${text}\n`;
      state.tail.push(chunk);
      state.pendingLog.push(chunk);
      state.fileLog.push(chunk);
      state.logThrottle.schedule();
      state.fileThrottle.schedule();
    };
    return {
      job,
      dir: this.dirOf(job.id),
      paths: opts.paths,
      signal: state.controller.signal,
      get ollama() {
        return opts.getOllama();
      },
      ops: opts.ops,
      python: opts.python,
      hf: opts.hf,
      fetch: opts.fetch,
      datasets: opts.datasets,
      env: opts.env,
      sessions: opts.sessions,
      settings: () => opts.getSettings(),
      models: () => opts.getOllama().listModels(true),
      suggestTeachers: () => opts.suggestTeachers(),
      setPhase: (phase, detail, progress) => {
        job.phase = phase;
        if (detail !== undefined) job.phaseDetail = detail;
        if (progress !== undefined) job.progress = progress;
        changed();
      },
      setProgress: (progress, detail) => {
        job.progress = progress === null ? null : Math.max(0, Math.min(1, progress));
        if (detail !== undefined) job.phaseDetail = detail;
        changed();
      },
      addMetric: (point) => {
        job.metrics.push({ ...point, time: point.time ?? Date.now() });
        if (job.metrics.length > MAX_METRIC_POINTS) job.metrics = downsampleMetrics(job.metrics);
        changed();
      },
      changed,
      log,
      unloadOllama: async () => {
        await unloadAllModels(opts.ops, log, state.controller.signal);
      },
      saveNow: () => this.persist(job),
    };
  }

  /** Resolves "auto" base model / teacher / judge (recorded in the job). */
  private async resolveAuto(ctx: JobContext): Promise<void> {
    const config = ctx.job.config;
    if (config.method !== 'modelfile' && config.baseModel === AUTO) {
      ctx.setPhase('preparing', 'Choosing a base model that fits this machine', null);
      config.baseModel = await this.opts.resolveAutoBaseModel();
      ctx.log(`Base model "auto" → ${config.baseModel}.`);
      ctx.changed();
    }
    const rl = config.rl;
    if (rl && (rl.teacherModel === AUTO || rl.judgeModel === AUTO)) {
      if (rl.teacherModel === AUTO) {
        const teachers = await this.opts.suggestTeachers();
        if (teachers.length === 0) {
          if (config.method === 'rl') throw new Error('No teacher model is installed in Ollama. Install a strong model (for example qwen3:8b or larger).');
        } else {
          rl.teacherModel = teachers[0];
          ctx.log(`Teacher "auto" → ${rl.teacherModel}.`);
        }
      }
      if (rl.judgeModel === AUTO && rl.teacherModel !== AUTO) {
        rl.judgeModel = rl.teacherModel;
        ctx.log(`Judge "auto" → ${rl.judgeModel}.`);
      }
      ctx.changed();
    }
  }

  private async run(job: TrainingJob, state: ActiveJob): Promise<void> {
    const ctx = this.context(job, state);
    ctx.log(`=== ${job.config.method === 'rl' ? 'Become the best' : job.config.method === 'lora' ? 'LoRA fine-tune' : 'Specialize'} → ${job.config.name} (${new Date().toISOString()}) ===`);
    try {
      const runner = this.opts.runners[job.config.method];
      if (!runner) throw new Error(`No runner for method "${job.config.method}".`);
      await this.resolveAuto(ctx);
      await runner(ctx);
      if (state.controller.signal.aborted) throw abortError();
      job.status = 'completed';
      job.phase = 'done';
      job.progress = 1;
      ctx.log('Finished.');
    } catch (err) {
      if (state.controller.signal.aborted || isAbortError(err)) {
        job.status = 'stopped';
        job.phase = 'stopped';
        job.progress = null;
        job.phaseDetail = state.stopMessage ?? 'Stopped.';
        job.error = state.interrupted ? INTERRUPTED_BY_RESTART : null;
        ctx.log(state.interrupted ? 'Interrupted: Somnus is closing.' : 'Stopped.');
      } else {
        const message = (err as Error)?.message || String(err);
        job.status = 'failed';
        job.phase = 'failed';
        job.progress = null;
        job.error = message;
        ctx.log(`Failed: ${message}`);
      }
    }
    job.updatedAt = Date.now();
  }

  /** Stops a queued or running job (running: waits up to 15 s for the runner to unwind). */
  async stop(id: string): Promise<TrainingJob> {
    const job = this.jobs.get(id);
    if (!job) throw new HttpError(404, 'Training job not found.');
    if (job.status === 'queued') {
      const idx = this.queue.indexOf(id);
      if (idx >= 0) this.queue.splice(idx, 1);
      job.status = 'stopped';
      job.phase = 'stopped';
      job.phaseDetail = 'Stopped before it started.';
      job.updatedAt = Date.now();
      await this.persist(job);
      this.emitJob(job);
      return this.snapshot(job);
    }
    const state = this.active.get(id);
    if (state) {
      state.stopMessage = 'Stopped by you.';
      state.controller.abort();
      await settleWithin(state.done, 15_000);
    }
    return this.snapshot(job);
  }

  async delete(id: string): Promise<boolean> {
    const job = this.jobs.get(id);
    if (!job) return false;
    if (job.status === 'queued' || this.active.has(id)) await this.stop(id);
    await this.active.get(id)?.done;
    this.jobs.delete(id);
    const idx = this.queue.indexOf(id);
    if (idx >= 0) this.queue.splice(idx, 1);
    await (this.saves.get(id) ?? Promise.resolve());
    this.saves.delete(id);
    await removePath(this.dirOf(id));
    return true;
  }

  /** Samples saved by RL rounds (all rounds, or one). */
  async samples(id: string, round: number | null): Promise<TrainingSample[]> {
    this.require(id);
    const dir = path.join(this.dirOf(id), 'samples');
    let files: string[];
    try {
      files = (await fsp.readdir(dir)).filter((f) => /^round-\d+\.json$/.test(f));
    } catch {
      return [];
    }
    const rounds = files.map((f) => Number(/\d+/.exec(f)![0])).filter((r) => round === null || r === round).sort((a, b) => a - b);
    const out: TrainingSample[] = [];
    for (const r of rounds) {
      const data = await readJson<TrainingSample[]>(path.join(dir, `round-${r}.json`));
      if (Array.isArray(data)) out.push(...data.filter((s) => isPlainObject(s) && typeof s.prompt === 'string' && Array.isArray(s.samples)));
    }
    return out;
  }

  /** Stops all work (active jobs end as stopped "Interrupted by restart."). */
  async shutdown(): Promise<void> {
    this.closed = true;
    const running = [...this.active.values()];
    for (const state of running) {
      state.interrupted = true;
      state.stopMessage = 'Interrupted: Somnus closed.';
      state.controller.abort();
    }
    await settleWithin(Promise.allSettled(running.map((s) => s.done)), 20_000);
    for (const job of this.jobs.values()) {
      if (job.status === 'queued') {
        job.status = 'stopped';
        job.phase = 'stopped';
        job.error = 'Not started: Somnus closed before this job ran.';
        void this.persist(job);
      }
    }
    await Promise.allSettled([...this.saves.values()]);
  }
}
