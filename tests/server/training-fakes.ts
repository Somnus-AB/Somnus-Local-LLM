import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { GlobalSettings, ModelInfo, TrainingEnvStatus, TrainingJob, TrainingJobConfig, TrainingPhase } from '../../src/shared/protocol';
import { defaultSettings } from '../../src/server/config';
import type { OllamaChatRequest, OllamaClient } from '../../src/server/ollama/types';
import type { DatasetStore } from '../../src/server/training/datasets';
import type { HfClient } from '../../src/server/training/hf';
import { defaultHyper } from '../../src/server/training/lora';
import type { CreateModelOptions, OllamaOps } from '../../src/server/training/ollamaOps';
import type { PyEvent, PythonRunRequest, PythonRunResult, PythonRunner } from '../../src/server/training/python';
import { trainingPaths, type JobContext, type JobEnv } from '../../src/server/training/types';

/** Shared fakes for the Train backend tests (no GPU, Python, Ollama or network needed). */

export function makeTempDir(prefix = 'lc-train-'): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

export function removeDir(dir: string): void {
  fs.rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
}

export async function waitFor(condition: () => boolean, timeoutMs = 10_000, what = 'condition'): Promise<void> {
  const started = Date.now();
  while (!condition()) {
    if (Date.now() - started > timeoutMs) throw new Error(`Timed out waiting for ${what}`);
    await new Promise((r) => setTimeout(r, 10));
  }
}

export const GB = 1024 ** 3;

export function modelInfo(
  name: string,
  overrides: Partial<Omit<ModelInfo, 'capabilities'>> & { capabilities?: Partial<ModelInfo['capabilities']> } = {},
): ModelInfo {
  const { capabilities, ...rest } = overrides;
  return {
    name,
    family: 'llama',
    parameterSize: '7B',
    quantization: 'Q4_K_M',
    sizeBytes: 4 * GB,
    contextLength: 8192,
    isCloud: false,
    modifiedAt: '2026-01-01T00:00:00Z',
    supportedEfforts: [],
    ...rest,
    capabilities: { completion: true, tools: true, thinking: false, vision: false, ...capabilities },
  };
}

export function schemaKeys(req: OllamaChatRequest): string[] {
  const format = req.format as { properties?: Record<string, unknown> } | undefined;
  return format && typeof format === 'object' && format.properties ? Object.keys(format.properties) : [];
}

export function lastUserText(req: OllamaChatRequest): string {
  for (let i = req.messages.length - 1; i >= 0; i--) if (req.messages[i].role === 'user') return req.messages[i].content;
  return '';
}

export interface FakeOllama extends OllamaClient {
  calls: OllamaChatRequest[];
  models: ModelInfo[];
}

export function createFakeOllama(handler: (req: OllamaChatRequest) => string | Promise<string>, models: ModelInfo[] = []): FakeOllama {
  const client: FakeOllama = {
    baseUrl: 'http://127.0.0.1:11434',
    calls: [],
    models,
    async version() {
      return '0.0.0-test';
    },
    async listModels() {
      return client.models.slice();
    },
    async getModel(name) {
      return client.models.find((m) => m.name === name || m.name === `${name}:latest`) ?? null;
    },
    async *chatStream(req, signal) {
      const res = await client.chat(req, signal);
      yield { model: req.model, message: { role: 'assistant', content: res.content }, done: true };
    },
    async chat(req, signal) {
      if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
      client.calls.push(req);
      const content = await handler(req);
      return { content, thinking: '', toolCalls: [], doneReason: 'stop', promptEvalCount: 1, evalCount: 1, evalDurationNs: 1 };
    },
  };
  return client;
}

export interface CreatedModel {
  name: string;
  cwd: string;
  modelfile: string;
  quantize: string | null;
  text: string;
}

export function createFakeOps(hooks: { onCreate?(opts: CreateModelOptions): void | Promise<void> } = {}) {
  const state = {
    created: [] as CreatedModel[],
    copies: [] as [string, string][],
    removed: [] as string[],
    unloaded: [] as string[],
    running: [] as string[],
  };
  const ops: OllamaOps = {
    async create(opts) {
      const modelfile = opts.modelfile ?? 'Modelfile';
      const text = fs.readFileSync(path.join(opts.cwd, modelfile), 'utf8');
      await hooks.onCreate?.(opts);
      state.created.push({ name: opts.name, cwd: opts.cwd, modelfile, quantize: opts.quantize ?? null, text });
    },
    async copy(source, destination) {
      state.copies.push([source, destination]);
    },
    async remove(name) {
      state.removed.push(name);
    },
    async running() {
      return state.running.slice();
    },
    async unload(name) {
      state.unloaded.push(name);
      state.running = state.running.filter((n) => n !== name);
    },
  };
  return { ops, state };
}

export function envStatus(overrides: Partial<TrainingEnvStatus> = {}): TrainingEnvStatus {
  return {
    checkedAt: Date.now(),
    python: { found: true, version: '3.11.9', path: 'python' },
    venv: { exists: true, path: '/venv', pythonVersion: '3.12.11' },
    packages: { torch: '2.9.1', transformers: '5.17.0', peft: '0.20.0', trl: '1.13.0' },
    device: 'cpu',
    gpuName: null,
    gpuMemoryGb: null,
    converter: { available: false, path: null },
    diskFreeGb: 100,
    setupRunning: false,
    ready: true,
    issues: [],
    ...overrides,
  };
}

export function fakeEnv(status: TrainingEnvStatus = envStatus(), converter: string | null = null): JobEnv {
  return { status: () => status, refresh: async () => status, converterPath: () => converter };
}

export interface FakePyOutcome {
  result?: Record<string, unknown> | null;
  error?: PythonRunResult['error'];
  exitCode?: number | null;
  aborted?: boolean;
}

export type FakePyHandler = (req: PythonRunRequest, emit: (e: PyEvent) => void) => FakePyOutcome | Promise<FakePyOutcome>;

export type FakePython = PythonRunner & { calls: PythonRunRequest[] };

export function createFakePython(handler: FakePyHandler): FakePython {
  const calls: PythonRunRequest[] = [];
  const runner = (async (req: PythonRunRequest): Promise<PythonRunResult> => {
    calls.push(req);
    if (req.signal?.aborted) return { exitCode: null, result: null, error: null, aborted: true, tail: [] };
    const out = await handler(req, (e) => req.onEvent?.(e));
    const error = out.error ?? null;
    return {
      exitCode: out.exitCode !== undefined ? out.exitCode : error ? 1 : 0,
      result: out.result ?? null,
      error,
      aborted: out.aborted ?? false,
      tail: [],
    };
  }) as FakePython;
  runner.calls = calls;
  return runner;
}

export function argValue(args: string[], name: string): string | undefined {
  const i = args.indexOf(name);
  if (i >= 0) return args[i + 1];
  const eq = args.find((a) => a.startsWith(`${name}=`));
  return eq ? eq.slice(name.length + 1) : undefined;
}

/** Simulates sft.py / dpo.py / merge_export.py and llama.cpp's converter. */
export function trainingPythonHandler(opts: { modelType?: string; onModule?(req: PythonRunRequest): void | Promise<void> } = {}): FakePyHandler {
  return async (req, emit) => {
    await opts.onModule?.(req);
    if (req.script) {
      const outfile = argValue(req.args, '--outfile')!;
      fs.mkdirSync(path.dirname(outfile), { recursive: true });
      fs.writeFileSync(outfile, 'GGUF');
      return {};
    }
    const out = argValue(req.args, '--output')!;
    switch (req.module) {
      case 'merge_export': {
        const modelType = opts.modelType ?? 'llama';
        fs.mkdirSync(out, { recursive: true });
        fs.writeFileSync(path.join(out, 'config.json'), JSON.stringify({ model_type: modelType, architectures: ['LlamaForCausalLM'] }));
        return { result: { output_dir: out, model_type: modelType } };
      }
      case 'sft':
      case 'dpo':
        fs.mkdirSync(out, { recursive: true });
        fs.writeFileSync(path.join(out, 'adapter_config.json'), '{}');
        emit({ type: 'progress', step: 0, max_steps: 2, epoch: 0 });
        emit({ type: 'metric', step: 1, max_steps: 2, epoch: 0.5, loss: 1.5, eval_loss: null, learning_rate: 1e-4 });
        emit({ type: 'metric', step: 2, max_steps: 2, epoch: 1, loss: 1.1, eval_loss: 1.2, learning_rate: 5e-5 });
        emit({ type: 'log', message: `${req.module} finished` });
        return { result: { adapter_dir: out, train_loss: 1.1, eval_loss: 1.2 } };
      default:
        return { error: { message: `unexpected module ${String(req.module)}`, kind: null, hint: null } };
    }
  };
}

export function createFakeHf(overrides: Partial<HfClient> = {}): HfClient {
  const missing = (name: string) => async (): Promise<never> => {
    throw new Error(`hf.${name} was not expected in this test`);
  };
  return {
    searchDatasets: missing('searchDatasets'),
    searchModels: missing('searchModels'),
    modelInfo: missing('modelInfo'),
    datasetInfo: missing('datasetInfo'),
    splits: missing('splits'),
    firstRows: missing('firstRows'),
    rows: missing('rows'),
    ...overrides,
  };
}

export interface TestJobContext extends JobContext {
  logs: string[];
  phases: { phase: TrainingPhase; detail: string | null | undefined; progress: number | null | undefined }[];
  controller: AbortController;
}

/** A JobContext without the JobManager (for unit tests of runner pieces). */
export function makeJobContext(o: {
  root: string;
  config?: Partial<TrainingJobConfig>;
  ollama?: OllamaClient;
  ops?: OllamaOps;
  python?: PythonRunner;
  hf?: HfClient;
  env?: JobEnv;
  datasets?: DatasetStore;
  settings?: Partial<GlobalSettings>;
  teachers?: string[];
  fetch?: typeof fetch;
}): TestJobContext {
  const paths = trainingPaths(o.root);
  const id = 'job_000000000001';
  const dir = path.join(paths.jobs, id);
  fs.mkdirSync(dir, { recursive: true });
  const now = Date.now();
  const job: TrainingJob = {
    id,
    createdAt: now,
    updatedAt: now,
    config: {
      name: 'demo',
      method: 'lora',
      baseModel: 'Qwen/Qwen3-0.6B',
      datasetIds: [],
      evalDatasetId: null,
      device: 'cpu',
      hyper: defaultHyper('lora'),
      quantize: 'q4_K_M',
      systemPrompt: '',
      rl: null,
      ...o.config,
    },
    status: 'running',
    phase: 'preparing',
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
  const controller = new AbortController();
  const ollama = o.ollama ?? createFakeOllama(() => 'ok');
  const logs: string[] = [];
  const phases: TestJobContext['phases'] = [];
  return {
    job,
    dir,
    paths,
    signal: controller.signal,
    controller,
    logs,
    phases,
    ollama,
    ops: o.ops ?? createFakeOps().ops,
    python: o.python ?? createFakePython(trainingPythonHandler()),
    hf: o.hf ?? createFakeHf(),
    fetch:
      o.fetch ??
      (async () => {
        throw new Error('fetch was not expected in this test');
      }),
    datasets: o.datasets ?? ({} as DatasetStore),
    env: o.env ?? fakeEnv(),
    sessions: { get: () => undefined },
    settings: () => ({ ...defaultSettings(), ...o.settings }),
    models: () => ollama.listModels(),
    suggestTeachers: async () => o.teachers ?? [],
    setPhase(phase, detail, progress) {
      job.phase = phase;
      if (detail !== undefined) job.phaseDetail = detail;
      if (progress !== undefined) job.progress = progress;
      phases.push({ phase, detail, progress });
    },
    setProgress(progress, detail) {
      job.progress = progress;
      if (detail !== undefined) job.phaseDetail = detail;
    },
    addMetric(point) {
      job.metrics.push({ ...point, time: point.time ?? Date.now() });
    },
    changed() {},
    log(text) {
      logs.push(text);
    },
    async unloadOllama() {
      logs.push('[unload ollama]');
    },
    async saveNow() {},
  };
}
