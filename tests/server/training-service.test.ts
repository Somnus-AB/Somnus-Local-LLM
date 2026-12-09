import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import express from 'express';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type {
  ChatExample,
  CompareResult,
  DatasetExamplesPage,
  DatasetInfo,
  GlobalSettings,
  HfDatasetHit,
  HfDatasetInfo,
  HfModelHit,
  ServerEvent,
  TrainingEnvStatus,
  TrainingJob,
} from '../../src/shared/protocol';
import type { BaseModelCatalog } from '../../src/shared/training';
import { defaultSettings } from '../../src/server/config';
import { errorHandler } from '../../src/server/security';
import { SessionStore } from '../../src/server/sessions/store';
import { createTrainingService, type TrainingService } from '../../src/server/training';
import type { CollectorDeps } from '../../src/server/training/collector';
import { HfError } from '../../src/server/training/hf';
import type { JobRunner } from '../../src/server/training/types';
import { createFakeHf, createFakeOllama, createFakeOps, createFakePython, lastUserText, makeTempDir, modelInfo, removeDir, schemaKeys, waitFor } from './training-fakes';

/** REST + service wiring of Train (SPEC-PHASE3.md §5.1, §9.2, §10.2) with fakes for Ollama, Python, the Hub and collectors. */

let root: string;
let sessions: SessionStore;
let events: ServerEvent[];
let training: TrainingService;
let server: http.Server;
let base: string;
let collectorDeps: CollectorDeps | null;
const collectorCalls: string[] = [];
const hfCalls: unknown[][] = [];
const runCalls: unknown[][] = [];
const gates = new Map<string, () => void>();

const chat = (q: string, a: string): ChatExample => ({
  messages: [
    { role: 'user', content: q },
    { role: 'assistant', content: a },
  ],
});

beforeEach(async () => {
  root = makeTempDir('lc-train-svc-');
  sessions = new SessionStore(root, { debounceMs: 5 });
  sessions.load();
  events = [];
  collectorDeps = null;
  collectorCalls.length = 0;
  hfCalls.length = 0;
  runCalls.length = 0;
  gates.clear();
  const settings: GlobalSettings = { ...defaultSettings(), huggingfaceToken: 'hf_test' };
  let n = 0;
  const ollama = createFakeOllama(
    (req) => {
      const keys = schemaKeys(req);
      const user = lastUserText(req);
      if (keys.includes('prompts')) {
        const count = Number(/Write (\d+)/.exec(user)?.[1] ?? 2);
        return JSON.stringify({ prompts: Array.from({ length: count }, () => `Question ${++n}: explain topic t${n} with detail d${n}`) });
      }
      if (keys.includes('score')) return JSON.stringify({ reason: 'ok', score: user.includes('small:latest:') ? 5 : 8 });
      return `${req.model}: ${user.slice(0, 40)}`;
    },
    [modelInfo('teacher:latest', { parameterSize: '32B' }), modelInfo('small:latest', { parameterSize: '1B', sizeBytes: 0.8 * 1024 ** 3 })],
  );
  const hf = createFakeHf({
    searchDatasets: async (q, limit) => {
      hfCalls.push(['searchDatasets', q, limit]);
      if (q === 'boom') throw new HfError('Too many requests', 429);
      return [{ id: 'org/sql', downloads: 10, likes: 1, description: 'SQL pairs', gated: false }];
    },
    searchModels: async (q) => {
      hfCalls.push(['searchModels', q]);
      return [{ id: 'Qwen/Qwen3-0.6B', downloads: 5, likes: 1, gated: false, paramsB: 0.6, sizeHint: '600M' }];
    },
    datasetInfo: async (repo, _signal, opts) => {
      hfCalls.push(['datasetInfo', repo, opts]);
      if (repo === 'org/missing') throw new HfError('Not found', 404);
      return { repo, configs: ['default'], splits: [{ config: 'default', split: 'train', numRows: 2 }], columns: ['question', 'answer'], preview: [], detectedSchema: 'question_answer' };
    },
    modelInfo: async () => {
      throw new HfError('Hugging Face did not respond within 30s.', null);
    },
  });
  const blocking: JobRunner = (ctx) =>
    new Promise<void>((resolve, reject) => {
      gates.set(ctx.job.id, resolve);
      ctx.signal.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')), { once: true });
    });

  training = createTrainingService({
    dataDir: root,
    getSettings: () => settings,
    getOllama: () => ollama,
    broadcast: (e) => events.push(e),
    sessions,
    runs: {
      runAndWait: async (...args) => {
        runCalls.push(args);
        return { reason: 'completed' };
      },
      abort: () => true,
      forceStop: () => false,
    },
    createCollectorService: (deps) => {
      collectorDeps = deps;
      const router = express.Router();
      router.get('/', (_req, res) => {
        res.json([]);
      });
      router.post('/', (req, res) => {
        res.json({ echo: req.body });
      });
      return {
        router,
        list: () => [],
        shutdown: async () => {
          collectorCalls.push('shutdown');
        },
        recover: () => {
          collectorCalls.push('recover');
        },
      };
    },
    pythonRunner: createFakePython(async () => ({})),
    ollamaOps: createFakeOps().ops,
    hfClient: hf,
    fetch: async () => {
      throw new Error('offline');
    },
    pythonDir: null,
    runners: { lora: blocking },
    jobEventThrottleMs: 5,
    disableAutoEnvProbe: true,
    getVramGb: async () => 20,
  });

  const app = express();
  app.use('/api', express.json({ limit: '25mb' }), training.router, (req: express.Request, res: express.Response) => {
    res.status(404).json({ error: `Not found: ${req.method} ${req.originalUrl.split('?')[0]}` });
  });
  app.use(errorHandler);
  server = http.createServer(app);
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  base = `http://127.0.0.1:${(server.address() as { port: number }).port}/api/training`;
});

afterEach(async () => {
  server.closeAllConnections();
  await new Promise<void>((resolve) => server.close(() => resolve()));
  await training.shutdown();
  await sessions.close();
  removeDir(root);
});

async function api<T = unknown>(method: string, url: string, body?: unknown, headers: Record<string, string> = {}): Promise<{ status: number; body: T }> {
  const init: RequestInit = { method, headers: { ...headers } };
  if (body !== undefined) {
    if (typeof body === 'string') init.body = body;
    else {
      init.body = JSON.stringify(body);
      (init.headers as Record<string, string>)['content-type'] = 'application/json';
    }
  }
  const res = await fetch(`${base}${url}`, init);
  const text = await res.text();
  let parsed: unknown = text;
  try {
    parsed = text ? JSON.parse(text) : null;
  } catch {
    /* plain text */
  }
  return { status: res.status, body: parsed as T };
}

describe('training REST API', () => {
  it('reports, refreshes and sets up the environment', async () => {
    const env = await api<TrainingEnvStatus>('GET', '/env');
    expect(env.status).toBe(200);
    expect(env.body).toMatchObject({ ready: false, setupRunning: false, venv: { exists: false, path: path.join(root, 'training', 'venv') } });
    expect((await api<TrainingEnvStatus>('POST', '/env/refresh')).body.issues.join('\n')).toMatch(/not set up yet/);
    expect((await api('POST', '/env/setup', { device: 'banana' })).status).toBe(400);
    const setup = await api<TrainingEnvStatus>('POST', '/env/setup', { device: 'cpu' });
    expect(setup.status).toBe(200);
    expect(setup.body.setupRunning).toBe(true);
    await training.env.waitForSetup();
    await waitFor(() => !training.env.isSetupRunning(), 5000, 'setup');
    expect((await api<TrainingEnvStatus>('GET', '/env')).body.issues.join('\n')).toMatch(/Setup failed: The python\/localclaude_train folder was not found/);
    await waitFor(() => events.some((e) => e.type === 'training_log' && e.jobId === 'env' && e.chunk.includes('Setup failed')), 5000, 'env log');
    expect(events.some((e) => e.type === 'training_env')).toBe(true);
    expect((await api('GET', '/nope')).status).toBe(404);
  });

  it('creates datasets, manages examples, uploads JSONL and builds sources', async () => {
    const created = await api<DatasetInfo>('POST', '/datasets', { name: 'Support', description: 'Help desk', kind: 'chat' });
    expect(created.status).toBe(200);
    const id = created.body.id;
    expect(id).toMatch(/^ds_[a-f0-9]{12}$/);
    expect((await api('POST', '/datasets', { name: 'x', kind: 'images' })).status).toBe(400);
    expect((await api('POST', '/datasets', 'not json', { 'content-type': 'text/plain' })).status).toBe(400);
    expect((await api<DatasetInfo[]>('GET', '/datasets')).body.map((d) => d.id)).toEqual([id]);
    expect((await api<DatasetInfo>('GET', `/datasets/${id}`)).body.name).toBe('Support');
    expect((await api('GET', '/datasets/ds_000000000000')).status).toBe(404);
    expect((await api('GET', '/datasets/..%2F..%2Fetc')).status).toBe(404);

    const added = await api<DatasetInfo>('POST', `/datasets/${id}/examples`, { examples: [chat('q1', 'a1'), { prompt: 'q2', response: 'a2' }] });
    expect(added.body).toMatchObject({ examples: 2, sources: [{ kind: 'manual' }] });
    expect(await api('POST', `/datasets/${id}/examples`, { examples: [{ messages: [] }] })).toMatchObject({ status: 400, body: { error: expect.stringMatching(/^Example 1/) } });
    const page = await api<DatasetExamplesPage>('GET', `/datasets/${id}/examples?offset=1&limit=1`);
    expect(page.body).toMatchObject({ offset: 1, limit: 1, total: 2, examples: [chat('q2', 'a2')] });
    expect((await api<DatasetInfo>('DELETE', `/datasets/${id}/examples/0`)).body.examples).toBe(1);
    expect((await api('DELETE', `/datasets/${id}/examples/7`)).status).toBe(404);
    expect((await api('DELETE', `/datasets/${id}/examples/-1`)).status).toBe(404);

    const jsonl = `${JSON.stringify(chat('q3', 'a3'))}\n${JSON.stringify(chat('q4', 'a4'))}\n{broken\n`;
    const uploaded = await api<DatasetInfo>('POST', `/datasets/${id}/upload?filename=faq.jsonl`, jsonl, { 'content-type': 'text/plain; charset=utf-8' });
    expect(uploaded.status).toBe(200);
    expect(uploaded.body).toMatchObject({ examples: 3, buildDetail: expect.stringMatching(/^Imported 2 examples from faq\.jsonl; skipped 1 invalid line/) });
    expect(uploaded.body.sources.at(-1)).toEqual({ kind: 'upload', filename: 'faq.jsonl' });
    expect((await api<DatasetInfo>('POST', `/datasets/${id}/upload`, { text: JSON.stringify(chat('q5', 'a5')), filename: 'one.jsonl' })).body.examples).toBe(4);
    expect((await api('POST', `/datasets/${id}/upload`, '', { 'content-type': 'text/plain' })).status).toBe(400);

    expect((await api('POST', `/datasets/${id}/sources`, { source: { kind: 'collector', collectorId: 'c1' } })).status).toBe(400);
    expect((await api('POST', `/datasets/${id}/sources`, { source: { kind: 'urls', urls: ['ftp://x'], teacherModel: 'teacher:latest' } })).status).toBe(400);
    const building = await api<DatasetInfo>('POST', `/datasets/${id}/sources`, { source: { kind: 'synthetic', topic: 'SQL', teacherModel: 'teacher:latest', count: 2 } });
    expect(building.body.building).toBe(true);
    await waitFor(() => !training.datasets.isBuilding(id), 10_000, 'build');
    expect(training.datasets.get(id)).toMatchObject({ building: false, examples: 6, error: null });
    expect(events.some((e) => e.type === 'dataset_updated' && e.dataset.id === id && !e.dataset.building && e.dataset.examples === 6)).toBe(true);

    expect((await api('DELETE', `/datasets/${id}`)).body).toEqual({ ok: true });
    expect(events.some((e) => e.type === 'dataset_deleted' && e.datasetId === id)).toBe(true);
    expect((await api('GET', `/datasets/${id}`)).status).toBe(404);
  });

  it('proxies Hugging Face search and dataset info', async () => {
    expect((await api<HfDatasetHit[]>('GET', '/hf/datasets?q=sql')).body).toEqual([{ id: 'org/sql', downloads: 10, likes: 1, description: 'SQL pairs', gated: false }]);
    expect(hfCalls[0]).toEqual(['searchDatasets', 'sql', 20]);
    expect((await api('GET', '/hf/datasets?q=boom')).status).toBe(502);
    expect((await api<HfDatasetInfo>('GET', '/hf/datasets/org%2Fsql/info?config=default&split=train')).body).toMatchObject({ repo: 'org/sql', detectedSchema: 'question_answer' });
    expect(hfCalls.at(-1)).toEqual(['datasetInfo', 'org/sql', { config: 'default', split: 'train' }]);
    expect((await api<HfDatasetInfo>('GET', '/hf/datasets/org/sql/info')).body.repo).toBe('org/sql');
    expect(hfCalls.at(-1)).toEqual(['datasetInfo', 'org/sql', { config: null, split: null }]);
    expect((await api('GET', '/hf/datasets/org%2Fmissing/info')).status).toBe(404);
    expect((await api('GET', '/hf/datasets/bad%20repo!/info')).status).toBe(400);
    expect((await api<HfModelHit[]>('GET', '/hf/models?q=qwen')).body.map((m) => m.id)).toEqual(['Qwen/Qwen3-0.6B']);
    expect(hfCalls.at(-1)).toEqual(['searchModels', 'qwen']);
  });

  it('serves the base-model catalog', async () => {
    const catalog = await api<BaseModelCatalog>('GET', '/base-models');
    expect(catalog.status).toBe(200);
    expect(catalog.body).toMatchObject({ gpuMemoryGb: 20, recommendedId: 'Qwen/Qwen3-4B', suggestedTeachers: ['teacher:latest'] });
    expect(catalog.body.options.length).toBeGreaterThan(10);
    expect(fs.existsSync(path.join(root, 'training', 'base-models-cache.json'))).toBe(true);
  });

  it('creates, lists, stops and deletes jobs', async () => {
    expect((await api('POST', '/jobs', {})).status).toBe(400);
    expect((await api<{ error: string }>('POST', '/jobs', { config: { method: 'lora', name: 'x' } })).body.error).toMatch(/at least one dataset/);
    const ds = await api<DatasetInfo>('POST', '/datasets', { name: 'Train', kind: 'chat' });
    const job = await api<TrainingJob>('POST', '/jobs', { config: { name: 'support-bot', method: 'lora', baseModel: 'Qwen/Qwen3-0.6B', datasetIds: [ds.body.id] } });
    expect(job.status).toBe(200);
    expect(job.body).toMatchObject({ status: 'running', config: { name: 'support-bot', hyper: { epochs: 3 } }, artifactsDir: path.join(root, 'training', 'jobs', job.body.id) });
    await waitFor(() => gates.has(job.body.id), 5000, 'runner');
    expect((await api<TrainingJob[]>('GET', '/jobs')).body.map((j) => j.id)).toEqual([job.body.id]);
    expect((await api<TrainingJob>('GET', `/jobs/${job.body.id}`)).body.phase).toBe('preparing');
    expect((await api('GET', '/jobs/job_000000000000')).status).toBe(404);
    expect((await api('GET', `/jobs/${job.body.id}/samples`)).body).toEqual([]);
    expect((await api('GET', `/jobs/${job.body.id}/samples?round=abc`)).status).toBe(400);
    expect((await api<TrainingJob>('POST', `/jobs/${job.body.id}/stop`)).body).toMatchObject({ status: 'stopped', phaseDetail: 'Stopped by you.' });
    expect(events.some((e) => e.type === 'training_updated' && e.job.id === job.body.id && e.job.status === 'stopped')).toBe(true);
    expect((await api('DELETE', `/jobs/${job.body.id}`)).body).toEqual({ ok: true });
    expect((await api('GET', `/jobs/${job.body.id}`)).status).toBe(404);
  });

  it('resumes a stopped LoRA job from its last checkpoint', async () => {
    const ds = await api<DatasetInfo>('POST', '/datasets', { name: 'Train', kind: 'chat' });
    const job = await api<TrainingJob>('POST', '/jobs', { config: { name: 'long-run', method: 'lora', baseModel: 'Qwen/Qwen3-0.6B', datasetIds: [ds.body.id] } });
    const id = job.body.id;
    await waitFor(() => gates.has(id), 5000, 'runner');
    expect((await api<{ error: string }>('POST', `/jobs/${id}/resume`)).status).toBe(409);
    gates.delete(id);
    expect((await api<TrainingJob>('POST', `/jobs/${id}/stop`)).body).toMatchObject({ status: 'stopped', resumable: null });
    expect(await api<{ error: string }>('POST', `/jobs/${id}/resume`)).toMatchObject({ status: 409, body: { error: expect.stringMatching(/first checkpoint/) } });

    const ck = path.join(job.body.artifactsDir, 'adapter', 'checkpoints', 'checkpoint-250');
    fs.mkdirSync(ck, { recursive: true });
    fs.writeFileSync(path.join(ck, 'trainer_state.json'), '{}');
    expect((await api<TrainingJob>('GET', `/jobs/${id}`)).body.resumable).toEqual({ stage: 'sft', step: 250 });
    const resumed = await api<TrainingJob>('POST', `/jobs/${id}/resume`);
    expect(resumed).toMatchObject({ status: 200, body: { id, status: 'running', error: null } });
    await waitFor(() => gates.has(id), 5000, 'resumed runner');
    expect(events.some((e) => e.type === 'training_updated' && e.job.id === id && e.job.status === 'running')).toBe(true);
    expect((await api('POST', '/jobs/job_000000000000/resume')).status).toBe(404);
  });

  it('compares models on ad-hoc prompts or an eval dataset', async () => {
    expect((await api('POST', '/compare', { models: [] })).status).toBe(400);
    expect((await api<{ error: string }>('POST', '/compare', { models: ['teacher:latest'] })).body.error).toMatch(/Add prompts/);
    expect((await api('POST', '/compare', { models: ['a', 'b', 'c', 'd', 'e'], prompts: ['x'] })).status).toBe(400);
    expect((await api<CompareResult[]>('POST', '/compare', { models: ['teacher:latest', 'small:latest'], prompts: ['hi there'] })).body).toEqual([
      {
        prompt: 'hi there',
        outputs: [
          { model: 'teacher:latest', text: 'teacher:latest: hi there', score: 80 },
          { model: 'small:latest', text: 'small:latest: hi there', score: 50 },
        ],
      },
    ]);
    expect((await api<CompareResult[]>('POST', '/compare', { models: ['small:latest'], prompts: ['hi'], judgeModel: null })).body[0].outputs[0].score).toBeNull();
    const ds = await api<DatasetInfo>('POST', '/datasets', { name: 'Eval', kind: 'chat' });
    await api('POST', `/datasets/${ds.body.id}/examples`, { examples: [chat('What is SQL?', 'A query language.')] });
    const evalRes = await api<CompareResult[]>('POST', '/compare', { models: ['small:latest'], evalDatasetId: ds.body.id, judgeModel: 'teacher:latest' });
    expect(evalRes.body.map((r) => [r.prompt, r.outputs[0].score])).toEqual([['What is SQL?', 50]]);
    expect((await api('POST', '/compare', { models: ['small:latest'], evalDatasetId: 'ds_000000000000' })).status).toBe(404);
  });

  it('mounts the data collector service and provides its dependencies', async () => {
    expect(collectorCalls).toEqual(['recover']);
    expect((await api('GET', '/collectors')).body).toEqual([]);
    expect((await api('POST', '/collectors', { description: 'SQL Q&A' })).body).toEqual({ echo: { description: 'SQL Q&A' } });

    const deps = collectorDeps!;
    expect(deps.dataDir()).toBe(path.resolve(root));
    expect(deps.getSettings().huggingfaceToken).toBe('hf_test');
    expect(await deps.hfSearchDatasets('sql', 5)).toHaveLength(1);
    expect(hfCalls.at(-1)).toEqual(['searchDatasets', 'sql', 5]);

    const ds = await deps.datasets.create({ name: 'News', kind: 'chat' });
    expect(deps.datasets.get(ds.id)?.name).toBe('News');
    const info = await deps.datasets.appendExamples(ds.id, [chat('q', 'a'), chat('Q?', 'A!')], { kind: 'collector', collectorId: 'col_1' });
    expect(info).toMatchObject({ examples: 1, sources: [{ kind: 'collector', collectorId: 'col_1' }] });
    expect((await deps.datasets.exampleHashes(ds.id)).size).toBe(1);

    const folder = path.join(root, 'training', 'datasets', ds.id, 'collector');
    const session = deps.createChildSession({ title: 'Collector · News', workspace: folder, collectorId: 'col_1', datasetId: ds.id, model: 'qwen3-coder:30b' });
    expect(fs.statSync(folder).isDirectory()).toBe(true);
    expect(session).toMatchObject({
      mode: 'code',
      workspace: folder,
      origin: { kind: 'collector', collectorId: 'col_1', datasetId: ds.id },
      settings: { model: 'qwen3-coder:30b', permissionMode: 'bypass' },
    });
    expect(sessions.get(session.id)?.origin).toEqual({ kind: 'collector', collectorId: 'col_1', datasetId: ds.id });
    expect(events.some((e) => e.type === 'session_updated' && e.summary.id === session.id && e.summary.origin?.kind === 'collector')).toBe(true);

    expect(await deps.runs.runAndWait(session.id, { text: 'build it' }, { maxAgentTurns: 40, permissionMode: 'bypass' })).toEqual({ reason: 'completed' });
    expect(runCalls).toEqual([[session.id, { text: 'build it' }, { maxAgentTurns: 40, permissionMode: 'bypass' }]]);
    expect(deps.runs.abort(session.id)).toBe(true);
    expect(deps.runs.forceStop(session.id)).toBe(false);

    await training.shutdown();
    expect(collectorCalls).toEqual(['recover', 'shutdown']);
  });
});

describe('training service with the real data collector service', () => {
  it('mounts /training/collectors and shuts down cleanly', async () => {
    const dataDir = makeTempDir('lc-train-real-');
    const store = new SessionStore(dataDir, { debounceMs: 5 });
    store.load();
    const svc = createTrainingService({
      dataDir,
      getSettings: () => defaultSettings(),
      getOllama: () => createFakeOllama(() => '{}'),
      broadcast: () => {},
      sessions: store,
      runs: { runAndWait: async () => ({ reason: 'completed' }), abort: () => false, forceStop: () => false },
      pythonRunner: createFakePython(async () => ({})),
      ollamaOps: createFakeOps().ops,
      hfClient: createFakeHf(),
      pythonDir: null,
      disableAutoEnvProbe: true,
      getVramGb: async () => null,
    });
    const app = express();
    app.use('/api', express.json(), svc.router);
    app.use(errorHandler);
    const srv = http.createServer(app);
    await new Promise<void>((resolve) => srv.listen(0, '127.0.0.1', resolve));
    try {
      const url = `http://127.0.0.1:${(srv.address() as { port: number }).port}/api/training/collectors`;
      const list = await fetch(url);
      expect(list.status).toBe(200);
      expect(await list.json()).toEqual([]);
      expect(svc.collectors.list()).toEqual([]);
      const missing = await fetch(`${url}/col_does_not_exist`);
      expect(missing.status).toBe(404);
      expect(((await missing.json()) as { error: string }).error).toBeTruthy();
    } finally {
      srv.closeAllConnections();
      await new Promise<void>((resolve) => srv.close(() => resolve()));
      await svc.shutdown();
      await store.close();
      removeDir(dataDir);
    }
  });
});
