import fs from 'node:fs';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import type { ServerEvent, TrainingJob, TrainingJobConfig, TrainingMethod } from '../../src/shared/protocol';
import { defaultSettings } from '../../src/server/config';
import { HttpError } from '../../src/server/security';
import { DatasetStore } from '../../src/server/training/datasets';
import { INTERRUPTED_BY_RESTART, JobManager, autoRlJobConfig, downsampleMetrics, validateJobConfig } from '../../src/server/training/jobs';
import { defaultHyper } from '../../src/server/training/lora';
import { trainingPaths, type JobRunner } from '../../src/server/training/types';
import { createFakeHf, createFakeOllama, createFakeOps, createFakePython, fakeEnv, makeTempDir, removeDir, waitFor } from './training-fakes';

const dirs: string[] = [];
const cleanups: (() => Promise<void>)[] = [];

afterEach(async () => {
  for (const c of cleanups.splice(0).reverse()) await c();
  for (const d of dirs.splice(0)) removeDir(d);
});

type TrainingUpdated = Extract<ServerEvent, { type: 'training_updated' }>;

function loraConfig(name: string, datasetId: string, extra: Partial<TrainingJobConfig> = {}): Record<string, unknown> {
  return { name, method: 'lora', baseModel: 'Qwen/Qwen3-0.6B', datasetIds: [datasetId], device: 'cpu', ...extra };
}

async function setup(opts: { runners?: Partial<Record<TrainingMethod, JobRunner>>; teachers?: string[]; eventThrottleMs?: number } = {}) {
  const root = makeTempDir();
  dirs.push(root);
  const paths = trainingPaths(root);
  const events: ServerEvent[] = [];
  const datasets = new DatasetStore({ dir: paths.datasets, emit: () => {} });
  datasets.load();
  const ds = await datasets.create({ name: 'Data', kind: 'chat' });
  /** job id → resolves the blocked runner */
  const gates = new Map<string, () => void>();
  const blocking: JobRunner = (ctx) =>
    new Promise<void>((resolve, reject) => {
      gates.set(ctx.job.id, resolve);
      ctx.signal.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')), { once: true });
    });
  const make = () =>
    new JobManager({
      paths,
      emit: (e) => events.push(e),
      getSettings: () => defaultSettings(),
      getOllama: () => createFakeOllama(() => 'ok'),
      ops: createFakeOps().ops,
      python: createFakePython(async () => ({})),
      hf: createFakeHf(),
      fetch,
      datasets,
      env: fakeEnv(),
      sessions: { get: () => undefined },
      runners: { modelfile: blocking, lora: blocking, rl: blocking, ...opts.runners },
      resolveAutoBaseModel: async () => 'Qwen/Qwen3-1.7B',
      suggestTeachers: async () => opts.teachers ?? ['qwen3:32b'],
      eventThrottleMs: opts.eventThrottleMs ?? 5,
      saveThrottleMs: 5,
    });
  const jobs = make();
  jobs.load();
  cleanups.push(async () => {
    await jobs.shutdown();
    await datasets.shutdown();
  });
  return { root, paths, events, datasets, ds, gates, jobs, make };
}

describe('validateJobConfig', () => {
  const v = (raw: unknown) => validateJobConfig(raw, { datasetExists: (id) => id === 'ds_000000000001' });

  it('rejects invalid configurations with readable 400 errors', () => {
    expect(() => v({ method: 'magic' })).toThrow(/"method"/);
    try {
      v({ method: 'magic' });
    } catch (err) {
      expect(err).toBeInstanceOf(HttpError);
      expect((err as HttpError).status).toBe(400);
    }
    expect(() => v({ method: 'lora', name: 'x' })).toThrow(/at least one dataset/);
    expect(() => v({ method: 'modelfile', name: 'x', baseModel: 'auto', systemPrompt: 'hi' })).toThrow(/installed Ollama model/);
    expect(() => v({ method: 'modelfile', name: 'x', baseModel: 'llama3.2:3b' })).toThrow(/system prompt or choose a dataset/);
    expect(() => v({ method: 'lora', name: 'sql:latest', datasetIds: ['ds_000000000001'] })).toThrow(/without a tag/);
    expect(() => v({ method: 'lora', name: 'My Model!', datasetIds: ['ds_000000000001'] })).toThrow(/may only contain/);
    expect(() => v({ method: 'lora', name: 'x', baseModel: 'not a repo', datasetIds: ['ds_000000000001'] })).toThrow(/not a Hugging Face model id/);
    expect(() => v({ method: 'lora', name: 'x', datasetIds: ['ds_0000000000ff'] })).toThrow(/was not found/);
    expect(() => v({ method: 'rl', rl: {} })).toThrow(/rl\.objective/);
    expect(() => v({ method: 'rl', rl: { objective: 'SQL', sources: { huggingface: false, synthetic: false } } })).toThrow(/at least one data source/);
    expect(() => v({ method: 'rl', rl: { objective: 'SQL', sources: { urls: ['ftp://example.com'] } } })).toThrow(/Not an http/);
  });

  it('normalizes and fills defaults ("auto" stays until the job starts)', () => {
    expect(v(autoRlJobConfig('Become the best at SQL queries'))).toMatchObject({
      name: 'sql-queries-expert',
      method: 'rl',
      baseModel: 'auto',
      quantize: 'q4_K_M',
      hyper: defaultHyper('rl'),
      rl: { objective: 'Become the best at SQL queries', teacherModel: 'auto', judgeModel: 'auto', rounds: 4, algorithm: 'rft+dpo' },
    });
    expect(v({ method: 'rl', rl: { objective: 'Python' } }).name).toBe('python-expert');
    const lora = v({
      method: 'lora',
      name: 'Support-Bot',
      datasetIds: ['ds_000000000001', 'ds_000000000001'],
      hyper: { epochs: 999, loraRank: 0.4, learningRate: 'fast' },
      quantize: 'f16',
      device: 'gpu',
    });
    expect(lora).toMatchObject({ name: 'support-bot', baseModel: 'auto', datasetIds: ['ds_000000000001'], quantize: 'f16', device: 'gpu', rl: null });
    expect(lora.hyper).toMatchObject({ epochs: 50, loraRank: 1, learningRate: defaultHyper('lora').learningRate });
  });
});

describe('JobManager', () => {
  it('runs one GPU job at a time, Specialize jobs concurrently, and stops running jobs', async () => {
    const { jobs, ds, gates, events } = await setup();
    const a = await jobs.create(loraConfig('model-a', ds.id));
    const b = await jobs.create(loraConfig('model-b', ds.id));
    expect(a.status).toBe('running');
    expect(b).toMatchObject({ status: 'queued', phase: 'queued', phaseDetail: expect.stringMatching(/Waiting for the current GPU/) });
    await expect(jobs.create(loraConfig('model-a', ds.id))).rejects.toMatchObject({ status: 409 });
    const c = await jobs.create({ name: 'model-c', method: 'modelfile', baseModel: 'llama3.2:3b', systemPrompt: 'Be terse.' });
    expect(c.status).toBe('running');
    await waitFor(() => gates.has(a.id) && gates.has(c.id), 5000, 'runners to start');
    expect(gates.has(b.id)).toBe(false);

    gates.get(a.id)!();
    await waitFor(() => jobs.get(a.id)!.status === 'completed' && gates.has(b.id), 5000, 'job b to start');
    expect(jobs.get(a.id)).toMatchObject({ phase: 'done', progress: 1, error: null });
    expect(jobs.get(b.id)!.status).toBe('running');
    const saved = JSON.parse(fs.readFileSync(path.join(jobs.dirOf(a.id), 'job.json'), 'utf8')) as TrainingJob;
    expect(saved.status).toBe('completed');
    expect(fs.readFileSync(path.join(jobs.dirOf(a.id), 'train.log'), 'utf8')).toMatch(/=== LoRA fine-tune → model-a/);

    const stopped = await jobs.stop(b.id);
    expect(stopped).toMatchObject({ status: 'stopped', phase: 'stopped', phaseDetail: 'Stopped by you.', error: null });
    expect(stopped.logTail).toMatch(/Stopped\./);

    gates.get(c.id)!();
    await waitFor(() => !jobs.isActive(c.id), 5000, 'job c');
    expect(jobs.get(c.id)!.status).toBe('completed');
    expect(events.some((e) => e.type === 'training_log' && e.jobId === a.id && e.chunk.includes('LoRA fine-tune'))).toBe(true);
    expect(events.some((e) => e.type === 'training_updated' && e.job.id === b.id && e.job.status === 'stopped')).toBe(true);
  });

  it('stops queued jobs, reads round samples and deletes jobs', async () => {
    const { jobs, ds, gates } = await setup();
    const a = await jobs.create(loraConfig('model-a', ds.id));
    const b = await jobs.create(loraConfig('model-b', ds.id));
    expect(await jobs.stop(b.id)).toMatchObject({ status: 'stopped', phase: 'stopped', phaseDetail: 'Stopped before it started.' });

    const samplesDir = path.join(jobs.dirOf(a.id), 'samples');
    fs.mkdirSync(samplesDir, { recursive: true });
    const sample = (prompt: string, round: number) => ({ prompt, samples: [{ text: 'x', reward: 50 }], chosen: 'x', round });
    fs.writeFileSync(path.join(samplesDir, 'round-2.json'), JSON.stringify([sample('p2', 2), { bogus: true }]));
    fs.writeFileSync(path.join(samplesDir, 'round-1.json'), JSON.stringify([sample('p1', 1)]));
    fs.writeFileSync(path.join(samplesDir, 'notes.txt'), 'ignored');
    expect((await jobs.samples(a.id, null)).map((s) => s.prompt)).toEqual(['p1', 'p2']);
    expect((await jobs.samples(a.id, 2)).map((s) => s.prompt)).toEqual(['p2']);
    expect(await jobs.samples(b.id, null)).toEqual([]);

    await waitFor(() => gates.has(a.id), 5000, 'runner');
    expect(await jobs.delete(a.id)).toBe(true);
    expect(jobs.get(a.id)).toBeUndefined();
    expect(fs.existsSync(jobs.dirOf(a.id))).toBe(false);
    expect(await jobs.delete(a.id)).toBe(false);
    expect(() => jobs.require(a.id)).toThrow(HttpError);
  });

  it('resolves "auto" models at start and records failures', async () => {
    const seen: TrainingJobConfig[] = [];
    const { jobs, ds } = await setup({
      runners: {
        rl: async (ctx) => {
          seen.push(structuredClone(ctx.job.config));
          ctx.setPhase('generating', 'working', 0.5);
        },
        lora: async () => {
          throw new Error('boom');
        },
      },
    });
    const rl = await jobs.create(autoRlJobConfig('SQL queries'));
    await waitFor(() => !jobs.isActive(rl.id), 5000, 'rl job');
    expect(jobs.get(rl.id)).toMatchObject({ status: 'completed', config: { baseModel: 'Qwen/Qwen3-1.7B', rl: { teacherModel: 'qwen3:32b', judgeModel: 'qwen3:32b' } } });
    expect(seen[0].baseModel).toBe('Qwen/Qwen3-1.7B');
    expect(jobs.get(rl.id)!.logTail).toContain('Base model "auto" → Qwen/Qwen3-1.7B.');

    const bad = await jobs.create(loraConfig('broken', ds.id));
    await waitFor(() => !jobs.isActive(bad.id), 5000, 'failing job');
    expect(jobs.get(bad.id)).toMatchObject({ status: 'failed', phase: 'failed', error: 'boom', progress: null });
    expect(jobs.get(bad.id)!.logTail).toMatch(/Failed: boom/);
  });

  it('fails "Become the best" jobs without an installed teacher', async () => {
    const { jobs } = await setup({ teachers: [] });
    const rl = await jobs.create(autoRlJobConfig('SQL queries'));
    await waitFor(() => !jobs.isActive(rl.id), 5000, 'rl job');
    expect(jobs.get(rl.id)).toMatchObject({ status: 'failed', error: expect.stringMatching(/No teacher model is installed/) });
  });

  it('throttles training_updated events and downsamples metrics', async () => {
    const { jobs, events } = await setup({
      eventThrottleMs: 1000,
      runners: {
        modelfile: async (ctx) => {
          for (let i = 0; i < 200; i++) ctx.setProgress(i / 200, `step ${i}`);
          for (let step = 0; step < 2100; step++) ctx.addMetric({ step, epoch: 0, loss: 1, evalLoss: null, learningRate: null });
        },
      },
    });
    const job = await jobs.create({ name: 'fast', method: 'modelfile', baseModel: 'llama3.2:3b', systemPrompt: 'Be terse.' });
    await waitFor(() => !jobs.isActive(job.id), 5000, 'job');
    const updates = events.filter((e): e is TrainingUpdated => e.type === 'training_updated' && e.job.id === job.id);
    expect(updates.length).toBeLessThanOrEqual(4);
    expect(updates.at(-1)!.job).toMatchObject({ status: 'completed', progress: 1 });
    const metrics = jobs.get(job.id)!.metrics;
    expect(metrics.length).toBeLessThanOrEqual(2000);
    expect(metrics.at(-1)!.step).toBe(2099);
  });

  it('marks jobs interrupted by a restart or a shutdown', async () => {
    const { paths, jobs, ds, gates, make } = await setup();
    const write = (id: string, status: string) => {
      const dir = path.join(paths.jobs, id);
      fs.mkdirSync(dir, { recursive: true });
      fs.writeFileSync(
        path.join(dir, 'job.json'),
        JSON.stringify({ id, createdAt: 1, updatedAt: 1, config: { name: id, method: 'lora' }, status, phase: 'training', phaseDetail: 'step 3', progress: 0.3, metrics: [], rounds: [], evals: [], outputModel: null, artifactsDir: dir, logTail: 'x', error: null }),
      );
      return dir;
    };
    const runningDir = write('job_0123456789ab', 'running');
    write('job_0123456789ac', 'queued');
    const reloaded = make();
    reloaded.load();
    expect(reloaded.get('job_0123456789ab')).toMatchObject({ status: 'stopped', phase: 'stopped', error: INTERRUPTED_BY_RESTART, progress: null });
    expect(reloaded.get('job_0123456789ac')).toMatchObject({ status: 'stopped', error: expect.stringMatching(/^Not started/) });
    await waitFor(() => (JSON.parse(fs.readFileSync(path.join(runningDir, 'job.json'), 'utf8')) as TrainingJob).status === 'stopped', 5000, 'persisted');

    const running = await jobs.create(loraConfig('model-a', ds.id));
    const queued = await jobs.create(loraConfig('model-b', ds.id));
    await waitFor(() => gates.has(running.id), 5000, 'runner');
    await jobs.shutdown();
    expect(jobs.get(running.id)).toMatchObject({ status: 'stopped', error: INTERRUPTED_BY_RESTART });
    expect(jobs.get(queued.id)).toMatchObject({ status: 'stopped', error: expect.stringMatching(/Not started: Somnus closed/) });
    await expect(jobs.create(loraConfig('model-c', ds.id))).rejects.toMatchObject({ status: 503 });
  });

  it('resumes a stopped or failed LoRA job in its own folder from the saved checkpoint', async () => {
    let runs = 0;
    const seenDirs: string[] = [];
    const { jobs, ds } = await setup({
      runners: {
        lora: async (ctx) => {
          runs++;
          seenDirs.push(ctx.dir);
          if (ctx.job.config.name === 'oom' && runs === 1) {
            fs.mkdirSync(path.join(ctx.dir, 'adapter', 'checkpoints', 'checkpoint-100'), { recursive: true });
            fs.writeFileSync(path.join(ctx.dir, 'adapter', 'checkpoints', 'checkpoint-100', 'trainer_state.json'), '{}');
            ctx.addMetric({ step: 120, epoch: 0.5, loss: 1, evalLoss: null, learningRate: null });
            throw new Error('CUDA out of memory');
          }
        },
      },
    });
    const job = await jobs.create(loraConfig('oom', ds.id));
    await waitFor(() => !jobs.isActive(job.id), 5000, 'failing run');
    expect(jobs.get(job.id)).toMatchObject({ status: 'failed', error: 'CUDA out of memory', resumable: { stage: 'sft', step: 100 } });
    expect(jobs.list()[0].resumable).toEqual({ stage: 'sft', step: 100 });

    const resumed = await jobs.resume(job.id);
    // the instant fake runner may already be done when resume() returns
    expect(resumed).toMatchObject({ id: job.id, status: expect.stringMatching(/^(running|completed)$/), error: null });
    await waitFor(() => !jobs.isActive(job.id), 5000, 'resumed run');
    expect(jobs.get(job.id)).toMatchObject({ status: 'completed', error: null });
    expect(jobs.get(job.id)!.resumable).toBeUndefined();
    expect(runs).toBe(2);
    expect(seenDirs).toEqual([jobs.dirOf(job.id), jobs.dirOf(job.id)]);
    expect(jobs.get(job.id)!.logTail).toMatch(/Failed: CUDA out of memory[\s\S]*=== LoRA fine-tune → oom/);
    await expect(jobs.resume(job.id)).rejects.toMatchObject({ status: 409, message: 'This job has already finished.' });

    // no checkpoint yet → nothing to continue from
    const gated = await setup();
    const g = await gated.jobs.create(loraConfig('gated', gated.ds.id));
    await waitFor(() => gated.gates.has(g.id), 5000, 'gated runner');
    await expect(gated.jobs.resume(g.id)).rejects.toMatchObject({ status: 409, message: 'This job is already queued or running.' });
    await gated.jobs.stop(g.id);
    expect(gated.jobs.get(g.id)!.resumable).toBeNull();
    await expect(gated.jobs.resume(g.id)).rejects.toMatchObject({ status: 409, message: expect.stringMatching(/before its first checkpoint/) });

    // a resumed job waits behind another GPU job; a running job with the same output name blocks it
    const ck = path.join(gated.jobs.dirOf(g.id), 'adapter', 'checkpoints', 'checkpoint-50');
    fs.mkdirSync(ck, { recursive: true });
    fs.writeFileSync(path.join(ck, 'trainer_state.json'), '{}');
    const same = await gated.jobs.create(loraConfig('gated', gated.ds.id));
    await expect(gated.jobs.resume(g.id)).rejects.toMatchObject({ status: 409, message: expect.stringMatching(/"gated" is already queued or running/) });
    await gated.jobs.stop(same.id);
    const other = await gated.jobs.create(loraConfig('other', gated.ds.id));
    await waitFor(() => gated.gates.has(other.id), 5000, 'other runner');
    expect(await gated.jobs.resume(g.id)).toMatchObject({ status: 'queued', phaseDetail: expect.stringMatching(/Waiting for the current GPU/) });
    gated.gates.get(other.id)!();
    await waitFor(() => gated.jobs.get(g.id)!.status === 'running', 5000, 'resumed job to start');
  });

  it('only resumes LoRA jobs', async () => {
    const { jobs, gates } = await setup();
    const rl = await jobs.create(autoRlJobConfig('SQL queries'));
    await waitFor(() => gates.has(rl.id), 5000, 'rl runner');
    await jobs.stop(rl.id);
    expect(jobs.get(rl.id)!.resumable).toBeUndefined();
    await expect(jobs.resume(rl.id)).rejects.toMatchObject({ status: 400 });
    await expect(jobs.resume('job_000000000000')).rejects.toMatchObject({ status: 404 });
  });

  it('downsamples metric series, keeping the newest points', () => {
    const points = Array.from({ length: 3000 }, (_, i) => i);
    const out = downsampleMetrics(points);
    expect(out.length).toBeLessThanOrEqual(2000);
    expect(out[0]).toBe(0);
    expect(out.slice(-500)).toEqual(points.slice(-500));
    expect(downsampleMetrics(points.slice(0, 10))).toHaveLength(10);
  });
});
