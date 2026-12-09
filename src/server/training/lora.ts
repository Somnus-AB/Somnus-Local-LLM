import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import type { ChatExample, TrainingHyper, TrainingMethod, TrainingResumePoint } from '../../shared/protocol';
import { examplePrompt, exampleResponse, loadTrainingExamples, toChatExample } from './datasets';
import { ensureBaseModel } from './download';
import { evaluateModel, type EvalItem } from './evaluate';
import { exportToOllama } from './export';
import { describePythonError, type PythonRunRequest } from './python';
import type { JobContext, JobRunner } from './types';
import { abortError, exists, isAbortError, isPlainObject, readJsonSync, removePath, seededShuffle } from './util';

/**
 * LoRA fine-tuning (SPEC-PHASE3.md §5.2 "lora.ts"): `sft.py` (+ `dpo.py` for preference data) → `merge_export.py`
 * → export.ts (Ollama import) → optional judge evaluation. The step helpers are shared with rl.ts.
 */

export function defaultHyper(method: TrainingMethod): TrainingHyper {
  if (method === 'rl') return { epochs: 1, learningRate: 1e-4, loraRank: 16, loraAlpha: 32, batchSize: 1, gradAccum: 8, maxSeqLen: 2048 };
  return { epochs: 3, learningRate: 2e-4, loraRank: 16, loraAlpha: 32, batchSize: 1, gradAccum: 8, maxSeqLen: 2048 };
}

export async function writeJsonl(file: string, rows: unknown[]): Promise<void> {
  await fsp.mkdir(path.dirname(file), { recursive: true });
  // Written in chunks: one joined string overflows V8's ~512 MB string limit on large datasets.
  const fh = await fsp.open(file, 'w');
  try {
    for (let i = 0; i < rows.length; i += 2000) {
      await fh.write(rows.slice(i, i + 2000).map((r) => JSON.stringify(r) + '\n').join(''), null, 'utf8');
    }
  } finally {
    await fh.close();
  }
}

export type TrainDevice = 'auto' | 'gpu' | 'cpu';

/** Job device, with 'auto' falling back to the Settings default. */
export function resolveTrainingDevice(ctx: Pick<JobContext, 'job' | 'settings'>): TrainDevice {
  return ctx.job.config.device === 'auto' ? ctx.settings().trainingDevice : ctx.job.config.device;
}

/** Throws a readable error unless the Python environment can train (probing once when the status is stale). */
export async function requireReadyEnv(ctx: Pick<JobContext, 'env' | 'job' | 'settings'>): Promise<void> {
  let status = ctx.env.status();
  if (status.setupRunning) throw new Error('The training environment setup is still running. Start the job when it has finished.');
  if (!status.ready && status.venv.exists) status = await ctx.env.refresh();
  if (!status.ready) {
    throw new Error(`The training environment is not ready: ${status.issues[0] ?? 'set it up on the Train overview first.'}`);
  }
  if (resolveTrainingDevice(ctx) === 'gpu' && status.device === 'cpu') {
    throw new Error(`GPU training was requested, but PyTorch can only use the CPU. ${status.issues.find((i) => /GPU|ROCm|CUDA/i.test(i)) ?? 'Re-run the environment setup with device GPU.'}`);
  }
}

/** Frees VRAM before GPU training (Ollama models are unloaded). */
export async function prepareForGpuTraining(ctx: JobContext, device: TrainDevice): Promise<void> {
  const env = ctx.env.status();
  if (device !== 'cpu' && (env.device === 'rocm' || env.device === 'cuda')) await ctx.unloadOllama();
}

export function sftArgs(opts: {
  model: string;
  data: string;
  output: string;
  evalData?: string | null;
  device: TrainDevice;
  hyper: TrainingHyper;
  learningRate?: number;
  system: string;
  resume?: boolean;
}): string[] {
  const h = opts.hyper;
  const args = [
    '--model',
    opts.model,
    '--data',
    opts.data,
    '--output',
    opts.output,
    '--device',
    opts.device,
    '--epochs',
    String(h.epochs),
    '--learning-rate',
    String(opts.learningRate ?? h.learningRate),
    '--lora-rank',
    String(h.loraRank),
    '--lora-alpha',
    String(h.loraAlpha),
    '--batch-size',
    String(h.batchSize),
    '--grad-accum',
    String(h.gradAccum),
    '--max-seq-len',
    String(h.maxSeqLen),
    // `=` form: a system prompt starting with "-" must not be parsed as an option
    `--system-prompt=${opts.system}`,
  ];
  if (opts.evalData) args.push('--eval-data', opts.evalData);
  if (opts.resume) args.push('--resume');
  return args;
}

/** DPO learning rate: a tenth of the SFT rate (LoRA DPO is unstable at SFT rates). */
export function dpoLearningRate(sftLearningRate: number): number {
  return Math.max(1e-6, sftLearningRate / 10);
}

export function dpoArgs(opts: {
  model: string;
  data: string;
  output: string;
  device: TrainDevice;
  hyper: TrainingHyper;
  learningRate?: number;
  system: string;
  resume?: boolean;
}): string[] {
  const h = opts.hyper;
  const args = [
    '--model',
    opts.model,
    '--data',
    opts.data,
    '--output',
    opts.output,
    '--device',
    opts.device,
    '--epochs',
    '1',
    '--learning-rate',
    String(opts.learningRate ?? dpoLearningRate(h.learningRate)),
    '--lora-rank',
    String(h.loraRank),
    '--lora-alpha',
    String(h.loraAlpha),
    '--batch-size',
    String(h.batchSize),
    '--grad-accum',
    String(h.gradAccum),
    '--max-seq-len',
    String(h.maxSeqLen),
    `--system-prompt=${opts.system}`,
  ];
  if (opts.resume) args.push('--resume');
  return args;
}

const PY_PHASES: Record<string, string> = {
  loading_data: 'Loading data',
  loading_model: 'Loading the model',
  tokenizing: 'Tokenizing',
  training: 'Training',
  evaluating: 'Evaluating',
  saving: 'Saving',
  merging: 'Merging the adapter',
  checking: 'Checking',
  downloading: 'Downloading',
};

/**
 * Runs one localclaude_train module: metrics → job metrics (steps continue after earlier trainings), progress →
 * `base + span × step/max`, logs → job log. Returns the `result` event or throws a readable error.
 */
export async function runPythonStep(
  ctx: JobContext,
  req: Pick<PythonRunRequest, 'module' | 'args' | 'cwd'>,
  what: string,
  progress: { base: number; span: number; label: string } | null = null,
  /** fixed offset for metric steps (a resumed trainer reports its global step, not a step counted from 1) */
  fixedStepOffset?: number,
): Promise<Record<string, unknown>> {
  const stepOffset = fixedStepOffset ?? lastMetricStep(ctx);
  const res = await ctx.python({
    ...req,
    signal: ctx.signal,
    onEvent: (event) => {
      switch (event.type) {
        case 'metric':
          ctx.addMetric({
            step: stepOffset + event.step,
            epoch: event.epoch ?? 0,
            loss: event.loss,
            evalLoss: event.eval_loss,
            learningRate: event.learning_rate,
          });
          if (progress && event.max_steps) {
            ctx.setProgress(progress.base + progress.span * Math.min(1, event.step / event.max_steps), `${progress.label} · step ${event.step} / ${event.max_steps}`);
          }
          break;
        case 'progress':
          if (progress && event.max_steps > 0 && event.unit !== 'bytes') {
            ctx.setProgress(progress.base + progress.span * Math.min(1, event.step / event.max_steps), `${progress.label} · step ${event.step} / ${event.max_steps}`);
          }
          break;
        case 'phase':
          ctx.setProgress(ctx.job.progress, `${progress?.label ?? what} · ${PY_PHASES[event.phase] ?? event.phase}`);
          break;
        case 'log':
          if (event.level !== 'debug') ctx.log(event.message);
          break;
        case 'error':
          ctx.log(`Error: ${event.message}${event.hint ? `\n${event.hint}` : ''}`);
          if (event.traceback) ctx.log(event.traceback.trimEnd());
          break;
        default:
          break;
      }
    },
    onLog: (line) => ctx.log(line),
  });
  if (res.aborted || ctx.signal.aborted) throw abortError();
  if (res.error || !res.result) throw new Error(describePythonError(res, what));
  return res.result;
}

function lastMetricStep(ctx: Pick<JobContext, 'job'>): number {
  const m = ctx.job.metrics;
  return m.length > 0 ? m[m.length - 1].step : 0;
}

type StepProgress = { base: number; span: number; label: string };

export async function runSft(
  ctx: JobContext,
  opts: Parameters<typeof sftArgs>[0] & { progress?: StepProgress; stepOffset?: number },
): Promise<{ adapterDir: string; trainLoss: number | null; evalLoss: number | null; steps: number | null }> {
  const result = await runPythonStep(ctx, { module: 'sft', args: sftArgs(opts), cwd: ctx.dir }, 'LoRA training', opts.progress ?? null, opts.stepOffset);
  return {
    adapterDir: typeof result.adapter_dir === 'string' ? result.adapter_dir : opts.output,
    trainLoss: typeof result.train_loss === 'number' ? result.train_loss : null,
    evalLoss: typeof result.eval_loss === 'number' ? result.eval_loss : null,
    steps: typeof result.steps === 'number' ? result.steps : null,
  };
}

export async function runDpo(
  ctx: JobContext,
  opts: Parameters<typeof dpoArgs>[0] & { progress?: StepProgress; stepOffset?: number },
): Promise<{ adapterDir: string; trainLoss: number | null }> {
  const result = await runPythonStep(ctx, { module: 'dpo', args: dpoArgs(opts), cwd: ctx.dir }, 'DPO training', opts.progress ?? null, opts.stepOffset);
  return {
    adapterDir: typeof result.adapter_dir === 'string' ? result.adapter_dir : opts.output,
    trainLoss: typeof result.train_loss === 'number' ? result.train_loss : null,
  };
}

/** merge_export.py: adapter merged into `base` (or the base alone) → fp16 safetensors in `output`. */
export async function runMerge(ctx: JobContext, opts: { base: string; adapter: string | null; output: string }): Promise<{ outputDir: string; modelType: string | null }> {
  const args = ['--base', opts.base, '--output', opts.output];
  if (opts.adapter) args.push('--adapter', opts.adapter);
  const result = await runPythonStep(ctx, { module: 'merge_export', args, cwd: ctx.dir }, opts.adapter ? 'Merging the adapter' : 'Exporting the base model');
  return {
    outputDir: typeof result.output_dir === 'string' ? result.output_dir : opts.output,
    modelType: typeof result.model_type === 'string' ? result.model_type : null,
  };
}

/** A local (non-cloud) judge for quick evaluations, or null. */
export async function pickJudge(ctx: JobContext): Promise<string | null> {
  const teachers = await ctx.suggestTeachers().catch(() => [] as string[]);
  return teachers.find((t) => !t.endsWith(':cloud')) ?? teachers[0] ?? null;
}

// ───────────────────────────── resume ─────────────────────────────

/**
 * Newest complete `checkpoint-<step>` in `folder` (HF Trainer). A folder without `trainer_state.json` was cut off
 * while saving (killed mid-write) and is skipped — sft.py/dpo.py `latest_checkpoint` applies the same rule.
 */
export function latestCheckpoint(folder: string): { step: number; dir: string } | null {
  let names: string[];
  try {
    names = fs.readdirSync(folder);
  } catch {
    return null;
  }
  let best: { step: number; dir: string } | null = null;
  for (const name of names) {
    const m = /^checkpoint-(\d+)$/.exec(name);
    if (!m) continue;
    const step = Number(m[1]);
    const dir = path.join(folder, name);
    if ((!best || step > best.step) && exists(path.join(dir, 'trainer_state.json'))) best = { step, dir };
  }
  return best;
}

/** `training_summary.json` written by sft.py/dpo.py once that stage finished and saved its adapter, or null. */
function stageSummary(adapterDir: string): Record<string, unknown> | null {
  const raw = readJsonSync<unknown>(path.join(adapterDir, 'training_summary.json'));
  return isPlainObject(raw) ? raw : null;
}

export const LORA_DIRS = { adapter: 'adapter', dpoAdapter: 'adapter-dpo', mergedSft: 'merged-sft', pairs: path.join('data', 'pairs.jsonl') } as const;

/**
 * What a LoRA job folder kept from an earlier run that stopped or failed: SFT checkpoint → continue SFT; SFT done →
 * continue (or start) DPO; all training done → only merge/export. null = no checkpoint yet (nothing to continue).
 */
export function loraResumePoint(jobDir: string): TrainingResumePoint | null {
  const adapter = path.join(jobDir, LORA_DIRS.adapter);
  if (!stageSummary(adapter)) {
    const ck = latestCheckpoint(path.join(adapter, 'checkpoints'));
    return ck ? { stage: 'sft', step: ck.step } : null;
  }
  const dpoAdapter = path.join(jobDir, LORA_DIRS.dpoAdapter);
  const hadDpo = exists(dpoAdapter) || exists(path.join(jobDir, LORA_DIRS.pairs));
  if (hadDpo && !stageSummary(dpoAdapter)) {
    return { stage: 'dpo', step: latestCheckpoint(path.join(dpoAdapter, 'checkpoints'))?.step ?? null };
  }
  return { stage: 'export', step: null };
}

/** Drops metric points after `maxStep` (a resumed trainer repeats the steps after its last checkpoint). */
function trimMetricsAfter(ctx: JobContext, maxStep: number): void {
  const kept = ctx.job.metrics.filter((m) => m.step <= maxStep);
  if (kept.length !== ctx.job.metrics.length) {
    ctx.job.metrics = kept;
    ctx.changed();
  }
}

export const runLoraJob: JobRunner = async (ctx) => {
  const { config } = ctx.job;
  ctx.setPhase('preparing', 'Checking the training environment', null);
  await requireReadyEnv(ctx);

  const { chat, preference } = await loadTrainingExamples(ctx.datasets, config.datasetIds);
  const sftRows: ChatExample[] = [...chat, ...preference.map(toChatExample)];
  if (sftRows.length === 0) throw new Error('The selected datasets have no examples.');
  let evalRows: ChatExample[] = [];
  if (config.evalDatasetId) {
    const evalData = await loadTrainingExamples(ctx.datasets, [config.evalDatasetId]);
    evalRows = [...evalData.chat, ...evalData.preference.map(toChatExample)];
  }
  const dataDir = path.join(ctx.dir, 'data');
  const trainFile = path.join(dataDir, 'train.jsonl');
  const evalFile = path.join(dataDir, 'eval.jsonl');
  const pairsFile = path.join(dataDir, 'pairs.jsonl');
  await writeJsonl(trainFile, sftRows);
  if (evalRows.length) await writeJsonl(evalFile, evalRows);
  if (preference.length) await writeJsonl(pairsFile, preference);
  ctx.log(`Training data: ${sftRows.length} conversations${preference.length ? `, ${preference.length} preference pairs` : ''}${evalRows.length ? `, ${evalRows.length} eval examples` : ''}.`);

  const baseDir = await ensureBaseModel(ctx, config.baseModel);
  const device = resolveTrainingDevice(ctx);
  await prepareForGpuTraining(ctx, device);
  const withDpo = preference.length >= 2;
  const adapter = path.join(ctx.dir, LORA_DIRS.adapter);
  // A resumed job (POST /training/jobs/:id/resume) runs in the same folder: finished stages are kept, an
  // interrupted stage continues from its newest checkpoint. A fresh job has none of these files.
  const sftSummary = stageSummary(adapter);
  let sftSteps: number | null = typeof sftSummary?.steps === 'number' ? sftSummary.steps : null;
  if (sftSummary) {
    ctx.log('LoRA training already finished in an earlier run — using the saved adapter.');
    ctx.setPhase('training', 'LoRA training (finished earlier)', withDpo ? 0.6 : 1);
  } else {
    const ck = latestCheckpoint(path.join(adapter, 'checkpoints'));
    trimMetricsAfter(ctx, ck?.step ?? 0);
    if (ck) ctx.log(`Continuing LoRA training from the checkpoint saved at step ${ck.step}.`);
    ctx.setPhase('training', `LoRA fine-tuning on ${sftRows.length} examples${ck ? ` (continuing from step ${ck.step})` : ''}`, 0);
    const sft = await runSft(ctx, {
      model: baseDir,
      data: trainFile,
      evalData: evalRows.length ? evalFile : null,
      output: adapter,
      device,
      hyper: config.hyper,
      system: config.systemPrompt,
      resume: ck !== null,
      stepOffset: 0,
      progress: { base: 0, span: withDpo ? 0.6 : 1, label: 'LoRA training' },
    });
    sftSteps = sft.steps;
  }

  let finalAdapter = adapter;
  let mergeBase = baseDir;
  if (withDpo) {
    const mergedSft = path.join(ctx.dir, LORA_DIRS.mergedSft);
    const dpoAdapter = path.join(ctx.dir, LORA_DIRS.dpoAdapter);
    const dpoDone = stageSummary(dpoAdapter) !== null;
    if (!dpoDone || !exists(path.join(mergedSft, 'config.json'))) {
      ctx.setPhase('exporting', 'Merging the SFT adapter before preference training', null);
      await runMerge(ctx, { base: baseDir, adapter, output: mergedSft });
    }
    if (dpoDone) {
      ctx.log('Preference (DPO) training already finished in an earlier run — using the saved adapter.');
    } else {
      await prepareForGpuTraining(ctx, device);
      const ck = latestCheckpoint(path.join(dpoAdapter, 'checkpoints'));
      const offset = sftSteps ?? lastMetricStep(ctx);
      trimMetricsAfter(ctx, offset + (ck?.step ?? 0));
      if (ck) ctx.log(`Continuing DPO training from the checkpoint saved at step ${ck.step}.`);
      ctx.setPhase('training', `DPO on ${preference.length} preference pairs${ck ? ` (continuing from step ${ck.step})` : ''}`, 0.6);
      await runDpo(ctx, {
        model: mergedSft,
        data: pairsFile,
        output: dpoAdapter,
        device,
        hyper: config.hyper,
        system: config.systemPrompt,
        resume: ck !== null,
        stepOffset: offset,
        progress: { base: 0.6, span: 0.4, label: 'DPO training' },
      });
    }
    finalAdapter = dpoAdapter;
    mergeBase = mergedSft;
  }

  ctx.setPhase('exporting', 'Merging the adapter into the base weights', null);
  const merged = path.join(ctx.dir, 'merged');
  await runMerge(ctx, { base: mergeBase, adapter: finalAdapter, output: merged });
  if (mergeBase !== baseDir) await removePath(mergeBase);
  await exportToOllama(ctx, {
    mergedDir: merged,
    name: config.name,
    system: config.systemPrompt,
    quantize: config.quantize,
    discardMergedAfterConvert: true,
  });
  ctx.job.outputModel = config.name;
  ctx.changed();
  await removePath(merged);
  ctx.log(`Removed the merged weights (the adapter stays in ${finalAdapter}).`);

  if (evalRows.length > 0) {
    const judge = await pickJudge(ctx);
    if (judge) {
      const items: EvalItem[] = seededShuffle(evalRows, 5)
        .slice(0, 20)
        .map((ex) => ({ prompt: examplePrompt(ex), reference: exampleResponse(ex), rubric: null }));
      ctx.setPhase('evaluating', `Scoring ${config.name} on ${items.length} eval prompts (judge ${judge})`, null);
      try {
        const res = await evaluateModel({
          ollama: ctx.ollama,
          model: config.name,
          judgeModel: judge,
          items,
          signal: ctx.signal,
          onProgress: (done, total) => ctx.setProgress(done / total, `Evaluated ${done} / ${total}`),
        });
        ctx.job.evals.push({ label: 'final', model: config.name, score: res.score, at: Date.now() });
        ctx.changed();
      } catch (err) {
        if (isAbortError(err) || ctx.signal.aborted) throw err;
        ctx.log(`The evaluation was skipped: ${(err as Error).message}`);
      }
    }
  }
  ctx.setPhase('done', `Created ${config.name}`, 1);
};
