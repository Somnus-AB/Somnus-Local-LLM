import fs from 'node:fs';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import type { ChatExample } from '../../src/shared/protocol';
import { DatasetStore } from '../../src/server/training/datasets';
import { downloadPreflight, ensureBaseModel, findCachedSnapshot, selectDownloadFiles } from '../../src/server/training/download';
import { evaluateModel, normalizeJudgeScore, runCompare, type EvalItem } from '../../src/server/training/evaluate';
import { architectureOf, exportToOllama, planExport, quantizeArg } from '../../src/server/training/export';
import { HfError, type HfModelInfo } from '../../src/server/training/hf';
import {
  defaultHyper,
  dpoArgs,
  dpoLearningRate,
  latestCheckpoint,
  loraResumePoint,
  requireReadyEnv,
  resolveTrainingDevice,
  runLoraJob,
  sftArgs,
} from '../../src/server/training/lora';
import { buildModelfile, modelfileQuote, pickFewShotExamples, runModelfileJob } from '../../src/server/training/modelfile';
import {
  GB,
  argValue,
  createFakeHf,
  createFakeOllama,
  createFakeOps,
  createFakePython,
  envStatus,
  fakeEnv,
  lastUserText,
  makeJobContext,
  makeTempDir,
  modelInfo,
  removeDir,
  schemaKeys,
  trainingPythonHandler,
} from './training-fakes';

const dirs: string[] = [];
const stores: DatasetStore[] = [];
function tmp(): string {
  const d = makeTempDir('lc-run-');
  dirs.push(d);
  return d;
}
afterEach(async () => {
  for (const s of stores.splice(0)) await s.shutdown();
  for (const d of dirs.splice(0)) removeDir(d);
});

const chat = (q: string, a: string): ChatExample => ({
  messages: [
    { role: 'user', content: q },
    { role: 'assistant', content: a },
  ],
});

function datasetStore(root: string): DatasetStore {
  const store = new DatasetStore({ dir: path.join(root, 'datasets'), emit: () => {} });
  store.load();
  stores.push(store);
  return store;
}

const TOPICS = [
  'sql joins', 'css grid', 'rust lifetimes', 'python generators', 'git rebase', 'docker volumes', 'http caching', 'unicode normalization',
  'tcp handshakes', 'react hooks', 'bash arrays', 'regex lookaheads', 'kubernetes probes', 'json schema', 'oauth scopes', 'b-tree indexes',
  'garbage collection', 'utf-8 encoding', 'dns records', 'linear regression',
];

// ───────────────────────────── Specialize (modelfile.ts) ─────────────────────────────

describe('Specialize', () => {
  it('quotes Modelfile values safely and builds Modelfiles', () => {
    expect(modelfileQuote('plain')).toBe('"""plain"""');
    const tricky = modelfileQuote('"quoted" and """triple"""');
    expect(tricky.startsWith('"""​"')).toBe(true);
    expect(tricky.endsWith('"​"""')).toBe(true);
    expect(tricky.slice(3, -3)).not.toContain('"""');
    expect(modelfileQuote('a\r\nb')).toBe('"""a\nb"""');

    expect(
      buildModelfile({
        from: 'llama3.2:3b',
        system: 'Be "nice"',
        messages: [{ user: 'hi', assistant: 'hello' }],
        parameters: [
          ['num_ctx', 8192],
          ['stop', '<|end|>'],
        ],
      }),
    ).toBe(['FROM llama3.2:3b', 'PARAMETER num_ctx 8192', 'PARAMETER stop <|end|>', 'SYSTEM """Be "nice"​"""', 'MESSAGE user """hi"""', 'MESSAGE assistant """hello"""', ''].join('\n'));
    expect(buildModelfile({ from: './my model' })).toBe('FROM "./my model"\n');
  });

  it('picks diverse, bounded few-shot examples deterministically', () => {
    const examples = TOPICS.map((t, i) => chat(`How do I use ${t}?`, `Here is how ${t} works: ${'detail '.repeat(i + 1)}`));
    examples.push(chat('How do I use sql joins?', 'duplicate prompt'));
    examples.push(chat('Huge', 'x'.repeat(5000)));
    const picked = pickFewShotExamples(examples);
    expect(picked).toHaveLength(12);
    expect(new Set(picked.map((p) => p.user)).size).toBe(12);
    expect(picked.some((p) => p.user === 'Huge')).toBe(false);
    expect(pickFewShotExamples(examples)).toEqual(picked);
    expect(pickFewShotExamples(examples, { max: 3 })).toHaveLength(3);
    const bounded = pickFewShotExamples(examples, { totalChars: 200 });
    expect(bounded.length).toBeGreaterThan(0);
    expect(bounded.reduce((n, p) => n + p.user.length + p.assistant.length, 0)).toBeLessThanOrEqual(200);
    expect(pickFewShotExamples([])).toEqual([]);
  });

  it('specializes an installed model with a teacher-written system prompt, few-shot examples and a quick eval', async () => {
    const root = tmp();
    const store = datasetStore(root);
    const ds = await store.create({ name: 'Pirate talk', description: 'Answers like a pirate', kind: 'chat' });
    await store.addExamples(ds.id, TOPICS.slice(0, 12).map((t) => chat(`Tell me about ${t}`, `Arr, ${t} be fine`)));
    const ollama = createFakeOllama(
      (req) => {
        if (schemaKeys(req).includes('system_prompt')) return JSON.stringify({ system_prompt: 'You are a pirate assistant. Always answer like a pirate.' });
        if (schemaKeys(req).includes('score')) return JSON.stringify({ reason: 'ok', score: lastUserText(req).includes('pirate-bot:') ? 8 : 4 });
        return `${req.model}: answer`;
      },
      [modelInfo('llama3.2:3b', { parameterSize: '3.2B' }), modelInfo('qwen3:32b', { parameterSize: '32B' })],
    );
    const { ops, state } = createFakeOps();
    const ctx = makeJobContext({
      root,
      ollama,
      ops,
      datasets: store,
      teachers: ['glm-5.2:cloud', 'qwen3:32b'],
      config: { name: 'pirate-bot', method: 'modelfile', baseModel: 'llama3.2:3b', datasetIds: [ds.id], systemPrompt: 'Answer like a pirate.' },
    });
    await runModelfileJob(ctx);

    expect(state.created).toHaveLength(1);
    const created = state.created[0];
    expect(created).toMatchObject({ name: 'pirate-bot', cwd: ctx.dir, modelfile: 'Modelfile', quantize: null });
    expect(created.text.startsWith('FROM llama3.2:3b\nPARAMETER num_ctx 8192\nSYSTEM """You are a pirate assistant.')).toBe(true);
    expect(created.text.split('\n').filter((l) => l.startsWith('MESSAGE user ')).length).toBe(10);
    expect(created.text.split('\n').filter((l) => l.startsWith('MESSAGE assistant ')).length).toBe(10);
    const promptCall = ollama.calls.find((c) => schemaKeys(c).includes('system_prompt'))!;
    expect(promptCall.model).toBe('qwen3:32b');
    expect(lastUserText(promptCall)).toContain('Answer like a pirate.');
    expect(ctx.job.outputModel).toBe('pirate-bot');
    expect(ctx.job.evals.map((e) => [e.label, e.model, e.score])).toEqual([
      ['baseline', 'llama3.2:3b', 40],
      ['final', 'pirate-bot', 80],
    ]);
    expect(ctx.phases.at(-1)).toMatchObject({ phase: 'done' });
  });

  it('refuses cloud and missing base models', async () => {
    const cloud = makeJobContext({
      root: tmp(),
      ollama: createFakeOllama(() => 'x', [modelInfo('glm-5.2:cloud', { isCloud: true })]),
      config: { method: 'modelfile', baseModel: 'glm-5.2:cloud', systemPrompt: 'x' },
    });
    await expect(runModelfileJob(cloud)).rejects.toThrow(/cloud model/);
    const missing = makeJobContext({ root: tmp(), config: { method: 'modelfile', baseModel: 'nope:1b', systemPrompt: 'x' } });
    await expect(runModelfileJob(missing)).rejects.toThrow(/"nope:1b" is not installed/);
  });
});

// ───────────────────────────── export.ts ─────────────────────────────

describe('export to Ollama', () => {
  function mergedModel(root: string, modelType: string | null): string {
    const dir = path.join(root, 'job', 'merged');
    fs.mkdirSync(dir, { recursive: true });
    if (modelType) fs.writeFileSync(path.join(dir, 'config.json'), JSON.stringify({ model_type: modelType }));
    return dir;
  }

  it('picks the export strategy from the architecture', () => {
    expect(architectureOf({ model_type: 'Qwen2' })).toBe('qwen2');
    expect(architectureOf({ architectures: ['Gemma2ForCausalLM'] })).toBe('gemma2');
    expect(architectureOf({ architectures: ['Qwen3ForCausalLM'] })).toBe('qwen3');
    expect(architectureOf(null)).toBeNull();
    expect(planExport('llama', true)).toMatchObject({ steps: ['safetensors', 'gguf'] });
    expect(planExport('phi3', false)).toMatchObject({ steps: ['safetensors'] });
    expect(planExport('qwen2', true)).toMatchObject({ steps: ['gguf'] });
    expect(planExport('qwen3', false)).toMatchObject({ error: expect.stringMatching(/converter is not installed/) });
    expect(quantizeArg('f16')).toBeNull();
    expect(quantizeArg('q8_0')).toBe('q8_0');
  });

  it('imports llama-family safetensors directly and verifies the model', async () => {
    const root = tmp();
    const merged = mergedModel(root, 'llama');
    const { ops, state } = createFakeOps();
    const ctx = makeJobContext({ root, ops });
    expect(await exportToOllama(ctx, { mergedDir: merged, name: 'demo', system: 'Be brief.', quantize: 'q4_K_M' })).toEqual({ model: 'demo', strategy: 'safetensors' });
    expect(state.created).toEqual([
      { name: 'demo', cwd: path.dirname(merged), modelfile: 'Modelfile.merged', quantize: 'q4_K_M', text: 'FROM ./merged\nSYSTEM """Be brief."""\n' },
    ]);
    expect(ctx.logs.some((l) => l.startsWith('Test prompt OK (demo)'))).toBe(true);
  });

  it('falls back to llama.cpp GGUF conversion when the direct import fails', async () => {
    const root = tmp();
    const merged = mergedModel(root, 'llama');
    const { ops, state } = createFakeOps({
      onCreate: (opts) => {
        if (opts.modelfile?.startsWith('Modelfile.')) throw new Error('unsupported architecture');
      },
    });
    const python = createFakePython(trainingPythonHandler());
    const converter = path.join(root, 'llama.cpp', 'convert_hf_to_gguf.py');
    const ctx = makeJobContext({ root, ops, python, env: fakeEnv(envStatus(), converter) });
    const res = await exportToOllama(ctx, { mergedDir: merged, name: 'demo', system: '', quantize: 'f16' });
    expect(res.strategy).toBe('gguf');
    const ggufDir = path.join(path.dirname(merged), 'gguf-merged');
    expect(python.calls[0]).toMatchObject({ script: converter, args: [merged, '--outfile', path.join(ggufDir, 'model-f16.gguf'), '--outtype', 'f16'] });
    expect(state.created).toEqual([{ name: 'demo', cwd: ggufDir, modelfile: 'Modelfile', quantize: null, text: 'FROM ./model-f16.gguf\n' }]);
    expect(fs.existsSync(ggufDir)).toBe(false);
    expect(ctx.logs.join('\n')).toMatch(/direct safetensors import failed: unsupported architecture/);
    expect(fs.existsSync(merged)).toBe(true);
  });

  it('writes q8_0 with the converter and drops the merged weights before ollama create', async () => {
    const root = tmp();
    const merged = mergedModel(root, 'qwen3');
    let mergedAtCreate: boolean | null = null;
    const { ops, state } = createFakeOps({ onCreate: () => void (mergedAtCreate = fs.existsSync(merged)) });
    const python = createFakePython(trainingPythonHandler());
    const converter = path.join(root, 'llama.cpp', 'convert_hf_to_gguf.py');
    const ctx = makeJobContext({ root, ops, python, env: fakeEnv(envStatus(), converter) });
    const res = await exportToOllama(ctx, { mergedDir: merged, name: 'demo', system: '', quantize: 'q8_0', discardMergedAfterConvert: true });
    expect(res.strategy).toBe('gguf');
    expect(argValue(python.calls[0].args, '--outtype')).toBe('q8_0');
    expect(state.created).toEqual([expect.objectContaining({ quantize: null, text: 'FROM ./model-q8_0.gguf\n' })]);
    expect(mergedAtCreate).toBe(false);
    expect(fs.existsSync(merged)).toBe(false);
    expect(ctx.logs.join('\n')).toMatch(/Removed the merged safetensors after the GGUF conversion/);
  });

  it('falls back to a q8_0 GGUF when Ollama cannot quantize GGUF imports, and remembers it', async () => {
    const root = tmp();
    const converter = path.join(root, 'llama.cpp', 'convert_hf_to_gguf.py');
    const { ops, state } = createFakeOps({
      onCreate: (opts) => {
        if (opts.quantize) {
          throw new Error('ollama create demo failed (exit code 1): Error: create-time quantization is only supported for safetensors imports; quantize GGUF models before importing');
        }
      },
    });
    const python = createFakePython(trainingPythonHandler());
    const ctx = makeJobContext({ root, ops, python, env: fakeEnv(envStatus(), converter) });
    const merged = mergedModel(root, 'qwen3');
    const res = await exportToOllama(ctx, { mergedDir: merged, name: 'demo', system: '', quantize: 'q4_K_M', discardMergedAfterConvert: true });
    expect(res.strategy).toBe('gguf');
    expect(python.calls.map((c) => argValue(c.args, '--outtype'))).toEqual(['f16', 'q8_0']);
    expect(state.created).toEqual([expect.objectContaining({ quantize: null, text: 'FROM ./model-q8_0.gguf\n' })]);
    expect(fs.existsSync(merged)).toBe(false);
    expect(ctx.logs.join('\n')).toMatch(/can't quantize GGUF imports/);

    // the next export goes straight to q8_0 without the failing attempt
    const merged2 = mergedModel(tmp(), 'qwen3');
    const python2 = createFakePython(trainingPythonHandler());
    const ctx2 = makeJobContext({ root, ops, python: python2, env: fakeEnv(envStatus(), converter) });
    await exportToOllama(ctx2, { mergedDir: merged2, name: 'demo2', system: '', quantize: 'q4_K_M' });
    expect(python2.calls.map((c) => argValue(c.args, '--outtype'))).toEqual(['q8_0']);
    expect(state.created.at(-1)).toMatchObject({ name: 'demo2', quantize: null });
  });

  it('keeps the merged weights until a q4_K_M import succeeded', async () => {
    const root = tmp();
    const merged = mergedModel(root, 'qwen3');
    let mergedAtCreate: boolean | null = null;
    const { ops, state } = createFakeOps({ onCreate: () => void (mergedAtCreate = fs.existsSync(merged)) });
    const converter = path.join(root, 'llama.cpp', 'convert_hf_to_gguf.py');
    const ctx = makeJobContext({ root, ops, python: createFakePython(trainingPythonHandler()), env: fakeEnv(envStatus(), converter) });
    await exportToOllama(ctx, { mergedDir: merged, name: 'demo', system: '', quantize: 'q4_K_M', discardMergedAfterConvert: true });
    expect(state.created).toEqual([expect.objectContaining({ quantize: 'q4_K_M', text: 'FROM ./model-f16.gguf\n' })]);
    expect(mergedAtCreate).toBe(true);
    expect(fs.existsSync(merged)).toBe(false);
  });

  it('explains exports that cannot work', async () => {
    const root = tmp();
    const ctx = makeJobContext({ root });
    await expect(exportToOllama(ctx, { mergedDir: mergedModel(root, 'qwen3'), name: 'demo', system: '', quantize: 'q4_K_M' })).rejects.toThrow(/converter is not installed/);
    const noConfig = path.join(root, 'empty');
    fs.mkdirSync(noConfig);
    await expect(exportToOllama(ctx, { mergedDir: noConfig, name: 'demo', system: '', quantize: 'q4_K_M' })).rejects.toThrow(/has no config\.json/);
    const silent = makeJobContext({ root: tmp(), ollama: createFakeOllama(() => '') });
    await expect(exportToOllama(silent, { mergedDir: mergedModel(tmp(), 'llama'), name: 'demo', system: '', quantize: 'q4_K_M' })).rejects.toThrow(/empty answer/);
  });
});

// ───────────────────────────── LoRA (lora.ts) ─────────────────────────────

describe('LoRA fine-tuning', () => {
  it('builds training arguments and checks the environment', async () => {
    const hyper = defaultHyper('lora');
    const args = sftArgs({ model: 'M', data: 'd.jsonl', output: 'out', evalData: 'e.jsonl', device: 'gpu', hyper, system: '-starts with a dash', resume: true });
    expect(args).toContain('--system-prompt=-starts with a dash');
    expect(args.slice(-3)).toEqual(['--eval-data', 'e.jsonl', '--resume']);
    expect(argValue(args, '--learning-rate')).toBe('0.0002');
    const dpo = dpoArgs({ model: 'M', data: 'p.jsonl', output: 'o', device: 'cpu', hyper, system: '' });
    expect(argValue(dpo, '--epochs')).toBe('1');
    expect(Number(argValue(dpo, '--learning-rate'))).toBeCloseTo(2e-5);
    expect(dpoLearningRate(1e-6)).toBe(1e-6);

    expect(resolveTrainingDevice(makeJobContext({ root: tmp(), config: { device: 'auto' }, settings: { trainingDevice: 'gpu' } }))).toBe('gpu');
    await expect(
      requireReadyEnv(makeJobContext({ root: tmp(), env: fakeEnv(envStatus({ ready: false, issues: ['Missing Python packages: trl. Run the setup again.'] })) })),
    ).rejects.toThrow(/not ready: Missing Python packages: trl/);
    await expect(requireReadyEnv(makeJobContext({ root: tmp(), env: fakeEnv(envStatus({ setupRunning: true })) }))).rejects.toThrow(/still running/);
    await expect(requireReadyEnv(makeJobContext({ root: tmp(), config: { device: 'gpu' }, env: fakeEnv(envStatus({ device: 'cpu' })) }))).rejects.toThrow(
      /GPU training was requested/,
    );
    await expect(requireReadyEnv(makeJobContext({ root: tmp(), config: { device: 'gpu' }, env: fakeEnv(envStatus({ device: 'rocm' })) }))).resolves.toBeUndefined();
  });

  it('runs SFT + DPO, merges, imports into Ollama and cleans up', async () => {
    const root = tmp();
    const store = datasetStore(root);
    const chatDs = await store.create({ name: 'Chat', kind: 'chat' });
    await store.addExamples(chatDs.id, [chat('q1', 'a1'), chat('q2', 'a2'), chat('q3', 'a3')]);
    const prefDs = await store.create({ name: 'Prefs', kind: 'preference' });
    await store.addExamples(prefDs.id, [
      { prompt: 'p1', chosen: 'good1', rejected: 'bad1' },
      { prompt: 'p2', chosen: 'good2', rejected: 'bad2' },
    ]);
    const base = path.join(root, 'base');
    fs.mkdirSync(base);
    fs.writeFileSync(path.join(base, 'config.json'), '{"model_type":"llama"}');
    const python = createFakePython(trainingPythonHandler());
    const { ops, state } = createFakeOps();
    const ctx = makeJobContext({
      root,
      python,
      ops,
      datasets: store,
      env: fakeEnv(envStatus({ device: 'rocm' })),
      config: { name: 'support-bot', method: 'lora', baseModel: base, datasetIds: [chatDs.id, prefDs.id], device: 'gpu', systemPrompt: 'Be kind.' },
    });
    await runLoraJob(ctx);

    expect(python.calls.map((c) => c.module)).toEqual(['sft', 'merge_export', 'dpo', 'merge_export']);
    expect(argValue(python.calls[0].args, '--model')).toBe(base);
    expect(argValue(python.calls[0].args, '--device')).toBe('gpu');
    expect(python.calls[0].args).toContain('--system-prompt=Be kind.');
    expect(python.calls[0].args).not.toContain('--resume');
    expect(argValue(python.calls[1].args, '--output')).toBe(path.join(ctx.dir, 'merged-sft'));
    expect(argValue(python.calls[2].args, '--model')).toBe(path.join(ctx.dir, 'merged-sft'));
    expect(argValue(python.calls[3].args, '--adapter')).toBe(path.join(ctx.dir, 'adapter-dpo'));
    expect(fs.readFileSync(path.join(ctx.dir, 'data', 'train.jsonl'), 'utf8').trim().split('\n')).toHaveLength(5);
    expect(fs.readFileSync(path.join(ctx.dir, 'data', 'pairs.jsonl'), 'utf8').trim().split('\n')).toHaveLength(2);
    expect(ctx.job.metrics.map((m) => m.step)).toEqual([1, 2, 3, 4]);
    expect(ctx.logs.filter((l) => l === '[unload ollama]')).toHaveLength(2);
    expect(state.created).toHaveLength(1);
    expect(state.created[0]).toMatchObject({ name: 'support-bot', quantize: 'q4_K_M', text: 'FROM ./merged\nSYSTEM """Be kind."""\n' });
    expect(fs.existsSync(path.join(ctx.dir, 'merged'))).toBe(false);
    expect(fs.existsSync(path.join(ctx.dir, 'merged-sft'))).toBe(false);
    expect(ctx.job.outputModel).toBe('support-bot');
    expect(ctx.phases.at(-1)).toMatchObject({ phase: 'done' });
  });

  it('reports training failures with the hint from Python', async () => {
    const root = tmp();
    const store = datasetStore(root);
    const ds = await store.create({ name: 'Chat', kind: 'chat' });
    await store.addExamples(ds.id, [chat('q1', 'a1')]);
    const base = path.join(root, 'base');
    fs.mkdirSync(base);
    fs.writeFileSync(path.join(base, 'config.json'), '{}');
    const python = createFakePython(async (req) => (req.module === 'sft' ? { error: { message: 'CUDA out of memory', kind: 'oom', hint: 'Use a smaller model.' } } : {}));
    const ctx = makeJobContext({ root, python, datasets: store, config: { method: 'lora', baseModel: base, datasetIds: [ds.id] } });
    await expect(runLoraJob(ctx)).rejects.toThrow('LoRA training failed: CUDA out of memory\nUse a smaller model.');
  });

  /** checkpoint-<step> as HF Trainer writes it; `complete: false` = cut off mid-save (no trainer_state.json). */
  function writeCheckpoint(checkpoints: string, step: number, complete = true): void {
    const dir = path.join(checkpoints, `checkpoint-${step}`);
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(path.join(dir, 'adapter_model.safetensors'), 'w');
    if (complete) fs.writeFileSync(path.join(dir, 'trainer_state.json'), JSON.stringify({ global_step: step }));
  }

  async function loraSetup(o: { preference?: boolean } = {}) {
    const root = tmp();
    const store = datasetStore(root);
    const chatDs = await store.create({ name: 'Chat', kind: 'chat' });
    await store.addExamples(chatDs.id, [chat('q1', 'a1'), chat('q2', 'a2')]);
    const ids = [chatDs.id];
    if (o.preference) {
      const prefDs = await store.create({ name: 'Prefs', kind: 'preference' });
      await store.addExamples(prefDs.id, [
        { prompt: 'p1', chosen: 'good1', rejected: 'bad1' },
        { prompt: 'p2', chosen: 'good2', rejected: 'bad2' },
      ]);
      ids.push(prefDs.id);
    }
    const base = path.join(root, 'base');
    fs.mkdirSync(base);
    fs.writeFileSync(path.join(base, 'config.json'), '{"model_type":"llama"}');
    return { root, store, ids, base };
  }

  it('finds the newest complete checkpoint and what a stopped job folder kept', () => {
    const dir = tmp();
    const sftCk = path.join(dir, 'adapter', 'checkpoints');
    expect(latestCheckpoint(sftCk)).toBeNull();
    expect(loraResumePoint(dir)).toBeNull();
    writeCheckpoint(sftCk, 50);
    writeCheckpoint(sftCk, 100);
    writeCheckpoint(sftCk, 150, false);
    fs.mkdirSync(path.join(sftCk, 'checkpoint-abc'));
    expect(latestCheckpoint(sftCk)).toEqual({ step: 100, dir: path.join(sftCk, 'checkpoint-100') });
    expect(loraResumePoint(dir)).toEqual({ stage: 'sft', step: 100 });

    fs.writeFileSync(path.join(dir, 'adapter', 'training_summary.json'), JSON.stringify({ steps: 180 }));
    expect(loraResumePoint(dir)).toEqual({ stage: 'export', step: null });
    fs.mkdirSync(path.join(dir, 'data'));
    fs.writeFileSync(path.join(dir, 'data', 'pairs.jsonl'), '{}\n');
    expect(loraResumePoint(dir)).toEqual({ stage: 'dpo', step: null });
    writeCheckpoint(path.join(dir, 'adapter-dpo', 'checkpoints'), 50);
    expect(loraResumePoint(dir)).toEqual({ stage: 'dpo', step: 50 });
    fs.writeFileSync(path.join(dir, 'adapter-dpo', 'training_summary.json'), JSON.stringify({ steps: 60 }));
    expect(loraResumePoint(dir)).toEqual({ stage: 'export', step: null });
  });

  it('continues an interrupted SFT run from its newest checkpoint without duplicating metric steps', async () => {
    const { root, store, ids, base } = await loraSetup();
    const python = createFakePython(async (req, emit) => {
      if (req.module === 'sft') {
        const out = argValue(req.args, '--output')!;
        // a resumed HF Trainer reports global steps after the checkpoint
        emit({ type: 'metric', step: 3, max_steps: 4, epoch: 0.75, loss: 0.9, eval_loss: null, learning_rate: 1e-4 });
        emit({ type: 'metric', step: 4, max_steps: 4, epoch: 1, loss: 0.8, eval_loss: null, learning_rate: 5e-5 });
        fs.writeFileSync(path.join(out, 'training_summary.json'), JSON.stringify({ steps: 4 }));
        return { result: { adapter_dir: out, train_loss: 0.8, eval_loss: null, steps: 4 } };
      }
      return trainingPythonHandler()(req, emit);
    });
    const { ops, state } = createFakeOps();
    const ctx = makeJobContext({ root, python, ops, datasets: store, config: { name: 'resumed', method: 'lora', baseModel: base, datasetIds: ids } });
    writeCheckpoint(path.join(ctx.dir, 'adapter', 'checkpoints'), 2);
    writeCheckpoint(path.join(ctx.dir, 'adapter', 'checkpoints'), 3, false);
    // the earlier run had logged step 3 before it died, after the step-2 checkpoint
    ctx.job.metrics = [1, 2, 3].map((step) => ({ step, epoch: step / 4, loss: 2 - step / 10, evalLoss: null, learningRate: 1e-4, time: 1 }));
    await runLoraJob(ctx);

    expect(python.calls.map((c) => c.module)).toEqual(['sft', 'merge_export']);
    expect(python.calls[0].args).toContain('--resume');
    expect(ctx.job.metrics.map((m) => m.step)).toEqual([1, 2, 3, 4]);
    expect(ctx.job.metrics[2].loss).toBe(0.9);
    expect(ctx.logs).toContain('Continuing LoRA training from the checkpoint saved at step 2.');
    expect(state.created.map((c) => c.name)).toEqual(['resumed']);
    expect(ctx.phases.at(-1)).toMatchObject({ phase: 'done' });
  });

  it('keeps a finished SFT stage and continues DPO from its checkpoint after the SFT steps', async () => {
    const { root, store, ids, base } = await loraSetup({ preference: true });
    const python = createFakePython(async (req, emit) => {
      if (req.module === 'dpo') {
        const out = argValue(req.args, '--output')!;
        emit({ type: 'metric', step: 2, max_steps: 2, epoch: 1, loss: 1.1, eval_loss: null, learning_rate: 1e-5 });
        return { result: { adapter_dir: out, train_loss: 1.1, steps: 2 } };
      }
      return trainingPythonHandler()(req, emit);
    });
    const ctx = makeJobContext({ root, python, datasets: store, config: { name: 'pref', method: 'lora', baseModel: base, datasetIds: ids } });
    const adapter = path.join(ctx.dir, 'adapter');
    fs.mkdirSync(adapter, { recursive: true });
    fs.writeFileSync(path.join(adapter, 'training_summary.json'), JSON.stringify({ steps: 10 }));
    writeCheckpoint(path.join(ctx.dir, 'adapter-dpo', 'checkpoints'), 1);
    ctx.job.metrics = [5, 10, 11, 12].map((step) => ({ step, epoch: 1, loss: 1, evalLoss: null, learningRate: null, time: 1 }));
    await runLoraJob(ctx);

    // no second SFT run: merge for DPO, DPO (resumed), final merge
    expect(python.calls.map((c) => c.module)).toEqual(['merge_export', 'dpo', 'merge_export']);
    expect(python.calls[1].args).toContain('--resume');
    // DPO steps are offset by the 10 SFT steps; the earlier run's step 12 (after the DPO checkpoint) is replaced
    expect(ctx.job.metrics.map((m) => m.step)).toEqual([5, 10, 11, 12]);
    expect(ctx.job.metrics.at(-1)!.loss).toBe(1.1);
    expect(ctx.logs).toContain('LoRA training already finished in an earlier run — using the saved adapter.');
    expect(ctx.logs).toContain('Continuing DPO training from the checkpoint saved at step 1.');
  });

  it('only exports when every training stage finished before the job failed', async () => {
    const { root, store, ids, base } = await loraSetup();
    const python = createFakePython(trainingPythonHandler());
    const ctx = makeJobContext({ root, python, datasets: store, config: { name: 'export-only', method: 'lora', baseModel: base, datasetIds: ids } });
    fs.mkdirSync(path.join(ctx.dir, 'adapter'), { recursive: true });
    fs.writeFileSync(path.join(ctx.dir, 'adapter', 'training_summary.json'), JSON.stringify({ steps: 8 }));
    await runLoraJob(ctx);
    expect(python.calls.map((c) => c.module)).toEqual(['merge_export']);
    expect(ctx.job.outputModel).toBe('export-only');
  });
});

// ───────────────────────────── download.ts ─────────────────────────────

describe('base model download', () => {
  const REPO = 'Qwen/Qwen3-0.6B';
  const info = (over: Partial<HfModelInfo> = {}): HfModelInfo => ({
    id: REPO,
    gated: false,
    private: false,
    paramsB: 0.6,
    architectures: [],
    modelType: 'qwen3',
    license: null,
    pipelineTag: 'text-generation',
    tags: [],
    siblings: [
      { name: 'config.json', size: 1000 },
      { name: 'model.safetensors', size: 4 * GB },
    ],
    ...over,
  });

  function fakeSnapshot(hfHome: string, repo: string, files: string[], sha = 'abc123'): string {
    const dir = path.join(hfHome, 'hub', `models--${repo.replace('/', '--')}`);
    fs.mkdirSync(path.join(dir, 'refs'), { recursive: true });
    fs.writeFileSync(path.join(dir, 'refs', 'main'), sha);
    const snap = path.join(dir, 'snapshots', sha);
    fs.mkdirSync(snap, { recursive: true });
    for (const f of files) fs.writeFileSync(path.join(snap, f), '{}');
    return snap;
  }

  it('selects weights, config and tokenizer files and checks access and disk space', () => {
    const siblings = ['config.json', 'model-00001-of-00002.safetensors', 'model.safetensors.index.json', 'pytorch_model.bin', 'tokenizer.json', 'tokenizer.model', 'original/params.json', 'README.md', 'chat_template.jinja', 'merges.txt'].map(
      (name) => ({ name, size: 100 }),
    );
    expect(selectDownloadFiles(siblings).map((f) => f.name)).toEqual([
      'config.json',
      'model-00001-of-00002.safetensors',
      'model.safetensors.index.json',
      'tokenizer.json',
      'tokenizer.model',
      'chat_template.jinja',
      'merges.txt',
    ]);
    expect(downloadPreflight({ repo: 'x/y', info: info({ siblings: [{ name: 'config.json', size: 1 }] }), hasToken: false, diskFreeGb: 100 })).toEqual({
      ok: false,
      error: expect.stringMatching(/no safetensors weights/),
    });
    expect(downloadPreflight({ repo: 'meta-llama/Llama-3.2-1B-Instruct', info: info({ gated: true }), hasToken: false, diskFreeGb: 100 })).toMatchObject({
      ok: false,
      error: expect.stringMatching(/is gated[\s\S]*Settings/),
    });
    expect(downloadPreflight({ repo: 'meta-llama/Llama-3.2-1B-Instruct', info: info({ gated: true }), hasToken: true, diskFreeGb: 100 }).ok).toBe(true);
    expect(downloadPreflight({ repo: REPO, info: info(), hasToken: false, diskFreeGb: 7 })).toMatchObject({ ok: false, error: expect.stringMatching(/Not enough disk space/) });
    expect(downloadPreflight({ repo: REPO, info: info(), hasToken: false, diskFreeGb: 7, presentBytes: 6 * GB })).toMatchObject({ ok: true, totalBytes: 4 * GB + 1000 });
    expect(downloadPreflight({ repo: REPO, info: info(), hasToken: false, diskFreeGb: null }).ok).toBe(true);
  });

  it('finds complete snapshots in the Hugging Face cache', () => {
    const hfHome = tmp();
    expect(findCachedSnapshot(hfHome, REPO)).toBeNull();
    const snap = fakeSnapshot(hfHome, REPO, ['config.json', 'model.safetensors']);
    expect(findCachedSnapshot(hfHome, REPO)).toBe(snap);
    expect(findCachedSnapshot(hfHome, REPO, ['config.json', 'tokenizer.json'])).toBeNull();
    const blobs = path.join(hfHome, 'hub', 'models--Qwen--Qwen3-0.6B', 'blobs');
    fs.mkdirSync(blobs);
    fs.writeFileSync(path.join(blobs, 'abc.incomplete'), '');
    expect(findCachedSnapshot(hfHome, REPO)).toBeNull();
  });

  it('downloads with byte progress, then reuses the cache (also offline)', async () => {
    const root = tmp();
    const siblings = [
      { name: 'config.json', size: 1000 },
      { name: 'model.safetensors', size: 12_000_000 },
      { name: 'tokenizer.json', size: 6000 },
    ];
    const hf = createFakeHf({ modelInfo: async () => info({ siblings }) });
    let snap = '';
    let ctx = makeJobContext({ root });
    const python = createFakePython(async (req, emit) => {
      expect(req.module).toBe('download');
      emit({ type: 'progress', step: 6_003_500, max_steps: 12_007_000, unit: 'bytes' });
      snap = fakeSnapshot(ctx.paths.hfCache, REPO, ['config.json', 'model.safetensors', 'tokenizer.json']);
      return { result: { path: snap } };
    });
    ctx = makeJobContext({ root, hf, python });
    expect(await ensureBaseModel(ctx, REPO)).toBe(snap);
    expect(python.calls[0].args).toEqual(['--repo', REPO, '--min-free-factor', '2.5', '--file', 'config.json', '--file', 'model.safetensors', '--file', 'tokenizer.json']);
    expect(ctx.job.progress).toBe(0.5);
    expect(ctx.job.phaseDetail).toBe('Downloading Qwen3-0.6B · 0.1 / 0.1 GB');

    expect(await ensureBaseModel(ctx, REPO)).toBe(snap);
    expect(python.calls).toHaveLength(1);
    expect(ctx.logs).toContain(`${REPO} is already downloaded.`);

    const offline = makeJobContext({
      root,
      python,
      hf: createFakeHf({
        modelInfo: async () => {
          throw new Error('fetch failed');
        },
      }),
    });
    expect(await ensureBaseModel(offline, REPO)).toBe(snap);
    expect(offline.logs.join('\n')).toMatch(/Could not reach Hugging Face \(fetch failed\)/);
  });

  it('explains missing, gated, offline and failed downloads', async () => {
    const notFound = makeJobContext({
      root: tmp(),
      hf: createFakeHf({
        modelInfo: async () => {
          throw new HfError('Repository not found', 404);
        },
      }),
    });
    await expect(ensureBaseModel(notFound, 'org/missing')).rejects.toThrow(/was not found on Hugging Face/);
    const offline = makeJobContext({
      root: tmp(),
      hf: createFakeHf({
        modelInfo: async () => {
          throw new Error('fetch failed');
        },
      }),
    });
    await expect(ensureBaseModel(offline, REPO)).rejects.toThrow(/Could not check Qwen\/Qwen3-0\.6B on Hugging Face: fetch failed/);
    const gated = makeJobContext({ root: tmp(), hf: createFakeHf({ modelInfo: async () => info({ gated: true, siblings: [{ name: 'config.json', size: 1 }, { name: 'model.safetensors', size: 10 }] }) }) });
    await expect(ensureBaseModel(gated, 'meta-llama/Llama-3.2-1B-Instruct')).rejects.toThrow(/is gated/);
    const failing = makeJobContext({
      root: tmp(),
      hf: createFakeHf({ modelInfo: async () => info({ siblings: [{ name: 'config.json', size: 1 }, { name: 'model.safetensors', size: 10 }] }) }),
      python: createFakePython(async () => ({ error: { message: 'ConnectionError: offline', kind: 'network', hint: 'Check the internet connection.' } })),
    });
    await expect(ensureBaseModel(failing, REPO)).rejects.toThrow(/Downloading Qwen\/Qwen3-0\.6B failed: ConnectionError: offline/);
    const folder = tmp();
    await expect(ensureBaseModel(makeJobContext({ root: tmp() }), folder)).rejects.toThrow(/not a model folder/);
  });
});

// ───────────────────────────── evaluate.ts ─────────────────────────────

describe('evaluation and compare', () => {
  it('normalizes judge scores', () => {
    expect(normalizeJudgeScore(85, 10)).toBe(8.5);
    expect(normalizeJudgeScore('7', 10)).toBe(7);
    expect(normalizeJudgeScore(-1, 10)).toBeNull();
    expect(normalizeJudgeScore(1000, 10)).toBeNull();
    expect(normalizeJudgeScore(150, 100)).toBeNull();
    expect(normalizeJudgeScore('x', 100)).toBeNull();
  });

  it('evaluates a model with the judge and compares models side by side', async () => {
    const ollama = createFakeOllama((req) => {
      const user = lastUserText(req);
      if (schemaKeys(req).includes('score')) {
        // judge retries append a correction message, so look at the whole conversation
        const conversation = req.messages.map((m) => m.content).join('\n');
        if (conversation.includes('unjudgeable')) return '';
        return JSON.stringify({ reason: 'fine', score: conversation.includes('strong:') ? 9 : 6 });
      }
      if (req.model === 'broken') throw new Error('model "broken" not found');
      return `${req.model}: ${user}`;
    });
    const items: EvalItem[] = [
      { prompt: 'q1', reference: 'a1', rubric: null },
      { prompt: 'q2', reference: null, rubric: '- be right' },
      { prompt: 'unjudgeable', reference: null, rubric: null },
    ];
    const progress: [number, number][] = [];
    const res = await evaluateModel({ ollama, model: 'strong', judgeModel: 'judge', items, onProgress: (d, t) => progress.push([d, t]) });
    expect(res).toMatchObject({ score: 90, failed: 1 });
    expect(res.results[2]).toMatchObject({ answer: 'strong: unjudgeable', score: null, reason: expect.stringMatching(/^Not graded/) });
    expect(progress.at(-1)).toEqual([3, 3]);
    await expect(evaluateModel({ ollama, model: 'broken', judgeModel: 'judge', items })).rejects.toThrow(/Could not evaluate broken/);
    await expect(evaluateModel({ ollama, model: 'strong', judgeModel: 'judge', items: [] })).rejects.toThrow(/no evaluation prompts/);

    expect(await runCompare({ ollama, models: ['strong', 'weak', 'broken'], items: items.slice(0, 1), judgeModel: 'judge' })).toEqual([
      {
        prompt: 'q1',
        outputs: [
          { model: 'strong', text: 'strong: q1', score: 90 },
          { model: 'weak', text: 'weak: q1', score: 60 },
          { model: 'broken', text: '[error] model "broken" not found', score: null },
        ],
      },
    ]);
    expect((await runCompare({ ollama, models: ['weak'], items: items.slice(0, 1), judgeModel: null }))[0].outputs[0].score).toBeNull();
  });
});
