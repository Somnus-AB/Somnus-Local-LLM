import { describe, expect, it } from 'vitest';
import type { ModelInfo } from '../../src/shared/protocol';
import type { BaseModelCatalog, BaseModelOption, DatasetInfo, TrainingEnvStatus, TrainingJob } from '../../src/shared/training';
import {
  AUTO_BASE,
  adjacentStep,
  applyAutoDefaults,
  baseParams,
  bestJobScore,
  changeWizardMethod,
  checkJsonl,
  cleanLogText,
  compareAverages,
  compareWins,
  createWizardDraft,
  defaultTeacher,
  draftToConfig,
  estimateDuration,
  estimateLoraVramGb,
  examplePreview,
  fallbackCatalog,
  formatLearningRate,
  formatMinutesRange,
  formatParamsB,
  formatScore,
  guessMapping,
  initialWizardStep,
  isAutoBase,
  jobStatusLabel,
  mappingComplete,
  normalizeProgress,
  objectiveFromInput,
  objectiveFromTopic,
  objectiveTopic,
  optionFit,
  parseDownloadDetail,
  parseNumberInput,
  parseParamsB,
  parsePromptList,
  pipelineFor,
  pipelineIndex,
  rankHfModels,
  resolveAutoBase,
  rlPlan,
  sanitizeModelName,
  setDraftBase,
  setDraftObjective,
  suggestModelName,
  validateExample,
  validateModelName,
  validateWizardStep,
  vramFit,
  wizardSteps,
  wizardWarnings,
  type WizardContext,
  pickTeacherModel,
} from '../../src/web/components/train/trainLogic';

// ───────────────────────────── fixtures ─────────────────────────────

function model(name: string, sizeGb: number, extra: Partial<ModelInfo> = {}): ModelInfo {
  return {
    name,
    family: 'qwen3',
    parameterSize: '',
    quantization: 'Q4_K_M',
    sizeBytes: sizeGb * 1024 ** 3,
    contextLength: 32768,
    capabilities: { completion: true, tools: true, thinking: true, vision: false } as ModelInfo['capabilities'],
    isCloud: false,
    modifiedAt: '',
    supportedEfforts: ['off', 'low', 'medium', 'high'],
    ...extra,
  };
}

function option(id: string, paramsB: number, extra: Partial<BaseModelOption> = {}): BaseModelOption {
  return {
    id,
    label: id.split('/')[1] ?? id,
    family: 'qwen3',
    paramsB,
    contextLength: 32768,
    loraVramGb: estimateLoraVramGb(paramsB),
    fitsGpu: true,
    gated: false,
    license: 'apache-2.0',
    installedOllamaMatch: null,
    recommended: true,
    downloaded: false,
    notes: '',
    ...extra,
  };
}

const CATALOG: BaseModelCatalog = {
  gpuMemoryGb: 20,
  recommendedId: 'Qwen/Qwen3-4B',
  options: [
    option('Qwen/Qwen3-1.7B', 1.7, { downloaded: true }),
    option('Qwen/Qwen3-4B', 4),
    option('google/gemma-3-4b-it', 4.3, { gated: true, installedOllamaMatch: 'gemma3:4b' }),
    option('meta-llama/Llama-3.1-8B-Instruct', 8, { fitsGpu: false, recommended: false }),
  ],
  notTrainable: [{ ollamaModel: 'qwen3.6:latest', reason: 'Far too large to fine-tune locally', suggestedId: 'Qwen/Qwen3-4B' }],
  suggestedTeachers: ['qwen3.6:latest', 'gpt-oss:20b'],
};

const ENV_READY: TrainingEnvStatus = {
  checkedAt: 0,
  python: { found: true, version: '3.12.4', path: 'python' },
  venv: { exists: true, path: 'venv', pythonVersion: '3.12.4' },
  packages: { torch: '2.8.0' },
  device: 'rocm',
  gpuName: 'AMD Radeon RX 7900 XT',
  gpuMemoryGb: 20,
  converter: { available: true, path: 'convert_hf_to_gguf.py' },
  diskFreeGb: 80,
  setupRunning: false,
  ready: true,
  issues: [],
};

function dataset(id: string, extra: Partial<DatasetInfo> = {}): DatasetInfo {
  return {
    id,
    name: `Dataset ${id}`,
    description: '',
    kind: 'chat',
    createdAt: 1,
    updatedAt: 1,
    examples: 100,
    tokensEstimate: 40_000,
    sources: [],
    building: false,
    buildProgress: null,
    buildDetail: null,
    error: null,
    ...extra,
  };
}

function ctx(extra: Partial<WizardContext> = {}): WizardContext {
  return {
    models: [model('qwen3.6:latest', 22), model('qwen3:4b', 2.5), model('gpt-oss:20b', 13)],
    datasets: [dataset('d1'), dataset('pref', { kind: 'preference' }), dataset('empty', { examples: 0 })],
    env: ENV_READY,
    trainingDevice: 'auto',
    huggingfaceTokenSet: false,
    defaultChatModel: null,
    catalog: CATALOG,
    ...extra,
  };
}

function job(extra: Partial<TrainingJob> = {}): TrainingJob {
  return {
    id: 'j1',
    createdAt: 0,
    updatedAt: 0,
    config: draftToConfig(createWizardDraft({ method: 'rl', objective: 'SQL' }, ctx())),
    status: 'running',
    phase: 'training',
    phaseDetail: null,
    progress: null,
    metrics: [],
    rounds: [],
    evals: [],
    outputModel: null,
    artifactsDir: 'C:\\data\\jobs\\j1',
    logTail: '',
    error: null,
    ...extra,
  };
}

// ───────────────────────────── numbers & names ─────────────────────────────

describe('formatting helpers', () => {
  it('normalizes progress fractions and percentages', () => {
    expect(normalizeProgress(0.5)).toBe(0.5);
    expect(normalizeProgress(42)).toBe(0.42);
    expect(normalizeProgress(150)).toBe(1);
    expect(normalizeProgress(-1)).toBe(0);
    expect(normalizeProgress(null)).toBeNull();
    expect(normalizeProgress(Number.NaN)).toBeNull();
  });

  it('formats scores, learning rates and parameter counts', () => {
    expect(formatScore(87.5)).toBe('87.5');
    expect(formatScore(90)).toBe('90');
    expect(formatScore(null)).toBe('—');
    expect(formatLearningRate(0.0002)).toBe('2e-4');
    expect(formatLearningRate(0.00015)).toBe('1.5e-4');
    expect(formatLearningRate(0.05)).toBe('0.05');
    expect(formatParamsB(0.6)).toBe('600M');
    expect(formatParamsB(1.7)).toBe('1.7B');
    expect(formatParamsB(4)).toBe('4B');
    expect(formatParamsB(null)).toBe('—');
  });

  it('parses number inputs strictly', () => {
    expect(parseNumberInput('2e-4')).toBe(0.0002);
    expect(parseNumberInput(' 16 ')).toBe(16);
    expect(parseNumberInput('.5')).toBe(0.5);
    expect(parseNumberInput('16px')).toBeNull();
    expect(parseNumberInput('')).toBeNull();
  });

  it('formats minute ranges in minutes or hours', () => {
    expect(formatMinutesRange(5, 15)).toBe('≈ 5–15 min');
    expect(formatMinutesRange(90, 240)).toBe('≈ 1.5–4 h');
    expect(formatMinutesRange(600, 600)).toBe('≈ 10 h');
  });

  it('sanitizes, validates and suggests model names', () => {
    expect(sanitizeModelName('  My SQL Expert!! ')).toBe('my-sql-expert');
    expect(validateModelName('sql-expert')).toBeNull();
    expect(validateModelName('SQL Expert')).not.toBeNull();
    expect(validateModelName('')).not.toBeNull();
    expect(suggestModelName('Become the best at writing SQL queries')).toBe('writing-sql-queries-expert');
    expect(suggestModelName('the a of')).toBe('my-model');
  });

  it('handles the "Become the best at" prefix', () => {
    expect(objectiveFromTopic('SQL queries.')).toBe('Become the best at SQL queries');
    expect(objectiveFromTopic('Become the best at chess')).toBe('Become the best at chess');
    expect(objectiveTopic('Become the best at SQL queries')).toBe('SQL queries');
    expect(objectiveTopic('poetry')).toBe('poetry');
    // typing keeps trailing spaces so words can be typed; empty input clears the objective
    expect(objectiveFromInput('writing ')).toBe('Become the best at writing ');
    expect(objectiveFromInput('   ')).toBe('');
    expect(objectiveFromInput('Become the best at go')).toBe('Become the best at go');
  });

  it('parses parameter counts from names', () => {
    expect(parseParamsB('Qwen2.5-1.5B-Instruct')).toBe(1.5);
    expect(parseParamsB('SmolLM2-360M')).toBe(0.36);
    expect(parseParamsB('7B')).toBe(7);
    expect(parseParamsB('Phi-3.5-mini')).toBeNull();
  });
});

// ───────────────────────────── base models ─────────────────────────────

describe('base models & VRAM fit', () => {
  it('uses the documented LoRA VRAM estimate', () => {
    // paramsB × 2 (bf16 weights) + paramsB × 0.8 + 2
    expect(estimateLoraVramGb(1.7)).toBe(6.8);
    expect(estimateLoraVramGb(4)).toBe(13.2);
    expect(estimateLoraVramGb(8)).toBe(24.4);
  });

  it('rates fit against VRAM with 20 % headroom', () => {
    expect(vramFit(1.7, 20).level).toBe('fits');
    expect(vramFit(5.5, 20).level).toBe('tight'); // 17.4 GB > 16
    expect(vramFit(8, 20).level).toBe('too-big');
    expect(vramFit(null, 20).level).toBe('unknown');
    expect(vramFit(4, null).level).toBe('fits'); // 20 GB assumed
  });

  it('respects the server fitsGpu flag for catalog options', () => {
    expect(optionFit(option('a/b', 8, { fitsGpu: false }), 20).level).toBe('too-big');
    expect(optionFit(option('a/b', 1.7), 20).level).toBe('fits');
    expect(optionFit(option('a/b', 5.5), 20).level).toBe('tight');
    expect(optionFit(option('a/b', 1.7, { fitsGpu: null }), null).level).toBe('unknown');
  });

  it('builds an offline fallback catalog with an ungated recommendation', () => {
    const c = fallbackCatalog(20);
    expect(c.gpuMemoryGb).toBe(20);
    expect(c.recommendedId).toBe('Qwen/Qwen3-4B');
    expect(c.options.every((o) => o.fitsGpu === true)).toBe(true);
    const small = fallbackCatalog(8);
    const rec = small.options.find((o) => o.id === small.recommendedId);
    expect(rec?.gated).toBe(false);
    expect(rec && rec.loraVramGb <= 8 * 0.8).toBe(true);
    expect(fallbackCatalog(null).options.every((o) => o.fitsGpu === null)).toBe(true);
  });

  it('resolves auto via the catalog, else the fallback list', () => {
    expect(resolveAutoBase(CATALOG, 20).id).toBe('Qwen/Qwen3-4B');
    expect(resolveAutoBase(null, 20).id).toBe('Qwen/Qwen3-4B');
    const small = resolveAutoBase(null, 6);
    expect(small.id).toBe('Qwen/Qwen3-0.6B');
    expect(estimateLoraVramGb(small.paramsB)).toBeLessThanOrEqual(6 * 0.8);
    // nothing fits with headroom → the smallest model
    expect(resolveAutoBase(null, 4).id).toBe('Qwen/Qwen2.5-0.5B-Instruct');
    expect(isAutoBase('AUTO')).toBe(true);
    expect(baseParams(AUTO_BASE, CATALOG, 20)).toBe(4);
    expect(baseParams('Qwen/Qwen3-1.7B', CATALOG, 20)).toBe(1.7);
    expect(baseParams('someone/Custom-7B-Chat', null, 20)).toBe(7);
  });

  it('picks the catalog teacher when installed, else a local fallback', () => {
    expect(defaultTeacher(ctx().models, CATALOG)).toBe('qwen3.6:latest');
    const noQwen = [model('gpt-oss:20b', 13), model('llama3.2:3b', 2)];
    expect(defaultTeacher(noQwen, CATALOG)).toBe('gpt-oss:20b');
    expect(defaultTeacher(noQwen, null)).toBe('gpt-oss:20b');
  });

  it('ranks Hugging Face hits: fits → ungated → instruct → downloads', () => {
    const ranked = rankHfModels(
      [
        { id: 'meta/Llama-8B-Instruct', downloads: 900, likes: 0, gated: false, paramsB: 8, sizeHint: '8B' },
        { id: 'meta/Llama-3B-Instruct', downloads: 800, likes: 0, gated: true, paramsB: 3, sizeHint: '3B' },
        { id: 'qwen/Qwen-3B', downloads: 700, likes: 0, gated: false, paramsB: 3, sizeHint: '3B' },
        { id: 'qwen/Qwen-3B-Instruct', downloads: 100, likes: 0, gated: false, paramsB: 3, sizeHint: '3B' },
      ],
      20,
    );
    expect(ranked.map((h) => h.id)).toEqual(['qwen/Qwen-3B-Instruct', 'qwen/Qwen-3B', 'meta/Llama-3B-Instruct', 'meta/Llama-8B-Instruct']);
  });
});

// ───────────────────────────── wizard ─────────────────────────────

describe('job wizard', () => {
  it('orders RL steps objective-first and opens at the first step after the method', () => {
    expect(wizardSteps('rl').map((s) => s.id)).toEqual(['method', 'data', 'base', 'settings', 'output', 'review']);
    expect(wizardSteps('lora').map((s) => s.id)).toEqual(['method', 'base', 'data', 'settings', 'output', 'review']);
    expect(wizardSteps('modelfile').map((s) => s.id)).toEqual(['method', 'base', 'data', 'output', 'review']);
    expect(initialWizardStep({ method: 'rl' })).toBe('data');
    expect(initialWizardStep({ method: 'lora' })).toBe('base');
    expect(initialWizardStep(null)).toBe('method');
    expect(adjacentStep('rl', 'data', 1)).toBe('base');
    expect(adjacentStep('rl', 'method', -1)).toBeNull();
    expect(adjacentStep('modelfile', 'settings', 1)).toBe('method');
  });

  it('creates an automatic Become-the-best draft from the objective alone', () => {
    const draft = createWizardDraft({ method: 'rl', objective: 'writing SQL queries' }, ctx());
    expect(draft.baseModel).toBe(AUTO_BASE);
    expect(draft.rl.objective).toBe('Become the best at writing SQL queries');
    expect(draft.rl.teacherModel).toBe('qwen3.6:latest');
    expect(draft.rl.judgeModel).toBe('qwen3.6:latest');
    expect(draft.rl.sources).toMatchObject({ huggingface: true, synthetic: true });
    expect(draft.rl.rounds).toBe(4);
    expect(draft.name).toBe('writing-sql-queries-expert');
    expect(validateWizardStep('review', draft, ctx())).toEqual([]);
    const config = draftToConfig(draft);
    expect(config.baseModel).toBe('auto');
    expect(config.rl?.objective).toBe('Become the best at writing SQL queries');
  });

  it('requires only a real objective for RL', () => {
    const draft = createWizardDraft({ method: 'rl' }, ctx());
    expect(validateWizardStep('data', draft, ctx())).toContain('Describe the objective — what should it become the best at?');
    const withObjective = setDraftObjective(draft, objectiveFromInput('chess openings'));
    expect(validateWizardStep('data', withObjective, ctx())).toEqual([]);
    expect(withObjective.name).toBe('chess-openings-expert');
    const touched = setDraftObjective({ ...withObjective, nameTouched: true, name: 'mine' }, 'Become the best at go');
    expect(touched.name).toBe('mine');
  });

  it('follows the catalog teacher until the user picks one', () => {
    const early = createWizardDraft({ method: 'rl', objective: 'x' }, ctx({ catalog: null, models: [] }));
    expect(early.rl.teacherModel).toBe('');
    const later = applyAutoDefaults(early, ctx());
    expect(later.rl.teacherModel).toBe('qwen3.6:latest');
    expect(applyAutoDefaults(later, ctx())).toBe(later);
    const touched = { ...later, teacherTouched: true, rl: { ...later.rl, teacherModel: 'gpt-oss:20b' } };
    expect(applyAutoDefaults(touched, ctx()).rl.teacherModel).toBe('gpt-oss:20b');
  });

  it('validates base models: auto, gated without token, too big', () => {
    const c = ctx();
    const draft = createWizardDraft({ method: 'lora', datasetIds: ['d1'] }, c);
    expect(validateWizardStep('base', draft, c)).toEqual([]);
    const gated = setDraftBase(draft, 'google/gemma-3-4b-it', c);
    expect(gated.baseGated).toBe(true);
    expect(validateWizardStep('base', gated, c)[0]).toMatch(/gated/);
    expect(validateWizardStep('base', gated, ctx({ huggingfaceTokenSet: true }))).toEqual([]);
    const big = setDraftBase(draft, 'meta-llama/Llama-3.1-8B-Instruct', c);
    expect(validateWizardStep('base', big, c)[0]).toMatch(/VRAM/);
    expect(validateWizardStep('base', setDraftBase(draft, 'not a repo', c), c)[0]).toMatch(/Hugging Face model id/);
  });

  it('validates LoRA data and blocks start without a ready environment', () => {
    const c = ctx();
    const draft = createWizardDraft({ method: 'lora' }, c);
    expect(validateWizardStep('data', draft, c)).toContain('Pick at least one chat dataset to train on.');
    const pref = { ...draft, datasetIds: ['pref'] };
    expect(validateWizardStep('data', pref, c)[0]).toMatch(/preference dataset/);
    const ok = { ...draft, datasetIds: ['d1'] };
    expect(validateWizardStep('review', ok, c)).toEqual([]);
    expect(validateWizardStep('review', ok, ctx({ env: { ...ENV_READY, ready: false } }))).toContain(
      'Set up the training environment first (Overview → Set up).',
    );
  });

  it('switching method resets the base kind and hyperparameters', () => {
    const c = ctx();
    const lora = createWizardDraft({ method: 'lora' }, c);
    const mf = changeWizardMethod(lora, 'modelfile', c);
    expect(mf.baseModel).toBe('qwen3.6:latest');
    const back = changeWizardMethod(mf, 'rl', c);
    expect(back.baseModel).toBe(AUTO_BASE);
    expect(back.hyper.epochs).toBe(1);
    expect(changeWizardMethod(back, 'rl', c)).toBe(back);
  });

  it('draftToConfig trims and filters sources', () => {
    const c = ctx();
    const draft = createWizardDraft({ method: 'rl', objective: 'x y z' }, c);
    const config = draftToConfig({
      ...draft,
      name: ' name ',
      rl: { ...draft.rl, sources: { ...draft.rl.sources, urls: [' https://a.example ', '', '  '], folder: '  ' } },
      evalDatasetId: 'd1',
      datasetIds: ['d1'],
    });
    expect(config.name).toBe('name');
    expect(config.rl?.sources.urls).toEqual(['https://a.example']);
    expect(config.rl?.sources.folder).toBeNull();
    expect(config.evalDatasetId).toBeNull(); // eval set may not be a training set
  });

  it('warns about downloads, name clashes and small judges', () => {
    const c = ctx({ models: [...ctx().models, model('sql-expert:latest', 1)] });
    const draft = setDraftBase(createWizardDraft({ method: 'lora', datasetIds: ['d1'] }, c), 'Qwen/Qwen3-4B', c);
    const warnings = wizardWarnings({ ...draft, name: 'sql-expert' }, c);
    expect(warnings.some((w) => /downloaded from Hugging Face/.test(w))).toBe(true);
    expect(warnings.some((w) => /already exists/.test(w))).toBe(true);
    const rl = createWizardDraft({ method: 'rl', objective: 'x' }, ctx({ catalog: null, models: [model('tiny:1b', 1)] }));
    expect(wizardWarnings(rl, ctx({ catalog: null, models: [model('tiny:1b', 1)] })).some((w) => /small judge/.test(w))).toBe(true);
  });

  it('plans an RL job with honest, ordered, positive time ranges', () => {
    const c = ctx();
    const draft = createWizardDraft({ method: 'rl', objective: 'SQL' }, c);
    const plan = rlPlan(draft, c);
    expect(plan.steps.map((s) => s.id)).toEqual(['data', 'download', 'evalset', 'baseline', 'rounds', 'import']);
    for (const s of plan.steps) {
      expect(s.lowMin).toBeGreaterThanOrEqual(0);
      expect(s.highMin).toBeGreaterThanOrEqual(s.lowMin);
    }
    expect(plan.base).toMatchObject({ id: 'Qwen/Qwen3-4B', auto: true, downloaded: false });
    expect(plan.lowMin).toBeGreaterThan(60);
    expect(plan.highMin).toBeGreaterThan(plan.lowMin);
    const downloaded = rlPlan(setDraftBase(draft, 'Qwen/Qwen3-1.7B', c), c);
    expect(downloaded.steps.find((s) => s.id === 'download')?.lowMin).toBe(0);
    const moreRounds = rlPlan({ ...draft, rl: { ...draft.rl, rounds: 8 } }, c);
    expect(moreRounds.highMin).toBeGreaterThan(plan.highMin);
    const est = estimateDuration(draft, c);
    expect(est.lowMin).toBe(plan.lowMin);
    expect(estimateDuration({ ...draft, method: 'modelfile' }, c)).toMatchObject({ lowMin: 1, highMin: 5 });
    const lora = estimateDuration(createWizardDraft({ method: 'lora', datasetIds: ['d1'] }, c), c);
    expect(lora.highMin).toBeGreaterThan(lora.lowMin);
  });
});

// ───────────────────────────── jobs ─────────────────────────────

describe('job helpers', () => {
  it('parses download progress details', () => {
    expect(parseDownloadDetail('Downloading Qwen3-1.7B · 1.2 / 3.4 GB')).toEqual({
      label: 'Downloading Qwen3-1.7B',
      done: 1.2,
      total: 3.4,
      unit: 'GB',
      fraction: 1.2 / 3.4,
    });
    const mixed = parseDownloadDetail('Downloading x: 512 MB / 2 GB');
    expect(mixed?.fraction).toBeCloseTo(0.25, 5);
    expect(mixed?.done).toBeCloseTo(0.5, 5);
    expect(parseDownloadDetail('Training step 10 / 20')).toBeNull();
    expect(parseDownloadDetail(null)).toBeNull();
  });

  it('maps phases onto the pipeline', () => {
    const rl = pipelineFor('rl');
    expect(pipelineIndex(rl, 'judging')).toBe(rl.findIndex((s) => s.id === 'judge'));
    expect(pipelineIndex(rl, 'failed')).toBe(-1);
    expect(pipelineFor('modelfile').at(-1)?.id).toBe('done');
  });

  it('computes the best score and status labels', () => {
    expect(bestJobScore(job())).toBeNull();
    const rounds = [
      { index: 1, startedAt: 0, endedAt: 1, prompts: 1, samples: 1, keptExamples: 1, preferencePairs: 0, meanReward: 50, evalScore: 61, accepted: true, model: 'm-r1', notes: '' },
      { index: 2, startedAt: 1, endedAt: 2, prompts: 1, samples: 1, keptExamples: 1, preferencePairs: 0, meanReward: 60, evalScore: 70, accepted: false, model: 'm-r2', notes: '' },
    ];
    expect(bestJobScore(job({ rounds }))).toBe(61);
    expect(bestJobScore(job({ rounds, evals: [{ label: 'Final', model: 'm', score: 72, at: 3 }] }))).toBe(72);
    expect(bestJobScore(job({ evals: [{ label: 'Baseline', model: 'b', score: 40, at: 1 }, { label: 'Eval', model: 'm', score: 55, at: 2 }] }))).toBe(55);
    expect(jobStatusLabel({ status: 'running', phase: 'judging' })).toBe('Judging samples');
    expect(jobStatusLabel({ status: 'completed', phase: 'done' })).toBe('Completed');
  });
});

// ───────────────────────────── datasets & compare ─────────────────────────────

describe('dataset helpers', () => {
  it('validates chat and preference examples', () => {
    expect(validateExample({ messages: [{ role: 'user', content: 'q' }, { role: 'assistant', content: 'a' }] }, 'chat')).toBeNull();
    expect(validateExample({ messages: [{ role: 'user', content: 'q' }] }, 'chat')).toMatch(/assistant/);
    expect(validateExample({ prompt: 'p', chosen: 'c', rejected: '' }, 'preference')).toMatch(/rejected/);
    expect(validateExample([], 'chat')).toBe('not a JSON object');
  });

  it('checks JSONL (and JSON arrays) line by line', () => {
    const text = '\uFEFF{"prompt":"p","chosen":"c","rejected":"r"}\n\nnot json\n{"prompt":"p"}\r\n';
    const check = checkJsonl(text, 'preference');
    expect(check.total).toBe(3);
    expect(check.valid).toBe(1);
    expect(check.errors.map((e) => e.line)).toEqual([3, 4]);
    const arr = checkJsonl('[{"prompt":"a","chosen":"b","rejected":"c"}]', 'preference');
    expect(arr.valid).toBe(1);
    expect(arr.text).toBe('{"prompt":"a","chosen":"b","rejected":"c"}');
  });

  it('previews examples', () => {
    expect(
      examplePreview({
        messages: [
          { role: 'system', content: 's' },
          { role: 'user', content: 'q' },
          { role: 'assistant', content: 'a1' },
          { role: 'user', content: 'q2' },
          { role: 'assistant', content: 'a2' },
        ],
      }),
    ).toEqual({ prompt: 'q', response: 'a2', extra: 's', turns: 4 });
  });

  it('guesses column mappings', () => {
    const m = guessMapping(['instruction', 'input', 'output'], 'chat');
    expect(m).toEqual({ prompt: 'instruction', input: 'input', response: 'output' });
    expect(mappingComplete(m, 'chat')).toBe(true);
    expect(mappingComplete({ prompt: 'x' }, 'chat')).toBe(false);
    expect(guessMapping(['question_text', 'best_answer'], 'chat')).toMatchObject({ prompt: 'question_text', response: 'best_answer' });
  });

  it('parses compare prompts and aggregates scores', () => {
    expect(parsePromptList('a\n\n b \n')).toEqual(['a', 'b']);
    expect(parsePromptList('line 1\nline 2\n---\nsecond')).toEqual(['line 1\nline 2', 'second']);
    const results = [
      { outputs: [{ model: 'A', score: 80 }, { model: 'B', score: 60 }] },
      { outputs: [{ model: 'A', score: 70 }, { model: 'B', score: 70 }] },
      { outputs: [{ model: 'A', score: null }, { model: 'B', score: null }] },
    ];
    expect(compareAverages(results, ['A', 'B', 'C'])).toEqual({ A: 75, B: 65, C: null });
    expect(compareWins(results, ['A', 'B'])).toEqual({ A: 2, B: 1 });
  });

  it('cleans terminal output', () => {
    expect(cleanLogText('\u001b[32mok\u001b[0m\r\nnext')).toBe('ok\nnext');
    expect(cleanLogText('10%\r50%\r100%\ndone')).toBe('100%\ndone');
  });
});

describe('pickTeacherModel', () => {
  it('never picks a paid API-key model as the default teacher', () => {
    expect(pickTeacherModel([model('@anthropic/claude-x', 0, { isCloud: true })])).toBe('');
    expect(pickTeacherModel([model('@anthropic/claude-x', 0, { isCloud: true }), model('llama3.1:latest', 4.9)])).toBe('llama3.1:latest');
    expect(pickTeacherModel([model('@anthropic/claude-x', 0, { isCloud: true })], '@anthropic/claude-x')).toBe('@anthropic/claude-x');
  });
});
