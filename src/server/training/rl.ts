import fsp from 'node:fs/promises';
import path from 'node:path';
import type { ChatExample, HfDatasetHit, HfDatasetInfo, PreferenceExample, RLConfig, TrainingRound, TrainingSample } from '../../shared/protocol';
import {
  collectFolderFiles,
  examplePrompt,
  exampleResponse,
  fetchUrlText,
  generateQaPairs,
  generateSyntheticPrompts,
  isChatExample,
  loadTrainingExamples,
  teacherAnswer,
} from './datasets';
import { ensureBaseModel } from './download';
import { buildEvalItem, evaluateModel, mean, rewardSample, studentAnswer, type EvalItem } from './evaluate';
import { exportToOllama } from './export';
import { HF_SCHEMAS, extractPromptAndReference, type HfSchema } from './hf';
import { chatJson, forgetModelInfo } from './llm';
import { dpoLearningRate, prepareForGpuTraining, requireReadyEnv, resolveTrainingDevice, runDpo, runMerge, runSft, writeJsonl } from './lora';
import { withLatestTag } from './ollamaOps';
import type { JobContext, JobRunner } from './types';
import { NearDuplicateFilter, chunkText, isAbortError, isPlainObject, mapLimit, readJson, removePath, round1, seededShuffle, throwIfAborted, truncateText, writeJson } from './util';

/**
 * "Become the best at …" (SPEC-PHASE3.md §5.2 "rl.ts"): RL from AI feedback via expert iteration (rejection-sampling
 * fine-tuning) + DPO, orchestrated here: collect prompts → held-out eval with teacher references + rubrics →
 * baseline (base model and teacher) → rounds of sample → judge → select → train → export → evaluate → accept/reject.
 */

// ───────────────────────────── selection & decision logic (pure) ─────────────────────────────

export const RFT_MIN_REWARD = 70;
export const DPO_MIN_GAP = 25;
export const MIN_DPO_PAIRS = 4;
export const ACCEPT_MARGIN = 1;
export const STUDENT_TEMPERATURE = 0.9;
export const MAX_PARALLEL_REQUESTS = 4;
/** Smallest prompt pool worth training on (unless the configuration needs fewer prompts in total). */
export const MIN_POOL_PROMPTS = 20;

export interface PoolPrompt {
  prompt: string;
  /** answer from the source data (HF row, dataset example, generated Q&A) */
  reference: string | null;
  source: string;
}

export interface ScoredSample {
  text: string;
  reward: number;
}

export interface ScoredPrompt {
  prompt: string;
  reference: string | null;
  samples: ScoredSample[];
  /** teacher answer written for this round (distillation fallback) */
  teacherAnswer: string | null;
}

/** RFT acceptance threshold; each consecutive rejected round raises it by 10 (→ more teacher data), max 90. */
export function rftThreshold(rejectedStreak: number): number {
  return Math.min(90, RFT_MIN_REWARD + 10 * Math.max(0, rejectedStreak));
}

export function bestSample(samples: ScoredSample[]): ScoredSample | null {
  let best: ScoredSample | null = null;
  for (const s of samples) if (!best || s.reward > best.reward) best = s;
  return best;
}

export function worstSample(samples: ScoredSample[]): ScoredSample | null {
  let worst: ScoredSample | null = null;
  for (const s of samples) if (!worst || s.reward < worst.reward) worst = s;
  return worst;
}

/** RFT target: the best student sample when reward ≥ threshold, else the teacher's (or the data's) answer. */
export function selectRft(item: ScoredPrompt, threshold = RFT_MIN_REWARD): { text: string; source: 'student' | 'teacher' } | null {
  const best = bestSample(item.samples);
  if (best && best.reward >= threshold && best.text.trim()) return { text: best.text, source: 'student' };
  const fallback = item.teacherAnswer?.trim() || item.reference?.trim();
  return fallback ? { text: fallback, source: 'teacher' } : null;
}

/** DPO pair (best, worst) when their reward gap is ≥ minGap. */
export function selectDpoPair(item: ScoredPrompt, minGap = DPO_MIN_GAP): PreferenceExample | null {
  if (item.samples.length < 2) return null;
  const best = bestSample(item.samples);
  const worst = worstSample(item.samples);
  if (!best || !worst || best === worst) return null;
  if (best.reward - worst.reward < minGap || best.text.trim() === worst.text.trim()) return null;
  return { prompt: item.prompt, chosen: best.text, rejected: worst.text };
}

export interface RoundSets {
  rft: ChatExample[];
  dpo: PreferenceExample[];
  fromStudent: number;
  fromTeacher: number;
  samples: TrainingSample[];
}

export function buildRoundSets(items: ScoredPrompt[], opts: { algorithm: RLConfig['algorithm']; round: number; threshold: number }): RoundSets {
  const useRft = opts.algorithm !== 'dpo';
  const useDpo = opts.algorithm !== 'rft';
  const sets: RoundSets = { rft: [], dpo: [], fromStudent: 0, fromTeacher: 0, samples: [] };
  for (const item of items) {
    const rft = useRft ? selectRft(item, opts.threshold) : null;
    const pair = useDpo ? selectDpoPair(item) : null;
    if (rft) {
      sets.rft.push({ messages: [{ role: 'user', content: item.prompt }, { role: 'assistant', content: rft.text }] });
      if (rft.source === 'student') sets.fromStudent++;
      else sets.fromTeacher++;
    }
    if (pair) sets.dpo.push(pair);
    sets.samples.push({ prompt: item.prompt, samples: item.samples, chosen: rft?.text ?? pair?.chosen ?? null, round: opts.round });
  }
  return sets;
}

export function meanReward(items: ScoredPrompt[]): number | null {
  const avg = mean(items.flatMap((i) => i.samples.map((s) => s.reward)));
  return avg === null ? null : round1(avg);
}

/** A round is kept only when it beats the best score so far by more than the margin. */
export function acceptRound(score: number, best: number, margin = ACCEPT_MARGIN): boolean {
  return score > best + margin;
}

/** Learning rate halves every round (round 1 = base rate). */
export function roundLearningRate(base: number, round: number): number {
  return base * 0.5 ** Math.max(0, round - 1);
}

export function stopReason(s: { completedRounds: number; rounds: number; bestScore: number; targetScore: number; rejectedStreak: number }): string | null {
  if (s.bestScore >= s.targetScore) return `Reached the target score (${s.bestScore} ≥ ${s.targetScore}).`;
  if (s.rejectedStreak >= 2) return 'Two rounds in a row did not improve the model.';
  if (s.completedRounds >= s.rounds) return `Finished all ${s.rounds} round${s.rounds === 1 ? '' : 's'}.`;
  return null;
}

/** Output model name derived from an objective: "Become the best at SQL queries" → "sql-queries-expert". */
export function slugModelName(objective: string): string {
  const words = objective
    .toLowerCase()
    .replace(/^\s*(?:become|be|get)\s+(?:the\s+)?(?:very\s+)?(?:best|great|better|an?\s+expert)\s+(?:at|in|with)\s+/, '')
    .normalize('NFKD')
    .replace(/[̀-ͯ]/g, '')
    .replace(/[^a-z0-9]+/g, '-')
    .split('-')
    .filter(Boolean)
    .slice(0, 5)
    .join('-')
    .slice(0, 40)
    .replace(/-+$/, '');
  if (!words) return 'expert';
  return words.endsWith('expert') ? words : `${words}-expert`;
}

/** `count` prompt indices: unused ones first, then reuse from the start of the pool. */
export function takePrompts(poolSize: number, used: Set<number>, count: number): { indices: number[]; reused: boolean } {
  const indices: number[] = [];
  for (let i = 0; i < poolSize && indices.length < count; i++) {
    if (!used.has(i)) indices.push(i);
  }
  let reused = false;
  for (let i = 0; i < poolSize && indices.length < count; i++) {
    if (!indices.includes(i)) {
      indices.push(i);
      reused = true;
    }
  }
  for (const i of indices) used.add(i);
  return { indices, reused };
}

/** Held-out eval prompts (≤ 30 % of the pool) and the training pool, deterministic. */
export function splitEval<T>(pool: T[], evalSize: number, seed = 1234): { evalPrompts: T[]; train: T[] } {
  const shuffled = seededShuffle(pool, seed);
  const n = Math.max(1, Math.min(evalSize, Math.floor(pool.length * 0.3)));
  return { evalPrompts: shuffled.slice(0, n), train: shuffled.slice(n) };
}

export function roundModelName(name: string, round: number): string {
  return `${name}-r${round}`;
}

export function baseModelName(name: string): string {
  return `${name}-base`;
}

// ───────────────────────────── data collection ─────────────────────────────

interface Plan {
  skills: string[];
  keywords: string[];
}

async function planObjective(ctx: JobContext, rl: RLConfig): Promise<Plan> {
  const schema = {
    type: 'object',
    properties: { skills: { type: 'array', items: { type: 'string' } }, keywords: { type: 'array', items: { type: 'string' } } },
    required: ['skills', 'keywords'],
  };
  try {
    return await chatJson(
      ctx.ollama,
      rl.teacherModel,
      [
        {
          role: 'user',
          content: `Goal: become the best at ${rl.objective}.\nBreak this goal into 4–8 concrete sub-skills that a training curriculum should cover, and give 3–5 short English search keywords (1–3 words each) for finding relevant datasets on Hugging Face.\nReply as JSON: {"skills": ["…"], "keywords": ["…"]}.`,
        },
      ],
      schema,
      {
        signal: ctx.signal,
        temperature: 0.3,
        validate: (v) => {
          if (!isPlainObject(v) || !Array.isArray(v.skills) || !Array.isArray(v.keywords)) return null;
          const skills = v.skills.filter((s): s is string => typeof s === 'string' && !!s.trim()).map((s) => s.trim()).slice(0, 8);
          const keywords = v.keywords.filter((s): s is string => typeof s === 'string' && !!s.trim()).map((s) => s.trim().slice(0, 60)).slice(0, 5);
          return skills.length ? { skills, keywords } : null;
        },
      },
    );
  } catch (err) {
    if (isAbortError(err) || ctx.signal.aborted) throw err;
    ctx.log(`Planning the sub-skills failed (${(err as Error).message}); using the objective as the only skill.`);
    return { skills: [rl.objective], keywords: [rl.objective.split(/\s+/).slice(0, 3).join(' ')] };
  }
}

async function importHfPrompts(ctx: JobContext, rl: RLConfig, plan: Plan, quota: number, add: (p: PoolPrompt) => boolean): Promise<number> {
  const hits = new Map<string, HfDatasetHit>();
  for (const keyword of plan.keywords.slice(0, 4)) {
    try {
      for (const hit of await ctx.hf.searchDatasets(keyword, 6, ctx.signal)) if (!hit.gated && !hits.has(hit.id)) hits.set(hit.id, hit);
    } catch (err) {
      if (ctx.signal.aborted) throw err;
      ctx.log(`Hugging Face search for "${keyword}" failed: ${(err as Error).message}`);
    }
  }
  const candidates = [...hits.values()].sort((a, b) => b.downloads - a.downloads).slice(0, 8);
  const previews: { hit: HfDatasetHit; info: HfDatasetInfo; schema: HfSchema }[] = [];
  for (const hit of candidates) {
    throwIfAborted(ctx.signal);
    try {
      const info = await ctx.hf.datasetInfo(hit.id, ctx.signal);
      const schema = HF_SCHEMAS.find((s) => s === info.detectedSchema);
      if (schema && info.splits.length) previews.push({ hit, info, schema });
    } catch (err) {
      if (ctx.signal.aborted) throw err;
    }
  }
  if (previews.length === 0) {
    ctx.log('No Hugging Face datasets with a usable format were found.');
    return 0;
  }
  const listing = previews
    .map(
      (p, i) =>
        `${i + 1}. ${p.hit.id} (${p.hit.downloads} downloads) — ${truncateText(p.hit.description || 'no description', 200)}\n   columns: ${p.info.columns.slice(0, 10).join(', ')}\n   first row: ${truncateText(JSON.stringify(p.info.preview[0] ?? {}), 400)}`,
    )
    .join('\n');
  let chosen: string[] = [];
  try {
    chosen = await chatJson(
      ctx.ollama,
      rl.teacherModel,
      [
        {
          role: 'user',
          content: `Goal: become the best at ${rl.objective}.\nWhich of these Hugging Face datasets contain prompts (tasks, questions or instructions) that are directly useful practice for this goal? Pick at most 3, or none if none fit.\n\n${listing}\n\nReply as JSON: {"datasets": ["owner/name"]}.`,
        },
      ],
      { type: 'object', properties: { datasets: { type: 'array', items: { type: 'string' } } }, required: ['datasets'] },
      {
        signal: ctx.signal,
        temperature: 0,
        validate: (v) =>
          isPlainObject(v) && Array.isArray(v.datasets)
            ? v.datasets.filter((d): d is string => typeof d === 'string' && previews.some((p) => p.hit.id === d)).slice(0, 3)
            : null,
      },
    );
  } catch (err) {
    if (isAbortError(err) || ctx.signal.aborted) throw err;
    ctx.log(`The teacher could not pick datasets: ${(err as Error).message}`);
  }
  if (chosen.length === 0) {
    ctx.log('The teacher found no relevant Hugging Face dataset.');
    return 0;
  }
  let added = 0;
  const perDataset = Math.ceil(quota / chosen.length);
  for (const id of chosen) {
    const p = previews.find((x) => x.hit.id === id)!;
    const split = p.info.splits.find((s) => s.split === 'train') ?? p.info.splits[0];
    let offset = 0;
    let got = 0;
    let scanned = 0;
    try {
      while (got < perDataset && scanned < Math.min(5000, perDataset * 4)) {
        throwIfAborted(ctx.signal);
        const page = await ctx.hf.rows(id, split.config, split.split, offset, 100, ctx.signal);
        if (page.rows.length === 0) break;
        for (const row of page.rows) {
          const pr = extractPromptAndReference(row, p.schema);
          if (pr && add({ prompt: pr.prompt, reference: pr.reference, source: `hf:${id}` })) got++;
          if (got >= perDataset) break;
        }
        scanned += page.rows.length;
        offset += page.rows.length;
        ctx.setProgress(null, `Importing prompts from ${id} (${got})`);
        if (page.rows.length < 100) break;
      }
    } catch (err) {
      if (ctx.signal.aborted) throw err;
      ctx.log(`Reading ${id} failed: ${(err as Error).message}`);
    }
    ctx.log(`Imported ${got} prompts from ${id}.`);
    added += got;
  }
  return added;
}

async function qaPrompts(ctx: JobContext, rl: RLConfig, chunks: { label: string; text: string }[], add: (p: PoolPrompt) => boolean, source: string): Promise<number> {
  let added = 0;
  await mapLimit(
    chunks.slice(0, 30),
    2,
    async (chunk) => {
      try {
        const pairs = await generateQaPairs(ctx.ollama, rl.teacherModel, `${chunk.label}\n\n${chunk.text}`, 3, 'chat', { signal: ctx.signal });
        for (const ex of pairs) {
          if (isChatExample(ex) && add({ prompt: examplePrompt(ex), reference: exampleResponse(ex), source })) added++;
        }
      } catch (err) {
        if (isAbortError(err) || ctx.signal.aborted) throw err;
      }
    },
    ctx.signal,
  );
  return added;
}

/** Collects the deduplicated prompt pool (datasets, Hugging Face, URLs, folder, synthetic). Cached in rl/pool.json. */
export async function collectPromptPool(ctx: JobContext, rl: RLConfig, rlDir: string): Promise<PoolPrompt[]> {
  const cacheFile = path.join(rlDir, 'pool.json');
  const needed = rl.promptsPerRound * rl.rounds + rl.evalSize;
  // The pool never grows past `needed`, so small configurations need fewer than the usual 20 prompts.
  const minimum = Math.min(MIN_POOL_PROMPTS, needed);
  const cached = await readJson<{ prompts?: PoolPrompt[] }>(cacheFile);
  if (cached && Array.isArray(cached.prompts) && cached.prompts.length >= minimum) {
    ctx.log(`Reusing the ${cached.prompts.length} prompts collected earlier.`);
    return cached.prompts;
  }
  ctx.setPhase('collecting_data', `Planning the sub-skills of "${truncateText(rl.objective, 80)}"`, 0);
  const plan = await planObjective(ctx, rl);
  ctx.log(`Sub-skills: ${plan.skills.join('; ')}\nSearch keywords: ${plan.keywords.join(', ')}`);
  const filter = new NearDuplicateFilter(0.8);
  const pool: PoolPrompt[] = [];
  const add = (p: PoolPrompt): boolean => {
    const prompt = p.prompt.trim();
    if (prompt.length < 8 || prompt.length > 8000 || pool.length >= needed) return false;
    if (!filter.add(prompt)) return false;
    pool.push({ prompt, reference: p.reference?.trim() || null, source: p.source });
    return true;
  };

  if (ctx.job.config.datasetIds.length > 0) {
    const { chat, preference } = await loadTrainingExamples(ctx.datasets, ctx.job.config.datasetIds);
    let n = 0;
    for (const ex of [...chat, ...preference]) if (add({ prompt: examplePrompt(ex), reference: exampleResponse(ex), source: 'dataset' })) n++;
    ctx.log(`${n} prompts from your datasets.`);
  }
  if (rl.sources.huggingface && pool.length < needed) {
    ctx.setPhase('collecting_data', 'Searching Hugging Face datasets', 0.15);
    await importHfPrompts(ctx, rl, plan, Math.min(rl.promptsPerRound * rl.rounds, needed - pool.length), add);
  }
  if (rl.sources.urls.length > 0 && pool.length < needed) {
    ctx.setPhase('collecting_data', `Reading ${rl.sources.urls.length} URLs`, 0.35);
    const chunks: { label: string; text: string }[] = [];
    for (const url of rl.sources.urls) {
      try {
        const page = await fetchUrlText(ctx.fetch, url, ctx.signal);
        for (const text of chunkText(page.text)) chunks.push({ label: `Source: ${url}`, text });
      } catch (err) {
        if (ctx.signal.aborted) throw err;
        ctx.log(`Could not read ${url}: ${(err as Error).message}`);
      }
    }
    ctx.log(`${await qaPrompts(ctx, rl, chunks, add, 'url')} prompts from URLs.`);
  }
  if (rl.sources.folder && pool.length < needed) {
    ctx.setPhase('collecting_data', `Reading ${rl.sources.folder}`, 0.5);
    try {
      const files = await collectFolderFiles(rl.sources.folder, '');
      const chunks = files.flatMap((f) => chunkText(f.text).map((text) => ({ label: `File: ${f.rel}`, text })));
      ctx.log(`${await qaPrompts(ctx, rl, chunks, add, 'folder')} prompts from the folder.`);
    } catch (err) {
      if (isAbortError(err) || ctx.signal.aborted) throw err;
      ctx.log(`Could not read the folder: ${(err as Error).message}`);
    }
  }
  if (rl.sources.synthetic && pool.length < needed) {
    const want = needed - pool.length;
    ctx.setPhase('collecting_data', `Writing ${want} practice prompts with ${rl.teacherModel}`, 0.6);
    const prompts = await generateSyntheticPrompts(ctx.ollama, rl.teacherModel, rl.objective, want, {
      signal: ctx.signal,
      skills: plan.skills,
      existing: pool.map((p) => p.prompt),
      onProgress: (n) => ctx.setProgress(0.6 + 0.4 * Math.min(1, n / want), `Wrote ${n} / ${want} practice prompts`),
    });
    let n = 0;
    for (const prompt of prompts) if (add({ prompt, reference: null, source: 'synthetic' })) n++;
    ctx.log(`${n} synthetic prompts.`);
  }
  if (pool.length < minimum) {
    throw new Error(`Only ${pool.length} prompts could be collected for "${rl.objective}". Enable synthetic data, add URLs or a dataset.`);
  }
  await writeJson(cacheFile, { prompts: pool, skills: plan.skills });
  ctx.log(`Prompt pool: ${pool.length} prompts.`);
  return pool;
}

// ───────────────────────────── runner ─────────────────────────────

async function buildEvalSet(ctx: JobContext, rl: RLConfig, prompts: PoolPrompt[], rlDir: string): Promise<EvalItem[]> {
  const file = path.join(rlDir, 'eval.json');
  const cached = await readJson<EvalItem[]>(file);
  if (Array.isArray(cached) && cached.length > 0) return cached;
  ctx.setPhase('building_eval', `Writing reference answers and rubrics for ${prompts.length} held-out prompts`, 0);
  let done = 0;
  const items = await mapLimit(
    prompts,
    2,
    async (p) => {
      const item = await buildEvalItem(ctx.ollama, rl.teacherModel, p.prompt, { objective: rl.objective, reference: p.reference, signal: ctx.signal });
      done++;
      ctx.setProgress(done / prompts.length, `Reference answers ${done} / ${prompts.length}`);
      return item;
    },
    ctx.signal,
  );
  const usable = items.filter((i) => i.reference);
  await writeJson(file, usable);
  return usable;
}

export const runRlJob: JobRunner = async (ctx) => {
  const { config } = ctx.job;
  const rl = config.rl;
  if (!rl) throw new Error('The "Become the best" settings are missing.');
  ctx.setPhase('preparing', 'Checking the training environment', null);
  await requireReadyEnv(ctx);
  for (const model of new Set([rl.teacherModel, rl.judgeModel])) {
    if (!(await ctx.ollama.getModel(model).catch(() => null))) throw new Error(`The model "${model}" is not installed in Ollama.`);
  }
  const baseDir = await ensureBaseModel(ctx, config.baseModel);
  const rlDir = path.join(ctx.dir, 'rl');
  const samplesDir = path.join(ctx.dir, 'samples');
  await fsp.mkdir(rlDir, { recursive: true });
  await fsp.mkdir(samplesDir, { recursive: true });

  // 0–1: data and the held-out evaluation set
  const pool = await collectPromptPool(ctx, rl, rlDir);
  const { evalPrompts, train } = splitEval(pool, rl.evalSize);
  const evalItems = await buildEvalSet(ctx, rl, evalPrompts, rlDir);
  if (evalItems.length === 0) throw new Error('The teacher could not write reference answers for the evaluation set.');
  ctx.log(`Evaluation set: ${evalItems.length} prompts · training pool: ${train.length} prompts.`);

  // 2: baseline (untouched base in Ollama) and the teacher's reference ceiling
  const baseName = baseModelName(config.name);
  ctx.setPhase('baseline_eval', `Importing the untouched base model as ${baseName}`, null);
  const mergedBase = path.join(ctx.dir, 'merged-base');
  await runMerge(ctx, { base: baseDir, adapter: null, output: mergedBase });
  await exportToOllama(ctx, { mergedDir: mergedBase, name: baseName, system: config.systemPrompt, quantize: config.quantize });
  await removePath(mergedBase);
  const evaluate = async (model: string, label: string) => {
    ctx.setPhase(ctx.job.phase, `Scoring ${model}`, 0);
    const res = await evaluateModel({
      ollama: ctx.ollama,
      model,
      judgeModel: rl.judgeModel,
      items: evalItems,
      objective: rl.objective,
      system: model === rl.teacherModel ? undefined : config.systemPrompt,
      signal: ctx.signal,
      onProgress: (done, total) => ctx.setProgress(done / total, `Scoring ${model} · ${done} / ${total}`),
    });
    ctx.job.evals.push({ label, model, score: res.score, at: Date.now() });
    ctx.changed();
    ctx.log(`${label}: ${model} scored ${res.score}${res.failed ? ` (${res.failed} answers not graded)` : ''}.`);
    return res.score;
  };
  const baseline = await evaluate(baseName, 'baseline');
  let teacherScore: number | null = null;
  try {
    teacherScore = await evaluate(rl.teacherModel, 'teacher');
  } catch (err) {
    if (isAbortError(err) || ctx.signal.aborted) throw err;
    ctx.log(`The teacher reference score is unavailable: ${(err as Error).message}`);
  }

  // 3: rounds
  let best = baseline;
  let bestModel = baseName;
  let bestWeights = baseDir;
  let rejectedStreak = 0;
  const rejectedModels: string[] = [];
  const used = new Set<number>();
  const device = resolveTrainingDevice(ctx);
  let reason = stopReason({ completedRounds: 0, rounds: rl.rounds, bestScore: best, targetScore: rl.targetScore, rejectedStreak });

  for (let k = 1; !reason; k++) {
    const round: TrainingRound = {
      index: k,
      startedAt: Date.now(),
      endedAt: null,
      prompts: 0,
      samples: 0,
      keptExamples: 0,
      preferencePairs: 0,
      meanReward: null,
      evalScore: null,
      accepted: null,
      model: null,
      notes: '',
    };
    ctx.job.rounds.push(round);
    const { indices, reused } = takePrompts(train.length, used, rl.promptsPerRound);
    const prompts = indices.map((i) => train[i]);
    round.prompts = prompts.length;
    ctx.changed();

    // generating
    const tasks = prompts.flatMap((_, pi) => Array.from({ length: rl.samplesPerPrompt }, (_unused, si) => ({ pi, si })));
    const texts: string[][] = prompts.map(() => []);
    let done = 0;
    ctx.setPhase('generating', `Round ${k}: ${bestModel} answers ${prompts.length} prompts × ${rl.samplesPerPrompt}`, 0);
    await mapLimit(
      tasks,
      MAX_PARALLEL_REQUESTS,
      async (t) => {
        try {
          texts[t.pi][t.si] = await studentAnswer(ctx.ollama, bestModel, prompts[t.pi].prompt, {
            system: config.systemPrompt,
            temperature: STUDENT_TEMPERATURE,
            numPredict: 1024,
            signal: ctx.signal,
          });
        } catch (err) {
          if (isAbortError(err) || ctx.signal.aborted) throw err;
          texts[t.pi][t.si] = '';
        }
        done++;
        ctx.setProgress(done / tasks.length, `Round ${k}: ${done} / ${tasks.length} samples`);
      },
      ctx.signal,
    );

    // judging
    const scored: ScoredPrompt[] = prompts.map((p) => ({ prompt: p.prompt, reference: p.reference, samples: [], teacherAnswer: null }));
    const judgeTasks = tasks.filter((t) => texts[t.pi][t.si]?.trim());
    let judged = 0;
    let judgeFailures = 0;
    ctx.setPhase('judging', `Round ${k}: ${rl.judgeModel} scores ${judgeTasks.length} samples`, 0);
    await mapLimit(
      judgeTasks,
      MAX_PARALLEL_REQUESTS,
      async (t) => {
        const p = prompts[t.pi];
        try {
          const reward = await rewardSample(ctx.ollama, rl.judgeModel, {
            objective: rl.objective,
            item: { prompt: p.prompt, reference: p.reference, rubric: null },
            answer: texts[t.pi][t.si],
          }, { signal: ctx.signal });
          scored[t.pi].samples.push({ text: texts[t.pi][t.si], reward });
        } catch (err) {
          if (isAbortError(err) || ctx.signal.aborted) throw err;
          judgeFailures++;
        }
        judged++;
        ctx.setProgress(judged / Math.max(1, judgeTasks.length), `Round ${k}: scored ${judged} / ${judgeTasks.length}`);
      },
      ctx.signal,
    );
    const threshold = rftThreshold(rejectedStreak);
    const needTeacher = scored.filter((s) => !s.reference && (bestSample(s.samples)?.reward ?? -1) < threshold);
    if (needTeacher.length > 0 && rl.algorithm !== 'dpo') {
      let written = 0;
      ctx.setPhase('generating', `Round ${k}: ${rl.teacherModel} writes ${needTeacher.length} reference answers`, 0);
      await mapLimit(
        needTeacher,
        2,
        async (s) => {
          try {
            s.teacherAnswer = await teacherAnswer(ctx.ollama, rl.teacherModel, s.prompt, { signal: ctx.signal, system: config.systemPrompt });
          } catch (err) {
            if (isAbortError(err) || ctx.signal.aborted) throw err;
          }
          written++;
          ctx.setProgress(written / needTeacher.length, `Round ${k}: teacher answers ${written} / ${needTeacher.length}`);
        },
        ctx.signal,
      );
    }
    const sets = buildRoundSets(scored, { algorithm: rl.algorithm, round: k, threshold });
    round.samples = scored.reduce((n, s) => n + s.samples.length, 0);
    round.keptExamples = sets.rft.length;
    round.preferencePairs = sets.dpo.length;
    round.meanReward = meanReward(scored);
    round.notes = [
      `${sets.fromStudent} student / ${sets.fromTeacher} teacher answers kept (threshold ${threshold})`,
      reused ? 'prompts reused' : '',
      judgeFailures ? `${judgeFailures} samples could not be scored` : '',
    ]
      .filter(Boolean)
      .join(' · ');
    await writeJson(path.join(samplesDir, `round-${k}.json`), sets.samples);
    ctx.changed();

    const trainDpo = sets.dpo.length >= MIN_DPO_PAIRS;
    if (sets.rft.length === 0 && !trainDpo) {
      round.accepted = false;
      round.notes += ' · nothing to train on';
      round.endedAt = Date.now();
      rejectedStreak++;
      ctx.changed();
      reason = stopReason({ completedRounds: k, rounds: rl.rounds, bestScore: best, targetScore: rl.targetScore, rejectedStreak });
      continue;
    }

    // training
    const lr = roundLearningRate(config.hyper.learningRate, k);
    const roundDir = path.join(ctx.dir, `round-${k}`);
    await removePath(roundDir);
    await fsp.mkdir(roundDir, { recursive: true });
    await prepareForGpuTraining(ctx, device);
    let current = bestWeights;
    if (sets.rft.length > 0) {
      const data = path.join(roundDir, 'rft.jsonl');
      await writeJsonl(data, sets.rft);
      ctx.setPhase('training', `Round ${k}: fine-tuning on ${sets.rft.length} selected answers (lr ${lr.toExponential(1)})`, 0);
      await runSft(ctx, {
        model: current,
        data,
        output: path.join(roundDir, 'adapter-sft'),
        device,
        hyper: config.hyper,
        learningRate: lr,
        system: config.systemPrompt,
        progress: { base: 0, span: trainDpo ? 0.6 : 1, label: `Round ${k} SFT` },
      });
      const merged = path.join(roundDir, trainDpo ? 'merged-sft' : 'merged');
      ctx.setPhase('exporting', `Round ${k}: merging the adapter`, null);
      await runMerge(ctx, { base: current, adapter: path.join(roundDir, 'adapter-sft'), output: merged });
      current = merged;
    }
    if (trainDpo) {
      const data = path.join(roundDir, 'dpo.jsonl');
      await writeJsonl(data, sets.dpo);
      await prepareForGpuTraining(ctx, device);
      ctx.setPhase('training', `Round ${k}: DPO on ${sets.dpo.length} preference pairs`, 0.6);
      await runDpo(ctx, {
        model: current,
        data,
        output: path.join(roundDir, 'adapter-dpo'),
        device,
        hyper: config.hyper,
        learningRate: dpoLearningRate(lr),
        system: config.systemPrompt,
        progress: { base: sets.rft.length > 0 ? 0.6 : 0, span: sets.rft.length > 0 ? 0.4 : 1, label: `Round ${k} DPO` },
      });
      const merged = path.join(roundDir, 'merged');
      ctx.setPhase('exporting', `Round ${k}: merging the DPO adapter`, null);
      await runMerge(ctx, { base: current, adapter: path.join(roundDir, 'adapter-dpo'), output: merged });
      if (current !== bestWeights) await removePath(current);
      current = merged;
    }

    // export + evaluate
    const model = roundModelName(config.name, k);
    await exportToOllama(ctx, { mergedDir: current, name: model, system: config.systemPrompt, quantize: config.quantize });
    round.model = model;
    ctx.changed();
    ctx.setPhase('evaluating', `Round ${k}: scoring ${model}`, 0);
    const score = await evaluate(model, `round ${k}`);
    round.evalScore = score;
    if (acceptRound(score, best)) {
      round.accepted = true;
      round.notes += ` · accepted (+${round1(score - best)})`;
      if (bestWeights !== baseDir) await removePath(bestWeights);
      best = score;
      bestModel = model;
      bestWeights = current;
      rejectedStreak = 0;
    } else {
      round.accepted = false;
      round.notes += ` · rejected (${score} vs best ${best})`;
      rejectedModels.push(model);
      await removePath(current);
      rejectedStreak++;
    }
    round.endedAt = Date.now();
    ctx.changed();
    await ctx.saveNow();
    reason = stopReason({ completedRounds: k, rounds: rl.rounds, bestScore: best, targetScore: rl.targetScore, rejectedStreak });
  }

  // 4: publish the best model
  ctx.log(reason);
  ctx.setPhase('importing', `Publishing ${bestModel} as ${config.name}`, null);
  await ctx.ops.copy(bestModel, withLatestTag(config.name), ctx.signal);
  forgetModelInfo(ctx.ollama, config.name);
  forgetModelInfo(ctx.ollama, withLatestTag(config.name));
  for (const model of rejectedModels) {
    try {
      await ctx.ops.remove(model, ctx.signal);
      ctx.log(`Removed the rejected round model ${model}.`);
    } catch (err) {
      if (ctx.signal.aborted) throw err;
      ctx.log(`Could not remove ${model}: ${(err as Error).message}`);
    }
  }
  ctx.job.outputModel = config.name;
  ctx.job.evals.push({ label: 'final', model: config.name, score: best, at: Date.now() });
  ctx.changed();
  ctx.setPhase(
    'done',
    `${config.name}: ${best} (baseline ${baseline}${teacherScore !== null ? `, teacher ${teacherScore}` : ''}) — ${reason ?? 'done'}`,
    1,
  );
};
