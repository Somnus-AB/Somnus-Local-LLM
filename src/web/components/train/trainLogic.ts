import type { ModelInfo } from '../../../shared/protocol';
import { PROVIDER_MODEL_PREFIX } from '../../../shared/providers';
import type {
  BaseModelCatalog,
  BaseModelOption,
  ChatExample,
  DatasetInfo,
  DatasetKind,
  DatasetSource,
  HfModelHit,
  PreferenceExample,
  RLConfig,
  TrainingEnvStatus,
  TrainingHyper,
  TrainingJob,
  TrainingJobConfig,
  TrainingMethod,
  TrainingPhase,
} from '../../../shared/training';

/**
 * Pure helpers for the Train section (SPEC-PHASE3.md §5.3): wizard defaults/validation, honest estimates,
 * dataset/JSONL checks, Hugging Face helpers and job pipeline mapping. No React, no I/O — unit tested.
 */

// ───────────────────────────── numbers & formatting ─────────────────────────────

/** Progress values may arrive as a fraction (0..1) or a percentage (0..100). Returns a clamped fraction or null. */
export function normalizeProgress(p: number | null | undefined): number | null {
  if (p === null || p === undefined || !Number.isFinite(p)) return null;
  const fraction = p > 1 ? p / 100 : p;
  return Math.min(1, Math.max(0, fraction));
}

export function formatPercent(fraction: number | null): string {
  if (fraction === null) return '—';
  return `${Math.round(fraction * 100)}%`;
}

/** 0–100 scores: "87.5", "90", "—" */
export function formatScore(n: number | null | undefined, digits = 1): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return '—';
  const fixed = n.toFixed(digits);
  return fixed.includes('.') ? fixed.replace(/\.?0+$/, '') : fixed;
}

/** 0.0002 → "2e-4", 0.00015 → "1.5e-4", 0.05 → "0.05" */
export function formatLearningRate(lr: number | null | undefined): string {
  if (lr === null || lr === undefined || !Number.isFinite(lr)) return '—';
  if (lr === 0) return '0';
  if (Math.abs(lr) >= 0.01) return String(Number(lr.toPrecision(3)));
  const [mantissa, exponent] = lr.toExponential().split('e');
  return `${Number(Number(mantissa).toFixed(2))}e${Number(exponent)}`;
}

/** Accepts "2e-4", "0.0002", " 16 " → number; anything else → null */
export function parseNumberInput(text: string): number | null {
  const t = text.trim();
  if (!t || !/^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(t)) return null;
  const n = Number(t);
  return Number.isFinite(n) ? n : null;
}

/** "≈ 5–15 min", "≈ 1.5–4 h" */
export function formatMinutesRange(lowMin: number, highMin: number): string {
  const lo = Math.max(1, lowMin);
  const hi = Math.max(lo, highMin);
  if (hi < 90) return `≈ ${Math.round(lo)}–${Math.max(Math.round(lo) + 1, Math.round(hi))} min`;
  const h = (m: number) => {
    const v = m / 60;
    return v < 10 ? String(Math.round(v * 2) / 2) : String(Math.round(v));
  };
  const loH = h(lo);
  const hiH = h(hi);
  return loH === hiH ? `≈ ${hiH} h` : `≈ ${loH}–${hiH} h`;
}

/** Elapsed/total duration of a job in ms (null while queued and never started). */
export function jobDurationMs(job: Pick<TrainingJob, 'createdAt' | 'updatedAt' | 'status'>, now: number): number {
  const end = job.status === 'running' || job.status === 'queued' ? now : job.updatedAt;
  return Math.max(0, end - job.createdAt);
}

// ───────────────────────────── model names ─────────────────────────────

export const MODEL_NAME_MAX = 64;

/** Ollama-safe model name: lowercase letters, digits, "-", "_", "." */
export function sanitizeModelName(input: string): string {
  return input
    .toLowerCase()
    .normalize('NFKD')
    .replace(/[̀-ͯ]/g, '')
    .replace(/[^a-z0-9._-]+/g, '-')
    .replace(/-{2,}/g, '-')
    .replace(/^[-._]+/, '')
    .slice(0, MODEL_NAME_MAX)
    .replace(/[-._]+$/, '');
}

export function validateModelName(name: string): string | null {
  if (!name.trim()) return 'Give the model a name.';
  if (name.length > MODEL_NAME_MAX) return `Keep the name under ${MODEL_NAME_MAX} characters.`;
  if (!/^[a-z0-9][a-z0-9._-]*$/.test(name)) {
    return 'Use lowercase letters, digits, "-", "_" or "." — no spaces (e.g. sql-expert).';
  }
  return null;
}

const NAME_STOP_WORDS = new Set([
  'a', 'an', 'the', 'at', 'of', 'and', 'or', 'to', 'in', 'for', 'on', 'with', 'my', 'our', 'your', 'be', 'best',
  'become', 'being', 'very', 'really', 'good', 'great', 'about', 'how', 'into', 'from', 'that', 'this',
]);

/** "Become the best at writing SQL queries" → "writing-sql-queries-expert" */
export function suggestModelName(objective: string): string {
  const text = objective.replace(/^\s*become\s+the\s+best\s+at\s+/i, '');
  const words = text
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter((w) => w && !NAME_STOP_WORDS.has(w))
    .slice(0, 3);
  const base = sanitizeModelName(words.join('-'));
  return base ? sanitizeModelName(`${base}-expert`) : 'my-model';
}

/** "SQL queries" → "Become the best at SQL queries" (idempotent) */
export function objectiveFromTopic(topic: string): string {
  const t = topic.trim().replace(/[.\s]+$/, '');
  if (!t) return '';
  return /^become\s+the\s+best\s+at\b/i.test(t) ? t : `Become the best at ${t}`;
}

/** True when an Ollama model with that name (or name:latest) is installed. */
export function modelNameTaken(name: string, models: ModelInfo[]): boolean {
  if (!name) return false;
  const full = name.includes(':') ? name : `${name}:latest`;
  return models.some((m) => m.name === name || m.name === full);
}

// ───────────────────────────── base models & hardware fit ─────────────────────────────

/** "Qwen2.5-1.5B-Instruct" → 1.5, "SmolLM2-360M" → 0.36, "7B" → 7, "Phi-3.5-mini" → null */
export function parseParamsB(text: string | null | undefined): number | null {
  if (!text) return null;
  const re = /(?:^|[^a-z0-9.])(\d+(?:\.\d+)?)\s*([bm])(?![a-z0-9])/gi;
  let match: RegExpExecArray | null;
  while ((match = re.exec(text))) {
    const value = Number(match[1]);
    if (!Number.isFinite(value) || value <= 0) continue;
    return match[2].toLowerCase() === 'm' ? Math.round((value / 1000) * 1000) / 1000 : value;
  }
  return null;
}

/**
 * VRAM estimate for bf16 LoRA (seq 2048, batch 1, gradient checkpointing) — the same estimate the server uses for
 * the base-model catalog (SPEC-PHASE3.md §9.2): weights 2 GB/B + ~0.8 GB/B for adapters, optimizer state and
 * activations + ~2 GB CUDA/ROCm context.
 */
export function estimateLoraVramGb(paramsB: number): number {
  return Math.round((paramsB * 2 + paramsB * 0.8 + 2) * 10) / 10;
}

export type FitLevel = 'fits' | 'tight' | 'too-big' | 'unknown';

/** Share of the VRAM a recommended base may use (headroom for longer sequences / larger batches). */
export const VRAM_HEADROOM = 0.8;

function fitFromNeed(need: number, vramGb: number | null): { level: FitLevel; label: string } {
  const vram = vramGb && vramGb > 0 ? Math.round(vramGb) : 20;
  if (need > vram) return { level: 'too-big', label: `~${need} GB · may not fit in ${vram} GB` };
  if (need > vram * VRAM_HEADROOM) return { level: 'tight', label: `~${need} GB · tight` };
  return { level: 'fits', label: `~${need} GB · fits` };
}

/** LoRA fit of a model of `paramsB` billion parameters on `vramGb` (20 GB assumed when unknown). */
export function vramFit(paramsB: number | null, vramGb: number | null): { level: FitLevel; label: string } {
  if (paramsB === null) return { level: 'unknown', label: 'size unknown' };
  return fitFromNeed(estimateLoraVramGb(paramsB), vramGb);
}

/** Fit badge for a catalog option: the server's `fitsGpu` wins; "tight" when it uses more than 80 % of the VRAM. */
export function optionFit(
  option: Pick<BaseModelOption, 'loraVramGb' | 'fitsGpu'>,
  vramGb: number | null,
): { level: FitLevel; label: string } {
  const need = Math.round(option.loraVramGb * 10) / 10;
  if (option.fitsGpu === false) {
    return { level: 'too-big', label: `~${need} GB · too big${vramGb ? ` for ${Math.round(vramGb)} GB` : ''}` };
  }
  if (option.fitsGpu === null && !vramGb) return { level: 'unknown', label: `~${need} GB · GPU unknown` };
  const fit = fitFromNeed(need, vramGb);
  if (option.fitsGpu === true && fit.level === 'too-big') return { level: 'tight', label: `~${need} GB · tight` };
  return fit;
}

export interface SuggestedBaseModel {
  id: string;
  label: string;
  paramsB: number;
  gated: boolean;
  note: string;
}

/**
 * Offline fallback of the curated base models (SPEC-PHASE3.md §9.2) — used only while the server catalog
 * (`GET /api/training/base-models`) is unavailable. Ordered small → large, ungated first within a size.
 */
export const SUGGESTED_HF_MODELS: SuggestedBaseModel[] = [
  { id: 'Qwen/Qwen2.5-0.5B-Instruct', label: 'Qwen2.5 0.5B', paramsB: 0.5, gated: false, note: 'Tiny — fastest experiments, works on CPU too' },
  { id: 'Qwen/Qwen3-0.6B', label: 'Qwen3 0.6B', paramsB: 0.6, gated: false, note: 'Tiny Qwen3 with thinking support' },
  { id: 'Qwen/Qwen2.5-1.5B-Instruct', label: 'Qwen2.5 1.5B', paramsB: 1.5, gated: false, note: 'Reliable first choice for LoRA' },
  { id: 'Qwen/Qwen2.5-Coder-1.5B-Instruct', label: 'Qwen2.5 Coder 1.5B', paramsB: 1.5, gated: false, note: 'Code-focused' },
  { id: 'Qwen/Qwen3-1.7B', label: 'Qwen3 1.7B', paramsB: 1.7, gated: false, note: 'Best balance of speed and quality for RL rounds' },
  { id: 'HuggingFaceTB/SmolLM2-1.7B-Instruct', label: 'SmolLM2 1.7B', paramsB: 1.7, gated: false, note: 'Llama architecture — direct Ollama import' },
  { id: 'meta-llama/Llama-3.2-1B-Instruct', label: 'Llama 3.2 1B', paramsB: 1.2, gated: true, note: 'Gated — needs a Hugging Face token' },
  { id: 'google/gemma-3-1b-it', label: 'Gemma 3 1B', paramsB: 1, gated: true, note: 'Gated — needs a Hugging Face token' },
  { id: 'Qwen/Qwen2.5-3B-Instruct', label: 'Qwen2.5 3B', paramsB: 3.1, gated: false, note: 'Stronger base, still quick on 20 GB' },
  { id: 'HuggingFaceTB/SmolLM3-3B', label: 'SmolLM3 3B', paramsB: 3.1, gated: false, note: 'Strong 3B with long context' },
  { id: 'meta-llama/Llama-3.2-3B-Instruct', label: 'Llama 3.2 3B', paramsB: 3.2, gated: true, note: 'Gated — needs a Hugging Face token' },
  { id: 'microsoft/Phi-4-mini-instruct', label: 'Phi-4 mini', paramsB: 3.8, gated: false, note: 'Good at reasoning and math' },
  { id: 'Qwen/Qwen3-4B', label: 'Qwen3 4B', paramsB: 4, gated: false, note: 'Largest that trains comfortably on 20 GB' },
  { id: 'google/gemma-3-4b-it', label: 'Gemma 3 4B', paramsB: 4.3, gated: true, note: 'Gated — needs a Hugging Face token' },
];

/** `TrainingJobConfig.baseModel` value that lets the server pick `BaseModelCatalog.recommendedId` when the job starts. */
export const AUTO_BASE = 'auto';

export function isAutoBase(baseModel: string): boolean {
  return baseModel.trim().toLowerCase() === AUTO_BASE;
}

/** Catalog option for a repo id (case-insensitive); null when unknown. */
export function findBaseOption(catalog: BaseModelCatalog | null, id: string): BaseModelOption | null {
  if (!catalog || !id) return null;
  const lower = id.trim().toLowerCase();
  return catalog.options.find((o) => o.id.toLowerCase() === lower) ?? null;
}

/** What `auto` resolves to: the catalog's recommendation, else the fallback's largest ungated model that fits. */
export function resolveAutoBase(catalog: BaseModelCatalog | null, vramGb: number | null): { id: string; label: string; paramsB: number } {
  const rec = catalog?.recommendedId ? findBaseOption(catalog, catalog.recommendedId) : null;
  if (rec) return { id: rec.id, label: rec.label, paramsB: rec.paramsB };
  const vram = vramGb && vramGb > 0 ? vramGb : 20;
  const fitting = SUGGESTED_HF_MODELS.filter((m) => !m.gated && estimateLoraVramGb(m.paramsB) <= vram * VRAM_HEADROOM).sort(
    (a, b) => b.paramsB - a.paramsB,
  );
  const chosen = fitting[0] ?? SUGGESTED_HF_MODELS[0];
  return { id: chosen.id, label: chosen.label, paramsB: chosen.paramsB };
}

/** Parameter count (billions) of the draft's base model — resolving `auto`, catalog entries and "1.5B" style ids. */
export function baseParams(baseModel: string, catalog: BaseModelCatalog | null, vramGb: number | null, known: number | null = null): number | null {
  if (isAutoBase(baseModel)) return resolveAutoBase(catalog, vramGb).paramsB;
  const option = findBaseOption(catalog, baseModel);
  if (option) return option.paramsB;
  if (known !== null) return known;
  return SUGGESTED_HF_MODELS.find((m) => m.id.toLowerCase() === baseModel.trim().toLowerCase())?.paramsB ?? parseParamsB(baseModel);
}

/**
 * Teacher/judge default: the catalog's first suggested teacher that is installed, else `pickTeacherModel`.
 * Cloud models from the catalog are allowed (they are listed and marked by the server).
 */
export function defaultTeacher(models: ModelInfo[], catalog: BaseModelCatalog | null): string {
  if (catalog) {
    for (const name of catalog.suggestedTeachers) {
      if (models.length === 0 || models.some((m) => m.name === name || m.name === `${name}:latest`)) {
        return models.find((m) => m.name === name || m.name === `${name}:latest`)?.name ?? name;
      }
    }
  }
  return pickTeacherModel(models);
}

export function isInstructModel(id: string): boolean {
  return /(instruct|chat|[-_]it(?:$|[-_])|sft)/i.test(id);
}

export function hitParamsB(hit: Pick<HfModelHit, 'id' | 'paramsB' | 'sizeHint'>): number | null {
  return hit.paramsB ?? parseParamsB(hit.sizeHint) ?? parseParamsB(hit.id);
}

/** Order: fits VRAM → ungated → instruct → downloads. */
export function rankHfModels(hits: HfModelHit[], vramGb: number | null): HfModelHit[] {
  const fitRank: Record<FitLevel, number> = { fits: 0, tight: 1, unknown: 2, 'too-big': 3 };
  const key = (h: HfModelHit) => [fitRank[vramFit(hitParamsB(h), vramGb).level], h.gated ? 1 : 0, isInstructModel(h.id) ? 0 : 1];
  return [...hits].sort((a, b) => {
    const ka = key(a);
    const kb = key(b);
    for (let i = 0; i < ka.length; i++) if (ka[i] !== kb[i]) return ka[i] - kb[i];
    return b.downloads - a.downloads;
  });
}

export function isHfRepoId(value: string): boolean {
  return /^[A-Za-z0-9][\w.-]*\/[\w.-]+$/.test(value.trim());
}

const TEACHER_MAX_BYTES = 24 * 1024 ** 3;

/**
 * Default teacher/judge: the configured/preferred model if installed, else qwen3.6, else the largest local model that
 * still fits mostly in VRAM (it runs hundreds of calls), else any completion model.
 */
export function pickTeacherModel(models: ModelInfo[], preferred?: string | null): string {
  const all = models.filter((m) => m.capabilities.completion);
  if (preferred && all.some((m) => m.name === preferred)) return preferred;
  // Models from the user's own API keys are paid per call: never picked for hundreds of teacher calls by default.
  const usable = all.filter((m) => !m.name.startsWith(PROVIDER_MODEL_PREFIX));
  const qwen = usable.find((m) => m.name === 'qwen3.6:latest');
  if (qwen) return qwen.name;
  const local = usable.filter((m) => !m.isCloud);
  const fitting = local.filter((m) => m.sizeBytes <= TEACHER_MAX_BYTES).sort((a, b) => b.sizeBytes - a.sizeBytes);
  if (fitting[0]) return fitting[0].name;
  const smallest = [...local].sort((a, b) => a.sizeBytes - b.sizeBytes)[0];
  return (smallest ?? usable[0])?.name ?? '';
}

// ───────────────────────────── methods ─────────────────────────────

export interface MethodInfo {
  method: TrainingMethod;
  index: string;
  title: string;
  tagline: string;
  description: string;
  time: string;
  hardware: string;
  needsEnv: boolean;
}

export const METHODS: MethodInfo[] = [
  {
    method: 'modelfile',
    index: '01',
    title: 'Specialize',
    tagline: 'Instant · no GPU',
    description:
      'Builds an Ollama Modelfile on top of a model you already have: a system prompt refined by a teacher model plus up to 12 few-shot examples from your data.',
    time: 'About 1–5 minutes.',
    hardware:
      'No training environment needed. The weights do not change, so it adapts tone, format and focus — it cannot teach genuinely new knowledge.',
    needsEnv: false,
  },
  {
    method: 'lora',
    index: '02',
    title: 'Fine-tune (LoRA)',
    tagline: 'Your data · real training',
    description:
      'Trains a low-rank adapter on your dataset, merges it into a Hugging Face base model, converts it and imports the result into Ollama.',
    time: '1–4 B model with a few thousand examples: roughly 15–90 min on the RX 7900 XT. CPU-only: hours, tiny models only.',
    hardware:
      'Needs the training environment (PyTorch ROCm). 20 GB VRAM fits ~0.5–4 B models comfortably; 7 B+ may not fit. Ollama models are unloaded while the GPU trains.',
    needsEnv: true,
  },
  {
    method: 'rl',
    index: '03',
    title: 'Become the best',
    tagline: 'Reinforcement from AI feedback',
    description:
      'Round after round: find data, let the model answer, score the answers with a judge, train on the best ones (and preference pairs), and keep a round only when a held-out eval improves.',
    time: 'Several hours for 4 rounds on a 1–4 B model — most of the time goes to generating and judging answers in Ollama.',
    hardware:
      'Needs the training environment and a strong teacher/judge model in Ollama. The result can only be as good as the judge: it gets better at what the judge rewards.',
    needsEnv: true,
  },
];

export function methodInfo(method: TrainingMethod): MethodInfo {
  return METHODS.find((m) => m.method === method) ?? METHODS[0];
}

export const METHOD_SHORT: Record<TrainingMethod, string> = {
  modelfile: 'SPECIALIZE',
  lora: 'LORA',
  rl: 'RL',
};

// ───────────────────────────── hyperparameters ─────────────────────────────

export function defaultHyper(method: TrainingMethod): TrainingHyper {
  if (method === 'rl') {
    return { epochs: 1, learningRate: 1e-4, loraRank: 16, loraAlpha: 32, batchSize: 2, gradAccum: 8, maxSeqLen: 2048 };
  }
  return { epochs: 3, learningRate: 2e-4, loraRank: 16, loraAlpha: 32, batchSize: 2, gradAccum: 8, maxSeqLen: 2048 };
}

export interface FieldHelp<K extends string> {
  key: K;
  label: string;
  why: string;
  min: number;
  max: number;
  integer: boolean;
}

export const HYPER_FIELDS: FieldHelp<keyof TrainingHyper>[] = [
  {
    key: 'epochs',
    label: 'Epochs',
    why: 'How many times the model sees every example. 1–3 is typical for LoRA. More epochs on a small dataset memorize it — watch the eval loss rise while the train loss keeps falling.',
    min: 1,
    max: 20,
    integer: true,
  },
  {
    key: 'learningRate',
    label: 'Learning rate',
    why: 'Step size of each update. LoRA works well around 1e-4 – 3e-4. Too high: loss spikes or the model forgets how to chat. Too low: it barely changes. RL halves it every round.',
    min: 1e-7,
    max: 1e-2,
    integer: false,
  },
  {
    key: 'loraRank',
    label: 'LoRA rank',
    why: 'Size of the adapter matrices. 8–16 is enough for style and formats; 32–64 gives more capacity for new skills but uses more VRAM and overfits faster.',
    min: 1,
    max: 512,
    integer: true,
  },
  {
    key: 'loraAlpha',
    label: 'LoRA alpha',
    why: 'Scales how strongly the adapter changes the model (effective scale = alpha ÷ rank). A common rule is alpha = 2 × rank.',
    min: 1,
    max: 1024,
    integer: true,
  },
  {
    key: 'batchSize',
    label: 'Batch size',
    why: 'Examples processed at once on the GPU. Higher is faster but needs more VRAM — lower this first if training runs out of memory.',
    min: 1,
    max: 64,
    integer: true,
  },
  {
    key: 'gradAccum',
    label: 'Gradient accumulation',
    why: 'Adds up gradients over several batches before each update. Effective batch = batch size × accumulation, so you get stable updates without extra VRAM.',
    min: 1,
    max: 256,
    integer: true,
  },
  {
    key: 'maxSeqLen',
    label: 'Max sequence length',
    why: 'Longest example in tokens; longer ones are truncated. VRAM grows with it — 1024–2048 fits most chat data on 20 GB.',
    min: 128,
    max: 32768,
    integer: true,
  },
];

type RlNumericKey = 'rounds' | 'promptsPerRound' | 'samplesPerPrompt' | 'evalSize' | 'targetScore';

export const RL_FIELDS: FieldHelp<RlNumericKey>[] = [
  {
    key: 'rounds',
    label: 'Rounds',
    why: 'Generate → judge → train → evaluate cycles. It stops early at the target score or after two rejected rounds in a row.',
    min: 1,
    max: 20,
    integer: true,
  },
  {
    key: 'promptsPerRound',
    label: 'Prompts per round',
    why: 'New training prompts per round. More prompts give more signal but every prompt costs several generations plus judge calls.',
    min: 10,
    max: 5000,
    integer: true,
  },
  {
    key: 'samplesPerPrompt',
    label: 'Samples per prompt',
    why: 'Best-of-N: the student answers each prompt N times; the best answer becomes training data and (best, worst) pairs feed DPO.',
    min: 2,
    max: 16,
    integer: true,
  },
  {
    key: 'evalSize',
    label: 'Eval prompts',
    why: 'Held-out prompts with teacher reference answers, never trained on. A round is kept only when this score improves.',
    min: 5,
    max: 1000,
    integer: true,
  },
  {
    key: 'targetScore',
    label: 'Target score',
    why: 'Stop once the eval score reaches this (0–100). The teacher reference score shown on the chart is a realistic ceiling.',
    min: 1,
    max: 100,
    integer: true,
  },
];

export const ALGORITHMS: { value: RLConfig['algorithm']; label: string; why: string }[] = [
  { value: 'rft+dpo', label: 'RFT + DPO', why: 'Fine-tune on the best answers, then preference-optimize on (best, worst) pairs. Recommended.' },
  { value: 'rft', label: 'RFT only', why: 'Rejection-sampling fine-tuning: train only on the best (or teacher) answers. Simplest and most stable.' },
  { value: 'dpo', label: 'DPO only', why: 'Only preference pairs. Needs rounds where the samples differ clearly in quality.' },
];

export const QUANTIZATIONS: { value: TrainingJobConfig['quantize']; label: string; why: string }[] = [
  { value: 'q4_K_M', label: 'Q4_K_M', why: 'Smallest and fastest, ~4.8 bits per weight with little quality loss. Recommended.' },
  { value: 'q8_0', label: 'Q8_0', why: 'About twice the size of Q4, practically lossless.' },
  { value: 'f16', label: 'F16', why: 'Full precision and largest; mainly for comparing against quantized versions.' },
];

export function defaultRlConfig(objective: string, teacherModel: string, judgeModel: string): RLConfig {
  return {
    objective,
    teacherModel,
    judgeModel,
    sources: { huggingface: true, synthetic: true, urls: [], folder: null },
    rounds: 4,
    promptsPerRound: 150,
    samplesPerPrompt: 4,
    evalSize: 40,
    targetScore: 90,
    algorithm: 'rft+dpo',
  };
}

// ───────────────────────────── job wizard ─────────────────────────────

export interface WizardPrefill {
  method?: TrainingMethod;
  objective?: string;
  baseModel?: string;
  datasetIds?: string[];
}

export type WizardStepId = 'method' | 'base' | 'data' | 'settings' | 'output' | 'review';

/**
 * Wizard steps per method. "Become the best" asks for the objective right after the method — everything else has
 * automatic defaults (SPEC-PHASE3.md §9.2), so its later steps are optional customization.
 */
export function wizardSteps(method: TrainingMethod): { id: WizardStepId; label: string }[] {
  if (method === 'rl') {
    return [
      { id: 'method', label: 'Method' },
      { id: 'data', label: 'Objective' },
      { id: 'base', label: 'Base model' },
      { id: 'settings', label: 'Settings' },
      { id: 'output', label: 'Output' },
      { id: 'review', label: 'Review' },
    ];
  }
  const steps: { id: WizardStepId; label: string }[] = [
    { id: 'method', label: 'Method' },
    { id: 'base', label: 'Base model' },
    { id: 'data', label: 'Data' },
  ];
  if (method !== 'modelfile') steps.push({ id: 'settings', label: 'Settings' });
  steps.push({ id: 'output', label: 'Output' }, { id: 'review', label: 'Review' });
  return steps;
}

/** The step a wizard opens at: the first one after the method when the method is already chosen. */
export function initialWizardStep(prefill: WizardPrefill | null | undefined): WizardStepId {
  return prefill?.method ? wizardSteps(prefill.method)[1].id : 'method';
}

/** Neighbouring step (null at the ends); falls back to the first step when `step` isn't part of the method's flow. */
export function adjacentStep(method: TrainingMethod, step: WizardStepId, delta: 1 | -1): WizardStepId | null {
  const steps = wizardSteps(method);
  const i = steps.findIndex((s) => s.id === step);
  if (i < 0) return steps[0].id;
  return steps[i + delta]?.id ?? null;
}

export interface WizardDraft {
  method: TrainingMethod;
  name: string;
  /** false → the name follows the objective / dataset automatically */
  nameTouched: boolean;
  /** Ollama model (modelfile), Hugging Face repo id or `auto` (lora/rl) */
  baseModel: string;
  /** Known gated flag of the chosen Hugging Face base (null when typed manually / auto) */
  baseGated: boolean | null;
  /** Known parameter count of the chosen base in billions (null when unknown / auto) */
  baseParamsB: number | null;
  datasetIds: string[];
  evalDatasetId: string | null;
  device: TrainingJobConfig['device'];
  hyper: TrainingHyper;
  quantize: TrainingJobConfig['quantize'];
  systemPrompt: string;
  rl: RLConfig;
  /** false → teacher/judge follow the catalog's suggested teacher automatically */
  teacherTouched: boolean;
}

export interface WizardContext {
  models: ModelInfo[];
  datasets: DatasetInfo[];
  env: TrainingEnvStatus | null;
  trainingDevice: TrainingJobConfig['device'];
  huggingfaceTokenSet: boolean;
  defaultChatModel: string | null;
  /** Base-model catalog from the server; null while loading or unavailable */
  catalog: BaseModelCatalog | null;
}

function localModelDefault(models: ModelInfo[], preferred: string | null): string {
  const usable = models.filter((m) => m.capabilities.completion && !m.isCloud);
  if (preferred && usable.some((m) => m.name === preferred)) return preferred;
  return usable[0]?.name ?? models.find((m) => m.capabilities.completion)?.name ?? '';
}

function vramOf(ctx: WizardContext): number | null {
  return ctx.catalog?.gpuMemoryGb ?? ctx.env?.gpuMemoryGb ?? null;
}

function knownBase(id: string, ctx: WizardContext): { gated: boolean | null; paramsB: number | null } {
  if (isAutoBase(id)) return { gated: null, paramsB: null };
  const option = findBaseOption(ctx.catalog, id);
  if (option) return { gated: option.gated, paramsB: option.paramsB };
  const fallback = SUGGESTED_HF_MODELS.find((m) => m.id.toLowerCase() === id.trim().toLowerCase());
  if (fallback) return { gated: fallback.gated, paramsB: fallback.paramsB };
  return { gated: null, paramsB: parseParamsB(id) };
}

export function createWizardDraft(prefill: WizardPrefill | null, ctx: WizardContext): WizardDraft {
  const method = prefill?.method ?? 'lora';
  const objective = prefill?.objective ? objectiveFromTopic(prefill.objective) : '';
  const teacher = defaultTeacher(ctx.models, ctx.catalog);
  const base =
    method === 'modelfile'
      ? (prefill?.baseModel ?? localModelDefault(ctx.models, ctx.defaultChatModel))
      : (prefill?.baseModel ?? AUTO_BASE);
  const known = method === 'modelfile' ? { gated: null, paramsB: null } : knownBase(base, ctx);
  const datasetIds = (prefill?.datasetIds ?? []).filter((id) => ctx.datasets.some((d) => d.id === id));
  const firstDataset = ctx.datasets.find((d) => d.id === datasetIds[0]);
  return {
    method,
    name: objective ? suggestModelName(objective) : firstDataset ? sanitizeModelName(firstDataset.name) || 'my-model' : 'my-model',
    nameTouched: false,
    baseModel: base,
    baseGated: known.gated,
    baseParamsB: known.paramsB,
    datasetIds,
    evalDatasetId: null,
    device: ctx.trainingDevice,
    hyper: defaultHyper(method),
    quantize: 'q4_K_M',
    systemPrompt: '',
    rl: defaultRlConfig(objective, teacher, teacher),
    teacherTouched: false,
  };
}

/**
 * Re-applies automatic defaults once late data (catalog, model list) arrives: teacher/judge follow the suggested
 * teacher until the user picks one, and the known facts of the chosen base are filled in. Same object when unchanged.
 */
export function applyAutoDefaults(draft: WizardDraft, ctx: WizardContext): WizardDraft {
  let next = draft;
  if (!draft.teacherTouched) {
    const teacher = defaultTeacher(ctx.models, ctx.catalog);
    if (teacher && (teacher !== draft.rl.teacherModel || teacher !== draft.rl.judgeModel)) {
      next = { ...next, rl: { ...next.rl, teacherModel: teacher, judgeModel: teacher } };
    }
  }
  if (draft.method !== 'modelfile' && !isAutoBase(draft.baseModel)) {
    const option = findBaseOption(ctx.catalog, draft.baseModel);
    if (option && (option.gated !== draft.baseGated || option.paramsB !== draft.baseParamsB)) {
      next = { ...next, baseGated: option.gated, baseParamsB: option.paramsB };
    }
  }
  return next;
}

/** Sets the objective; the output name follows it until the user edits the name. */
export function setDraftObjective(draft: WizardDraft, objective: string): WizardDraft {
  const rl = { ...draft.rl, objective };
  if (draft.nameTouched) return { ...draft, rl };
  return { ...draft, rl, name: objective.trim() ? suggestModelName(objective) : draft.name };
}

/** Chooses a base model (a Hugging Face id, `auto`, or an Ollama model for modelfile jobs). */
export function setDraftBase(
  draft: WizardDraft,
  baseModel: string,
  ctx: WizardContext,
  facts?: { gated: boolean | null; paramsB: number | null },
): WizardDraft {
  if (draft.method === 'modelfile') return { ...draft, baseModel, baseGated: null, baseParamsB: null };
  const known = facts ?? knownBase(baseModel, ctx);
  return { ...draft, baseModel, baseGated: known.gated, baseParamsB: known.paramsB };
}

/** Switching method keeps what still makes sense and resets what does not (base model kind, hyperparameters). */
export function changeWizardMethod(draft: WizardDraft, method: TrainingMethod, ctx: WizardContext): WizardDraft {
  if (draft.method === method) return draft;
  const toOllama = method === 'modelfile';
  const wasOllama = draft.method === 'modelfile';
  let baseModel = draft.baseModel;
  let baseGated = draft.baseGated;
  let baseParamsB = draft.baseParamsB;
  if (toOllama !== wasOllama) {
    if (toOllama) {
      baseModel = localModelDefault(ctx.models, ctx.defaultChatModel);
      baseGated = null;
      baseParamsB = null;
    } else {
      baseModel = AUTO_BASE;
      baseGated = null;
      baseParamsB = null;
    }
  }
  return { ...draft, method, baseModel, baseGated, baseParamsB, hyper: defaultHyper(method) };
}

export function draftToConfig(d: WizardDraft): TrainingJobConfig {
  const rl: RLConfig | null =
    d.method === 'rl'
      ? {
          ...d.rl,
          objective: d.rl.objective.trim(),
          sources: {
            huggingface: d.rl.sources.huggingface,
            synthetic: d.rl.sources.synthetic,
            urls: d.rl.sources.urls.map((u) => u.trim()).filter(Boolean),
            folder: d.rl.sources.folder && d.rl.sources.folder.trim() ? d.rl.sources.folder.trim() : null,
          },
        }
      : null;
  return {
    name: d.name.trim(),
    method: d.method,
    baseModel: d.baseModel.trim(),
    datasetIds: [...d.datasetIds],
    evalDatasetId: d.evalDatasetId && !d.datasetIds.includes(d.evalDatasetId) ? d.evalDatasetId : null,
    device: d.device,
    hyper: { ...d.hyper },
    quantize: d.quantize,
    systemPrompt: d.systemPrompt.trim(),
    rl,
  };
}

function fieldError<K extends string>(field: FieldHelp<K>, value: number): string | null {
  if (!Number.isFinite(value)) return `${field.label}: enter a number.`;
  if (field.integer && !Number.isInteger(value)) return `${field.label}: use a whole number.`;
  if (value < field.min || value > field.max) return `${field.label}: between ${field.min} and ${field.max}.`;
  return null;
}

export function validateWizardStep(step: WizardStepId, d: WizardDraft, ctx: WizardContext): string[] {
  const errors: string[] = [];
  switch (step) {
    case 'method':
      break;
    case 'base': {
      const base = d.baseModel.trim();
      if (d.method === 'modelfile') {
        if (!base) errors.push('Pick an installed Ollama model to specialize.');
        else if (ctx.models.length > 0 && !ctx.models.some((m) => m.name === base)) {
          errors.push(`${base} is not installed in Ollama.`);
        }
      } else if (!isAutoBase(base)) {
        if (!isHfRepoId(base)) errors.push('Pick a base model or enter a Hugging Face model id like Qwen/Qwen3-1.7B.');
        else if (d.baseGated && !ctx.huggingfaceTokenSet) {
          errors.push(`${base} is gated: accept its license on huggingface.co and add a Hugging Face token in Settings.`);
        } else {
          const option = findBaseOption(ctx.catalog, base);
          if (option && option.fitsGpu === false && d.device !== 'cpu') {
            errors.push(`${option.label} needs ~${Math.round(option.loraVramGb)} GB of VRAM for LoRA — pick a smaller base model.`);
          }
        }
      }
      break;
    }
    case 'data': {
      const selected = d.datasetIds.map((id) => ctx.datasets.find((x) => x.id === id));
      if (selected.some((x) => !x)) errors.push('A selected dataset no longer exists — unselect it.');
      if (d.method === 'lora') {
        if (d.datasetIds.length === 0) errors.push('Pick at least one chat dataset to train on.');
        for (const ds of selected) {
          if (!ds) continue;
          if (ds.kind !== 'chat') errors.push(`${ds.name} is a preference dataset — LoRA fine-tuning needs chat examples.`);
          else if (ds.examples === 0) errors.push(`${ds.name} has no examples yet.`);
        }
      } else if (d.method === 'modelfile') {
        const hasExamples = selected.some((x) => x && x.examples > 0);
        if (!d.systemPrompt.trim() && !hasExamples) {
          errors.push('Describe what the model should do, or pick a dataset with examples.');
        }
      } else {
        if (objectiveTopic(d.rl.objective).length < 3) errors.push('Describe the objective — what should it become the best at?');
        if (!d.rl.teacherModel) errors.push('Pick a teacher model (it writes data and reference answers).');
        if (!d.rl.judgeModel) errors.push('Pick a judge model (it scores answers).');
        const src = d.rl.sources;
        const hasSource =
          src.huggingface ||
          src.synthetic ||
          src.urls.some((u) => u.trim()) ||
          !!(src.folder && src.folder.trim()) ||
          d.datasetIds.length > 0;
        if (!hasSource) errors.push('Enable at least one data source.');
        for (const u of src.urls.map((x) => x.trim()).filter(Boolean)) {
          if (!/^https?:\/\/\S+$/i.test(u)) errors.push(`Not a web address: ${u}`);
        }
      }
      if (d.evalDatasetId && !ctx.datasets.some((x) => x.id === d.evalDatasetId)) {
        errors.push('The eval dataset no longer exists.');
      }
      break;
    }
    case 'settings': {
      if (d.method === 'modelfile') break;
      for (const field of HYPER_FIELDS) {
        const e = fieldError(field, d.hyper[field.key]);
        if (e) errors.push(e);
      }
      if (d.method === 'rl') {
        for (const field of RL_FIELDS) {
          const e = fieldError(field, d.rl[field.key]);
          if (e) errors.push(e);
        }
      }
      break;
    }
    case 'output': {
      const e = validateModelName(d.name);
      if (e) errors.push(e);
      break;
    }
    case 'review': {
      for (const s of wizardSteps(d.method)) {
        if (s.id !== 'review') errors.push(...validateWizardStep(s.id, d, ctx));
      }
      if (d.method !== 'modelfile' && ctx.env) {
        if (ctx.env.setupRunning) errors.push('The training environment is still being set up.');
        else if (!ctx.env.ready) errors.push('Set up the training environment first (Overview → Set up).');
      }
      break;
    }
  }
  return errors;
}

/** Non-blocking notes shown in the wizard. */
export function wizardWarnings(d: WizardDraft, ctx: WizardContext): string[] {
  const warnings: string[] = [];
  if (d.method !== 'modelfile') {
    const auto = isAutoBase(d.baseModel);
    const option = auto ? null : findBaseOption(ctx.catalog, d.baseModel);
    const params = baseParams(d.baseModel, ctx.catalog, vramOf(ctx), d.baseParamsB);
    const fit = option ? optionFit(option, vramOf(ctx)) : vramFit(params, vramOf(ctx));
    if (!auto && fit.level === 'too-big' && !(option && option.fitsGpu === false)) {
      warnings.push(`${d.baseModel}${params ? ` (${params} B)` : ''} may not fit for LoRA training in ${Math.round(vramOf(ctx) ?? 20)} GB of VRAM.`);
    } else if (!auto && fit.level === 'tight') {
      warnings.push('This base is close to the VRAM limit — keep the batch size and sequence length small.');
    }
    if (!auto && !option && d.baseGated === null && !ctx.huggingfaceTokenSet) {
      warnings.push('If this model is gated on Hugging Face, add a token in Settings first.');
    }
    if (option && !option.downloaded) {
      warnings.push(`${option.label} is downloaded from Hugging Face first (~${formatGb(option.paramsB * 2)}).`);
    }
    const cpu = d.device === 'cpu' || (d.device === 'auto' && ctx.env !== null && ctx.env.device === 'cpu');
    if (cpu) warnings.push('Training on the CPU is very slow — use a tiny model (≤ 0.5 B) and a small dataset.');
  }
  if (modelNameTaken(d.name, ctx.models)) {
    warnings.push(`An Ollama model named ${d.name} already exists and will be replaced.`);
  }
  if (d.method === 'rl' && d.rl.teacherModel && d.rl.teacherModel === d.rl.judgeModel) {
    const m = ctx.models.find((x) => x.name === d.rl.judgeModel);
    if (m && !m.isCloud && m.sizeBytes > 0 && m.sizeBytes < 4 * 1024 ** 3) {
      warnings.push('A small judge gives noisy rewards — a stronger judge model makes RL much more reliable.');
    }
  }
  if (d.evalDatasetId && d.datasetIds.includes(d.evalDatasetId)) {
    warnings.push('The eval dataset is also a training dataset — its scores will look better than they are.');
  }
  return warnings;
}

export interface DurationEstimate {
  lowMin: number;
  highMin: number;
  note: string;
}

function formatGb(gb: number): string {
  if (!Number.isFinite(gb) || gb <= 0) return '0 GB';
  return gb < 10 ? `${Math.round(gb * 10) / 10} GB` : `${Math.round(gb)} GB`;
}

function usesGpu(d: Pick<WizardDraft, 'device'>, ctx: WizardContext): boolean {
  return d.device === 'gpu' || (d.device === 'auto' && (ctx.env === null || ctx.env.device === 'rocm' || ctx.env.device === 'cuda'));
}

/** Tokens per second of LoRA training (low, high) for a model size — deliberately conservative. */
function trainTokensPerSec(paramsB: number, gpu: boolean): [number, number] {
  const p = Math.max(0.3, paramsB);
  return gpu ? [2500 / p, 6000 / p] : [100 / p, 300 / p];
}

/** Ollama generation seconds per answer (low, high) of a small student model — ≤ 4 requests run in parallel. */
function studentSecondsPerAnswer(paramsB: number): [number, number] {
  const p = Math.max(0.3, paramsB);
  return [0.25 + p * 0.1, 0.8 + p * 0.45];
}

export interface PlanStep {
  id: 'data' | 'download' | 'evalset' | 'baseline' | 'rounds' | 'import';
  label: string;
  detail: string;
  lowMin: number;
  highMin: number;
}

export interface RlPlan {
  steps: PlanStep[];
  lowMin: number;
  highMin: number;
  base: { id: string; label: string; paramsB: number; auto: boolean; downloaded: boolean };
}

/**
 * The "What will happen" timeline of a Become-the-best job (SPEC-PHASE3.md §9.2) with honest, wide time ranges
 * derived from the base model size and the counts: generation and judging in Ollama dominate.
 */
export function rlPlan(d: WizardDraft, ctx: WizardContext): RlPlan {
  const rl = d.rl;
  const vram = vramOf(ctx);
  const auto = isAutoBase(d.baseModel);
  const resolved = auto ? resolveAutoBase(ctx.catalog, vram) : null;
  const option = findBaseOption(ctx.catalog, resolved?.id ?? d.baseModel);
  const paramsB = option?.paramsB ?? resolved?.paramsB ?? baseParams(d.baseModel, ctx.catalog, vram, d.baseParamsB) ?? 1.5;
  const label = option?.label ?? resolved?.label ?? d.baseModel;
  const downloaded = option?.downloaded ?? false;
  const gpu = usesGpu(d, ctx);
  const rounds = Math.max(1, rl.rounds);
  const poolPrompts = rl.promptsPerRound * rounds + rl.evalSize;
  const samples = rl.promptsPerRound * rl.samplesPerPrompt;
  const [genLo, genHi] = studentSecondsPerAnswer(paramsB);
  const judgeLo = 1.5;
  const judgeHi = 6;
  const downloadGb = paramsB * 2;
  const sources = [rl.sources.huggingface && 'Hugging Face', rl.sources.synthetic && 'synthetic prompts', rl.sources.urls.some((u) => u.trim()) && 'web pages', rl.sources.folder && 'your folder', d.datasetIds.length > 0 && 'your datasets']
    .filter(Boolean)
    .join(' + ');
  const synthetic = rl.sources.synthetic ? 1 : 0.4;
  const steps: PlanStep[] = [
    {
      id: 'data',
      label: 'Find data',
      detail: `The teacher splits the objective into sub-skills and gathers ~${poolPrompts.toLocaleString('en-US')} prompts from ${sources || 'the enabled sources'}.`,
      lowMin: 3 + (poolPrompts * 0.6 * synthetic) / 60,
      highMin: 10 + (poolPrompts * 3 * synthetic) / 60,
    },
    {
      id: 'download',
      label: 'Download base model',
      detail: downloaded
        ? `${label} is already in the local Hugging Face cache.`
        : `${label} · ~${formatGb(downloadGb)} of safetensors from Hugging Face.`,
      lowMin: downloaded ? 0 : downloadGb * 0.15,
      highMin: downloaded ? 1 : downloadGb * 1.5,
    },
    {
      id: 'evalset',
      label: 'Build test set',
      detail: `${rl.evalSize} held-out prompts with teacher reference answers and a rubric each — never trained on.`,
      lowMin: (rl.evalSize * 6) / 60,
      highMin: (rl.evalSize * 25) / 60,
    },
    {
      id: 'baseline',
      label: 'Baseline',
      detail: 'Imports the untouched base into Ollama and scores it and the teacher on the test set (the start line and the ceiling).',
      lowMin: 6 + (rl.evalSize * (genLo + judgeLo) * 2) / 60,
      highMin: 20 + (rl.evalSize * (genHi + judgeHi) * 2) / 60,
    },
  ];
  const [tpsLo, tpsHi] = trainTokensPerSec(paramsB, gpu);
  const trainTokens = rl.promptsPerRound * 700 * (rl.algorithm === 'rft+dpo' ? 2 : 1);
  const perRoundLo = (samples * (genLo + judgeLo)) / 60 + trainTokens / tpsHi / 60 + 3 + 6 + (rl.evalSize * (genLo + judgeLo)) / 60;
  const perRoundHi = (samples * (genHi + judgeHi)) / 60 + trainTokens / tpsLo / 60 + 8 + 20 + (rl.evalSize * (genHi + judgeHi)) / 60;
  steps.push({
    id: 'rounds',
    label: `${rounds} round${rounds === 1 ? '' : 's'} of generate · score · train · test`,
    detail: `Each round: ${rl.promptsPerRound} new prompts × ${rl.samplesPerPrompt} answers, the judge scores all ${samples.toLocaleString('en-US')}, ${
      rl.algorithm === 'dpo' ? 'DPO on (best, worst) pairs' : rl.algorithm === 'rft' ? 'fine-tune on the best answers' : 'fine-tune on the best answers + DPO pairs'
    } on the ${gpu ? 'GPU' : 'CPU'}, then a re-test — kept only if the score improves. Stops early at ${rl.targetScore}.`,
    lowMin: perRoundLo * rounds,
    highMin: perRoundHi * rounds,
  });
  steps.push({
    id: 'import',
    label: 'Import to Ollama',
    detail: `The best round becomes ${d.name || 'your model'}:latest in Ollama; rejected round models are removed.`,
    lowMin: 1,
    highMin: 3,
  });
  const lowMin = steps.reduce((sum, s) => sum + s.lowMin, 0);
  const highMin = steps.reduce((sum, s) => sum + s.highMin, 0);
  return { steps, lowMin, highMin, base: { id: option?.id ?? resolved?.id ?? d.baseModel, label, paramsB, auto, downloaded } };
}

/** Honest, deliberately wide time ranges. */
export function estimateDuration(d: WizardDraft, ctx: WizardContext): DurationEstimate {
  const gpu = usesGpu(d, ctx);
  if (d.method === 'modelfile') {
    return { lowMin: 1, highMin: 5, note: 'A teacher refines the system prompt, then ollama create. No GPU training.' };
  }
  if (d.method === 'lora') {
    const params = baseParams(d.baseModel, ctx.catalog, vramOf(ctx), d.baseParamsB) ?? 1.5;
    const [tpsLo, tpsHi] = trainTokensPerSec(params, gpu);
    const option = findBaseOption(ctx.catalog, isAutoBase(d.baseModel) ? resolveAutoBase(ctx.catalog, vramOf(ctx)).id : d.baseModel);
    const downloadMin: [number, number] = option?.downloaded ? [0, 0] : [params * 2 * 0.15, params * 2 * 1.5];
    const tokens = d.datasetIds.reduce((sum, id) => sum + (ctx.datasets.find((x) => x.id === id)?.tokensEstimate ?? 0), 0);
    const trainTokens = Math.max(tokens, 50_000) * d.hyper.epochs;
    return {
      lowMin: trainTokens / tpsHi / 60 + 6 + downloadMin[0],
      highMin: trainTokens / tpsLo / 60 + 20 + downloadMin[1],
      note: `${gpu ? 'GPU' : 'CPU'} training on ~${Math.round(trainTokens / 1000)}k tokens plus download, merge, conversion and import.`,
    };
  }
  const plan = rlPlan(d, ctx);
  const samples = d.rl.promptsPerRound * d.rl.samplesPerPrompt;
  return {
    lowMin: plan.lowMin,
    highMin: plan.highMin,
    note: `${d.rl.rounds} rounds × ${samples} samples, each generated and judged in Ollama — the teacher/judge speed dominates.`,
  };
}

/** "Downloading Qwen3-1.7B · 1.2 / 3.4 GB" → parts for a progress bar; null when the detail isn't a download. */
export function parseDownloadDetail(detail: string | null | undefined): { label: string; done: number; total: number; unit: string; fraction: number } | null {
  if (!detail || !/download/i.test(detail)) return null;
  const m = /([\d.,]+)\s*(KB|MB|GB|TB)?\s*\/\s*([\d.,]+)\s*(KB|MB|GB|TB)/i.exec(detail);
  if (!m) return null;
  const units: Record<string, number> = { KB: 1 / 1024 ** 2, MB: 1 / 1024, GB: 1, TB: 1024 };
  const totalUnit = m[4].toUpperCase();
  const doneUnit = (m[2] ?? m[4]).toUpperCase();
  const done = Number(m[1].replace(',', '.')) * units[doneUnit];
  const total = Number(m[3].replace(',', '.')) * units[totalUnit];
  if (!Number.isFinite(done) || !Number.isFinite(total) || total <= 0) return null;
  const label = detail.slice(0, m.index).replace(/[\s·:,-]+$/, '').trim() || 'Downloading';
  return { label, done: done / units[totalUnit], total: total / units[totalUnit], unit: totalUnit, fraction: Math.min(1, Math.max(0, done / total)) };
}

// ───────────────────────────── job pipeline ─────────────────────────────

export const PHASE_LABELS: Record<TrainingPhase, string> = {
  queued: 'Queued',
  preparing: 'Preparing',
  collecting_data: 'Collecting data',
  building_eval: 'Building eval set',
  baseline_eval: 'Baseline eval',
  generating: 'Generating samples',
  judging: 'Judging samples',
  training: 'Training',
  exporting: 'Exporting',
  importing: 'Importing into Ollama',
  evaluating: 'Evaluating',
  done: 'Done',
  failed: 'Failed',
  stopped: 'Stopped',
};

export interface PipelineStep {
  id: string;
  label: string;
  phases: TrainingPhase[];
}

export function pipelineFor(method: TrainingMethod): PipelineStep[] {
  if (method === 'modelfile') {
    return [
      { id: 'queue', label: 'Queue', phases: ['queued'] },
      { id: 'prepare', label: 'Prepare', phases: ['preparing', 'collecting_data', 'building_eval', 'generating', 'judging', 'training'] },
      { id: 'import', label: 'Create', phases: ['exporting', 'importing'] },
      { id: 'evaluate', label: 'Evaluate', phases: ['baseline_eval', 'evaluating'] },
      { id: 'done', label: 'Done', phases: ['done'] },
    ];
  }
  if (method === 'lora') {
    return [
      { id: 'queue', label: 'Queue', phases: ['queued'] },
      { id: 'prepare', label: 'Prepare', phases: ['preparing', 'collecting_data', 'building_eval', 'baseline_eval'] },
      { id: 'train', label: 'Train', phases: ['generating', 'judging', 'training'] },
      { id: 'export', label: 'Export', phases: ['exporting'] },
      { id: 'import', label: 'Import', phases: ['importing'] },
      { id: 'evaluate', label: 'Evaluate', phases: ['evaluating'] },
      { id: 'done', label: 'Done', phases: ['done'] },
    ];
  }
  return [
    { id: 'queue', label: 'Queue', phases: ['queued', 'preparing'] },
    { id: 'data', label: 'Data', phases: ['collecting_data'] },
    { id: 'evalset', label: 'Eval set', phases: ['building_eval'] },
    { id: 'baseline', label: 'Baseline', phases: ['baseline_eval'] },
    { id: 'generate', label: 'Generate', phases: ['generating'] },
    { id: 'judge', label: 'Judge', phases: ['judging'] },
    { id: 'train', label: 'Train', phases: ['training'] },
    { id: 'export', label: 'Export', phases: ['exporting', 'importing'] },
    { id: 'evaluate', label: 'Evaluate', phases: ['evaluating'] },
    { id: 'done', label: 'Done', phases: ['done'] },
  ];
}

/** Index of the step containing `phase`; -1 for failed/stopped or unknown phases. */
export function pipelineIndex(steps: PipelineStep[], phase: TrainingPhase): number {
  return steps.findIndex((s) => s.phases.includes(phase));
}

export function isJobActive(job: Pick<TrainingJob, 'status'>): boolean {
  return job.status === 'queued' || job.status === 'running';
}

export type StatusTone = 'running' | 'ok' | 'error' | 'muted' | 'queued';

export function jobTone(status: TrainingJob['status']): StatusTone {
  switch (status) {
    case 'running':
      return 'running';
    case 'completed':
      return 'ok';
    case 'failed':
      return 'error';
    case 'queued':
      return 'queued';
    default:
      return 'muted';
  }
}

/** Base score lines for the reward/eval chart. */
export function referenceEvals(evals: TrainingJob['evals']): { baseline: number | null; teacher: number | null; final: number | null } {
  const find = (re: RegExp) => {
    for (let i = evals.length - 1; i >= 0; i--) if (re.test(evals[i].label)) return evals[i].score;
    return null;
  };
  return { baseline: find(/baseline/i), teacher: find(/teacher|reference/i), final: find(/final/i) };
}

/** Round currently in progress (1-based) and total, for RL status text. */
export function roundProgress(job: Pick<TrainingJob, 'rounds' | 'config'>): { current: number; total: number } | null {
  if (job.config.method !== 'rl' || !job.config.rl) return null;
  return { current: job.rounds.length, total: job.config.rl.rounds };
}

/** Best eval score of a job: the final eval, else the best accepted round, else the latest non-reference eval. */
export function bestJobScore(job: Pick<TrainingJob, 'evals' | 'rounds'>): number | null {
  const refs = referenceEvals(job.evals);
  if (refs.final !== null) return refs.final;
  let best: number | null = null;
  for (const r of job.rounds) {
    if (r.accepted && typeof r.evalScore === 'number' && Number.isFinite(r.evalScore)) {
      best = best === null ? r.evalScore : Math.max(best, r.evalScore);
    }
  }
  if (best !== null) return best;
  for (let i = job.evals.length - 1; i >= 0; i--) {
    if (!/baseline|teacher|reference/i.test(job.evals[i].label)) return job.evals[i].score;
  }
  return null;
}

/** Status text of a job row: the phase while running, else the status. */
export function jobStatusLabel(job: Pick<TrainingJob, 'status' | 'phase'>): string {
  if (job.status === 'running') return PHASE_LABELS[job.phase] ?? 'Running';
  return job.status.charAt(0).toUpperCase() + job.status.slice(1);
}

/** "Auto" for the automatic base, else the repo/model name. */
export function baseModelLabel(baseModel: string): string {
  return isAutoBase(baseModel) ? 'Auto' : baseModel;
}

/** 0.6 → "600M", 1.7 → "1.7B", 4 → "4B" */
export function formatParamsB(paramsB: number | null | undefined): string {
  if (paramsB === null || paramsB === undefined || !Number.isFinite(paramsB) || paramsB <= 0) return '—';
  if (paramsB < 1) return `${Math.round(paramsB * 1000)}M`;
  return `${Number(paramsB.toFixed(1))}B`;
}

/** "Become the best at SQL queries" → "SQL queries" */
export function objectiveTopic(objective: string): string {
  return objective.replace(/^\s*become\s+the\s+best\s+at\b\s*/i, '').trim();
}

/** Stores what the user types after the fixed "Become the best at" prefix (raw — trimmed when the job is created). */
export function objectiveFromInput(input: string): string {
  const topic = input.replace(/^\s*become\s+the\s+best\s+at\b\s*/i, '');
  return topic.trim() ? `Become the best at ${topic.replace(/^\s+/, '')}` : '';
}

const FAMILY_RE = /^(qwen|smollm|llama|gemma|phi|mistral)/i;

/**
 * Catalog built from the offline list while `GET /api/training/base-models` is unavailable: same VRAM estimate, fit
 * against the detected GPU (unknown → no fit claims), recommended = fits with 20 % headroom.
 */
export function fallbackCatalog(vramGb: number | null): BaseModelCatalog {
  const vram = vramGb && vramGb > 0 ? vramGb : null;
  const budget = (vram ?? 20) * VRAM_HEADROOM;
  const options: BaseModelOption[] = SUGGESTED_HF_MODELS.map((m) => {
    const need = estimateLoraVramGb(m.paramsB);
    const repo = m.id.split('/')[1] ?? m.id;
    return {
      id: m.id,
      label: m.label,
      family: FAMILY_RE.exec(repo)?.[1]?.toLowerCase() ?? '',
      paramsB: m.paramsB,
      contextLength: null,
      loraVramGb: need,
      fitsGpu: vram === null ? null : need <= vram,
      gated: m.gated,
      license: '',
      installedOllamaMatch: null,
      recommended: need <= budget,
      downloaded: false,
      notes: m.note,
    };
  });
  const pick = options.filter((o) => o.recommended && !o.gated).sort((a, b) => b.paramsB - a.paramsB)[0] ?? null;
  return { gpuMemoryGb: vram, recommendedId: pick?.id ?? null, options, notTrainable: [], suggestedTeachers: [] };
}

/** Prompts where each model has the top judge score (ties count for every tied model). */
export function compareWins(results: { outputs: { model: string; score: number | null }[] }[], models: string[]): Record<string, number> {
  const wins: Record<string, number> = {};
  for (const m of models) wins[m] = 0;
  for (const r of results) {
    let top = -Infinity;
    for (const o of r.outputs) {
      if (o.model in wins && typeof o.score === 'number' && Number.isFinite(o.score)) top = Math.max(top, o.score);
    }
    if (top === -Infinity) continue;
    for (const o of r.outputs) if (o.model in wins && o.score === top) wins[o.model]++;
  }
  return wins;
}

// ───────────────────────────── datasets ─────────────────────────────

export type SourceKind = DatasetSource['kind'];

export interface SourceKindInfo {
  kind: SourceKind;
  index: string;
  label: string;
  description: string;
  /** dataset kinds this source can produce examples for */
  datasetKinds: DatasetKind[];
}

export const SOURCE_KINDS: SourceKindInfo[] = [
  {
    kind: 'folder',
    index: '01',
    label: 'Folder',
    description: 'Docs or code from a folder — a teacher model writes Q&A pairs from each chunk.',
    datasetKinds: ['chat'],
  },
  {
    kind: 'sessions',
    index: '02',
    label: 'Chat sessions',
    description: 'Your own conversations in this app (user and assistant text turns).',
    datasetKinds: ['chat'],
  },
  {
    kind: 'claude',
    index: '03',
    label: 'Claude Code chats',
    description: 'Your Claude Code sessions on this machine — how Claude plans, uses tools, checks and reports.',
    datasetKinds: ['chat'],
  },
  {
    kind: 'huggingface',
    index: '04',
    label: 'Hugging Face',
    description: 'Search public datasets, preview rows and map the columns.',
    datasetKinds: ['chat', 'preference'],
  },
  {
    kind: 'synthetic',
    index: '05',
    label: 'Synthetic',
    description: 'A teacher model invents diverse prompts on a topic and answers them.',
    datasetKinds: ['chat'],
  },
  {
    kind: 'urls',
    index: '06',
    label: 'Web pages',
    description: 'Fetch pages, extract the text and turn it into Q&A pairs.',
    datasetKinds: ['chat'],
  },
  {
    kind: 'upload',
    index: '07',
    label: 'Upload JSONL',
    description: 'One example per line in the chat or preference format.',
    datasetKinds: ['chat', 'preference'],
  },
  {
    kind: 'manual',
    index: '08',
    label: 'Manual',
    description: 'Write examples by hand — best for a few high-quality demonstrations.',
    datasetKinds: ['chat', 'preference'],
  },
];

export const DEFAULT_FOLDER_INCLUDE = '**/*.{md,mdx,txt,rst,py,ts,tsx,js,jsx,java,cs,go,rs,cpp,c,h,sql,json,yaml,yml,html,css}';

export function describeSource(src: DatasetSource): string {
  switch (src.kind) {
    case 'folder':
      return `Folder ${src.path} · ${src.include} · ${src.pairsPerChunk} pairs/chunk · ${src.teacherModel}`;
    case 'sessions':
      return `${src.sessionIds.length} chat session${src.sessionIds.length === 1 ? '' : 's'}`;
    case 'claude':
      return `Claude Code chats · ${src.projects.length === 0 ? 'all projects' : `${src.projects.length} project${src.projects.length === 1 ? '' : 's'}`} · ≤ ${src.maxExamples} examples${
        src.sinceDays ? ` · last ${src.sinceDays} days` : ''
      }${src.includeThinking ? ' · with thinking' : ''}`;
    case 'huggingface':
      return `${src.repo}${src.config ? ` (${src.config})` : ''} · ${src.split} · ≤ ${src.maxRows} rows`;
    case 'synthetic':
      return `Synthetic · ${src.count} × “${src.topic.length > 60 ? `${src.topic.slice(0, 57)}…` : src.topic}” · ${src.teacherModel}`;
    case 'urls':
      return `${src.urls.length} web page${src.urls.length === 1 ? '' : 's'} · ${src.teacherModel}`;
    case 'upload':
      return `Upload ${src.filename}`;
    case 'manual':
      return 'Manual examples';
    case 'collector':
      return 'Data collector';
  }
}

export function isChatExample(v: unknown): v is ChatExample {
  return validateExample(v, 'chat') === null;
}

export function isPreferenceExample(v: unknown): v is PreferenceExample {
  return validateExample(v, 'preference') === null;
}

/** null when valid, else a short reason. */
export function validateExample(value: unknown, kind: DatasetKind): string | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return 'not a JSON object';
  const obj = value as Record<string, unknown>;
  if (kind === 'preference') {
    for (const key of ['prompt', 'chosen', 'rejected'] as const) {
      if (typeof obj[key] !== 'string' || !(obj[key] as string).trim()) return `"${key}" must be a non-empty string`;
    }
    return null;
  }
  const messages = obj.messages;
  if (!Array.isArray(messages) || messages.length === 0) return '"messages" must be a non-empty array';
  let user = false;
  let assistant = false;
  for (let i = 0; i < messages.length; i++) {
    const m = messages[i] as Record<string, unknown> | null;
    if (!m || typeof m !== 'object') return `messages[${i}] is not an object`;
    if (m.role !== 'system' && m.role !== 'user' && m.role !== 'assistant') {
      return `messages[${i}].role must be system, user or assistant`;
    }
    if (typeof m.content !== 'string') return `messages[${i}].content must be a string`;
    if (m.role === 'user') user = true;
    if (m.role === 'assistant') assistant = true;
  }
  if (!user || !assistant) return 'needs at least one user and one assistant message';
  return null;
}

export interface JsonlCheck {
  total: number;
  valid: number;
  errors: { line: number; message: string }[];
  /** normalized JSONL (a JSON array input is converted to one object per line) */
  text: string;
}

export function checkJsonl(input: string, kind: DatasetKind, maxErrors = 20): JsonlCheck {
  let text = input.replace(/^﻿/, '');
  const trimmed = text.trim();
  if (trimmed.startsWith('[')) {
    try {
      const arr = JSON.parse(trimmed) as unknown;
      if (Array.isArray(arr)) text = arr.map((x) => JSON.stringify(x)).join('\n');
    } catch {
      // not a JSON array — validate line by line below
    }
  }
  const lines = text.split(/\r?\n/);
  const errors: JsonlCheck['errors'] = [];
  let total = 0;
  let valid = 0;
  lines.forEach((raw, i) => {
    const line = raw.trim();
    if (!line) return;
    total++;
    let parsed: unknown;
    try {
      parsed = JSON.parse(line);
    } catch {
      if (errors.length < maxErrors) errors.push({ line: i + 1, message: 'invalid JSON' });
      return;
    }
    const problem = validateExample(parsed, kind);
    if (problem) {
      if (errors.length < maxErrors) errors.push({ line: i + 1, message: problem });
      return;
    }
    valid++;
  });
  return { total, valid, errors, text: lines.filter((l) => l.trim()).join('\n') };
}

export interface ExamplePreview {
  prompt: string;
  response: string;
  /** system prompt (chat) or rejected answer (preference) */
  extra: string | null;
  turns: number;
}

export function examplePreview(ex: ChatExample | PreferenceExample): ExamplePreview {
  if ('messages' in ex && Array.isArray(ex.messages)) {
    const system = ex.messages.find((m) => m.role === 'system')?.content ?? null;
    const prompt = ex.messages.find((m) => m.role === 'user')?.content ?? '';
    const assistants = ex.messages.filter((m) => m.role === 'assistant');
    const response = assistants[assistants.length - 1]?.content ?? '';
    return { prompt, response, extra: system, turns: ex.messages.filter((m) => m.role !== 'system').length };
  }
  const p = ex as PreferenceExample;
  return { prompt: p.prompt ?? '', response: p.chosen ?? '', extra: p.rejected ?? null, turns: 1 };
}

export interface MappingTarget {
  key: string;
  label: string;
  required: boolean;
}

/** Mapping is target field → dataset column (e.g. { prompt: 'question', response: 'answer' }). */
export function mappingTargets(kind: DatasetKind): MappingTarget[] {
  if (kind === 'preference') {
    return [
      { key: 'prompt', label: 'Prompt', required: true },
      { key: 'chosen', label: 'Chosen answer', required: true },
      { key: 'rejected', label: 'Rejected answer', required: true },
    ];
  }
  return [
    { key: 'prompt', label: 'Prompt / instruction', required: true },
    { key: 'input', label: 'Extra input (appended)', required: false },
    { key: 'response', label: 'Response', required: true },
    { key: 'system', label: 'System prompt', required: false },
  ];
}

const COLUMN_CANDIDATES: Record<string, string[]> = {
  prompt: ['prompt', 'instruction', 'question', 'query', 'problem', 'input', 'user'],
  input: ['input', 'context'],
  response: ['response', 'output', 'answer', 'completion', 'solution', 'target', 'assistant'],
  system: ['system', 'system_prompt'],
  chosen: ['chosen', 'preferred', 'better', 'response_chosen'],
  rejected: ['rejected', 'dispreferred', 'worse', 'response_rejected'],
};

export function guessMapping(columns: string[], kind: DatasetKind): Record<string, string> {
  const mapping: Record<string, string> = {};
  const used = new Set<string>();
  const lower = columns.map((c) => c.toLowerCase());
  for (const target of mappingTargets(kind)) {
    const candidates = COLUMN_CANDIDATES[target.key] ?? [];
    let found: string | undefined;
    for (const cand of candidates) {
      const idx = lower.findIndex((c, i) => c === cand && !used.has(columns[i]));
      if (idx >= 0) {
        found = columns[idx];
        break;
      }
    }
    if (!found) {
      for (const cand of candidates) {
        const idx = lower.findIndex((c, i) => c.includes(cand) && !used.has(columns[i]));
        if (idx >= 0) {
          found = columns[idx];
          break;
        }
      }
    }
    if (found) {
      mapping[target.key] = found;
      used.add(found);
    }
  }
  return mapping;
}

export function mappingComplete(mapping: Record<string, string>, kind: DatasetKind): boolean {
  return mappingTargets(kind).every((t) => !t.required || !!mapping[t.key]);
}

/** Compare prompts: separated by lines containing only "---", otherwise one prompt per line. */
export function parsePromptList(text: string): string[] {
  const normalized = text.replace(/\r\n?/g, '\n');
  if (/^[ \t]*---[ \t]*$/m.test(normalized)) {
    return normalized
      .split(/^[ \t]*---[ \t]*$/m)
      .map((s) => s.trim())
      .filter(Boolean);
  }
  return normalized
    .split('\n')
    .map((s) => s.trim())
    .filter(Boolean);
}

/** Mean score per model across compare results (null when no scores). */
export function compareAverages(results: { outputs: { model: string; score: number | null }[] }[], models: string[]): Record<string, number | null> {
  const out: Record<string, number | null> = {};
  for (const model of models) {
    const scores = results
      .map((r) => r.outputs.find((o) => o.model === model)?.score)
      .filter((s): s is number => typeof s === 'number' && Number.isFinite(s));
    out[model] = scores.length > 0 ? scores.reduce((a, b) => a + b, 0) / scores.length : null;
  }
  return out;
}

// ───────────────────────────── logs ─────────────────────────────

const ANSI_RE = /\[[0-9;?]*[ -/]*[@-~]|\][^]*(?:|\\)/g;

/**
 * Terminal-ish output → readable text: strips ANSI escapes and resolves carriage returns the way a terminal would
 * (progress bars that redraw a line keep only their latest state). CRLF counts as a plain newline.
 */
export function cleanLogText(text: string): string {
  if (!text) return '';
  const noAnsi = text.replace(ANSI_RE, '').replace(/\r\n/g, '\n');
  if (!noAnsi.includes('\r')) return noAnsi;
  return noAnsi
    .split('\n')
    .map((line) => {
      if (!line.includes('\r')) return line;
      const parts = line.split('\r');
      for (let i = parts.length - 1; i >= 0; i--) if (parts[i]) return parts[i];
      return '';
    })
    .join('\n');
}
