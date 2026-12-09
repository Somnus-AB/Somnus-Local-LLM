import os from 'node:os';
import type { ModelInfo } from '../../shared/protocol';
import type { BaseModelCatalog, BaseModelOption } from '../../shared/training';
import { findCachedSnapshot, formatGb, selectDownloadFiles } from './download';
import { HfError, type HfClient } from './hf';
import { isPlainObject, mapLimit, readJsonSync, round1, writeJson } from './util';

/**
 * Base models for LoRA / RL (SPEC-PHASE3.md §9.2): a curated list of small Hugging Face models verified against the
 * Hub at runtime (exists, gated, size — cached 24 h), VRAM fit estimates, matching of installed Ollama models,
 * explanations for models that can't be fine-tuned, teacher suggestions and the automatic recommendation.
 */

export interface CuratedBaseModel {
  id: string;
  label: string;
  family: string;
  /** nominal size, used until the Hub reports the safetensors parameter count */
  paramsB: number;
  contextLength: number | null;
  license: string;
  gated: boolean;
  recommended: boolean;
  strengths: string;
}

export const CURATED_BASE_MODELS: readonly CuratedBaseModel[] = [
  { id: 'Qwen/Qwen3-0.6B', label: 'Qwen3 0.6B', family: 'qwen3', paramsB: 0.6, contextLength: 32768, license: 'apache-2.0', gated: false, recommended: true, strengths: 'tiny and fast — quick experiments, even on the CPU' },
  { id: 'Qwen/Qwen3-1.7B', label: 'Qwen3 1.7B', family: 'qwen3', paramsB: 1.7, contextLength: 32768, license: 'apache-2.0', gated: false, recommended: true, strengths: 'great quality for its size, fast training rounds' },
  { id: 'Qwen/Qwen3-4B', label: 'Qwen3 4B', family: 'qwen3', paramsB: 4, contextLength: 32768, license: 'apache-2.0', gated: false, recommended: true, strengths: 'strongest small general model — reasoning, multilingual' },
  { id: 'Qwen/Qwen2.5-0.5B-Instruct', label: 'Qwen2.5 0.5B Instruct', family: 'qwen2', paramsB: 0.5, contextLength: 32768, license: 'apache-2.0', gated: false, recommended: false, strengths: 'smallest instruct model — smoke tests and CPU training' },
  { id: 'Qwen/Qwen2.5-1.5B-Instruct', label: 'Qwen2.5 1.5B Instruct', family: 'qwen2', paramsB: 1.5, contextLength: 32768, license: 'apache-2.0', gated: false, recommended: true, strengths: 'reliable instruct model, easy to fine-tune' },
  { id: 'Qwen/Qwen2.5-3B-Instruct', label: 'Qwen2.5 3B Instruct', family: 'qwen2', paramsB: 3.1, contextLength: 32768, license: 'qwen-research', gated: false, recommended: true, strengths: 'strong general instruct model' },
  { id: 'Qwen/Qwen2.5-Coder-1.5B-Instruct', label: 'Qwen2.5 Coder 1.5B', family: 'qwen2', paramsB: 1.5, contextLength: 32768, license: 'apache-2.0', gated: false, recommended: false, strengths: 'code-specialized — best start for programming skills' },
  { id: 'HuggingFaceTB/SmolLM3-3B', label: 'SmolLM3 3B', family: 'smollm3', paramsB: 3.1, contextLength: 65536, license: 'apache-2.0', gated: false, recommended: true, strengths: 'fully open 3B with long context and reasoning' },
  { id: 'HuggingFaceTB/SmolLM2-1.7B-Instruct', label: 'SmolLM2 1.7B Instruct', family: 'llama', paramsB: 1.7, contextLength: 8192, license: 'apache-2.0', gated: false, recommended: false, strengths: 'Llama architecture — imports into Ollama directly' },
  { id: 'microsoft/Phi-4-mini-instruct', label: 'Phi-4 mini', family: 'phi3', paramsB: 3.8, contextLength: 131072, license: 'mit', gated: false, recommended: true, strengths: 'strong reasoning and math for its size' },
  { id: 'meta-llama/Llama-3.2-1B-Instruct', label: 'Llama 3.2 1B Instruct', family: 'llama', paramsB: 1.2, contextLength: 131072, license: 'llama3.2', gated: true, recommended: false, strengths: 'small Llama 3.2 — imports into Ollama directly' },
  { id: 'meta-llama/Llama-3.2-3B-Instruct', label: 'Llama 3.2 3B Instruct', family: 'llama', paramsB: 3.2, contextLength: 131072, license: 'llama3.2', gated: true, recommended: true, strengths: 'popular all-rounder — imports into Ollama directly' },
  { id: 'google/gemma-3-1b-it', label: 'Gemma 3 1B', family: 'gemma3', paramsB: 1, contextLength: 32768, license: 'gemma', gated: true, recommended: false, strengths: 'small Gemma 3 text model' },
  { id: 'google/gemma-3-4b-it', label: 'Gemma 3 4B', family: 'gemma3', paramsB: 4.3, contextLength: 131072, license: 'gemma', gated: true, recommended: false, strengths: 'Gemma 3 4B (image + text checkpoint; the text model is fine-tuned)' },
];

/**
 * VRAM estimate for bf16 LoRA at sequence length 2048, batch 1, gradient checkpointing:
 * weights 2 GB per billion parameters (bf16) + ~0.8 GB per billion for LoRA gradients, optimizer states and
 * activations + 2 GB for the CUDA/ROCm context and allocator fragmentation.
 */
export function estimateLoraVramGb(paramsB: number): number {
  return round1(paramsB * 2 + paramsB * 0.8 + 2);
}

/** "8.2B" / "756b" / "360M" (Ollama details.parameter_size), else a size tag in the name ("qwen3:1.7b"). */
export function parseOllamaParamsB(model: Pick<ModelInfo, 'parameterSize' | 'name'>): number | null {
  const parse = (text: string): number | null => {
    const m = /(\d+(?:\.\d+)?)\s*([bm])\b/i.exec(text.trim());
    if (!m) return null;
    const n = Number(m[1]);
    if (!Number.isFinite(n) || n <= 0) return null;
    return m[2].toLowerCase() === 'm' ? n / 1000 : n;
  };
  return parse(model.parameterSize ?? '') ?? parse(model.name.split(':')[1] ?? '');
}

function nameParts(name: string): { base: string; tag: string } {
  const lower = name.toLowerCase();
  const [repo, tag = 'latest'] = lower.split(':');
  return { base: repo.split('/').pop() ?? repo, tag };
}

const VISION_NAME = /llava|bakllava|moondream|minicpm-v|(?:^|[-_.\d])vl(?:$|[-_.:\d])|vision/i;
const LEGACY_NAME = /mixtral|llama2|codellama|vicuna|orca|wizard|dolphin|falcon|starcoder(?!2)|zephyr/i;

const INSTALLED_MATCHES: { base: RegExp; sizes: [number, string][] }[] = [
  { base: /^qwen3$/, sizes: [[0.6, 'Qwen/Qwen3-0.6B'], [1.7, 'Qwen/Qwen3-1.7B'], [4, 'Qwen/Qwen3-4B']] },
  { base: /^qwen2\.5(?:-instruct)?$/, sizes: [[0.5, 'Qwen/Qwen2.5-0.5B-Instruct'], [1.5, 'Qwen/Qwen2.5-1.5B-Instruct'], [3, 'Qwen/Qwen2.5-3B-Instruct']] },
  { base: /^qwen2\.5-coder$/, sizes: [[1.5, 'Qwen/Qwen2.5-Coder-1.5B-Instruct']] },
  { base: /^smollm2$/, sizes: [[1.7, 'HuggingFaceTB/SmolLM2-1.7B-Instruct']] },
  { base: /^smollm3$/, sizes: [[3, 'HuggingFaceTB/SmolLM3-3B']] },
  { base: /^phi4-mini$/, sizes: [[3.8, 'microsoft/Phi-4-mini-instruct']] },
  { base: /^llama3\.2$/, sizes: [[1, 'meta-llama/Llama-3.2-1B-Instruct'], [3, 'meta-llama/Llama-3.2-3B-Instruct']] },
  { base: /^gemma3$/, sizes: [[1, 'google/gemma-3-1b-it'], [4, 'google/gemma-3-4b-it']] },
];

/** Closest trainable alternative for an installed model that can't be fine-tuned. */
export function suggestAlternative(base: string, vision: boolean): string {
  if (vision) return 'Qwen/Qwen2.5-3B-Instruct';
  if (/coder|code/.test(base)) return 'Qwen/Qwen2.5-Coder-1.5B-Instruct';
  if (/^llama|^hermes|^mistral|^mixtral|^dolphin/.test(base)) return 'meta-llama/Llama-3.2-3B-Instruct';
  if (/^gemma/.test(base)) return 'google/gemma-3-4b-it';
  if (/^qwen2/.test(base)) return 'Qwen/Qwen2.5-3B-Instruct';
  if (/^phi/.test(base)) return 'microsoft/Phi-4-mini-instruct';
  if (/^smollm/.test(base)) return 'HuggingFaceTB/SmolLM3-3B';
  return 'Qwen/Qwen3-4B';
}

export type InstalledClassification =
  | { kind: 'match'; id: string }
  | { kind: 'not_trainable'; reason: string; suggestedId: string }
  | { kind: 'teacher_only' }
  | { kind: 'ignore' };

/** Parameters above which a model is only useful as a teacher / judge. */
export const TEACHER_ONLY_PARAMS_B = 14;

export function classifyInstalledModel(model: ModelInfo, vramGb: number | null): InstalledClassification {
  if (!model.capabilities.completion) return { kind: 'ignore' };
  if (model.isCloud) return { kind: 'teacher_only' };
  const { base, tag } = nameParts(model.name);
  const params = parseOllamaParamsB(model);
  // Curated matches first: Ollama reports e.g. gemma3:4b as vision-capable, but its text model is trainable.
  const size = parseOllamaParamsB({ parameterSize: /^\d+(\.\d+)?[bm]$/.test(tag) ? tag : '', name: '' }) ?? params;
  for (const rule of INSTALLED_MATCHES) {
    if (!rule.base.test(base) || size === null) continue;
    let best: [number, string] | null = null;
    for (const entry of rule.sizes) if (!best || Math.abs(entry[0] - size) < Math.abs(best[0] - size)) best = entry;
    if (best && Math.abs(best[0] - size) <= best[0] * 0.3) return { kind: 'match', id: best[1] };
  }
  const vision = model.capabilities.vision || VISION_NAME.test(base);
  if (vision) {
    return { kind: 'not_trainable', reason: 'Vision (image + text) model — only text models can be fine-tuned here.', suggestedId: suggestAlternative(base, true) };
  }
  if (params === null) {
    return { kind: 'not_trainable', reason: 'Unknown model size and no matching base model in the curated list.', suggestedId: suggestAlternative(base, false) };
  }
  const est = estimateLoraVramGb(params);
  if (params > TEACHER_ONLY_PARAMS_B || (vramGb !== null && est > 2 * vramGb)) return { kind: 'teacher_only' };
  const suggestedId = suggestAlternative(base, false);
  const budget = vramGb !== null ? vramGb * 0.8 : 16;
  if (est > budget) {
    return {
      kind: 'not_trainable',
      reason: `Too large for LoRA training${vramGb !== null ? ` in ${Math.round(vramGb)} GB of VRAM` : ''} (a ${round1(params)}B model needs about ${est} GB).`,
      suggestedId,
    };
  }
  return { kind: 'not_trainable', reason: 'No matching Hugging Face base model in the curated list.', suggestedId };
}

/**
 * Best teachers / judges among installed models: capable (≥ 7B, or cloud) models, largest first — local models that
 * fit in RAM + VRAM before cloud models (data stays on the machine and calls are fast), older model generations
 * after current ones, and models too large to run comfortably last. Falls back to the largest models when none
 * reach 7B.
 */
export function rankTeachers(models: ModelInfo[], opts: { ramGb: number; vramGb: number | null }): string[] {
  const capable = models.filter((m) => m.capabilities.completion && !/embed/i.test(m.name));
  const memory = (opts.ramGb + (opts.vramGb ?? 0)) * 0.75;
  const scored = capable.map((m) => {
    const params = parseOllamaParamsB(m) ?? 0;
    const tier = m.isCloud ? 1 : m.sizeBytes / 1024 ** 3 <= memory ? 0 : 2;
    return { name: m.name, params, tier, legacy: LEGACY_NAME.test(m.name) ? 1 : 0, cloud: m.isCloud };
  });
  const strong = scored.filter((s) => s.cloud || s.params >= 7);
  const list = strong.length > 0 ? strong : scored;
  list.sort((a, b) => a.tier - b.tier || a.legacy - b.legacy || b.params - a.params || a.name.localeCompare(b.name));
  return list.map((s) => s.name);
}

/** Largest recommended, ungated option with loraVramGb ≤ 0.8 × VRAM (no GPU: the largest ≤ 1B for CPU training). */
export function pickRecommendedId(options: BaseModelOption[], vramGb: number | null): string | null {
  const pool = options.filter((o) => o.recommended && !o.gated);
  const fitting = vramGb !== null && vramGb > 0 ? pool.filter((o) => o.loraVramGb <= 0.8 * vramGb) : pool.filter((o) => o.paramsB <= 1);
  fitting.sort((a, b) => b.paramsB - a.paramsB || a.id.localeCompare(b.id));
  return fitting[0]?.id ?? null;
}

// ───────────────────────────── verification cache ─────────────────────────────

export interface VerifiedBaseModel {
  id: string;
  exists: boolean;
  gated: boolean | null;
  paramsB: number | null;
  license: string | null;
  downloadBytes: number | null;
  modelType: string | null;
  checkedAt: number;
  /** set when the Hub could not be asked (the curated data is used) */
  error: string | null;
}

export const BASE_MODEL_CACHE_TTL_MS = 24 * 60 * 60 * 1000;
const RETRY_AFTER_ERROR_MS = 10 * 60 * 1000;

export interface BaseModelCatalogOptions {
  hf: HfClient;
  listModels(): Promise<ModelInfo[]>;
  getVramGb(): Promise<number | null>;
  /** HF_HOME (to report `downloaded`) */
  hfHome: string;
  /** persisted verification cache; null = memory only */
  cacheFile: string | null;
  ttlMs?: number;
  ramGb?: number;
  now?(): number;
}

export class BaseModelCatalogService {
  private readonly verified = new Map<string, VerifiedBaseModel>();
  private verifying: Promise<void> | null = null;

  constructor(private readonly opts: BaseModelCatalogOptions) {
    const saved = opts.cacheFile ? readJsonSync<{ entries?: unknown }>(opts.cacheFile) : null;
    if (saved && Array.isArray(saved.entries)) {
      for (const e of saved.entries) {
        if (isPlainObject(e) && typeof e.id === 'string' && typeof e.checkedAt === 'number' && typeof e.exists === 'boolean') {
          this.verified.set(e.id, e as unknown as VerifiedBaseModel);
        }
      }
    }
  }

  private now(): number {
    return this.opts.now?.() ?? Date.now();
  }

  private isFresh(entry: VerifiedBaseModel | undefined): boolean {
    if (!entry) return false;
    const age = this.now() - entry.checkedAt;
    return entry.error ? age < RETRY_AFTER_ERROR_MS : age < (this.opts.ttlMs ?? BASE_MODEL_CACHE_TTL_MS);
  }

  /** Verifies stale entries against the Hub (4 in parallel); concurrent callers share one run. */
  verify(force = false): Promise<void> {
    if (this.verifying) return this.verifying;
    const stale = CURATED_BASE_MODELS.filter((c) => force || !this.isFresh(this.verified.get(c.id)));
    if (stale.length === 0) return Promise.resolve();
    this.verifying = (async () => {
      await mapLimit(stale, 4, async (c) => {
        try {
          const info = await this.opts.hf.modelInfo(c.id);
          const files = selectDownloadFiles(info.siblings);
          const bytes = files.reduce((n, f) => n + (f.size ?? 0), 0);
          this.verified.set(c.id, {
            id: c.id,
            exists: true,
            gated: info.gated,
            paramsB: info.paramsB,
            license: info.license,
            downloadBytes: bytes > 0 ? bytes : null,
            modelType: info.modelType,
            checkedAt: this.now(),
            error: null,
          });
        } catch (err) {
          if (err instanceof HfError && (err.status === 404 || err.status === 401)) {
            this.verified.set(c.id, { id: c.id, exists: false, gated: null, paramsB: null, license: null, downloadBytes: null, modelType: null, checkedAt: this.now(), error: null });
            return;
          }
          const previous = this.verified.get(c.id);
          this.verified.set(c.id, {
            ...(previous ?? { id: c.id, exists: true, gated: null, paramsB: null, license: null, downloadBytes: null, modelType: null }),
            checkedAt: this.now(),
            error: (err as Error).message || 'Hugging Face is unreachable',
          });
        }
      });
      if (this.opts.cacheFile) {
        await writeJson(this.opts.cacheFile, { entries: [...this.verified.values()] }).catch(() => {});
      }
    })().finally(() => {
      this.verifying = null;
    });
    return this.verifying;
  }

  async catalog(opts: { refresh?: boolean } = {}): Promise<BaseModelCatalog> {
    const [models, vramGb] = await Promise.all([
      this.opts.listModels().catch(() => [] as ModelInfo[]),
      this.opts.getVramGb().catch(() => null),
      this.verify(opts.refresh === true),
    ]);
    const matches = new Map<string, string>();
    const classified = models.map((m) => ({ model: m, c: classifyInstalledModel(m, vramGb) }));
    for (const { model, c } of classified) if (c.kind === 'match' && !matches.has(c.id)) matches.set(c.id, model.name);

    const options: BaseModelOption[] = [];
    for (const curated of CURATED_BASE_MODELS) {
      const v = this.verified.get(curated.id);
      if (v && !v.exists) continue;
      const paramsB = Math.round((v?.paramsB ?? curated.paramsB) * 100) / 100;
      const loraVramGb = estimateLoraVramGb(paramsB);
      const gated = v?.gated ?? curated.gated;
      const fitsGpu = vramGb !== null && vramGb > 0 ? loraVramGb <= vramGb : null;
      const notes = [
        v?.downloadBytes ? `${formatGb(v.downloadBytes)} GB download` : null,
        curated.strengths,
        gated ? 'needs a Hugging Face token (Settings)' : null,
        fitsGpu === false ? `needs ~${loraVramGb} GB VRAM, you have ${round1(vramGb!)} GB` : null,
        v?.error ? 'not verified — Hugging Face was unreachable' : null,
      ].filter((n): n is string => !!n);
      options.push({
        id: curated.id,
        label: curated.label,
        family: curated.family,
        paramsB,
        contextLength: curated.contextLength,
        loraVramGb,
        fitsGpu,
        gated,
        license: v?.license ?? curated.license,
        installedOllamaMatch: matches.get(curated.id) ?? null,
        recommended: curated.recommended,
        downloaded: findCachedSnapshot(this.opts.hfHome, curated.id) !== null,
        notes: notes.join(' · '),
      });
    }
    const recommendedId = pickRecommendedId(options, vramGb);
    const available = new Set(options.map((o) => o.id));
    const notTrainable = classified
      .filter((x): x is { model: ModelInfo; c: Extract<InstalledClassification, { kind: 'not_trainable' }> } => x.c.kind === 'not_trainable')
      .map(({ model, c }) => ({ ollamaModel: model.name, reason: c.reason, suggestedId: available.has(c.suggestedId) ? c.suggestedId : recommendedId }));
    const suggestedTeachers = rankTeachers(models, { ramGb: this.opts.ramGb ?? os.totalmem() / 1024 ** 3, vramGb });
    return { gpuMemoryGb: vramGb, recommendedId, options, notTrainable, suggestedTeachers };
  }

  /** `"auto"` → the recommended base model id. */
  async resolveAuto(): Promise<{ id: string; option: BaseModelOption; vramGb: number | null }> {
    const catalog = await this.catalog();
    const option = catalog.options.find((o) => o.id === catalog.recommendedId);
    if (!option) {
      throw new Error(
        catalog.gpuMemoryGb
          ? `No recommended base model fits in ${round1(catalog.gpuMemoryGb)} GB of VRAM. Choose a base model manually.`
          : 'No recommended base model is available. Choose a base model manually.',
      );
    }
    return { id: option.id, option, vramGb: catalog.gpuMemoryGb };
  }

  async suggestTeachers(): Promise<string[]> {
    const [models, vramGb] = await Promise.all([this.opts.listModels().catch(() => [] as ModelInfo[]), this.opts.getVramGb().catch(() => null)]);
    return rankTeachers(models, { ramGb: this.opts.ramGb ?? os.totalmem() / 1024 ** 3, vramGb });
  }
}
