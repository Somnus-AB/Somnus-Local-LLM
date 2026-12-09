import type { ModelInfo } from './protocol';

/**
 * "Does this model fit the GPU at this context window?" — shared by the server (fallback builder selection, the
 * chat-first draft's automatic builder pick) and the web (default model of the Code section and the Reinforce forms).
 *
 * Picking by weights alone (`sizeBytes ≤ 0.9 × VRAM`) chose models that spill into system RAM once the KV cache of a
 * 32K–64K window is added: a 16.5 GB model on a 20 GB GPU ran 12 % CPU / 88 % GPU and never finished, while a 12.8 GB
 * model at 64K ran fully on the GPU. So the estimate is
 *
 *     estimated GB = weights (sizeBytes) + KV cache for the context window + MODEL_OVERHEAD_GB
 *
 * and the model "fits" when that is at most GPU_FIT_FACTOR × VRAM.
 *
 * KV cache per token (f16 keys and values): `2 bytes × 2 (K+V) × layers × kvHeads × headDim` when the attention
 * geometry is known from Ollama's /api/show (`ModelInfo.architecture`), otherwise a heuristic by parameter count —
 * these are rough f16 averages of current dense models, deliberately on the conservative side:
 *   ≥ 20B params → 0.12 MB / token (≈ 7.7 GB at 64K)
 *   7–20B        → 0.06 MB / token (≈ 3.8 GB at 64K)
 *   < 7B         → 0.03 MB / token (≈ 1.9 GB at 64K)
 * The window used for the KV estimate is clamped to the model's own maximum context length.
 */

/** VRAM assumed when nothing measured the GPU (a mid-range 20 GB card). */
export const DEFAULT_GPU_MEMORY_GB = 20;
/** A model must fit in this share of the VRAM (the rest is the driver, the display and fragmentation). */
export const GPU_FIT_FACTOR = 0.92;
/** Runtime overhead next to weights and KV cache (compute buffers, the graph) in GB. */
export const MODEL_OVERHEAD_GB = 1.0;
/** Context window preferred for automatically chosen builders: 32K compacts too often when they read big docs. */
export const PREFERRED_BUILDER_CONTEXT_WINDOW = 65536;

const MB = 1024 ** 2;
const GB = 1024 ** 3;

/** KV-cache heuristics by parameter count when the architecture is unknown (bytes per token). */
export const KV_HEURISTIC_BYTES_PER_TOKEN = {
  /** ≥ 20B parameters */
  large: 0.12 * MB,
  /** 7B – 20B parameters */
  medium: 0.06 * MB,
  /** < 7B parameters (or unknown) */
  small: 0.03 * MB,
} as const;

export interface ModelFit {
  fits: boolean;
  /** weights + KV cache + overhead */
  estimatedGb: number;
  weightsGb: number;
  kvGb: number;
  /** GPU_FIT_FACTOR × VRAM */
  budgetGb: number;
  /** the VRAM the estimate was made against (DEFAULT_GPU_MEMORY_GB when unknown) */
  gpuMemoryGb: number;
  /** the window the KV cache was sized for (clamped to the model's maximum) */
  contextWindow: number;
  /** where the KV estimate came from */
  kvSource: 'architecture' | 'heuristic' | 'unknown';
  /** one sentence a user or an operator brief can show */
  reason: string;
}

export interface RankedModel {
  model: ModelInfo;
  fit: ModelFit;
}

export interface ModelRankOptions {
  /** null → DEFAULT_GPU_MEMORY_GB */
  gpuMemoryGb: number | null;
  /** the num_ctx the model would run with */
  contextWindow: number;
  /** model names to leave out (case-insensitive, ":latest" ignored) — e.g. the builder that failed */
  exclude?: readonly string[];
}

/** "27B" → 27, "8.8B" → 8.8, "672M" → 0.672; null when unparseable. */
export function parseParameterCountB(parameterSize: string | null | undefined): number | null {
  const m = /(\d+(?:\.\d+)?)\s*([bBmM])/.exec(parameterSize ?? '');
  if (!m) return null;
  const n = Number(m[1]);
  if (!Number.isFinite(n) || n <= 0) return null;
  return m[2].toLowerCase() === 'm' ? n / 1000 : n;
}

/** Normalized model name for comparisons: lower case, ":latest" dropped. */
export function modelKey(name: string): string {
  return (name ?? '').trim().toLowerCase().replace(/:latest$/, '');
}

export function effectiveGpuMemoryGb(gpuMemoryGb: number | null | undefined): number {
  return typeof gpuMemoryGb === 'number' && Number.isFinite(gpuMemoryGb) && gpuMemoryGb > 0 ? gpuMemoryGb : DEFAULT_GPU_MEMORY_GB;
}

/** Bytes of KV cache per token for `model` and where the number comes from. */
export function kvBytesPerToken(model: Pick<ModelInfo, 'parameterSize' | 'architecture'>): { bytes: number; source: ModelFit['kvSource'] } {
  const a = model.architecture;
  if (a && a.layers > 0 && a.kvHeads > 0 && a.headDim > 0) {
    return { bytes: 2 * 2 * a.layers * a.kvHeads * a.headDim, source: 'architecture' };
  }
  const params = parseParameterCountB(model.parameterSize);
  if (params === null) return { bytes: KV_HEURISTIC_BYTES_PER_TOKEN.small, source: 'unknown' };
  if (params >= 20) return { bytes: KV_HEURISTIC_BYTES_PER_TOKEN.large, source: 'heuristic' };
  if (params >= 7) return { bytes: KV_HEURISTIC_BYTES_PER_TOKEN.medium, source: 'heuristic' };
  return { bytes: KV_HEURISTIC_BYTES_PER_TOKEN.small, source: 'heuristic' };
}

export function formatContextK(tokens: number): string {
  return tokens >= 1024 && tokens % 1024 === 0 ? `${tokens / 1024}K` : String(tokens);
}

const round1 = (n: number) => Math.round(n * 10) / 10;

/** Estimated GPU memory of `model` at `contextWindow` and whether it fits `gpuMemoryGb` (null → 20 GB). */
export function modelFitsGpu(model: ModelInfo, gpuMemoryGb: number | null, contextWindow: number): ModelFit {
  const vram = effectiveGpuMemoryGb(gpuMemoryGb);
  const budgetGb = round1(vram * GPU_FIT_FACTOR);
  const requested = Number.isFinite(contextWindow) && contextWindow > 0 ? Math.floor(contextWindow) : PREFERRED_BUILDER_CONTEXT_WINDOW;
  const window = model.contextLength && model.contextLength > 0 ? Math.min(requested, model.contextLength) : requested;
  const weightsGb = typeof model.sizeBytes === 'number' && model.sizeBytes > 0 ? model.sizeBytes / GB : 0;
  const kv = kvBytesPerToken(model);
  const kvGb = (window * kv.bytes) / GB;
  const estimatedGb = round1(weightsGb + kvGb + MODEL_OVERHEAD_GB);
  const fits = weightsGb > 0 && estimatedGb <= budgetGb;
  const at = formatContextK(window);
  const reason =
    weightsGb === 0
      ? `size of ${model.name} unknown`
      : fits
        ? `fits GPU · est. ${estimatedGb} GB of ${budgetGb} GB at ${at}`
        : `won't fit at ${at} — est. ${estimatedGb} GB of ${budgetGb} GB, runs partly on CPU`;
  return { fits, estimatedGb, weightsGb: round1(weightsGb), kvGb: round1(kvGb), budgetGb, gpuMemoryGb: vram, contextWindow: window, kvSource: kv.source, reason };
}

/** Installed, local, tool-capable, with a known size — the only models an automatic pick considers. */
export function isAutoPickCandidate(m: ModelInfo | null | undefined): m is ModelInfo {
  return (
    !!m &&
    typeof m.name === 'string' &&
    m.name.trim() !== '' &&
    m.capabilities?.tools === true &&
    !m.isCloud &&
    !/:cloud$/i.test(m.name) &&
    typeof m.sizeBytes === 'number' &&
    m.sizeBytes > 0
  );
}

/**
 * Automatic-pick order: models that fit first (largest parameter count first), then the ones that don't (smallest
 * estimate first — the least bad choice when nothing fits). Cloud models, models without tool calling, models of
 * unknown size and the excluded names never appear.
 */
export function rankModelsForGpu(models: readonly ModelInfo[], opts: ModelRankOptions): RankedModel[] {
  const excluded = new Set((opts.exclude ?? []).filter((n) => typeof n === 'string' && n.trim()).map(modelKey));
  const ranked = models
    .filter((m) => isAutoPickCandidate(m) && !excluded.has(modelKey(m.name)))
    .map((model) => ({ model, fit: modelFitsGpu(model, opts.gpuMemoryGb, opts.contextWindow) }));
  const params = (m: ModelInfo) => parseParameterCountB(m.parameterSize) ?? 0;
  ranked.sort((a, b) => {
    if (a.fit.fits !== b.fit.fits) return a.fit.fits ? -1 : 1;
    if (a.fit.fits) {
      return (
        params(b.model) - params(a.model) ||
        b.model.sizeBytes - a.model.sizeBytes ||
        (b.model.contextLength ?? 0) - (a.model.contextLength ?? 0) ||
        a.model.name.localeCompare(b.model.name)
      );
    }
    return a.fit.estimatedGb - b.fit.estimatedGb || a.model.sizeBytes - b.model.sizeBytes || a.model.name.localeCompare(b.model.name);
  });
  return ranked;
}

/** The best automatic pick, or null when no local tool-capable model of known size is installed. */
export function pickModelForGpu(models: readonly ModelInfo[], opts: ModelRankOptions): RankedModel | null {
  return rankModelsForGpu(models, opts)[0] ?? null;
}

/**
 * Context window for a builder that was chosen automatically: at least PREFERRED_BUILDER_CONTEXT_WINDOW (unless the
 * user's default is larger), clamped to what the model supports.
 */
export function preferredBuilderContextWindow(model: Pick<ModelInfo, 'contextLength'> | null, defaultWindow: number): number {
  const base = Number.isFinite(defaultWindow) && defaultWindow > 0 ? Math.floor(defaultWindow) : PREFERRED_BUILDER_CONTEXT_WINDOW;
  const wanted = Math.max(base, PREFERRED_BUILDER_CONTEXT_WINDOW);
  return model?.contextLength && model.contextLength > 0 ? Math.min(wanted, model.contextLength) : wanted;
}
