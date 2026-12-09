/**
 * "Will this model run well here?" — pure rules, no I/O, so they can be tested without a GPU.
 *
 * A model's weights go into video memory first. Whatever does not fit spills into system RAM, which works but is much
 * slower. Two margins keep the estimate honest: a model also needs room for its context cache, and Windows and other
 * programs keep part of both memories.
 */

export type ModelFit = 'fast' | 'slow' | 'too-big' | 'cloud' | 'unknown';

/** Memory a model needs on top of its weights (context cache and runtime), in GB. */
const OVERHEAD_GB = 1.5;
/** Share of video memory the weights may use. */
const VRAM_USABLE = 0.9;
/** Share of system RAM that may hold the part that does not fit on the GPU. */
const RAM_USABLE = 0.6;

export interface FitInput {
  /** Size of the downloaded model in GB, or null when unknown. */
  sizeGb: number | null;
  /** Served by ollama.com instead of this PC. */
  remote: boolean;
  /** Usable video memory in GB; null or 0 when there is no discrete GPU. */
  vramGb: number | null;
  ramGb: number;
}

export function rateModelFit(input: FitInput): ModelFit {
  if (input.remote) return 'cloud';
  if (input.sizeGb === null || input.sizeGb <= 0) return 'unknown';
  const need = input.sizeGb + OVERHEAD_GB;
  const vram = (input.vramGb ?? 0) * VRAM_USABLE;
  if (need <= vram) return 'fast';
  if (need <= vram + input.ramGb * RAM_USABLE) return 'slow';
  return 'too-big';
}

export interface CuratedModel {
  /** Ollama tag to pull, e.g. "qwen3:8b" */
  name: string;
  /** What it is good at, in plain words */
  purpose: string;
  /** Approximate download size in GB — check with `ollama show` before relying on it */
  approxSizeGb: number;
  /** Other names Ollama uses for the same model, e.g. gpt-oss:latest is the 20b model */
  aliases?: readonly string[];
}

/**
 * Starter models the setup page can suggest. Sizes are approximate downloads; the fit is judged against the real PC.
 * Keep this short: every entry is something a new user will be asked to download.
 */
export const CURATED_MODELS: readonly CuratedModel[] = [
  { name: 'gemma3:4b', purpose: 'Small and quick chat; runs on almost any PC', approxSizeGb: 3.3 },
  { name: 'qwen3:8b', purpose: 'Good all-round chat and coding', approxSizeGb: 5.2 },
  { name: 'qwen3:14b', purpose: 'Stronger reasoning and coding', approxSizeGb: 9.3 },
  { name: 'gpt-oss:20b', purpose: 'Large model for hard coding and reasoning tasks', approxSizeGb: 13, aliases: ['gpt-oss:latest'] },
];

export interface CuratedRecommendation extends CuratedModel {
  fit: ModelFit;
  installed: boolean;
}

/**
 * Suggestions for this PC: every curated model with its fit, the largest one that runs fully on the GPU first.
 * Installed models are marked so the page can say "already have it".
 */
export function recommendCurated(opts: { vramGb: number | null; ramGb: number; installed: ReadonlySet<string> }): CuratedRecommendation[] {
  const rows = CURATED_MODELS.map((m) => ({
    ...m,
    fit: rateModelFit({ sizeGb: m.approxSizeGb, remote: false, vramGb: opts.vramGb, ramGb: opts.ramGb }),
    installed: [m.name, `${m.name}:latest`, ...(m.aliases ?? [])].some((n) => opts.installed.has(n)),
  }));
  const rank: Record<ModelFit, number> = { fast: 0, slow: 1, 'too-big': 2, cloud: 3, unknown: 4 };
  return rows.sort((a, b) => rank[a.fit] - rank[b.fit] || b.approxSizeGb - a.approxSizeGb);
}
