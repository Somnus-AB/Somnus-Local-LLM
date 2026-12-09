import os from 'node:os';
import fs from 'node:fs/promises';
import type { ModelInfo, OllamaStatus } from '../../shared/protocol';
import type { SystemGpu } from '../training/env';
import { detectSystemGpu } from '../training/env';
import { rateModelFit, recommendCurated, type CuratedRecommendation, type ModelFit } from './fit';

/** What the "This PC" page shows. Plain numbers and words only, so the page can explain them. */
export interface SystemProfile {
  cpu: { name: string; threads: number };
  ramGb: number;
  gpu: SystemGpu | null;
  /** Free space on the drive that holds the Somnus data folder, in GB; null when unknown. */
  diskFreeGb: number | null;
  ollama: { running: boolean; url: string; version: string | null; error: string | null };
  models: { name: string; sizeGb: number | null; parameterSize: string; quantization: string; fit: ModelFit }[];
  recommended: CuratedRecommendation[];
  /** One plain sentence about the whole PC, for the top of the page. */
  summary: string;
}

export interface ProfileInputs {
  dataDir: string;
  ollama: OllamaStatus;
  models: ModelInfo[];
  gpu: SystemGpu | null;
  /** Total memory in GB; defaults to this machine (tests pass another machine's) */
  ramGb?: number;
}

const GB = 1024 ** 3;
/** Model sizes in decimal GB, the unit ollama.com and `ollama list` show. Memory and disk stay in binary GB like Windows. */
export const MODEL_GB = 1e9;

/** Usable video memory for fit checks: the GPU's memory, or 0 for integrated graphics. */
function vramFor(gpu: SystemGpu | null): number | null {
  if (!gpu || gpu.integrated) return null;
  return gpu.memoryGb;
}

/**
 * System memory a model can spill into. On Apple Silicon the GPU share already comes out of the same memory, so only
 * the rest counts; elsewhere the GPU has its own.
 */
function spillRamFor(gpu: SystemGpu | null, ramGb: number): number {
  return gpu?.vendor === 'apple' ? Math.max(0, ramGb - (gpu.memoryGb ?? 0)) : ramGb;
}

function describeGpu(gpu: SystemGpu | null): string {
  if (!gpu || gpu.integrated || !gpu.memoryGb) return 'no dedicated graphics card, so models run on the processor';
  if (gpu.vendor === 'apple') return `${gpu.name}, whose graphics can use about ${gpu.memoryGb} GB of the shared memory`;
  return `${gpu.name} with ${gpu.memoryGb} GB of video memory`;
}

export function summarize(p: { gpu: SystemGpu | null; ramGb: number; ollama: { running: boolean }; models: { fit: ModelFit }[] }): string {
  const gpuPart = describeGpu(p.gpu);
  const fast = p.models.filter((m) => m.fit === 'fast').length;
  const modelPart = !p.ollama.running
    ? 'Ollama is not running, so no models can be used yet.'
    : p.models.length === 0
      ? 'Ollama is running but no models are installed yet.'
      : `${fast} of ${p.models.length} installed models will run fully on the graphics card.`;
  return `This PC has ${Math.round(p.ramGb)} GB of RAM and ${gpuPart}. ${modelPart}`;
}

/** Turns gathered facts into the page's view: fit for each model and suggestions for this PC. */
export async function buildSystemProfile(input: ProfileInputs): Promise<SystemProfile> {
  const ramGb = Math.round(((input.ramGb ?? os.totalmem() / GB)) * 10) / 10;
  const vramGb = vramFor(input.gpu);
  const cpus = os.cpus();
  const models = input.models.map((m) => {
    const sizeGb = m.sizeBytes > 0 ? Math.round((m.sizeBytes / MODEL_GB) * 10) / 10 : null;
    return {
      name: m.name,
      sizeGb,
      parameterSize: m.parameterSize,
      quantization: m.quantization,
      fit: rateModelFit({ sizeGb, remote: m.isCloud, vramGb, ramGb: spillRamFor(input.gpu, ramGb) }),
    };
  });
  const installed = new Set(input.models.map((m) => m.name));
  const recommended = recommendCurated({ vramGb, ramGb: spillRamFor(input.gpu, ramGb), installed });
  const diskFreeGb = await freeDiskGb(input.dataDir);
  return {
    cpu: { name: cpus[0]?.model.trim() || 'Unknown processor', threads: cpus.length },
    ramGb,
    gpu: input.gpu,
    diskFreeGb,
    ollama: { running: input.ollama.ok, url: input.ollama.url, version: input.ollama.version, error: input.ollama.error },
    models,
    recommended,
    summary: summarize({ gpu: input.gpu, ramGb, ollama: { running: input.ollama.ok }, models }),
  };
}

async function freeDiskGb(dir: string): Promise<number | null> {
  try {
    const s = await fs.statfs(dir);
    return Math.round((Number(s.bavail) * Number(s.bsize)) / GB * 10) / 10;
  } catch {
    return null;
  }
}

/** The GPU check starts PowerShell on Windows (a few seconds); the hardware does not change while the app runs. */
const GPU_CACHE_MS = 10 * 60 * 1000;
let gpuCache: { at: number; value: Promise<SystemGpu | null> } | null = null;

function cachedGpu(): Promise<SystemGpu | null> {
  if (!gpuCache || Date.now() - gpuCache.at > GPU_CACHE_MS) {
    gpuCache = { at: Date.now(), value: detectSystemGpu().catch(() => null) };
  }
  return gpuCache.value;
}

/** How a model of `sizeGb` would run on this PC (for models that are not downloaded yet). */
export async function fitForSize(sizeGb: number): Promise<ModelFit> {
  const gpu = await cachedGpu();
  const ramGb = os.totalmem() / GB;
  return rateModelFit({ sizeGb, remote: false, vramGb: vramFor(gpu), ramGb: spillRamFor(gpu, ramGb) });
}

/** Gathers the real facts (Ollama, GPU, disk) and builds the profile. Each part fails on its own. */
export async function gatherSystemProfile(opts: {
  dataDir: string;
  ollamaStatus: () => Promise<OllamaStatus>;
  listModels: () => Promise<ModelInfo[]>;
}): Promise<SystemProfile> {
  const [ollama, models, gpu] = await Promise.all([
    opts.ollamaStatus().catch((err: unknown): OllamaStatus => ({ ok: false, url: '', version: null, error: err instanceof Error ? err.message : String(err) })),
    opts.listModels().catch(() => [] as ModelInfo[]),
    cachedGpu(),
  ]);
  return buildSystemProfile({ dataDir: opts.dataDir, ollama, models, gpu });
}
