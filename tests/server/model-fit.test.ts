import { describe, expect, it } from 'vitest';
import type { ModelInfo } from '../../src/shared/protocol';
import {
  DEFAULT_GPU_MEMORY_GB,
  GPU_FIT_FACTOR,
  KV_HEURISTIC_BYTES_PER_TOKEN,
  MODEL_OVERHEAD_GB,
  PREFERRED_BUILDER_CONTEXT_WINDOW,
  kvBytesPerToken,
  modelFitsGpu,
  parseParameterCountB,
  pickModelForGpu,
  preferredBuilderContextWindow,
  rankModelsForGpu,
} from '../../src/shared/modelFit';
import { fallbackSwitchNote, selectFallbackModel } from '../../src/server/reinforce/autopilot';

/**
 * GPU fit of a model at a context window (shared/modelFit.ts): weights + KV cache + 1 GB overhead ≤ 0.92 × VRAM.
 * The list below is the user's real machine (AMD RX 7900 XT, 20 GB): qwen3.8 (16.5 GB) at 32K ran 12 % CPU /
 * 88 % GPU and never finished; gpt-oss (12.8 GB) at 64K ran fully on the GPU.
 */

const GB = 1024 ** 3;

function model(name: string, gb: number, parameterSize: string, extra: Partial<ModelInfo> = {}): ModelInfo {
  return {
    name,
    family: 'fake',
    parameterSize,
    quantization: 'Q4_K_M',
    sizeBytes: Math.round(gb * GB),
    contextLength: 262144,
    capabilities: { completion: true, tools: true, thinking: true, vision: false },
    isCloud: false,
    modifiedAt: '',
    supportedEfforts: ['off', 'low', 'medium', 'high'],
    ...extra,
  };
}

const NO_THINK = { completion: true, tools: true, thinking: false, vision: false };

/** The user's installed models as `GET /api/models` reports them (gpt-oss with its /api/show attention geometry). */
const USER_MODELS: ModelInfo[] = [
  model('qwen3.8:latest', 16.5, '27B', { contextLength: 262144 }),
  model('gpt-oss:latest', 12.8, '20.9B', { contextLength: 131072, architecture: { layers: 24, kvHeads: 8, headDim: 64 }, supportedEfforts: ['low', 'medium', 'high'] }),
  model('qwen3.6:latest', 22.3, '36B'),
  model('qwen3-vl:latest', 5.7, '8.8B', { capabilities: { completion: true, tools: true, thinking: true, vision: true } }),
  model('gemma4:latest', 8.9, '8B', { contextLength: 131072 }),
  model('llama3.1:latest', 4.6, '8B', { contextLength: 131072, capabilities: NO_THINK, supportedEfforts: [] }),
  model('qwen3.5:122b', 75.8, '122B'),
  model('glm-5.2:cloud', 0, '744B', { isCloud: true }),
];

describe('modelFitsGpu — the estimate', () => {
  it('parses parameter counts', () => {
    expect(parseParameterCountB('27B')).toBe(27);
    expect(parseParameterCountB('8.8B')).toBe(8.8);
    expect(parseParameterCountB('20.9B')).toBe(20.9);
    expect(parseParameterCountB('672M')).toBeCloseTo(0.672);
    expect(parseParameterCountB('')).toBeNull();
    expect(parseParameterCountB(undefined)).toBeNull();
  });

  it('sizes the KV cache from the architecture when known, else by the documented heuristics', () => {
    // gpt-oss: 2 bytes × 2 (K+V) × 24 layers × 8 kv heads × 64 head dim
    expect(kvBytesPerToken({ parameterSize: '20.9B', architecture: { layers: 24, kvHeads: 8, headDim: 64 } })).toEqual({ bytes: 49152, source: 'architecture' });
    expect(kvBytesPerToken({ parameterSize: '27B', architecture: null })).toEqual({ bytes: KV_HEURISTIC_BYTES_PER_TOKEN.large, source: 'heuristic' });
    expect(kvBytesPerToken({ parameterSize: '8B' })).toEqual({ bytes: KV_HEURISTIC_BYTES_PER_TOKEN.medium, source: 'heuristic' });
    expect(kvBytesPerToken({ parameterSize: '3B' })).toEqual({ bytes: KV_HEURISTIC_BYTES_PER_TOKEN.small, source: 'heuristic' });
    expect(kvBytesPerToken({ parameterSize: '' })).toEqual({ bytes: KV_HEURISTIC_BYTES_PER_TOKEN.small, source: 'unknown' });
    // at 64K the heuristics give ≈ 7.7 / 3.8 / 1.9 GB
    expect((65536 * KV_HEURISTIC_BYTES_PER_TOKEN.large) / GB).toBeCloseTo(7.68, 2);
    expect((65536 * KV_HEURISTIC_BYTES_PER_TOKEN.medium) / GB).toBeCloseTo(3.84, 2);
    expect((65536 * KV_HEURISTIC_BYTES_PER_TOKEN.small) / GB).toBeCloseTo(1.92, 2);
  });

  it('adds weights, KV cache and 1 GB overhead and compares with 0.92 × VRAM', () => {
    expect(DEFAULT_GPU_MEMORY_GB).toBe(20);
    expect(GPU_FIT_FACTOR).toBe(0.92);
    expect(MODEL_OVERHEAD_GB).toBe(1);
    const gptOss = modelFitsGpu(USER_MODELS[1], 20, 65536);
    expect(gptOss).toMatchObject({ fits: true, weightsGb: 12.8, kvGb: 3, estimatedGb: 16.8, budgetGb: 18.4, gpuMemoryGb: 20, contextWindow: 65536, kvSource: 'architecture' });
    expect(gptOss.reason).toBe('fits GPU · est. 16.8 GB of 18.4 GB at 64K');
    // qwen3.8: 16.5 + 7.68 (0.12 MB/token heuristic) + 1 = 25.2 GB — no; even at 32K: 16.5 + 3.84 + 1 = 21.3 GB
    const big = modelFitsGpu(USER_MODELS[0], 20, 65536);
    expect(big).toMatchObject({ fits: false, estimatedGb: 25.2, kvSource: 'heuristic' });
    expect(big.reason).toBe("won't fit at 64K — est. 25.2 GB of 18.4 GB, runs partly on CPU");
    expect(modelFitsGpu(USER_MODELS[0], 20, 32768)).toMatchObject({ fits: false, estimatedGb: 21.3 });
    // the KV window is clamped to the model's own maximum
    expect(modelFitsGpu(model('small:latest', 4, '8B', { contextLength: 8192 }), 20, 65536)).toMatchObject({ contextWindow: 8192, kvGb: 0.5 });
    // unknown VRAM → 20 GB assumed; unknown size → never fits
    expect(modelFitsGpu(USER_MODELS[1], null, 65536)).toMatchObject({ fits: true, gpuMemoryGb: 20 });
    expect(modelFitsGpu(USER_MODELS[7], 20, 65536)).toMatchObject({ fits: false, reason: 'size of glm-5.2:cloud unknown' });
  });
});

describe("automatic pick on the user's machine (20 GB)", () => {
  it('picks gpt-oss at 64K: the largest tool-capable local model that fits, not the largest by disk size', () => {
    const pick = pickModelForGpu(USER_MODELS, { gpuMemoryGb: 20, contextWindow: 65536 });
    expect(pick?.model.name).toBe('gpt-oss:latest');
    expect(pick?.fit.fits).toBe(true);
    const order = rankModelsForGpu(USER_MODELS, { gpuMemoryGb: 20, contextWindow: 65536 }).map((r) => `${r.model.name}:${r.fit.fits ? 'fits' : 'no'}`);
    // fitting first by parameter count, then the rest by estimated size ascending; the cloud model never appears
    expect(order).toEqual([
      'gpt-oss:latest:fits',
      'qwen3-vl:latest:fits',
      'gemma4:latest:fits',
      'llama3.1:latest:fits',
      'qwen3.8:latest:no',
      'qwen3.6:latest:no',
      'qwen3.5:122b:no',
    ]);
  });

  it('still picks gpt-oss at 32K (qwen3.8 does not fit either way) and with an unmeasured GPU', () => {
    expect(pickModelForGpu(USER_MODELS, { gpuMemoryGb: 20, contextWindow: 32768 })?.model.name).toBe('gpt-oss:latest');
    expect(pickModelForGpu(USER_MODELS, { gpuMemoryGb: null, contextWindow: 65536 })?.model.name).toBe('gpt-oss:latest');
    expect(pickModelForGpu(USER_MODELS, { gpuMemoryGb: null, contextWindow: 32768 })?.model.name).toBe('gpt-oss:latest');
  });

  it('with a bigger GPU the bigger models win; with a smaller one the pick shrinks', () => {
    expect(pickModelForGpu(USER_MODELS, { gpuMemoryGb: 48, contextWindow: 65536 })?.model.name).toBe('qwen3.6:latest');
    expect(pickModelForGpu(USER_MODELS, { gpuMemoryGb: 12, contextWindow: 65536 })?.model.name).toBe('qwen3-vl:latest');
  });

  it('nothing fits → the smallest tool-capable model, flagged with a clear reason', () => {
    const pick = pickModelForGpu(USER_MODELS, { gpuMemoryGb: 6, contextWindow: 65536 });
    expect(pick?.model.name).toBe('llama3.1:latest');
    expect(pick?.fit.fits).toBe(false);
    expect(pick?.fit.reason).toMatch(/^won't fit at 64K — est\. \d+(\.\d+)? GB of 5\.5 GB, runs partly on CPU$/);
    expect(pickModelForGpu([], { gpuMemoryGb: 20, contextWindow: 65536 })).toBeNull();
    // only models without tool calling, cloud models or unknown sizes → null
    expect(
      pickModelForGpu([model('chatty', 4, '8B', { capabilities: { completion: true, tools: false, thinking: false, vision: false } }), USER_MODELS[7]], { gpuMemoryGb: 20, contextWindow: 65536 }),
    ).toBeNull();
  });

  it('the fallback never returns the failed model and explains the switch', () => {
    const failed = ['gpt-oss:latest'];
    const pick = selectFallbackModel(USER_MODELS, { exclude: failed, gpuMemoryGb: 20, contextWindow: 65536 });
    expect(pick?.model.name).toBe('qwen3-vl:latest');
    expect(fallbackSwitchNote(pick, 'gpt-oss:latest')).toBe(
      ' Switched the builder to the fallback model `qwen3-vl:latest` (gpt-oss:latest failed repeatedly; fits GPU · est. 10.5 GB of 18.4 GB at 64K).',
    );
    // ':latest' and case do not matter for the exclusion; the default window is 64K
    expect(selectFallbackModel(USER_MODELS, { exclude: ['GPT-OSS'], gpuMemoryGb: 20 })?.model.name).toBe('qwen3-vl:latest');
    // everything that fits has failed → the smallest of the rest, with the reason in the note
    const none = selectFallbackModel(USER_MODELS, { exclude: ['gpt-oss:latest', 'qwen3-vl', 'gemma4:latest', 'llama3.1:latest'], gpuMemoryGb: 20, contextWindow: 65536 });
    expect(none?.model.name).toBe('qwen3.8:latest');
    expect(none?.fit.fits).toBe(false);
    expect(fallbackSwitchNote(none, 'llama3.1:latest')).toContain('No installed tool-capable model fits the GPU at a 64K window; switched the builder to the smallest one, `qwen3.8:latest`');
    expect(fallbackSwitchNote(null, 'x')).toBe(' No other installed tool-capable model is available, so the builder model stays.');
  });

  it('an automatically chosen builder gets at least a 64K window when the model allows it', () => {
    expect(PREFERRED_BUILDER_CONTEXT_WINDOW).toBe(65536);
    expect(preferredBuilderContextWindow(USER_MODELS[1], 32768)).toBe(65536);
    expect(preferredBuilderContextWindow(USER_MODELS[1], 131072)).toBe(131072);
    expect(preferredBuilderContextWindow(model('small', 4, '8B', { contextLength: 40960 }), 32768)).toBe(40960);
    expect(preferredBuilderContextWindow(null, 32768)).toBe(65536);
  });
});
