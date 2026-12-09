import fs from 'node:fs';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import type { ModelInfo } from '../../src/shared/protocol';
import {
  BaseModelCatalogService,
  CURATED_BASE_MODELS,
  classifyInstalledModel,
  estimateLoraVramGb,
  parseOllamaParamsB,
  pickRecommendedId,
  rankTeachers,
} from '../../src/server/training/baseModels';
import { HfError, type HfModelInfo } from '../../src/server/training/hf';
import { GB, createFakeHf, makeTempDir, modelInfo, removeDir } from './training-fakes';

const dirs: string[] = [];
function tmp(): string {
  const d = makeTempDir('lc-base-');
  dirs.push(d);
  return d;
}
afterEach(() => {
  for (const d of dirs.splice(0)) removeDir(d);
});

/** The user's installed Ollama models (SPEC-PHASE3.md §9.2). */
const INSTALLED: ModelInfo[] = [
  modelInfo('gemma3:4b', { family: 'gemma3', parameterSize: '4.3B', sizeBytes: 3.3 * GB, capabilities: { vision: true } }),
  modelInfo('llama3.1:8b', { parameterSize: '8.0B', sizeBytes: 4.9 * GB }),
  modelInfo('qwen2.5vl:3b', { family: 'qwen25vl', parameterSize: '3.8B', sizeBytes: 3.2 * GB, capabilities: { vision: true } }),
  modelInfo('qwen3-vl:8b', { family: 'qwen3vl', parameterSize: '8.8B', sizeBytes: 6.1 * GB, capabilities: { vision: true } }),
  modelInfo('llava-phi3:3.8b', { parameterSize: '4B', sizeBytes: 2.9 * GB, capabilities: { vision: true } }),
  modelInfo('deepseek-r1:8b', { parameterSize: '8.2B', sizeBytes: 5.2 * GB, capabilities: { thinking: true } }),
  modelInfo('gpt-oss:20b', { family: 'gptoss', parameterSize: '20.9B', sizeBytes: 13 * GB }),
  modelInfo('qwen3.6:latest', { parameterSize: '35.2B', sizeBytes: 23 * GB }),
  modelInfo('qwen3.5:122b', { parameterSize: '122.1B', sizeBytes: 81 * GB }),
  modelInfo('dolphin-mixtral:8x7b', { parameterSize: '46.7B', sizeBytes: 26 * GB }),
  modelInfo('glm-5.2:cloud', { parameterSize: '', sizeBytes: 0, isCloud: true }),
  modelInfo('nomic-embed-text:latest', { parameterSize: '137M', capabilities: { completion: false, tools: false } }),
  modelInfo('qwen3:1.7b', { family: 'qwen3', parameterSize: '2.0B', sizeBytes: 1.4 * GB }),
];

const byName = (name: string) => INSTALLED.find((m) => m.name === name)!;

describe('estimates and installed models', () => {
  it('estimates LoRA VRAM and parses Ollama sizes', () => {
    expect(estimateLoraVramGb(1.7)).toBe(6.8);
    expect(estimateLoraVramGb(4)).toBe(13.2);
    expect(parseOllamaParamsB({ parameterSize: '8.2B', name: 'x' })).toBe(8.2);
    expect(parseOllamaParamsB({ parameterSize: '360M', name: 'x' })).toBe(0.36);
    expect(parseOllamaParamsB({ parameterSize: '', name: 'qwen3:1.7b' })).toBe(1.7);
    expect(parseOllamaParamsB({ parameterSize: '', name: 'custom:latest' })).toBeNull();
  });

  it('matches trainable installed models and explains the rest', () => {
    const c = (name: string) => classifyInstalledModel(byName(name), 20);
    expect(c('gemma3:4b')).toEqual({ kind: 'match', id: 'google/gemma-3-4b-it' });
    expect(c('qwen3:1.7b')).toEqual({ kind: 'match', id: 'Qwen/Qwen3-1.7B' });
    expect(c('llama3.1:8b')).toEqual({
      kind: 'not_trainable',
      reason: 'Too large for LoRA training in 20 GB of VRAM (a 8B model needs about 24.4 GB).',
      suggestedId: 'meta-llama/Llama-3.2-3B-Instruct',
    });
    expect(c('deepseek-r1:8b')).toMatchObject({ kind: 'not_trainable', reason: expect.stringMatching(/Too large/), suggestedId: 'Qwen/Qwen3-4B' });
    for (const vision of ['qwen2.5vl:3b', 'qwen3-vl:8b', 'llava-phi3:3.8b']) {
      expect(c(vision)).toMatchObject({ kind: 'not_trainable', reason: expect.stringMatching(/^Vision/), suggestedId: 'Qwen/Qwen2.5-3B-Instruct' });
    }
    for (const teacher of ['gpt-oss:20b', 'qwen3.6:latest', 'qwen3.5:122b', 'dolphin-mixtral:8x7b', 'glm-5.2:cloud']) {
      expect(c(teacher)).toEqual({ kind: 'teacher_only' });
    }
    expect(c('nomic-embed-text:latest')).toEqual({ kind: 'ignore' });
  });

  it('ranks teachers: capable local models that fit first, then cloud, then models too large to run well', () => {
    expect(rankTeachers(INSTALLED, { ramGb: 32, vramGb: 20 })).toEqual([
      'qwen3.6:latest',
      'gpt-oss:20b',
      'qwen3-vl:8b',
      'deepseek-r1:8b',
      'llama3.1:8b',
      'dolphin-mixtral:8x7b',
      'glm-5.2:cloud',
      'qwen3.5:122b',
    ]);
    expect(rankTeachers([byName('qwen3:1.7b'), byName('gemma3:4b')], { ramGb: 16, vramGb: null })).toEqual(['gemma3:4b', 'qwen3:1.7b']);
  });
});

describe('BaseModelCatalogService', () => {
  function fakeHub() {
    const calls: string[] = [];
    const hf = createFakeHf({
      modelInfo: async (repo): Promise<HfModelInfo> => {
        calls.push(repo);
        if (repo === 'HuggingFaceTB/SmolLM3-3B') throw new HfError('Repository not found', 404);
        if (repo === 'microsoft/Phi-4-mini-instruct') throw new HfError('Hugging Face did not respond within 30s.', null);
        return {
          id: repo,
          gated: /^(meta-llama|google)\//.test(repo),
          private: false,
          paramsB: repo === 'Qwen/Qwen3-4B' ? 4.02 : null,
          architectures: [],
          modelType: null,
          license: null,
          pipelineTag: 'text-generation',
          tags: [],
          siblings:
            repo === 'Qwen/Qwen3-4B'
              ? [
                  { name: 'config.json', size: 1000 },
                  { name: 'model-00001-of-00002.safetensors', size: 4_000_000_000 },
                  { name: 'model-00002-of-00002.safetensors', size: 4_040_000_000 },
                ]
              : [],
        };
      },
    });
    return { hf, calls };
  }

  it('verifies the curated list against the Hub and builds the catalog', async () => {
    const root = tmp();
    const hfHome = path.join(root, 'hf');
    // a complete cached download of Qwen3-0.6B → `downloaded: true`
    const repoCache = path.join(hfHome, 'hub', 'models--Qwen--Qwen3-0.6B');
    const snap = path.join(repoCache, 'snapshots', 'abc');
    fs.mkdirSync(snap, { recursive: true });
    fs.mkdirSync(path.join(repoCache, 'refs'));
    fs.writeFileSync(path.join(repoCache, 'refs', 'main'), 'abc');
    fs.writeFileSync(path.join(snap, 'config.json'), '{}');
    fs.writeFileSync(path.join(snap, 'model.safetensors'), '');

    const { hf, calls } = fakeHub();
    let now = 1_000_000;
    const cacheFile = path.join(root, 'cache.json');
    const svc = new BaseModelCatalogService({ hf, listModels: async () => INSTALLED, getVramGb: async () => 20, hfHome, cacheFile, ramGb: 32, now: () => now });
    const cat = await svc.catalog();
    expect(calls).toHaveLength(CURATED_BASE_MODELS.length);
    expect(cat.gpuMemoryGb).toBe(20);
    expect(cat.options.map((o) => o.id)).not.toContain('HuggingFaceTB/SmolLM3-3B');
    expect(cat.options).toHaveLength(CURATED_BASE_MODELS.length - 1);
    expect(cat.recommendedId).toBe('Qwen/Qwen3-4B');
    const q4 = cat.options.find((o) => o.id === 'Qwen/Qwen3-4B')!;
    expect(q4).toMatchObject({ paramsB: 4.02, loraVramGb: 13.3, fitsGpu: true, gated: false, recommended: true, license: 'apache-2.0' });
    expect(q4.notes).toMatch(/^7\.5 GB download · /);
    const gemma = cat.options.find((o) => o.id === 'google/gemma-3-4b-it')!;
    expect(gemma).toMatchObject({ gated: true, installedOllamaMatch: 'gemma3:4b' });
    expect(gemma.notes).toMatch(/needs a Hugging Face token/);
    expect(cat.options.find((o) => o.id === 'microsoft/Phi-4-mini-instruct')!.notes).toMatch(/not verified/);
    expect(cat.options.find((o) => o.id === 'Qwen/Qwen3-1.7B')!.installedOllamaMatch).toBe('qwen3:1.7b');
    expect(cat.options.find((o) => o.id === 'Qwen/Qwen3-0.6B')!.downloaded).toBe(true);
    expect(cat.options.find((o) => o.id === 'Qwen/Qwen3-1.7B')!.downloaded).toBe(false);
    expect(cat.notTrainable).toEqual(
      expect.arrayContaining([
        { ollamaModel: 'llama3.1:8b', reason: expect.stringMatching(/Too large/), suggestedId: 'meta-llama/Llama-3.2-3B-Instruct' },
        { ollamaModel: 'deepseek-r1:8b', reason: expect.stringMatching(/Too large/), suggestedId: 'Qwen/Qwen3-4B' },
        { ollamaModel: 'qwen2.5vl:3b', reason: expect.stringMatching(/Vision/), suggestedId: 'Qwen/Qwen2.5-3B-Instruct' },
      ]),
    );
    expect(cat.notTrainable.map((n) => n.ollamaModel)).not.toContain('gpt-oss:20b');
    expect(cat.suggestedTeachers[0]).toBe('qwen3.6:latest');
    expect(cat.suggestedTeachers).toContain('glm-5.2:cloud');
    expect((await svc.resolveAuto()).id).toBe('Qwen/Qwen3-4B');
    expect(await svc.suggestTeachers()).toEqual(cat.suggestedTeachers);

    expect(pickRecommendedId(cat.options, 8)).toBe('Qwen/Qwen2.5-1.5B-Instruct');
    expect(pickRecommendedId(cat.options, null)).toBe('Qwen/Qwen3-0.6B');
    expect(pickRecommendedId(cat.options, 4)).toBeNull();

    // cache: verified entries last 24 h; entries that could not be verified are retried after 10 minutes
    const verified = calls.length;
    await svc.catalog();
    expect(calls).toHaveLength(verified);
    now += 11 * 60 * 1000;
    await svc.catalog();
    expect(calls.slice(verified)).toEqual(['microsoft/Phi-4-mini-instruct']);
    now += 25 * 60 * 60 * 1000;
    await svc.catalog();
    expect(calls).toHaveLength(verified + 1 + CURATED_BASE_MODELS.length);
    await svc.catalog({ refresh: true });
    expect(calls).toHaveLength(verified + 1 + 2 * CURATED_BASE_MODELS.length);

    const offline = fakeHub();
    const reused = new BaseModelCatalogService({ hf: offline.hf, listModels: async () => [], getVramGb: async () => null, hfHome, cacheFile, ramGb: 32, now: () => now });
    const fromCache = await reused.catalog();
    expect(offline.calls).toEqual([]);
    expect(fromCache.options.map((o) => o.id)).not.toContain('HuggingFaceTB/SmolLM3-3B');
    expect(fromCache.recommendedId).toBe('Qwen/Qwen3-0.6B');
    expect(fromCache.options.every((o) => o.fitsGpu === null)).toBe(true);
  });

  it('refuses "auto" when nothing fits', async () => {
    const tiny = new BaseModelCatalogService({ hf: fakeHub().hf, listModels: async () => [], getVramGb: async () => 4, hfHome: tmp(), cacheFile: null, ramGb: 32 });
    await expect(tiny.resolveAuto()).rejects.toThrow(/No recommended base model fits in 4 GB of VRAM/);
  });
});
