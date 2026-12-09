import { describe, expect, it } from 'vitest';
import { recommendCurated, rateModelFit } from '../../src/server/system/fit';
import { buildSystemProfile, summarize } from '../../src/server/system/profile';
import type { ModelInfo, OllamaStatus } from '../../src/shared/protocol';
import { appleSiliconGpu, type SystemGpu } from '../../src/server/training/env';

const RX_7900_XT: SystemGpu = { vendor: 'amd', name: 'AMD Radeon RX 7900 XT', memoryGb: 20, integrated: false };

describe('rateModelFit', () => {
  it('fits fully on a 20 GB card when weights plus overhead stay under 90% of the memory', () => {
    // 16.5 GB usable on the card → a 14.5 GB model + 1.5 GB overhead fits exactly
    expect(rateModelFit({ sizeGb: 14.5, remote: false, vramGb: 20, ramGb: 64 })).toBe('fast');
  });

  it('is slow when the part that does not fit on the card can sit in RAM', () => {
    // qwen3.6 (23.9 GB) on a 20 GB card with 64 GB RAM: spills to RAM, usable but slower
    expect(rateModelFit({ sizeGb: 23.9, remote: false, vramGb: 20, ramGb: 64 })).toBe('slow');
  });

  it('is too big when even GPU plus RAM cannot hold it', () => {
    // qwen3.5:122b (81.4 GB) on 20 GB + 64 GB RAM
    expect(rateModelFit({ sizeGb: 81.4, remote: false, vramGb: 20, ramGb: 64 })).toBe('too-big');
  });

  it('runs on the processor alone when there is no discrete GPU', () => {
    expect(rateModelFit({ sizeGb: 3.3, remote: false, vramGb: null, ramGb: 16 })).toBe('slow');
    expect(rateModelFit({ sizeGb: 13, remote: false, vramGb: null, ramGb: 8 })).toBe('too-big');
  });

  it('marks ollama.com models as cloud and unknown-size models as unknown', () => {
    expect(rateModelFit({ sizeGb: 0, remote: true, vramGb: 20, ramGb: 64 })).toBe('cloud');
    expect(rateModelFit({ sizeGb: null, remote: false, vramGb: 20, ramGb: 64 })).toBe('unknown');
  });
});

describe('recommendCurated', () => {
  it('lists the largest model that runs fully on the GPU first, and marks installed ones', () => {
    const rows = recommendCurated({ vramGb: 20, ramGb: 64, installed: new Set(['gemma3:4b']) });
    expect(rows[0].fit).toBe('fast');
    const gemma = rows.find((r) => r.name === 'gemma3:4b');
    expect(gemma?.installed).toBe(true);
    expect(rows.find((r) => r.name === 'qwen3:8b')?.installed).toBe(false);
  });

  it('counts a model as installed under its :latest tag or a known alias', () => {
    const alias = recommendCurated({ vramGb: 20, ramGb: 64, installed: new Set(['gpt-oss:latest']) });
    expect(alias.find((r) => r.name === 'gpt-oss:20b')?.installed).toBe(true);
    const rows = recommendCurated({ vramGb: 20, ramGb: 64, installed: new Set(['qwen3:8b:latest']) });
    expect(rows.find((r) => r.name === 'qwen3:8b')?.installed).toBe(true);
  });
});

describe('buildSystemProfile', () => {
  const ollamaUp: OllamaStatus = { ok: true, url: 'http://127.0.0.1:11434', version: '0.13.0', error: null };
  const model = (name: string, sizeBytes: number, isCloud = false): ModelInfo =>
    ({ name, family: 'qwen3', parameterSize: '8B', quantization: 'Q8_0', sizeBytes, contextLength: null, capabilities: {}, isCloud, modifiedAt: '' }) as unknown as ModelInfo;

  it('rates each installed model against the GPU and reports disk, RAM and Ollama', async () => {
    const GB = 1024 ** 3;
    const profile = await buildSystemProfile({
      dataDir: process.cwd(),
      ollama: ollamaUp,
      models: [model('qwen3:8b', 5.2 * GB), model('cloud:latest', 0, true)],
      gpu: RX_7900_XT,
    });
    expect(profile.models.map((m) => [m.name, m.fit])).toEqual([
      ['qwen3:8b', 'fast'],
      ['cloud:latest', 'cloud'],
    ]);
    expect(profile.ollama.running).toBe(true);
    expect(profile.ramGb).toBeGreaterThan(0);
    expect(profile.summary).toContain('1 of 2 installed models will run fully on the graphics card.');
  });

  it('treats Apple Silicon memory as shared: the GPU share is not counted again as spare RAM', async () => {
    const mac = appleSiliconGpu('Apple M2 Pro', 32);
    expect(mac).toMatchObject({ vendor: 'apple', integrated: false, memoryGb: 21.4 });
    expect(appleSiliconGpu('Apple M3 Max', 64).memoryGb).toBe(48);
    const GB = 1e9;
    const profile = await buildSystemProfile({
      dataDir: process.cwd(),
      ollama: ollamaUp,
      models: [model('small', 8 * GB), model('big', 40 * GB)],
      gpu: mac,
      ramGb: 32,
    });
    expect(profile.models.map((m) => m.fit)).toEqual(['fast', 'too-big']);
    expect(profile.summary).toContain('shared memory');
  });

  it('says so plainly when Ollama is not running', () => {
    const text = summarize({ gpu: null, ramGb: 16, ollama: { running: false }, models: [] });
    expect(text).toContain('Ollama is not running');
    expect(text).toContain('no dedicated graphics card');
  });
});
