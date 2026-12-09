import { describe, expect, it } from 'vitest';
import type { ModelInfo } from '../../src/shared/protocol';
import {
  architectureFromModelInfo,
  clampContextWindow,
  contextLengthFromModelInfo,
  mapShowToModelInfo,
  mapTagToModelInfo,
  resolveThink,
  supportedEffortsFor,
} from '../../src/server/ollama/models';

const qwenTag = {
  name: 'qwen3-vl:latest',
  model: 'qwen3-vl:latest',
  modified_at: '2026-09-11T16:13:18.6644498+02:00',
  size: 6140415879,
  details: {
    family: 'qwen3vl',
    families: ['qwen3vl'],
    parameter_size: '8.8B',
    quantization_level: 'Q4_K_M',
    context_length: 262144,
  },
  capabilities: ['vision', 'completion', 'tools', 'thinking'],
};

const gptOssTag = {
  name: 'gpt-oss:latest',
  size: 13793441244,
  modified_at: '2026-07-17T11:19:07Z',
  details: { family: 'gptoss', families: ['gptoss'], parameter_size: '20.9B', quantization_level: 'MXFP4', context_length: 131072 },
  capabilities: ['completion', 'tools', 'thinking'],
};

function model(partial: Partial<ModelInfo> & { name: string }): ModelInfo {
  return {
    family: '',
    parameterSize: '',
    quantization: '',
    sizeBytes: 0,
    contextLength: null,
    capabilities: { completion: true, tools: false, thinking: false, vision: false },
    isCloud: false,
    modifiedAt: '',
    supportedEfforts: [],
    ...partial,
  };
}

describe('mapTagToModelInfo', () => {
  it('maps a local tag', () => {
    expect(mapTagToModelInfo(qwenTag)).toEqual({
      name: 'qwen3-vl:latest',
      family: 'qwen3vl',
      parameterSize: '8.8B',
      quantization: 'Q4_K_M',
      sizeBytes: 6140415879,
      contextLength: 262144,
      architecture: null,
      capabilities: { completion: true, tools: true, thinking: true, vision: true },
      isCloud: false,
      modifiedAt: '2026-09-11T16:13:18.6644498+02:00',
      supportedEfforts: ['off', 'low', 'medium', 'high'],
    });
  });

  it('gives gpt-oss low/medium/high only', () => {
    expect(mapTagToModelInfo(gptOssTag).supportedEfforts).toEqual(['low', 'medium', 'high']);
  });

  it('has no efforts without thinking', () => {
    const info = mapTagToModelInfo({ name: 'llama3.1:latest', details: { family: 'llama' }, capabilities: ['completion', 'tools'] });
    expect(info.supportedEfforts).toEqual([]);
    expect(info.capabilities.tools).toBe(true);
    expect(info.contextLength).toBeNull();
  });

  it('detects cloud models', () => {
    expect(mapTagToModelInfo({ name: 'glm-5.2:cloud', capabilities: [] }).isCloud).toBe(true);
    expect(mapTagToModelInfo({ name: 'gpt-oss:120b-cloud', capabilities: [] }).isCloud).toBe(true);
    expect(mapTagToModelInfo({ name: 'glm', remote_host: 'https://ollama.com:443', capabilities: [] }).isCloud).toBe(true);
    expect(mapTagToModelInfo({ name: 'cloudy:latest', capabilities: [] }).isCloud).toBe(false);
  });

  it('falls back to model_info context length and tolerates junk', () => {
    const info = mapTagToModelInfo({
      name: 'gemma4:latest',
      details: { family: 'gemma4' },
      capabilities: ['completion'],
      model_info: { 'general.architecture': 'gemma4', 'gemma4.context_length': 131072 },
    });
    expect(info.contextLength).toBe(131072);
    const junk = mapTagToModelInfo(null);
    expect(junk.name).toBe('');
    expect(junk.capabilities.completion).toBe(true);
  });

  it('maps /api/show responses', () => {
    const info = mapShowToModelInfo('gpt-oss:latest', {
      details: { family: 'gptoss', parameter_size: '20.9B', quantization_level: 'MXFP4' },
      capabilities: ['completion', 'tools', 'thinking'],
      model_info: {
        'general.architecture': 'gptoss',
        'gptoss.context_length': 131072,
        'gptoss.rope.scaling.original_context_length': 4096,
      },
      modified_at: 'x',
    });
    expect(info.name).toBe('gpt-oss:latest');
    expect(info.contextLength).toBe(131072);
    expect(info.supportedEfforts).toEqual(['low', 'medium', 'high']);
    expect(info.sizeBytes).toBe(0);
  });
});

describe('architectureFromModelInfo', () => {
  it('reads layers, kv heads and head dim (key_length, else embedding / heads; per-layer arrays averaged)', () => {
    expect(
      architectureFromModelInfo({
        'general.architecture': 'gptoss',
        'gptoss.block_count': 24,
        'gptoss.attention.head_count': 64,
        'gptoss.attention.head_count_kv': 8,
        'gptoss.attention.key_length': 64,
        'gptoss.embedding_length': 2880,
      }),
    ).toEqual({ layers: 24, kvHeads: 8, headDim: 64 });
    expect(
      architectureFromModelInfo({ 'general.architecture': 'qwen3', 'qwen3.block_count': 64, 'qwen3.attention.head_count': 40, 'qwen3.attention.head_count_kv': 8, 'qwen3.embedding_length': 5120 }),
    ).toEqual({ layers: 64, kvHeads: 8, headDim: 128 });
    expect(architectureFromModelInfo({ 'llama.block_count': '32', 'llama.attention.head_count': 32, 'llama.attention.head_count_kv': [8, 8, 4, 4], 'llama.embedding_length': 4096 })).toEqual({
      layers: 32,
      kvHeads: 6,
      headDim: 128,
    });
    expect(architectureFromModelInfo({ 'general.architecture': 'x', 'x.block_count': 12 })).toBeNull();
    expect(architectureFromModelInfo(undefined)).toBeNull();
    expect(mapShowToModelInfo('m', { model_info: { 'general.architecture': 'gptoss', 'gptoss.block_count': 24, 'gptoss.attention.head_count_kv': 8, 'gptoss.attention.key_length': 64 } }).architecture).toEqual({
      layers: 24,
      kvHeads: 8,
      headDim: 64,
    });
  });
});

describe('contextLengthFromModelInfo', () => {
  it('prefers the architecture key and ignores original_context_length', () => {
    expect(contextLengthFromModelInfo({ 'x.rope.scaling.original_context_length': 4096, 'llama.context_length': 8192 })).toBe(8192);
    expect(contextLengthFromModelInfo({ 'general.architecture': 'qwen3', 'qwen3.context_length': 40960 })).toBe(40960);
    expect(contextLengthFromModelInfo(undefined)).toBeNull();
  });
});

describe('supportedEffortsFor', () => {
  it('maps by family or name', () => {
    expect(supportedEffortsFor('qwen3', 'deepseek-r1:8b', true)).toEqual(['off', 'low', 'medium', 'high']);
    expect(supportedEffortsFor('gptoss', 'whatever', true)).toEqual(['low', 'medium', 'high']);
    expect(supportedEffortsFor('llama', 'gpt-oss:20b', true)).toEqual(['low', 'medium', 'high']);
    expect(supportedEffortsFor('llama', 'library/gpt-oss:20b', true)).toEqual(['low', 'medium', 'high']);
    expect(supportedEffortsFor('gptoss', 'gpt-oss', false)).toEqual([]);
  });
});

describe('resolveThink', () => {
  const qwen = model({ name: 'qwen3.6:latest', family: 'qwen35moe', capabilities: { completion: true, tools: true, thinking: true, vision: true } });
  const gpt = model({ name: 'gpt-oss:latest', family: 'gptoss', capabilities: { completion: true, tools: true, thinking: true, vision: false } });
  const llama = model({ name: 'llama3.1:latest', family: 'llama', capabilities: { completion: true, tools: true, thinking: false, vision: false } });

  it('omits think for unknown models and models without thinking', () => {
    for (const effort of ['off', 'low', 'medium', 'high'] as const) {
      expect(resolveThink(null, effort)).toBeUndefined();
      expect(resolveThink(llama, effort)).toBeUndefined();
    }
  });

  it('maps gpt-oss efforts to levels (never false)', () => {
    expect(resolveThink(gpt, 'off')).toBe('low');
    expect(resolveThink(gpt, 'low')).toBe('low');
    expect(resolveThink(gpt, 'medium')).toBe('medium');
    expect(resolveThink(gpt, 'high')).toBe('high');
  });

  it('maps other thinking models: off → false, levels as strings', () => {
    expect(resolveThink(qwen, 'off')).toBe(false);
    expect(resolveThink(qwen, 'low')).toBe('low');
    expect(resolveThink(qwen, 'medium')).toBe('medium');
    expect(resolveThink(qwen, 'high')).toBe('high');
  });
});

describe('clampContextWindow', () => {
  it('clamps to the model maximum and sane bounds', () => {
    expect(clampContextWindow(32768, model({ name: 'a', contextLength: 8192 }))).toBe(8192);
    expect(clampContextWindow(32768, model({ name: 'a', contextLength: null }))).toBe(32768);
    expect(clampContextWindow(32768, null)).toBe(32768);
    expect(clampContextWindow(Number.NaN, null)).toBe(8192);
    expect(clampContextWindow(10, null)).toBe(1024);
  });
});
