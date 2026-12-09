import { describe, expect, it } from 'vitest';
import type { GlobalSettings, ModelInfo, SessionSettings } from '../../src/shared/protocol';
import { canAttachImages, pickVisionModelName } from '../../src/web/components/conversation/imagePolicy';
import type { AppState } from '../../src/web/state/storeTypes';

function model(name: string, vision = false): ModelInfo {
  return {
    name,
    family: 'x',
    parameterSize: '8B',
    quantization: 'Q4_K_M',
    sizeBytes: 1,
    contextLength: 32768,
    capabilities: { completion: true, tools: true, thinking: false, vision },
    isCloud: false,
    modifiedAt: '',
    supportedEfforts: [],
  };
}

const sessionSettings = (model: string): SessionSettings => ({
  model,
  effort: 'medium',
  contextWindow: 32768,
  temperature: null,
  permissionMode: 'default',
});

function state(opts: {
  model: string;
  models: ModelInfo[];
  settings?: Partial<GlobalSettings>;
  active?: boolean;
}): AppState {
  const settings = { visionModel: null, autoVisionRouting: true, ...opts.settings } as GlobalSettings;
  const partial = {
    mode: 'code',
    models: opts.models,
    settings,
    activeSessionId: opts.active ? 's1' : null,
    sessionsById: opts.active ? { s1: { id: 's1', settings: sessionSettings(opts.model) } } : {},
    drafts: {
      chat: { workspace: null, settings: sessionSettings('') },
      code: { workspace: null, settings: sessionSettings(opts.active ? '' : opts.model) },
    },
  };
  return partial as unknown as AppState;
}

const QWEN_VL = model('qwen3-vl:latest', true);
const LLAVA = model('llava:7b', true);
const GPT = model('gpt-oss:latest');

describe('pickVisionModelName', () => {
  it('prefers the configured vision model, then qwen3-vl, then the first vision model', () => {
    expect(pickVisionModelName([GPT, LLAVA, QWEN_VL], { visionModel: 'llava:7b' })).toBe('llava:7b');
    expect(pickVisionModelName([GPT, LLAVA, QWEN_VL], { visionModel: 'missing:1b' })).toBe('qwen3-vl:latest');
    expect(pickVisionModelName([GPT, LLAVA, QWEN_VL], { visionModel: 'gpt-oss:latest' })).toBe('qwen3-vl:latest');
    expect(pickVisionModelName([GPT, LLAVA], null)).toBe('llava:7b');
    expect(pickVisionModelName([GPT], null)).toBeNull();
  });
});

describe('canAttachImages', () => {
  it('allows images directly for vision models', () => {
    expect(canAttachImages(state({ model: 'qwen3-vl:latest', models: [QWEN_VL], active: true }))).toEqual({
      allowed: true,
      hint: null,
    });
  });

  it('routes images to the vision model when automatic description is on', () => {
    const policy = canAttachImages(state({ model: 'gpt-oss:latest', models: [GPT, QWEN_VL], active: true }));
    expect(policy).toEqual({ allowed: true, hint: 'Images will be described by qwen3-vl' });
  });

  it('uses the draft model when no session is open', () => {
    expect(canAttachImages(state({ model: 'qwen3-vl:latest', models: [QWEN_VL] })).hint).toBeNull();
    expect(canAttachImages(state({ model: 'gpt-oss:latest', models: [GPT, LLAVA] })).hint).toBe(
      'Images will be described by llava:7b',
    );
  });

  it('blocks with a helpful hint when routing is off', () => {
    const policy = canAttachImages(
      state({ model: 'gpt-oss:latest', models: [GPT, QWEN_VL], settings: { autoVisionRouting: false }, active: true }),
    );
    expect(policy.allowed).toBe(false);
    expect(policy.hint).toContain('Switch to qwen3-vl');
    expect(policy.hint).toContain('Settings → Vision');
  });

  it('blocks when no vision model is installed', () => {
    const policy = canAttachImages(state({ model: 'gpt-oss:latest', models: [GPT], active: true }));
    expect(policy.allowed).toBe(false);
    expect(policy.hint).toContain('no vision model is installed');
    expect(canAttachImages(state({ model: '', models: [GPT] })).hint).toContain('Install a vision model');
  });
});
