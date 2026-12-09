import { describe, expect, it } from 'vitest';
import type { ModelInfo } from '../../src/shared/protocol';
import {
  BROWSER_VIEWPORT_LIMITS,
  clampViewport,
  validateExecutablePath,
  validateHuggingFaceToken,
  visionModelChoices,
} from '../../src/web/components/settingsLogic';

function model(name: string, vision: boolean, patch: Partial<ModelInfo> = {}): ModelInfo {
  return {
    name,
    family: 'x',
    parameterSize: '4B',
    quantization: 'Q4_K_M',
    sizeBytes: 1,
    contextLength: 8192,
    capabilities: { completion: true, tools: false, thinking: false, vision },
    isCloud: false,
    modifiedAt: '',
    supportedEfforts: [],
    ...patch,
  };
}

describe('validateExecutablePath', () => {
  it('accepts empty and absolute paths (quoted or not)', () => {
    expect(validateExecutablePath('')).toBeNull();
    expect(validateExecutablePath('   ')).toBeNull();
    expect(validateExecutablePath('C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe')).toBeNull();
    expect(validateExecutablePath('"C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe"')).toBeNull();
    expect(validateExecutablePath('/usr/bin/chromium')).toBeNull();
    expect(validateExecutablePath('\\\\server\\share\\chrome.exe')).toBeNull();
    expect(validateExecutablePath('~/bin/chrome')).toBeNull();
  });

  it('rejects relative paths and control characters', () => {
    expect(validateExecutablePath('chrome.exe')).toMatch(/full path/);
    expect(validateExecutablePath('C:\\a\u0001b.exe')).toMatch(/invalid/);
    expect(validateExecutablePath(`C:\\${'a'.repeat(5000)}`)).toMatch(/too long/);
  });
});

describe('clampViewport', () => {
  it('clamps to the server limits and rounds', () => {
    expect(clampViewport('width', 100)).toBe(BROWSER_VIEWPORT_LIMITS.minWidth);
    expect(clampViewport('width', 10_000)).toBe(BROWSER_VIEWPORT_LIMITS.maxWidth);
    expect(clampViewport('height', 799.6)).toBe(800);
    expect(clampViewport('height', Number.NaN)).toBe(BROWSER_VIEWPORT_LIMITS.minHeight);
  });
});

describe('validateHuggingFaceToken', () => {
  it('requires a token without whitespace', () => {
    expect(validateHuggingFaceToken('').error).toMatch(/Paste/);
    expect(validateHuggingFaceToken('hf_abc def').error).toMatch(/spaces/);
    expect(validateHuggingFaceToken(`hf_${'x'.repeat(600)}`).error).toMatch(/too long/);
  });

  it('accepts hf_ tokens and warns about unusual ones', () => {
    expect(validateHuggingFaceToken('  hf_AbCdEf123  ')).toEqual({ error: null, warning: null });
    const odd = validateHuggingFaceToken('abc123');
    expect(odd.error).toBeNull();
    expect(odd.warning).toMatch(/hf_/);
  });
});

describe('visionModelChoices', () => {
  const models = [model('gpt-oss:latest', false), model('qwen3-vl:latest', true), model('llava:cloud', true, { isCloud: true })];

  it('lists vision-capable models with size and cloud marker', () => {
    expect(visionModelChoices(models, null)).toEqual([
      { value: 'qwen3-vl:latest', label: 'qwen3-vl:latest · 4B' },
      { value: 'llava:cloud', label: 'llava:cloud · 4B · cloud' },
    ]);
  });

  it('keeps an unavailable configured model selectable', () => {
    expect(visionModelChoices(models, 'missing:7b')[0]).toEqual({ value: 'missing:7b', label: 'missing:7b (not installed)' });
    expect(visionModelChoices(models, 'gpt-oss:latest')[0]).toEqual({
      value: 'gpt-oss:latest',
      label: 'gpt-oss:latest (no vision support)',
    });
    expect(visionModelChoices(models, 'qwen3-vl:latest')).toHaveLength(2);
  });
});
