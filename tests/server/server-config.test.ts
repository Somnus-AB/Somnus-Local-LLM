import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  defaultSettings,
  getDataDir,
  getSettingsStore,
  loadSettings,
  normalizeOllamaUrl,
  sanitizeSettings,
  saveSettings,
  setDataDir,
  toPublicSettings,
  validateSettingsPatch,
  writeFileAtomic,
  writeFileAtomicSync,
} from '../../src/server/config';
import { HttpError } from '../../src/server/security';

const tempDirs: string[] = [];
function tempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-config-'));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  for (const d of tempDirs.splice(0)) fs.rmSync(d, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
  vi.restoreAllMocks();
});

describe('normalizeOllamaUrl', () => {
  it.each([
    ['0.0.0.0:11434', 'http://127.0.0.1:11434'],
    ['0.0.0.0', 'http://127.0.0.1:11434'],
    [':11434', 'http://127.0.0.1:11434'],
    ['localhost:11434', 'http://localhost:11434'],
    ['gpu-box', 'http://gpu-box:11434'],
    ['127.0.0.1:8080', 'http://127.0.0.1:8080'],
    ['  127.0.0.1:11434  ', 'http://127.0.0.1:11434'],
    ['http://127.0.0.1:11434/', 'http://127.0.0.1:11434'],
    ['http://0.0.0.0:11434', 'http://127.0.0.1:11434'],
    ['HTTP://LocalHost:11434', 'http://localhost:11434'],
    ['http://example.com', 'http://example.com'],
    ['https://ollama.example.com/', 'https://ollama.example.com'],
    ['https://example.com:8443/proxy/', 'https://example.com:8443/proxy'],
    ['[::1]:11434', 'http://[::1]:11434'],
    ['[::]:11434', 'http://127.0.0.1:11434'],
  ])('%s → %s', (input, expected) => {
    expect(normalizeOllamaUrl(input)).toBe(expected);
  });

  it('rejects unusable values', () => {
    for (const bad of ['', '   ', 'ftp://host', 'host:99999', 'host:abc', 'http://host:0']) {
      expect(() => normalizeOllamaUrl(bad), bad).toThrow();
    }
  });
});

describe('defaultSettings', () => {
  const saved = process.env.OLLAMA_HOST;
  afterEach(() => {
    if (saved === undefined) delete process.env.OLLAMA_HOST;
    else process.env.OLLAMA_HOST = saved;
  });

  it('matches the spec defaults', () => {
    delete process.env.OLLAMA_HOST;
    expect(defaultSettings()).toEqual({
      ollamaUrl: 'http://127.0.0.1:11434',
      defaultChatModel: null,
      defaultCodeModel: null,
      defaultEffort: 'medium',
      defaultContextWindow: 32768,
      defaultPermissionMode: 'default',
      keepAlive: '30m',
      maxAgentTurns: 60,
      autoCompact: true,
      compactThreshold: 0.8,
      commandTimeoutMs: 120000,
      theme: 'dark',
      recentWorkspaces: [],
      chatSystemPrompt: '',
      codeSystemPrompt: '',
      shell: process.platform === 'win32' ? 'powershell' : 'bash',
      visionModel: null,
      autoVisionRouting: true,
      enableTerminalTools: true,
      enableBrowserTools: true,
      enableVisionTools: true,
      enableMcpTools: true,
      browserChannel: 'auto',
      browserExecutablePath: '',
      browserHeadless: true,
      browserViewport: { width: 1280, height: 800 },
      followAgentPanels: true,
      huggingfaceToken: '',
      huggingfaceTokenSet: false,
      trainingDevice: 'auto',
    });
  });

  it('takes ollamaUrl from OLLAMA_HOST', () => {
    process.env.OLLAMA_HOST = '0.0.0.0:11434';
    expect(defaultSettings().ollamaUrl).toBe('http://127.0.0.1:11434');
    process.env.OLLAMA_HOST = 'gpu-box:1234';
    expect(defaultSettings().ollamaUrl).toBe('http://gpu-box:1234');
    process.env.OLLAMA_HOST = 'ftp://nope';
    expect(defaultSettings().ollamaUrl).toBe('http://127.0.0.1:11434');
  });
});

describe('validateSettingsPatch', () => {
  it('normalizes valid values and ignores unknown keys', () => {
    const ws = tempDir();
    const dupe = process.platform === 'win32' ? ws.toUpperCase() : ws;
    const patch = validateSettingsPatch({
      keepAlive: '300',
      defaultChatModel: '   ',
      defaultCodeModel: ' qwen3.6:latest ',
      ollamaUrl: '0.0.0.0:11434',
      recentWorkspaces: [ws, dupe, path.join(ws, 'sub')],
      compactThreshold: 0.5,
      bogus: 42,
    });
    expect(patch).toEqual({
      keepAlive: '300s',
      defaultChatModel: null,
      defaultCodeModel: 'qwen3.6:latest',
      ollamaUrl: 'http://127.0.0.1:11434',
      recentWorkspaces:
        process.platform === 'win32' ? [path.resolve(ws), path.join(ws, 'sub')] : [ws, path.join(ws, 'sub')],
      compactThreshold: 0.5,
    });
    expect(validateSettingsPatch({ keepAlive: '-1' }).keepAlive).toBe('-1m');
    expect(validateSettingsPatch({ keepAlive: '1h30m' }).keepAlive).toBe('1h30m');
  });

  it.each([
    [{ maxAgentTurns: 0 }, 'maxAgentTurns'],
    [{ maxAgentTurns: 2.5 }, 'maxAgentTurns'],
    [{ theme: 'blue' }, 'theme'],
    [{ ollamaUrl: 'ftp://host' }, 'ollamaUrl'],
    [{ defaultEffort: 'max' }, 'defaultEffort'],
    [{ defaultPermissionMode: 'yolo' }, 'defaultPermissionMode'],
    [{ compactThreshold: 1.5 }, 'compactThreshold'],
    [{ commandTimeoutMs: 10 }, 'commandTimeoutMs'],
    [{ autoCompact: 'yes' }, 'autoCompact'],
    [{ keepAlive: 'forever' }, 'keepAlive'],
    [{ recentWorkspaces: 'C:\\x' }, 'recentWorkspaces'],
    [{ recentWorkspaces: [1] }, 'recentWorkspaces'],
    [{ shell: 'zsh' }, 'shell'],
    [{ defaultContextWindow: 100 }, 'defaultContextWindow'],
  ])('rejects %j with a 400', (patch, key) => {
    let error: unknown;
    try {
      validateSettingsPatch(patch);
    } catch (err) {
      error = err;
    }
    expect(error).toBeInstanceOf(HttpError);
    expect((error as HttpError).status).toBe(400);
    expect((error as HttpError).message).toContain(key);
  });

  it('rejects non-objects', () => {
    for (const bad of [null, [], 'x', 5]) expect(() => validateSettingsPatch(bad)).toThrow(HttpError);
  });

  it('validates the Phase 2/3 keys', () => {
    const exe = process.platform === 'win32' ? 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe' : '/usr/bin/chromium';
    expect(
      validateSettingsPatch({
        visionModel: ' qwen3-vl:latest ',
        autoVisionRouting: false,
        enableTerminalTools: false,
        enableBrowserTools: true,
        enableVisionTools: false,
        browserChannel: 'chrome',
        browserExecutablePath: `"${exe}"`,
        browserHeadless: false,
        browserViewport: { width: 1440, height: 900, extra: 1 },
        followAgentPanels: false,
        trainingDevice: 'gpu',
      }),
    ).toEqual({
      visionModel: 'qwen3-vl:latest',
      autoVisionRouting: false,
      enableTerminalTools: false,
      enableBrowserTools: true,
      enableVisionTools: false,
      browserChannel: 'chrome',
      browserExecutablePath: exe,
      browserHeadless: false,
      browserViewport: { width: 1440, height: 900 },
      followAgentPanels: false,
      trainingDevice: 'gpu',
    });
    expect(validateSettingsPatch({ visionModel: null, browserExecutablePath: '  ' })).toEqual({
      visionModel: null,
      browserExecutablePath: '',
    });
  });

  it.each([
    [{ autoVisionRouting: 'yes' }, 'autoVisionRouting'],
    [{ browserChannel: 'firefox' }, 'browserChannel'],
    [{ browserExecutablePath: 'msedge.exe' }, 'browserExecutablePath'],
    [{ browserExecutablePath: 42 }, 'browserExecutablePath'],
    [{ browserViewport: { width: 100, height: 800 } }, 'browserViewport'],
    [{ browserViewport: { width: 1280.5, height: 800 } }, 'browserViewport'],
    [{ browserViewport: [1280, 800] }, 'browserViewport'],
    [{ trainingDevice: 'rocm' }, 'trainingDevice'],
    [{ huggingfaceToken: 'hf_abc def' }, 'huggingfaceToken'],
    [{ huggingfaceToken: 12 }, 'huggingfaceToken'],
  ])('rejects %j with a 400 (Phase 2/3 keys)', (patch, key) => {
    let error: unknown;
    try {
      validateSettingsPatch(patch);
    } catch (err) {
      error = err;
    }
    expect(error).toBeInstanceOf(HttpError);
    expect((error as HttpError).status).toBe(400);
    expect((error as HttpError).message).toContain(key);
  });

  it('treats the Hugging Face token as write-only', () => {
    expect(validateSettingsPatch({ huggingfaceToken: ' hf_secret ' })).toEqual({ huggingfaceToken: 'hf_secret' });
    // '' is what GET returns, so echoing it back must not clear the stored token.
    expect(validateSettingsPatch({ huggingfaceToken: '', huggingfaceTokenSet: true })).toEqual({});
    expect(validateSettingsPatch({ huggingfaceToken: null })).toEqual({ huggingfaceToken: '' });
    expect(validateSettingsPatch({ huggingfaceTokenSet: false })).toEqual({ huggingfaceToken: '' });
    expect(validateSettingsPatch({ huggingfaceToken: 'hf_new', huggingfaceTokenSet: false })).toEqual({
      huggingfaceToken: 'hf_new',
    });
    expect(toPublicSettings({ ...defaultSettings(), huggingfaceToken: 'hf_secret', huggingfaceTokenSet: true })).toMatchObject({
      huggingfaceToken: '',
      huggingfaceTokenSet: true,
    });
    expect(toPublicSettings(defaultSettings())).toMatchObject({ huggingfaceToken: '', huggingfaceTokenSet: false });
  });
});

describe('settings persistence', () => {
  it('sanitizes stored settings key by key', () => {
    const s = sanitizeSettings({ theme: 'dark', maxAgentTurns: 'lots', extra: true });
    expect(s.theme).toBe('dark');
    expect(s.maxAgentTurns).toBe(60);
    expect(s).not.toHaveProperty('extra');
    expect(sanitizeSettings('garbage')).toEqual(defaultSettings());
  });

  it('loads defaults, saves patches atomically and returns defensive copies', () => {
    const dir = tempDir();
    setDataDir(dir);
    expect(getDataDir()).toBe(path.resolve(dir));
    expect(loadSettings()).toEqual(defaultSettings());
    expect(fs.existsSync(path.join(dir, 'settings.json'))).toBe(false);

    const saved = saveSettings({ theme: 'dark', maxAgentTurns: 10 });
    expect(saved.theme).toBe('dark');
    const onDisk = JSON.parse(fs.readFileSync(path.join(dir, 'settings.json'), 'utf8'));
    expect(onDisk).toMatchObject({ theme: 'dark', maxAgentTurns: 10, keepAlive: '30m' });
    expect(fs.readdirSync(dir).filter((f) => f.endsWith('.tmp'))).toEqual([]);

    saved.theme = 'light';
    expect(loadSettings().theme).toBe('dark');
    expect(() => saveSettings({ maxAgentTurns: -1 })).toThrow(HttpError);
    expect(loadSettings().maxAgentTurns).toBe(10);
    // The same store instance is shared per directory.
    expect(getSettingsStore(dir)).toBe(getSettingsStore(path.join(dir, '.')));
  });

  it('merges missing keys from defaults and quarantines a corrupt settings.json', () => {
    vi.spyOn(console, 'error').mockImplementation(() => {});
    const dir = tempDir();
    fs.writeFileSync(path.join(dir, 'settings.json'), JSON.stringify({ theme: 'light', maxAgentTurns: 'x' }));
    const s = getSettingsStore(dir).get();
    expect(s.theme).toBe('light');
    expect(s.maxAgentTurns).toBe(60);
    expect(s.commandTimeoutMs).toBe(120000);

    const broken = tempDir();
    fs.writeFileSync(path.join(broken, 'settings.json'), '\uFEFF{oops');
    expect(getSettingsStore(broken).get()).toEqual(defaultSettings());
    expect(fs.existsSync(path.join(broken, 'settings.json.corrupt'))).toBe(true);
  });

  it('loads a Phase 1 settings file with the new keys merged in', () => {
    const dir = tempDir();
    fs.writeFileSync(
      path.join(dir, 'settings.json'),
      JSON.stringify({ theme: 'system', maxAgentTurns: 12, shell: 'cmd', browserViewport: { width: 5, height: 5 } }),
    );
    const s = getSettingsStore(dir).get();
    expect(s).toMatchObject({ theme: 'system', maxAgentTurns: 12, shell: 'cmd' });
    const { theme: _t, maxAgentTurns: _m, shell: _s, ...rest } = s;
    const { theme: _dt, maxAgentTurns: _dm, shell: _ds, ...defaults } = defaultSettings();
    expect(rest).toEqual(defaults);
  });

  it('stores the Hugging Face token without persisting the computed flag', () => {
    const dir = tempDir();
    const store = getSettingsStore(dir);
    expect(store.update({ huggingfaceToken: 'hf_secret' })).toMatchObject({ huggingfaceToken: 'hf_secret', huggingfaceTokenSet: true });
    const onDisk = JSON.parse(fs.readFileSync(path.join(dir, 'settings.json'), 'utf8'));
    expect(onDisk.huggingfaceToken).toBe('hf_secret');
    expect(onDisk).not.toHaveProperty('huggingfaceTokenSet');

    expect(store.update({ huggingfaceToken: '', theme: 'light' })).toMatchObject({ huggingfaceToken: 'hf_secret', theme: 'light' });
    store.invalidate();
    expect(store.get()).toMatchObject({ huggingfaceToken: 'hf_secret', huggingfaceTokenSet: true });
    expect(store.update({ huggingfaceTokenSet: false })).toMatchObject({ huggingfaceToken: '', huggingfaceTokenSet: false });
  });
});

describe('atomic writes', () => {
  it('writes and replaces files without leaving temp files behind', async () => {
    const dir = tempDir();
    const file = path.join(dir, 'nested', 'data.json');
    await writeFileAtomic(file, '{"a":1}');
    await writeFileAtomic(file, '{"a":2}');
    expect(fs.readFileSync(file, 'utf8')).toBe('{"a":2}');
    writeFileAtomicSync(file, '{"a":3}');
    expect(fs.readFileSync(file, 'utf8')).toBe('{"a":3}');
    expect(fs.readdirSync(path.dirname(file))).toEqual(['data.json']);
  });
});
