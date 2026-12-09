import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { isModelName, registrySize } from '../../src/server/ollama/pull';
import { Installs } from '../../src/server/system/installs';

const until = async (check: () => boolean) => {
  for (let i = 0; i < 100 && !check(); i++) await new Promise((r) => setTimeout(r, 5));
};

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('model names and registry sizes', () => {
  it('accepts Ollama model names and rejects anything else', () => {
    for (const ok of ['qwen3', 'qwen3:8b', 'gpt-oss:20b', 'hf.co/user/model:q4', 'library/llama3.1:latest']) {
      expect(isModelName(ok), ok).toBe(ok !== 'hf.co/user/model:q4');
    }
    for (const bad of ['', 'Qwen3', 'qwen3; rm -rf /', '../etc', 'a:b:c']) expect(isModelName(bad), bad).toBe(false);
  });

  it('adds up the layer sizes from the registry manifest, and returns null for an unknown model', async () => {
    const fetchMock = vi.fn(async (url: string) => {
      if (url.includes('/library/qwen3/manifests/8b')) {
        return new Response(JSON.stringify({ config: { size: 100 }, layers: [{ size: 5_000 }, { size: 900 }] }), { status: 200 });
      }
      return new Response('{}', { status: 404 });
    });
    vi.stubGlobal('fetch', fetchMock);
    expect(await registrySize('qwen3:8b')).toBe(6_000);
    expect(await registrySize('nope')).toBeNull();
    expect(fetchMock.mock.calls[1][0]).toContain('/v2/library/nope/manifests/latest');
  });
});

describe('Installs', () => {
  it('downloads a model, reports progress, and refreshes the model list when done', async () => {
    const changed = vi.fn();
    const installs = new Installs({
      ollamaUrl: () => 'http://127.0.0.1:1',
      onModelsChanged: changed,
      pull: async (_url, _model, onProgress) => {
        onProgress(0.5);
        onProgress(1);
      },
    });
    installs.startModelPull('qwen3:8b');
    await until(() => installs.status().models['qwen3:8b']?.done === true);
    expect(installs.status().models['qwen3:8b']).toEqual({ fraction: 1, error: null, done: true });
    expect(changed).toHaveBeenCalledOnce();
    expect(() => installs.startModelPull('bad name!')).toThrow(/not a model name/);
  });

  it('keeps a failed model download visible with its reason', async () => {
    const installs = new Installs({
      ollamaUrl: () => 'http://127.0.0.1:1',
      pull: async () => {
        throw new Error('Downloading x failed: pull model manifest: file does not exist');
      },
    });
    installs.startModelPull('x');
    await until(() => installs.status().models.x?.done === true);
    expect(installs.status().models.x.error).toMatch(/does not exist/);
  });

  it('runs the Ollama installer only when it is signed by Ollama Inc.', async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-installs-'));
    try {
      const launch = vi.fn();
      const download = async (_url: string, file: string, onProgress: (f: number) => void) => {
        fs.writeFileSync(file, 'MZ');
        onProgress(1);
      };
      const good = new Installs({
        ollamaUrl: () => '',
        platform: 'win32',
        tmpDir,
        download,
        launch,
        verify: async () => ({ ok: true, signer: 'CN=Ollama Inc., O=Ollama Inc.', status: 'Valid' }),
      });
      good.startOllamaInstall();
      await until(() => good.status().ollama?.phase === 'started' || good.status().ollama?.phase === 'error');
      expect(good.status().ollama).toMatchObject({ phase: 'started', error: null });
      expect(launch).toHaveBeenCalledWith(path.join(tmpDir, 'somnus-ollama-setup', 'OllamaSetup.exe'));

      const launchBad = vi.fn();
      const bad = new Installs({
        ollamaUrl: () => '',
        platform: 'win32',
        tmpDir,
        download,
        launch: launchBad,
        verify: async () => ({ ok: false, signer: 'CN=Someone Else', status: 'Valid' }),
      });
      bad.startOllamaInstall();
      await until(() => bad.status().ollama?.phase === 'error');
      expect(bad.status().ollama?.error).toMatch(/not signed by Ollama Inc.*deleted and not run/);
      expect(launchBad).not.toHaveBeenCalled();
      expect(fs.existsSync(path.join(tmpDir, 'somnus-ollama-setup', 'OllamaSetup.exe'))).toBe(false);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('explains that automatic Ollama setup is Windows-only elsewhere', () => {
    const installs = new Installs({ ollamaUrl: () => '', platform: 'darwin' });
    installs.startOllamaInstall();
    expect(installs.status().ollama).toMatchObject({ phase: 'error' });
    expect(installs.status().ollama?.error).toMatch(/Windows only.*ollama\.com/);
  });
});
