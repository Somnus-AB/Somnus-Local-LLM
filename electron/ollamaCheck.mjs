// Makes sure a local Ollama server is running before LocalClaude starts. Pure Node (no Electron imports).
import { spawn } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const LOCAL_HOSTS = new Set(['127.0.0.1', 'localhost', '::1', '[::1]', '0.0.0.0']);

/** Ollama URL from LocalClaude settings, $OLLAMA_HOST, or the default. @returns {string} */
export function resolveOllamaUrl() {
  const dataDir = process.env.LOCALCLAUDE_DATA_DIR || path.join(os.homedir(), '.localclaude');
  try {
    const settings = JSON.parse(readFileSync(path.join(dataDir, 'settings.json'), 'utf8'));
    if (typeof settings.ollamaUrl === 'string' && settings.ollamaUrl.trim()) return settings.ollamaUrl.trim();
  } catch {
    /* no settings yet */
  }
  const env = process.env.OLLAMA_HOST;
  if (env) {
    const withScheme = /^https?:\/\//i.test(env) ? env : `http://${env}`;
    try {
      const u = new URL(withScheme);
      if (u.hostname === '0.0.0.0') u.hostname = '127.0.0.1';
      if (!u.port) u.port = '11434';
      return u.origin;
    } catch {
      /* fall through */
    }
  }
  return 'http://127.0.0.1:11434';
}

/** @param {string} url @param {number} [timeoutMs] */
export async function isOllamaUp(url, timeoutMs = 1500) {
  try {
    const res = await fetch(new URL('/api/version', url), { signal: AbortSignal.timeout(timeoutMs) });
    return res.ok;
  } catch {
    return false;
  }
}

/**
 * Starts the Ollama desktop app (or `ollama serve`) when the configured server is local and not responding.
 * @param {string} url
 * @param {(status: string) => void} [onStatus]
 * @returns {Promise<boolean>} whether Ollama is reachable afterwards
 */
export async function ensureOllama(url, onStatus) {
  if (await isOllamaUp(url)) return true;
  let host = '';
  try {
    host = new URL(url).hostname;
  } catch {
    return false;
  }
  if (!LOCAL_HOSTS.has(host)) return false;

  onStatus?.('Starting Ollama');
  const localAppData = process.env.LOCALAPPDATA || path.join(os.homedir(), 'AppData', 'Local');
  const desktopApp = path.join(localAppData, 'Programs', 'Ollama', 'ollama app.exe');
  const cli = path.join(localAppData, 'Programs', 'Ollama', 'ollama.exe');
  const launch = (/** @type {string} */ file, /** @type {string[]} */ args) => {
    try {
      const child = spawn(file, args, { detached: true, stdio: 'ignore', windowsHide: true });
      child.on('error', () => {});
      child.unref();
    } catch {
      /* ignore — we poll below */
    }
  };
  // macOS: apps started from the Dock do not get /usr/local/bin on PATH, so open the Ollama app itself.
  const macApp = ['/Applications/Ollama.app', path.join(os.homedir(), 'Applications', 'Ollama.app')].find((p) => existsSync(p));
  if (process.platform === 'win32' && existsSync(desktopApp)) launch(desktopApp, []);
  else if (process.platform === 'win32' && existsSync(cli)) launch(cli, ['serve']);
  else if (process.platform === 'darwin' && macApp) launch('open', ['-a', macApp]);
  else launch('ollama', ['serve']);

  const deadline = Date.now() + 30_000;
  while (Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 750));
    if (await isOllamaUp(url)) return true;
  }
  return false;
}
