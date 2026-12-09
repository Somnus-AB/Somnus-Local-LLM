import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { runProcess } from './python';

/**
 * Model management operations that the chat client (ollama/client.ts) doesn't cover: `ollama create` via the CLI
 * (Modelfiles with local FROM paths need the CLI to upload blobs), and copy / delete / running models / unload via
 * the REST API. The CLI talks to the configured server through OLLAMA_HOST.
 */

export interface CreateModelOptions {
  name: string;
  /** folder containing the Modelfile (relative FROM paths resolve against it) */
  cwd: string;
  /** Modelfile name inside cwd (default "Modelfile") */
  modelfile?: string;
  /** e.g. "q4_K_M"; null/undefined → no quantization */
  quantize?: string | null;
  signal?: AbortSignal;
  onLog?(line: string): void;
}

export interface OllamaOps {
  create(opts: CreateModelOptions): Promise<void>;
  copy(source: string, destination: string, signal?: AbortSignal): Promise<void>;
  remove(name: string, signal?: AbortSignal): Promise<void>;
  /** names of models currently loaded (GET /api/ps) */
  running(signal?: AbortSignal): Promise<string[]>;
  /** unload a model from memory (POST /api/generate {keep_alive: 0}) */
  unload(name: string, signal?: AbortSignal): Promise<void>;
}

/** Locates ollama(.exe): PATH first, then the default per-user install locations. */
export function findOllamaExecutable(): string {
  const exe = process.platform === 'win32' ? 'ollama.exe' : 'ollama';
  const pathVar = process.env.PATH ?? process.env.Path ?? '';
  for (const raw of pathVar.split(path.delimiter)) {
    const dir = raw.trim().replace(/^"|"$/g, '');
    if (!dir) continue;
    const candidate = path.join(dir, exe);
    try {
      if (fs.statSync(candidate).isFile()) return candidate;
    } catch {
      /* not here */
    }
  }
  const extra: string[] = [];
  if (process.platform === 'win32') {
    if (process.env.LOCALAPPDATA) extra.push(path.join(process.env.LOCALAPPDATA, 'Programs', 'Ollama', exe));
    if (process.env.ProgramFiles) extra.push(path.join(process.env.ProgramFiles, 'Ollama', exe));
  } else {
    extra.push('/usr/local/bin/ollama', '/usr/bin/ollama', path.join(os.homedir(), '.local', 'bin', 'ollama'));
  }
  for (const c of extra) {
    try {
      if (fs.statSync(c).isFile()) return c;
    } catch {
      /* not here */
    }
  }
  return exe;
}

export interface OllamaOpsOptions {
  baseUrl(): string;
  fetch?: typeof fetch;
  executable?(): string;
}

async function readError(res: Response): Promise<string> {
  const text = await res.text().catch(() => '');
  try {
    const parsed = JSON.parse(text);
    if (parsed && typeof parsed.error === 'string') return parsed.error;
  } catch {
    /* not JSON */
  }
  return text.trim() || `HTTP ${res.status}`;
}

export function createOllamaOps(options: OllamaOpsOptions): OllamaOps {
  const doFetch = options.fetch ?? fetch;
  const url = (p: string) => options.baseUrl().replace(/\/+$/, '') + p;

  async function post(p: string, body: unknown, signal?: AbortSignal, method = 'POST'): Promise<Response> {
    const res = await doFetch(url(p), {
      method,
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(body),
      signal,
    });
    return res;
  }

  return {
    async create(opts) {
      const exe = options.executable?.() ?? findOllamaExecutable();
      const args = ['create', opts.name, '-f', opts.modelfile ?? 'Modelfile'];
      if (opts.quantize) args.push('-q', opts.quantize);
      opts.onLog?.(`$ ollama ${args.join(' ')}`);
      let lastLine = '';
      const res = await runProcess(exe, args, {
        cwd: opts.cwd,
        env: { ...process.env, OLLAMA_HOST: options.baseUrl() },
        signal: opts.signal,
        onStdout: (line) => {
          // `ollama create` redraws spinners; only forward changed lines.
          if (line !== lastLine) opts.onLog?.(line);
          lastLine = line;
        },
        onStderr: (line) => {
          if (line !== lastLine) opts.onLog?.(line);
          lastLine = line;
        },
      });
      if (res.aborted) throw new DOMException('Aborted', 'AbortError');
      if (res.spawnError) {
        throw new Error(`Could not run the Ollama CLI (${exe}): ${res.spawnError}. Is Ollama installed and on PATH?`);
      }
      if (res.exitCode !== 0) {
        const detail = res.tail.filter((l) => l.trim() && !/^(gathering|copying|transferring|using|creating|writing)\b/i.test(l.trim())).slice(-6);
        throw new Error(`ollama create ${opts.name} failed (exit code ${res.exitCode})${detail.length ? `: ${detail.join('\n')}` : ''}`);
      }
    },

    async copy(source, destination, signal) {
      const res = await post('/api/copy', { source, destination }, signal);
      if (!res.ok) throw new Error(`Copying ${source} to ${destination} failed: ${await readError(res)}`);
    },

    async remove(name, signal) {
      const res = await post('/api/delete', { model: name }, signal, 'DELETE');
      if (!res.ok && res.status !== 404) throw new Error(`Removing ${name} failed: ${await readError(res)}`);
    },

    async running(signal) {
      const res = await doFetch(url('/api/ps'), { signal });
      if (!res.ok) throw new Error(`Listing running models failed: ${await readError(res)}`);
      const json = (await res.json()) as { models?: { name?: string; model?: string }[] };
      return (json.models ?? []).map((m) => m.name ?? m.model ?? '').filter(Boolean);
    },

    async unload(name, signal) {
      const res = await post('/api/generate', { model: name, keep_alive: 0 }, signal);
      if (!res.ok) throw new Error(`Unloading ${name} failed: ${await readError(res)}`);
      await res.text().catch(() => '');
    },
  };
}

/** Unloads every loaded Ollama model (frees VRAM before GPU training). Returns the unloaded names; never throws. */
export async function unloadAllModels(ops: OllamaOps, log: (line: string) => void, signal?: AbortSignal): Promise<string[]> {
  let names: string[];
  try {
    names = await ops.running(signal);
  } catch (err) {
    log(`Could not list loaded Ollama models (${(err as Error).message}); continuing.`);
    return [];
  }
  const done: string[] = [];
  for (const name of names) {
    try {
      await ops.unload(name, signal);
      done.push(name);
      log(`Unloaded Ollama model ${name} to free GPU memory.`);
    } catch (err) {
      log(`Could not unload ${name}: ${(err as Error).message}`);
    }
  }
  return done;
}

/** Ollama model names: lowercase letters, digits, '.', '_', '-' with an optional ':tag'. */
export const OLLAMA_MODEL_NAME_RE = /^[a-z0-9][a-z0-9._-]{0,99}(?::[a-z0-9._-]{1,60})?$/;

export function withLatestTag(name: string): string {
  return name.includes(':') ? name : `${name}:latest`;
}

/** Name without a tag ("sql-expert:latest" → "sql-expert"). */
export function stripTag(name: string): string {
  const idx = name.indexOf(':');
  return idx >= 0 ? name.slice(0, idx) : name;
}
