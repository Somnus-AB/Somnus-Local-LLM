import { spawn } from 'node:child_process';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { runProcess } from '../training/python';
import { isModelName, pullModel } from '../ollama/pull';

/**
 * Downloads started from the This PC page, always by the user's click: Ollama models (through the local Ollama) and
 * Ollama itself (its official Windows installer, run only after its signature is checked). The page polls `status()`.
 */

export interface ModelDownload {
  fraction: number;
  error: string | null;
  done: boolean;
}

export type OllamaInstallPhase = 'downloading' | 'verifying' | 'started' | 'error';

export interface OllamaInstall {
  phase: OllamaInstallPhase;
  fraction: number;
  error: string | null;
}

export interface InstallsStatus {
  models: Record<string, ModelDownload>;
  ollama: OllamaInstall | null;
}

export const OLLAMA_WINDOWS_INSTALLER = 'https://ollama.com/download/OllamaSetup.exe';
/** The publisher of Ollama's Windows builds, as it appears in their Authenticode signature. */
export const OLLAMA_SIGNER = 'CN=Ollama Inc.,';

export interface InstallsDeps {
  ollamaUrl(): string;
  /** Called after a model download finishes, so model lists refresh */
  onModelsChanged?(): void;
  /** Tests replace the network and the signature check */
  pull?: typeof pullModel;
  download?: (url: string, file: string, onProgress: (fraction: number) => void) => Promise<void>;
  verify?: (file: string) => Promise<{ ok: boolean; signer: string | null; status: string }>;
  launch?: (file: string) => void;
  platform?: NodeJS.Platform;
  tmpDir?: string;
}

export class Installs {
  private readonly models = new Map<string, ModelDownload>();
  private ollama: OllamaInstall | null = null;

  constructor(private readonly deps: InstallsDeps) {}

  status(): InstallsStatus {
    return { models: Object.fromEntries([...this.models].map(([k, v]) => [k, { ...v }])), ollama: this.ollama ? { ...this.ollama } : null };
  }

  /** Starts downloading a model through Ollama; a second click on the same model while it downloads does nothing. */
  startModelPull(name: string): void {
    const model = name.trim();
    if (!isModelName(model)) throw new Error(`"${name}" is not a model name like qwen3:8b.`);
    const current = this.models.get(model);
    if (current && !current.done) return;
    const state: ModelDownload = { fraction: 0, error: null, done: false };
    this.models.set(model, state);
    (this.deps.pull ?? pullModel)(this.deps.ollamaUrl(), model, (f) => (state.fraction = f))
      .then(() => this.deps.onModelsChanged?.())
      .catch((err: unknown) => (state.error = err instanceof Error ? err.message : String(err)))
      .finally(() => (state.done = true));
  }

  /**
   * Windows: downloads Ollama's official installer, checks it is signed by Ollama Inc., then opens it so the user
   * goes through Ollama's own setup. Other systems get a plain explanation instead.
   */
  startOllamaInstall(): void {
    if (this.ollama && (this.ollama.phase === 'downloading' || this.ollama.phase === 'verifying')) return;
    const state: OllamaInstall = { phase: 'downloading', fraction: 0, error: null };
    this.ollama = state;
    if ((this.deps.platform ?? process.platform) !== 'win32') {
      state.phase = 'error';
      state.error = 'Somnus can install Ollama on Windows only. Download it from ollama.com/download for this system.';
      return;
    }
    const dir = path.join(this.deps.tmpDir ?? os.tmpdir(), 'somnus-ollama-setup');
    const file = path.join(dir, 'OllamaSetup.exe');
    void (async () => {
      try {
        await fsp.mkdir(dir, { recursive: true });
        await (this.deps.download ?? downloadFile)(OLLAMA_WINDOWS_INSTALLER, file, (f) => (state.fraction = f));
        state.phase = 'verifying';
        const sig = await (this.deps.verify ?? verifySignature)(file);
        if (!sig.ok) {
          await fsp.rm(file, { force: true });
          throw new Error(
            `The downloaded installer is not signed by Ollama Inc. (signature: ${sig.status}${sig.signer ? `, signer: ${sig.signer}` : ''}). It was deleted and not run.`,
          );
        }
        (this.deps.launch ?? launchInstaller)(file);
        state.phase = 'started';
        state.fraction = 1;
      } catch (err) {
        state.phase = 'error';
        state.error = err instanceof Error ? err.message : String(err);
      }
    })();
  }
}

async function downloadFile(url: string, file: string, onProgress: (fraction: number) => void): Promise<void> {
  const res = await fetch(url, { redirect: 'follow' });
  if (!res.ok || !res.body) throw new Error(`Downloading the Ollama installer failed (HTTP ${res.status}).`);
  const total = Number(res.headers.get('content-length')) || 0;
  let received = 0;
  const body = Readable.fromWeb(res.body as import('node:stream/web').ReadableStream<Uint8Array>);
  body.on('data', (chunk: Buffer) => {
    received += chunk.length;
    if (total) onProgress(Math.min(1, received / total));
  });
  const tmp = `${file}.part`;
  await pipeline(body, fs.createWriteStream(tmp));
  await fsp.rename(tmp, file);
}

/** Windows Authenticode check: the signature must be valid and the signer must be Ollama Inc. */
export async function verifySignature(file: string): Promise<{ ok: boolean; signer: string | null; status: string }> {
  let output = '';
  const script = `$s = Get-AuthenticodeSignature -LiteralPath '${file.replace(/'/g, "''")}'; [pscustomobject]@{ status = [string]$s.Status; signer = $s.SignerCertificate.Subject } | ConvertTo-Json -Compress`;
  const res = await runProcess('powershell.exe', ['-NoLogo', '-NoProfile', '-NonInteractive', '-Command', script], {
    timeoutMs: 60_000,
    onStdout: (line) => {
      output += line;
    },
  });
  if (res.exitCode !== 0 || !output.trim()) return { ok: false, signer: null, status: 'could not be checked' };
  const parsed = JSON.parse(output) as { status?: string; signer?: string | null };
  const status = parsed.status ?? 'unknown';
  const signer = parsed.signer ?? null;
  return { ok: status === 'Valid' && !!signer && signer.startsWith(OLLAMA_SIGNER), signer, status };
}

function launchInstaller(file: string): void {
  const child = spawn(file, [], { detached: true, stdio: 'ignore', windowsHide: false });
  child.unref();
}
