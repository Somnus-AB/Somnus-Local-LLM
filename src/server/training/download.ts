import fs from 'node:fs';
import path from 'node:path';
import { diskFreeGb } from './env';
import { HfError, type HfModelInfo } from './hf';
import { describePythonError } from './python';
import type { JobContext } from './types';
import { abortError, round1 } from './util';

/**
 * Base-model download (SPEC-PHASE3.md §9.2): safetensors weights + config/tokenizer files only, via
 * `huggingface_hub.snapshot_download` (python/localclaude_train/download.py) into HF_HOME, with byte progress
 * ("Downloading Qwen3-1.7B · 1.2 / 3.4 GB"), a gated-without-token check and a disk check (free ≥ 2.5 × download).
 */

export const DISK_FACTOR = 2.5;

const TOKENIZER_FILES = new Set(['tokenizer.model', 'merges.txt', 'vocab.txt', 'vocab.json', 'spiece.model', 'sentencepiece.bpe.model', 'qwen.tiktoken']);

/** Root-level files needed to load, fine-tune and export a model. */
export function isDownloadFile(name: string, hasSafetensors: boolean): boolean {
  if (name.includes('/')) return false;
  const lower = name.toLowerCase();
  if (lower.endsWith('.safetensors') || lower === 'model.safetensors.index.json') return true;
  if (!hasSafetensors && (/^pytorch_model.*\.bin$/.test(lower) || lower === 'pytorch_model.bin.index.json')) return true;
  if (lower.endsWith('.json')) return true;
  return TOKENIZER_FILES.has(lower) || lower.endsWith('.tiktoken') || lower.endsWith('.jinja');
}

export function selectDownloadFiles(siblings: HfModelInfo['siblings']): { name: string; size: number | null }[] {
  const hasSafetensors = siblings.some((s) => !s.name.includes('/') && s.name.toLowerCase().endsWith('.safetensors'));
  return siblings.filter((s) => isDownloadFile(s.name, hasSafetensors));
}

export function hasWeights(files: { name: string }[]): boolean {
  return files.some((f) => /\.safetensors$|^pytorch_model.*\.bin$/i.test(f.name));
}

export function formatGb(bytes: number): string {
  const gb = bytes / 1024 ** 3;
  return gb > 0 && gb < 0.1 ? '0.1' : gb.toFixed(1);
}

export function modelLabel(repo: string): string {
  return repo.split(/[\\/]/).filter(Boolean).pop() ?? repo;
}

export type DownloadPreflight = { ok: true; files: { name: string; size: number | null }[]; totalBytes: number } | { ok: false; error: string };

export function downloadPreflight(opts: { repo: string; info: HfModelInfo; hasToken: boolean; diskFreeGb: number | null; presentBytes?: number }): DownloadPreflight {
  const files = selectDownloadFiles(opts.info.siblings);
  if (!hasWeights(files)) return { ok: false, error: `${opts.repo} has no safetensors weights that can be fine-tuned.` };
  if (opts.info.gated && !opts.hasToken) {
    return {
      ok: false,
      error: `${opts.repo} is gated: accept its license on https://huggingface.co/${opts.repo}, then add your Hugging Face token in Settings → Training.`,
    };
  }
  const totalBytes = files.reduce((n, f) => n + (f.size ?? 0), 0);
  if (opts.diskFreeGb !== null) {
    const free = opts.diskFreeGb * 1024 ** 3 + Math.min(opts.presentBytes ?? 0, totalBytes);
    if (free < DISK_FACTOR * totalBytes) {
      return {
        ok: false,
        error: `Not enough disk space for ${modelLabel(opts.repo)}: the download is ${formatGb(totalBytes)} GB and training needs about ${formatGb(DISK_FACTOR * totalBytes)} GB free (download, merged weights and the Ollama import), but only ${round1(opts.diskFreeGb)} GB is free.`,
      };
    }
  }
  return { ok: true, files, totalBytes };
}

export function hfRepoCacheDir(hfHome: string, repo: string): string {
  return path.join(hfHome, 'hub', `models--${repo.replace(/\//g, '--')}`);
}

/** The cached snapshot folder when every `required` file (default: config + weights) is present and complete. */
export function findCachedSnapshot(hfHome: string, repo: string, required?: string[]): string | null {
  const dir = hfRepoCacheDir(hfHome, repo);
  let sha: string;
  try {
    sha = fs.readFileSync(path.join(dir, 'refs', 'main'), 'utf8').trim();
  } catch {
    return null;
  }
  const snapshot = path.join(dir, 'snapshots', sha);
  try {
    const blobs = fs.existsSync(path.join(dir, 'blobs')) ? fs.readdirSync(path.join(dir, 'blobs')) : [];
    if (blobs.some((b) => b.endsWith('.incomplete'))) return null;
    const names = fs.readdirSync(snapshot);
    if (!names.includes('config.json')) return null;
    if (required && required.length > 0) return required.every((f) => names.includes(f)) ? snapshot : null;
    return names.some((n) => /\.safetensors$/i.test(n)) ? snapshot : null;
  } catch {
    return null;
  }
}

/** Bytes currently in a repo's cache folder (for partially downloaded models). */
export function cachedRepoBytes(hfHome: string, repo: string): number {
  let total = 0;
  const walk = (d: string) => {
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(d, { withFileTypes: true });
    } catch {
      return;
    }
    for (const e of entries) {
      const full = path.join(d, e.name);
      if (e.isSymbolicLink()) continue;
      if (e.isDirectory()) walk(full);
      else {
        try {
          total += fs.statSync(full).size;
        } catch {
          /* vanished */
        }
      }
    }
  };
  walk(hfRepoCacheDir(hfHome, repo));
  return total;
}

/**
 * Makes sure the base model's weights are available locally and returns the folder to train from: a local folder
 * as-is, an already complete cached snapshot, or a fresh download (phase `preparing` with progress).
 */
export async function ensureBaseModel(ctx: JobContext, repo: string): Promise<string> {
  if (path.isAbsolute(repo)) {
    if (!fs.existsSync(path.join(repo, 'config.json'))) throw new Error(`${repo} is not a model folder (config.json is missing).`);
    return repo;
  }
  const hfHome = ctx.paths.hfCache;
  const label = modelLabel(repo);
  ctx.setPhase('preparing', `Checking ${label} on Hugging Face`, null);
  let info: HfModelInfo;
  try {
    info = await ctx.hf.modelInfo(repo, ctx.signal);
  } catch (err) {
    if (ctx.signal.aborted) throw abortError();
    const cached = findCachedSnapshot(hfHome, repo);
    if (cached) {
      ctx.log(`Could not reach Hugging Face (${(err as Error).message}); using the downloaded copy of ${repo}.`);
      return cached;
    }
    if (err instanceof HfError && (err.status === 404 || err.status === 401)) {
      throw new Error(`${repo} was not found on Hugging Face (or it is private). Check the model id.`);
    }
    throw new Error(`Could not check ${repo} on Hugging Face: ${(err as Error).message}`);
  }
  const files = selectDownloadFiles(info.siblings);
  const cached = findCachedSnapshot(
    hfHome,
    repo,
    files.map((f) => f.name),
  );
  if (cached) {
    ctx.log(`${repo} is already downloaded.`);
    return cached;
  }
  const pre = downloadPreflight({
    repo,
    info,
    hasToken: !!ctx.settings().huggingfaceToken,
    diskFreeGb: diskFreeGb(hfHome),
    presentBytes: cachedRepoBytes(hfHome, repo),
  });
  if (!pre.ok) throw new Error(pre.error);
  ctx.setPhase('preparing', `Downloading ${label} · 0.0 / ${formatGb(pre.totalBytes)} GB`, 0);
  ctx.log(`Downloading ${repo}: ${pre.files.length} files, ${formatGb(pre.totalBytes)} GB.`);
  const res = await ctx.python({
    module: 'download',
    args: ['--repo', repo, '--min-free-factor', String(DISK_FACTOR), ...pre.files.flatMap((f) => ['--file', f.name])],
    signal: ctx.signal,
    onEvent: (event) => {
      if (event.type === 'progress' && event.unit === 'bytes') {
        const total = event.max_steps > 0 ? event.max_steps : pre.totalBytes;
        ctx.setProgress(total > 0 ? Math.min(1, event.step / total) : null, `Downloading ${label} · ${formatGb(event.step)} / ${formatGb(total)} GB`);
      } else if (event.type === 'log') {
        ctx.log(event.message);
      }
    },
    onLog: (line) => ctx.log(line),
  });
  if (res.aborted || ctx.signal.aborted) throw abortError();
  const resultPath = res.result && typeof res.result.path === 'string' ? res.result.path : null;
  if (res.error || !resultPath) throw new Error(describePythonError(res, `Downloading ${repo}`));
  if (!fs.existsSync(path.join(resultPath, 'config.json'))) throw new Error(`The download of ${repo} is incomplete (config.json is missing).`);
  ctx.log(`Downloaded ${repo} to ${resultPath}.`);
  return resultPath;
}
