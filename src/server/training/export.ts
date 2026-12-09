import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import type { TrainingJobConfig } from '../../shared/protocol';
import { forgetModelInfo } from './llm';
import { buildModelfile } from './modelfile';
import { withLatestTag } from './ollamaOps';
import { describePythonError } from './python';
import type { JobContext } from './types';
import { abortError, isAbortError, isPlainObject, readJson, removePath, throwIfAborted, truncateText } from './util';

/**
 * Export to Ollama (SPEC-PHASE3.md §5.2 "export.ts"): architectures Ollama imports from safetensors
 * (llama, mistral, gemma, gemma2, phi3) → `ollama create <name> -q <quant>` with `FROM <merged dir>`; anything else,
 * or when that fails → llama.cpp `convert_hf_to_gguf.py --outtype f16` → `FROM ./model-f16.gguf` → `ollama create`.
 * The result is verified with a test prompt.
 */

export const OLLAMA_DIRECT_ARCHITECTURES = ['llama', 'mistral', 'gemma', 'gemma2', 'phi3'] as const;

const ARCH_CLASSES: Record<string, string> = {
  LlamaForCausalLM: 'llama',
  MistralForCausalLM: 'mistral',
  GemmaForCausalLM: 'gemma',
  Gemma2ForCausalLM: 'gemma2',
  Phi3ForCausalLM: 'phi3',
};

/** Architecture key from a Hugging Face config.json (model_type first, else the architectures class). */
export function architectureOf(config: unknown): string | null {
  if (!isPlainObject(config)) return null;
  if (typeof config.model_type === 'string' && config.model_type.trim()) return config.model_type.trim().toLowerCase();
  const cls = Array.isArray(config.architectures) ? config.architectures.find((a): a is string => typeof a === 'string') : undefined;
  if (!cls) return null;
  return ARCH_CLASSES[cls] ?? cls.replace(/For(CausalLM|ConditionalGeneration)$/, '').toLowerCase();
}

export type ExportStrategy = 'safetensors' | 'gguf';

export type ExportPlan = { steps: ExportStrategy[]; reason: string } | { error: string };

/** Which import paths to try, in order. */
export function planExport(arch: string | null, converterAvailable: boolean): ExportPlan {
  const direct = arch !== null && (OLLAMA_DIRECT_ARCHITECTURES as readonly string[]).includes(arch);
  if (direct) {
    return {
      steps: converterAvailable ? ['safetensors', 'gguf'] : ['safetensors'],
      reason: `Ollama imports ${arch} safetensors directly${converterAvailable ? ' (GGUF conversion is the fallback)' : ''}.`,
    };
  }
  if (converterAvailable) {
    return { steps: ['gguf'], reason: `${arch ?? 'This architecture'} is converted to GGUF with llama.cpp before the Ollama import.` };
  }
  return {
    error: `Ollama cannot import ${arch ?? 'this model type'} from safetensors and the llama.cpp GGUF converter is not installed. Run "Set up training environment" again (it needs git).`,
  };
}

/** `ollama create -q` argument (f16 = keep the f16 weights, no quantization). */
export function quantizeArg(q: TrainingJobConfig['quantize']): string | null {
  return q === 'f16' ? null : q;
}

export interface ExportOptions {
  /** merged safetensors folder (merge_export.py output) */
  mergedDir: string;
  /** Ollama model name */
  name: string;
  system: string;
  quantize: TrainingJobConfig['quantize'];
  /** default true */
  verify?: boolean;
  /**
   * Delete `mergedDir` as soon as the GGUF conversion succeeded (the GGUF holds the same weights). Keeps the disk
   * peak at about two copies instead of three during `ollama create`. Only for callers that drop the folder anyway.
   */
  discardMergedAfterConvert?: boolean;
}

/** Sends a test prompt; throws when the model can't answer. */
export async function verifyOllamaModel(ctx: Pick<JobContext, 'ollama' | 'signal' | 'log'>, name: string): Promise<void> {
  const signal = AbortSignal.any([ctx.signal, AbortSignal.timeout(180_000)]);
  let text = '';
  try {
    const res = await ctx.ollama.chat(
      {
        model: name,
        messages: [{ role: 'user', content: 'In one short sentence: what can you help me with?' }],
        options: { num_predict: 256, num_ctx: 2048, temperature: 0 },
      },
      signal,
    );
    text = (res.content || res.thinking || '').trim();
  } catch (err) {
    if (ctx.signal.aborted) throw abortError();
    throw new Error(`The imported model ${name} failed a test prompt: ${(err as Error).message}`);
  }
  if (!text) throw new Error(`The imported model ${name} returned an empty answer to a test prompt.`);
  ctx.log(`Test prompt OK (${name}): ${truncateText(text.replace(/\s+/g, ' '), 160)}`);
}

async function importSafetensors(ctx: JobContext, opts: ExportOptions): Promise<void> {
  const q = quantizeArg(opts.quantize);
  ctx.setPhase('importing', `Importing ${opts.name} into Ollama (safetensors${q ? ` → ${q}` : ''})`, null);
  const cwd = path.dirname(opts.mergedDir);
  const modelfile = `Modelfile.${path.basename(opts.mergedDir)}`;
  await fsp.writeFile(path.join(cwd, modelfile), buildModelfile({ from: `./${path.basename(opts.mergedDir)}`, system: opts.system }), 'utf8');
  await ctx.ops.create({ name: opts.name, cwd, modelfile, quantize: q, signal: ctx.signal, onLog: (line) => ctx.log(line) });
}

/**
 * Newer Ollama releases (seen on 0.40) refuse `ollama create -q` for GGUF files ("create-time quantization is only
 * supported for safetensors imports") and only offer int4/int8/fp4 types for safetensors, which need the MLX runtime.
 */
export function isGgufQuantizeUnsupported(message: string): boolean {
  return /quantization is only supported for safetensors|quantize GGUF models before importing|unsupported --quantize/i.test(message);
}

/** Remembers that this Ollama can't quantize GGUF imports, so later exports convert to q8_0 straight away. */
function capsFile(ctx: JobContext): string {
  return path.join(ctx.paths.root, 'ollama-caps.json');
}

export function ollamaQuantizesGguf(ctx: JobContext): boolean {
  try {
    return (JSON.parse(fs.readFileSync(capsFile(ctx), 'utf8')) as { ggufQuantize?: boolean }).ggufQuantize !== false;
  } catch {
    return true;
  }
}

async function rememberNoGgufQuantize(ctx: JobContext): Promise<void> {
  await fsp.writeFile(capsFile(ctx), JSON.stringify({ ggufQuantize: false, checkedAt: Date.now() }, null, 2), 'utf8').catch(() => {});
}

async function convertToGguf(ctx: JobContext, opts: ExportOptions, converter: string, outfile: string, outtype: 'f16' | 'q8_0'): Promise<void> {
  ctx.setPhase('exporting', `Converting ${opts.name} to GGUF (llama.cpp, ${outtype})`, null);
  const res = await ctx.python({
    script: converter,
    args: [opts.mergedDir, '--outfile', outfile, '--outtype', outtype],
    signal: ctx.signal,
    onLog: (line) => ctx.log(line),
  });
  if (res.aborted || ctx.signal.aborted) throw abortError();
  if (res.exitCode !== 0 || !fs.existsSync(outfile)) throw new Error(describePythonError(res, 'The GGUF conversion'));
}

async function createFromGguf(ctx: JobContext, opts: ExportOptions, ggufDir: string, file: string, quantize: string | null): Promise<void> {
  ctx.setPhase('importing', `Importing ${opts.name} into Ollama (GGUF${quantize ? ` → ${quantize}` : ` ${path.basename(file, '.gguf').replace(/^model-/, '')}`})`, null);
  await fsp.writeFile(path.join(ggufDir, 'Modelfile'), buildModelfile({ from: `./${file}`, system: opts.system }), 'utf8');
  await ctx.ops.create({ name: opts.name, cwd: ggufDir, quantize, signal: ctx.signal, onLog: (line) => ctx.log(line) });
}

/**
 * llama.cpp conversion → `ollama create`. q8_0 is written by the converter itself; q4_K_M needs Ollama's create-time
 * quantization, and when this Ollama can't do that for GGUF the export falls back to a q8_0 GGUF (better quality,
 * larger file) instead of failing.
 */
async function importGguf(ctx: JobContext, opts: ExportOptions, converter: string): Promise<void> {
  const q = quantizeArg(opts.quantize);
  const ggufDir = path.join(path.dirname(opts.mergedDir), `gguf-${path.basename(opts.mergedDir)}`);
  await removePath(ggufDir);
  await fsp.mkdir(ggufDir, { recursive: true });
  const q8File = 'model-q8_0.gguf';
  const discardMerged = async () => {
    if (!opts.discardMergedAfterConvert) return;
    await removePath(opts.mergedDir);
    ctx.log('Removed the merged safetensors after the GGUF conversion (saves disk during the Ollama import).');
  };
  try {
    const needsOllamaQuantize = q !== null && q !== 'q8_0';
    if (needsOllamaQuantize && !ollamaQuantizesGguf(ctx)) {
      ctx.log(`This Ollama can't quantize GGUF imports, so ${q} isn't available here; exporting q8_0 instead (better quality, larger file).`);
    }
    if (!needsOllamaQuantize || !ollamaQuantizesGguf(ctx)) {
      const outtype = q === null ? 'f16' : 'q8_0';
      const file = outtype === 'f16' ? 'model-f16.gguf' : q8File;
      await convertToGguf(ctx, opts, converter, path.join(ggufDir, file), outtype);
      await discardMerged();
      await createFromGguf(ctx, opts, ggufDir, file, null);
      return;
    }
    // f16 GGUF + Ollama quantization; the merged weights stay until it worked, for the q8_0 fallback.
    await convertToGguf(ctx, opts, converter, path.join(ggufDir, 'model-f16.gguf'), 'f16');
    try {
      await createFromGguf(ctx, opts, ggufDir, 'model-f16.gguf', q);
    } catch (err) {
      if (ctx.signal.aborted || isAbortError(err) || !isGgufQuantizeUnsupported((err as Error).message)) throw err;
      await rememberNoGgufQuantize(ctx);
      ctx.log(`This Ollama can't quantize GGUF imports (${(err as Error).message.trim()}); exporting q8_0 instead (better quality, larger file).`);
      await removePath(path.join(ggufDir, 'model-f16.gguf'));
      await convertToGguf(ctx, opts, converter, path.join(ggufDir, q8File), 'q8_0');
      await discardMerged();
      await createFromGguf(ctx, opts, ggufDir, q8File, null);
      return;
    }
    await discardMerged();
  } finally {
    // Ollama copied the weights into its own blob store; the GGUF is only disk ballast now.
    await removePath(ggufDir).catch(() => {});
  }
}

/** Imports merged weights into Ollama as `opts.name` (direct import or GGUF fallback) and verifies the result. */
export async function exportToOllama(ctx: JobContext, opts: ExportOptions): Promise<{ model: string; strategy: ExportStrategy }> {
  const config = await readJson<Record<string, unknown>>(path.join(opts.mergedDir, 'config.json'));
  if (!config) throw new Error(`The merged model in ${opts.mergedDir} has no config.json.`);
  const arch = architectureOf(config);
  const converter = ctx.env.converterPath();
  const plan = planExport(arch, converter !== null);
  if ('error' in plan) throw new Error(plan.error);
  ctx.log(plan.reason);
  let lastError: Error | null = null;
  for (const step of plan.steps) {
    throwIfAborted(ctx.signal);
    try {
      if (step === 'safetensors') await importSafetensors(ctx, opts);
      else await importGguf(ctx, opts, converter!);
      forgetModelInfo(ctx.ollama, opts.name);
      forgetModelInfo(ctx.ollama, withLatestTag(opts.name));
      if (opts.verify !== false) await verifyOllamaModel(ctx, opts.name);
      return { model: opts.name, strategy: step };
    } catch (err) {
      if (ctx.signal.aborted || isAbortError(err)) throw err;
      lastError = err as Error;
      ctx.log(`${step === 'safetensors' ? 'The direct safetensors import' : 'The GGUF export'} failed: ${lastError.message}`);
    }
  }
  throw lastError ?? new Error('The export to Ollama failed.');
}
