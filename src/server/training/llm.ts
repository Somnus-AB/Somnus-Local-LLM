import type { ModelInfo } from '../../shared/protocol';
import { parseJsonLenient, stripThinkTags } from '../agent/toolcallParser';
import { resolveThink } from '../ollama/models';
import { OllamaError, type OllamaChatRequest, type OllamaClient, type OllamaMessage } from '../ollama/types';
import { isAbortError, throwIfAborted } from './util';

/**
 * Non-streaming Ollama helpers for Train: teacher/judge/student calls, JSON-format calls with validation & retries.
 * Thinking models are asked not to think (resolveThink 'off'); JSON that lands in the thinking stream is still used.
 */

export interface LlmMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export interface LlmOptions {
  temperature?: number;
  /** max tokens to generate */
  numPredict?: number;
  /** num_ctx, default 8192 */
  numCtx?: number;
  keepAlive?: string;
  signal?: AbortSignal;
}

const modelInfoCache = new WeakMap<OllamaClient, Map<string, Promise<ModelInfo | null>>>();

function modelInfo(ollama: OllamaClient, name: string): Promise<ModelInfo | null> {
  let perClient = modelInfoCache.get(ollama);
  if (!perClient) {
    perClient = new Map();
    modelInfoCache.set(ollama, perClient);
  }
  let pending = perClient.get(name);
  if (!pending) {
    pending = Promise.resolve()
      .then(() => ollama.getModel(name))
      .catch(() => null);
    perClient.set(name, pending);
  }
  return pending;
}

/** Forget cached model info (e.g. after `ollama create` replaced a model). */
export function forgetModelInfo(ollama: OllamaClient, name?: string): void {
  const perClient = modelInfoCache.get(ollama);
  if (!perClient) return;
  if (name) perClient.delete(name);
  else perClient.clear();
}

async function rawChat(
  ollama: OllamaClient,
  model: string,
  messages: LlmMessage[],
  opts: LlmOptions,
  format?: unknown,
): Promise<{ content: string; thinking: string }> {
  throwIfAborted(opts.signal);
  const info = await modelInfo(ollama, model);
  const think = resolveThink(info, 'off');
  const options: NonNullable<OllamaChatRequest['options']> = { num_ctx: opts.numCtx ?? 8192 };
  if (opts.temperature !== undefined) options.temperature = opts.temperature;
  if (opts.numPredict !== undefined) options.num_predict = opts.numPredict;
  const req: OllamaChatRequest = {
    model,
    messages: messages as OllamaMessage[],
    options,
    ...(opts.keepAlive ? { keep_alive: opts.keepAlive } : {}),
    ...(format !== undefined ? { format } : {}),
    ...(think !== undefined ? { think } : {}),
  };
  try {
    const res = await ollama.chat(req, opts.signal);
    return { content: res.content, thinking: res.thinking };
  } catch (err) {
    if (err instanceof OllamaError && err.code === 'think_unsupported' && req.think !== undefined) {
      const { think: _omit, ...withoutThink } = req;
      const res = await ollama.chat(withoutThink, opts.signal);
      return { content: res.content, thinking: res.thinking };
    }
    throw err;
  }
}

/** Plain text answer (think tags stripped, trimmed). */
export async function chatText(ollama: OllamaClient, model: string, messages: LlmMessage[], opts: LlmOptions = {}): Promise<string> {
  const res = await rawChat(ollama, model, messages, opts);
  return stripThinkTags(res.content).trim();
}

/** First JSON value in a model reply (code fences, leading prose and trailing garbage tolerated). */
export function extractJson(text: string): unknown | null {
  const cleaned = stripThinkTags(text).trim();
  if (!cleaned) return null;
  const direct = parseJsonLenient(cleaned);
  if (direct.ok) return direct.value;
  const start = cleaned.search(/[{[]/);
  if (start > 0) {
    const sliced = parseJsonLenient(cleaned.slice(start));
    if (sliced.ok) return sliced.value;
  }
  return null;
}

export interface JsonCallOptions<T> extends LlmOptions {
  /** returns the typed value or null when the JSON doesn't fit */
  validate(value: unknown): T | null;
  /** extra attempts after an invalid reply (default 2) */
  retries?: number;
}

/**
 * JSON-format call (`format` = JSON schema). Invalid or unparsable replies are retried with a short correction
 * message; throws when every attempt fails.
 */
export async function chatJson<T>(
  ollama: OllamaClient,
  model: string,
  messages: LlmMessage[],
  schema: Record<string, unknown>,
  opts: JsonCallOptions<T>,
): Promise<T> {
  const attempts = 1 + Math.max(0, opts.retries ?? 2);
  let convo = messages.slice();
  let lastProblem = 'no reply';
  for (let attempt = 0; attempt < attempts; attempt++) {
    throwIfAborted(opts.signal);
    let res: { content: string; thinking: string };
    try {
      res = await rawChat(ollama, model, convo, opts, schema);
    } catch (err) {
      if (isAbortError(err)) throw err;
      if (err instanceof OllamaError && err.code !== 'other') throw err;
      lastProblem = (err as Error).message;
      continue;
    }
    const parsed = extractJson(res.content) ?? extractJson(res.thinking);
    const value = parsed === null ? null : opts.validate(parsed);
    if (value !== null) return value;
    lastProblem = parsed === null ? 'the reply was not valid JSON' : 'the JSON did not match the requested structure';
    convo = [
      ...messages,
      { role: 'assistant', content: res.content.slice(0, 4000) },
      { role: 'user', content: `That reply was invalid (${lastProblem}). Reply again with only JSON matching the schema.` },
    ];
  }
  throw new Error(`${model} did not return usable JSON after ${attempts} attempts (${lastProblem}).`);
}

// ───────────────────────────── validators ─────────────────────────────

export function asString(v: unknown): string | null {
  return typeof v === 'string' && v.trim() ? v.trim() : null;
}

export function asStringArray(v: unknown, max = 1000): string[] | null {
  if (!Array.isArray(v)) return null;
  const out = v.filter((x): x is string => typeof x === 'string').map((s) => s.trim()).filter(Boolean);
  return out.slice(0, max);
}

export function asNumber(v: unknown): number | null {
  if (typeof v === 'number' && Number.isFinite(v)) return v;
  if (typeof v === 'string' && v.trim() && Number.isFinite(Number(v))) return Number(v);
  return null;
}
