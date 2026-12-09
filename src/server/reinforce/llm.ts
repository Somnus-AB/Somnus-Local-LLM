import { clampContextWindow, resolveThink } from '../ollama/models';
import type { OllamaClient, OllamaMessage, OllamaThink } from '../ollama/types';
import type { ModelInfo } from '../../shared/protocol';

/**
 * Structured model calls for Reinforce (planning, judging, reflection, suggestions): Ollama `format` JSON schema,
 * tolerant JSON extraction/repair, validation, and one corrective retry when the reply is unusable.
 */

export class ModelJsonError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ModelJsonError';
  }
}

export function isAbortLike(err: unknown): boolean {
  if (!err || typeof err !== 'object') return false;
  const e = err as { name?: unknown; code?: unknown };
  return e.name === 'AbortError' || (e.name === 'OllamaError' && e.code === 'aborted') || e.code === 'ABORT_ERR';
}

export function abortError(): DOMException {
  return new DOMException('Aborted', 'AbortError');
}

export function throwIfAborted(signal: AbortSignal | undefined): void {
  if (signal?.aborted) throw abortError();
}

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

// ───────────────────────────── JSON extraction & repair ─────────────────────────────

function tryParse(text: string): { ok: true; value: unknown } | { ok: false } {
  try {
    return { ok: true, value: JSON.parse(text) };
  } catch {
    return { ok: false };
  }
}

/** Removes `<think>…</think>` blocks and stray think tags. */
export function stripThinkBlocks(text: string): string {
  return text.replace(/<think\s*>[\s\S]*?<\/think\s*>/gi, '').replace(/<\/?think\s*>/gi, '');
}

/** The first balanced `{…}` / `[…]` (string-aware), or the unterminated rest starting at the first opener. */
export function findJsonCandidate(text: string): string | null {
  const start = text.search(/[{[]/);
  if (start < 0) return null;
  const stack: string[] = [];
  let inString = false;
  let escaped = false;
  for (let i = start; i < text.length; i++) {
    const ch = text[i];
    if (inString) {
      if (escaped) escaped = false;
      else if (ch === '\\') escaped = true;
      else if (ch === '"') inString = false;
      continue;
    }
    if (ch === '"') inString = true;
    else if (ch === '{' || ch === '[') stack.push(ch === '{' ? '}' : ']');
    else if (ch === '}' || ch === ']') {
      if (stack.pop() !== ch) return text.slice(start, i + 1);
      if (stack.length === 0) return text.slice(start, i + 1);
    }
  }
  return text.slice(start);
}

/** Best-effort fixes for common model JSON mistakes: smart quotes, comments, trailing commas, truncated output. */
export function repairJsonText(text: string): string {
  let t = text
    .replace(/[“”]/g, '"')
    .replace(/^\s*\/\/.*$/gm, '')
    .replace(/,\s*([}\]])/g, '$1');
  // Close an unterminated string and any unclosed brackets (output cut off by num_predict).
  const stack: string[] = [];
  let inString = false;
  let escaped = false;
  for (const ch of t) {
    if (inString) {
      if (escaped) escaped = false;
      else if (ch === '\\') escaped = true;
      else if (ch === '"') inString = false;
      continue;
    }
    if (ch === '"') inString = true;
    else if (ch === '{') stack.push('}');
    else if (ch === '[') stack.push(']');
    else if ((ch === '}' || ch === ']') && stack[stack.length - 1] === ch) stack.pop();
  }
  if (inString) t += '"';
  t = t.replace(/,\s*$/, '');
  while (stack.length) {
    t = t.replace(/,\s*$/, '');
    t += stack.pop();
  }
  return t.replace(/,\s*([}\]])/g, '$1');
}

/** Parses JSON from a model reply (code fences, prose around the object and small syntax errors tolerated). */
export function extractJson(raw: string): unknown {
  let text = stripThinkBlocks(raw).replace(/^﻿/, '').trim();
  if (!text) throw new Error('the reply was empty');
  const fence = /```(?:json|JSON)?\s*([\s\S]*?)```/.exec(text);
  if (fence && fence[1].trim()) text = fence[1].trim();
  const direct = tryParse(text);
  if (direct.ok) return direct.value;
  const candidate = findJsonCandidate(text);
  if (candidate) {
    const parsed = tryParse(candidate);
    if (parsed.ok) return parsed.value;
    const repaired = tryParse(repairJsonText(candidate));
    if (repaired.ok) return repaired.value;
  }
  throw new Error('the reply was not valid JSON');
}

// ───────────────────────────── validation helpers ─────────────────────────────

export function asObject(value: unknown, what = 'reply'): Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    throw new Error(`the ${what} must be a JSON object`);
  }
  return value as Record<string, unknown>;
}

export function asText(value: unknown, maxChars = 20_000): string {
  let s = '';
  if (typeof value === 'string') s = value;
  else if (typeof value === 'number' || typeof value === 'boolean') s = String(value);
  else if (Array.isArray(value)) s = value.filter((v) => typeof v === 'string').join('\n');
  s = s.trim();
  return s.length > maxChars ? `${s.slice(0, maxChars - 1)}…` : s;
}

export function asTextList(value: unknown, maxItems: number, maxChars = 500): string[] {
  let items: unknown[] = [];
  if (Array.isArray(value)) items = value;
  else if (typeof value === 'string') items = value.split(/\r?\n/);
  const out: string[] = [];
  for (const item of items) {
    const text = asText(item, maxChars).replace(/^(?:[-*•]|\d{1,3}[.)])\s+/, '').trim();
    if (text) out.push(text);
    if (out.length >= maxItems) break;
  }
  return out;
}

/** A 0–100 score (numbers or numeric strings, "85/100", "85%"); null when not a number. */
export function asScore(value: unknown): number | null {
  let n: number = Number.NaN;
  if (typeof value === 'number') n = value;
  else if (typeof value === 'string') {
    const m = /-?\d+(?:\.\d+)?/.exec(value);
    if (m) n = Number(m[0]);
  }
  if (!Number.isFinite(n)) return null;
  return Math.min(100, Math.max(0, Math.round(n * 10) / 10));
}

// ───────────────────────────── the call ─────────────────────────────

export interface JsonCallOptions<T> {
  ollama: OllamaClient;
  model: string;
  system: string;
  user: string;
  /** JSON schema passed as Ollama `format` */
  schema: Record<string, unknown>;
  /** Validates/normalizes the parsed JSON; throw an Error (message shown to the model on retry) when unusable */
  validate(value: unknown): T;
  signal?: AbortSignal;
  keepAlive?: string | null;
  /** num_ctx (default 16384, clamped to the model's maximum) */
  numCtx?: number;
  temperature?: number;
  /** base64 images for the user message (only for vision models) */
  images?: string[];
  /** Total attempts including corrective retries (default 2) */
  maxAttempts?: number;
  numPredict?: number;
}

async function lookupModel(ollama: OllamaClient, name: string, signal?: AbortSignal): Promise<ModelInfo | null> {
  try {
    return await ollama.getModel(name);
  } catch (err) {
    if (isAbortLike(err) || signal?.aborted) throw abortError();
    return null;
  }
}

/** Calls the model with a JSON schema and returns the validated value. Throws ModelJsonError or an AbortError. */
export async function callModelJson<T>(opts: JsonCallOptions<T>): Promise<T> {
  const model = opts.model.trim();
  if (!model) throw new ModelJsonError('No model is selected for this step.');
  throwIfAborted(opts.signal);
  const info = await lookupModel(opts.ollama, model, opts.signal);
  let think: OllamaThink | undefined = resolveThink(info, 'off');
  const numCtx = clampContextWindow(opts.numCtx ?? 16384, info);
  const messages: OllamaMessage[] = [
    { role: 'system', content: opts.system },
    { role: 'user', content: opts.user, ...(opts.images?.length ? { images: opts.images } : {}) },
  ];
  const attempts = Math.max(1, Math.floor(opts.maxAttempts ?? 2));
  let lastProblem = 'no reply';
  let thinkRetried = false;
  for (let attempt = 1; attempt <= attempts; attempt++) {
    throwIfAborted(opts.signal);
    let content: string;
    try {
      const result = await opts.ollama.chat(
        {
          model,
          messages,
          stream: true,
          format: opts.schema,
          ...(think !== undefined ? { think } : {}),
          ...(opts.keepAlive ? { keep_alive: opts.keepAlive } : {}),
          options: {
            num_ctx: numCtx,
            temperature: opts.temperature ?? 0.2,
            ...(opts.numPredict ? { num_predict: opts.numPredict } : {}),
          },
        },
        opts.signal,
      );
      content = result.content.trim() ? result.content : result.thinking;
    } catch (err) {
      if (isAbortLike(err) || opts.signal?.aborted) throw abortError();
      const code = (err as { code?: unknown }).code;
      if (think !== undefined && !thinkRetried && (code === 'think_unsupported' || /think/i.test(errorText(err)))) {
        think = undefined;
        thinkRetried = true;
        attempt--;
        continue;
      }
      throw new ModelJsonError(`${model}: ${errorText(err)}`);
    }
    try {
      return opts.validate(extractJson(content));
    } catch (err) {
      lastProblem = errorText(err);
      messages.push({ role: 'assistant', content: content.slice(0, 6000) });
      messages.push({
        role: 'user',
        content: `That reply could not be used: ${lastProblem}. Reply again with ONLY one JSON object in the required format — no explanations, no code fences.`,
      });
    }
  }
  throw new ModelJsonError(`${model} did not return usable JSON (${lastProblem}).`);
}
