import http from 'node:http';
import https from 'node:https';
import type { ModelInfo } from '../../shared/protocol';
import { architectureFromModelInfo, contextLengthFromModelInfo, capabilitiesFromList, mapShowToModelInfo, mapTagToModelInfo, supportedEffortsFor } from './models';
import {
  OllamaError,
  type OllamaChatChunk,
  type OllamaChatRequest,
  type OllamaChatResult,
  type OllamaClient,
  type OllamaErrorCode,
  type OllamaToolCall,
} from './types';

/** HTTP client for the Ollama API (SPEC.md §4). Uses node:http so long model loads never hit fetch timeouts. */

const MODEL_CACHE_MS = 30_000;
const METADATA_TIMEOUT_MS = 15_000;
const SHOW_CONCURRENCY = 4;
/**
 * A chat stream that delivers no byte for this long is abandoned as unreachable (a wedged model runner or a
 * half-open socket after sleep/wake never closes the connection by itself; without this a builder turn, an operator
 * turn or a judge call would hang forever and no autopilot retry could ever fire).
 */
export const STREAM_IDLE_TIMEOUT_MS = 5 * 60_000;

export interface OllamaClientOptions {
  /** idle limit of chat streams (default {@link STREAM_IDLE_TIMEOUT_MS}; 0 = no limit) */
  streamIdleTimeoutMs?: number;
}

export function classifyOllamaError(status: number | null, message: string): OllamaErrorCode {
  // A rejected tool call quotes the model's own text (raw='…'), which may contain any of the words below.
  if (/^\s*error parsing tool call/i.test(message)) return 'other';
  const m = message.toLowerCase();
  if (m.includes('does not support tools')) return 'tools_unsupported';
  if (m.includes('does not support thinking') || (status === 400 && m.includes('think'))) return 'think_unsupported';
  if (m.includes('out of memory') || m.includes('requires more system memory') || m.includes('memory')) {
    return 'out_of_memory';
  }
  if (status === 404 || m.includes('not found')) return 'model_not_found';
  return 'other';
}

/** True for OllamaError('aborted'), DOMException AbortError and Node abort errors. */
export function isAbortError(e: unknown): boolean {
  if (e instanceof OllamaError) return e.code === 'aborted';
  if (!e || typeof e !== 'object') return false;
  const err = e as { name?: unknown; code?: unknown };
  return err.name === 'AbortError' || err.code === 'ABORT_ERR';
}

export function normalizeBaseUrl(url: string): string {
  let u = (url || '').trim();
  if (!u) u = 'http://127.0.0.1:11434';
  if (!/^[a-z][a-z0-9+.-]*:\/\//i.test(u)) {
    // OLLAMA_HOST style: "0.0.0.0", "localhost:11434"
    u = 'http://' + u;
    try {
      const parsed = new URL(u);
      if (!parsed.port) parsed.port = '11434';
      u = parsed.toString();
    } catch {
      /* leave as is; request will report the invalid URL */
    }
  }
  try {
    const parsed = new URL(u);
    if (parsed.hostname === '0.0.0.0') parsed.hostname = '127.0.0.1';
    u = parsed.toString();
  } catch {
    /* ignore */
  }
  return u.replace(/\/+$/, '');
}

function abortError(): Error {
  const e = new Error('The operation was aborted');
  e.name = 'AbortError';
  return e;
}

const NETWORK_CODES = new Set([
  'ECONNREFUSED',
  'ENOTFOUND',
  'EHOSTUNREACH',
  'ENETUNREACH',
  'ECONNRESET',
  'ETIMEDOUT',
  'EAI_AGAIN',
  'EPIPE',
  'EADDRNOTAVAIL',
]);

function unreachable(baseUrl: string): OllamaError {
  return new OllamaError(`Can't reach Ollama at ${baseUrl}. Is it running?`, null, 'unreachable');
}

function mapNetworkError(err: unknown, baseUrl: string): OllamaError {
  if (err instanceof OllamaError) return err;
  if (isAbortError(err)) return new OllamaError('Request aborted', null, 'aborted');
  const code = (err as { code?: string } | null)?.code;
  if (code && NETWORK_CODES.has(code)) return unreachable(baseUrl);
  const msg = err instanceof Error ? err.message : String(err);
  return new OllamaError(`Request to Ollama at ${baseUrl} failed: ${msg}`, null, 'unreachable');
}

function httpError(status: number, bodyText: string): OllamaError {
  let message = bodyText.trim();
  try {
    const parsed = JSON.parse(bodyText);
    if (parsed && typeof parsed.error === 'string') message = parsed.error;
  } catch {
    /* not JSON */
  }
  if (!message) message = `HTTP ${status}`;
  if (message.length > 2000) message = message.slice(0, 2000) + '…';
  return new OllamaError(message, status, classifyOllamaError(status, message));
}

interface OpenResponse {
  status: number;
  body: http.IncomingMessage;
  /** Detach the abort listener (call when done with the response) */
  dispose(): void;
}

function openRequest(
  baseUrl: string,
  path: string,
  method: 'GET' | 'POST',
  payload: unknown,
  signal: AbortSignal,
): Promise<OpenResponse> {
  return new Promise<OpenResponse>((resolve, reject) => {
    if (signal.aborted) {
      reject(new OllamaError('Request aborted', null, 'aborted'));
      return;
    }
    let url: URL;
    try {
      url = new URL(baseUrl + path);
    } catch {
      reject(new OllamaError(`Invalid Ollama URL: ${baseUrl}`, null, 'unreachable'));
      return;
    }
    const lib = url.protocol === 'https:' ? https : http;
    const body = payload === undefined ? undefined : Buffer.from(JSON.stringify(payload), 'utf8');
    const headers: Record<string, string> = { accept: 'application/json, application/x-ndjson' };
    if (body) {
      headers['content-type'] = 'application/json';
      headers['content-length'] = String(body.length);
    }

    let settled = false;
    let response: http.IncomingMessage | null = null;
    let req: http.ClientRequest;
    try {
      req = lib.request(url, { method, headers });
    } catch (e) {
      reject(mapNetworkError(e, baseUrl));
      return;
    }

    const onAbort = () => {
      const err = abortError();
      response?.destroy(err);
      req.destroy(err);
      if (!settled) {
        settled = true;
        reject(new OllamaError('Request aborted', null, 'aborted'));
      }
    };
    const dispose = () => signal.removeEventListener('abort', onAbort);
    signal.addEventListener('abort', onAbort, { once: true });

    // Keep an error listener for the whole lifetime of the request (errors after the response are surfaced by the
    // response stream; an unhandled 'error' event would crash the process).
    req.on('error', (err) => {
      if (settled) return;
      settled = true;
      dispose();
      reject(signal.aborted ? new OllamaError('Request aborted', null, 'aborted') : mapNetworkError(err, baseUrl));
    });
    req.on('response', (res) => {
      response = res;
      res.on('error', () => {
        /* surfaced through the async iterator / readAll */
      });
      if (settled) {
        res.destroy();
        return;
      }
      settled = true;
      resolve({ status: res.statusCode ?? 0, body: res, dispose });
    });
    req.end(body);
  });
}

async function readAll(res: http.IncomingMessage, maxBytes = 50 * 1024 * 1024): Promise<string> {
  const chunks: Buffer[] = [];
  let total = 0;
  for await (const chunk of res) {
    const buf = typeof chunk === 'string' ? Buffer.from(chunk) : (chunk as Buffer);
    total += buf.length;
    if (total > maxBytes) {
      res.destroy();
      throw new OllamaError('Response from Ollama is too large', res.statusCode ?? null, 'other');
    }
    chunks.push(buf);
  }
  return Buffer.concat(chunks).toString('utf8');
}

async function mapLimit<T, R>(items: T[], limit: number, fn: (item: T) => Promise<R>): Promise<R[]> {
  const results = new Array<R>(items.length);
  let next = 0;
  const workers = Array.from({ length: Math.min(limit, items.length) }, async () => {
    while (next < items.length) {
      const i = next++;
      results[i] = await fn(items[i]);
    }
  });
  await Promise.all(workers);
  return results;
}

export function createOllamaClient(baseUrlInput: string, clientOptions: OllamaClientOptions = {}): OllamaClient {
  const baseUrl = normalizeBaseUrl(baseUrlInput);
  const idleTimeoutMs = clientOptions.streamIdleTimeoutMs ?? STREAM_IDLE_TIMEOUT_MS;
  let cache: { at: number; models: ModelInfo[] } | null = null;
  let inflight: Promise<ModelInfo[]> | null = null;
  const showCache = new Map<string, { modifiedAt: string; show: any }>();

  async function requestJson(path: string, method: 'GET' | 'POST', payload?: unknown, outer?: AbortSignal): Promise<any> {
    const timeout = AbortSignal.timeout(METADATA_TIMEOUT_MS);
    const signal = outer ? AbortSignal.any([outer, timeout]) : timeout;
    let open: OpenResponse | undefined;
    try {
      open = await openRequest(baseUrl, path, method, payload, signal);
      const text = await readAll(open.body);
      if (open.status >= 400) throw httpError(open.status, text);
      try {
        return JSON.parse(text);
      } catch {
        throw new OllamaError(`Unexpected response from ${baseUrl}${path} (not JSON). Is this an Ollama server?`, open.status, 'other');
      }
    } catch (e) {
      if (timeout.aborted && !outer?.aborted) {
        throw new OllamaError(`Ollama at ${baseUrl} did not respond within ${METADATA_TIMEOUT_MS / 1000}s`, null, 'unreachable');
      }
      if (outer?.aborted) throw new OllamaError('Request aborted', null, 'aborted');
      if (e instanceof OllamaError) throw e;
      throw mapNetworkError(e, baseUrl);
    } finally {
      open?.dispose();
    }
  }

  async function show(name: string, modifiedAt: string | null): Promise<any> {
    const cached = showCache.get(name);
    if (cached && modifiedAt !== null && cached.modifiedAt === modifiedAt) return cached.show;
    const result = await requestJson('/api/show', 'POST', { model: name });
    showCache.set(name, { modifiedAt: modifiedAt ?? String(result?.modified_at ?? ''), show: result });
    return result;
  }

  async function fetchModels(): Promise<ModelInfo[]> {
    const json = await requestJson('/api/tags', 'GET');
    const tags: any[] = Array.isArray(json?.models) ? json.models : [];
    const models = await mapLimit(tags, SHOW_CONCURRENCY, async (tag) => {
      let info = mapTagToModelInfo(tag);
      const missingCaps = !Array.isArray(tag?.capabilities);
      if (info.name && (missingCaps || info.contextLength === null || !info.architecture)) {
        try {
          const s = await show(info.name, typeof tag?.modified_at === 'string' ? tag.modified_at : null);
          const capabilities = missingCaps ? capabilitiesFromList(s?.capabilities) : info.capabilities;
          info = {
            ...info,
            capabilities,
            contextLength: info.contextLength ?? contextLengthFromModelInfo(s?.model_info),
            architecture: info.architecture ?? architectureFromModelInfo(s?.model_info),
            supportedEfforts: supportedEffortsFor(info.family, info.name, capabilities.thinking),
          };
        } catch {
          /* keep what the tag had */
        }
      }
      return info;
    });
    return models.filter((m) => m.name).sort((a, b) => a.name.localeCompare(b.name));
  }

  async function listModels(refresh = false): Promise<ModelInfo[]> {
    if (!refresh && cache && Date.now() - cache.at < MODEL_CACHE_MS) return cache.models;
    if (!inflight) {
      inflight = fetchModels()
        .then((models) => {
          cache = { at: Date.now(), models };
          return models;
        })
        .finally(() => {
          inflight = null;
        });
    }
    return inflight;
  }

  function findModel(models: ModelInfo[], name: string): ModelInfo | undefined {
    const wanted = name.trim();
    const withTag = wanted.includes(':') ? wanted : `${wanted}:latest`;
    return models.find((m) => m.name === wanted) ?? models.find((m) => m.name === withTag);
  }

  async function getModel(name: string): Promise<ModelInfo | null> {
    if (!name || !name.trim()) return null;
    try {
      const found = findModel(await listModels(false), name);
      if (found) return found;
    } catch (e) {
      if (e instanceof OllamaError && e.code === 'unreachable') return null;
    }
    try {
      const s = await show(name.trim(), null);
      return mapShowToModelInfo(name.trim(), s);
    } catch {
      return null;
    }
  }

  async function version(): Promise<string> {
    const json = await requestJson('/api/version', 'GET');
    if (typeof json?.version !== 'string') {
      throw new OllamaError(`Unexpected response from ${baseUrl}/api/version. Is this an Ollama server?`, 200, 'other');
    }
    return json.version;
  }

  async function* chatStream(req: OllamaChatRequest, signal?: AbortSignal): AsyncGenerator<OllamaChatChunk, void, unknown> {
    if (signal?.aborted) throw new OllamaError('Request aborted', null, 'aborted');
    const controller = new AbortController();
    const onAbort = () => controller.abort();
    signal?.addEventListener('abort', onAbort, { once: true });
    let open: OpenResponse | undefined;
    let finished = false;
    // inactivity guard: re-armed on every received piece, aborts the request when Ollama goes silent
    let idleTimer: NodeJS.Timeout | null = null;
    let idleExpired = false;
    let streamOver = false;
    const armIdle = () => {
      if (idleTimer) clearTimeout(idleTimer);
      idleTimer = null;
      if (!(idleTimeoutMs > 0) || streamOver) return;
      idleTimer = setTimeout(() => {
        idleExpired = true;
        controller.abort();
      }, idleTimeoutMs);
      idleTimer.unref?.();
    };
    const idleError = () =>
      new OllamaError(
        `Ollama at ${baseUrl} did not respond within ${idleTimeoutMs >= 1000 ? `${Math.round(idleTimeoutMs / 1000)} s` : `${idleTimeoutMs} ms`} (no data while streaming — the model runner may be hung).`,
        null,
        'unreachable',
      );
    try {
      armIdle();
      open = await openRequest(baseUrl, '/api/chat', 'POST', { ...req, stream: true }, controller.signal);
      if (open.status >= 400) throw httpError(open.status, await readAll(open.body, 1024 * 1024));

      const status = open.status;
      const decoder = new TextDecoder('utf-8');
      let buffer = '';
      let sawDone = false;
      const parseLine = (line: string): OllamaChatChunk => {
        let obj: any;
        try {
          obj = JSON.parse(line);
        } catch {
          throw new OllamaError(
            `Unexpected data from Ollama: ${line.slice(0, 200)}`,
            status,
            'other',
          );
        }
        if (obj && typeof obj.error === 'string' && obj.error) {
          throw new OllamaError(obj.error, status, classifyOllamaError(null, obj.error));
        }
        return obj as OllamaChatChunk;
      };

      for await (const piece of open.body) {
        armIdle();
        buffer += decoder.decode(typeof piece === 'string' ? Buffer.from(piece) : (piece as Buffer), { stream: true });
        let nl: number;
        while ((nl = buffer.indexOf('\n')) >= 0) {
          const line = buffer.slice(0, nl).trim();
          buffer = buffer.slice(nl + 1);
          if (!line) continue;
          const chunk = parseLine(line);
          if (chunk.done) sawDone = true;
          yield chunk;
        }
      }
      buffer += decoder.decode();
      const tail = buffer.trim();
      if (tail) {
        const chunk = parseLine(tail);
        if (chunk.done) sawDone = true;
        yield chunk;
      }
      if (!sawDone) {
        if (signal?.aborted) throw new OllamaError('Request aborted', null, 'aborted');
        if (idleExpired) throw idleError();
        throw new OllamaError(
          'The connection to Ollama closed before the response finished (the model runner may have crashed).',
          null,
          'other',
        );
      }
      finished = true;
    } catch (e) {
      if (signal?.aborted) throw new OllamaError('Request aborted', null, 'aborted');
      if (idleExpired) throw idleError();
      if (isAbortError(e)) throw new OllamaError('Request aborted', null, 'aborted');
      if (e instanceof OllamaError) throw e;
      const code = (e as { code?: string } | null)?.code;
      if (code === 'ECONNRESET' || (e instanceof Error && /aborted|socket hang up/i.test(e.message))) {
        throw new OllamaError(`Lost the connection to Ollama at ${baseUrl} while streaming.`, null, 'unreachable');
      }
      throw mapNetworkError(e, baseUrl);
    } finally {
      streamOver = true;
      if (idleTimer) clearTimeout(idleTimer);
      idleTimer = null;
      signal?.removeEventListener('abort', onAbort);
      if (!finished) controller.abort();
      open?.dispose();
    }
  }

  async function chat(req: OllamaChatRequest, signal?: AbortSignal): Promise<OllamaChatResult> {
    const result: OllamaChatResult = {
      content: '',
      thinking: '',
      toolCalls: [],
      doneReason: null,
      promptEvalCount: 0,
      evalCount: 0,
      evalDurationNs: 0,
    };
    for await (const chunk of chatStream(req, signal)) {
      if (chunk.message) {
        if (chunk.message.content) result.content += chunk.message.content;
        if (chunk.message.thinking) result.thinking += chunk.message.thinking;
        if (Array.isArray(chunk.message.tool_calls)) result.toolCalls.push(...(chunk.message.tool_calls as OllamaToolCall[]));
      }
      if (chunk.done) {
        result.doneReason = chunk.done_reason ?? null;
        result.promptEvalCount = chunk.prompt_eval_count ?? 0;
        result.evalCount = chunk.eval_count ?? 0;
        result.evalDurationNs = chunk.eval_duration ?? 0;
      }
    }
    return result;
  }

  return {
    baseUrl,
    version,
    listModels,
    getModel,
    chatStream,
    chat,
  };
}
