import { OllamaError, type OllamaChatChunk, type OllamaChatRequest, type OllamaMessage, type OllamaToolCall } from '../ollama/types';
import type { StoredProvider } from './store';
import { imageMime, parseArgs, readSse } from './sse';

/**
 * Cloud chat APIs behind the Ollama chat contract: the agent loop sends an OllamaChatRequest and reads OllamaChatChunks
 * whatever the model is. `anthropicStream` speaks the Anthropic Messages API, `openaiStream` the OpenAI
 * /chat/completions API (OpenAI, Azure AI Foundry, OpenRouter, LM Studio, …).
 */

export interface ProviderCall {
  provider: StoredProvider;
  key: string;
  /** Model name without the `@provider/` prefix */
  model: string;
}

const ANTHROPIC_VERSION = '2023-06-01';
/** Output cap per answer when the caller sets none */
const DEFAULT_MAX_TOKENS = 16_000;

export function providerUrl(p: StoredProvider, pathPart: string): string {
  const url = new URL(p.baseUrl.replace(/\/+$/, '') + pathPart);
  if (p.apiVersion) url.searchParams.set('api-version', p.apiVersion);
  return url.toString();
}

export function authHeaders(p: StoredProvider, key: string): Record<string, string> {
  const h: Record<string, string> = {};
  if (key) {
    if (p.auth === 'bearer') h.Authorization = `Bearer ${key}`;
    else h[p.auth] = key;
  }
  if (p.kind === 'anthropic') h['anthropic-version'] = ANTHROPIC_VERSION;
  return h;
}

/** A failed fetch in plain words. Redirects are never followed, so the key cannot be passed on to another address. */
function unreachable(name: string, err: unknown): OllamaError {
  const cause = err instanceof Error && err.cause instanceof Error ? err.cause.message : '';
  const text = `${err instanceof Error ? err.message : String(err)} ${cause}`;
  if (/redirect/i.test(text)) {
    return new OllamaError(
      `${name} answered with a redirect to another address. Somnus does not follow redirects, so your key is not sent anywhere else. Check the base URL in Settings → Cloud models.`,
      null,
      'unreachable',
    );
  }
  return new OllamaError(`${name} could not be reached: ${cause || (err instanceof Error ? err.message : String(err))}`, null, 'unreachable');
}

async function post(call: ProviderCall, pathPart: string, body: unknown, signal?: AbortSignal): Promise<Response> {
  let res: Response;
  try {
    res = await fetch(providerUrl(call.provider, pathPart), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream', ...authHeaders(call.provider, call.key) },
      body: JSON.stringify(body),
      // Never follow a redirect: fetch would carry the x-api-key / api-key header to the new host.
      redirect: 'error',
      signal,
    });
  } catch (err) {
    if (signal?.aborted) throw new OllamaError('Stopped.', null, 'aborted');
    throw unreachable(call.provider.name, err);
  }
  if (!res.ok) throw await httpError(call, res);
  if (!res.body) throw new OllamaError(`${call.provider.name} sent an empty answer.`, res.status, 'other');
  return res;
}

/**
 * Posts and, when the service rejects a setting this model does not take (an output limit above its maximum,
 * `max_tokens` instead of `max_completion_tokens`, a temperature, `stream_options`), fixes the request and tries again.
 */
async function postAdjusting(call: ProviderCall, pathPart: string, body: Record<string, unknown>, signal?: AbortSignal): Promise<Response> {
  for (let attempt = 0; ; attempt++) {
    try {
      return await post(call, pathPart, body, signal);
    } catch (err) {
      if (attempt >= 3 || !(err instanceof OllamaError) || err.status !== 400 || !adjustRequest(body, err.message)) throw err;
    }
  }
}

/** Changes the request after a 400 that names the problem; false when there is nothing to change. Exported for tests. */
export function adjustRequest(body: Record<string, unknown>, message: string): boolean {
  if (/stream_options/i.test(message) && 'stream_options' in body) {
    delete body.stream_options;
    return true;
  }
  if (/max_completion_tokens/i.test(message) && 'max_tokens' in body) {
    body.max_completion_tokens = body.max_tokens;
    delete body.max_tokens;
    return true;
  }
  const limitKey = 'max_tokens' in body ? 'max_tokens' : 'max_completion_tokens' in body ? 'max_completion_tokens' : null;
  if (limitKey && /max_tokens|max_completion_tokens|output tokens|completion tokens/i.test(message)) {
    const requested = Number(body[limitKey]);
    const limits = (message.match(/\d+/g) ?? []).map(Number).filter((n) => n >= 256 && n < requested);
    if (limits.length) {
      body[limitKey] = Math.max(...limits);
      return true;
    }
  }
  if (/temperature/i.test(message) && 'temperature' in body) {
    delete body.temperature;
    return true;
  }
  return false;
}

/** The answer stopped without the service saying it was finished: a dropped connection, not a complete answer. */
function cutOff(name: string): OllamaError {
  return new OllamaError(`The connection to ${name} ended before the answer was finished. Try again.`, null, 'unreachable');
}

export async function httpError(call: { provider: StoredProvider; model?: string }, res: Response): Promise<OllamaError> {
  let detail = '';
  try {
    const text = await res.text();
    try {
      const j = JSON.parse(text) as { error?: { message?: string } | string; message?: string };
      detail = typeof j.error === 'string' ? j.error : (j.error?.message ?? j.message ?? text);
    } catch {
      detail = text;
    }
  } catch {
    /* no body */
  }
  detail = detail.replace(/\s+/g, ' ').trim().slice(0, 400);
  const name = call.provider.name;
  if (res.status === 401 || res.status === 403) return new OllamaError(`${name} refused the API key (HTTP ${res.status}). Check the key in Settings → Cloud models. ${detail}`.trim(), res.status, 'other');
  if (res.status === 404) return new OllamaError(`${name} does not know the model "${call.model ?? ''}" (HTTP 404). Check the model or deployment name. ${detail}`.trim(), res.status, 'model_not_found');
  if (res.status === 429) return new OllamaError(`${name} says too many requests or the quota is used up (HTTP 429). ${detail}`.trim(), res.status, 'other');
  return new OllamaError(`${name} returned HTTP ${res.status}: ${detail || res.statusText}`, res.status, 'other');
}

// ───────────────────────────── Anthropic ─────────────────────────────

interface AnthropicBlock {
  type: string;
  [k: string]: unknown;
}
interface AnthropicMessage {
  role: 'user' | 'assistant';
  content: AnthropicBlock[];
}

export function toAnthropic(messages: OllamaMessage[]): { system: string; messages: AnthropicMessage[] } {
  const system: string[] = [];
  const out: AnthropicMessage[] = [];
  let pendingIds: string[] = [];
  let callCounter = 0;
  const push = (role: 'user' | 'assistant', blocks: AnthropicBlock[]) => {
    if (blocks.length === 0) return;
    const last = out[out.length - 1];
    if (last && last.role === role) last.content.push(...blocks);
    else out.push({ role, content: blocks });
  };
  for (const m of messages) {
    if (m.role === 'system') {
      if (m.content.trim()) system.push(m.content);
      continue;
    }
    if (m.role === 'user') {
      const blocks: AnthropicBlock[] = (m.images ?? []).map((data) => ({ type: 'image', source: { type: 'base64', media_type: imageMime(data), data } }));
      if (m.content.trim() || blocks.length === 0) blocks.push({ type: 'text', text: m.content.trim() ? m.content : '(empty message)' });
      push('user', blocks);
      continue;
    }
    if (m.role === 'assistant') {
      const blocks: AnthropicBlock[] = [];
      if (m.content.trim()) blocks.push({ type: 'text', text: m.content });
      pendingIds = [];
      for (const c of m.tool_calls ?? []) {
        const id = c.id || `call_${++callCounter}`;
        pendingIds.push(id);
        blocks.push({ type: 'tool_use', id, name: c.function.name, input: parseArgs(c.function.arguments) });
      }
      push('assistant', blocks.length ? blocks : [{ type: 'text', text: '(no answer)' }]);
      continue;
    }
    // tool result
    const id = m.tool_call_id || pendingIds.shift() || `call_${++callCounter}`;
    if (m.tool_call_id) pendingIds = pendingIds.filter((x) => x !== m.tool_call_id);
    const content: AnthropicBlock[] = [{ type: 'text', text: m.content || '(no output)' }];
    for (const data of m.images ?? []) content.push({ type: 'image', source: { type: 'base64', media_type: imageMime(data), data } });
    push('user', [{ type: 'tool_result', tool_use_id: id, content }]);
  }
  if (out.length === 0 || out[0].role !== 'user') out.unshift({ role: 'user', content: [{ type: 'text', text: '(conversation continues)' }] });
  return { system: system.join('\n\n'), messages: out };
}

export async function* anthropicStream(call: ProviderCall, req: OllamaChatRequest, signal?: AbortSignal): AsyncGenerator<OllamaChatChunk> {
  const { system, messages } = toAnthropic(req.messages);
  const body: Record<string, unknown> = {
    model: call.model,
    max_tokens: req.options?.num_predict && req.options.num_predict > 0 ? req.options.num_predict : DEFAULT_MAX_TOKENS,
    messages,
    stream: true,
  };
  if (system) body.system = system;
  if (typeof req.options?.temperature === 'number') body.temperature = Math.min(1, Math.max(0, req.options.temperature));
  if (req.tools?.length) body.tools = req.tools.map((t) => ({ name: t.function.name, description: t.function.description, input_schema: t.function.parameters }));
  const res = await postAdjusting(call, '/v1/messages', body, signal);

  let inputTokens = 0;
  let outputTokens = 0;
  let stopReason: string | null = null;
  let finished = false;
  const tools = new Map<number, { id: string; name: string; json: string }>();
  const started = Date.now();
  for await (const ev of readSse(res.body!, signal)) {
    let data: Record<string, any>;
    try {
      data = JSON.parse(ev.data) as Record<string, any>;
    } catch {
      continue;
    }
    const type = (data.type as string) ?? ev.event;
    if (type === 'error') throw new OllamaError(`${call.provider.name}: ${data.error?.message ?? 'error during the answer'}`, null, 'other');
    if (type === 'message_start') inputTokens = Number(data.message?.usage?.input_tokens ?? 0);
    else if (type === 'content_block_start' && data.content_block?.type === 'tool_use') {
      tools.set(data.index as number, { id: data.content_block.id as string, name: data.content_block.name as string, json: '' });
    } else if (type === 'content_block_delta') {
      const d = data.delta ?? {};
      if (d.type === 'text_delta' && d.text) yield chunk(call, { content: d.text as string });
      else if (d.type === 'thinking_delta' && d.thinking) yield chunk(call, { content: '', thinking: d.thinking as string });
      else if (d.type === 'input_json_delta') {
        const t = tools.get(data.index as number);
        if (t) t.json += (d.partial_json as string) ?? '';
      }
    } else if (type === 'content_block_stop') {
      const t = tools.get(data.index as number);
      if (t) {
        tools.delete(data.index as number);
        const call1: OllamaToolCall = { id: t.id, function: { name: t.name, arguments: parseArgs(t.json || '{}') } };
        yield chunk(call, { content: '', tool_calls: [call1] });
      }
    } else if (type === 'message_delta') {
      if (data.delta?.stop_reason) stopReason = data.delta.stop_reason as string;
      if (data.usage?.output_tokens != null) outputTokens = Number(data.usage.output_tokens);
    } else if (type === 'message_stop') finished = true;
  }
  if (!finished && !stopReason) throw cutOff(call.provider.name);
  yield done(call, stopReason === 'max_tokens' ? 'length' : 'stop', inputTokens, outputTokens, started);
}

// ───────────────────────────── OpenAI-compatible ─────────────────────────────

export function toOpenAi(messages: OllamaMessage[]): Record<string, unknown>[] {
  let pendingIds: string[] = [];
  let counter = 0;
  return messages.map((m) => {
    if (m.role === 'system') return { role: 'system', content: m.content };
    if (m.role === 'user') {
      if (!m.images?.length) return { role: 'user', content: m.content };
      return {
        role: 'user',
        content: [
          ...(m.content ? [{ type: 'text', text: m.content }] : []),
          ...m.images.map((data) => ({ type: 'image_url', image_url: { url: `data:${imageMime(data)};base64,${data}` } })),
        ],
      };
    }
    if (m.role === 'assistant') {
      pendingIds = [];
      const calls = (m.tool_calls ?? []).map((c) => {
        const id = c.id || `call_${++counter}`;
        pendingIds.push(id);
        const args = typeof c.function.arguments === 'string' ? c.function.arguments : JSON.stringify(c.function.arguments ?? {});
        return { id, type: 'function', function: { name: c.function.name, arguments: args } };
      });
      return calls.length ? { role: 'assistant', content: m.content || null, tool_calls: calls } : { role: 'assistant', content: m.content };
    }
    const id = m.tool_call_id || pendingIds.shift() || `call_${++counter}`;
    if (m.tool_call_id) pendingIds = pendingIds.filter((x) => x !== m.tool_call_id);
    return { role: 'tool', tool_call_id: id, content: m.content || '(no output)' };
  });
}

export async function* openaiStream(call: ProviderCall, req: OllamaChatRequest, signal?: AbortSignal): AsyncGenerator<OllamaChatChunk> {
  const body: Record<string, unknown> = {
    model: call.model,
    messages: toOpenAi(req.messages),
    stream: true,
    stream_options: { include_usage: true },
  };
  if (typeof req.options?.temperature === 'number') body.temperature = req.options.temperature;
  if (req.options?.num_predict && req.options.num_predict > 0) body.max_tokens = req.options.num_predict;
  if (req.tools?.length) body.tools = req.tools;
  const res = await postAdjusting(call, '/chat/completions', body, signal);

  const tools = new Map<number, { id: string; name: string; args: string }>();
  let finish: string | null = null;
  let sawDone = false;
  let inputTokens = 0;
  let outputTokens = 0;
  const started = Date.now();
  const flushTools = function* () {
    const calls = [...tools.entries()].sort((a, b) => a[0] - b[0]).map(([, t]) => ({ id: t.id, function: { name: t.name, arguments: parseArgs(t.args || '{}') } }));
    tools.clear();
    if (calls.length) yield chunk(call, { content: '', tool_calls: calls });
  };
  for await (const ev of readSse(res.body!, signal)) {
    if (ev.data === '[DONE]') {
      sawDone = true;
      break;
    }
    let data: Record<string, any>;
    try {
      data = JSON.parse(ev.data) as Record<string, any>;
    } catch {
      continue;
    }
    if (data.error) throw new OllamaError(`${call.provider.name}: ${data.error.message ?? String(data.error)}`, null, 'other');
    if (data.usage) {
      inputTokens = Number(data.usage.prompt_tokens ?? inputTokens);
      outputTokens = Number(data.usage.completion_tokens ?? outputTokens);
    }
    const choice = data.choices?.[0];
    if (!choice) continue;
    const d = choice.delta ?? {};
    const reasoning = d.reasoning_content ?? d.reasoning;
    if (typeof reasoning === 'string' && reasoning) yield chunk(call, { content: '', thinking: reasoning });
    if (typeof d.content === 'string' && d.content) yield chunk(call, { content: d.content });
    for (const tc of (d.tool_calls ?? []) as { index?: number; id?: string; function?: { name?: string; arguments?: string } }[]) {
      const i = toolSlot(tools, tc.index, tc.id);
      const t = tools.get(i) ?? { id: '', name: '', args: '' };
      if (tc.id) t.id = tc.id;
      // The name comes whole (some servers repeat it on every piece): set it, don't append.
      if (tc.function?.name) t.name = tc.function.name;
      if (tc.function?.arguments) t.args += tc.function.arguments;
      tools.set(i, t);
    }
    if (choice.finish_reason) finish = choice.finish_reason as string;
  }
  if (!sawDone && !finish) throw cutOff(call.provider.name);
  yield* flushTools();
  yield done(call, finish === 'length' ? 'length' : 'stop', inputTokens, outputTokens, started);
}

/** Which tool call a streamed piece belongs to: its index, else the call with its id, else a new call for a new id. */
function toolSlot(tools: Map<number, { id: string }>, index: number | undefined, id: string | undefined): number {
  if (typeof index === 'number') return index;
  if (id) {
    for (const [i, t] of tools) if (t.id === id) return i;
    return tools.size === 0 ? 0 : Math.max(...tools.keys()) + 1;
  }
  return tools.size === 0 ? 0 : Math.max(...tools.keys());
}

// ───────────────────────────── shared ─────────────────────────────

function chunk(call: ProviderCall, message: { content: string; thinking?: string; tool_calls?: OllamaToolCall[] }): OllamaChatChunk {
  return { model: call.model, message: { role: 'assistant', ...message }, done: false };
}

function done(call: ProviderCall, reason: string, inputTokens: number, outputTokens: number, started: number): OllamaChatChunk {
  return {
    model: call.model,
    message: { role: 'assistant', content: '' },
    done: true,
    done_reason: reason,
    prompt_eval_count: inputTokens,
    eval_count: outputTokens,
    eval_duration: (Date.now() - started) * 1e6,
  };
}

/** Model names the service offers for this key (Anthropic /v1/models, OpenAI /models). */
export async function fetchProviderModels(provider: StoredProvider, key: string, signal?: AbortSignal): Promise<string[]> {
  const pathPart = provider.kind === 'anthropic' ? '/v1/models?limit=100' : '/models';
  let res: Response;
  try {
    res = await fetch(providerUrl(provider, pathPart), { headers: { Accept: 'application/json', ...authHeaders(provider, key) }, redirect: 'error', signal });
  } catch (err) {
    throw unreachable(provider.name, err);
  }
  if (!res.ok) throw await httpError({ provider }, res);
  const j = (await res.json()) as { data?: { id?: string }[] };
  return (j.data ?? []).map((m) => m.id).filter((x): x is string => typeof x === 'string' && x.length > 0);
}
