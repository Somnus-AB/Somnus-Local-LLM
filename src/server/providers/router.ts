import type { ModelInfo } from '../../shared/protocol';
import { parseProviderModel, providerModelName } from '../../shared/providers';
import { OllamaError, type OllamaChatChunk, type OllamaChatRequest, type OllamaChatResult, type OllamaClient, type OllamaToolCall } from '../ollama/types';
import { anthropicStream, openaiStream } from './adapters';
import type { ProviderStore, StoredProvider } from './store';

/**
 * An OllamaClient that sends `@<provider>/<model>` names to the user's cloud providers and everything else to Ollama, so
 * Chat, Code, Reinforce and every helper that takes a model name work with cloud models unchanged. `listModels` stays
 * local-only (GPU-fit fallbacks and training must never pick a paid model on their own); the pickers get the cloud
 * models from `cloudModels()`.
 */

export function cloudModelInfo(p: StoredProvider, model: string): ModelInfo {
  return {
    name: providerModelName(p.id, model),
    family: p.name,
    parameterSize: '',
    quantization: '',
    sizeBytes: 0,
    contextLength: p.contextLength,
    architecture: null,
    capabilities: { completion: true, tools: true, thinking: false, vision: p.kind === 'anthropic' || /gpt-4o|gpt-4\.1|gpt-5|vision|vl/i.test(model) },
    isCloud: true,
    modifiedAt: '',
    supportedEfforts: [],
  };
}

/** Models of enabled providers that have a key (or need none: services on this PC). */
export function cloudModels(store: ProviderStore): ModelInfo[] {
  const out: ModelInfo[] = [];
  for (const view of store.list()) {
    const p = store.get(view.id)!;
    if (!p.enabled || !usable(p)) continue;
    for (const m of p.models) out.push(cloudModelInfo(p, m));
  }
  return out;
}

function usable(p: StoredProvider): boolean {
  if (p.key) return true;
  try {
    const host = new URL(p.baseUrl).hostname;
    return host === 'localhost' || host === '127.0.0.1' || host === '[::1]';
  } catch {
    return false;
  }
}

export function createRoutedClient(local: OllamaClient, store: ProviderStore): OllamaClient {
  async function resolve(name: string) {
    const parsed = parseProviderModel(name);
    if (!parsed) return null;
    const p = store.get(parsed.providerId);
    if (!p) throw new OllamaError(`The cloud provider "${parsed.providerId}" is not set up. Add it in Settings → Cloud models, or pick another model.`, null, 'model_not_found');
    if (!p.enabled) throw new OllamaError(`${p.name} is turned off in Settings → Cloud models.`, null, 'model_not_found');
    const key = await store.key(p.id);
    if (!key && !usable(p)) throw new OllamaError(`${p.name} has no API key. Add one in Settings → Cloud models.`, null, 'other');
    return { provider: p, key, model: parsed.model };
  }

  async function* chatStream(req: OllamaChatRequest, signal?: AbortSignal): AsyncGenerator<OllamaChatChunk, void, unknown> {
    const call = await resolve(req.model);
    if (!call) {
      yield* local.chatStream(req, signal);
      return;
    }
    yield* call.provider.kind === 'anthropic' ? anthropicStream(call, req, signal) : openaiStream(call, req, signal);
  }

  async function chat(req: OllamaChatRequest, signal?: AbortSignal): Promise<OllamaChatResult> {
    if (!parseProviderModel(req.model)) return local.chat(req, signal);
    const result: OllamaChatResult = { content: '', thinking: '', toolCalls: [], doneReason: null, promptEvalCount: 0, evalCount: 0, evalDurationNs: 0 };
    for await (const c of chatStream(req, signal)) {
      if (c.message) {
        result.content += c.message.content ?? '';
        result.thinking += c.message.thinking ?? '';
        if (Array.isArray(c.message.tool_calls)) result.toolCalls.push(...(c.message.tool_calls as OllamaToolCall[]));
      }
      if (c.done) {
        result.doneReason = c.done_reason ?? null;
        result.promptEvalCount = c.prompt_eval_count ?? 0;
        result.evalCount = c.eval_count ?? 0;
        result.evalDurationNs = c.eval_duration ?? 0;
      }
    }
    return result;
  }

  return {
    get baseUrl() {
      return local.baseUrl;
    },
    version: () => local.version(),
    listModels: (refresh) => local.listModels(refresh),
    async getModel(name) {
      const parsed = parseProviderModel(name);
      if (!parsed) return local.getModel(name);
      const p = store.get(parsed.providerId);
      return p ? cloudModelInfo(p, parsed.model) : null;
    },
    chatStream,
    chat,
  };
}
