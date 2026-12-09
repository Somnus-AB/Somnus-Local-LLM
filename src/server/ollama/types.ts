import type { ModelInfo } from '../../shared/protocol';

/** Contract for the Ollama client (implemented in ./client.ts). See SPEC.md §4. */

export interface OllamaToolSpec {
  type: 'function';
  function: {
    name: string;
    description: string;
    parameters: Record<string, unknown>;
  };
}

export interface OllamaToolCall {
  id?: string;
  function: {
    index?: number;
    name: string;
    /** Ollama returns an object; some models/proxies return a JSON string */
    arguments: Record<string, unknown> | string;
  };
}

export interface OllamaMessage {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string;
  thinking?: string;
  /** raw base64 images */
  images?: string[];
  tool_calls?: OllamaToolCall[];
  /** for role 'tool' */
  tool_name?: string;
  tool_call_id?: string;
}

export type OllamaThink = boolean | 'low' | 'medium' | 'high';

export interface OllamaChatRequest {
  model: string;
  messages: OllamaMessage[];
  tools?: OllamaToolSpec[];
  /** omitted when the model has no thinking capability */
  think?: OllamaThink;
  stream?: boolean;
  keep_alive?: string;
  format?: unknown;
  options?: {
    num_ctx?: number;
    temperature?: number;
    num_predict?: number;
    [key: string]: unknown;
  };
}

export interface OllamaChatChunk {
  model: string;
  created_at?: string;
  message?: {
    role: 'assistant';
    content: string;
    thinking?: string;
    tool_calls?: OllamaToolCall[];
  };
  done: boolean;
  done_reason?: string;
  total_duration?: number;
  load_duration?: number;
  prompt_eval_count?: number;
  prompt_eval_duration?: number;
  eval_count?: number;
  eval_duration?: number;
  /** Mid-stream error reported by Ollama */
  error?: string;
}

/** Aggregated result of a non-streaming (or fully consumed) chat call */
export interface OllamaChatResult {
  content: string;
  thinking: string;
  toolCalls: OllamaToolCall[];
  doneReason: string | null;
  promptEvalCount: number;
  evalCount: number;
  evalDurationNs: number;
}

export class OllamaError extends Error {
  constructor(
    message: string,
    /** HTTP status, or null for network errors */
    public readonly status: number | null,
    /** 'unreachable' | 'model_not_found' | 'tools_unsupported' | 'think_unsupported' | 'out_of_memory' | 'other' */
    public readonly code: OllamaErrorCode,
  ) {
    super(message);
    this.name = 'OllamaError';
  }
}

export type OllamaErrorCode =
  | 'unreachable'
  | 'model_not_found'
  | 'tools_unsupported'
  | 'think_unsupported'
  | 'out_of_memory'
  | 'aborted'
  | 'other';

export interface OllamaClient {
  readonly baseUrl: string;
  /** GET /api/version */
  version(): Promise<string>;
  /** GET /api/tags mapped to ModelInfo (cached ~30s unless refresh=true). Sorted by name. */
  listModels(refresh?: boolean): Promise<ModelInfo[]>;
  /** From listModels cache, falling back to POST /api/show */
  getModel(name: string): Promise<ModelInfo | null>;
  /** POST /api/chat stream=true. Throws OllamaError on HTTP errors / mid-stream `error` chunks. Honors signal. */
  chatStream(req: OllamaChatRequest, signal?: AbortSignal): AsyncGenerator<OllamaChatChunk, void, unknown>;
  /** Consumes chatStream and aggregates */
  chat(req: OllamaChatRequest, signal?: AbortSignal): Promise<OllamaChatResult>;
}
