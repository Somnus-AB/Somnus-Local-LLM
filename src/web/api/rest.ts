import {
  CLIENT_HEADER,
  type BrowseResult,
  type CreateSessionRequest,
  type FileSuggestion,
  type GlobalSettings,
  type ModelInfo,
  type OllamaStatus,
  type ProcessInfo,
  type Session,
  type SessionRuntimeState,
  type SessionSummary,
  type UpdateSessionRequest,
} from '../../shared/protocol';
import type { McpWorkspaceState } from '../../shared/mcp';

/** REST client for the LocalClaude server (SPEC.md §5.4 / §11.3). */

export class ApiError extends Error {
  constructor(
    message: string,
    /** HTTP status; 0 for network failures / timeouts */
    readonly status: number,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

const SERVER_UNREACHABLE = "Can't reach the Somnus AI DevTool server. Is it running?";

export interface RequestOptions {
  timeoutMs?: number;
  signal?: AbortSignal;
}

function combineSignals(signals: (AbortSignal | undefined)[]): AbortSignal | undefined {
  const list = signals.filter((s): s is AbortSignal => !!s);
  if (list.length === 0) return undefined;
  if (list.length === 1) return list[0];
  if (typeof AbortSignal.any === 'function') return AbortSignal.any(list);
  const controller = new AbortController();
  for (const s of list) {
    if (s.aborted) {
      controller.abort(s.reason);
      break;
    }
    s.addEventListener('abort', () => controller.abort(s.reason), { once: true });
  }
  return controller.signal;
}

/**
 * JSON request to the LocalClaude server with the `X-LocalClaude` client header. Non-2xx responses throw an
 * `ApiError` (an `Error`) carrying the body's `error` message and the HTTP status (0 = unreachable / timed out).
 * Feature API modules (api/devtoolsApi.ts, reinforceApi.ts, trainingApi.ts) build on this.
 */
export async function request<T>(method: string, path: string, body?: unknown, opts: RequestOptions = {}): Promise<T> {
  const headers: Record<string, string> = { [CLIENT_HEADER]: '1', Accept: 'application/json' };
  let payload: string | undefined;
  if (body !== undefined) {
    headers['Content-Type'] = 'application/json';
    payload = JSON.stringify(body);
  }
  const timeoutSignal = opts.timeoutMs ? AbortSignal.timeout(opts.timeoutMs) : undefined;
  const signal = combineSignals([timeoutSignal, opts.signal]);

  let res: Response;
  try {
    res = await fetch(path, { method, headers, body: payload, signal, cache: 'no-store' });
  } catch (err) {
    if (opts.signal?.aborted) throw err;
    if (timeoutSignal?.aborted) throw new ApiError('The Somnus AI DevTool server did not respond in time.', 0);
    throw new ApiError(SERVER_UNREACHABLE, 0);
  }

  let text = '';
  try {
    text = await res.text();
  } catch (err) {
    if (opts.signal?.aborted) throw err;
    text = '';
  }
  let data: unknown;
  let parsed = false;
  if (text) {
    try {
      data = JSON.parse(text);
      parsed = true;
    } catch {
      parsed = false;
    }
  }

  if (!res.ok) {
    const bodyError =
      parsed && data && typeof data === 'object' && typeof (data as { error?: unknown }).error === 'string'
        ? (data as { error: string }).error
        : null;
    if (bodyError) throw new ApiError(bodyError, res.status);
    // Vite's dev proxy answers 502/504 (non-JSON) when the backend is down.
    if (res.status === 502 || res.status === 504) throw new ApiError(SERVER_UNREACHABLE, res.status);
    throw new ApiError(res.statusText || `Request failed (HTTP ${res.status})`, res.status);
  }
  if (text && !parsed) throw new ApiError(`Unexpected response from the server for ${method} ${path}`, res.status);
  return data as T;
}

const enc = encodeURIComponent;

export const api = {
  status: () => request<OllamaStatus>('GET', '/api/status', undefined, { timeoutMs: 10_000 }),
  /** training environment status — the app store only reads `gpuMemoryGb` from it (model-fit hints and default picks) */
  trainingEnv: () => request<{ gpuMemoryGb: number | null }>('GET', '/api/training/env', undefined, { timeoutMs: 10_000 }),
  models: (refresh = false) => request<ModelInfo[]>('GET', `/api/models${refresh ? '?refresh=1' : ''}`),

  getSettings: () => request<GlobalSettings>('GET', '/api/settings'),
  putSettings: (patch: Partial<GlobalSettings>) => request<GlobalSettings>('PUT', '/api/settings', patch),

  /** MCP servers of a workspace (`.mcp.json`, SPEC-PHASE3 §16); GET starts them unless MCP tools are disabled */
  mcpStatus: (workspace: string) => request<McpWorkspaceState>('GET', `/api/mcp?workspace=${enc(workspace)}`, undefined, { timeoutMs: 45_000 }),
  mcpReload: (workspace: string) => request<McpWorkspaceState>('POST', '/api/mcp/reload', { workspace }, { timeoutMs: 45_000 }),
  /** The user allows the project's `.mcp.json`; its servers start */
  mcpApprove: (workspace: string) => request<McpWorkspaceState>('POST', '/api/mcp/approve', { workspace }, { timeoutMs: 45_000 }),
  mcpRestart: (workspace: string, serverId: string) =>
    request<McpWorkspaceState>('POST', '/api/mcp/restart', { workspace, serverId }, { timeoutMs: 45_000 }),

  /** Child sessions (created by Reinforce runs, `origin` set) are only included with `includeChildren` */
  listSessions: (opts: { includeChildren?: boolean } = {}) =>
    request<SessionSummary[]>('GET', `/api/sessions${opts.includeChildren ? '?includeChildren=1' : ''}`),
  createSession: (req: CreateSessionRequest) => request<Session>('POST', '/api/sessions', req),
  getSession: (id: string) => request<Session>('GET', `/api/sessions/${enc(id)}`),
  updateSession: (id: string, req: UpdateSessionRequest) => request<Session>('PATCH', `/api/sessions/${enc(id)}`, req),
  deleteSession: (id: string) => request<{ ok: true }>('DELETE', `/api/sessions/${enc(id)}`),
  clearSession: (id: string) => request<Session>('POST', `/api/sessions/${enc(id)}/clear`),
  compactSession: (id: string) => request<Session>('POST', `/api/sessions/${enc(id)}/compact`),
  getSessionState: (id: string) => request<SessionRuntimeState>('GET', `/api/sessions/${enc(id)}/state`),

  /** No path → home directory; "" → drive roots */
  browse: (path?: string) =>
    request<BrowseResult>('GET', `/api/fs/browse${path === undefined ? '' : `?path=${enc(path)}`}`),
  suggestFiles: (workspace: string, q: string, signal?: AbortSignal) =>
    request<FileSuggestion[]>('GET', `/api/fs/suggest?workspace=${enc(workspace)}&q=${enc(q)}`, undefined, { signal }),

  processes: (sessionId?: string) =>
    request<ProcessInfo[]>('GET', `/api/processes${sessionId ? `?sessionId=${enc(sessionId)}` : ''}`),
  processOutput: (id: string, tail?: number) =>
    request<{ output: string }>(
      'GET',
      `/api/processes/${enc(id)}/output${tail !== undefined ? `?tail=${Math.max(1, Math.floor(tail))}` : ''}`,
    ),
  stopProcess: (id: string) => request<ProcessInfo>('POST', `/api/processes/${enc(id)}/stop`),
};

export type Api = typeof api;
