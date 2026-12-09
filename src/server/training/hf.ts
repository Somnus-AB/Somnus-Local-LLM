import type {
  ChatExample,
  DatasetKind,
  HfDatasetHit,
  HfDatasetInfo,
  HfModelHit,
  PreferenceExample,
} from '../../shared/protocol';
import { isPlainObject, sleep } from './util';

/**
 * Hugging Face access (SPEC-PHASE3.md §5.2 "hf.ts"): Hub search (datasets, text-generation models), the
 * datasets-server API (splits, first-rows, rows paging, info) and schema auto-mapping of dataset rows into
 * chat / preference examples.
 */

export type TrainingExample = ChatExample | PreferenceExample;

// ───────────────────────────── schema detection & mapping ─────────────────────────────

export type HfSchema = 'messages' | 'conversations' | 'instruction' | 'prompt_response' | 'question_answer' | 'preference';

export const HF_SCHEMAS: readonly HfSchema[] = ['messages', 'conversations', 'instruction', 'prompt_response', 'question_answer', 'preference'];

const MESSAGE_LIST_KEYS = ['messages', 'conversation', 'conversations', 'chat', 'dialog', 'dialogue'];
const PROMPT_KEYS = ['prompt', 'instruction', 'question', 'query', 'input', 'problem', 'user', 'human', 'request', 'text_input'];
const RESPONSE_KEYS = ['response', 'output', 'answer', 'completion', 'solution', 'assistant', 'gpt', 'target', 'reply', 'chosen_response'];
const SYSTEM_KEYS = ['system', 'system_prompt', 'systemprompt'];
const CONTEXT_KEYS = ['context', 'input', 'passage', 'document'];

function findKey(columns: readonly string[], candidates: readonly string[], exclude: readonly string[] = []): string | null {
  const lower = new Map(columns.map((c) => [c.toLowerCase(), c]));
  for (const cand of candidates) {
    const hit = lower.get(cand);
    if (hit && !exclude.includes(hit)) return hit;
  }
  return null;
}

function listItemShape(value: unknown): 'role_content' | 'from_value' | null {
  if (!Array.isArray(value) || value.length === 0) return null;
  const first = value.find(isPlainObject);
  if (!first) return null;
  if ('from' in first && ('value' in first || 'content' in first)) return 'from_value';
  if ('role' in first && ('content' in first || 'text' in first)) return 'role_content';
  return null;
}

/**
 * Detects the schema from column names (and a sample row to tell message-list formats apart).
 * null → a column mapping is required.
 */
export function detectSchema(columns: readonly string[], sample?: Record<string, unknown> | null): HfSchema | null {
  const lower = columns.map((c) => c.toLowerCase());
  if (lower.includes('chosen') && lower.includes('rejected')) return 'preference';
  const listKey = findKey(columns, MESSAGE_LIST_KEYS);
  if (listKey) {
    const shape = sample ? listItemShape(sample[listKey]) : null;
    if (shape === 'from_value') return 'conversations';
    if (shape === 'role_content') return 'messages';
    if (!sample) return listKey.toLowerCase() === 'conversations' ? 'conversations' : 'messages';
  }
  const response = findKey(columns, RESPONSE_KEYS);
  if (findKey(columns, ['instruction']) && response) return 'instruction';
  if (findKey(columns, ['question']) && findKey(columns, ['answer'])) return 'question_answer';
  if (findKey(columns, PROMPT_KEYS) && response) return 'prompt_response';
  return null;
}

function cellText(value: unknown): string {
  if (typeof value === 'string') return value;
  if (typeof value === 'number' || typeof value === 'boolean') return String(value);
  if (Array.isArray(value)) {
    // content parts: [{type:'text', text:'…'}]
    const parts = value
      .map((p) => (typeof p === 'string' ? p : isPlainObject(p) && typeof p.text === 'string' ? p.text : ''))
      .filter(Boolean);
    return parts.join('\n');
  }
  if (isPlainObject(value) && typeof value.text === 'string') return value.text;
  return '';
}

function normalizeRole(raw: unknown): 'system' | 'user' | 'assistant' | null {
  const r = String(raw ?? '').toLowerCase().trim();
  if (r === 'system') return 'system';
  if (r === 'user' || r === 'human' || r === 'prompter' || r === 'customer') return 'user';
  if (r === 'assistant' || r === 'gpt' || r === 'bot' || r === 'model' || r === 'chatgpt' || r === 'ai') return 'assistant';
  return null;
}

/** Normalizes a message list (role/content or from/value items); keeps a valid user→assistant structure or null. */
export function toChatMessages(value: unknown): ChatExample['messages'] | null {
  if (!Array.isArray(value)) return null;
  const out: ChatExample['messages'] = [];
  for (const item of value) {
    if (!isPlainObject(item)) continue;
    const role = normalizeRole(item.role ?? item.from);
    const content = cellText(item.content ?? item.value ?? item.text).trim();
    if (!role || !content) continue;
    if (role === 'system' && out.length > 0) continue;
    const prev = out[out.length - 1];
    if (prev && prev.role === role && role !== 'system') {
      prev.content += `\n\n${content}`;
      continue;
    }
    out.push({ role, content });
  }
  // conversation must start (after an optional system message) with the user
  while (out.length && out[out.length > 0 && out[0].role === 'system' ? 1 : 0]?.role === 'assistant') {
    out.splice(out[0].role === 'system' ? 1 : 0, 1);
  }
  while (out.length && out[out.length - 1].role !== 'assistant') out.pop();
  if (!out.some((m) => m.role === 'user') || !out.some((m) => m.role === 'assistant')) return null;
  return out;
}

/** Splits an Anthropic-HH style transcript ("\n\nHuman: …\n\nAssistant: …") into prompt + final reply. */
function splitHhTranscript(text: string): { prompt: string; response: string } | null {
  const idx = text.lastIndexOf('\n\nAssistant:');
  if (idx < 0) return null;
  const before = text.slice(0, idx);
  const response = text.slice(idx + '\n\nAssistant:'.length).trim();
  const humanIdx = before.lastIndexOf('Human:');
  const prompt = (humanIdx >= 0 ? before.slice(humanIdx + 'Human:'.length) : before).trim();
  return prompt && response ? { prompt, response } : null;
}

function lastOfRole(messages: ChatExample['messages'], role: 'user' | 'assistant'): string | null {
  for (let i = messages.length - 1; i >= 0; i--) if (messages[i].role === role) return messages[i].content;
  return null;
}

interface PromptResponse {
  system: string | null;
  prompt: string;
  response: string | null;
}

function joinPrompt(prompt: string, context: string): string {
  const p = prompt.trim();
  const c = context.trim();
  if (!c || c === p) return p;
  return p ? `${p}\n\n${c}` : c;
}

function preferenceFromRow(row: Record<string, unknown>, cols: { prompt: string | null; chosen: string; rejected: string }): PreferenceExample | null {
  const chosenRaw = row[cols.chosen];
  const rejectedRaw = row[cols.rejected];
  let prompt = cols.prompt ? row[cols.prompt] : undefined;
  let promptText = '';
  if (Array.isArray(prompt)) promptText = lastOfRole(toChatMessagesLoose(prompt), 'user') ?? '';
  else promptText = cellText(prompt).trim();

  const side = (raw: unknown): { prompt: string | null; text: string } | null => {
    if (Array.isArray(raw)) {
      const msgs = toChatMessagesLoose(raw);
      const text = lastOfRole(msgs, 'assistant');
      return text ? { prompt: lastOfRole(msgs, 'user'), text } : null;
    }
    const text = cellText(raw).trim();
    if (!text) return null;
    if (!promptText) {
      const hh = splitHhTranscript(`${text.startsWith('\n\n') ? '' : '\n\n'}${text}`);
      if (hh) return { prompt: hh.prompt, text: hh.response };
    }
    return { prompt: null, text };
  };
  const chosen = side(chosenRaw);
  const rejected = side(rejectedRaw);
  if (!chosen || !rejected) return null;
  promptText = promptText || chosen.prompt || rejected.prompt || '';
  prompt = undefined;
  if (!promptText || chosen.text === rejected.text) return null;
  return { prompt: promptText, chosen: chosen.text, rejected: rejected.text };
}

/** Like toChatMessages but keeps trailing user turns (for prompt extraction). */
function toChatMessagesLoose(value: unknown[]): ChatExample['messages'] {
  const out: ChatExample['messages'] = [];
  for (const item of value) {
    if (!isPlainObject(item)) continue;
    const role = normalizeRole(item.role ?? item.from);
    const content = cellText(item.content ?? item.value ?? item.text).trim();
    if (role && content) out.push({ role, content });
  }
  return out;
}

/** Resolves concrete column names for a schema (or a user mapping). */
function promptResponseFromRow(row: Record<string, unknown>, spec: HfSchema | Record<string, string>): PromptResponse | null {
  const columns = Object.keys(row);
  let promptCol: string | null = null;
  let responseCol: string | null = null;
  let systemCol: string | null = null;
  let contextCol: string | null = null;
  if (typeof spec === 'string') {
    if (spec === 'instruction') {
      promptCol = findKey(columns, ['instruction']);
      responseCol = findKey(columns, RESPONSE_KEYS);
      contextCol = findKey(columns, CONTEXT_KEYS, [promptCol ?? '']);
    } else if (spec === 'question_answer') {
      promptCol = findKey(columns, ['question']);
      responseCol = findKey(columns, ['answer']);
      contextCol = findKey(columns, CONTEXT_KEYS, [promptCol ?? '']);
    } else {
      promptCol = findKey(columns, PROMPT_KEYS);
      responseCol = findKey(columns, RESPONSE_KEYS, [promptCol ?? '']);
    }
    systemCol = findKey(columns, SYSTEM_KEYS);
  } else {
    promptCol = spec.prompt ?? null;
    responseCol = spec.response ?? spec.completion ?? spec.output ?? spec.answer ?? null;
    systemCol = spec.system ?? null;
    contextCol = spec.context ?? spec.input ?? null;
  }
  if (!promptCol) return null;
  const prompt = joinPrompt(cellText(row[promptCol]), contextCol ? cellText(row[contextCol]) : '');
  if (!prompt) return null;
  const response = responseCol ? cellText(row[responseCol]).trim() || null : null;
  const system = systemCol ? cellText(row[systemCol]).trim() || null : null;
  return { system, prompt, response };
}

function messageListColumn(row: Record<string, unknown>, spec: HfSchema | Record<string, string>): string | null {
  if (typeof spec !== 'string') return spec.messages ?? spec.conversations ?? null;
  if (spec !== 'messages' && spec !== 'conversations') return null;
  return findKey(Object.keys(row), spec === 'conversations' ? ['conversations', ...MESSAGE_LIST_KEYS] : MESSAGE_LIST_KEYS);
}

function preferenceColumns(row: Record<string, unknown>, spec: HfSchema | Record<string, string>) {
  const columns = Object.keys(row);
  if (typeof spec === 'string') {
    if (spec !== 'preference') return null;
    const chosen = findKey(columns, ['chosen']);
    const rejected = findKey(columns, ['rejected']);
    if (!chosen || !rejected) return null;
    return { prompt: findKey(columns, ['prompt', 'question', 'instruction', 'query', 'input']), chosen, rejected };
  }
  if (!spec.chosen || !spec.rejected) return null;
  return { prompt: spec.prompt ?? null, chosen: spec.chosen, rejected: spec.rejected };
}

/**
 * Maps one dataset row to an example of `kind`. `spec` is a detected schema or a user mapping:
 * chat `{ prompt, response, system?, context? }` or `{ messages }`; preference `{ prompt, chosen, rejected }`.
 * Returns null for rows that don't fit (empty cells, wrong kind).
 */
export function mapRow(row: Record<string, unknown>, spec: HfSchema | Record<string, string>, kind: DatasetKind): TrainingExample | null {
  if (!isPlainObject(row)) return null;
  const pref = preferenceColumns(row, spec);
  if (pref) {
    const example = preferenceFromRow(row, pref);
    if (!example) return null;
    if (kind === 'preference') return example;
    return { messages: [{ role: 'user', content: example.prompt }, { role: 'assistant', content: example.chosen }] };
  }
  if (kind === 'preference') return null;
  const listCol = messageListColumn(row, spec);
  if (listCol) {
    const messages = toChatMessages(row[listCol]);
    return messages ? { messages } : null;
  }
  const pr = promptResponseFromRow(row, spec);
  if (!pr || !pr.response) return null;
  const messages: ChatExample['messages'] = [];
  if (pr.system) messages.push({ role: 'system', content: pr.system });
  messages.push({ role: 'user', content: pr.prompt }, { role: 'assistant', content: pr.response });
  return { messages };
}

/** Prompt (+ reference answer when the row has one) for RL prompt pools. */
export function extractPromptAndReference(
  row: Record<string, unknown>,
  spec: HfSchema | Record<string, string>,
): { prompt: string; reference: string | null } | null {
  if (!isPlainObject(row)) return null;
  const pref = preferenceColumns(row, spec);
  if (pref) {
    const example = preferenceFromRow(row, pref);
    return example ? { prompt: example.prompt, reference: example.chosen } : null;
  }
  const listCol = messageListColumn(row, spec);
  if (listCol) {
    const value = row[listCol];
    if (!Array.isArray(value)) return null;
    const msgs = toChatMessagesLoose(value);
    const firstUser = msgs.findIndex((m) => m.role === 'user');
    if (firstUser < 0) return null;
    const reply = msgs.slice(firstUser + 1).find((m) => m.role !== 'system');
    return { prompt: msgs[firstUser].content, reference: reply && reply.role === 'assistant' ? reply.content : null };
  }
  const pr = promptResponseFromRow(row, spec);
  return pr ? { prompt: pr.prompt, reference: pr.response } : null;
}

/** Validates a user mapping against the dataset columns (throws with a readable message). */
export function validateMapping(mapping: Record<string, string>, kind: DatasetKind, columns: readonly string[] | null): void {
  const known = new Set(['prompt', 'response', 'completion', 'output', 'answer', 'system', 'context', 'input', 'messages', 'conversations', 'chosen', 'rejected']);
  for (const [key, col] of Object.entries(mapping)) {
    if (!known.has(key)) throw new Error(`Unknown mapping field "${key}". Use prompt, response, system, context, messages, chosen or rejected.`);
    if (typeof col !== 'string' || !col) throw new Error(`Mapping field "${key}" must name a column.`);
    if (columns && !columns.includes(col)) throw new Error(`Column "${col}" (mapped to ${key}) does not exist. Columns: ${columns.join(', ')}.`);
  }
  if (kind === 'preference') {
    if (!mapping.chosen || !mapping.rejected) throw new Error('A preference mapping needs "chosen" and "rejected" columns (and usually "prompt").');
  } else if (!mapping.messages && !mapping.conversations && !(mapping.prompt && (mapping.response || mapping.completion || mapping.output || mapping.answer) || (mapping.chosen && mapping.rejected))) {
    throw new Error('A chat mapping needs "messages", or "prompt" + "response" columns.');
  }
}

// ───────────────────────────── model size hints ─────────────────────────────

/** Parameter count in billions from the safetensors total or the repo name ("Qwen2.5-0.5B", "SmolLM2-360M", "8x7B"). */
export function parseParamsB(id: string, safetensorsTotal?: number | null): number | null {
  if (typeof safetensorsTotal === 'number' && safetensorsTotal > 0) return Math.round((safetensorsTotal / 1e9) * 100) / 100;
  const name = id.split('/').pop() ?? id;
  const moe = /(?:^|[-_.])(\d+)x(\d+(?:\.\d+)?)b(?=$|[-_.])/i.exec(name);
  if (moe) return Number(moe[1]) * Number(moe[2]);
  const b = /(?:^|[-_.])(\d+(?:\.\d+)?)b(?=$|[-_.])/i.exec(name);
  if (b) return Number(b[1]);
  const m = /(?:^|[-_.])(\d+(?:\.\d+)?)m(?=$|[-_.])/i.exec(name);
  if (m) return Math.round((Number(m[1]) / 1000) * 1000) / 1000;
  return null;
}

export function sizeHint(paramsB: number | null): string | null {
  if (paramsB === null || !Number.isFinite(paramsB) || paramsB <= 0) return null;
  if (paramsB < 1) return `${Math.round(paramsB * 1000)}M`;
  const rounded = paramsB < 10 ? Math.round(paramsB * 10) / 10 : Math.round(paramsB);
  return `${rounded}B`;
}

/** Collapsed description, "See the full description…" removed, ≤ 280 chars. */
export function descriptionSnippet(description: unknown, max = 280): string {
  if (typeof description !== 'string') return '';
  const text = description
    .replace(/See the full description on the dataset page:.*$/is, '')
    .replace(/\s+/g, ' ')
    .trim()
    .replace(/…$/, '')
    .trim();
  return text.length > max ? `${text.slice(0, max - 1).trimEnd()}…` : text;
}

export const HF_REPO_RE = /^[A-Za-z0-9][\w.-]{0,95}(?:\/[\w.-]{1,96})?$/;

export function isValidRepoId(repo: string): boolean {
  return HF_REPO_RE.test(repo) && !repo.includes('..');
}

// ───────────────────────────── client ─────────────────────────────

export class HfError extends Error {
  constructor(
    message: string,
    readonly status: number | null,
  ) {
    super(message);
    this.name = 'HfError';
  }
}

export interface HfRowsPage {
  rows: Record<string, unknown>[];
  columns: string[];
  total: number | null;
}

/** GET /api/models/<repo>?blobs=true, reduced to what Train needs. */
export interface HfModelInfo {
  id: string;
  gated: boolean;
  private: boolean;
  /** parameter count in billions (safetensors metadata, else parsed from the name) */
  paramsB: number | null;
  architectures: string[];
  modelType: string | null;
  license: string | null;
  pipelineTag: string | null;
  tags: string[];
  /** repo files with sizes in bytes (null when unknown) */
  siblings: { name: string; size: number | null }[];
}

/** Maps the Hub's model JSON (tolerant of missing fields). */
export function parseModelInfo(json: unknown, fallbackId: string): HfModelInfo {
  const m = isPlainObject(json) ? json : {};
  const id = typeof m.id === 'string' && m.id ? m.id : fallbackId;
  const total = isPlainObject(m.safetensors) && typeof m.safetensors.total === 'number' ? m.safetensors.total : null;
  const config = isPlainObject(m.config) ? m.config : {};
  const card = isPlainObject(m.cardData) ? m.cardData : {};
  const tags = Array.isArray(m.tags) ? m.tags.filter((t): t is string => typeof t === 'string') : [];
  let license: string | null = null;
  if (typeof card.license === 'string') license = card.license;
  else if (Array.isArray(card.license) && typeof card.license[0] === 'string') license = card.license[0];
  else license = tags.find((t) => t.startsWith('license:'))?.slice('license:'.length) ?? null;
  return {
    id,
    gated: m.gated !== undefined && m.gated !== null && m.gated !== false,
    private: m.private === true,
    paramsB: parseParamsB(id, total),
    architectures: Array.isArray(config.architectures) ? config.architectures.filter((a): a is string => typeof a === 'string') : [],
    modelType: typeof config.model_type === 'string' ? config.model_type : null,
    license,
    pipelineTag: typeof m.pipeline_tag === 'string' ? m.pipeline_tag : null,
    tags,
    siblings: Array.isArray(m.siblings)
      ? m.siblings
          .filter(isPlainObject)
          .map((s) => ({
            name: typeof s.rfilename === 'string' ? s.rfilename : '',
            size: typeof s.size === 'number' ? s.size : isPlainObject(s.lfs) && typeof s.lfs.size === 'number' ? s.lfs.size : null,
          }))
          .filter((s) => s.name)
      : [],
  };
}

export interface HfClient {
  searchDatasets(query: string, limit?: number, signal?: AbortSignal): Promise<HfDatasetHit[]>;
  searchModels(query: string, limit?: number, signal?: AbortSignal): Promise<HfModelHit[]>;
  /** Model metadata incl. file sizes; HfError status 404 when the repo doesn't exist. */
  modelInfo(repo: string, signal?: AbortSignal): Promise<HfModelInfo>;
  /** `config`/`split` choose which subset columns + preview describe (default: default/train, else the first). */
  datasetInfo(repo: string, signal?: AbortSignal, opts?: { config?: string | null; split?: string | null }): Promise<HfDatasetInfo>;
  splits(repo: string, signal?: AbortSignal): Promise<{ config: string; split: string }[]>;
  firstRows(repo: string, config: string, split: string, signal?: AbortSignal): Promise<HfRowsPage>;
  rows(repo: string, config: string, split: string, offset: number, length: number, signal?: AbortSignal): Promise<HfRowsPage>;
}

export interface HfClientOptions {
  token(): string;
  fetch?: typeof fetch;
  hubUrl?: string;
  datasetsServerUrl?: string;
  timeoutMs?: number;
  /** base delay for retries (ms), default 1000 */
  retryDelayMs?: number;
}

function columnsFromFeatures(features: unknown): string[] {
  if (!Array.isArray(features)) return [];
  return features.map((f) => (isPlainObject(f) && typeof f.name === 'string' ? f.name : '')).filter(Boolean);
}

function rowsFromPayload(payload: unknown): Record<string, unknown>[] {
  if (!isPlainObject(payload) || !Array.isArray(payload.rows)) return [];
  return payload.rows.map((r) => (isPlainObject(r) && isPlainObject(r.row) ? r.row : null)).filter((r): r is Record<string, unknown> => r !== null);
}

function truncateCells(row: Record<string, unknown>, max = 1000): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(row)) {
    if (typeof v === 'string' && v.length > max) out[k] = `${v.slice(0, max)}…`;
    else if (Array.isArray(v) || isPlainObject(v)) {
      const json = JSON.stringify(v);
      out[k] = json.length > max * 4 ? `${json.slice(0, max)}…` : v;
    } else out[k] = v;
  }
  return out;
}

export function createHfClient(options: HfClientOptions): HfClient {
  const doFetch = options.fetch ?? fetch;
  const hub = (options.hubUrl ?? 'https://huggingface.co').replace(/\/+$/, '');
  const ds = (options.datasetsServerUrl ?? 'https://datasets-server.huggingface.co').replace(/\/+$/, '');
  const timeoutMs = options.timeoutMs ?? 30000;
  const retryDelay = options.retryDelayMs ?? 1000;

  async function getJson(url: string, signal?: AbortSignal): Promise<unknown> {
    const token = options.token();
    const headers: Record<string, string> = { accept: 'application/json' };
    if (token) headers.authorization = `Bearer ${token}`;
    let lastError: HfError | null = null;
    for (let attempt = 0; attempt < 4; attempt++) {
      const timeout = AbortSignal.timeout(timeoutMs);
      const combined = signal ? AbortSignal.any([signal, timeout]) : timeout;
      let res: Response;
      try {
        res = await doFetch(url, { headers, signal: combined });
      } catch (err) {
        if (signal?.aborted) throw err;
        lastError = new HfError(
          timeout.aborted ? `Hugging Face did not respond within ${timeoutMs / 1000}s.` : `Could not reach Hugging Face: ${(err as Error).message}`,
          null,
        );
        if (attempt < 2) {
          await sleep(retryDelay * 2 ** attempt, signal);
          continue;
        }
        throw lastError;
      }
      const text = await res.text();
      let body: unknown = null;
      try {
        body = text ? JSON.parse(text) : null;
      } catch {
        body = null;
      }
      if (res.ok) {
        if (body === null && text.trim()) throw new HfError(`Unexpected (non-JSON) response from ${new URL(url).host}.`, res.status);
        return body;
      }
      const message = isPlainObject(body) && typeof body.error === 'string' ? body.error : text.trim().slice(0, 300) || `HTTP ${res.status}`;
      lastError = new HfError(message, res.status);
      if ((res.status === 429 || res.status >= 500) && attempt < 3) {
        const retryAfter = Number(res.headers.get('retry-after'));
        const wait = Number.isFinite(retryAfter) && retryAfter > 0 ? Math.min(retryAfter * 1000, 10000) : retryDelay * 2 ** attempt;
        await sleep(wait, signal);
        continue;
      }
      throw lastError;
    }
    throw lastError ?? new HfError('Hugging Face request failed.', null);
  }

  const dsParams = (repo: string, extra: Record<string, string | number> = {}) => {
    const params = new URLSearchParams({ dataset: repo });
    for (const [k, v] of Object.entries(extra)) params.set(k, String(v));
    return params.toString();
  };

  const client: HfClient = {
    async searchDatasets(query, limit = 20, signal) {
      const params = new URLSearchParams({ sort: 'downloads', direction: '-1', limit: String(Math.min(100, Math.max(1, limit))) });
      if (query.trim()) params.set('search', query.trim());
      const json = await getJson(`${hub}/api/datasets?${params}`, signal);
      if (!Array.isArray(json)) return [];
      return json
        .filter(isPlainObject)
        .map((d) => ({
          id: String(d.id ?? ''),
          downloads: typeof d.downloads === 'number' ? d.downloads : 0,
          likes: typeof d.likes === 'number' ? d.likes : 0,
          description: descriptionSnippet(d.description),
          gated: d.gated !== undefined && d.gated !== null && d.gated !== false,
        }))
        .filter((d) => d.id);
    },

    async searchModels(query, limit = 30, signal) {
      const params = new URLSearchParams({ filter: 'text-generation', sort: 'downloads', direction: '-1', limit: String(Math.min(100, Math.max(1, limit))) });
      if (query.trim()) params.set('search', query.trim());
      for (const field of ['safetensors', 'gated', 'downloads', 'likes']) params.append('expand[]', field);
      const json = await getJson(`${hub}/api/models?${params}`, signal);
      if (!Array.isArray(json)) return [];
      return json
        .filter(isPlainObject)
        .map((m) => {
          const id = String(m.id ?? m.modelId ?? '');
          const total = isPlainObject(m.safetensors) && typeof m.safetensors.total === 'number' ? m.safetensors.total : null;
          const paramsB = id ? parseParamsB(id, total) : null;
          return {
            id,
            downloads: typeof m.downloads === 'number' ? m.downloads : 0,
            likes: typeof m.likes === 'number' ? m.likes : 0,
            gated: m.gated !== undefined && m.gated !== null && m.gated !== false,
            paramsB,
            sizeHint: sizeHint(paramsB),
          };
        })
        .filter((m) => m.id);
    },

    async modelInfo(repo, signal) {
      if (!isValidRepoId(repo) || !repo.includes('/')) throw new HfError(`"${repo}" is not a Hugging Face model id (expected owner/name).`, 400);
      const repoPath = repo.split('/').map(encodeURIComponent).join('/');
      const json = await getJson(`${hub}/api/models/${repoPath}?blobs=true`, signal);
      if (!isPlainObject(json)) throw new HfError(`Unexpected model information for ${repo}.`, null);
      return parseModelInfo(json, repo);
    },

    async splits(repo, signal) {
      const json = await getJson(`${ds}/splits?${dsParams(repo)}`, signal);
      if (!isPlainObject(json) || !Array.isArray(json.splits)) throw new HfError(`No splits found for ${repo}.`, 404);
      return json.splits
        .filter(isPlainObject)
        .map((s) => ({ config: String(s.config ?? ''), split: String(s.split ?? '') }))
        .filter((s) => s.config && s.split);
    },

    async firstRows(repo, config, split, signal) {
      const json = await getJson(`${ds}/first-rows?${dsParams(repo, { config, split })}`, signal);
      const rows = rowsFromPayload(json);
      const features = isPlainObject(json) ? json.features : null;
      const columns = columnsFromFeatures(features);
      return { rows, columns: columns.length ? columns : Object.keys(rows[0] ?? {}), total: null };
    },

    async rows(repo, config, split, offset, length, signal) {
      const json = await getJson(`${ds}/rows?${dsParams(repo, { config, split, offset, length: Math.min(100, Math.max(1, length)) })}`, signal);
      const rows = rowsFromPayload(json);
      const columns = columnsFromFeatures(isPlainObject(json) ? json.features : null);
      const total = isPlainObject(json) && typeof json.num_rows_total === 'number' ? json.num_rows_total : null;
      return { rows, columns: columns.length ? columns : Object.keys(rows[0] ?? {}), total };
    },

    async datasetInfo(repo, signal, opts) {
      const splits = await client.splits(repo, signal);
      if (splits.length === 0) throw new HfError(`${repo} has no readable splits (the dataset viewer may not support it).`, 404);
      const configs = [...new Set(splits.map((s) => s.config))];
      const numRows = new Map<string, number>();
      try {
        const info = await getJson(`${ds}/info?${dsParams(repo)}`, signal);
        const perConfig = isPlainObject(info) && isPlainObject(info.dataset_info) ? info.dataset_info : {};
        for (const [config, cfg] of Object.entries(perConfig)) {
          if (!isPlainObject(cfg) || !isPlainObject(cfg.splits)) continue;
          for (const [split, s] of Object.entries(cfg.splits)) {
            if (isPlainObject(s) && typeof s.num_examples === 'number') numRows.set(`${config} ${split}`, s.num_examples);
          }
        }
      } catch {
        /* row counts are optional */
      }
      const wantedConfig = opts?.config ?? null;
      const wantedSplit = opts?.split ?? null;
      const preferred =
        (wantedConfig || wantedSplit
          ? (splits.find((s) => (!wantedConfig || s.config === wantedConfig) && (!wantedSplit || s.split === wantedSplit)) ??
            splits.find((s) => (!wantedConfig || s.config === wantedConfig) && s.split === 'train') ??
            splits.find((s) => !wantedConfig || s.config === wantedConfig))
          : undefined) ??
        splits.find((s) => s.config === 'default' && s.split === 'train') ??
        splits.find((s) => s.split === 'train') ??
        splits[0];
      let columns: string[] = [];
      let preview: Record<string, unknown>[] = [];
      try {
        const first = await client.firstRows(repo, preferred.config, preferred.split, signal);
        columns = first.columns;
        preview = first.rows.slice(0, 5).map((r) => truncateCells(r));
        const detected = detectSchema(columns, first.rows[0] ?? null);
        return {
          repo,
          configs,
          splits: splits.map((s) => ({ ...s, numRows: numRows.get(`${s.config} ${s.split}`) ?? null })),
          columns,
          preview,
          detectedSchema: detected,
        };
      } catch (err) {
        if (signal?.aborted) throw err;
        return {
          repo,
          configs,
          splits: splits.map((s) => ({ ...s, numRows: numRows.get(`${s.config} ${s.split}`) ?? null })),
          columns,
          preview,
          detectedSchema: null,
        };
      }
    },
  };
  return client;
}
