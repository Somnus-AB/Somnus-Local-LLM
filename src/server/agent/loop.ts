import type {
  AssistantMessage,
  GlobalSettings,
  ImageAttachment,
  ImageRef,
  NoticeMessage,
  PermissionMode,
  RunStatus,
  ServerEvent,
  Session,
  TodoItem,
  ToolCall,
  ToolDisplay,
  ToolResultMessage,
  Usage,
  UserMessage,
} from '../../shared/protocol';
import {
  OllamaError,
  type OllamaChatChunk,
  type OllamaChatRequest,
  type OllamaMessage,
  type OllamaThink,
  type OllamaToolCall,
  type OllamaToolSpec,
} from '../ollama/types';
import type {
  PermissionCheckInput,
  PermissionVerdict,
  ToolContext,
  ToolDefinition,
  ToolImage,
  ToolResult,
} from '../tools/types';
import { clampContextWindow, resolveThink } from '../ollama/models';
import type { RunContext, RunInput, RunOutcome, RunSession } from './types';
import {
  buildSyntheticUserMessage,
  canCompact,
  CHARS_PER_TOKEN,
  compactSessionWith,
  DENSE_CHARS_PER_TOKEN,
  EMERGENCY_TAIL_BUDGET_SCALE,
  ensureUserMessage,
  estimatePromptTokens,
  estimateRequestTokens,
  fitRequestToWindow,
} from './context';
import { buildOllamaMessages, getLatestSummary, INTERRUPTED_RESULT, newId, type ImageRouting, type ToolProtocol } from './messages';
import { buildChatSystemPrompt, buildCodeSystemPrompt } from './systemPrompt';
import { saveImage, toImageBuffer } from '../vision/images';
import { libraryService } from '../library/service';
import { retrievePassages } from '../library/retrieve';
import { createImageRoutingState, prepareImageRouting } from '../vision/router';
import {
  extractThinkFromContent,
  normalizeArguments,
  parseJsonLenient,
  parseToolCalls,
  repairJson,
  stripThinkTags,
  ThinkTagStreamSplitter,
} from './toolcallParser';

/** The agent loop (SPEC.md §6): streams model turns, runs tool calls with permissions, keeps history valid. */

export const EMPTY_REPLY_NUDGE = 'Continue. Either call a tool or give your final answer.';
/** Hidden nudge when a reply announces work (or todos are open) but calls no tool (SPEC-PHASE3.md §11.3). */
export const INTENT_NUDGE = 'Continue: do it now by calling the tools instead of describing it. If you are completely finished, give the final summary.';
/** Intent nudges per run. */
export const MAX_INTENT_NUDGES = 2;
/**
 * SPEC-PHASE3.md §20: hidden nudge for a Reinforce builder that changed files and wants to finish without having run
 * anything since (no command, process, request or browser check after its last edit).
 */
export const VERIFY_NUDGE =
  'Before you finish: you changed files but did not run anything afterwards to check them. Run what you built now — the program, the tests or the app (run_command / start_process) — and read the output. Fix what fails. Then give your final report with the exact commands you ran and what they printed.';
/** Verify nudges per run. */
export const MAX_VERIFY_NUDGES = 1;

/** Tools whose use counts as checking the work (running code, requesting it, looking at it). */
export function isVerificationTool(tool: { name: string; permission: string }): boolean {
  return tool.permission === 'execute' || tool.permission === 'network' || tool.permission === 'screen' || /^browser/i.test(tool.name);
}

/**
 * Whether a tool-less final reply of a session should get the verify nudge: a Reinforce builder session (origin kind
 * 'reinforce') whose last successful edit came after its last verification.
 */
export function needsVerifyNudge(session: Pick<Session, 'origin' | 'settings'>, lastEditTurn: number, lastCheckTurn: number): boolean {
  if (session.origin?.kind !== 'reinforce') return false;
  if (session.settings.permissionMode === 'plan') return false;
  return lastEditTurn > 0 && lastEditTurn > lastCheckTurn;
}

const ACTION_ANNOUNCEMENT_RE = /\b(let me|now i'?ll|i'?ll now|i will now|next,? i'?ll|next,? i will|let's)\b[^.?!]*$/i;

/**
 * True when the visible text ends by announcing an action instead of doing it: the last sentence starts an action
 * ("Let me …", "Now I'll …", "I will now …", "Next, I'll …", "Let's …") or the text ends with ":" (outside a code
 * block). Questions ("…?") and "let me know" are not announcements.
 */
export function announcesAction(text: string): boolean {
  const trimmed = (text ?? '').trim();
  if (!trimmed || trimmed.endsWith('```')) return false;
  const tail = trimmed.replace(/[\s*_`"'”’)\]]+$/, '');
  if (!tail || tail.endsWith('?')) return false;
  if (tail.endsWith(':')) return true;
  const sentences = tail
    .replace(/[.…!]+$/, '')
    .split(/(?<=[.!?])\s+|\n+/)
    .map((s) => s.trim())
    .filter(Boolean);
  // dots inside words (file names such as rl/train.py, versions such as 1.2) do not end the sentence
  const last = (sentences[sentences.length - 1] ?? '').replace(/(\w)\.(?=\w)/g, '$1');
  if (!last || /\blet me know\b/i.test(last)) return false;
  return ACTION_ANNOUNCEMENT_RE.test(last);
}

/** Whether a tool-less reply should get the intent nudge (Code sessions). */
export function needsIntentNudge(content: string, todos: readonly TodoItem[] | undefined, permissionMode: PermissionMode): boolean {
  const trimmed = (content ?? '').trim();
  if (!trimmed) return false;
  if (trimmed.replace(/[\s*_`"'”’)\]]+$/, '').endsWith('?')) return false;
  if (announcesAction(trimmed)) return true;
  if (permissionMode === 'plan') return false; // a presented plan legitimately leaves its steps pending
  return (todos ?? []).some((t) => t.status === 'pending' || t.status === 'in_progress');
}
export const DENIED_RESULT = 'The user denied this action.';
/** Consecutive automatic-compaction failures after which compaction is turned off for the rest of the run. */
/**
 * One tool result may take at most this share of the context window (chars ≈ tokens × 3.5). A 29 KB read_file at 32K
 * was 25–35 % of the window and got re-read after every compaction; at 0.35 the cap is ≈ 11.5K chars at 32K and
 * ≈ 23K at 64K, and the footer points the model at read_file's offset/limit paging for the rest.
 */
export const TOOL_OUTPUT_WINDOW_SHARE = 0.35;
export const TOOL_OUTPUT_MIN_CHARS = 4000;
export const TOOL_OUTPUT_MAX_CHARS = 40000;

/** Characters one tool result may occupy at `numCtx` tokens: min(0.9 × numCtx, 0.35 × numCtx), floored at 4000, capped at 40000. */
export function toolOutputCap(numCtx: number): number {
  const n = Number.isFinite(numCtx) && numCtx > 0 ? numCtx : 0;
  return Math.min(TOOL_OUTPUT_MAX_CHARS, Math.max(TOOL_OUTPUT_MIN_CHARS, Math.floor(n * Math.min(0.9, TOOL_OUTPUT_WINDOW_SHARE))));
}

/** Footer appended to a truncated tool result so the model knows how to get the part it needs. */
export function truncationFooter(toolName: string, totalChars: number, keptChars: number): string {
  const how =
    toolName === 'read_file'
      ? 'Use read_file with offset and limit to read a specific part of the file instead of re-reading it whole.'
      : 'Narrow the request (a filter, a smaller range, fewer results, a specific path) to see the part you need.';
  return `\n\n[output truncated: ${keptChars} of ${totalChars} characters shown. ${how}]`;
}

export const AUTO_COMPACT_MAX_FAILURES = 3;
/** Turns to wait before retrying automatic compaction after a (transient) failure. */
export const AUTO_COMPACT_RETRY_TURNS = 2;
const DELTA_INTERVAL_MS = 40;
const TOOL_OUTPUT_INTERVAL_MS = 50;
const DEFAULT_MAX_TURNS = 50;
const DEFAULT_TITLES = new Set(['', 'New chat', 'New session']);
const MAX_TITLE_CHARS = 60;

/** Cross-area functions the loop needs. Loaded lazily from the tools/config modules unless injected (tests). */
export interface AgentDeps {
  /** Tools for the permission mode; `settings` gates the terminal / browser / vision tool groups (SPEC-PHASE2 §P8). */
  getToolsForMode(mode: PermissionMode, settings?: GlobalSettings): ToolDefinition[];
  /** Mode tools plus session-specific provider tools (e.g. run-control tools of Reinforce operator sessions); preferred when present. */
  getToolsForSession?(session: Session, settings: GlobalSettings): ToolDefinition[];
  getTool(name: string): ToolDefinition | undefined;
  toOllamaTools(tools: ToolDefinition[]): OllamaToolSpec[];
  checkPermission(input: PermissionCheckInput): PermissionVerdict;
  truncateMiddle(text: string, maxChars: number, headRatio?: number): string;
  getDataDir(): string;
  /**
   * Optional: gets session-scoped tool providers ready before the first model call (e.g. starts the workspace's
   * MCP servers, SPEC-PHASE3 §16). Bounded by the implementation; a failure never fails the run.
   */
  prepareSession?(session: Session, settings: GlobalSettings, signal: AbortSignal): Promise<void>;
}

/** How long the first model call waits for the workspace's MCP servers to come up (they keep starting afterwards). */
const MCP_PREPARE_TIMEOUT_MS = 20_000;

async function loadDefaultDeps(): Promise<AgentDeps> {
  const [tools, permissions, shell, config] = await Promise.all([
    import('../tools/index'),
    import('../tools/permissions'),
    import('../tools/shell'),
    import('../config'),
  ]);
  return {
    getToolsForMode: tools.getToolsForMode,
    getToolsForSession: tools.getToolsForSession,
    getTool: tools.getTool,
    toOllamaTools: tools.toOllamaTools,
    checkPermission: permissions.checkPermission,
    truncateMiddle: shell.truncateMiddle,
    getDataDir: config.getDataDir,
    prepareSession: async (session, settings) => {
      if (settings.enableMcpTools === false || !session.workspace) return;
      const mcp = await import('../mcp/index');
      await mcp.getMcpManager().ensureWithin(session.workspace, MCP_PREPARE_TIMEOUT_MS);
    },
  };
}

// ───────────────────────────── helpers ─────────────────────────────

class RunAbortedError extends Error {
  constructor() {
    super('Aborted');
    this.name = 'AbortError';
  }
}

/** Resolves/rejects with `promise`, or rejects immediately when `signal` aborts (the promise is left to settle). */
function abortable<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
  if (signal.aborted) {
    promise.catch(() => {});
    return Promise.reject(new RunAbortedError());
  }
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(new RunAbortedError());
    signal.addEventListener('abort', onAbort, { once: true });
    promise.then(
      (value) => {
        signal.removeEventListener('abort', onAbort);
        resolve(value);
      },
      (err) => {
        signal.removeEventListener('abort', onAbort);
        reject(err);
      },
    );
  });
}

/** Batches text pieces per key and flushes at most every `intervalMs`. */
class Throttled {
  private parts: Record<string, string> = {};
  private timer: ReturnType<typeof setTimeout> | null = null;
  private lastFlush = 0;

  constructor(
    private readonly intervalMs: number,
    private readonly sink: (parts: Record<string, string>) => void,
  ) {}

  add(key: string, text: string): void {
    if (!text) return;
    this.parts[key] = (this.parts[key] ?? '') + text;
    const elapsed = Date.now() - this.lastFlush;
    if (elapsed >= this.intervalMs) this.flush();
    else if (!this.timer) this.timer = setTimeout(() => this.flush(), this.intervalMs - elapsed);
  }

  flush(): void {
    if (this.timer) {
      clearTimeout(this.timer);
      this.timer = null;
    }
    const parts = this.parts;
    if (Object.keys(parts).length === 0) return;
    this.parts = {};
    this.lastFlush = Date.now();
    this.sink(parts);
  }
}

function errorMessage(e: unknown): string {
  if (e instanceof Error) return e.message || e.name;
  return String(e);
}

export function stableStringify(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(stableStringify).join(',')}]`;
  if (value && typeof value === 'object') {
    const obj = value as Record<string, unknown>;
    return `{${Object.keys(obj)
      .sort()
      .filter((k) => obj[k] !== undefined)
      .map((k) => `${JSON.stringify(k)}:${stableStringify(obj[k])}`)
      .join(',')}}`;
  }
  return JSON.stringify(value) ?? 'null';
}

export function titleFromText(text: string): string {
  const line = (text ?? '')
    .split(/\r?\n/)
    .map((l) => l.trim())
    .find(Boolean);
  if (!line) return '';
  const collapsed = line.replace(/\s+/g, ' ');
  return collapsed.length > MAX_TITLE_CHARS ? `${collapsed.slice(0, MAX_TITLE_CHARS - 1).trimEnd()}…` : collapsed;
}

// ───────────────────────────── argument validation ─────────────────────────────

function typeOf(value: unknown): string {
  if (value === null) return 'null';
  if (Array.isArray(value)) return 'array';
  return typeof value;
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function coerceValue(value: unknown, types: string[]): { ok: true; value: unknown } | { ok: false } {
  for (const t of types) {
    switch (t) {
      case 'string':
        if (typeof value === 'string') return { ok: true, value };
        break;
      case 'number':
        if (typeof value === 'number' && Number.isFinite(value)) return { ok: true, value };
        break;
      case 'integer':
        if (typeof value === 'number' && Number.isInteger(value)) return { ok: true, value };
        break;
      case 'boolean':
        if (typeof value === 'boolean') return { ok: true, value };
        break;
      case 'array':
        if (Array.isArray(value)) return { ok: true, value };
        break;
      case 'object':
        if (isPlainObject(value)) return { ok: true, value };
        break;
      case 'null':
        if (value === null) return { ok: true, value };
        break;
      default:
        return { ok: true, value };
    }
  }
  for (const t of types) {
    if ((t === 'number' || t === 'integer') && typeof value === 'string' && /^\s*-?\d+(\.\d+)?\s*$/.test(value)) {
      const n = Number(value);
      if (t === 'number' || Number.isInteger(n)) return { ok: true, value: n };
    }
    if (t === 'boolean' && typeof value === 'string' && /^\s*(true|false)\s*$/i.test(value)) {
      return { ok: true, value: value.trim().toLowerCase() === 'true' };
    }
    if ((t === 'array' || t === 'object') && typeof value === 'string' && /^\s*[[{]/.test(value)) {
      const parsed = parseJsonLenient(value);
      if (parsed.ok && (t === 'array' ? Array.isArray(parsed.value) : isPlainObject(parsed.value))) {
        return { ok: true, value: parsed.value };
      }
    }
    if (t === 'string' && (typeof value === 'number' || typeof value === 'boolean')) {
      return { ok: true, value: String(value) };
    }
    if (t === 'string' && (Array.isArray(value) || isPlainObject(value))) {
      return { ok: true, value: JSON.stringify(value, null, 2) };
    }
  }
  return { ok: false };
}

function schemaTypes(spec: unknown): string[] {
  if (!isPlainObject(spec)) return [];
  const t = spec.type;
  if (typeof t === 'string') return [t];
  if (Array.isArray(t)) return t.filter((x): x is string => typeof x === 'string');
  return [];
}

export function describeParameters(tool: ToolDefinition): string {
  const props = tool.parameters?.properties ?? {};
  const required = new Set(tool.parameters?.required ?? []);
  const parts = Object.entries(props).map(([name, spec]) => {
    const types = schemaTypes(spec);
    return `${name} (${types.join(' | ') || 'any'}${required.has(name) ? ', required' : ''})`;
  });
  return parts.length ? parts.join(', ') : '(no parameters)';
}

/** Checks required parameters and primitive types, coercing obvious mismatches (numeric strings, "true", JSON). */
export function validateArguments(
  tool: ToolDefinition,
  args: Record<string, unknown>,
): { ok: true; args: Record<string, unknown> } | { ok: false; error: string } {
  const props = (tool.parameters?.properties ?? {}) as Record<string, unknown>;
  const required = tool.parameters?.required ?? [];
  const out: Record<string, unknown> = {};
  const problems: string[] = [];

  for (const [key, value] of Object.entries(args ?? {})) {
    const types = schemaTypes(props[key]);
    // Optional parameters sent as null / "" (for non-string types) are treated as omitted.
    if (value === null && !types.includes('null')) continue;
    if (value === '' && types.length > 0 && !types.includes('string') && !required.includes(key)) continue;
    if (types.length === 0) {
      out[key] = value;
      continue;
    }
    const coerced = coerceValue(value, types);
    if (coerced.ok) out[key] = coerced.value;
    else problems.push(`"${key}" must be ${types.join(' or ')}, got ${typeOf(value)}`);
  }
  for (const key of required) {
    if (out[key] === undefined && !problems.some((p) => p.startsWith(`"${key}"`))) {
      problems.push(`missing required parameter "${key}"`);
    }
  }
  return problems.length ? { ok: false, error: problems.join('; ') } : { ok: true, args: out };
}

function snapshot<T>(value: T): T {
  return structuredClone(value);
}

function friendlyOllamaError(e: unknown, model: string): string {
  if (e instanceof OllamaError) {
    switch (e.code) {
      case 'unreachable':
        return `${e.message} Start Ollama (or check the Ollama URL in Settings) and try again.`;
      case 'model_not_found':
        return `Model "${model}" was not found in Ollama. Pull it with \`ollama pull ${model}\` or choose another model.`;
      case 'out_of_memory':
        return `Ollama ran out of memory running "${model}" (${e.message}). Try a smaller model or a smaller context window.`;
      case 'tools_unsupported':
        return `"${model}" does not support tool calling (${e.message}).`;
      case 'think_unsupported':
        return `"${model}" does not support thinking (${e.message}). Set the effort to Off and try again.`;
      default: {
        const parts = splitToolCallParseError(e.message);
        if (parts) {
          const start = parts.raw.replace(/\s+/g, ' ').trim();
          return (
            `Ollama could not read the model's tool call (${parts.reason}). The model wrote invalid JSON, usually raw line breaks ` +
            `inside a file's content. Start of the call: ${start.length > 160 ? `${start.slice(0, 160)}…` : start}`
          );
        }
        return `Ollama error: ${e.message}`;
      }
    }
  }
  return `Unexpected error: ${errorMessage(e)}`;
}

const TOOL_CALL_PARSE_ERROR_RE =
  /invalid character|unexpected end of JSON|error parsing tool call|cannot unmarshal|looking for beginning of (?:object key string|value)|after (?:object key|array element)/i;

/**
 * Ollama parses native tool calls itself and fails the whole stream when the model writes invalid JSON inside a
 * call — typically a raw newline in a string argument: `invalid character '\n' in string literal` (qwen3-vl does
 * this when writing multi-line files). Such a turn can be retried without native tools (text protocol), where our
 * own lenient parser repairs the JSON.
 */
export function isToolCallParseError(e: unknown): boolean {
  if (!(e instanceof OllamaError)) return false;
  // "error parsing tool call: raw='…'" carries the model's own text, which can contain words such as "memory" or
  // "not found" — never let those decide the class.
  if (/^\s*error parsing tool call/i.test(e.message)) return true;
  return e.code === 'other' && TOOL_CALL_PARSE_ERROR_RE.test(e.message);
}

/** Splits Ollama's `error parsing tool call: raw='<model text>', err=<reason>` into its parts (null: other shape). */
export function splitToolCallParseError(message: string): { raw: string; reason: string } | null {
  const head = /error parsing tool call:\s*raw='/i.exec(message);
  if (!head) return null;
  const start = head.index + head[0].length;
  const end = message.lastIndexOf("', err=");
  if (end < start) return null;
  return { raw: message.slice(start, end), reason: message.slice(end + "', err=".length).trim() };
}

export interface RecoveredToolCall {
  name: string;
  arguments: Record<string, unknown>;
}

/**
 * Ollama parses native tool calls itself and fails the whole stream when the model's JSON is invalid — gpt-oss and
 * qwen write multi-line files with raw line breaks inside the "content" string. The error still carries the model's
 * complete text (`raw='…'`), so the call is recovered here: the text is repaired (raw control characters escaped,
 * trailing commas dropped) and must then parse completely — a truncated call is never completed by guessing. The raw
 * text is either `{"name": …, "arguments": {…}}` or only the arguments (gpt-oss names the tool outside the JSON);
 * bare arguments are matched to the one tool whose schema they fit (all required keys present, no unknown keys).
 */
export function recoverToolCallFromParseError(e: unknown, tools: readonly ToolDefinition[]): RecoveredToolCall | null {
  if (!(e instanceof OllamaError) || tools.length === 0) return null;
  const parts = splitToolCallParseError(e.message);
  if (!parts) return null;
  let value: unknown;
  try {
    value = JSON.parse(repairJson(parts.raw.trim()));
  } catch {
    return null;
  }
  if (!isPlainObject(value)) return null;
  const byName = new Map(tools.map((t) => [t.name, t]));

  const wrappedName = typeof value.name === 'string' ? value.name.trim() : '';
  const wrappedArgs = value.arguments ?? value.parameters;
  if (wrappedName && byName.has(wrappedName) && (wrappedArgs === undefined || isPlainObject(wrappedArgs) || typeof wrappedArgs === 'string')) {
    const { args, error } = normalizeArguments(wrappedArgs ?? {});
    return error ? null : { name: wrappedName, arguments: args };
  }

  const keys = Object.keys(value);
  if (keys.length === 0) return null;
  let best: { tool: ToolDefinition; score: number }[] = [];
  for (const tool of tools) {
    const props = tool.parameters?.properties ?? {};
    const required = tool.parameters?.required ?? [];
    if (!required.every((k) => keys.includes(k))) continue;
    if (!keys.every((k) => Object.prototype.hasOwnProperty.call(props, k))) continue;
    const score = required.length;
    if (!best.length || score > best[0].score) best = [{ tool, score }];
    else if (score === best[0].score) best.push({ tool, score });
  }
  // Built-in tools win a tie against MCP tools (named `<server>__<tool>`); a remaining tie is ambiguous.
  if (best.length > 1) best = best.filter((b) => !b.tool.name.includes('__'));
  if (best.length !== 1) return null;
  return { name: best[0].tool.name, arguments: value };
}

/** Hidden hint for a retry after Ollama could not parse the model's tool call. */
export const TOOL_CALL_JSON_HINT =
  'Your last tool call could not be parsed: its JSON arguments were invalid (usually raw line breaks or unescaped quotes inside a string). ' +
  'Call the tool again with valid JSON: inside strings write a line break as \\n, a tab as \\t, a quote as \\" and a backslash as \\\\. ' +
  'For a long file, write a short first part with write_file and add the rest with edit_file.';

/**
 * Ollama refuses images for a model without vision support: `Multimodal data provided, but model does not support
 * multimodal requests.` (e.g. misreported capabilities) → the images are described by the vision model instead.
 */
export function isMultimodalUnsupportedError(e: unknown): boolean {
  return e instanceof OllamaError && /multimodal/i.test(e.message) && /not support/i.test(e.message);
}

/**
 * Ollama's chat templates (qwen3 family among others) fail the request when the rendered prompt has no user turn:
 * `no user query found in messages`. It happens when the prompt exceeds num_ctx and Ollama cuts messages off the
 * front — dropping the request itself — so the turn can be retried with a request that is certain to fit.
 */
export function isNoUserQueryError(e: unknown): boolean {
  return e instanceof OllamaError && /no user query found/i.test(e.message);
}

/** Puts saved image refs into a tool display: `image` → images, `browser` → screenshot; no display → an image display. */
export function withImageRefs(display: ToolDisplay | null, refs: ImageRef[]): ToolDisplay | null {
  if (!refs.length) return display;
  if (!display) return { kind: 'image', images: refs, caption: null };
  if (display.kind === 'image') return { ...display, images: [...(display.images ?? []), ...refs] };
  if (display.kind === 'browser') return { ...display, screenshot: display.screenshot ?? refs[0] };
  return display;
}

// ───────────────────────────── the run ─────────────────────────────

interface StreamResult {
  rawContent: string;
  rawThinking: string;
  nativeCalls: OllamaToolCall[];
  final: OllamaChatChunk | null;
  startedAt: number;
  firstThinkingAt: number | null;
  firstContentAt: number | null;
  promptChars: number;
}

type TurnResult =
  | { outcome: RunOutcome }
  | { assistant: AssistantMessage; calls: ToolCall[]; parseErrors: Map<string, string> };

class AgentRun {
  private readonly session: Session;
  private readonly signal: AbortSignal;
  private deps: AgentDeps | null = null;
  private tools: ToolDefinition[] = [];
  private toolSpecsCache: OllamaToolSpec[] | null = null;
  private protocol: ToolProtocol = 'none';
  private think: OllamaThink | undefined;
  private thinkRetried = false;
  private toolsRetried = false;
  private numCtx = 8192;
  private maxOutputChars = 4000;
  private systemPrompt: string | null = null;
  private systemPromptProtocol: ToolProtocol | null = null;
  /** id of the summary the cached system prompt was built with (the prompt is rebuilt when the summary changes) */
  private systemPromptSummaryId: string | null = null;
  /** Turns that had to be retried with the text protocol because Ollama could not parse a native tool call */
  private toolParseFallbacks = 0;
  /** Tool calls Ollama could not parse that were recovered from the raw text in its error */
  private toolCallRecoveries = 0;
  private currentAssistant: AssistantMessage | null = null;
  private lastStatusKey: string | null = null;
  private lastCallSig: string | null = null;
  private repeatCount = 0;
  private emptyRetryUsed = false;
  private intentNudges = 0;
  /** §20: turn of the last successful edit / of the last verification tool use, and verify nudges sent */
  private lastEditTurn = 0;
  private lastCheckTurn = 0;
  private verifyNudges = 0;
  /** Current turn of the run loop (1-based); 0 before the first turn */
  private turn = 0;
  private lastCompactTurn = Number.NEGATIVE_INFINITY;
  /** Compaction failed AUTO_COMPACT_MAX_FAILURES times in a row → off for the rest of the run */
  private autoCompactDisabled = false;
  private autoCompactFailures = 0;
  /** After a transient failure, compaction is not attempted again before this turn */
  private compactRetryTurn = 0;
  private lastCompactFailureTurn = Number.NEGATIVE_INFINITY;
  /**
   * Ollama rejected a request that "fit" by the prose chars/token ratio → the request guard sizes prompts with the
   * dense ratio for the rest of the run.
   */
  private denseFit = false;
  /** Request-guard warnings are shown at most once per run each */
  private syntheticUserWarned = false;
  private clipWarned = false;
  /** base64 cache and per-run failures for image routing (vision/router.ts) */
  private readonly imageState = createImageRoutingState();
  private imageRouting: ImageRouting | undefined;
  /** Ollama refused images for this model → describe them with the vision model for the rest of the run */
  private forceDescribeImages = false;
  private visionNotice: NoticeMessage | null = null;
  private visionImageCount = 0;
  /** An image-preparation warning was already shown in this run (shown at most once) */
  private imagePrepWarned = false;

  constructor(
    private readonly ctx: RunContext,
    private readonly input: RunInput,
    private readonly loadDeps: () => Promise<AgentDeps>,
  ) {
    this.session = ctx.session;
    this.signal = ctx.signal;
  }

  // ── plumbing ──

  private emit(event: ServerEvent): void {
    try {
      this.ctx.emit(event);
    } catch {
      /* a broken client connection must not break the run */
    }
  }

  private persist(): void {
    this.session.updatedAt = Date.now();
    try {
      this.ctx.persist();
    } catch {
      /* saving is retried on the next persist */
    }
  }

  private setStatus(status: RunStatus, detail: string | null = null): void {
    const key = `${status}\u0000${detail ?? ''}`;
    if (key === this.lastStatusKey) return;
    this.lastStatusKey = key;
    try {
      this.ctx.setStatus(status, detail);
    } catch {
      /* ignore */
    }
  }

  private invalidateStatus(): void {
    this.lastStatusKey = null;
  }

  private throwIfAborted(): void {
    if (this.signal.aborted) throw new RunAbortedError();
  }

  private get workspace(): string {
    return this.session.workspace ?? process.cwd();
  }

  private addNotice(level: NoticeMessage['level'], content: string): void {
    const notice: NoticeMessage = { id: newId('m'), createdAt: Date.now(), role: 'notice', level, content };
    this.session.messages.push(notice);
    this.emit({ type: 'message_added', sessionId: this.session.id, message: snapshot(notice) });
    this.persist();
  }

  /**
   * Tools for the next model call: mode tools plus session provider tools (getToolsForSession; providers such as the
   * Reinforce run-control tools register asynchronously, so the list is fetched again before every model call). Tool
   * calls are executed from this list. A changed list invalidates the cached tool specs and system prompt.
   */
  private refreshTools(): void {
    const { deps, session, ctx } = this;
    if (!deps) return;
    let next: ToolDefinition[];
    try {
      next = deps.getToolsForSession
        ? deps.getToolsForSession(session, ctx.settings)
        : deps.getToolsForMode(session.settings.permissionMode, ctx.settings);
    } catch {
      next = deps.getToolsForMode(session.settings.permissionMode, ctx.settings);
    }
    const changed = next.length !== this.tools.length || next.some((t, i) => t !== this.tools[i]);
    if (!changed) return;
    this.tools = next;
    this.toolSpecsCache = null;
    this.systemPrompt = null;
  }

  private toolSpecs(): OllamaToolSpec[] {
    if (!this.toolSpecsCache) this.toolSpecsCache = this.deps ? this.deps.toOllamaTools(this.tools) : [];
    return this.toolSpecsCache;
  }

  private getSystemPrompt(protocol: ToolProtocol = this.protocol): string {
    const { session, ctx } = this;
    const latestSummary = getLatestSummary(session.messages);
    if (this.systemPrompt === null || this.systemPromptProtocol !== protocol || this.systemPromptSummaryId !== (latestSummary?.id ?? null)) {
      this.systemPromptProtocol = protocol;
      this.systemPromptSummaryId = latestSummary?.id ?? null;
      const summary = latestSummary?.content ?? null;
      if (session.mode === 'code') {
        let dataDir: string | null = null;
        try {
          dataDir = this.deps?.getDataDir() ?? null;
        } catch {
          dataDir = null;
        }
        this.systemPrompt = buildCodeSystemPrompt({
          model: ctx.model,
          session,
          settings: ctx.settings,
          tools: this.tools,
          protocol: protocol === 'text' ? 'text' : 'native',
          summary,
          dataDir,
        });
      } else {
        this.systemPrompt = buildChatSystemPrompt({
          modelName: session.settings.model,
          model: ctx.model,
          settings: ctx.settings,
          effort: session.settings.effort,
          summary,
        });
      }
    }
    return this.systemPrompt;
  }

  private buildMessages(nudge: string | null, protocol: ToolProtocol = this.protocol): OllamaMessage[] {
    return buildOllamaMessages({
      session: this.session,
      model: this.ctx.model,
      protocol,
      systemPrompt: this.getSystemPrompt(protocol),
      nudge,
      images: this.imageRouting,
    });
  }

  /**
   * Image routing for the next model request (SPEC-PHASE2 §P5): attach images for vision models, or describe them
   * with the vision model (status analyzing_image, descriptions cached on the messages), or explain why not.
   */
  private async prepareImages(): Promise<void> {
    const { session, ctx } = this;
    try {
      const prepared = await abortable(
        prepareImageRouting(
          {
            ollama: ctx.ollama,
            settings: ctx.settings,
            signal: this.signal,
            setStatus: (status, detail) => this.setStatus(status, detail ?? null),
          },
          {
            session,
            model: ctx.model,
            forceDescribe: this.forceDescribeImages,
            state: this.imageState,
            onMessageUpdated: (message) => {
              this.emit({ type: 'message_updated', sessionId: session.id, message: snapshot(message) });
              this.persist();
            },
          },
        ),
        this.signal,
      );
      this.imageRouting = prepared.routing;
      if (prepared.described) this.noteVisionUse(prepared.described.model, prepared.described.count);
    } catch (e) {
      if (this.signal.aborted) throw new RunAbortedError();
      this.imageRouting = undefined;
      if (!this.imagePrepWarned) {
        this.imagePrepWarned = true;
        this.addNotice('warning', `Could not prepare the images for the model (${errorMessage(e)}).`);
      }
    }
  }

  /** One notice per run: "Used <vision model> to look at N image(s)" (updated when more images are described). */
  private noteVisionUse(model: string, count: number): void {
    const { session } = this;
    this.visionImageCount += count;
    const content = `Used ${model} to look at ${this.visionImageCount} image${this.visionImageCount === 1 ? '' : 's'}`;
    const existing = this.visionNotice;
    if (existing && session.messages.includes(existing)) {
      existing.content = content;
      this.emit({ type: 'message_updated', sessionId: session.id, message: snapshot(existing) });
      this.persist();
      return;
    }
    const notice: NoticeMessage = { id: newId('m'), createdAt: Date.now(), role: 'notice', level: 'info', content };
    session.messages.push(notice);
    this.visionNotice = notice;
    this.emit({ type: 'message_added', sessionId: session.id, message: snapshot(notice) });
    this.persist();
  }

  // ── main flow ──

  async run(): Promise<RunOutcome> {
    const { session, ctx } = this;
    this.setStatus('waiting_model');
    if (session.mode === 'code' && !session.workspace) {
      return { reason: 'error', error: 'Choose a project folder first' };
    }
    await this.addUserMessage();
    this.throwIfAborted();

    this.numCtx = clampContextWindow(session.settings.contextWindow, ctx.model);
    this.maxOutputChars = toolOutputCap(this.numCtx);
    this.think = resolveThink(ctx.model, session.settings.effort);
    if (session.mode === 'code') {
      this.deps = await abortable(this.loadDeps(), this.signal);
      if (this.deps.prepareSession) {
        try {
          await abortable(this.deps.prepareSession(session, ctx.settings, this.signal), this.signal);
        } catch (err) {
          this.throwIfAborted();
          console.error('[localclaude] preparing session tools failed:', err instanceof Error ? err.message : String(err));
        }
      }
      this.refreshTools();
      this.protocol = ctx.model && !ctx.model.capabilities.tools ? 'text' : 'native';
    }

    const configuredTurns = Math.floor(Number(ctx.settings.maxAgentTurns));
    const maxTurns =
      session.mode === 'code' ? (Number.isFinite(configuredTurns) && configuredTurns > 0 ? configuredTurns : DEFAULT_MAX_TURNS) : 1;

    let nudge: string | null = null;
    for (let turn = 1; ; turn++) {
      this.turn = turn;
      this.throwIfAborted();
      if (turn > maxTurns) {
        this.addNotice('warning', `Stopped after ${maxTurns} steps. Send a message to continue.`);
        return { reason: 'max_turns' };
      }
      await this.maybeAutoCompact(turn);
      if (turn > 1 && session.mode === 'code') this.refreshTools();

      const result = await this.modelTurn(nudge);
      nudge = null;
      if ('outcome' in result) return result.outcome;
      const { assistant, calls, parseErrors } = result;

      if (calls.length === 0) {
        if (session.mode === 'code' && !assistant.content.trim() && !this.emptyRetryUsed) {
          this.emptyRetryUsed = true;
          if (!assistant.thinking.trim()) this.removeMessage(assistant);
          nudge = EMPTY_REPLY_NUDGE;
          continue;
        }
        if (
          session.mode === 'code' &&
          this.tools.length > 0 &&
          this.intentNudges < MAX_INTENT_NUDGES &&
          needsIntentNudge(assistant.content, session.todos, session.settings.permissionMode)
        ) {
          // The model described what it will do (or left todos open) without calling a tool: ask it to act.
          this.intentNudges++;
          nudge = INTENT_NUDGE;
          continue;
        }
        if (
          session.mode === 'code' &&
          this.tools.length > 0 &&
          this.verifyNudges < MAX_VERIFY_NUDGES &&
          needsVerifyNudge(session, this.lastEditTurn, this.lastCheckTurn)
        ) {
          // §20: a builder that changed files must run them before it reports
          this.verifyNudges++;
          nudge = VERIFY_NUDGE;
          continue;
        }
        return { reason: 'completed' };
      }

      const stop = await this.runToolCalls(calls, parseErrors);
      if (stop) return stop;
    }
  }

  private async addUserMessage(): Promise<void> {
    const { session, input } = this;
    const msg: UserMessage = { id: newId('m'), createdAt: Date.now(), role: 'user', content: input.text ?? '' };
    if (input.images?.length) await this.storeUserImages(msg, input.images);
    if (input.files?.length) msg.files = input.files;
    if (session.settings.libraryIds?.length && msg.content.trim()) {
      this.setStatus('waiting_model', 'Searching your Library');
      const found = await retrievePassages(libraryService(), session.settings.libraryIds, msg.content);
      if (found?.passages.length) msg.library = found.passages;
      if (found?.note) msg.libraryNote = found.note;
      if (found?.guide.length) msg.libraryGuide = found.guide;
      this.setStatus('waiting_model');
    }
    session.messages.push(msg);
    this.emit({ type: 'message_added', sessionId: session.id, message: snapshot(msg) });
    if (DEFAULT_TITLES.has(session.title.trim())) {
      const title = titleFromText(msg.content) || (msg.files?.length ? titleFromText(msg.files[0].name) : '');
      if (title) session.title = title;
    }
    this.persist();
  }

  /**
   * Stores the attachments on disk (UserMessage.imageRefs; the inline `images` keep their names with dataBase64 '').
   * Images that can't be stored (unsupported format, disk error) stay inline so nothing is lost.
   */
  private async storeUserImages(msg: UserMessage, images: ImageAttachment[]): Promise<void> {
    const refs: ImageRef[] = [];
    const kept: ImageAttachment[] = [];
    for (const img of images) {
      if (!img || typeof img.dataBase64 !== 'string' || !img.dataBase64) continue;
      try {
        const buf = toImageBuffer(img.dataBase64);
        const ref = await saveImage({ data: buf, mimeType: img.mimeType, source: 'user', origin: null });
        refs.push(ref);
        this.imageState.data.set(ref.id, buf.toString('base64'));
        kept.push({ ...img, dataBase64: '' });
      } catch {
        kept.push(img);
      }
    }
    if (kept.length) msg.images = kept;
    if (refs.length) msg.imageRefs = refs;
  }

  /** Saves images returned by a tool (ToolResultMessage.images). Problems are reported to the model, not thrown. */
  private async storeToolImages(images: ToolImage[]): Promise<{ refs: ImageRef[]; problems: string[] }> {
    const refs: ImageRef[] = [];
    const problems: string[] = [];
    for (const img of images) {
      if (!img || (typeof img.data !== 'string' && !Buffer.isBuffer(img.data))) continue;
      try {
        const buf = toImageBuffer(img.data);
        const ref = await saveImage({ data: buf, mimeType: img.mimeType, source: img.source ?? 'file', origin: img.origin ?? null });
        refs.push(ref);
        this.imageState.data.set(ref.id, buf.toString('base64'));
      } catch (e) {
        problems.push(`An image returned by the tool could not be stored: ${errorMessage(e)}`);
      }
    }
    return { refs, problems };
  }

  private removeMessage(message: AssistantMessage): void {
    const idx = this.session.messages.indexOf(message);
    if (idx < 0) return;
    this.session.messages.splice(idx, 1);
    this.emit({ type: 'messages_replaced', sessionId: this.session.id, messages: snapshot(this.session.messages) });
    this.persist();
  }

  /** Characters of the prompt outside the messages: system prompt plus the native tool specs JSON. */
  private promptOverheadChars(protocol: ToolProtocol = this.protocol): number {
    return this.getSystemPrompt(protocol).length + this.toolSpecChars(protocol);
  }

  private toolSpecChars(protocol: ToolProtocol = this.protocol): number {
    return protocol === 'native' && this.tools.length ? JSON.stringify(this.toolSpecs()).length : 0;
  }

  /**
   * Books a failed automatic compaction. Transient errors (Ollama busy, an empty summary) must not switch compaction
   * off for good: it is retried AUTO_COMPACT_RETRY_TURNS turns later and only disabled after
   * AUTO_COMPACT_MAX_FAILURES consecutive failures. A success resets the count.
   */
  private noteCompactionFailure(e: unknown): void {
    this.autoCompactFailures++;
    this.lastCompactFailureTurn = this.turn;
    if (this.autoCompactFailures >= AUTO_COMPACT_MAX_FAILURES) {
      this.autoCompactDisabled = true;
      this.addNotice(
        'warning',
        `Automatic context compaction failed ${this.autoCompactFailures} times in a row (${errorMessage(e)}). Turned off for the rest of this run.`,
      );
      return;
    }
    this.compactRetryTurn = this.turn + AUTO_COMPACT_RETRY_TURNS;
    this.addNotice('warning', `Automatic context compaction failed (${errorMessage(e)}). Retrying in ${AUTO_COMPACT_RETRY_TURNS} steps.`);
  }

  private async maybeAutoCompact(turn: number): Promise<void> {
    const { ctx, session } = this;
    if (!ctx.settings.autoCompact || this.autoCompactDisabled || turn < this.compactRetryTurn) return;
    const overhead = this.promptOverheadChars();
    const estimated = estimatePromptTokens(session, overhead);
    // The normal cooldown (below) avoids compacting on every single turn, but a single turn can add enough on its
    // own — e.g. one dense JSON http_request/read_file result — to blow past num_ctx entirely. When we're already
    // at or over the hard limit, compact regardless of the cooldown: otherwise Ollama truncates the prompt from the
    // front on the next call and can drop the user turn entirely ("no user query found in messages").
    const overLimit = estimated >= this.numCtx;
    if (turn - this.lastCompactTurn < 2 && !overLimit) return;
    const ratio = Number(ctx.settings.compactThreshold);
    const threshold = (Number.isFinite(ratio) && ratio > 0 && ratio <= 1 ? ratio : 0.8) * this.numCtx;
    if (estimated <= threshold) return;
    if (!canCompact(session, true, overhead)) return;

    this.setStatus('compacting');
    try {
      // reservedChars: what stays in the prompt must fit next to the system prompt and tool specs (else Ollama cuts
      // the request off the front of the prompt)
      await compactSessionWith(ctx, { inRun: true, reservedChars: overhead });
      this.lastCompactTurn = turn;
      this.systemPrompt = null;
      this.autoCompactFailures = 0;
    } catch (e) {
      if (this.signal.aborted) throw new RunAbortedError();
      this.noteCompactionFailure(e);
    } finally {
      this.invalidateStatus();
    }
  }

  /**
   * Emergency re-compaction for the request guard: a much smaller tail budget (EMERGENCY_TAIL_BUDGET_SCALE), run
   * regardless of the normal threshold/cooldown. Skipped when compaction is off or disabled, already failed this turn,
   * or there is nothing to summarize. Returns true when the session was compacted.
   */
  private async emergencyCompact(protocol: ToolProtocol): Promise<boolean> {
    const { ctx, session } = this;
    if (!ctx.settings.autoCompact || this.autoCompactDisabled || this.lastCompactFailureTurn === this.turn) return false;
    const overhead = this.promptOverheadChars(protocol);
    if (!canCompact(session, true, overhead, EMERGENCY_TAIL_BUDGET_SCALE)) return false;
    this.setStatus('compacting');
    try {
      await compactSessionWith(ctx, { inRun: true, reservedChars: overhead, tailBudgetScale: EMERGENCY_TAIL_BUDGET_SCALE });
      this.lastCompactTurn = this.turn;
      this.systemPrompt = null;
      this.autoCompactFailures = 0;
      return true;
    } catch (e) {
      if (this.signal.aborted) throw new RunAbortedError();
      this.noteCompactionFailure(e);
      return false;
    } finally {
      this.invalidateStatus();
    }
  }

  /**
   * Builds the request and guarantees it can be sent: Ollama cuts an over-long prompt from the front and its chat
   * templates then fail with "no user query found in messages", so a request is never sent without a user turn or
   * (as far as we can estimate) above num_ctx.
   * 1. no user turn / over num_ctx → emergency re-compaction with a small tail budget and rebuild (`compact` — off
   *    while an assistant message of this turn is already in the session);
   * 2. still no user turn → a synthetic user message reconstructed from the original request + a warning notice;
   * 3. still over num_ctx (or `force`: Ollama has just rejected the prompt) → clip tool results / older messages in
   *    the outgoing request only, so the request itself always survives.
   */
  private async prepareRequest(
    nudge: string | null,
    protocol: ToolProtocol,
    opts: { compact: boolean; force?: boolean } = { compact: true },
  ): Promise<OllamaMessage[]> {
    let messages = this.buildMessages(nudge, protocol);
    const charsPerToken = this.denseFit ? DENSE_CHARS_PER_TOKEN : CHARS_PER_TOKEN;
    const hasUser = (ms: OllamaMessage[]) => ms.some((m) => m.role === 'user');
    const overLimit = (ms: OllamaMessage[]) => estimateRequestTokens(ms, this.toolSpecChars(protocol), charsPerToken) >= this.numCtx;
    if (!opts.force && hasUser(messages) && !overLimit(messages)) return messages;

    if (opts.compact && (await this.emergencyCompact(protocol))) {
      messages = this.buildMessages(nudge, protocol);
    }

    const ensured = ensureUserMessage(messages, buildSyntheticUserMessage(this.session));
    if (ensured.injected) {
      messages = ensured.messages;
      if (!this.syntheticUserWarned) {
        this.syntheticUserWarned = true;
        this.addNotice('warning', 'The conversation had no user message left to send; the request was reconstructed from the original request so the model can continue.');
      }
    }

    if (opts.force || overLimit(messages)) {
      const fitted = fitRequestToWindow(messages, {
        numCtx: this.numCtx,
        toolSpecChars: this.toolSpecChars(protocol),
        charsPerToken,
        force: opts.force,
      });
      if (fitted.clippedMessages > 0) {
        messages = fitted.messages;
        if (!this.clipWarned) {
          this.clipWarned = true;
          this.addNotice(
            'warning',
            `The context is larger than the model's window (${this.numCtx} tokens); ${fitted.clippedMessages} message${fitted.clippedMessages === 1 ? '' : 's'} of the request were shortened so the model still sees the request. Consider a larger context window or turning on automatic compaction.`,
          );
        }
      }
    }
    return messages;
  }

  private async modelTurn(nudge: string | null): Promise<TurnResult> {
    const { session } = this;
    let protocol = this.protocol;
    await this.prepareImages();
    let messages = await this.prepareRequest(nudge, protocol);
    let parseRetried = false;
    let parseHinted = false;
    let noUserQueryRetried = false;
    const assistant: AssistantMessage = {
      id: newId('m'),
      createdAt: Date.now(),
      role: 'assistant',
      content: '',
      thinking: '',
      toolCalls: [],
      model: session.settings.model,
      complete: false,
      thinkingMs: null,
      durationMs: null,
      usage: null,
      error: null,
      aborted: false,
    };
    session.messages.push(assistant);
    this.currentAssistant = assistant;
    this.emit({ type: 'message_added', sessionId: session.id, message: snapshot(assistant) });
    this.setStatus('waiting_model');

    for (;;) {
      try {
        const streamed = await this.streamOnce(assistant, messages, protocol);
        return this.finishAssistant(assistant, streamed);
      } catch (e) {
        if (this.signal.aborted) throw new RunAbortedError();
        if (e instanceof OllamaError && e.code === 'think_unsupported' && this.think !== undefined && !this.thinkRetried) {
          this.thinkRetried = true;
          this.think = undefined;
          this.resetAssistant(assistant);
          continue;
        }
        if (e instanceof OllamaError && e.code === 'tools_unsupported' && protocol === 'native' && !this.toolsRetried) {
          this.toolsRetried = true;
          this.protocol = 'text';
          protocol = 'text';
          this.systemPrompt = null;
          messages = await this.prepareRequest(nudge, protocol, { compact: false });
          this.resetAssistant(assistant);
          continue;
        }
        if (isToolCallParseError(e)) {
          const recovered = recoverToolCallFromParseError(e, this.tools);
          if (recovered) {
            // Ollama rejected the call only because of its JSON syntax — run it as the model intended.
            this.toolCallRecoveries++;
            if (this.toolCallRecoveries === 1) {
              this.addNotice(
                'info',
                `Recovered a ${recovered.name} call that Ollama could not parse (invalid JSON such as raw line breaks); running it as the model intended.`,
              );
            }
            return this.finishAssistant(assistant, {
              rawContent: assistant.content,
              rawThinking: assistant.thinking,
              nativeCalls: [{ function: { name: recovered.name, arguments: recovered.arguments } }],
              final: null,
              startedAt: assistant.createdAt,
              firstThinkingAt: null,
              firstContentAt: null,
              promptChars: 0,
            });
          }
        }
        if (isToolCallParseError(e) && protocol === 'native' && this.tools.length > 0 && !parseRetried) {
          // Retry this turn without native tools; after the second such failure keep the text protocol for the run.
          parseRetried = true;
          this.toolParseFallbacks++;
          protocol = 'text';
          if (this.toolParseFallbacks >= 2) this.protocol = 'text';
          messages = await this.prepareRequest(nudge, protocol, { compact: false });
          this.resetAssistant(assistant);
          continue;
        }
        if (isToolCallParseError(e) && this.tools.length > 0 && !parseHinted) {
          // Still unparseable (models such as gpt-oss emit native calls even without tools in the request): one more
          // try with a hint on how to write the JSON before the turn fails.
          parseHinted = true;
          parseRetried = true;
          messages = await this.prepareRequest(nudge ? `${nudge}\n\n${TOOL_CALL_JSON_HINT}` : TOOL_CALL_JSON_HINT, protocol, { compact: false });
          this.resetAssistant(assistant);
          continue;
        }
        if (isMultimodalUnsupportedError(e) && !this.forceDescribeImages && messages.some((m) => m.images?.length)) {
          // The model does not accept images after all: describe them with the vision model and retry.
          this.forceDescribeImages = true;
          this.resetAssistant(assistant);
          await this.prepareImages();
          this.setStatus('waiting_model');
          messages = await this.prepareRequest(nudge, protocol, { compact: false });
          continue;
        }
        if (isNoUserQueryError(e) && !noUserQueryRetried) {
          // Ollama cut the request off the front of an over-long prompt (our estimate was too optimistic: the content
          // tokenizes densely). Size this and every later request with the dense ratio and retry once with a prompt
          // that is clipped to fit — the session itself is left for the next compaction.
          noUserQueryRetried = true;
          this.denseFit = true;
          this.resetAssistant(assistant);
          messages = await this.prepareRequest(nudge, protocol, { compact: false, force: true });
          continue;
        }
        return { outcome: this.failAssistant(assistant, e) };
      }
    }
  }

  private resetAssistant(assistant: AssistantMessage): void {
    if (assistant.content || assistant.thinking) {
      assistant.content = '';
      assistant.thinking = '';
      this.emit({ type: 'message_updated', sessionId: this.session.id, message: snapshot(assistant) });
    }
    this.setStatus('waiting_model');
  }

  private async streamOnce(
    assistant: AssistantMessage,
    messages: OllamaMessage[],
    protocol: ToolProtocol = this.protocol,
  ): Promise<StreamResult> {
    const { session, ctx } = this;
    const options: NonNullable<OllamaChatRequest['options']> = { num_ctx: this.numCtx };
    const temperature = session.settings.temperature;
    if (temperature !== null && temperature !== undefined && Number.isFinite(temperature)) options.temperature = temperature;
    const req: OllamaChatRequest = {
      model: session.settings.model,
      messages,
      stream: true,
      options,
    };
    if (ctx.settings.keepAlive) req.keep_alive = ctx.settings.keepAlive;
    if (this.think !== undefined) req.think = this.think;
    if (protocol === 'native' && this.tools.length) req.tools = this.toolSpecs();

    const result: StreamResult = {
      rawContent: '',
      rawThinking: '',
      nativeCalls: [],
      final: null,
      startedAt: Date.now(),
      firstThinkingAt: null,
      firstContentAt: null,
      promptChars: messages.reduce((sum, m) => sum + m.content.length + (m.thinking?.length ?? 0), 0),
    };
    const splitter = new ThinkTagStreamSplitter();
    const deltas = new Throttled(DELTA_INTERVAL_MS, (parts) => {
      const event: ServerEvent = { type: 'message_delta', sessionId: session.id, messageId: assistant.id };
      if (parts.thinking) event.thinking = parts.thinking;
      if (parts.content) event.content = parts.content;
      this.emit(event);
    });
    const applyThinking = (text: string) => {
      if (!text) return;
      if (result.firstThinkingAt === null) result.firstThinkingAt = Date.now();
      if (result.firstContentAt === null) this.setStatus('thinking');
      assistant.thinking += text;
      deltas.add('thinking', text);
    };
    const applyContent = (text: string) => {
      if (!text) return;
      if (text.trim()) {
        if (result.firstContentAt === null) result.firstContentAt = Date.now();
        this.setStatus('generating');
      }
      assistant.content += text;
      deltas.add('content', text);
    };

    const iterator = ctx.ollama.chatStream(req, this.signal)[Symbol.asyncIterator]();
    let exhausted = false;
    try {
      for (;;) {
        const next = await abortable(iterator.next(), this.signal);
        if (next.done) {
          exhausted = true;
          break;
        }
        const chunk = next.value;
        const msg = chunk?.message;
        if (msg) {
          if (typeof msg.thinking === 'string' && msg.thinking) {
            result.rawThinking += msg.thinking;
            applyThinking(splitter.pushThinking(msg.thinking));
          }
          if (typeof msg.content === 'string' && msg.content) {
            result.rawContent += msg.content;
            const routed = splitter.pushContent(msg.content);
            applyThinking(routed.thinking);
            applyContent(routed.content);
          }
          if (Array.isArray(msg.tool_calls) && msg.tool_calls.length) {
            result.nativeCalls.push(...msg.tool_calls);
            if (result.firstContentAt === null) result.firstContentAt = Date.now();
          }
        }
        if (chunk?.done) result.final = chunk;
      }
      const tail = splitter.flush();
      applyThinking(tail.thinking);
      applyContent(tail.content);
    } finally {
      deltas.flush();
      if (!exhausted) iterator.return?.(undefined).catch(() => {});
    }
    return result;
  }

  private collectToolCallIds(): Set<string> {
    const ids = new Set<string>();
    for (const m of this.session.messages) {
      if (m.role === 'assistant') for (const c of m.toolCalls ?? []) ids.add(c.id);
    }
    return ids;
  }

  private finishAssistant(assistant: AssistantMessage, s: StreamResult): TurnResult {
    const { session } = this;
    const endAt = Date.now();
    const extracted = extractThinkFromContent(s.rawContent);
    let thinking = stripThinkTags(s.rawThinking).trim();
    if (extracted.thinking) thinking = thinking ? `${thinking}\n\n${extracted.thinking}` : extracted.thinking;
    let content = extracted.content;

    let parsed: { id?: string; name: string; arguments: Record<string, unknown>; error?: string }[] = [];
    if (s.nativeCalls.length) {
      parsed = s.nativeCalls.map((tc) => {
        const { args, error } = normalizeArguments(tc?.function?.arguments);
        return { id: tc?.id, name: String(tc?.function?.name ?? '').trim(), arguments: args, error };
      });
    } else if (this.protocol !== 'none') {
      const res = parseToolCalls(content, this.tools.map((t) => t.name));
      if (res.calls.length) {
        parsed = res.calls;
        content = res.cleaned;
      }
    }

    const usedIds = this.collectToolCallIds();
    const calls: ToolCall[] = [];
    const parseErrors = new Map<string, string>();
    for (const p of parsed) {
      let id = typeof p.id === 'string' && p.id.trim() && !usedIds.has(p.id) ? p.id : '';
      while (!id || usedIds.has(id)) id = newId('call');
      usedIds.add(id);
      calls.push({ id, name: p.name, arguments: p.arguments });
      if (p.error) parseErrors.set(id, p.error);
    }

    assistant.content = content.trim();
    assistant.thinking = thinking;
    assistant.toolCalls = calls;
    assistant.complete = true;
    assistant.durationMs = endAt - s.startedAt;
    assistant.thinkingMs =
      thinking && s.firstThinkingAt !== null ? Math.max(0, (s.firstContentAt ?? endAt) - s.firstThinkingAt) : null;

    let usage: Usage | null = null;
    if (s.final) {
      const evalCount = Number(s.final.eval_count ?? 0);
      const evalNs = Number(s.final.eval_duration ?? 0);
      usage = {
        promptTokens:
          typeof s.final.prompt_eval_count === 'number' ? s.final.prompt_eval_count : Math.ceil(s.promptChars / CHARS_PER_TOKEN),
        completionTokens: evalCount,
        contextWindow: this.numCtx,
        tokensPerSecond: evalNs > 0 && evalCount > 0 ? evalCount / (evalNs / 1e9) : null,
      };
    }
    assistant.usage = usage;
    this.currentAssistant = null;
    this.emit({ type: 'message_updated', sessionId: session.id, message: snapshot(assistant) });
    if (usage) {
      session.lastUsage = usage;
      this.emit({ type: 'usage', sessionId: session.id, usage: { ...usage } });
    }
    this.persist();
    return { assistant, calls, parseErrors };
  }

  private failAssistant(assistant: AssistantMessage, e: unknown): RunOutcome {
    const message = friendlyOllamaError(e, this.session.settings.model);
    assistant.error = message;
    assistant.complete = true;
    assistant.durationMs = Date.now() - assistant.createdAt;
    assistant.content = stripThinkTags(assistant.content).trim();
    this.currentAssistant = null;
    this.emit({ type: 'message_updated', sessionId: this.session.id, message: snapshot(assistant) });
    this.addNotice('error', message);
    return { reason: 'error', error: message };
  }

  // ── tools ──

  private pushResult(
    call: ToolCall,
    status: ToolResultMessage['status'],
    content: string,
    display: ToolDisplay | null,
    startedAt: number,
    images?: ImageRef[],
  ): void {
    const text = content && content.length ? content : '(no output)';
    let truncated = text;
    if (text.length > this.maxOutputChars) {
      // the footer is part of the budget, so the stored result never exceeds maxOutputChars
      const footer = truncationFooter(call.name, text.length, this.maxOutputChars);
      const room = Math.max(1, this.maxOutputChars - footer.length);
      try {
        truncated = this.deps ? this.deps.truncateMiddle(text, room) : text.slice(0, room);
      } catch {
        truncated = text.slice(0, room);
      }
      truncated += truncationFooter(call.name, text.length, truncated.length);
    }
    const msg: ToolResultMessage = {
      id: newId('m'),
      createdAt: Date.now(),
      role: 'tool',
      toolCallId: call.id,
      toolName: call.name || 'unknown',
      content: truncated,
      status,
      display,
      durationMs: Math.max(0, Date.now() - startedAt),
    };
    if (images?.length) msg.images = images;
    this.session.messages.push(msg);
    this.emit({ type: 'message_added', sessionId: this.session.id, message: snapshot(msg) });
    this.persist();
  }

  private describeCall(tool: ToolDefinition, args: Record<string, unknown>): string {
    try {
      const d = tool.describe(args);
      return typeof d === 'string' && d.trim() ? d : tool.name;
    } catch {
      return tool.name;
    }
  }

  private makeToolContext(call: ToolCall, describe: string, output: Throttled): ToolContext {
    const { session, ctx } = this;
    return {
      sessionId: session.id,
      workspace: this.workspace,
      signal: this.signal,
      settings: ctx.settings,
      maxOutputChars: this.maxOutputChars,
      ...(session.settings.libraryIds?.length ? { libraryIds: [...session.settings.libraryIds] } : {}),
      onOutput: (chunk: string) => {
        if (typeof chunk === 'string' && chunk) output.add('out', chunk);
      },
      askUser: async (question: string, options: string[]) => {
        output.flush();
        try {
          return await ctx.askQuestion({ toolCallId: call.id, question, options: Array.isArray(options) ? options : [] });
        } finally {
          this.invalidateStatus();
          if (!this.signal.aborted) this.setStatus('running_tool', describe);
        }
      },
      setTodos: (todos) => {
        session.todos = Array.isArray(todos) ? todos : [];
        this.emit({ type: 'todos_updated', sessionId: session.id, todos: snapshot(session.todos) });
        this.persist();
      },
    };
  }

  /** Runs the calls of one assistant message in order. Returns an outcome when the run must stop. */
  private async runToolCalls(calls: ToolCall[], parseErrors: Map<string, string>): Promise<RunOutcome | null> {
    const { session, ctx } = this;
    const deps = this.deps!;
    const mode = session.settings.permissionMode;

    for (let i = 0; i < calls.length; i++) {
      this.throwIfAborted();
      const call = calls[i];
      const startedAt = Date.now();
      const rest = calls.slice(i + 1);

      // loop guard
      const sig = `${call.name}\u0000${stableStringify(call.arguments)}`;
      if (sig === this.lastCallSig) this.repeatCount++;
      else {
        this.lastCallSig = sig;
        this.repeatCount = 1;
      }
      if (this.repeatCount >= 5) {
        this.pushResult(
          call,
          'error',
          `You already called ${call.name} with the same arguments ${this.repeatCount} times. Stop repeating it; try a different approach or answer.`,
          null,
          startedAt,
        );
        for (const r of rest) this.pushResult(r, 'aborted', 'Not executed: the run was stopped because the same tool call kept repeating.', null, Date.now());
        this.addNotice('warning', `Stopped: the model called ${call.name} with the same arguments ${this.repeatCount} times in a row.`);
        return { reason: 'completed' };
      }
      if (this.repeatCount >= 3) {
        this.pushResult(
          call,
          'error',
          `You already called ${call.name} with the same arguments ${this.repeatCount} times. Stop repeating it; try a different approach or answer.`,
          null,
          startedAt,
        );
        continue;
      }

      const tool = this.tools.find((t) => t.name === call.name);
      const available = this.tools.map((t) => t.name).join(', ');

      if (parseErrors.has(call.id)) {
        const expected = tool ? ` Expected parameters: ${describeParameters(tool)}.` : ` Available tools: ${available}.`;
        this.pushResult(
          call,
          'error',
          `Error: could not parse the tool call${call.name ? ` to ${call.name}` : ''}: ${parseErrors.get(call.id)} Send the call again with "arguments" as a valid JSON object.${expected}`,
          null,
          startedAt,
        );
        continue;
      }

      if (!tool) {
        let content: string;
        if (!call.name) content = `Error: the tool call has no tool name. Available tools: ${available}.`;
        else if (deps.getTool(call.name)) {
          content =
            mode === 'plan'
              ? `Error: ${call.name} is not available in plan mode (read-only). Investigate with the available tools and present your plan instead. Available tools: ${available}.`
              : `Error: ${call.name} is not available right now. Available tools: ${available}.`;
        } else content = `Error: unknown tool "${call.name}". Available tools: ${available}.`;
        this.pushResult(call, 'error', content, null, startedAt);
        continue;
      }

      const validated = validateArguments(tool, call.arguments ?? {});
      if (!validated.ok) {
        this.pushResult(
          call,
          'error',
          `Error: invalid arguments for ${tool.name}: ${validated.error}. Expected parameters: ${describeParameters(tool)}.`,
          null,
          startedAt,
        );
        continue;
      }
      const args = validated.args;
      const describe = this.describeCall(tool, args);
      this.setStatus('running_tool', describe);

      const output = new Throttled(TOOL_OUTPUT_INTERVAL_MS, (parts) => {
        if (parts.out) this.emit({ type: 'tool_output', sessionId: session.id, toolCallId: call.id, chunk: parts.out });
      });
      const toolCtx = this.makeToolContext(call, describe, output);

      // permission
      let verdict: PermissionVerdict;
      try {
        verdict = deps.checkPermission({ sessionId: session.id, tool, args, mode, workspace: this.workspace, allowRules: session.allowRules });
      } catch (e) {
        verdict = { action: 'deny', reason: `Permission check failed: ${errorMessage(e)}` };
      }
      if (verdict.action === 'deny') {
        this.pushResult(call, 'denied', verdict.reason, null, startedAt);
        continue;
      }
      if (verdict.action === 'ask') {
        let preview: ToolDisplay | null = null;
        if (tool.preview) {
          try {
            preview = (await abortable(Promise.resolve(tool.preview(args, toolCtx)), this.signal)) ?? null;
          } catch {
            this.throwIfAborted();
            preview = null;
          }
        }
        const response = await abortable(
          ctx.requestPermission({
            toolCallId: call.id,
            toolName: tool.name,
            args,
            title: verdict.title,
            description: verdict.description,
            preview,
            alwaysAllowLabel: verdict.alwaysAllowLabel,
          }),
          this.signal,
        );
        this.invalidateStatus();
        this.throwIfAborted();
        if (response.decision === 'deny') {
          const feedback = response.feedback?.trim();
          if (!feedback) {
            this.pushResult(call, 'denied', DENIED_RESULT, null, startedAt);
            for (const r of rest) this.pushResult(r, 'denied', DENIED_RESULT, null, Date.now());
            return { reason: 'completed' };
          }
          this.pushResult(call, 'denied', `The user denied this action and said: ${feedback}`, null, startedAt);
          for (const r of rest) {
            this.pushResult(r, 'denied', 'Not executed: the user denied an earlier action in this batch. Follow their feedback.', null, Date.now());
          }
          return null;
        }
        if (response.decision === 'allow_always' && verdict.alwaysAllowRule) {
          if (!session.allowRules.includes(verdict.alwaysAllowRule)) {
            session.allowRules.push(verdict.alwaysAllowRule);
            this.persist();
          }
        }
        this.setStatus('running_tool', describe);
      }

      // execute
      let result: ToolResult;
      let status: ToolResultMessage['status'];
      try {
        result = await abortable(Promise.resolve().then(() => tool.execute(args, toolCtx)), this.signal);
        if (!result || typeof result !== 'object') result = { content: String(result ?? '') };
        status = result.isError ? 'error' : 'ok';
      } catch (e) {
        output.flush();
        if (this.signal.aborted) throw new RunAbortedError();
        result = { content: `Error: ${errorMessage(e)}`, isError: true };
        status = 'error';
      } finally {
        this.invalidateStatus();
      }
      // §20: what the builder did last — changed files, or checked them by running / requesting / looking
      if (tool.permission === 'edit' && status === 'ok') this.lastEditTurn = this.turn;
      else if (isVerificationTool(tool)) this.lastCheckTurn = this.turn;
      output.flush();
      let content = typeof result.content === 'string' ? result.content : String(result.content ?? '');
      let display: ToolDisplay | null = result.display ?? null;
      let refs: ImageRef[] = [];
      if (Array.isArray(result.images) && result.images.length) {
        const stored = await this.storeToolImages(result.images);
        refs = stored.refs;
        display = withImageRefs(display, refs);
        if (stored.problems.length) content = `${content}\n\n(${stored.problems.join('; ')})`;
      }
      this.pushResult(call, status, content, display, startedAt, refs);
    }
    return null;
  }

  // ── failure handling ──

  /** Leaves the conversation valid after an abort or unexpected error and reports the outcome. */
  handleFailure(e: unknown): RunOutcome {
    const aborted = this.signal.aborted;
    const a = this.currentAssistant;
    if (a && !a.complete) {
      a.complete = true;
      a.durationMs = Date.now() - a.createdAt;
      a.content = stripThinkTags(a.content).trim();
      if (aborted) a.aborted = true;
      else a.error = `Unexpected error: ${errorMessage(e)}`;
      this.emit({ type: 'message_updated', sessionId: this.session.id, message: snapshot(a) });
    }
    this.currentAssistant = null;

    // every tool call of the latest assistant message needs a result
    const msgs = this.session.messages;
    for (let i = msgs.length - 1; i >= 0; i--) {
      const m = msgs[i];
      if (m.role === 'user') break;
      if (m.role !== 'assistant') continue;
      if (m.toolCalls?.length) {
        const answered = new Set(
          msgs.slice(i + 1).flatMap((x) => (x.role === 'tool' ? [x.toolCallId] : [])),
        );
        for (const call of m.toolCalls) {
          if (answered.has(call.id)) continue;
          if (aborted) this.pushResult(call, 'aborted', INTERRUPTED_RESULT, null, Date.now());
          else this.pushResult(call, 'error', `Not executed: ${errorMessage(e)}`, null, Date.now());
        }
      }
      break;
    }

    if (aborted) {
      this.persist();
      return { reason: 'aborted' };
    }
    const message = e instanceof OllamaError ? friendlyOllamaError(e, this.session.settings.model) : `Unexpected error: ${errorMessage(e)}`;
    this.addNotice('error', message);
    return { reason: 'error', error: message };
  }
}

export function createRunSession(deps?: AgentDeps | (() => Promise<AgentDeps>)): RunSession {
  let cached: Promise<AgentDeps> | null = null;
  const loadDeps = (): Promise<AgentDeps> => {
    if (typeof deps === 'object' && deps) return Promise.resolve(deps);
    if (!cached) {
      const loader = typeof deps === 'function' ? deps : loadDefaultDeps;
      cached = loader().catch((e) => {
        cached = null;
        throw e;
      });
    }
    return cached;
  };

  return async (ctx: RunContext, input: RunInput): Promise<RunOutcome> => {
    let run: AgentRun | null = null;
    try {
      run = new AgentRun(ctx, input, loadDeps);
      return await run.run();
    } catch (e) {
      try {
        if (run) return run.handleFailure(e);
      } catch (inner) {
        return { reason: ctx.signal.aborted ? 'aborted' : 'error', error: errorMessage(inner) };
      }
      return { reason: ctx.signal.aborted ? 'aborted' : 'error', error: errorMessage(e) };
    }
  };
}

export const runSession: RunSession = createRunSession();
