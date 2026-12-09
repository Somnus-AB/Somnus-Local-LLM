import type { ChatMessage, NoticeMessage, Session, SummaryMessage } from '../../shared/protocol';
import type { OllamaMessage } from '../ollama/types';
import { clampContextWindow, resolveThink } from '../ollama/models';
import type { CompactSession, RunContext } from './types';
import { newId } from './messages';
import { extractThinkFromContent, stripThinkTags } from './toolcallParser';

/** Token estimates and conversation compaction (SPEC.md §10). */

export const CHARS_PER_TOKEN = 3.5;
const IMAGE_TOKENS = 800;
const TOOL_RESULT_CLIP = 1500;
const MESSAGE_CLIP = 6000;
const TOOL_ARGS_CLIP = 1000;
/** Transcript larger than this share of the window is summarized in chunks */
const TRANSCRIPT_BUDGET_RATIO = 0.6;
const CHUNK_RATIO = 0.45;
/** Share of the window kept verbatim from the current request when compacting inside it */
const TAIL_BUDGET_RATIO = 0.25;
const LAST_GROUP_MAX_RATIO = 0.5;
/**
 * Chars/token used only to convert the tail-mode window budget (see `planCompaction`) into a character count.
 * Dense content — JSON tool results (`http_request`, `read_file` of data files), code — routinely tokenizes well
 * below the CHARS_PER_TOKEN average measured for prose, so a request that "fits" by the prose ratio can still
 * overflow num_ctx once Ollama actually tokenizes it. Using a denser ratio here shrinks the char budget we allow
 * for the same token budget, which is the conservative direction.
 */
const TAIL_BUDGET_CHARS_PER_TOKEN = 2.5;
/**
 * Chars/token for content Ollama has already proven to tokenize densely (it rejected a prompt that "fit" by the prose
 * ratio). Same value as the tail-mode budget ratio; exported for the request guard in loop.ts.
 */
export const DENSE_CHARS_PER_TOKEN = TAIL_BUDGET_CHARS_PER_TOKEN;
/** Extra headroom taken out of the computed tail-mode room, on top of the denser ratio above. */
const TAIL_BUDGET_SAFETY_RATIO = 0.85;
/**
 * Tail-budget multiplier for the emergency re-compaction the agent loop runs when a built request has no user turn
 * or is already over num_ctx: keep far fewer recent steps so the request itself is certain to fit.
 */
export const EMERGENCY_TAIL_BUDGET_SCALE = 0.25;
/** Share of the window left free for the model's reply when choosing what tail mode keeps */
const RESPONSE_RESERVE_RATIO = 0.2;
/** Room for the new summary (it goes into the system prompt; ~700 words) */
const SUMMARY_RESERVE_CHARS = 6000;
const MAX_MERGE_DEPTH = 3;
/** Characters of the original request reproduced verbatim in a synthetic user message (see buildSyntheticUserMessage) */
const SYNTHETIC_USER_SOURCE_CHARS = 600;
export const SYNTHETIC_USER_SUFFIX = '…(continue)';
/** Smallest size `fitRequestToWindow` clips a message down to (tool results / other messages) */
const FIT_TOOL_RESULT_FLOOR = TOOL_RESULT_CLIP;
const FIT_MESSAGE_FLOOR = 3000;

export function estimateTokens(text: string): number {
  return Math.ceil((text?.length ?? 0) / CHARS_PER_TOKEN);
}

/** Characters a message contributes to the prompt (images converted to their approximate token cost). */
export function messageChars(m: ChatMessage): number {
  switch (m.role) {
    case 'user':
      return (
        m.content.length +
        (m.images?.length ?? 0) * IMAGE_TOKENS * CHARS_PER_TOKEN +
        (m.files ?? []).reduce((sum, f) => sum + f.text.length + f.name.length + 40, 0)
      );
    case 'assistant':
      return (
        m.content.length +
        (m.thinking?.length ?? 0) +
        (m.toolCalls?.length ? JSON.stringify(m.toolCalls.map((c) => ({ name: c.name, arguments: c.arguments }))).length : 0)
      );
    case 'tool':
    case 'summary':
      return m.content.length;
    default:
      return 0;
  }
}

export function estimateSessionTokens(session: Session): number {
  return Math.ceil(session.messages.reduce((sum, m) => sum + messageChars(m), 0) / CHARS_PER_TOKEN);
}

/**
 * Estimated prompt tokens of the next model call: `lastUsage.promptTokens` + everything added since that call
 * (its own completion included), or all characters / 3.5 plus `overheadChars` (system prompt, tool specs) when no
 * usage is known.
 */
export function estimatePromptTokens(session: Session, overheadChars = 0): number {
  const msgs = session.messages;
  if (session.lastUsage && session.lastUsage.promptTokens > 0) {
    for (let i = msgs.length - 1; i >= 0; i--) {
      const m = msgs[i];
      if (m.role === 'assistant' && m.usage) {
        let chars = 0;
        for (let j = i; j < msgs.length; j++) chars += messageChars(msgs[j]);
        return session.lastUsage.promptTokens + Math.ceil(chars / CHARS_PER_TOKEN);
      }
    }
  }
  return Math.ceil((overheadChars + msgs.reduce((sum, m) => sum + messageChars(m), 0)) / CHARS_PER_TOKEN);
}

// ───────────────────────────── planning ─────────────────────────────

export interface CompactionPlan {
  /** Messages whose content goes into the summary (previous summary first when present) */
  summarize: ChatMessage[];
  /** Messages that stay verbatim after the new summary */
  keep: ChatMessage[];
  /** Number of user/assistant/tool messages removed from the conversation */
  removedCount: number;
}

function isSubstantive(m: ChatMessage): boolean {
  return m.role === 'user' || m.role === 'assistant' || m.role === 'tool';
}

/**
 * Chooses what to summarize. Keeps the last user message and everything after it (in a run) or the last 2 user
 * turns (manual). When that leaves nothing older to summarize — one long agentic request — the older steps of the
 * latest request are summarized instead, keeping the request itself plus the most recent steps.
 */
export function planCompaction(
  messages: ChatMessage[],
  opts: {
    inRun: boolean;
    contextWindow: number;
    /** characters of the prompt outside the messages (system prompt, tool specs) — tail mode keeps less when large */
    reservedChars?: number;
    /** multiplier (0–1] on the tail-mode budget; EMERGENCY_TAIL_BUDGET_SCALE keeps far fewer recent steps */
    tailBudgetScale?: number;
  },
): CompactionPlan | null {
  const userIdxs: number[] = [];
  messages.forEach((m, i) => {
    if (m.role === 'user') userIdxs.push(i);
  });
  if (userIdxs.length === 0) return null;
  const lastUser = userIdxs[userIdxs.length - 1];

  const candidates = opts.inRun
    ? [lastUser]
    : userIdxs.length >= 2
      ? [userIdxs[userIdxs.length - 2], lastUser]
      : [lastUser];
  for (const keepFrom of candidates) {
    const before = messages.slice(0, keepFrom);
    if (before.some(isSubstantive)) {
      return {
        summarize: before.filter((m) => m.role !== 'notice'),
        keep: messages.slice(keepFrom),
        removedCount: before.filter(isSubstantive).length,
      };
    }
  }

  // Tail mode: summarize the older steps of the latest request.
  const before = messages.slice(0, lastUser).filter((m) => m.role !== 'notice');
  const groups: ChatMessage[][] = [];
  for (const m of messages.slice(lastUser + 1)) {
    if (m.role === 'assistant' || groups.length === 0) groups.push([m]);
    else groups[groups.length - 1].push(m);
  }
  const windowChars = Math.max(1024, opts.contextWindow) * TAIL_BUDGET_CHARS_PER_TOKEN;
  // The kept request, the system prompt + tool specs, the new summary and the reply share the window with the kept
  // steps. A prompt larger than num_ctx is cut from the front by Ollama — dropping the request itself, which some chat
  // templates reject ("no user query found in messages"). windowChars already uses a conservative chars/token ratio
  // (dense tool-result JSON tokenizes worse than prose); TAIL_BUDGET_SAFETY_RATIO shaves further headroom off the
  // result so an underestimate anywhere in the chain still leaves margin before num_ctx.
  const room =
    (windowChars * (1 - RESPONSE_RESERVE_RATIO) -
      Math.max(0, opts.reservedChars ?? 0) -
      SUMMARY_RESERVE_CHARS -
      messageChars(messages[lastUser])) *
    TAIL_BUDGET_SAFETY_RATIO;
  const scale =
    typeof opts.tailBudgetScale === 'number' && Number.isFinite(opts.tailBudgetScale) && opts.tailBudgetScale > 0
      ? Math.min(1, opts.tailBudgetScale)
      : 1;
  const budget = Math.min(windowChars * TAIL_BUDGET_RATIO, room) * scale;
  const lastGroupMax = Math.min(windowChars * LAST_GROUP_MAX_RATIO, room) * scale;
  let used = 0;
  let keepGroups = 0;
  for (let g = groups.length - 1; g >= 0; g--) {
    const size = groups[g].reduce((s, m) => s + messageChars(m), 0);
    const fits = used + size <= budget || (keepGroups === 0 && size <= lastGroupMax);
    if (!fits) break;
    used += size;
    keepGroups++;
  }
  const middle = groups.slice(0, groups.length - keepGroups).flat();
  if (!middle.some(isSubstantive)) return null;
  return {
    summarize: [...before, messages[lastUser], ...middle.filter((m) => m.role !== 'notice')],
    keep: [messages[lastUser], ...groups.slice(groups.length - keepGroups).flat()],
    removedCount: middle.filter(isSubstantive).length,
  };
}

export function canCompact(session: Session, inRun: boolean, reservedChars = 0, tailBudgetScale = 1): boolean {
  return (
    planCompaction(session.messages, { inRun, contextWindow: session.settings.contextWindow, reservedChars, tailBudgetScale }) !== null
  );
}

// ───────────────────────────── outgoing request guard ─────────────────────────────

/** Characters one outgoing Ollama message contributes to the prompt (images counted as IMAGE_TOKENS each). */
function ollamaMessageChars(m: OllamaMessage, charsPerToken: number): number {
  return (
    (m.content?.length ?? 0) +
    (m.thinking?.length ?? 0) +
    (m.tool_calls?.length ? JSON.stringify(m.tool_calls).length : 0) +
    (m.images?.length ?? 0) * IMAGE_TOKENS * charsPerToken
  );
}

/**
 * Estimated prompt tokens of a built request: message text (system prompt included) plus `toolSpecChars` (the JSON of
 * the native tool specs, rendered into the prompt by Ollama), at `charsPerToken` (prose ratio by default; pass
 * DENSE_CHARS_PER_TOKEN once Ollama has shown the content tokenizes densely).
 */
export function estimateRequestTokens(messages: OllamaMessage[], toolSpecChars = 0, charsPerToken = CHARS_PER_TOKEN): number {
  const chars = messages.reduce((sum, m) => sum + ollamaMessageChars(m, charsPerToken), 0) + Math.max(0, toolSpecChars);
  return Math.ceil(chars / charsPerToken);
}

/**
 * Minimal synthetic user turn for a request that has no `role: 'user'` message at all (Ollama's chat templates reject
 * such a prompt: "no user query found in messages"). Reconstructed from the session's first user message — its first
 * ~600 characters verbatim — falling back to the session title.
 */
export function buildSyntheticUserMessage(session: Session): OllamaMessage {
  const firstUser = session.messages.find((m) => m.role === 'user' && m.content.trim());
  const source = (firstUser?.content ?? session.title ?? '').trim() || 'Continue the task';
  const head = source.length > SYNTHETIC_USER_SOURCE_CHARS ? source.slice(0, SYNTHETIC_USER_SOURCE_CHARS).trimEnd() : source;
  return { role: 'user', content: `${head}${SYNTHETIC_USER_SUFFIX}` };
}

/** Inserts `user` right after the leading system message (or first) when `messages` has no user turn. */
export function ensureUserMessage(messages: OllamaMessage[], user: OllamaMessage): { messages: OllamaMessage[]; injected: boolean } {
  if (messages.some((m) => m.role === 'user')) return { messages, injected: false };
  const at = messages.length > 0 && messages[0].role === 'system' ? 1 : 0;
  return { messages: [...messages.slice(0, at), user, ...messages.slice(at)], injected: true };
}

export interface FitRequestOptions {
  numCtx: number;
  /** characters of the native tool specs JSON sent with the request (0 for the text protocol / chat) */
  toolSpecChars?: number;
  /** chars/token used for the estimate; DENSE_CHARS_PER_TOKEN once Ollama has rejected a prompt as too long */
  charsPerToken?: number;
  /** clip down to the target even when the estimate says the request fits (Ollama has proven it does not) */
  force?: boolean;
}

export interface FitRequestResult {
  messages: OllamaMessage[];
  /** characters removed from message contents (0 when nothing was clipped) */
  clippedChars: number;
  clippedMessages: number;
  /** estimated tokens after clipping */
  estimatedTokens: number;
}

/** Smallest cap such that clipping every length in `lengths` down to it (not below `floor`) removes ≥ `excess` chars. */
function capForExcess(lengths: number[], excess: number, floor: number): number {
  const removedAt = (cap: number) => lengths.reduce((sum, len) => sum + Math.max(0, len - cap), 0);
  let lo = floor;
  let hi = Math.max(floor, ...lengths);
  if (removedAt(lo) < excess) return lo; // even the floor does not free enough: clip everything to the floor
  while (lo < hi) {
    const mid = Math.floor((lo + hi + 1) / 2);
    if (removedAt(mid) >= excess) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

/**
 * Last-resort, deterministic protection against Ollama cutting the front of an over-long prompt (which drops the user
 * turn — "no user query found in messages"): when the request is estimated at or above num_ctx (or `force`), clips
 * message contents in the outgoing request only — the session is untouched — until it fits the window with the reply
 * reserve. Tool results go first (largest first, levelled so several large results shrink evenly), then assistant
 * messages, then older user messages, then the latest user message; the system message is never touched. Images are
 * kept. Returns the input unchanged when nothing needs clipping.
 */
export function fitRequestToWindow(messages: OllamaMessage[], opts: FitRequestOptions): FitRequestResult {
  const charsPerToken = opts.charsPerToken && opts.charsPerToken > 0 ? opts.charsPerToken : CHARS_PER_TOKEN;
  const toolSpecChars = Math.max(0, opts.toolSpecChars ?? 0);
  const numCtx = Math.max(1, Math.floor(opts.numCtx));
  const estimate = estimateRequestTokens(messages, toolSpecChars, charsPerToken);
  const unchanged = { messages, clippedChars: 0, clippedMessages: 0, estimatedTokens: estimate };
  if (!opts.force && estimate < numCtx) return unchanged;
  const targetTokens = Math.floor(numCtx * (1 - RESPONSE_RESERVE_RATIO));
  if (estimate <= targetTokens) return unchanged;
  let excess = Math.ceil((estimate - targetTokens) * charsPerToken);

  const out = messages.map((m) => ({ ...m }));
  let lastUserIdx = -1;
  for (let i = out.length - 1; i >= 0; i--) {
    if (out[i].role === 'user') {
      lastUserIdx = i;
      break;
    }
  }
  const isToolResult = (m: OllamaMessage) => m.role === 'tool' || (m.role === 'user' && m.content.startsWith('<tool_result'));
  const phases: { pick: (m: OllamaMessage, i: number) => boolean; floor: number }[] = [
    { pick: (m, i) => isToolResult(m) && i !== lastUserIdx, floor: FIT_TOOL_RESULT_FLOOR },
    { pick: (m) => m.role === 'assistant', floor: FIT_MESSAGE_FLOOR },
    { pick: (m, i) => m.role === 'user' && i !== lastUserIdx && !isToolResult(m), floor: FIT_MESSAGE_FLOOR },
    { pick: (_m, i) => i === lastUserIdx, floor: FIT_MESSAGE_FLOOR },
  ];
  let clippedChars = 0;
  let clippedMessages = 0;
  for (const phase of phases) {
    if (excess <= 0) break;
    const idxs = out.map((m, i) => (m.role !== 'system' && phase.pick(m, i) && m.content.length > phase.floor ? i : -1)).filter((i) => i >= 0);
    if (idxs.length === 0) continue;
    const cap = capForExcess(idxs.map((i) => out[i].content.length), excess, phase.floor);
    for (const i of idxs) {
      const before = out[i].content.length;
      if (before <= cap) continue;
      out[i].content = clipMiddle(out[i].content, cap);
      const removed = before - out[i].content.length;
      clippedChars += removed;
      clippedMessages++;
      excess -= removed;
    }
  }
  if (clippedMessages === 0) return unchanged;
  return { messages: out, clippedChars, clippedMessages, estimatedTokens: estimateRequestTokens(out, toolSpecChars, charsPerToken) };
}

// ───────────────────────────── transcript ─────────────────────────────

export function clipMiddle(text: string, max: number): string {
  if (text.length <= max) return text;
  const marker = (n: number) => `\n[… ${n} characters omitted …]\n`;
  const room = Math.max(0, max - marker(text.length).length);
  const head = Math.floor(room * 0.6);
  const tail = room - head;
  return text.slice(0, head) + marker(text.length - head - tail) + (tail > 0 ? text.slice(text.length - tail) : '');
}

export function serializeTranscript(messages: ChatMessage[], maxEntryChars = MESSAGE_CLIP): string[] {
  const entries: string[] = [];
  for (const m of messages) {
    let entry: string | null = null;
    switch (m.role) {
      case 'summary':
        entry = `[SUMMARY OF EARLIER CONVERSATION]\n${m.content}`;
        break;
      case 'user': {
        const images = m.images?.length ? `\n[${m.images.length} image(s) attached]` : '';
        entry = `USER:\n${clipMiddle(m.content, MESSAGE_CLIP)}${images}`;
        break;
      }
      case 'assistant': {
        const calls = (m.toolCalls ?? []).map(
          (c) => `[tool call] ${c.name} ${clipMiddle(JSON.stringify(c.arguments ?? {}), TOOL_ARGS_CLIP)}`,
        );
        const content = clipMiddle(m.content, MESSAGE_CLIP);
        if (!content.trim() && calls.length === 0) break;
        entry = `ASSISTANT:\n${[content.trim(), ...calls].filter(Boolean).join('\n')}${m.error ? `\n[error: ${m.error}]` : ''}${m.aborted ? '\n[interrupted by the user]' : ''}`;
        break;
      }
      case 'tool':
        entry = `TOOL RESULT (${m.toolName}, ${m.status}):\n${clipMiddle(m.content, TOOL_RESULT_CLIP)}`;
        break;
      default:
        break;
    }
    if (entry !== null) entries.push(clipMiddle(entry, maxEntryChars));
  }
  return entries;
}

function summaryInstructions(mode: Session['mode']): string {
  const sections =
    mode === 'code'
      ? [
          '## User goals and requests',
          '## Decisions and constraints',
          '## Files already read (path: what it contains, one line each — so they are not read again)',
          '## Files created or modified (and their current state)',
          '## Commands and tests run (and their results)',
          '## Tools already run (one line: the searches, listings and lookups already done and what they found)',
          '## Unresolved errors',
          '## Next steps',
        ]
      : [
          '## User goals and requests',
          '## Decisions and constraints',
          '## Key information and answers given',
          '## Unresolved questions or errors',
          '## Next steps',
        ];
  return [
    'Use exactly these sections (write "None" under a section that has nothing):',
    ...sections,
    '',
    "Be specific: keep exact file paths, function and variable names, commands, error messages, numbers and the user's own wording of requirements. List every file whose contents appear in the input under \"Files already read\" with what it contains, so the work continues without reading it again. Do not invent anything that is not in the input. Keep it under about 700 words. Output only the summary.",
  ].join('\n');
}

interface SummarizeEnv {
  ctx: RunContext;
  numCtx: number;
  instructions?: string;
}

async function callModel(env: SummarizeEnv, userPrompt: string): Promise<string> {
  const { ctx, numCtx } = env;
  const system =
    ctx.session.mode === 'code'
      ? 'You write precise, faithful summaries of work sessions between a user and Somnus, an AI coding agent, so the agent can continue the work with a much shorter context.'
      : 'You write precise, faithful summaries of conversations between a user and an AI assistant, so the conversation can continue with a much shorter context.';
  const messages: OllamaMessage[] = [
    { role: 'system', content: system },
    {
      role: 'user',
      content: env.instructions?.trim()
        ? `${userPrompt}\n\nAdditional instructions for this summary: ${env.instructions.trim()}`
        : userPrompt,
    },
  ];
  const think = resolveThink(ctx.model, 'off');
  const result = await ctx.ollama.chat(
    {
      model: ctx.session.settings.model,
      messages,
      stream: true,
      ...(think !== undefined ? { think } : {}),
      keep_alive: ctx.settings.keepAlive || undefined,
      options: { num_ctx: numCtx, num_predict: Math.max(1024, Math.floor(numCtx * 0.5)) },
    },
    ctx.signal,
  );
  const content = stripThinkTags(extractThinkFromContent(result.content).content).trim();
  if (!content) throw new Error('the model returned an empty summary');
  return content;
}

function chunkEntries(entries: string[], chunkChars: number): string[][] {
  const chunks: string[][] = [];
  let current: string[] = [];
  let size = 0;
  for (const e of entries) {
    if (current.length && size + e.length + 2 > chunkChars) {
      chunks.push(current);
      current = [];
      size = 0;
    }
    current.push(e);
    size += e.length + 2;
  }
  if (current.length) chunks.push(current);
  return chunks;
}

async function summarizeEntries(env: SummarizeEnv, entries: string[], depth = 0): Promise<string> {
  const budgetChars = env.numCtx * TRANSCRIPT_BUDGET_RATIO * CHARS_PER_TOKEN;
  const joined = entries.join('\n\n');
  const mode = env.ctx.session.mode;
  if (joined.length <= budgetChars || depth >= MAX_MERGE_DEPTH) {
    const text = depth >= MAX_MERGE_DEPTH ? clipMiddle(joined, Math.floor(budgetChars)) : joined;
    const prompt =
      depth === 0
        ? `Summarize the conversation transcript below. Your summary will REPLACE the transcript, so include everything needed to continue the work without it.\n\n${summaryInstructions(mode)}\n\n<transcript>\n${text}\n</transcript>`
        : `Below are summaries of consecutive parts of one conversation, in chronological order. Merge them into a single summary. When parts conflict, the later part wins (for example the current state of a file).\n\n${summaryInstructions(mode)}\n\n<summaries>\n${text}\n</summaries>`;
    return callModel(env, prompt);
  }
  const chunkChars = Math.max(2000, env.numCtx * CHUNK_RATIO * CHARS_PER_TOKEN);
  const chunks = chunkEntries(entries, chunkChars);
  const partials: string[] = [];
  for (let i = 0; i < chunks.length; i++) {
    const body = chunks[i].join('\n\n');
    const prompt =
      depth === 0
        ? `This is part ${i + 1} of ${chunks.length} of a long conversation transcript. Summarize this part; the partial summaries will be merged later.\n\n${summaryInstructions(mode)}\n\n<transcript part="${i + 1}">\n${body}\n</transcript>`
        : `These are partial summaries (group ${i + 1} of ${chunks.length}) of one conversation, in chronological order. Merge them into one summary; later information wins on conflicts.\n\n${summaryInstructions(mode)}\n\n<summaries>\n${body}\n</summaries>`;
    partials.push(`[PART ${i + 1}]\n${await callModel(env, prompt)}`);
  }
  return summarizeEntries(env, partials, depth + 1);
}

// ───────────────────────────── compaction ─────────────────────────────

export interface CompactOptions {
  instructions?: string;
  /** true when called by the agent loop in the middle of a run (keeps the current request) */
  inRun?: boolean;
  /** characters of the prompt outside the messages (system prompt, tool specs); see planCompaction */
  reservedChars?: number;
  /** tail-mode budget multiplier; see planCompaction (EMERGENCY_TAIL_BUDGET_SCALE for the request guard) */
  tailBudgetScale?: number;
}

/** Summarizes older messages into one SummaryMessage. Throws if there is nothing to compact or the call fails. */
export async function compactSessionWith(ctx: RunContext, opts: CompactOptions = {}): Promise<{ removedCount: number }> {
  const session = ctx.session;
  const numCtx = clampContextWindow(session.settings.contextWindow, ctx.model);
  const plan = planCompaction(session.messages, {
    inRun: !!opts.inRun,
    contextWindow: numCtx,
    reservedChars: opts.reservedChars,
    tailBudgetScale: opts.tailBudgetScale,
  });
  if (!plan) throw new Error('Nothing to compact yet — the conversation is too short.');
  if (!session.settings.model) throw new Error('Choose a model first');

  const entries = serializeTranscript(
    plan.summarize,
    Math.min(MESSAGE_CLIP + 200, Math.max(1000, Math.floor(numCtx * CHUNK_RATIO * CHARS_PER_TOKEN))),
  );
  const summaryText = await summarizeEntries({ ctx, numCtx, instructions: opts.instructions }, entries);
  if (ctx.signal.aborted) throw new DOMException('Aborted', 'AbortError');

  const previous = plan.summarize.filter((m): m is SummaryMessage => m.role === 'summary');
  const previousCount = previous.reduce((sum, s) => sum + (s.replacedCount || 0), 0);
  const now = Date.now();
  const summary: SummaryMessage = {
    id: newId('m'),
    createdAt: now,
    role: 'summary',
    content: summaryText,
    replacedCount: previousCount + plan.removedCount,
  };
  const notice: NoticeMessage = {
    id: newId('m'),
    createdAt: now,
    role: 'notice',
    level: 'info',
    content: `Context compacted: ${plan.removedCount} message${plan.removedCount === 1 ? '' : 's'} summarized`,
  };
  session.messages = [summary, ...plan.keep, notice];
  session.lastUsage = null;
  session.updatedAt = now;
  ctx.emit({ type: 'messages_replaced', sessionId: session.id, messages: structuredClone(session.messages) });
  ctx.persist();
  return { removedCount: plan.removedCount };
}

export const compactSession: CompactSession = async (ctx, opts) => {
  ctx.setStatus('compacting');
  await compactSessionWith(ctx, { instructions: opts?.instructions, inRun: false });
};
