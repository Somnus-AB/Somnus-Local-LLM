import { randomBytes } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import type {
  AssistantMessage,
  ChatMessage,
  FileAttachment,
  ImageDescription,
  ImageRef,
  ModelInfo,
  Session,
  SummaryMessage,
  ToolCall,
  ToolResultMessage,
  UserMessage,
} from '../../shared/protocol';
import type { OllamaMessage } from '../ollama/types';
import { withLibrary } from '../library/retrieve';

/** Session messages → Ollama messages (SPEC.md §6.2, SPEC-PHASE2 §P5 image routing). */

/** native: tools via the API; text: tools described in the prompt and called with <tool_call> markup; none: chat */
export type ToolProtocol = 'native' | 'text' | 'none';

export const INTERRUPTED_RESULT = 'Interrupted by the user.';
/** Note for images when no routing information is given and the model has no vision */
export const IMAGE_OMITTED_NOTE = '[image omitted: model has no vision]';
/** Older images (outside the last MAX_ATTACHED_IMAGE_MESSAGES image-bearing messages) without a description */
export const IMAGE_OMITTED_CONTEXT_NOTE = '[image omitted to save context]';
export const IMAGE_UNAVAILABLE_NOTE =
  '[image not viewable: the current model has no vision and no vision model is installed]';
export const IMAGE_ROUTING_OFF_NOTE =
  '[image not viewable: the current model has no vision and automatic image description is turned off in Settings]';
export const IMAGE_NOT_LOADED_NOTE = '[image not available: the image file could not be loaded]';
/** Only images of the last N image-bearing messages are attached as pixels (vision models). */
export const MAX_ATTACHED_IMAGE_MESSAGES = 3;
export const MAX_MENTION_FILE_BYTES = 200 * 1024;
export const MAX_MENTION_DIR_ENTRIES = 200;
const MAX_MENTION_LINE_CHARS = 2000;
const MAX_MENTIONS_PER_MESSAGE = 20;

/**
 * How images reach the model for one request (prepared by vision/router.ts prepareImageRouting):
 * - attach:   the model has vision → base64 of the images of the last MAX_ATTACHED_IMAGE_MESSAGES image-bearing
 *             messages from `data`; older images become their cached description or IMAGE_OMITTED_CONTEXT_NOTE.
 * - describe: vision-model descriptions (message.imageDescriptions) are sent as text.
 * - none:     no way to see images → cached descriptions if any, otherwise `missingNote`.
 */
export interface ImageRouting {
  mode: 'attach' | 'describe' | 'none';
  /** base64 by image id (attach mode) */
  data?: ReadonlyMap<string, string>;
  /** Why an image of an image-bearing message could not be viewed, by image id */
  errors?: ReadonlyMap<string, string>;
  /** Note for images without description in `none` mode (default IMAGE_OMITTED_NOTE) */
  missingNote?: string;
}

export interface BuildMessagesOptions {
  session: Session;
  model: ModelInfo | null;
  protocol: ToolProtocol;
  systemPrompt: string;
  /** Hidden extra user message appended at the end (not stored in the session) */
  nudge?: string | null;
  /** Image routing for this request; default: attach inline (legacy) images for vision models, notes otherwise */
  images?: ImageRouting;
}

/** Random id such as `m_3f9a1c0b7d2e` (messages) or `call_…` (tool calls). */
export function newId(prefix: string): string {
  return `${prefix}_${randomBytes(6).toString('hex')}`;
}

export function getLatestSummary(messages: ChatMessage[]): SummaryMessage | null {
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i];
    if (m.role === 'summary') return m;
  }
  return null;
}

// ───────────────────────────── @mentions ─────────────────────────────

function samePathCase(): boolean {
  return process.platform !== 'win32' && process.platform !== 'darwin';
}

function isInsideDir(parent: string, child: string): boolean {
  let p = path.resolve(parent);
  let c = path.resolve(child);
  if (!samePathCase()) {
    p = p.toLowerCase();
    c = c.toLowerCase();
  }
  const rel = path.relative(p, c);
  return rel === '' || (!rel.startsWith('..') && !path.isAbsolute(rel));
}

function relativeDisplay(workspace: string, abs: string): string {
  const rel = path.relative(workspace, abs).split(path.sep).join('/');
  return rel || '.';
}

/** Extracts `@path` and `@"path with spaces"` tokens (must start the text or follow whitespace). */
export function findMentions(text: string): string[] {
  const out: string[] = [];
  const re = /(^|\s)@(?:"([^"\r\n]+)"|([^\s"]+))/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text))) {
    const token = (m[2] ?? m[3] ?? '').trim();
    if (token && !out.includes(token)) out.push(token);
  }
  return out;
}

function numberLines(text: string): string {
  const lines = text.split(/\r?\n/);
  if (lines.length > 1 && lines[lines.length - 1] === '') lines.pop();
  return lines
    .map((line, i) => {
      const l = line.length > MAX_MENTION_LINE_CHARS ? line.slice(0, MAX_MENTION_LINE_CHARS) + '… [line truncated]' : line;
      return `${String(i + 1).padStart(6, ' ')}\t${l}`;
    })
    .join('\n');
}

function escapeAttr(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/"/g, '&quot;');
}

function describeMention(workspace: string, abs: string): string | null {
  let stat: fs.Stats;
  try {
    stat = fs.statSync(abs);
  } catch {
    return null;
  }
  if (stat.isDirectory()) {
    const display = relativeDisplay(workspace, abs);
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(abs, { withFileTypes: true });
    } catch (e) {
      return `<directory path="${escapeAttr(display === '.' ? './' : display + '/')}">\n(could not list: ${(e as Error).message})\n</directory>`;
    }
    entries.sort((a, b) => {
      const ad = a.isDirectory() ? 0 : 1;
      const bd = b.isDirectory() ? 0 : 1;
      return ad - bd || a.name.localeCompare(b.name);
    });
    const shown = entries.slice(0, MAX_MENTION_DIR_ENTRIES).map((e) => (e.isDirectory() ? `${e.name}/` : e.name));
    if (entries.length > MAX_MENTION_DIR_ENTRIES) shown.push(`… (${entries.length - MAX_MENTION_DIR_ENTRIES} more entries)`);
    if (shown.length === 0) shown.push('(empty directory)');
    return `<directory path="${escapeAttr(display === '.' ? './' : display + '/')}">\n${shown.join('\n')}\n</directory>`;
  }
  if (!stat.isFile()) return null;
  const display = relativeDisplay(workspace, abs);
  if (stat.size > MAX_MENTION_FILE_BYTES) {
    return `<file path="${escapeAttr(display)}">\n(file is too large to attach: ${Math.round(stat.size / 1024)} KB — use read_file with offset/limit)\n</file>`;
  }
  let buf: Buffer;
  try {
    buf = fs.readFileSync(abs);
  } catch (e) {
    return `<file path="${escapeAttr(display)}">\n(could not read: ${(e as Error).message})\n</file>`;
  }
  if (buf.subarray(0, 8192).includes(0)) {
    return `<file path="${escapeAttr(display)}">\n(binary file — contents not shown)\n</file>`;
  }
  let text = buf.toString('utf8');
  if (text.charCodeAt(0) === 0xfeff) text = text.slice(1);
  return `<file path="${escapeAttr(display)}">\n${text.length ? numberLines(text) : '(file is empty)'}\n</file>`;
}

/**
 * Returns the model-facing text for a user message in code mode: the original text plus an attachment block for
 * every @mention that resolves to a file/directory inside the workspace.
 */
export function expandMentions(text: string, workspace: string): string {
  const mentions = findMentions(text).slice(0, MAX_MENTIONS_PER_MESSAGE);
  if (mentions.length === 0) return text;
  const blocks: string[] = [];
  const seen = new Set<string>();
  for (const token of mentions) {
    const candidates = [token];
    const stripped = token.replace(/[.,;:!?)\]}'"`]+$/, '');
    if (stripped && stripped !== token) candidates.push(stripped);
    for (const cand of candidates) {
      const abs = path.resolve(workspace, cand);
      if (!isInsideDir(workspace, abs)) continue;
      const key = samePathCase() ? abs : abs.toLowerCase();
      if (seen.has(key)) break;
      const block = describeMention(workspace, abs);
      if (block) {
        seen.add(key);
        blocks.push(block);
        break;
      }
    }
  }
  return blocks.length ? `${text}\n\n${blocks.join('\n\n')}` : text;
}

const mentionCache = new WeakMap<UserMessage, { workspace: string; content: string }>();

function userContent(msg: UserMessage, session: Session): string {
  return withLibrary(withFiles(mentionedContent(msg, session), msg.files), msg.library, msg.libraryGuide);
}

function mentionedContent(msg: UserMessage, session: Session): string {
  if (session.mode !== 'code' || !session.workspace) return msg.content;
  const cached = mentionCache.get(msg);
  if (cached && cached.workspace === session.workspace) return cached.content;
  const content = expandMentions(msg.content, session.workspace);
  mentionCache.set(msg, { workspace: session.workspace, content });
  return content;
}

/**
 * Files attached to a message (Chat and Code), after its text. Each is wrapped in a tag with its name, so the model
 * can tell the files apart and quote them by name.
 */
export function withFiles(text: string, files: readonly FileAttachment[] | undefined): string {
  if (!files?.length) return text;
  const blocks = files.map((f) => {
    const name = f.name.replace(/["<>]/g, "'");
    const note = f.truncated ? `\n[Only the beginning of ${name} is included: the file is longer than the attachment limit.]` : '';
    return `<attached_file name="${name}">\n${f.text}${note}\n</attached_file>`;
  });
  return `${text}${text.trim() ? '\n\n' : ''}${blocks.join('\n\n')}`;
}

// ───────────────────────────── serialization helpers ─────────────────────────────

export function serializeTextToolCall(call: { name: string; arguments: Record<string, unknown> }): string {
  return `<tool_call>\n${JSON.stringify({ name: call.name, arguments: call.arguments })}\n</tool_call>`;
}

export function formatTextToolResult(name: string, id: string, content: string): string {
  return `<tool_result name="${escapeAttr(name)}" id="${escapeAttr(id)}">\n${content}\n</tool_result>`;
}

// ───────────────────────────── images ─────────────────────────────

export type ImageMessage = UserMessage | ToolResultMessage;

/** One image of a message: a stored image (ref) or a legacy inline attachment (inlineData). */
export interface MessageImage {
  /** ImageRef id, or `<messageId>#<index>` for legacy inline attachments */
  id: string;
  ref: ImageRef | null;
  inlineData: string | null;
}

/** Images carried by a user message (imageRefs + legacy inline base64) or a tool result (images). */
export function messageImages(msg: ChatMessage): MessageImage[] {
  const out: MessageImage[] = [];
  if (msg.role === 'user') {
    for (const ref of msg.imageRefs ?? []) {
      if (ref && typeof ref.id === 'string' && ref.id) out.push({ id: ref.id, ref, inlineData: null });
    }
    (msg.images ?? []).forEach((img, i) => {
      if (img && typeof img.dataBase64 === 'string' && img.dataBase64) {
        out.push({ id: `${msg.id}#${i}`, ref: null, inlineData: img.dataBase64 });
      }
    });
  } else if (msg.role === 'tool') {
    for (const ref of msg.images ?? []) {
      if (ref && typeof ref.id === 'string' && ref.id) out.push({ id: ref.id, ref, inlineData: null });
    }
  }
  return out;
}

/** The messages sent to the model: everything after the latest summary. */
export function relevantMessages(messages: ChatMessage[]): ChatMessage[] {
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i].role === 'summary') return messages.slice(i + 1);
  }
  return messages;
}

/** User/tool messages with at least one image, among the messages sent to the model (oldest first). */
export function imageBearingMessages(messages: ChatMessage[]): ImageMessage[] {
  return relevantMessages(messages).filter(
    (m): m is ImageMessage => (m.role === 'user' || m.role === 'tool') && messageImages(m).length > 0,
  );
}

/** The messages whose images are attached as pixels / described on demand (the last MAX_ATTACHED_IMAGE_MESSAGES). */
export function recentImageMessages(messages: ChatMessage[]): ImageMessage[] {
  return imageBearingMessages(messages).slice(-MAX_ATTACHED_IMAGE_MESSAGES);
}

export function findImageDescription(msg: ImageMessage, imageId: string): ImageDescription | null {
  const list = msg.imageDescriptions ?? [];
  for (let i = list.length - 1; i >= 0; i--) {
    const d = list[i];
    if (d && d.imageId === imageId && typeof d.text === 'string' && d.text.trim()) return d;
  }
  return null;
}

export function formatImageDescription(index: number, description: ImageDescription): string {
  return `[Image ${index} — described by ${description.model}]\n${description.text.trim()}`;
}

/** Model-facing content + base64 images for one image-bearing message. */
function renderImages(
  msg: ImageMessage,
  content: string,
  routing: ImageRouting,
  recent: boolean,
): { content: string; images: string[] | undefined } {
  const imgs = messageImages(msg);
  if (imgs.length === 0) return { content, images: undefined };
  const attached: string[] = [];
  const blocks: string[] = [];
  imgs.forEach((img, i) => {
    const n = i + 1;
    if (routing.mode === 'attach' && recent) {
      const data = img.inlineData ?? routing.data?.get(img.id) ?? null;
      if (data) {
        attached.push(data);
        return;
      }
    }
    const description = findImageDescription(msg, img.id);
    if (description) {
      blocks.push(formatImageDescription(n, description));
      return;
    }
    const error = routing.errors?.get(img.id);
    if (error) {
      blocks.push(`[Image ${n} could not be viewed: ${error}]`);
      return;
    }
    if (routing.mode === 'none') blocks.push(routing.missingNote ?? IMAGE_OMITTED_NOTE);
    else if (routing.mode === 'attach' && recent) blocks.push(IMAGE_NOT_LOADED_NOTE);
    else blocks.push(recent ? IMAGE_UNAVAILABLE_NOTE : IMAGE_OMITTED_CONTEXT_NOTE);
  });
  return {
    content: blocks.length ? [content, ...blocks].filter(Boolean).join('\n\n') : content,
    images: attached.length ? attached : undefined,
  };
}

// ───────────────────────────── conversion ─────────────────────────────

export function buildOllamaMessages(opts: BuildMessagesOptions): OllamaMessage[] {
  const { session, model, systemPrompt } = opts;
  const textProtocol = opts.protocol === 'text';
  const vision = model ? model.capabilities.vision : true;
  const routing: ImageRouting = opts.images ?? { mode: vision ? 'attach' : 'none', missingNote: IMAGE_OMITTED_NOTE };
  const out: OllamaMessage[] = [{ role: 'system', content: systemPrompt }];

  const relevant = relevantMessages(session.messages);
  const recentImages = new Set<ChatMessage>(recentImageMessages(session.messages));
  let latestUserIdx = -1;
  for (let i = relevant.length - 1; i >= 0; i--) {
    if (relevant[i].role === 'user') {
      latestUserIdx = i;
      break;
    }
  }

  const pushUser = (content: string, images?: string[]) => {
    const last = out[out.length - 1];
    if (out.length > 1 && last.role === 'user') {
      last.content = last.content ? (content ? `${last.content}\n\n${content}` : last.content) : content;
      if (images?.length) last.images = [...(last.images ?? []), ...images];
      return;
    }
    const msg: OllamaMessage = { role: 'user', content };
    if (images?.length) msg.images = images;
    out.push(msg);
  };

  const pushToolResult = (id: string, name: string, content: string, images?: string[]) => {
    if (textProtocol) pushUser(formatTextToolResult(name, id, content), images);
    else {
      const msg: OllamaMessage = { role: 'tool', tool_name: name, tool_call_id: id, content };
      if (images?.length) msg.images = images;
      out.push(msg);
    }
  };

  let pending: ToolCall[] = [];
  const answered = new Set<string>();
  const closePending = () => {
    for (const call of pending) {
      if (!answered.has(call.id)) pushToolResult(call.id, call.name, INTERRUPTED_RESULT);
    }
    pending = [];
    answered.clear();
  };

  relevant.forEach((msg, idx) => {
    switch (msg.role) {
      case 'user': {
        closePending();
        const rendered = renderImages(msg, userContent(msg, session), routing, recentImages.has(msg));
        pushUser(rendered.content, rendered.images);
        break;
      }
      case 'assistant': {
        closePending();
        const a = msg as AssistantMessage;
        const calls = a.toolCalls ?? [];
        const content = a.content ?? '';
        if (!content.trim() && calls.length === 0) break;
        const includeThinking = idx > latestUserIdx && !!a.thinking?.trim();
        if (textProtocol) {
          const parts = [content.trim(), ...calls.map(serializeTextToolCall)].filter(Boolean);
          const m: OllamaMessage = { role: 'assistant', content: parts.join('\n\n') };
          if (includeThinking) m.thinking = a.thinking;
          out.push(m);
        } else {
          const m: OllamaMessage = { role: 'assistant', content };
          if (includeThinking) m.thinking = a.thinking;
          if (calls.length) {
            m.tool_calls = calls.map((c) => ({ id: c.id, function: { name: c.name, arguments: c.arguments ?? {} } }));
          }
          out.push(m);
        }
        pending = [...calls];
        break;
      }
      case 'tool': {
        const rendered = renderImages(msg, msg.content, routing, recentImages.has(msg));
        const isPending = pending.some((c) => c.id === msg.toolCallId) && !answered.has(msg.toolCallId);
        if (isPending) {
          answered.add(msg.toolCallId);
          pushToolResult(msg.toolCallId, msg.toolName, rendered.content, rendered.images);
        } else {
          // Result without a matching call (e.g. history edited by compaction): keep the information as text.
          pushUser(formatTextToolResult(msg.toolName, msg.toolCallId, rendered.content), rendered.images);
        }
        break;
      }
      default:
        // summary → system prompt; notice → UI only
        break;
    }
  });
  closePending();

  if (opts.nudge) pushUser(opts.nudge);
  return out;
}
