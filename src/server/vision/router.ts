import type {
  AssistantMessage,
  ChatMessage,
  GlobalSettings,
  ImageDescription,
  ImageRef,
  ModelInfo,
  RunStatus,
  Session,
} from '../../shared/protocol';
import { OllamaError, type OllamaChatRequest, type OllamaClient } from '../ollama/types';
import { extractThinkFromContent, stripThinkTags } from '../agent/toolcallParser';
import {
  findImageDescription,
  IMAGE_ROUTING_OFF_NOTE,
  IMAGE_UNAVAILABLE_NOTE,
  messageImages,
  recentImageMessages,
  type ImageMessage,
  type ImageRouting,
} from '../agent/messages';
import { loadImageBase64 } from './images';

/** Automatic image routing (SPEC-PHASE2 §P5 router.ts): describe images with a vision model for non-vision models. */

export const DEFAULT_VISION_MODEL = 'qwen3-vl:latest';
export const VISION_NUM_CTX = 8192;
const VISION_NUM_PREDICT = 1500;
const MAX_DESCRIPTION_CHARS = 8000;
const MAX_QUESTION_CHARS = 1500;
const MAX_TOOL_NOTE_CHARS = 300;

/** The parts of a RunContext the router needs (a full RunContext satisfies it). */
export interface VisionContext {
  ollama: OllamaClient;
  settings: GlobalSettings;
  signal?: AbortSignal;
  setStatus?(status: RunStatus, detail?: string | null): void;
}

export class VisionUnavailableError extends Error {
  constructor(message = 'No vision model is installed. Pull one, e.g. `ollama pull qwen3-vl`, or choose one in Settings → Vision.') {
    super(message);
    this.name = 'VisionUnavailableError';
  }
}

function abortError(): DOMException {
  return new DOMException('Aborted', 'AbortError');
}

function isAbort(err: unknown, signal?: AbortSignal): boolean {
  if (signal?.aborted) return true;
  if (err instanceof OllamaError) return err.code === 'aborted';
  const e = err as { name?: unknown } | null;
  return e?.name === 'AbortError';
}

function errorMessage(err: unknown): string {
  return err instanceof Error ? err.message || err.name : String(err);
}

function clip(text: string, max: number): string {
  const t = text.trim();
  return t.length > max ? `${t.slice(0, max - 1).trimEnd()}…` : t;
}

// ───────────────────────────── model choice ─────────────────────────────

function findByName(models: ModelInfo[], name: string): ModelInfo | undefined {
  const wanted = name.trim();
  if (!wanted) return undefined;
  const withTag = wanted.includes(':') ? wanted : `${wanted}:latest`;
  return models.find((m) => m.name === wanted) ?? models.find((m) => m.name === withTag);
}

const DEDICATED_VISION_NAME = /(?:^|[^a-z])(?:vl|vision|llava|moondream|minicpm-v|bakllava)/i;

/**
 * Vision model for automatic routing: `settings.visionModel` when it is installed and has vision; otherwise
 * `qwen3-vl:latest` if installed; otherwise the best other vision model (local before cloud, dedicated vision models
 * before general ones, smaller before larger). null when no installed model has vision.
 */
export function pickVisionModel(models: ModelInfo[], settings: GlobalSettings): ModelInfo | null {
  const list = Array.isArray(models) ? models.filter((m) => m && m.capabilities?.vision) : [];
  if (list.length === 0) return null;
  if (settings?.visionModel) {
    const configured = findByName(list, settings.visionModel);
    if (configured) return configured;
  }
  const preferred = findByName(list, DEFAULT_VISION_MODEL);
  if (preferred) return preferred;
  const ranked = [...list].sort((a, b) => {
    if (a.isCloud !== b.isCloud) return a.isCloud ? 1 : -1;
    const ad = DEDICATED_VISION_NAME.test(a.name) ? 0 : 1;
    const bd = DEDICATED_VISION_NAME.test(b.name) ? 0 : 1;
    if (ad !== bd) return ad - bd;
    const as = a.sizeBytes > 0 ? a.sizeBytes : Number.MAX_SAFE_INTEGER;
    const bs = b.sizeBytes > 0 ? b.sizeBytes : Number.MAX_SAFE_INTEGER;
    return as - bs || a.name.localeCompare(b.name);
  });
  return ranked[0] ?? null;
}

/** pickVisionModel over the installed models; null when Ollama can't list models. */
export async function resolveVisionModel(ctx: VisionContext): Promise<ModelInfo | null> {
  let models: ModelInfo[];
  try {
    models = await ctx.ollama.listModels(false);
  } catch {
    return null;
  }
  if (ctx.signal?.aborted) throw abortError();
  return pickVisionModel(models, ctx.settings);
}

// ───────────────────────────── describing ─────────────────────────────

export function buildVisionPrompt(opts: { context: string; question?: string | null }): string {
  const question = opts.question?.trim() ? clip(opts.question, MAX_QUESTION_CHARS) : null;
  return [
    opts.context.trim(),
    '',
    'Describe this image in detail for another AI model that cannot see it. Be factual and specific, and do not guess about anything that is not visible.',
    '1. Visible text: transcribe all readable text exactly (titles, labels, buttons, menus, messages, errors, code, numbers).',
    '2. Layout and components: what is shown and where (header, navigation, sidebar, forms, lists, tables, dialogs, images, charts), including colors, sizes and states that matter.',
    '3. Problems: anything that looks broken or wrong — error messages, overlapping or cut-off elements, empty or blank areas, unstyled content, misalignment, broken images, unreadable text.',
    question
      ? `4. Answer this question or request about the image directly, as far as the image shows it: ${question}`
      : '4. Summary: the most important information in the image in one or two sentences.',
  ].join('\n');
}

/** One vision-model call for one image (non-streaming aggregate, thinking off, num_ctx 8192). Returns the text. */
export async function describeImageData(
  ctx: VisionContext,
  model: ModelInfo,
  base64: string,
  opts: { question?: string | null; context: string },
): Promise<string> {
  const request: OllamaChatRequest = {
    model: model.name,
    messages: [{ role: 'user', content: buildVisionPrompt(opts), images: [base64] }],
    stream: false,
    options: { num_ctx: VISION_NUM_CTX, num_predict: VISION_NUM_PREDICT },
  };
  if (model.capabilities.thinking) request.think = false;
  if (ctx.settings.keepAlive) request.keep_alive = ctx.settings.keepAlive;

  let result;
  try {
    result = await ctx.ollama.chat(request, ctx.signal);
  } catch (err) {
    if (isAbort(err, ctx.signal)) throw abortError();
    if (err instanceof OllamaError && err.code === 'think_unsupported' && request.think !== undefined) {
      delete request.think;
      result = await ctx.ollama.chat(request, ctx.signal);
    } else {
      throw err;
    }
  }
  const extracted = extractThinkFromContent(result.content ?? '');
  let text = stripThinkTags(extracted.content).trim();
  if (!text) {
    // Some vision models put everything into the thinking stream even with think:false.
    text = stripThinkTags([result.thinking ?? '', extracted.thinking].filter(Boolean).join('\n')).trim();
  }
  if (!text) throw new Error('the vision model returned an empty description');
  return clip(text, MAX_DESCRIPTION_CHARS);
}

/**
 * Describe stored images with the vision model (status `analyzing_image`, detail "with <model>"). Throws
 * VisionUnavailableError when no vision model is installed and rethrows model errors. Callers cache the result on the
 * message that carries the images (imageDescriptions).
 */
export async function describeImages(
  ctx: VisionContext,
  images: ImageRef[],
  opts: { question?: string | null; context: string; model?: ModelInfo | null },
): Promise<ImageDescription[]> {
  if (!images.length) return [];
  const model = opts.model ?? (await resolveVisionModel(ctx));
  if (!model) throw new VisionUnavailableError();
  ctx.setStatus?.('analyzing_image', `with ${model.name}`);
  const out: ImageDescription[] = [];
  for (const ref of images) {
    if (ctx.signal?.aborted) throw abortError();
    const base64 = await loadImageBase64(ref);
    const text = await describeImageData(ctx, model, base64, opts);
    out.push({ imageId: ref.id, model: model.name, text });
  }
  return out;
}

// ───────────────────────────── context for a message ─────────────────────────────

function findToolCall(messages: ChatMessage[], toolCallId: string): { assistant: AssistantMessage; args: Record<string, unknown> } | null {
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i];
    if (m.role !== 'assistant') continue;
    const call = m.toolCalls?.find((c) => c.id === toolCallId);
    if (call) return { assistant: m, args: call.arguments ?? {} };
  }
  return null;
}

/** What the vision model is told about where an image comes from, and what to answer. */
export function imageContextFor(session: Session, msg: ImageMessage): { context: string; question: string | null } {
  if (msg.role === 'user') {
    const text = msg.content?.trim() ?? '';
    return {
      context:
        session.mode === 'code'
          ? 'This image was attached by the user to a request for a coding agent.'
          : 'This image was attached by the user to a chat message.',
      question: text ? clip(text, MAX_QUESTION_CHARS) : null,
    };
  }
  const found = findToolCall(session.messages, msg.toolCallId);
  const q = found && typeof found.args.question === 'string' && found.args.question.trim() ? found.args.question.trim() : null;
  const intent = found?.assistant.content?.trim() ? clip(found.assistant.content, 500) : null;
  const ref = msg.images?.[0] ?? null;
  const display = msg.display;
  const title = display?.kind === 'browser' ? display.title : null;
  let context: string;
  switch (ref?.source) {
    case 'browser':
      context = `This is a screenshot of the web page ${ref.origin ?? '(unknown URL)'}${title ? ` (page title "${title}")` : ''}, taken by a coding agent that is testing its web app.`;
      break;
    case 'screen':
      context = "This is a screenshot of the computer's screen, taken by a coding agent.";
      break;
    case 'file':
      context = `This is the image file ${ref.origin ?? '(unknown path)'}, opened by a coding agent.`;
      break;
    default:
      context = `This image was returned by the coding agent's ${msg.toolName} tool.`;
  }
  const note = msg.content?.trim() ? clip(msg.content.split(/\r?\n/).slice(0, 3).join(' '), MAX_TOOL_NOTE_CHARS) : '';
  if (note) context += ` The tool reported: "${note}"`;
  return { context, question: q ?? intent };
}

// ───────────────────────────── per-request preparation ─────────────────────────────

/** Per-run cache: base64 by image id and images that could not be loaded/described (not retried in the same run). */
export interface ImageRoutingState {
  data: Map<string, string>;
  failures: Map<string, string>;
}

export function createImageRoutingState(): ImageRoutingState {
  return { data: new Map(), failures: new Map() };
}

export interface PrepareImagesOptions {
  session: Session;
  /** Session model (null = unknown → assumed to have vision) */
  model: ModelInfo | null;
  /** Describe instead of attaching even if the model claims vision (Ollama refused multimodal input) */
  forceDescribe?: boolean;
  state: ImageRoutingState;
  /** Called after descriptions were cached on a message (emit message_updated + persist) */
  onMessageUpdated?(message: ImageMessage): void;
}

export interface PreparedImages {
  routing: ImageRouting;
  /** Images described by the vision model during this call */
  described: { model: string; count: number } | null;
}

async function imageBase64(img: { id: string; ref: ImageRef | null; inlineData: string | null }, state: ImageRoutingState): Promise<string> {
  if (img.inlineData) return img.inlineData;
  const cached = state.data.get(img.id);
  if (cached) return cached;
  if (!img.ref) throw new Error('the image data is missing');
  const data = await loadImageBase64(img.ref);
  state.data.set(img.id, data);
  return data;
}

const FATAL_OLLAMA_CODES = new Set(['unreachable', 'model_not_found', 'out_of_memory']);

/**
 * Decides how the images of the conversation reach the model for the next request and does the work for it:
 * - vision model → loads base64 of the images of the last 3 image-bearing messages (mode attach);
 * - no vision + autoVisionRouting + a vision model → describes those images that lack a cached description
 *   (status analyzing_image, results cached in message.imageDescriptions) (mode describe);
 * - otherwise → mode none with a note explaining why.
 */
export async function prepareImageRouting(ctx: VisionContext, opts: PrepareImagesOptions): Promise<PreparedImages> {
  const { session, state } = opts;
  const recent = recentImageMessages(session.messages);
  const nativeVision = !opts.forceDescribe && (opts.model ? opts.model.capabilities.vision : true);

  if (nativeVision) {
    const keep = new Set<string>();
    for (const msg of recent) {
      for (const img of messageImages(msg)) {
        if (img.inlineData) continue;
        keep.add(img.id);
        if (state.data.has(img.id) || state.failures.has(img.id)) continue;
        try {
          await imageBase64(img, state);
        } catch (err) {
          if (ctx.signal?.aborted) throw abortError();
          state.failures.set(img.id, `the image file could not be loaded (${errorMessage(err)})`);
        }
      }
    }
    for (const id of [...state.data.keys()]) if (!keep.has(id)) state.data.delete(id);
    return { routing: { mode: 'attach', data: state.data, errors: state.failures }, described: null };
  }

  if (!ctx.settings.autoVisionRouting) {
    return { routing: { mode: 'none', missingNote: IMAGE_ROUTING_OFF_NOTE, errors: state.failures }, described: null };
  }

  const pending: { msg: ImageMessage; images: ReturnType<typeof messageImages> }[] = [];
  for (const msg of recent) {
    const images = messageImages(msg).filter((img) => !findImageDescription(msg, img.id) && !state.failures.has(img.id));
    if (images.length) pending.push({ msg, images });
  }
  if (pending.length === 0) {
    return { routing: { mode: 'describe', errors: state.failures }, described: null };
  }

  const model = await resolveVisionModel(ctx);
  if (!model) {
    return { routing: { mode: 'none', missingNote: IMAGE_UNAVAILABLE_NOTE, errors: state.failures }, described: null };
  }

  ctx.setStatus?.('analyzing_image', `with ${model.name}`);
  let count = 0;
  let fatal: string | null = null;
  for (const { msg, images } of pending) {
    const { context, question } = imageContextFor(session, msg);
    let added = 0;
    for (const img of images) {
      if (ctx.signal?.aborted) throw abortError();
      if (fatal) {
        state.failures.set(img.id, fatal);
        continue;
      }
      try {
        const base64 = await imageBase64(img, state);
        const text = await describeImageData(ctx, model, base64, { context, question });
        if (ctx.signal?.aborted) throw abortError();
        const description: ImageDescription = { imageId: img.id, model: model.name, text };
        msg.imageDescriptions = [...(msg.imageDescriptions ?? []).filter((d) => d.imageId !== img.id), description];
        state.data.delete(img.id);
        added++;
        count++;
      } catch (err) {
        if (isAbort(err, ctx.signal)) throw abortError();
        const reason = `${model.name} could not describe it (${errorMessage(err)})`;
        state.failures.set(img.id, reason);
        if (err instanceof OllamaError && FATAL_OLLAMA_CODES.has(err.code)) fatal = reason;
      }
    }
    if (added > 0) opts.onMessageUpdated?.(msg);
  }
  return {
    routing: { mode: 'describe', errors: state.failures, missingNote: IMAGE_UNAVAILABLE_NOTE },
    described: count > 0 ? { model: model.name, count } : null,
  };
}
