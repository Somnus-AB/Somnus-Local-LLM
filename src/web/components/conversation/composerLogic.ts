/**
 * Pure helpers for the composer, pickers and prompts (no React / DOM dependencies so they can be unit-tested).
 */
import type { ChatMessage, Effort, Mode, ModelInfo, PermissionMode, Session } from '../../../shared/protocol';

// ───────────────────────────── images ─────────────────────────────

export const MAX_IMAGES = 5;
export const MAX_IMAGE_BYTES = 10 * 1024 * 1024;
/** Formats every vision model in Ollama decodes reliably; other image types are re-encoded to PNG first. */
export const DIRECT_IMAGE_TYPES = ['image/png', 'image/jpeg', 'image/webp'];

export interface FileLike {
  name: string;
  size: number;
  type: string;
}

// ───────────────────────────── text files ─────────────────────────────

/** Matches the server's limits (runs.ts MAX_FILES / MAX_FILE_CHARS). */
export const MAX_TEXT_FILES = 10;
export const MAX_TEXT_FILE_BYTES = 1024 * 1024;
export const MAX_TEXT_FILE_CHARS = 200_000;

/** Text and code files the composer attaches as text (the same kinds the Library and datasets read). */
export const TEXT_FILE_EXTENSIONS = [
  'txt', 'md', 'mdx', 'markdown', 'rst', 'adoc', 'org', 'tex', 'log', 'csv', 'tsv', 'json', 'jsonl', 'yaml', 'yml', 'toml', 'ini', 'cfg', 'conf',
  'xml', 'html', 'htm', 'css', 'scss', 'sql', 'sh', 'bash', 'ps1', 'bat', 'py', 'ipynb', 'ts', 'tsx', 'js', 'jsx', 'mjs', 'cjs', 'java', 'kt',
  'go', 'rs', 'c', 'h', 'cc', 'cpp', 'hpp', 'cs', 'rb', 'php', 'swift', 'scala', 'lua', 'r', 'jl', 'dart', 'vue', 'svelte', 'gd', 'shader',
];
export const TEXT_FILE_ACCEPT = TEXT_FILE_EXTENSIONS.map((e) => `.${e}`).join(',');

export function isTextFile(file: Pick<FileLike, 'name' | 'type'>): boolean {
  const ext = /\.([^./\\]+)$/.exec(file.name)?.[1]?.toLowerCase();
  if (ext && TEXT_FILE_EXTENSIONS.includes(ext)) return true;
  const type = file.type.toLowerCase();
  return type.startsWith('text/') || type === 'application/json' || type === 'application/xml';
}

/** A NUL character in the first few KB means a binary file (PDF, Word, images renamed .txt…). */
export function looksBinaryText(text: string): boolean {
  return text.slice(0, 8192).includes('\u0000');
}

/** Splits a data URL into its mime type and raw base64 payload (the ImageAttachment format has no prefix). */
export function stripDataUrl(dataUrl: string): { mimeType: string | null; base64: string } {
  const m = /^data:([^;,]*)?((?:;[^;,]*)*?);base64,/i.exec(dataUrl);
  if (!m) return { mimeType: null, base64: dataUrl.trim() };
  return { mimeType: m[1] ? m[1].toLowerCase() : null, base64: dataUrl.slice(m[0].length).trim() };
}

/**
 * Decides which of the offered files can be attached given how many images are already attached.
 * Returns the accepted files and human-readable reasons for the rejected ones.
 */
export function checkImageAddition<F extends FileLike>(
  existingCount: number,
  files: F[],
): { accepted: F[]; errors: string[] } {
  const accepted: F[] = [];
  const errors: string[] = [];
  let skippedForLimit = 0;
  for (const f of files) {
    if (!f.type.toLowerCase().startsWith('image/')) {
      errors.push(`"${f.name}" isn't an image.`);
      continue;
    }
    if (f.size > MAX_IMAGE_BYTES) {
      errors.push(`"${f.name}" is larger than 10 MB.`);
      continue;
    }
    if (existingCount + accepted.length >= MAX_IMAGES) {
      skippedForLimit++;
      continue;
    }
    accepted.push(f);
  }
  if (skippedForLimit > 0) {
    errors.push(
      `You can attach up to ${MAX_IMAGES} images per message (${skippedForLimit} not added).`,
    );
  }
  return { accepted, errors };
}

// ───────────────────────────── slash commands ─────────────────────────────

export type SlashCommandName = 'clear' | 'compact' | 'model' | 'effort' | 'mode' | 'init' | 'settings' | 'help';

export interface SlashCommandDef {
  name: SlashCommandName;
  description: string;
  codeOnly: boolean;
  argHint?: string;
}

export const SLASH_COMMANDS: SlashCommandDef[] = [
  { name: 'clear', description: 'Clear the conversation history', codeOnly: false },
  { name: 'compact', description: 'Summarize older messages to free up context', codeOnly: false },
  { name: 'model', description: 'Switch the model', codeOnly: false, argHint: '[name]' },
  {
    name: 'effort',
    description: 'Thinking effort, context window and temperature',
    codeOnly: false,
    argHint: '[off|low|medium|high]',
  },
  {
    name: 'mode',
    description: 'Change the permission mode',
    codeOnly: true,
    argHint: '[default|acceptEdits|plan|bypass]',
  },
  { name: 'init', description: 'Analyze the project and create or update AGENTS.md', codeOnly: true },
  { name: 'settings', description: 'Open settings', codeOnly: false },
  { name: 'help', description: 'Show commands and keyboard shortcuts', codeOnly: false },
];

export const INIT_PROMPT = [
  'Analyze this codebase and create an AGENTS.md file in the project root (or update it if one already exists) so that future coding agents can work in this repository effectively.',
  '',
  'AGENTS.md should contain:',
  '1. Build, run, lint and test commands — including how to run a single test.',
  '2. A short overview of the project structure and architecture: the important directories, entry points and how the pieces fit together.',
  '3. Code style and conventions: language and framework versions, formatting, naming, imports, error handling and testing patterns.',
  '',
  'Explore before writing: read the package manifests, README, config files and any existing agent instructions (AGENTS.md, CLAUDE.md, LOCALCLAUDE.md, .cursorrules, .github/copilot-instructions.md). Only document commands you have confirmed exist. Keep it concise (roughly 20–50 lines). If AGENTS.md already exists, improve it rather than discarding useful content.',
].join('\n');

export function availableSlashCommands(mode: Mode): SlashCommandDef[] {
  return SLASH_COMMANDS.filter((c) => mode === 'code' || !c.codeOnly);
}

/** When the whole draft is a partial command (`/`, `/com`), returns the typed name (lower-cased); else null. */
export function getSlashQuery(text: string): string | null {
  const m = /^\/([A-Za-z-]*)$/.exec(text);
  return m ? m[1].toLowerCase() : null;
}

export function filterSlashCommands(query: string, mode: Mode): SlashCommandDef[] {
  const q = query.trim().toLowerCase();
  const list = availableSlashCommands(mode);
  if (!q) return list;
  const prefix = list.filter((c) => c.name.startsWith(q));
  const contains = list.filter((c) => !c.name.startsWith(q) && c.name.includes(q));
  // Description matches only at word starts ("agents" → /init), so short queries like "he" don't match "the".
  const wordStart = new RegExp(`(^|[^a-z0-9])${q.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}`);
  const described =
    q.length >= 2
      ? list.filter((c) => !c.name.includes(q) && wordStart.test(c.description.toLowerCase()))
      : [];
  return [...prefix, ...contains, ...described];
}

/** Parses `/name args…` when `name` is a known command for this mode. Unknown commands return null (sent as text). */
export function parseSlashCommand(text: string, mode: Mode): { name: SlashCommandName; args: string } | null {
  const m = /^\/([A-Za-z-]+)(?:\s+([\s\S]*))?$/.exec(text.trim());
  if (!m) return null;
  const name = m[1].toLowerCase();
  const def = availableSlashCommands(mode).find((c) => c.name === name);
  if (!def) return null;
  return { name: def.name, args: (m[2] ?? '').trim() };
}

// ───────────────────────────── @mentions ─────────────────────────────

export interface MentionMatch {
  /** index of the '@' */
  start: number;
  /** end of the token (exclusive) — the token may continue after the caret */
  end: number;
  query: string;
}

/** Finds an `@query` token that the caret is currently in (the '@' must start the text or follow whitespace). */
export function getMentionAtCaret(text: string, caret: number): MentionMatch | null {
  const c = Math.max(0, Math.min(caret, text.length));
  const before = text.slice(0, c);
  const m = /(^|\s)@([^\s@"]*)$/.exec(before);
  if (!m) return null;
  const start = c - m[2].length - 1;
  let end = c;
  while (end < text.length && !/\s/.test(text[end])) end++;
  return { start, end, query: text.slice(start + 1, end).replace(/["@].*$/, '') };
}

/** `@path`, or `@"path with spaces"` */
export function formatMention(path: string): string {
  return /\s/.test(path) ? `@"${path}"` : `@${path}`;
}

/**
 * Replaces the mention token with the chosen path. Directories without spaces are inserted as `@dir/`
 * with no trailing space so the user can keep drilling down; everything else gets a trailing space.
 */
export function applyMention(
  text: string,
  match: MentionMatch,
  path: string,
  isDirectory: boolean,
): { text: string; caret: number; keepOpen: boolean } {
  const clean = path.replace(/\\/g, '/');
  const hasSpace = /\s/.test(clean);
  const after = text.slice(match.end);
  if (isDirectory && !hasSpace) {
    const token = '@' + (clean.endsWith('/') ? clean : clean + '/');
    return { text: text.slice(0, match.start) + token + after, caret: match.start + token.length, keepOpen: true };
  }
  const token = formatMention(clean);
  if (/^\s/.test(after)) {
    return {
      text: text.slice(0, match.start) + token + after,
      caret: match.start + token.length + 1,
      keepOpen: false,
    };
  }
  return {
    text: text.slice(0, match.start) + token + ' ' + after,
    caret: match.start + token.length + 1,
    keepOpen: false,
  };
}

// ───────────────────────────── permission modes ─────────────────────────────

export const PERMISSION_MODE_ORDER: PermissionMode[] = ['default', 'acceptEdits', 'plan', 'bypass'];

/**
 * Shift+Tab cycle: default → acceptEdits → plan → default. Bypass is deliberately excluded from the cycle
 * (it has to be picked explicitly) so a stray keypress never disables every safety prompt; from bypass the
 * cycle returns to default.
 */
export function nextPermissionMode(mode: PermissionMode): PermissionMode {
  switch (mode) {
    case 'default':
      return 'acceptEdits';
    case 'acceptEdits':
      return 'plan';
    case 'plan':
    case 'bypass':
    default:
      return 'default';
  }
}

export function parsePermissionModeArg(arg: string): PermissionMode | null {
  const a = arg.trim().toLowerCase().replace(/[\s_-]+/g, '');
  if (!a) return null;
  if (a === 'default' || a === 'ask' || a === 'askbeforeedits' || a === 'normal') return 'default';
  if (a === 'acceptedits' || a === 'accept' || a === 'edits' || a === 'autoedit' || a === 'autoedits') {
    return 'acceptEdits';
  }
  if (a === 'plan' || a === 'planmode' || a === 'readonly') return 'plan';
  if (a === 'bypass' || a === 'bypasspermissions' || a === 'yolo') return 'bypass';
  return null;
}

// ───────────────────────────── effort / context / temperature ─────────────────────────────

export const EFFORT_OPTIONS: { value: Effort; label: string; description: string }[] = [
  { value: 'off', label: 'Off', description: 'Fastest' },
  { value: 'low', label: 'Low', description: 'Quick reasoning' },
  { value: 'medium', label: 'Medium', description: 'Balanced' },
  { value: 'high', label: 'High', description: 'Deepest reasoning — slower' },
];

export function effortLabel(effort: Effort): string {
  return EFFORT_OPTIONS.find((o) => o.value === effort)?.label ?? effort;
}

export function parseEffortArg(arg: string): Effort | null {
  const a = arg.trim().toLowerCase();
  if (a === 'off' || a === 'none' || a === 'false' || a === 'no') return 'off';
  if (a === 'low' || a === 'min') return 'low';
  if (a === 'medium' || a === 'med' || a === 'mid' || a === 'balanced') return 'medium';
  if (a === 'high' || a === 'max') return 'high';
  return null;
}

export const CONTEXT_WINDOW_OPTIONS = [4096, 8192, 16384, 32768, 65536, 131072, 262144];

/** 32768 → "32k", 262144 → "256k", 40960 → "40k", 1000 → "1k", 5000 → "4.9k" */
export function formatContextSize(n: number): string {
  if (!Number.isFinite(n) || n <= 0) return '0';
  if (n < 1024) return String(Math.round(n));
  const k = n / 1024;
  if (Number.isInteger(k)) return `${k}k`;
  const rounded = Math.round(k * 10) / 10;
  return `${Number.isInteger(rounded) ? rounded.toFixed(0) : rounded.toFixed(1)}k`;
}

export interface ContextWindowChoice {
  value: number;
  label: string;
  disabled: boolean;
}

/**
 * Standard context sizes (4k…256k). Sizes above the model's maximum are disabled; when the model maximum isn't a
 * standard size it is offered as "Max"; a custom current value is kept visible so the selection is never hidden.
 */
export function contextWindowChoices(modelMax: number | null, current: number): ContextWindowChoice[] {
  const choices: ContextWindowChoice[] = CONTEXT_WINDOW_OPTIONS.map((value) => ({
    value,
    label: formatContextSize(value),
    disabled: modelMax != null && value > modelMax,
  }));
  if (
    modelMax != null &&
    modelMax > CONTEXT_WINDOW_OPTIONS[0] &&
    modelMax < CONTEXT_WINDOW_OPTIONS[CONTEXT_WINDOW_OPTIONS.length - 1] &&
    !CONTEXT_WINDOW_OPTIONS.includes(modelMax)
  ) {
    choices.push({ value: modelMax, label: `Max ${formatContextSize(modelMax)}`, disabled: false });
  }
  if (current > 0 && !choices.some((c) => c.value === current)) {
    choices.push({
      value: current,
      label: formatContextSize(current),
      disabled: modelMax != null && current > modelMax,
    });
  }
  return choices.sort((a, b) => a.value - b.value);
}

export const TEMPERATURE_OPTIONS: { value: number | null; label: string }[] = [
  { value: null, label: 'Default' },
  { value: 0.2, label: '0.2' },
  { value: 0.7, label: '0.7' },
  { value: 1, label: '1.0' },
];

// ───────────────────────────── models ─────────────────────────────

/** "qwen3:latest" → "qwen3"; "@anthropic/claude-sonnet-5-5" → "claude-sonnet-5-5" (the provider shows as a badge). */
export function shortModelName(name: string): string {
  if (name.startsWith('@') && name.includes('/')) return name.slice(name.indexOf('/') + 1);
  return name.replace(/:latest$/i, '');
}

/** Hides embedding-only models (no completion/tools/thinking/vision capability). */
export function isSelectableModel(m: ModelInfo): boolean {
  const c = m.capabilities;
  return c.completion || c.tools || c.thinking || c.vision;
}

export function filterModels(models: ModelInfo[], query: string): ModelInfo[] {
  const q = query.trim().toLowerCase();
  const selectable = models.filter(isSelectableModel);
  if (!q) return selectable;
  return selectable.filter(
    (m) =>
      m.name.toLowerCase().includes(q) ||
      m.family.toLowerCase().includes(q) ||
      m.parameterSize.toLowerCase().includes(q),
  );
}

/** Best match for `/model <query>`: exact name › exact short name › prefix › substring. */
export function findModelByQuery(models: ModelInfo[], query: string): ModelInfo | undefined {
  const q = query.trim().toLowerCase();
  if (!q) return undefined;
  const list = models.filter(isSelectableModel);
  return (
    list.find((m) => m.name.toLowerCase() === q) ??
    list.find((m) => shortModelName(m.name).toLowerCase() === q) ??
    list.find((m) => m.name.toLowerCase().startsWith(q)) ??
    list.find((m) => m.name.toLowerCase().includes(q))
  );
}

/** Code mode groups tool-capable models first; chat mode uses one group. */
export function groupModels(
  models: ModelInfo[],
  mode: Mode,
): { key: string; label: string | null; models: ModelInfo[] }[] {
  if (mode === 'chat') return models.length ? [{ key: 'all', label: null, models }] : [];
  const tools = models.filter((m) => m.capabilities.tools);
  const noTools = models.filter((m) => !m.capabilities.tools);
  const groups: { key: string; label: string | null; models: ModelInfo[] }[] = [];
  if (tools.length) groups.push({ key: 'tools', label: 'Native tool calling', models: tools });
  if (noTools.length) {
    groups.push({
      key: 'no-tools',
      label: 'No native tool support (text tool calling, less reliable)',
      models: noTools,
    });
  }
  return groups;
}

// ───────────────────────────── context usage ─────────────────────────────

function messageChars(m: ChatMessage): number {
  switch (m.role) {
    case 'user':
      return m.content.length;
    case 'assistant':
      return (
        m.content.length +
        m.thinking.length +
        m.toolCalls.reduce((n, c) => n + c.name.length + JSON.stringify(c.arguments ?? {}).length, 0)
      );
    case 'tool':
      return m.content.length;
    case 'summary':
      return m.content.length;
    case 'notice':
    default:
      return 0;
  }
}

export interface ContextUsage {
  used: number;
  window: number;
  /** 0..1+ (can exceed 1) */
  ratio: number;
  /** true when derived from message text instead of Ollama's prompt_eval_count */
  estimated: boolean;
}

export function computeContextUsage(session: Session | null, contextWindow: number): ContextUsage {
  const window = contextWindow > 0 ? contextWindow : 0;
  if (!session) return { used: 0, window, ratio: 0, estimated: false };
  if (session.lastUsage) {
    const used = session.lastUsage.promptTokens + session.lastUsage.completionTokens;
    return { used, window, ratio: window ? used / window : 0, estimated: false };
  }
  const chars = session.messages.reduce((n, m) => n + messageChars(m), 0);
  const used = Math.ceil(chars / 3.5);
  return { used, window, ratio: window ? used / window : 0, estimated: true };
}

// ───────────────────────────── text ─────────────────────────────

/** Splits "Always allow `npm test` commands" into plain / code segments. */
export function splitInlineCode(text: string): { code: boolean; text: string }[] {
  const out: { code: boolean; text: string }[] = [];
  const re = /`([^`]+)`/g;
  let last = 0;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push({ code: false, text: text.slice(last, m.index) });
    out.push({ code: true, text: m[1] });
    last = m.index + m[0].length;
  }
  if (last < text.length) out.push({ code: false, text: text.slice(last) });
  return out;
}

/** Stable key for per-session composer drafts. */
export function draftKeyFor(sessionId: string | null, mode: Mode): string {
  return sessionId ? `session:${sessionId}` : `new:${mode}`;
}
