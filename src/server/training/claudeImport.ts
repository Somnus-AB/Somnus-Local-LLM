import fs from 'node:fs';
import fsp from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import readline from 'node:readline';
import type { ChatExample, ClaudeProjectInfo } from '../../shared/protocol';
import { throwIfAborted } from './util';

/**
 * Claude Code chats as training data (SPEC-PHASE3.md §23.4 "teacher traces").
 *
 * Claude Code keeps every conversation as JSONL under `~/.claude/projects/<project>/<session>.jsonl`. Each human
 * prompt starts an *episode*: Claude's text, its tool calls, the tool results and its final answer. The importer turns
 * each episode into a ChatExample that looks exactly like a Somnus Code session as Ollama shows it to a Qwen-family
 * model with native tools: Claude Code's tools are renamed to Somnus's (Bash → run_command, Read → read_file, …),
 * calls are `<tool_call>` blocks and results `<tool_response>` blocks, and a system line names the project folder.
 * A model trained on it learns Claude's habits — look first, run the smallest command, read the error, verify,
 * report — with tools that exist here. Episodes stop before a tool Somnus has no equivalent for.
 *
 * Long episodes are windowed: every window repeats the task plus a one-line-per-step "progress so far" digest of
 * the earlier steps, then the next steps in full, so each example fits the trainer's sequence length.
 * Secrets (API keys, tokens, private keys, KEY=value lines) are redacted and images are replaced by a placeholder.
 */

export type { ClaudeProjectInfo };

export interface ClaudeImportOptions {
  /** project folder names to include; empty = all */
  projects: string[];
  /** keep Claude's thinking blocks as a `<think>` prefix of the assistant turn */
  includeThinking: boolean;
  /** only sessions modified in the last N days (null = all) */
  sinceDays: number | null;
  /** stop after this many examples */
  maxExamples: number;
  /** also import subagent threads (isSidechain) */
  includeSidechains?: boolean;
  /** character budget per example (default 7000 ≈ 1750 tokens) */
  windowChars?: number;
  /** longest tool result kept in full (default 1200) */
  maxResultChars?: number;
  /** longest thinking block kept (default 1200) */
  maxThinkingChars?: number;
  /** longest string argument of a tool call kept in full, e.g. a Write's content (default 2500) */
  maxArgChars?: number;
  /** windows produced from one long episode (default 6) */
  maxWindowsPerEpisode?: number;
}

export const CLAUDE_IMPORT_DEFAULTS = {
  windowChars: 7000,
  maxResultChars: 1200,
  maxThinkingChars: 1200,
  maxArgChars: 2500,
  maxTextChars: 5000,
  maxWindowsPerEpisode: 6,
  maxExamples: 2000,
};

export interface ClaudeImportStats {
  files: number;
  bytes: number;
  prompts: number;
  episodes: number;
  skippedInterrupted: number;
  skippedEmpty: number;
  skippedCommands: number;
  toolCalls: number;
  examples: number;
  redactions: number;
  /** episodes cut short at a Claude Code tool Somnus has no equivalent for, by tool name */
  cutAtTools: Record<string, number>;
}

export function claudeProjectsDir(): string {
  return path.join(os.homedir(), '.claude', 'projects');
}

// ───────────────────────────── redaction ─────────────────────────────

const SECRET_PATTERNS: RegExp[] = [
  /sk-ant-[A-Za-z0-9_-]{20,}/g,
  /sk-[A-Za-z0-9_-]{24,}/g,
  /\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b/g,
  /\bgithub_pat_[A-Za-z0-9_]{20,}\b/g,
  /\bAKIA[0-9A-Z]{16}\b/g,
  /\bxox[abprs]-[A-Za-z0-9-]{10,}/g,
  /\bhf_[A-Za-z0-9]{20,}\b/g,
  /\bAIza[0-9A-Za-z_-]{30,}\b/g,
  /\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b/g,
  /\b0x[a-fA-F0-9]{64}\b/g,
  /-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----/g,
  /\bBearer\s+[A-Za-z0-9._~+/=-]{20,}/g,
];
/** KEY=value / "key": "value" pairs whose key smells like a credential */
const KV_SECRET =
  /((?:api[_-]?key|secret|token|passw(?:or)?d|private[_-]?key|credential)[A-Za-z0-9_-]*\s*["']?\s*[:=]\s*["']?)([A-Za-z0-9_\-./+=]{8,})/gi;

export function redactSecrets(text: string): { text: string; count: number } {
  let count = 0;
  let out = text;
  for (const re of SECRET_PATTERNS) {
    out = out.replace(re, () => {
      count++;
      return '[redacted]';
    });
  }
  out = out.replace(KV_SECRET, (_m, head: string) => {
    count++;
    return `${head}[redacted]`;
  });
  return { text: out, count };
}

// ───────────────────────────── Claude Code tools → Somnus tools ─────────────────────────────

/** A tool call in Somnus's own tool names and argument names (src/server/tools). */
export interface MappedCall {
  name: string;
  arguments: Record<string, unknown>;
}

/** The Somnus tools the importer maps to (listed in each example's system line). */
export const SOMNUS_TRAINED_TOOLS = ['run_command', 'read_file', 'write_file', 'edit_file', 'grep', 'glob', 'todo_write'];

function compact(o: Record<string, unknown>): Record<string, unknown> {
  return Object.fromEntries(Object.entries(o).filter(([, v]) => v !== undefined));
}

/**
 * Claude Code tool call → the Somnus tool that does the same thing, or null when Somnus has no equivalent
 * (browser automation, subagents, background tasks, MCP tools…). Episodes are cut before an unmapped call so the
 * model never learns to call a tool that does not exist here.
 */
export function mapToolCall(name: string, a: Record<string, unknown>): MappedCall | null {
  const str = (v: unknown) => (typeof v === 'string' && v.length > 0 ? v : undefined);
  const num = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) ? v : undefined);
  switch (name) {
    case 'Bash':
    case 'PowerShell': {
      const command = str(a.command);
      if (!command || a.run_in_background === true) return null;
      return { name: 'run_command', arguments: compact({ command, shell: name === 'Bash' ? 'bash' : 'powershell', timeout_ms: num(a.timeout) }) };
    }
    case 'Read': {
      const path = str(a.file_path);
      return path ? { name: 'read_file', arguments: compact({ path, offset: num(a.offset), limit: num(a.limit) }) } : null;
    }
    case 'Write': {
      const path = str(a.file_path);
      return path && typeof a.content === 'string' ? { name: 'write_file', arguments: { path, content: a.content } } : null;
    }
    case 'Edit': {
      const path = str(a.file_path);
      if (!path || typeof a.old_string !== 'string' || typeof a.new_string !== 'string') return null;
      return {
        name: 'edit_file',
        arguments: compact({ path, old_string: a.old_string, new_string: a.new_string, replace_all: a.replace_all === true ? true : undefined }),
      };
    }
    case 'Grep': {
      const pattern = str(a.pattern);
      if (!pattern) return null;
      const type = str(a.type);
      const context = num(a['-C']) ?? num(a.context);
      const mode = a.output_mode;
      return {
        name: 'grep',
        arguments: compact({
          pattern,
          path: str(a.path),
          glob: str(a.glob) ?? (type ? `**/*.${type}` : undefined),
          case_insensitive: a['-i'] === true ? true : undefined,
          output_mode: mode === 'content' || mode === 'count' || mode === 'files_with_matches' ? mode : undefined,
          context: context === undefined ? undefined : Math.max(0, Math.min(5, Math.round(context))),
          max_results: num(a.head_limit),
        }),
      };
    }
    case 'Glob': {
      const pattern = str(a.pattern);
      return pattern ? { name: 'glob', arguments: compact({ pattern, path: str(a.path) }) } : null;
    }
    case 'TodoWrite': {
      if (!Array.isArray(a.todos)) return null;
      const todos = a.todos
        .filter((t): t is Record<string, unknown> => Boolean(t) && typeof t === 'object')
        .map((t) => ({
          content: typeof t.content === 'string' ? t.content : '',
          status: t.status === 'in_progress' || t.status === 'completed' ? t.status : 'pending',
        }))
        .filter((t) => t.content);
      return todos.length ? { name: 'todo_write', arguments: { todos } } : null;
    }
    default:
      return null;
  }
}

/** JSON the way Python's json.dumps writes it (", " and ": " separators), as Qwen-style chat templates render tool calls. */
export function pyJson(value: unknown): string {
  if (value === null || value === undefined) return 'null';
  if (Array.isArray(value)) return `[${value.map(pyJson).join(', ')}]`;
  if (typeof value === 'object') {
    return `{${Object.entries(value as Record<string, unknown>)
      .filter(([, v]) => v !== undefined)
      .map(([k, v]) => `${JSON.stringify(k)}: ${pyJson(v)}`)
      .join(', ')}}`;
  }
  return JSON.stringify(value);
}

/** A tool call exactly as the Qwen chat template renders native `tool_calls` (what Ollama shows the model). */
export function nativeToolCall(call: MappedCall): string {
  return `<tool_call>\n{"name": "${call.name}", "arguments": ${pyJson(call.arguments)}}\n</tool_call>`;
}

/** A tool result exactly as the Qwen chat template renders a `tool` message (inside a user turn). */
export function nativeToolResponse(content: string): string {
  return `<tool_response>\n${content}\n</tool_response>`;
}

/** The system line of every example: where the work happens and which tools exist. */
export function exampleSystem(cwd: string | null): string {
  return [
    "You are a coding agent working on the user's Windows PC.",
    cwd ? `Project folder: ${cwd}` : null,
    `Tools: ${SOMNUS_TRAINED_TOOLS.join(', ')} (run_command takes "shell": "bash" or "powershell").`,
  ]
    .filter(Boolean)
    .join('\n');
}

const RESULT_NOISE: RegExp[] = [
  /\s*\(file state is current in your context[^)]*\)/g,
  /^Shell cwd was reset to .*$/gm,
  /^\[rerun: [^\]]*\]$/gm,
];

/** Tool output without Claude Code's harness notes (system reminders, "Shell cwd was reset", file-state hints). */
export function cleanToolResult(text: string): string {
  let out = text.replace(HARNESS_TAG, '');
  for (const re of RESULT_NOISE) out = out.replace(re, '');
  return out.trim();
}

// ───────────────────────────── transcript parsing ─────────────────────────────

export interface ToolStep {
  /** Claude message id (one API message = one step) */
  msgId: string;
  thinking: string;
  text: string;
  calls: { id: string; name: string; arguments: Record<string, unknown> }[];
  /** results keyed by tool_use id */
  results: Map<string, { content: string; error: boolean }>;
}

export interface Episode {
  prompt: string;
  steps: ToolStep[];
  /** the user cut this turn off ("[Request interrupted by user]") */
  interrupted: boolean;
  /** working directory Claude Code ran in (from the transcript), null when unknown */
  cwd?: string | null;
}

interface Line {
  type?: string;
  uuid?: string;
  cwd?: string;
  isMeta?: boolean;
  isSidechain?: boolean;
  isCompactSummary?: boolean;
  /** Claude Code records API failures ("session limit", 5xx) as assistant lines */
  isApiErrorMessage?: boolean;
  error?: unknown;
  message?: { id?: string; role?: string; content?: unknown };
}

function blockText(block: unknown): string {
  if (!block || typeof block !== 'object') return '';
  const b = block as Record<string, unknown>;
  if (b.type === 'text' && typeof b.text === 'string') return b.text;
  if (b.type === 'image') return '[image]';
  return '';
}

/** Content of a tool_result block as text (nested blocks joined, images as a placeholder). */
function resultText(content: unknown): string {
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) return content.map(blockText).filter(Boolean).join('\n');
  return '';
}

function hasToolResult(content: unknown): content is Record<string, unknown>[] {
  return Array.isArray(content) && content.some((b) => b && typeof b === 'object' && (b as { type?: string }).type === 'tool_result');
}

const HARNESS_TAG =
  /<(system-reminder|local-command-caveat|local-command-stdout|task-notification|ci-monitor-event|side-sessions-event|ide_opened_file|ide_selection)>[\s\S]*?<\/\1>/g;

/** The human text of a user line: null for tool results, meta lines, harness commands and empty prompts. */
export function humanPrompt(line: Line): string | null {
  if (line.isMeta || line.isCompactSummary) return null;
  const content = line.message?.content;
  let text: string;
  if (typeof content === 'string') text = content;
  else if (Array.isArray(content)) {
    if (hasToolResult(content)) return null;
    text = content.map(blockText).filter(Boolean).join('\n');
  } else return null;
  if (/<command-name>|<command-message>|<local-command-stdout>/.test(text)) return null;
  text = text.replace(HARNESS_TAG, '').trim();
  if (!text || text === '[image]') return null;
  return text;
}

function isInterruption(text: string): boolean {
  return /^\[Request interrupted by user/.test(text.trim());
}

export function trimMiddle(text: string, max: number): string {
  if (text.length <= max) return text;
  const head = Math.floor(max * 0.6);
  const tail = max - head;
  return `${text.slice(0, head)}\n… [${text.length - max} characters cut] …\n${text.slice(-tail)}`;
}

/** Reads one transcript into episodes (human prompt → Claude's steps). */
export async function readEpisodes(
  file: string,
  opts: { includeSidechains?: boolean; signal?: AbortSignal } = {},
): Promise<{ episodes: Episode[]; prompts: number; commands: number }> {
  const episodes: Episode[] = [];
  let current: Episode | null = null;
  let step: ToolStep | null = null;
  let prompts = 0;
  let commands = 0;
  const pending = new Map<string, ToolStep>();
  const closeStep = () => {
    if (step && current && (step.text || step.calls.length || step.thinking)) current.steps.push(step);
    step = null;
  };
  const stream = fs.createReadStream(file, { encoding: 'utf8' });
  const rl = readline.createInterface({ input: stream, crlfDelay: Infinity });
  try {
    for await (const raw of rl) {
      throwIfAborted(opts.signal);
      if (!raw.trim()) continue;
      let line: Line;
      try {
        line = JSON.parse(raw) as Line;
      } catch {
        continue;
      }
      if (line.isSidechain && !opts.includeSidechains) continue;
      if (line.type === 'user') {
        const content = line.message?.content;
        if (hasToolResult(content)) {
          for (const b of content) {
            if (b.type !== 'tool_result') continue;
            const id = String(b.tool_use_id ?? '');
            const owner = pending.get(id);
            if (!owner) continue;
            owner.results.set(id, { content: resultText(b.content), error: b.is_error === true });
            pending.delete(id);
          }
          continue;
        }
        const prompt = humanPrompt(line);
        if (prompt === null) {
          if (typeof content === 'string' && /<command-name>/.test(content)) commands++;
          continue;
        }
        closeStep();
        if (isInterruption(prompt)) {
          if (current) current.interrupted = true;
          continue;
        }
        if (current) episodes.push(current);
        prompts++;
        current = { prompt, steps: [], interrupted: false, cwd: typeof line.cwd === 'string' && line.cwd ? line.cwd : null };
        pending.clear();
      } else if (line.type === 'assistant' && current) {
        if (line.isApiErrorMessage || line.error) continue;
        const content = line.message?.content;
        if (!Array.isArray(content)) continue;
        // Claude Code writes one JSONL line per content block; lines of one API message share message.id.
        const msgId = String(line.message?.id ?? line.uuid ?? '');
        if (!step || step.msgId !== msgId) {
          closeStep();
          step = { msgId, thinking: '', text: '', calls: [], results: new Map() };
        }
        for (const b of content as Record<string, unknown>[]) {
          if (b.type === 'thinking' && typeof b.thinking === 'string') step.thinking += (step.thinking ? '\n' : '') + b.thinking;
          else if (b.type === 'text' && typeof b.text === 'string') step.text += (step.text ? '\n' : '') + b.text;
          else if (b.type === 'tool_use' && typeof b.name === 'string') {
            const call = {
              id: String(b.id ?? ''),
              name: b.name,
              arguments: (b.input && typeof b.input === 'object' ? b.input : {}) as Record<string, unknown>,
            };
            step.calls.push(call);
            pending.set(call.id, step);
          }
        }
      }
    }
  } finally {
    rl.close();
    stream.destroy();
  }
  closeStep();
  if (current) episodes.push(current);
  return { episodes, prompts, commands };
}

// ───────────────────────────── episodes → examples ─────────────────────────────

const PROGRESS_CAP = 2500;
const PROMPT_CAP = 6000;

function oneLine(text: string, max: number): string {
  const t = text.replace(/\s+/g, ' ').trim();
  return t.length > max ? `${t.slice(0, max - 1)}…` : t;
}

/** A step whose calls are all mapped to Somnus tools (same order as step.calls). */
interface MappedStep {
  step: ToolStep;
  calls: MappedCall[];
}

function stepDigest({ step, calls }: MappedStep): string {
  const parts: string[] = [];
  step.calls.forEach((c, i) => {
    const r = step.results.get(c.id);
    const result = r ? (r.error ? 'error: ' : '') + oneLine(cleanToolResult(r.content), 100) : 'no result';
    parts.push(`- ${calls[i].name} ${oneLine(JSON.stringify(calls[i].arguments), 120)} → ${result}`);
  });
  if (step.text.trim()) parts.push(`- said: ${oneLine(step.text, 160)}`);
  return parts.join('\n');
}

interface RenderOpts {
  includeThinking: boolean;
  maxResultChars: number;
  maxThinkingChars: number;
  maxArgChars: number;
}

/** Tool arguments with long strings (a Write's whole file, a pasted blob) cut in the middle. */
export function capArguments(args: Record<string, unknown>, max: number): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(args)) {
    if (typeof v === 'string') out[k] = trimMiddle(v, max);
    else if (Array.isArray(v)) out[k] = v.map((x) => (typeof x === 'string' ? trimMiddle(x, max) : x));
    else if (v && typeof v === 'object') out[k] = capArguments(v as Record<string, unknown>, max);
    else out[k] = v;
  }
  return out;
}

/**
 * One step in the Qwen-native layout Ollama uses at run time: `<think>…</think>\n\n` + text + `<tool_call>` blocks for
 * the assistant, and `<tool_response>` blocks (one per call) for the following user turn.
 */
function renderStep({ step, calls }: MappedStep, o: RenderOpts): { assistant: string; body: string; results: string | null } {
  const think = o.includeThinking && step.thinking.trim() ? `<think>\n${trimMiddle(step.thinking.trim(), o.maxThinkingChars)}\n</think>\n\n` : '';
  const text = step.text.trim() ? trimMiddle(step.text.trim(), CLAUDE_IMPORT_DEFAULTS.maxTextChars) : '';
  const callText = calls.map((c) => nativeToolCall({ name: c.name, arguments: capArguments(c.arguments, o.maxArgChars) })).join('\n');
  const body = text && callText ? `${text}\n${callText}` : text || callText;
  const results: string[] = [];
  for (const c of step.calls) {
    const r = step.results.get(c.id);
    if (!r) continue;
    const out = trimMiddle(cleanToolResult(r.content) || '(no output)', o.maxResultChars);
    results.push(nativeToolResponse(r.error ? `Error: ${out}` : out));
  }
  return { assistant: think + body, body, results: results.length ? results.join('\n') : null };
}

export interface EpisodeExamples {
  examples: ChatExample[];
  redactions: number;
  toolCalls: number;
  /** Claude Code tool the episode was cut at because Somnus has no equivalent */
  cutAtTool: string | null;
}

/**
 * Turns one episode into examples. The episode ends before a step whose calls never got a result (the run was cut
 * off) or that uses a tool Somnus does not have. Every example starts with a system line (project folder + tools)
 * and ends on an assistant message that has text; a long episode becomes several windows.
 */
export function episodeToExamples(episode: Episode, opts: ClaudeImportOptions): EpisodeExamples {
  const o = {
    includeThinking: opts.includeThinking,
    windowChars: opts.windowChars ?? CLAUDE_IMPORT_DEFAULTS.windowChars,
    maxResultChars: opts.maxResultChars ?? CLAUDE_IMPORT_DEFAULTS.maxResultChars,
    maxThinkingChars: opts.maxThinkingChars ?? CLAUDE_IMPORT_DEFAULTS.maxThinkingChars,
    maxArgChars: opts.maxArgChars ?? CLAUDE_IMPORT_DEFAULTS.maxArgChars,
    maxWindowsPerEpisode: opts.maxWindowsPerEpisode ?? CLAUDE_IMPORT_DEFAULTS.maxWindowsPerEpisode,
  };
  let redactions = 0;
  const scrub = (text: string) => {
    const r = redactSecrets(text);
    redactions += r.count;
    return r.text;
  };
  const steps: MappedStep[] = [];
  let cutAtTool: string | null = null;
  for (const s of episode.steps) {
    if (s.calls.some((c) => !s.results.has(c.id))) break;
    const calls = s.calls.map((c) => mapToolCall(c.name, c.arguments));
    const unmapped = s.calls.find((_c, i) => calls[i] === null);
    if (unmapped) {
      cutAtTool = unmapped.name;
      break;
    }
    steps.push({ step: s, calls: calls as MappedCall[] });
  }
  while (steps.length && !steps[steps.length - 1].step.text.trim()) steps.pop();
  if (steps.length === 0) return { examples: [], redactions, toolCalls: 0, cutAtTool };
  const toolCalls = steps.reduce((n, s) => n + s.calls.length, 0);
  const prompt = scrub(trimMiddle(episode.prompt.trim(), PROMPT_CAP));
  const system = exampleSystem(episode.cwd ?? null);
  const rendered = steps.map((s) => {
    const r = renderStep(s, o);
    return {
      assistant: scrub(r.assistant),
      /** without the thinking block (a step merged into the previous assistant message keeps only one think block) */
      body: scrub(r.body),
      results: r.results === null ? null : scrub(r.results),
      digest: scrub(stepDigest(s)),
      hasText: Boolean(s.step.text.trim()),
    };
  });

  const examples: ChatExample[] = [];
  let i = 0;
  while (i < rendered.length && examples.length < o.maxWindowsPerEpisode) {
    let head = prompt;
    if (i > 0) {
      let digest = rendered
        .slice(0, i)
        .map((r) => r.digest)
        .filter(Boolean)
        .join('\n');
      if (digest.length > PROGRESS_CAP) digest = `…\n${digest.slice(-PROGRESS_CAP)}`;
      head = `${prompt}\n\n[Progress so far — the steps already taken]\n${digest}\n\nContinue from here.`;
    }
    // how many steps fit this window (always at least one)
    let chars = system.length + head.length;
    let j = i;
    for (; j < rendered.length; j++) {
      const size = rendered[j].assistant.length + (rendered[j].results?.length ?? 0);
      if (j > i && chars + size > o.windowChars) break;
      chars += size;
    }
    // the window ends on the last step with text in [i, j)
    let k = j - 1;
    while (k >= i && !rendered[k].hasText) k--;
    if (k < i) {
      i = j; // only tool-call steps fitted: they stay in the next window's digest
      continue;
    }
    const messages: ChatExample['messages'] = [
      { role: 'system', content: system },
      { role: 'user', content: head },
    ];
    for (let s = i; s <= k; s++) {
      const last = messages[messages.length - 1];
      // consecutive assistant steps without tool calls (Claude kept talking) become one assistant message
      if (last.role === 'assistant') last.content = `${last.content}\n\n${rendered[s].body}`;
      else messages.push({ role: 'assistant', content: rendered[s].assistant });
      if (s < k && rendered[s].results !== null) messages.push({ role: 'user', content: rendered[s].results! });
    }
    examples.push({ messages });
    i = k + 1;
  }
  return { examples, redactions, toolCalls, cutAtTool };
}

// ───────────────────────────── projects & files ─────────────────────────────

async function firstCwd(file: string): Promise<string | null> {
  const stream = fs.createReadStream(file, { encoding: 'utf8', end: 4 * 1024 * 1024 });
  const rl = readline.createInterface({ input: stream, crlfDelay: Infinity });
  try {
    for await (const raw of rl) {
      const m = /"cwd":"((?:[^"\\]|\\.)*)"/.exec(raw);
      if (m) return JSON.parse(`"${m[1]}"`) as string;
    }
  } catch {
    /* unreadable */
  } finally {
    rl.close();
    stream.destroy();
  }
  return null;
}

export async function listTranscripts(dir: string): Promise<{ path: string; size: number; mtimeMs: number }[]> {
  let names: string[];
  try {
    names = await fsp.readdir(dir);
  } catch {
    return [];
  }
  const out: { path: string; size: number; mtimeMs: number }[] = [];
  for (const n of names) {
    if (!n.endsWith('.jsonl')) continue;
    const p = path.join(dir, n);
    try {
      const st = await fsp.stat(p);
      if (st.isFile() && st.size > 0) out.push({ path: p, size: st.size, mtimeMs: st.mtimeMs });
    } catch {
      /* skip */
    }
  }
  return out.sort((a, b) => a.mtimeMs - b.mtimeMs);
}

export async function scanClaudeProjects(root = claudeProjectsDir()): Promise<ClaudeProjectInfo[]> {
  let dirs: fs.Dirent[];
  try {
    dirs = await fsp.readdir(root, { withFileTypes: true });
  } catch {
    return [];
  }
  const out: ClaudeProjectInfo[] = [];
  for (const d of dirs) {
    if (!d.isDirectory()) continue;
    const files = await listTranscripts(path.join(root, d.name));
    if (files.length === 0) continue;
    const bytes = files.reduce((n, f) => n + f.size, 0);
    const newest = files[files.length - 1];
    let cwd: string | null = null;
    // newest first; a transcript that starts with a long compaction summary may not name its cwd early
    for (const f of files.slice(-3).reverse()) {
      cwd = await firstCwd(f.path);
      if (cwd) break;
    }
    out.push({ id: d.name, cwd, sessions: files.length, bytes, lastModified: newest.mtimeMs });
  }
  return out.sort((a, b) => b.lastModified - a.lastModified);
}

export type ImportProgress = (fraction: number, detail: string) => void;

/** Streams examples from the selected projects; `emit` receives them per transcript. */
export async function importClaudeChats(
  opts: ClaudeImportOptions,
  emit: (examples: ChatExample[]) => Promise<unknown>,
  extra: { root?: string; signal?: AbortSignal; progress?: ImportProgress } = {},
): Promise<ClaudeImportStats> {
  const root = extra.root ?? claudeProjectsDir();
  const stats: ClaudeImportStats = {
    files: 0,
    bytes: 0,
    prompts: 0,
    episodes: 0,
    skippedInterrupted: 0,
    skippedEmpty: 0,
    skippedCommands: 0,
    toolCalls: 0,
    examples: 0,
    redactions: 0,
    cutAtTools: {},
  };
  const projects = (await scanClaudeProjects(root)).filter((p) => opts.projects.length === 0 || opts.projects.includes(p.id));
  const since = opts.sinceDays ? Date.now() - opts.sinceDays * 86_400_000 : 0;
  const files: { path: string; size: number; project: string }[] = [];
  for (const p of projects) {
    for (const f of await listTranscripts(path.join(root, p.id))) if (f.mtimeMs >= since) files.push({ path: f.path, size: f.size, project: p.id });
  }
  const totalBytes = files.reduce((n, f) => n + f.size, 0) || 1;
  let doneBytes = 0;
  const maxExamples = Math.max(1, opts.maxExamples || CLAUDE_IMPORT_DEFAULTS.maxExamples);
  for (const f of files) {
    throwIfAborted(extra.signal);
    if (stats.examples >= maxExamples) break;
    extra.progress?.(doneBytes / totalBytes, `Reading ${f.project} (${stats.examples} examples so far)`);
    const { episodes, prompts, commands } = await readEpisodes(f.path, { includeSidechains: opts.includeSidechains, signal: extra.signal });
    stats.files++;
    stats.bytes += f.size;
    stats.prompts += prompts;
    stats.skippedCommands += commands;
    const batch: ChatExample[] = [];
    for (const ep of episodes) {
      if (ep.interrupted) {
        stats.skippedInterrupted++;
        continue;
      }
      const r = episodeToExamples(ep, opts);
      if (r.cutAtTool) stats.cutAtTools[r.cutAtTool] = (stats.cutAtTools[r.cutAtTool] ?? 0) + 1;
      if (r.examples.length === 0) {
        stats.skippedEmpty++;
        continue;
      }
      stats.episodes++;
      stats.toolCalls += r.toolCalls;
      stats.redactions += r.redactions;
      for (const ex of r.examples) {
        if (stats.examples >= maxExamples) break;
        batch.push(ex);
        stats.examples++;
      }
    }
    if (batch.length) await emit(batch);
    doneBytes += f.size;
  }
  extra.progress?.(1, `Read ${stats.files} transcripts · ${stats.examples} examples`);
  return stats;
}
