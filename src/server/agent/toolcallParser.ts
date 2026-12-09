/**
 * Parsing of tool calls that models embed in plain text (SPEC.md §6.3), `<think>` tag handling (§4.1) and a
 * lenient JSON parser for the sloppy JSON local models tend to produce.
 */

export interface ParsedToolCall {
  name: string;
  arguments: Record<string, unknown>;
  /**
   * Set when the model clearly intended a tool call (explicit `<tool_call>` / `<function=…>` markup) but the
   * call could not be parsed. The agent loop answers such calls with an error result explaining the problem.
   */
  error?: string;
}

export interface ParseToolCallsResult {
  calls: ParsedToolCall[];
  /** The content with all recognized tool-call markup removed */
  cleaned: string;
}

// ───────────────────────────── lenient JSON ─────────────────────────────

export type LenientJsonResult = { ok: true; value: unknown } | { ok: false; error: string };

const VALID_ESCAPES = new Set(['"', '\\', '/', 'b', 'f', 'n', 'r', 't', 'u']);

/**
 * Repairs common JSON mistakes without changing valid JSON:
 * raw control characters inside strings, invalid backslash escapes (Windows paths, regexes),
 * trailing commas, and Python literals (True/False/None) outside strings.
 */
export function repairJson(text: string): string {
  let out = '';
  let inString = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inString) {
      if (ch === '\\') {
        const next = text[i + 1];
        if (next === undefined) {
          out += '\\\\';
        } else if (next === 'u' && !/^[0-9a-fA-F]{4}$/.test(text.slice(i + 2, i + 6))) {
          out += '\\\\';
        } else if (VALID_ESCAPES.has(next)) {
          out += ch + next;
          i++;
        } else {
          // invalid escape like \d or C:\Users → keep the backslash literally
          out += '\\\\';
        }
        continue;
      }
      if (ch === '"') {
        inString = false;
        out += ch;
        continue;
      }
      const code = ch.charCodeAt(0);
      if (code < 0x20) {
        if (ch === '\n') out += '\\n';
        else if (ch === '\r') out += '\\r';
        else if (ch === '\t') out += '\\t';
        else out += '\\u' + code.toString(16).padStart(4, '0');
        continue;
      }
      out += ch;
      continue;
    }
    if (ch === '"') {
      inString = true;
      out += ch;
      continue;
    }
    if (ch === ',') {
      let j = i + 1;
      while (j < text.length && /\s/.test(text[j])) j++;
      if (text[j] === '}' || text[j] === ']') continue; // trailing comma
      out += ch;
      continue;
    }
    if (/[A-Za-z_]/.test(ch)) {
      let j = i;
      while (j < text.length && /[A-Za-z0-9_]/.test(text[j])) j++;
      const word = text.slice(i, j);
      out += word === 'True' ? 'true' : word === 'False' ? 'false' : word === 'None' ? 'null' : word;
      i = j - 1;
      continue;
    }
    out += ch;
  }
  return out;
}

interface JsonScan {
  /** index just past the end of the balanced value, or -1 if the value never closes */
  end: number;
  /** closers still needed when the text ended inside the value */
  missing: string;
}

/** Scans a JSON object/array starting at `start` (which must be `{` or `[`), respecting strings. */
function scanBalanced(text: string, start: number): JsonScan {
  const stack: string[] = [];
  let inString = false;
  for (let i = start; i < text.length; i++) {
    const ch = text[i];
    if (inString) {
      if (ch === '\\') i++;
      else if (ch === '"') inString = false;
      continue;
    }
    if (ch === '"') inString = true;
    else if (ch === '{') stack.push('}');
    else if (ch === '[') stack.push(']');
    else if (ch === '}' || ch === ']') {
      if (stack.length === 0 || stack[stack.length - 1] !== ch) return { end: -1, missing: '' };
      stack.pop();
      if (stack.length === 0) return { end: i + 1, missing: '' };
    }
  }
  return { end: -1, missing: (inString ? '"' : '') + stack.reverse().join('') };
}

function tryParse(text: string): LenientJsonResult {
  try {
    return { ok: true, value: JSON.parse(text) };
  } catch (e) {
    return { ok: false, error: e instanceof Error ? e.message : String(e) };
  }
}

/**
 * Parses JSON leniently: plain JSON, then repaired JSON, then the first balanced object/array (ignoring trailing
 * garbage), then an unterminated object with the missing closers appended. Code fences around the JSON are ignored.
 */
export function parseJsonLenient(input: string): LenientJsonResult {
  let text = input.trim();
  const fence = /^```[\w-]*[ \t]*\r?\n([\s\S]*?)\r?\n?```$/.exec(text);
  if (fence) text = fence[1].trim();
  if (!text) return { ok: false, error: 'empty input' };

  const direct = tryParse(text);
  if (direct.ok) return direct;

  const repaired = repairJson(text);
  const second = tryParse(repaired);
  if (second.ok) return second;

  const startIdx = repaired.search(/[{[]/);
  if (startIdx >= 0) {
    const scan = scanBalanced(repaired, startIdx);
    if (scan.end > 0) {
      const sliced = tryParse(repaired.slice(startIdx, scan.end));
      if (sliced.ok) return sliced;
    } else if (scan.missing) {
      const closed = tryParse(repaired.slice(startIdx).replace(/,\s*$/, '') + scan.missing);
      if (closed.ok) return closed;
    }
  }
  return { ok: false, error: direct.error };
}

// ───────────────────────────── think tags ─────────────────────────────

const THINK_TAG_RE = /<\/?think\s*>/gi;

/** Removes literal `<think>` / `</think>` tags (qwen3-vl emits them even inside the thinking stream). */
export function stripThinkTags(text: string): string {
  return text.replace(THINK_TAG_RE, '');
}

/**
 * Moves `<think>…</think>` sections of a complete content string into thinking. An unterminated `<think>` makes the
 * rest thinking; a leading `</think>` without an opening tag makes everything before it thinking.
 */
export function extractThinkFromContent(raw: string): { thinking: string; content: string } {
  let rest = raw;
  const thinkingParts: string[] = [];
  let content = '';

  const lower = rest.toLowerCase();
  const firstClose = lower.search(/<\/think\s*>/);
  const firstOpen = lower.search(/<think\s*>/);
  if (firstClose >= 0 && (firstOpen < 0 || firstClose < firstOpen)) {
    const m = /<\/think\s*>/i.exec(rest)!;
    thinkingParts.push(rest.slice(0, m.index));
    rest = rest.slice(m.index + m[0].length);
  }

  for (;;) {
    const open = /<think\s*>/i.exec(rest);
    if (!open) {
      content += rest;
      break;
    }
    content += rest.slice(0, open.index);
    rest = rest.slice(open.index + open[0].length);
    const close = /<\/think\s*>/i.exec(rest);
    if (!close) {
      thinkingParts.push(rest);
      rest = '';
      break;
    }
    thinkingParts.push(rest.slice(0, close.index));
    rest = rest.slice(close.index + close[0].length);
  }

  return {
    thinking: stripThinkTags(thinkingParts.map((p) => p.trim()).filter(Boolean).join('\n\n')),
    content: stripThinkTags(content),
  };
}

const TAGS = ['<think>', '</think>'];

function partialTagSuffixLength(text: string): number {
  const max = Math.min(text.length, 8);
  for (let len = max; len > 0; len--) {
    const suffix = text.slice(text.length - len).toLowerCase();
    if (TAGS.some((t) => t.length > len && t.startsWith(suffix))) return len;
  }
  return 0;
}

/**
 * Streaming counterpart of extractThinkFromContent / stripThinkTags: routes `<think>` sections found in content
 * deltas to thinking and removes tags, holding back a possibly incomplete tag at the end of a delta.
 */
export class ThinkTagStreamSplitter {
  private inThink = false;
  private contentHold = '';
  private thinkingHold = '';

  pushContent(delta: string): { thinking: string; content: string } {
    let s = this.contentHold + delta;
    this.contentHold = '';
    let thinking = '';
    let content = '';
    for (;;) {
      const lower = s.toLowerCase();
      const open = lower.indexOf('<think>');
      const close = lower.indexOf('</think>');
      let idx = -1;
      let tagLen = 0;
      let opens = false;
      if (open >= 0 && (close < 0 || open < close)) {
        idx = open;
        tagLen = 7;
        opens = true;
      } else if (close >= 0) {
        idx = close;
        tagLen = 8;
      }
      if (idx < 0) break;
      const before = s.slice(0, idx);
      if (this.inThink) thinking += before;
      else content += before;
      this.inThink = opens;
      s = s.slice(idx + tagLen);
    }
    const hold = partialTagSuffixLength(s);
    const emit = s.slice(0, s.length - hold);
    this.contentHold = s.slice(s.length - hold);
    if (this.inThink) thinking += emit;
    else content += emit;
    return { thinking, content };
  }

  pushThinking(delta: string): string {
    const s = stripThinkTags(this.thinkingHold + delta);
    const hold = partialTagSuffixLength(s);
    this.thinkingHold = s.slice(s.length - hold);
    return s.slice(0, s.length - hold);
  }

  flush(): { thinking: string; content: string } {
    const thinkingTail = stripThinkTags(this.thinkingHold);
    const contentTail = this.contentHold;
    this.thinkingHold = '';
    this.contentHold = '';
    return this.inThink
      ? { thinking: thinkingTail + contentTail, content: '' }
      : { thinking: thinkingTail, content: contentTail };
  }
}

// ───────────────────────────── tool calls ─────────────────────────────

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

/** Normalizes an `arguments` value (object or JSON string) into an object, or reports why it can't. */
export function normalizeArguments(raw: unknown): { args: Record<string, unknown>; error?: string } {
  if (raw === undefined || raw === null) return { args: {} };
  if (isPlainObject(raw)) return { args: raw };
  if (typeof raw === 'string') {
    if (!raw.trim()) return { args: {} };
    const parsed = parseJsonLenient(raw);
    if (parsed.ok && isPlainObject(parsed.value)) return { args: parsed.value };
    return {
      args: {},
      error: parsed.ok
        ? 'The arguments must be a JSON object.'
        : `The arguments are not valid JSON (${parsed.error}).`,
    };
  }
  return { args: {}, error: 'The arguments must be a JSON object.' };
}

interface CallCandidate {
  name: string;
  argsRaw: unknown;
  hasArgsObject: boolean;
}

/** Extracts {name, arguments} candidates from a parsed JSON value (object, OpenAI-style, or array). */
function candidatesFromValue(value: unknown): CallCandidate[] | null {
  const items = Array.isArray(value) ? value : [value];
  if (items.length === 0) return null;
  const out: CallCandidate[] = [];
  for (const item of items) {
    if (!isPlainObject(item)) return null;
    let obj: Record<string, unknown> = item;
    if (typeof obj.name !== 'string' && isPlainObject(obj.function)) obj = obj.function;
    if (typeof obj.name !== 'string' || !obj.name.trim()) return null;
    const argsRaw = obj.arguments ?? obj.parameters ?? obj.args ?? obj.input;
    out.push({
      name: obj.name.trim(),
      argsRaw,
      hasArgsObject: isPlainObject(argsRaw) || (typeof argsRaw === 'string' && /^\s*\{/.test(argsRaw)),
    });
  }
  return out;
}

function toParsedCall(c: CallCandidate): ParsedToolCall {
  const { args, error } = normalizeArguments(c.argsRaw);
  return error ? { name: c.name, arguments: args, error } : { name: c.name, arguments: args };
}

/** Parses `<parameter=key>value</parameter>` pairs (qwen3-coder XML style). Values stay strings. */
function parseXmlParameters(body: string): Record<string, unknown> {
  const args: Record<string, unknown> = {};
  const re = /<parameter=([^>\s]+)\s*>([\s\S]*?)(?:<\/parameter>|(?=<parameter=)|$)/gi;
  let m: RegExpExecArray | null;
  while ((m = re.exec(body))) {
    let value = m[2];
    value = value.replace(/^\r?\n/, '').replace(/\r?\n$/, '');
    args[m[1].replace(/^["']|["']$/g, '')] = value;
  }
  return args;
}

/** Body of a `<function=name>` block: JSON object, XML parameters or nothing. */
function parseFunctionBody(name: string, body: string): ParsedToolCall {
  const trimmed = body.trim();
  if (!trimmed) return { name, arguments: {} };
  if (/<parameter=/i.test(trimmed)) return { name, arguments: parseXmlParameters(trimmed) };
  const parsed = parseJsonLenient(trimmed);
  if (parsed.ok) {
    if (isPlainObject(parsed.value)) {
      // Some models wrap again: {"name": ..., "arguments": {...}}
      const inner = candidatesFromValue(parsed.value);
      if (inner && inner.length === 1 && inner[0].name === name && inner[0].hasArgsObject) {
        return toParsedCall(inner[0]);
      }
      return { name, arguments: parsed.value };
    }
    return { name, arguments: {}, error: 'The arguments must be a JSON object.' };
  }
  return { name, arguments: {}, error: `The arguments are not valid JSON (${parsed.error}).` };
}

/** Parses the inside of a `<tool_call>` block. Returns null when it doesn't look like a call at all. */
function parseToolCallBody(body: string): ParsedToolCall[] | null {
  const trimmed = body.trim();
  if (!trimmed) return null;

  const fnRe = /<function=([^>\s]+)\s*>([\s\S]*?)(?:<\/function>|(?=<function=)|$)/gi;
  if (/<function=/i.test(trimmed)) {
    const calls: ParsedToolCall[] = [];
    let m: RegExpExecArray | null;
    while ((m = fnRe.exec(trimmed))) calls.push(parseFunctionBody(m[1].replace(/^["']|["']$/g, ''), m[2]));
    return calls.length ? calls : null;
  }

  if (!/[{[]/.test(trimmed)) return null;

  // Several JSON objects back to back inside one block
  const multi = splitConsecutiveJson(trimmed);
  if (multi.length > 1) {
    const calls: ParsedToolCall[] = [];
    for (const part of multi) {
      const p = parseJsonLenient(part);
      const cands = p.ok ? candidatesFromValue(p.value) : null;
      if (!cands) {
        calls.length = 0;
        break;
      }
      calls.push(...cands.map(toParsedCall));
    }
    if (calls.length) return calls;
  }

  const parsed = parseJsonLenient(trimmed);
  if (parsed.ok) {
    const cands = candidatesFromValue(parsed.value);
    if (cands) return cands.map(toParsedCall);
  }

  const nameMatch = /"name"\s*:\s*"([^"\\]+)"/.exec(trimmed);
  const reason = parsed.ok
    ? 'Expected a JSON object like {"name": "tool_name", "arguments": {...}}.'
    : `The tool call is not valid JSON (${parsed.error}).`;
  return [{ name: nameMatch ? nameMatch[1].trim() : '', arguments: {}, error: reason }];
}

function splitConsecutiveJson(text: string): string[] {
  const parts: string[] = [];
  let i = 0;
  while (i < text.length) {
    const start = text.slice(i).search(/[{[]/);
    if (start < 0) break;
    const abs = i + start;
    if (text.slice(i, abs).trim().replace(/,/g, '')) return [];
    const scan = scanBalanced(text, abs);
    if (scan.end < 0) return [];
    parts.push(text.slice(abs, scan.end));
    i = scan.end;
  }
  return parts;
}

interface Span {
  start: number;
  end: number;
}

function removeSpans(text: string, spans: Span[]): string {
  if (spans.length === 0) return text;
  const sorted = [...spans].sort((a, b) => a.start - b.start);
  let out = '';
  let pos = 0;
  for (const s of sorted) {
    if (s.start < pos) continue;
    out += text.slice(pos, s.start);
    pos = s.end;
  }
  return out + text.slice(pos);
}

const FENCE_LANGS = new Set(['tool_call', 'tool_code', 'json', '']);

/**
 * Parses tool calls embedded in text. Recognized, in order:
 *  1. `<tool_call>{"name": …, "arguments"|"parameters": {…}}</tool_call>` (also unterminated at the end, several
 *     objects in one block, `<function=name>` bodies inside)
 *  2. `<function=name>{json}</function>` (or `<parameter=k>v</parameter>` bodies)
 *  3. `[TOOL_CALLS] [{…}]` (Mistral style)
 *  4. fenced ```tool_call / ```json blocks at the very end of the message whose JSON names a known tool and has an
 *     arguments/parameters object (JSON examples in prose are left alone)
 *  5. a message that consists solely of such a JSON object/array
 */
export function parseToolCalls(content: string, knownTools: string[]): ParseToolCallsResult {
  const known = new Set(knownTools);
  const calls: ParsedToolCall[] = [];
  let text = content;

  // 1. <tool_call> blocks
  {
    const spans: Span[] = [];
    const re = /<tool_call\s*>([\s\S]*?)(?:<\/tool_call\s*>|(?=<tool_call\s*>)|$)/gi;
    let m: RegExpExecArray | null;
    while ((m = re.exec(text))) {
      if (m[0].length === 0) {
        re.lastIndex++;
        continue;
      }
      const parsed = parseToolCallBody(m[1]);
      if (parsed) {
        calls.push(...parsed);
        spans.push({ start: m.index, end: m.index + m[0].length });
      } else {
        re.lastIndex = m.index + m[0].indexOf('>') + 1;
      }
    }
    text = removeSpans(text, spans);
  }

  // 2. standalone <function=name> blocks
  {
    const spans: Span[] = [];
    const re = /<function=([^>\s]+)\s*>([\s\S]*?)(?:<\/function>|(?=<function=)|$)/gi;
    let m: RegExpExecArray | null;
    while ((m = re.exec(text))) {
      calls.push(parseFunctionBody(m[1].replace(/^["']|["']$/g, ''), m[2]));
      spans.push({ start: m.index, end: m.index + m[0].length });
    }
    text = removeSpans(text, spans);
  }

  // 3. [TOOL_CALLS] prefix
  {
    const idx = text.indexOf('[TOOL_CALLS]');
    if (idx >= 0) {
      const after = idx + '[TOOL_CALLS]'.length;
      const jsonStart = text.slice(after).search(/[{[]/);
      if (jsonStart >= 0 && !text.slice(after, after + jsonStart).trim()) {
        const abs = after + jsonStart;
        const scan = scanBalanced(text, abs);
        const end = scan.end > 0 ? scan.end : text.length;
        const parsed = parseJsonLenient(text.slice(abs, end));
        const cands = parsed.ok ? candidatesFromValue(parsed.value) : null;
        if (cands) {
          calls.push(...cands.map(toParsedCall));
          text = text.slice(0, idx) + text.slice(end);
        }
      }
    }
  }

  // 4. trailing fenced blocks
  {
    const trailing: ParsedToolCall[][] = [];
    for (;;) {
      const lines = text.split('\n');
      let last = lines.length - 1;
      while (last >= 0 && !lines[last].trim()) last--;
      if (last < 1 || lines[last].trim() !== '```') break;
      let open = last - 1;
      while (open >= 0 && !/^\s*```/.test(lines[open])) open--;
      if (open < 0) break;
      const langMatch = /^\s*```[ \t]*([\w-]*)[ \t]*\r?$/.exec(lines[open]);
      if (!langMatch || !FENCE_LANGS.has(langMatch[1].toLowerCase())) break;
      const body = lines.slice(open + 1, last).join('\n');
      const parsed = parseJsonLenient(body);
      const cands = parsed.ok ? candidatesFromValue(parsed.value) : null;
      if (!cands || !cands.every((c) => known.has(c.name) && c.hasArgsObject)) break;
      trailing.unshift(cands.map(toParsedCall));
      text = lines.slice(0, open).join('\n');
    }
    for (const group of trailing) calls.push(...group);
  }

  // 5. the whole message is a bare JSON call
  if (calls.length === 0) {
    const trimmed = text.replace(/<\|python_tag\|>/g, '').trim();
    if (/^[{[]/.test(trimmed)) {
      const scan = scanBalanced(trimmed, 0);
      if (scan.end === trimmed.length) {
        const parsed = parseJsonLenient(trimmed);
        const cands = parsed.ok ? candidatesFromValue(parsed.value) : null;
        if (cands && cands.every((c) => known.has(c.name) && c.hasArgsObject)) {
          calls.push(...cands.map(toParsedCall));
          text = '';
        }
      }
    }
  }

  if (calls.length === 0) return { calls, cleaned: content };

  const cleaned = text
    .replace(/<\/?tool_call\s*>/gi, '')
    .replace(/<\|python_tag\|>/g, '')
    .replace(/```[\w-]*[ \t]*\r?\n\s*```/g, '')
    .replace(/[ \t]+\r?\n/g, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
  return { calls, cleaned };
}
