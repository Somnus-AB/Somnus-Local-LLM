import fs from 'node:fs';
import path from 'node:path';
import type { SignalSummaryEntry } from '../../../shared/reinforce';
import { normalizeSignalSummary, parseSignalWeight } from '../../../shared/reinforceSignals';

/**
 * Where a policy version's signal summary comes from (SPEC-PHASE3.md §12.2): a fenced ```signals block the builder
 * writes into NOTES.md and its final message (JSON array of {name, role, weight?} or `- name — role (weight)` lines),
 * or — as a best-effort fallback — the SIGNAL_WEIGHTS / THRESHOLDS dicts in the policy code. Never throws.
 */

const MAX_SOURCE_BYTES = 512 * 1024;
const MAX_SOURCE_FILES = 20;
const FENCE_INFO = /^(?:signals?|signal[-_ ]summary|signals?[-_ ]?json|json[-_ ]?signals?)$/i;
const ROLE_SEPARATOR = /\s*(?:—|–|\s-\s|\s\|\s|::?)\s*/;

// ───────────────────────────── fenced block ─────────────────────────────

/** Bodies of ```signals fenced blocks (any fence length, optional attributes after the language), in order. */
function fencedSignalBlocks(text: string): string[] {
  const out: string[] = [];
  const re = /(^|\r?\n)[ \t]*(`{3,}|~{3,})[ \t]*([^\r\n]*)\r?\n([\s\S]*?)\r?\n[ \t]*\2[ \t]*(?=\r?\n|$)/g;
  for (let m = re.exec(text); m; m = re.exec(text)) {
    const info = m[3].trim().split(/[\s{]/)[0] ?? '';
    if (FENCE_INFO.test(info)) out.push(m[4]);
  }
  return out;
}

/** Lines under a "Signals" heading (fallback when the builder forgot the fence). */
function headingSignalBlocks(text: string): string[] {
  const lines = text.split(/\r?\n/);
  const out: string[] = [];
  for (let i = 0; i < lines.length; i++) {
    if (!/^#{1,6}\s*(?:what\s+)?signals?\b/i.test(lines[i].trim())) continue;
    const body: string[] = [];
    for (let j = i + 1; j < lines.length; j++) {
      const t = lines[j].trim();
      if (/^#{1,6}\s/.test(t)) break;
      if (/^(`{3,}|~{3,})/.test(t)) continue;
      body.push(lines[j]);
    }
    if (body.some((l) => l.trim())) out.push(body.join('\n'));
  }
  return out;
}

function parseJsonLenient(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    /* try a relaxed variant */
  }
  const relaxed = text
    .replace(/\/\/[^\n]*/g, '')
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .replace(/,\s*([\]}])/g, '$1')
    .replace(/'([^'\\\n]*)'/g, '"$1"')
    .replace(/([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:/g, '$1"$2":');
  try {
    return JSON.parse(relaxed);
  } catch {
    return undefined;
  }
}

/** `- name — role (weight 0.6)` / `name: role (0.6)` / `name (0.6)` / `1. name — role`. */
function parseSignalLine(line: string, bulletsOnly = false): SignalSummaryEntry | null {
  let t = line.trim();
  if (!t || /^#{1,6}\s/.test(t) || /^(`{3,}|~{3,})/.test(t)) return null;
  const bullet = /^(?:[-*•+]|\d{1,3}[.)])\s+/.exec(t);
  if (bulletsOnly && !bullet) return null;
  if (bullet) t = t.slice(bullet[0].length);
  if (!t || /^[-=_*]{3,}$/.test(t)) return null;
  let weight: number | null = null;
  const tail =
    /\s*[([]\s*(?:weight|importance|w)?\s*[:=]?\s*(-?\d+(?:\.\d+)?(?:e[-+]?\d+)?%?)\s*[)\]]\s*[.;]?\s*$/i.exec(t) ??
    /\s*[,;]?\s*(?:weight|importance|w)\s*[:=]\s*(-?\d+(?:\.\d+)?(?:e[-+]?\d+)?%?)\s*[.;]?\s*$/i.exec(t);
  if (tail) {
    weight = parseSignalWeight(tail[1]);
    t = t.slice(0, tail.index).trim();
  }
  const sep = ROLE_SEPARATOR.exec(t);
  let name: string;
  let role = '';
  if (sep && sep.index > 0) {
    name = t.slice(0, sep.index);
    role = t.slice(sep.index + sep[0].length);
  } else {
    name = t;
  }
  name = name.replace(/^[`'"*]+|[`'"*]+$/g, '').replace(/[.,;:]+$/, '').trim();
  if (!name || /\s{2,}/.test(name) || name.split(/\s+/).length > 4) return null;
  return { name, role: role.replace(/[`*]/g, '').trim(), weight };
}

function parseBlock(body: string, bulletsOnly = false): SignalSummaryEntry[] | null {
  const text = body.replace(/^﻿/, '').trim();
  if (!text) return null;
  if (text.startsWith('[') || text.startsWith('{')) {
    const parsed = parseJsonLenient(text);
    if (parsed !== undefined) {
      const entries = normalizeSignalSummary(parsed);
      if (entries) return entries;
    }
  }
  const lines = text
    .split(/\r?\n/)
    .map((l) => parseSignalLine(l, bulletsOnly))
    .filter((e): e is SignalSummaryEntry => !!e);
  return normalizeSignalSummary(lines);
}

/**
 * The signal summary in a builder message or NOTES.md: the last parseable ```signals fenced block (JSON array of
 * `{name, role, weight?}` objects or `- name — role (weight)` lines), else the list under a "Signals" heading. `null`
 * when the text has none.
 */
export function parseSignalSummary(text: string): SignalSummaryEntry[] | null {
  if (typeof text !== 'string' || !text.trim()) return null;
  const fenced = fencedSignalBlocks(text);
  for (let i = fenced.length - 1; i >= 0; i--) {
    const entries = parseBlock(fenced[i]);
    if (entries) return entries;
  }
  // under a heading only list items count, so prose never turns into signal names
  const headed = headingSignalBlocks(text);
  for (let i = headed.length - 1; i >= 0; i--) {
    const entries = parseBlock(headed[i], true);
    if (entries) return entries;
  }
  return null;
}

// ───────────────────────────── code derivation ─────────────────────────────

interface CodeEntry {
  name: string;
  /** numeric literal or null */
  value: number | null;
  /** trailing / preceding comment */
  comment: string;
}

const WEIGHT_NAMES = /^(?:SIGNAL_WEIGHTS|FEATURE_WEIGHTS|WEIGHTS|SIGNAL_IMPORTANCE|IMPORTANCE)$/;
const THRESHOLD_NAMES = /^(?:THRESHOLDS?|SIGNAL_THRESHOLDS?|LIMITS|PARAMS|PARAMETERS)$/;
const DECLARATION = /(?:^|[^A-Za-z0-9_.])(?:(?:export\s+)?(?:const|let|var)\s+|self\.|this\.)?([A-Z][A-Z0-9_]*)\s*(?::\s*[^=\n]+?)?\s*=\s*(\{|dict\()/g;

/** Index just past the bracket that closes the one at `open` (strings and comments skipped); -1 when unbalanced. */
function matchClose(src: string, open: number): number {
  const stack: string[] = [];
  const pairs: Record<string, string> = { '{': '}', '(': ')', '[': ']' };
  for (let i = open; i < src.length; i++) {
    const ch = src[i];
    if (ch === '"' || ch === "'" || ch === '`') {
      const triple = src.startsWith(ch.repeat(3), i);
      const quote = triple ? ch.repeat(3) : ch;
      let j = i + quote.length;
      while (j < src.length) {
        if (src[j] === '\\') {
          j += 2;
          continue;
        }
        if (src.startsWith(quote, j)) break;
        j++;
      }
      i = j + quote.length - 1;
      continue;
    }
    if (ch === '#' || (ch === '/' && src[i + 1] === '/')) {
      const nl = src.indexOf('\n', i);
      i = nl < 0 ? src.length : nl;
      continue;
    }
    if (ch === '/' && src[i + 1] === '*') {
      const end = src.indexOf('*/', i + 2);
      i = end < 0 ? src.length : end + 1;
      continue;
    }
    if (pairs[ch]) stack.push(pairs[ch]);
    else if (ch === '}' || ch === ')' || ch === ']') {
      const want = stack.pop();
      if (want !== ch) return -1;
      if (!stack.length) return i + 1;
    }
  }
  return -1;
}

/** Splits a literal body at top-level commas; each part keeps its comments. */
function splitTopLevel(body: string): string[] {
  const parts: string[] = [];
  let depth = 0;
  let cur = '';
  for (let i = 0; i < body.length; i++) {
    const ch = body[i];
    if (ch === '"' || ch === "'" || ch === '`') {
      let j = i + 1;
      while (j < body.length && body[j] !== ch) {
        if (body[j] === '\\') j++;
        j++;
      }
      cur += body.slice(i, j + 1);
      i = j;
      continue;
    }
    if (ch === '#' || (ch === '/' && body[i + 1] === '/')) {
      const nl = body.indexOf('\n', i);
      const end = nl < 0 ? body.length : nl;
      cur += body.slice(i, end);
      i = end - 1;
      continue;
    }
    if (ch === '{' || ch === '(' || ch === '[') depth++;
    else if (ch === '}' || ch === ')' || ch === ']') depth--;
    if (ch === ',' && depth === 0) {
      // a comment on the rest of this line documents the entry that just ended
      let j = i + 1;
      while (j < body.length && (body[j] === ' ' || body[j] === '\t')) j++;
      if (body[j] === '#' || (body[j] === '/' && body[j + 1] === '/')) {
        const nl = body.indexOf('\n', j);
        const end = nl < 0 ? body.length : nl;
        cur += body.slice(i + 1, end);
        i = end - 1;
      }
      parts.push(cur);
      cur = '';
      continue;
    }
    cur += ch;
  }
  parts.push(cur);
  return parts;
}

function commentText(text: string): string {
  const out: string[] = [];
  for (const line of text.split(/\r?\n/)) {
    const m = /(?:#|\/\/)\s*(.*)$/.exec(line);
    if (m && m[1].trim()) out.push(m[1].trim());
  }
  return out.join(' ').replace(/\s+/g, ' ').trim();
}

function stripComments(text: string): string {
  return text.replace(/\/\*[\s\S]*?\*\//g, '').replace(/(?:#|\/\/)[^\n]*/g, '');
}

function numericLiteral(text: string): number | null {
  const t = text.trim().replace(/_/g, '');
  if (!/^[-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?$/i.test(t)) {
    if (/^(?:True|False|true|false)$/.test(t)) return t.toLowerCase() === 'true' ? 1 : 0;
    return null;
  }
  const n = Number(t);
  return Number.isFinite(n) ? n : null;
}

/** Entries of a `{ "key": value, key: value, # comment }` / `dict(key=value)` body; nested dicts flatten to `a.b`. */
function literalEntries(body: string, prefix = ''): CodeEntry[] {
  const out: CodeEntry[] = [];
  let pendingComment = '';
  for (const rawPart of splitTopLevel(body)) {
    const part = rawPart.replace(/^\s*\n/, '');
    if (!part.trim()) continue;
    const code = stripComments(part);
    const m = /^\s*(?:"([^"\n]+)"|'([^'\n]+)'|`([^`\n]+)`|([A-Za-z_$][A-Za-z0-9_$]*))\s*[:=]\s*([\s\S]*)$/.exec(code);
    if (!m) {
      pendingComment = commentText(part) || pendingComment;
      continue;
    }
    const name = prefix + (m[1] ?? m[2] ?? m[3] ?? m[4]);
    const valueText = m[5].trim();
    // comments after the value (same line or later lines of this entry) win over comment lines above the key
    const lines = part.split('\n');
    const keyLine = Math.max(0, lines.findIndex((l) => stripComments(l).trim()));
    const before = commentText(lines.slice(0, keyLine).join('\n'));
    const after = commentText(lines.slice(keyLine).join('\n'));
    const comment = after || before || pendingComment;
    pendingComment = '';
    if (valueText.startsWith('{') || /^dict\(/.test(valueText)) {
      const open = valueText.indexOf(valueText.startsWith('{') ? '{' : '(');
      const close = matchClose(valueText, open);
      if (close > 0) out.push(...literalEntries(valueText.slice(open + 1, close - 1), `${name}.`));
      continue;
    }
    out.push({ name, value: numericLiteral(valueText), comment });
  }
  return out;
}

/**
 * Best-effort signal summary from policy code: the entries of `SIGNAL_WEIGHTS` / `FEATURE_WEIGHTS` (weights, largest
 * magnitude first) and `THRESHOLDS` (declaration order) dicts / objects in Python or JavaScript; a trailing or
 * preceding comment becomes the role. `null` when the source declares neither.
 */
export function deriveSignalSummaryFromCode(source: string): SignalSummaryEntry[] | null {
  if (typeof source !== 'string' || !source.trim()) return null;
  const src = source.replace(/^﻿/, '').replace(/\r\n/g, '\n');
  const weights: SignalSummaryEntry[] = [];
  const thresholds: SignalSummaryEntry[] = [];
  const re = new RegExp(DECLARATION.source, 'g');
  for (let m = re.exec(src); m; m = re.exec(src)) {
    const ident = m[1];
    const isWeights = WEIGHT_NAMES.test(ident);
    const isThresholds = THRESHOLD_NAMES.test(ident);
    if (!isWeights && !isThresholds) continue;
    const open = m.index + m[0].length - 1;
    const close = matchClose(src, open);
    if (close < 0) continue;
    const body = src.slice(open + 1, close - 1);
    const entries = literalEntries(body);
    // `THRESHOLDS = {"min_rise": 0.05}  # entry filter` — a comment after a one-entry literal documents that entry
    if (entries.length === 1 && !entries[0].comment) {
      const lineEnd = src.indexOf('\n', close);
      const trailing = src.slice(close, lineEnd < 0 ? src.length : lineEnd);
      if (/^\s*[;,]?\s*(?:#|\/\/)/.test(trailing)) entries[0].comment = commentText(trailing);
    }
    for (const e of entries) {
      if (isWeights) {
        weights.push({ name: e.name, role: e.comment || 'weight in the decision score', weight: e.value });
      } else {
        thresholds.push({ name: e.name, role: e.comment || (e.value !== null ? `threshold ${e.value}` : 'threshold'), weight: null });
      }
    }
    re.lastIndex = close;
  }
  if (!weights.length && !thresholds.length) return null;
  const rank = (w: number | null) => (w === null ? -1 : Math.abs(w));
  const sortedWeights = weights
    .map((e, i) => ({ e, i }))
    .sort((a, b) => rank(b.e.weight) - rank(a.e.weight) || a.i - b.i)
    .map((x) => x.e);
  const merged: SignalSummaryEntry[] = [...sortedWeights];
  for (const t of thresholds) {
    const existing = merged.find((e) => e.name.toLowerCase() === t.name.toLowerCase());
    if (existing) {
      if (t.role && !existing.role.toLowerCase().includes(t.role.toLowerCase())) existing.role = `${existing.role}; ${t.role}`;
    } else merged.push(t);
  }
  return normalizeSignalSummary(merged);
}

// ───────────────────────────── version folder ─────────────────────────────

function readText(file: string): string | null {
  try {
    const stat = fs.statSync(file);
    if (!stat.isFile() || stat.size > MAX_SOURCE_BYTES) return null;
    return fs.readFileSync(file, 'utf8');
  } catch {
    return null;
  }
}

/**
 * Signal summary of a policy version folder: the ```signals block of NOTES.md, else derived from policy.py /
 * policy.mjs (then other top-level source files). `null` when neither yields anything; never throws.
 */
export function readVersionSignalSummary(policyDir: string): SignalSummaryEntry[] | null {
  let names: string[];
  try {
    names = fs.readdirSync(policyDir);
  } catch {
    return null;
  }
  const byLower = new Map(names.map((n) => [n.toLowerCase(), n]));
  const notes = byLower.get('notes.md');
  if (notes) {
    const text = readText(path.join(policyDir, notes));
    const parsed = text ? parseSignalSummary(text) : null;
    if (parsed) return parsed;
  }
  const preferred = ['policy.py', 'policy.mjs', 'policy.js', 'policy.ts', 'policy.cjs'];
  const rest = names
    .filter((n) => /\.(?:py|mjs|cjs|js|ts)$/i.test(n) && !preferred.includes(n.toLowerCase()))
    .sort((a, b) => a.localeCompare(b));
  const candidates = [...preferred.map((p) => byLower.get(p)).filter((n): n is string => !!n), ...rest].slice(0, MAX_SOURCE_FILES);
  for (const name of candidates) {
    const text = readText(path.join(policyDir, name));
    const derived = text ? deriveSignalSummaryFromCode(text) : null;
    if (derived) return derived;
  }
  return null;
}
