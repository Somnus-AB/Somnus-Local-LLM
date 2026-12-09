import { createHash } from 'node:crypto';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import { isPlainObject } from '../util';

/**
 * Raw items written by collectors to `raw/items.jsonl` (`{ id, source, url, title, text, license, fetchedAt }`) and
 * the incremental scan the engine does after every run: lines after `processedBytes` are new items (id not seen
 * before) or duplicates.
 */

export const MAX_ITEM_TEXT = 20_000;
const MAX_LINE_BYTES = 2 * 1024 * 1024;

export interface RawItem {
  id: string;
  source: string;
  url: string;
  title: string;
  text: string;
  license: string;
  fetchedAt: string;
  /** optional ready-made training example (e.g. a Hugging Face row that already is a Q&A pair) */
  example?: unknown;
}

/** Stable item id: sha256 (hex) of url + "\n" + text. */
export function itemId(url: string, text: string): string {
  return createHash('sha256').update(`${url}\n${text}`).digest('hex');
}

function field(rec: Record<string, unknown>, ...keys: string[]): string {
  for (const key of keys) {
    const v = rec[key];
    if (typeof v === 'string' && v.trim()) return v.trim();
    if (typeof v === 'number' && Number.isFinite(v)) return String(v);
  }
  return '';
}

/** Validates one item line; null when it has neither text nor a ready example. */
export function normalizeRawItem(value: unknown): RawItem | null {
  if (!isPlainObject(value)) return null;
  const text = field(value, 'text', 'content', 'body').slice(0, MAX_ITEM_TEXT);
  const hasExample = isPlainObject(value.example);
  if (!text && !hasExample) return null;
  const url = field(value, 'url', 'source_url', 'link');
  const exampleText = hasExample ? JSON.stringify(value.example) : '';
  const id = field(value, 'id') || itemId(url, text || exampleText);
  let fetchedAt = field(value, 'fetchedAt', 'fetched_at');
  if (typeof value.fetchedAt === 'number' && Number.isFinite(value.fetchedAt)) fetchedAt = new Date(value.fetchedAt).toISOString();
  return {
    id: id.slice(0, 200),
    source: field(value, 'source').slice(0, 200),
    url: url.slice(0, 2000),
    title: field(value, 'title').slice(0, 500),
    text,
    license: field(value, 'license').slice(0, 200) || 'unknown',
    fetchedAt,
    ...(hasExample ? { example: value.example } : {}),
  };
}

export type ScanEntry =
  | { kind: 'new'; item: RawItem; end: number }
  | { kind: 'duplicate'; id: string; end: number }
  | { kind: 'invalid'; end: number };

export interface ScanResult {
  entries: ScanEntry[];
  newCount: number;
  duplicates: number;
  invalid: number;
  /** where the scan began (0 when the file shrank — it was rewritten) */
  start: number;
  /** file size when scanned */
  size: number;
  /** more unread lines remain after the last entry (the new-item cap was reached) */
  more: boolean;
}

/**
 * Reads complete lines of `file` from `fromBytes` (from 0 when the file is shorter — rewritten), classifying each
 * line as a new item (id not in `seen` and not earlier in this scan), a duplicate or invalid. Stops after `maxNew`
 * new items. A final line without a trailing newline counts when it parses (the collector has exited).
 */
export async function scanItems(file: string, fromBytes: number, seen: ReadonlySet<string>, maxNew: number): Promise<ScanResult> {
  let size = 0;
  try {
    size = (await fsp.stat(file)).size;
  } catch {
    return { entries: [], newCount: 0, duplicates: 0, invalid: 0, start: 0, size: 0, more: false };
  }
  const start = fromBytes > size ? 0 : Math.max(0, fromBytes);
  const result: ScanResult = { entries: [], newCount: 0, duplicates: 0, invalid: 0, start, size, more: false };
  if (start >= size || maxNew <= 0) {
    result.more = start < size;
    return result;
  }
  const inScan = new Set<string>();
  let offset = start;
  let pending: Buffer[] = [];
  let pendingBytes = 0;
  let stop = false;

  const handleLine = (buf: Buffer, end: number) => {
    const text = buf.toString('utf8').replace(/^﻿/, '').trim();
    if (!text) {
      // blank lines are consumed silently (keep the offset moving)
      result.entries.push({ kind: 'invalid', end });
      return;
    }
    let item: RawItem | null = null;
    try {
      item = normalizeRawItem(JSON.parse(text));
    } catch {
      item = null;
    }
    if (!item) {
      result.invalid++;
      result.entries.push({ kind: 'invalid', end });
      return;
    }
    if (seen.has(item.id) || inScan.has(item.id)) {
      result.duplicates++;
      result.entries.push({ kind: 'duplicate', id: item.id, end });
      return;
    }
    inScan.add(item.id);
    result.newCount++;
    result.entries.push({ kind: 'new', item, end });
    if (result.newCount >= maxNew) stop = true;
  };

  const stream = fs.createReadStream(file, { start, end: size - 1 });
  try {
    for await (const chunk of stream as AsyncIterable<Buffer>) {
      let from = 0;
      for (;;) {
        const nl = chunk.indexOf(0x0a, from);
        if (nl < 0) break;
        const piece = chunk.subarray(from, nl);
        const lineBuf = pendingBytes ? Buffer.concat([...pending, piece]) : piece;
        const end = offset + (nl + 1);
        pending = [];
        pendingBytes = 0;
        if (lineBuf.length > MAX_LINE_BYTES) {
          result.invalid++;
          result.entries.push({ kind: 'invalid', end });
        } else handleLine(lineBuf, end);
        from = nl + 1;
        if (stop) break;
      }
      if (stop) break;
      if (from < chunk.length) {
        pending.push(chunk.subarray(from));
        pendingBytes += chunk.length - from;
        if (pendingBytes > MAX_LINE_BYTES * 2) {
          // runaway line without newlines: skip what we have so far
          pending = [];
          pendingBytes = 0;
        }
      }
      offset += chunk.length;
    }
  } finally {
    stream.destroy();
  }
  if (!stop && pendingBytes > 0) {
    const tail = Buffer.concat(pending);
    try {
      JSON.parse(tail.toString('utf8'));
      handleLine(tail, size);
    } catch {
      // an incomplete last line stays unprocessed until the collector finishes it
    }
  }
  const lastEnd = result.entries.length ? result.entries[result.entries.length - 1].end : start;
  result.more = lastEnd < size;
  return result;
}
