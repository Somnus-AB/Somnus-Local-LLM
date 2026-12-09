import fs from 'node:fs';

/**
 * SPEC-PHASE3.md §15.2 — the trade probe. "No trade in the dry run" is not a demand any more: the engine mutates the
 * sample observations (every numeric signal field × 3, × −3, and the fields named by the policy's THRESHOLDS — else
 * the largest-magnitude field — pushed past the threshold values) and checks whether SOME variant makes the policy
 * trade. Only when none does is it a warning ("the policy never trades even with amplified signals — check the field
 * names it reads"). A builder can no longer satisfy the check by faking a signal into the samples or lowering a
 * threshold "for demo purposes": the samples are engine-owned, and the probe reads the policy's real thresholds.
 */

export interface ProbeVariantRows {
  /** file-name safe id */
  name: string;
  /** what the variant did, for the warning / the report */
  label: string;
  rows: unknown[];
}

/** Keys that are identifiers or time, never signals — the probe leaves them alone. */
const NON_SIGNAL_KEY = /^(?:at|t|ts|time|timestamp|seq|now|date|epoch|id|round|round_id|version)$|(?:_at|_ms|_id|_ts|Id|At|Ms|Ts)$/;

/** Observations of a sample_observations.jsonl (plain observations or {seq, observation} rows); unparseable lines skipped. */
export function readSampleRows(file: string): unknown[] {
  let text: string;
  try {
    text = fs.readFileSync(file, 'utf8');
  } catch {
    return [];
  }
  const rows: unknown[] = [];
  for (const line of text.replace(/^﻿/, '').split(/\r?\n/)) {
    const t = line.trim();
    if (!t) continue;
    try {
      const rec: unknown = JSON.parse(t);
      if (rec && typeof rec === 'object' && !Array.isArray(rec) && 'observation' in rec && typeof (rec as { seq?: unknown }).seq === 'number') {
        rows.push((rec as { observation: unknown }).observation);
      } else {
        rows.push(rec);
      }
    } catch {
      /* skip */
    }
  }
  return rows;
}

/**
 * The numeric entries of the policy's `THRESHOLDS = {...}` / `export const THRESHOLDS = {...}` (one canonical place,
 * SPEC §12.1). Nested objects are flattened by their leaf key. Empty when the policy declares none.
 */
export function parseThresholds(source: string): Record<string, number> {
  const out: Record<string, number> = {};
  const m = /THRESHOLDS\s*(?::\s*[^=]+)?=\s*\{/.exec(source);
  if (!m) return out;
  let depth = 0;
  let end = -1;
  for (let i = m.index + m[0].length - 1; i < source.length; i++) {
    const ch = source[i];
    if (ch === '{') depth++;
    else if (ch === '}') {
      depth--;
      if (depth === 0) {
        end = i;
        break;
      }
    }
  }
  const body = end < 0 ? source.slice(m.index + m[0].length) : source.slice(m.index + m[0].length, end);
  const pair = /["']?([A-Za-z_][\w.]*)["']?\s*:\s*(-?\d+(?:\.\d+)?(?:e-?\d+)?)\b/g;
  let p: RegExpExecArray | null;
  while ((p = pair.exec(body))) {
    const value = Number(p[2]);
    if (Number.isFinite(value)) out[p[1]] = value;
  }
  return out;
}

/** Deep-maps every finite numeric leaf of a JSON value (arrays and nested objects included). */
export function mapNumericLeaves(value: unknown, fn: (key: string, n: number, path: string) => number, keyPath = ''): unknown {
  if (typeof value === 'number') {
    const key = keyPath.split('.').pop() ?? '';
    return Number.isFinite(value) ? fn(key, value, keyPath) : value;
  }
  if (Array.isArray(value)) return value.map((v, i) => mapNumericLeaves(v, fn, keyPath ? `${keyPath}.${i}` : String(i)));
  if (value && typeof value === 'object') {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) out[k] = mapNumericLeaves(v, fn, keyPath ? `${keyPath}.${k}` : k);
    return out;
  }
  return value;
}

function normalizeName(name: string): string {
  return name
    .toLowerCase()
    .replace(/^(?:min|max|threshold|thresh|entry|exit)_/, '')
    .replace(/_(?:pct|percent|threshold|thresh|min|max|limit)$/, '')
    .replace(/[^a-z0-9]/g, '');
}

/** The observation leaf keys that a threshold name refers to (same name, or the same name without pct/min/max affixes). */
function matchesThreshold(key: string, thresholdName: string): boolean {
  if (!key || NON_SIGNAL_KEY.test(key)) return false;
  if (key === thresholdName) return true;
  const a = normalizeName(key);
  const b = normalizeName(thresholdName.split('.').pop() ?? thresholdName);
  return !!a && !!b && (a === b || a.endsWith(b) || b.endsWith(a));
}

/** Key path of the numeric leaf with the largest magnitude that is not an id / time field. */
function largestLeaf(value: unknown): { path: string; value: number } | null {
  let best: { path: string; value: number } | null = null;
  mapNumericLeaves(value, (key, n, p) => {
    if (!NON_SIGNAL_KEY.test(key) && (!best || Math.abs(n) > Math.abs(best.value))) best = { path: p, value: n };
    return n;
  });
  return best;
}

/**
 * The mutated sample sets of the probe: `x3` (numeric fields × 3), `x-3` (× −3) and `past-thresholds` (the fields the
 * policy's THRESHOLDS name — else the largest-magnitude field — set beyond every threshold value, positive and
 * negative). Id / time fields are left alone. Empty when there are no rows.
 */
export function probeSampleVariants(rows: readonly unknown[], thresholds: Record<string, number>): ProbeVariantRows[] {
  if (!rows.length) return [];
  const scale = (factor: number) => (key: string, n: number) => (NON_SIGNAL_KEY.test(key) ? n : n * factor);
  const variants: ProbeVariantRows[] = [
    { name: 'x3', label: 'numeric fields ×3', rows: rows.map((r) => mapNumericLeaves(r, scale(3))) },
    { name: 'x-3', label: 'numeric fields ×−3', rows: rows.map((r) => mapNumericLeaves(r, scale(-3))) },
  ];
  const entries = Object.entries(thresholds).filter(([, v]) => Number.isFinite(v));
  const maxThreshold = entries.length ? Math.max(...entries.map(([, v]) => Math.abs(v))) : 0;
  const beyond = (v: number) => Math.abs(v) * 2 + 1;
  // which observation keys the thresholds name (checked on the first row that has them)
  const named = new Set<string>();
  for (const row of rows.slice(0, 5)) {
    mapNumericLeaves(row, (key, n, p) => {
      if (entries.some(([name]) => matchesThreshold(key, name))) named.add(p);
      return n;
    });
  }
  const pushPast = (sign: 1 | -1) => (row: unknown) => {
    if (named.size) {
      return mapNumericLeaves(row, (key, n, p) => {
        if (!named.has(p)) return n;
        const th = entries.find(([name]) => matchesThreshold(key, name));
        return sign * beyond(th ? th[1] : n);
      });
    }
    const largest = largestLeaf(row);
    if (!largest) return row;
    const target = maxThreshold > 0 ? beyond(maxThreshold) : Math.max(1, Math.abs(largest.value)) * 10;
    return mapNumericLeaves(row, (_key, n, p) => (p === largest.path ? sign * target : n));
  };
  const what = named.size
    ? `${[...named].slice(0, 4).join(', ')} pushed past the THRESHOLDS values`
    : entries.length
      ? `largest field pushed past the THRESHOLDS values (no observation field matches ${entries.map(([n]) => n).slice(0, 4).join(', ')})`
      : 'largest field ×10 (the policy declares no THRESHOLDS)';
  variants.push(
    { name: 'past-thresholds', label: what, rows: rows.map(pushPast(1)) },
    { name: 'past-thresholds-negative', label: `${what}, negative`, rows: rows.map(pushPast(-1)) },
  );
  return variants;
}

/**
 * The numeric (and boolean / short string) leaf fields of one observation as `path = value` lines — what a policy can
 * read, nested objects included. Arrays show only their first element (`bids[0][1]`), so an order book does not
 * flood the list. Used to tell a builder where the fields really are when its policy reads ones the feed does not
 * deliver (SPEC-PHASE3.md §17).
 */
export function observationFieldPaths(value: unknown, limit = 40): string[] {
  const out: string[] = [];
  const walk = (v: unknown, p: string, depth: number): void => {
    if (out.length >= limit || depth > 8) return;
    if (typeof v === 'number') {
      if (Number.isFinite(v)) out.push(`${p} = ${Math.round(v * 1e6) / 1e6}`);
      return;
    }
    if (typeof v === 'boolean') {
      out.push(`${p} = ${v}`);
      return;
    }
    if (typeof v === 'string') {
      if (v.length <= 24) out.push(`${p} = ${JSON.stringify(v)}`);
      return;
    }
    if (Array.isArray(v)) {
      if (v.length) walk(v[0], `${p}[0]`, depth + 1);
      return;
    }
    if (v && typeof v === 'object') {
      for (const [k, child] of Object.entries(v as Record<string, unknown>)) {
        walk(child, p ? `${p}.${k}` : k, depth + 1);
        if (out.length >= limit) return;
      }
    }
  };
  walk(value, '', 0);
  return out;
}
