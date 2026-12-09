/**
 * Signal summaries of LIVE policy versions (SPEC-PHASE3.md §12.2): "what the policy currently believes matters".
 * Shared by the server (parsing NOTES.md / policy code, operator brief) and the web UI (champion card headline,
 * "What changed" rows between versions). Pure functions, no I/O.
 */

import type { SignalSummaryEntry } from './reinforce';

/** A version reports at most this many signals (the most important first). */
export const MAX_SIGNAL_SUMMARY_ENTRIES = 30;
const MAX_NAME_CHARS = 80;
const MAX_ROLE_CHARS = 240;
const WEIGHT_EPSILON = 1e-9;

function cleanName(value: unknown): string {
  if (typeof value !== 'string' && typeof value !== 'number') return '';
  return String(value)
    .trim()
    .replace(/^[`'"*]+|[`'"*]+$/g, '')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, MAX_NAME_CHARS);
}

function cleanRole(value: unknown): string {
  if (value === null || value === undefined) return '';
  const text = typeof value === 'string' ? value : typeof value === 'number' || typeof value === 'boolean' ? String(value) : '';
  const t = text.replace(/\s+/g, ' ').trim().replace(/^[-—–:|]+\s*/, '');
  return t.length > MAX_ROLE_CHARS ? `${t.slice(0, MAX_ROLE_CHARS - 1)}…` : t;
}

/** A finite number from a number or a numeric string ("0.6", "60%", "w=0.6"); null otherwise. */
export function parseSignalWeight(value: unknown): number | null {
  if (typeof value === 'number') return Number.isFinite(value) ? value : null;
  if (typeof value === 'boolean') return value ? 1 : 0;
  if (typeof value !== 'string') return null;
  const m = /-?\d+(?:\.\d+)?(?:e[-+]?\d+)?/i.exec(value.replace(/_/g, ''));
  if (!m) return null;
  const n = Number(m[0]);
  if (!Number.isFinite(n)) return null;
  return /%\s*$/.test(value.trim()) ? n / 100 : n;
}

function entryFrom(item: unknown, fallbackName?: string): SignalSummaryEntry | null {
  if (item === null || item === undefined) return null;
  if (typeof item === 'string') {
    const name = cleanName(fallbackName ?? item);
    return name ? { name, role: fallbackName ? cleanRole(item) : '', weight: null } : null;
  }
  if (typeof item === 'number' || typeof item === 'boolean') {
    const name = cleanName(fallbackName);
    return name ? { name, role: '', weight: parseSignalWeight(item) } : null;
  }
  if (Array.isArray(item)) {
    const name = cleanName(item[0] ?? fallbackName);
    if (!name) return null;
    return { name, role: cleanRole(item[1]), weight: parseSignalWeight(item[2]) };
  }
  if (typeof item === 'object') {
    const o = item as Record<string, unknown>;
    const name = cleanName(o.name ?? o.signal ?? o.feature ?? o.id ?? o.key ?? fallbackName);
    if (!name) return null;
    const role = cleanRole(o.role ?? o.description ?? o.desc ?? o.meaning ?? o.use ?? o.why ?? o.note ?? '');
    const weight = parseSignalWeight(o.weight ?? o.importance ?? o.w ?? o.value ?? null);
    return { name, role, weight };
  }
  return null;
}

/**
 * Coerces anything a builder or a parser produced into a clean signal summary: an array of `{name, role, weight}`
 * objects (also `[name, role, weight]` tuples or plain names) or a `{name: weight | role | {role, weight}}` map.
 * Names are trimmed, duplicates (case-insensitive) keep the first occurrence, at most 30 entries. `null` when nothing
 * usable is left.
 */
export function normalizeSignalSummary(value: unknown): SignalSummaryEntry[] | null {
  let items: SignalSummaryEntry[] = [];
  if (Array.isArray(value)) {
    items = value.map((v) => entryFrom(v)).filter((e): e is SignalSummaryEntry => !!e);
  } else if (value && typeof value === 'object') {
    const o = value as Record<string, unknown>;
    const nested = o.signals ?? o.signalSummary ?? o.entries;
    if (Array.isArray(nested)) return normalizeSignalSummary(nested);
    items = Object.entries(o)
      .map(([k, v]) => entryFrom(v, k))
      .filter((e): e is SignalSummaryEntry => !!e);
  } else {
    return null;
  }
  const seen = new Set<string>();
  const out: SignalSummaryEntry[] = [];
  for (const e of items) {
    const key = e.name.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push({ name: e.name, role: e.role, weight: e.weight });
    if (out.length >= MAX_SIGNAL_SUMMARY_ENTRIES) break;
  }
  return out.length ? out : null;
}

export function formatSignalWeight(weight: number | null): string {
  if (weight === null || !Number.isFinite(weight)) return '';
  const rounded = Math.round(weight * 10000) / 10000;
  return String(rounded);
}

/**
 * Multi-line Markdown list, one signal per line — `- name — role (weight)` — which {@link parseSignalSummary} in the
 * server reads back. Empty string for an empty list.
 */
export function formatSignalSummary(entries: SignalSummaryEntry[]): string {
  return (entries ?? [])
    .filter((e) => e && typeof e.name === 'string' && e.name.trim())
    .map((e) => {
      const role = cleanRole(e.role);
      const weight = formatSignalWeight(e.weight);
      return `- ${e.name.trim()}${role ? ` — ${role}` : ''}${weight ? ` (${weight})` : ''}`;
    })
    .join('\n');
}

/** One line, e.g. "edge_pct (0.6), momentum (0.3), book_imbalance" — for phase details and thread events. */
export function formatSignalSummaryInline(entries: SignalSummaryEntry[], max = 6): string {
  const list = (entries ?? []).filter((e) => e && typeof e.name === 'string' && e.name.trim());
  const shown = list.slice(0, max).map((e) => {
    const weight = formatSignalWeight(e.weight);
    return weight ? `${e.name.trim()} (${weight})` : e.name.trim();
  });
  const rest = list.length - shown.length;
  return rest > 0 ? `${shown.join(', ')} +${rest} more` : shown.join(', ');
}

function roleKey(role: string): string {
  return cleanRole(role).toLowerCase().replace(/[.!]+$/, '');
}

function sameWeight(a: number | null, b: number | null): boolean {
  if (a === null || b === null) return a === b;
  return Math.abs(a - b) <= WEIGHT_EPSILON * Math.max(1, Math.abs(a), Math.abs(b));
}

function joinNames(parts: string[]): string {
  if (parts.length <= 1) return parts.join('');
  if (parts.length === 2) return `${parts[0]} and ${parts[1]}`;
  return `${parts.slice(0, -1).join(', ')} and ${parts[parts.length - 1]}`;
}

function describeEntry(e: SignalSummaryEntry): string {
  const role = cleanRole(e.role);
  const weight = formatSignalWeight(e.weight);
  const details = [role, weight ? `weight ${weight}` : ''].filter(Boolean).join(', ');
  return details ? `${e.name} (${details})` : e.name;
}

function quoteRole(role: string): string {
  const r = cleanRole(role);
  return r ? `"${r}"` : '(no role given)';
}

/**
 * Plain-language differences between two signal summaries (SPEC-PHASE3.md §12.2 "What changed"): added, dropped,
 * re-weighted and role-changed signals plus a changed order of importance, one sentence each. `[]` when both are
 * null / empty or nothing changed.
 */
export function describeSignalDiff(prev: SignalSummaryEntry[] | null, next: SignalSummaryEntry[] | null): string[] {
  const before = normalizeSignalSummary(prev ?? null) ?? [];
  const after = normalizeSignalSummary(next ?? null) ?? [];
  if (!before.length && !after.length) return [];
  if (!before.length) {
    return [`Reports its signals for the first time: ${joinNames(after.map(describeEntry))}.`];
  }
  if (!after.length) {
    return [`No signal summary for this version (the previous one traded on ${joinNames(before.map((e) => e.name))}).`];
  }
  const beforeBy = new Map(before.map((e) => [e.name.toLowerCase(), e]));
  const afterBy = new Map(after.map((e) => [e.name.toLowerCase(), e]));
  const out: string[] = [];
  const added = after.filter((e) => !beforeBy.has(e.name.toLowerCase()));
  const dropped = before.filter((e) => !afterBy.has(e.name.toLowerCase()));
  if (added.length) out.push(`Added ${joinNames(added.map(describeEntry))}.`);
  if (dropped.length) out.push(`Dropped ${joinNames(dropped.map((e) => e.name))}.`);
  const reweighted: string[] = [];
  const rerouted: string[] = [];
  for (const e of after) {
    const old = beforeBy.get(e.name.toLowerCase());
    if (!old) continue;
    if (!sameWeight(old.weight, e.weight)) {
      reweighted.push(`${e.name} ${old.weight === null ? 'no weight' : formatSignalWeight(old.weight)} → ${e.weight === null ? 'no weight' : formatSignalWeight(e.weight)}`);
    }
    if (roleKey(old.role) !== roleKey(e.role)) {
      rerouted.push(`${e.name} is now ${quoteRole(e.role)} (was ${quoteRole(old.role)})`);
    }
  }
  if (reweighted.length) out.push(`Re-weighted ${joinNames(reweighted)}.`);
  for (const r of rerouted) out.push(`${r}.`);
  const topBefore = before[0].name;
  const topAfter = after[0].name;
  if (topBefore.toLowerCase() !== topAfter.toLowerCase()) {
    out.push(`Most important signal is now ${topAfter} (was ${topBefore}).`);
  } else if (!added.length && !dropped.length) {
    const orderBefore = before.map((e) => e.name.toLowerCase()).join(' ');
    const orderAfter = after.map((e) => e.name.toLowerCase()).join(' ');
    if (orderBefore !== orderAfter) {
      out.push(`Order of importance changed: ${after.map((e) => e.name).join(', ')} (was ${before.map((e) => e.name).join(', ')}).`);
    }
  }
  return out;
}
