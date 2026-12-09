/**
 * Pure helpers for the extra data sources and old data of a LIVE run (SPEC-PHASE3.md §21): editing the lists in the
 * forms, the catalogue picker, and the dashboard's "Data sources" card (status chips, relative times, the news rating
 * read from a source's preview). No React, DOM or store dependencies.
 */
import type { LiveDataSource, LiveDataSourceState, LiveHistorySource } from '../../../../shared/reinforce';
import {
  DATA_SOURCE_CATALOGUE,
  DATA_SOURCE_LIMITS,
  HISTORY_LIMITS,
  catalogueEntry,
  fromCatalogue,
  slugifyDataSourceId,
  type CatalogueDataSource,
} from '../../../../shared/liveDataSources';
import { formatAgo } from './liveLogic';

export { DATA_SOURCE_CATALOGUE, DATA_SOURCE_LIMITS, HISTORY_LIMITS, catalogueEntry, fromCatalogue, type CatalogueDataSource };

const MINUS = '−';

// ───────────────────────────── editing data sources ─────────────────────────────

function freeId(wanted: string, taken: ReadonlySet<string>): string {
  if (!taken.has(wanted)) return wanted;
  let n = 2;
  while (taken.has(`${wanted}_${n}`)) n++;
  return `${wanted}_${n}`;
}

function takenIds(list: readonly { id: string }[]): Set<string> {
  return new Set(list.map((s) => s.id));
}

/** A new empty http source: `source_<n>` with the first free n. */
export function newDataSource(list: readonly LiveDataSource[]): LiveDataSource {
  const ids = takenIds(list);
  let n = list.length + 1;
  while (ids.has(`source_${n}`)) n++;
  return {
    id: `source_${n}`,
    label: '',
    kind: 'http',
    url: '',
    everySeconds: DATA_SOURCE_LIMITS.defaultEverySeconds,
    jsonPath: null,
    fields: null,
    maxItems: null,
    sentiment: false,
    note: null,
    enabled: true,
  };
}

export function addDataSource(list: readonly LiveDataSource[]): LiveDataSource[] {
  if (list.length >= DATA_SOURCE_LIMITS.maxSources) return [...list];
  return [...list, newDataSource(list)];
}

/** Adds a catalogue entry (its id made unique when it is already in the list). */
export function addCatalogueSource(list: readonly LiveDataSource[], catalogueId: string): LiveDataSource[] {
  const entry = catalogueEntry(catalogueId);
  if (!entry || list.length >= DATA_SOURCE_LIMITS.maxSources) return [...list];
  const source = fromCatalogue(entry);
  return [...list, { ...source, id: freeId(source.id, takenIds(list)) }];
}

/** Catalogue entries whose id is not in the list yet (the picker's choices). */
export function catalogueChoices(list: readonly LiveDataSource[]): CatalogueDataSource[] {
  const ids = takenIds(list);
  return DATA_SOURCE_CATALOGUE.filter((e) => !ids.has(e.id));
}

export function updateDataSource(list: readonly LiveDataSource[], id: string, patch: Partial<LiveDataSource>): LiveDataSource[] {
  return list.map((s) => {
    if (s.id !== id) return s;
    const next = { ...s, ...patch };
    // switching the kind clears the options of the other kind
    if (patch.kind && patch.kind !== s.kind) {
      if (patch.kind === 'rss') {
        next.jsonPath = null;
        next.fields = null;
        next.maxItems = next.maxItems ?? DATA_SOURCE_LIMITS.defaultItems;
      } else {
        next.maxItems = null;
        next.sentiment = false;
      }
    }
    return next;
  });
}

export function removeDataSource(list: readonly LiveDataSource[], id: string): LiveDataSource[] {
  return list.filter((s) => s.id !== id);
}

/** "priceChangePercent, lastPrice" ⇄ ["priceChangePercent", "lastPrice"] for the fields input. */
export function fieldsToText(fields: readonly string[] | null | undefined): string {
  return (fields ?? []).join(', ');
}

export function textToFields(text: string): string[] | null {
  const list = text
    .split(/[,\s]+/)
    .map((f) => f.trim())
    .filter(Boolean);
  return list.length ? [...new Set(list)].slice(0, DATA_SOURCE_LIMITS.maxFields) : null;
}

/** Id typed by the user → a slug (keeps typing comfortable, never empty). */
export function cleanSourceId(text: string, fallback: string): string {
  return slugifyDataSourceId(text) || fallback;
}

// ───────────────────────────── editing old data ─────────────────────────────

export function newHistorySource(list: readonly LiveHistorySource[]): LiveHistorySource {
  const ids = takenIds(list);
  let n = list.length + 1;
  while (ids.has(`history_${n}`)) n++;
  return { id: `history_${n}`, path: '', note: null };
}

export function addHistorySource(list: readonly LiveHistorySource[]): LiveHistorySource[] {
  if (list.length >= HISTORY_LIMITS.maxSources) return [...list];
  return [...list, newHistorySource(list)];
}

export function updateHistorySource(list: readonly LiveHistorySource[], id: string, patch: Partial<LiveHistorySource>): LiveHistorySource[] {
  return list.map((s) => (s.id === id ? { ...s, ...patch } : s));
}

export function removeHistorySource(list: readonly LiveHistorySource[], id: string): LiveHistorySource[] {
  return list.filter((s) => s.id !== id);
}

// ───────────────────────────── summaries (SETTINGS diffs, chat patches) ─────────────────────────────

/** "3 · binance_ticker, news, fear_greed" (disabled sources marked) — for config diffs and patches. */
export function describeDataSources(list: readonly LiveDataSource[] | null | undefined): string {
  if (!list?.length) return 'none';
  const names = list.map((s) => `${s.id}${s.enabled === false ? ' (off)' : ''}`);
  return `${list.length} · ${names.join(', ')}`;
}

export function describeHistory(list: readonly LiveHistorySource[] | null | undefined): string {
  if (!list?.length) return 'none';
  return `${list.length} · ${list.map((h) => h.path).join(', ')}`;
}

// ───────────────────────────── the dashboard card ─────────────────────────────

export const DATA_SOURCE_STATUS_LABELS: Record<LiveDataSourceState['status'], string> = {
  idle: 'Waiting',
  ok: 'OK',
  error: 'Error',
};

/** Chip tone class for a source status (the `is-*` modifiers of .lc-rl-chip). */
export function dataSourceStatusClass(status: LiveDataSourceState['status']): string {
  switch (status) {
    case 'ok':
      return 'is-ok';
    case 'error':
      return 'is-bad';
    default:
      return 'is-feed-idle';
  }
}

export interface DataSourceRow {
  source: LiveDataSource;
  state: LiveDataSourceState | null;
  status: LiveDataSourceState['status'] | 'off';
  statusLabel: string;
  /** "12 s ago" / "never" */
  ago: string;
  preview: string | null;
  error: string | null;
  news: NewsRating | null;
}

/** One row per configured source (plus states of sources no longer configured), in config order. */
export function dataSourceRows(
  sources: readonly LiveDataSource[] | null | undefined,
  states: readonly LiveDataSourceState[] | null | undefined,
  now: number,
): DataSourceRow[] {
  const byId = new Map((states ?? []).map((s) => [s.id, s]));
  const rows: DataSourceRow[] = [];
  for (const source of sources ?? []) {
    const state = byId.get(source.id) ?? null;
    byId.delete(source.id);
    const off = source.enabled === false;
    const status = off ? 'off' : (state?.status ?? 'idle');
    rows.push({
      source,
      state,
      status,
      statusLabel: off ? 'Off' : DATA_SOURCE_STATUS_LABELS[state?.status ?? 'idle'],
      ago: formatAgo(state?.lastAt ?? null, now),
      preview: state?.preview ?? null,
      error: state?.error ?? null,
      news: source.kind === 'rss' ? newsFromPreview(state?.preview ?? null) : null,
    });
  }
  // states the engine still reports for sources removed from the config (until its next tick)
  for (const state of byId.values()) {
    rows.push({
      source: { id: state.id, label: state.id, kind: 'http', url: '', everySeconds: 0, enabled: true },
      state,
      status: state.status,
      statusLabel: DATA_SOURCE_STATUS_LABELS[state.status],
      ago: formatAgo(state.lastAt, now),
      preview: state.preview,
      error: state.error,
      news: null,
    });
  }
  return rows;
}

export interface NewsRating {
  /** −1 … 1, null when the model did not rate (or the preview has no rating yet) */
  sentiment: number | null;
  summary: string | null;
  topics: string[];
  /** number of headlines kept (null when unknown) */
  count: number | null;
}

/**
 * The rating an RSS source's preview carries (`{"sentiment":0.3,"summary":"…","topics":[…],"count":10,…}`). The
 * preview is clipped at 300 characters, so the fields are read one by one; a clipped-off field is simply null.
 */
export function newsFromPreview(preview: string | null | undefined): NewsRating | null {
  if (!preview) return null;
  let sentiment: number | null = null;
  let summary: string | null = null;
  let topics: string[] = [];
  let count: number | null = null;
  try {
    const parsed = JSON.parse(preview) as Record<string, unknown>;
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
      sentiment = typeof parsed.sentiment === 'number' && Number.isFinite(parsed.sentiment) ? parsed.sentiment : null;
      summary = typeof parsed.summary === 'string' && parsed.summary.trim() ? parsed.summary.trim() : null;
      topics = Array.isArray(parsed.topics) ? parsed.topics.filter((t): t is string => typeof t === 'string') : [];
      count = typeof parsed.count === 'number' ? parsed.count : null;
      return { sentiment, summary, topics, count };
    }
  } catch {
    /* clipped — read the fields with patterns */
  }
  const s = /"sentiment":\s*(-?\d+(?:\.\d+)?)/.exec(preview);
  if (s) sentiment = Number(s[1]);
  const m = /"summary":\s*"((?:[^"\\]|\\.)*)"/.exec(preview);
  if (m) summary = m[1].replace(/\\"/g, '"').replace(/\\\\/g, '\\').trim() || null;
  const c = /"count":\s*(\d+)/.exec(preview);
  if (c) count = Number(c[1]);
  const t = /"topics":\s*\[((?:[^\]\\]|\\.)*)\]/.exec(preview);
  if (t) topics = [...t[1].matchAll(/"((?:[^"\\]|\\.)*)"/g)].map((x) => x[1]);
  if (sentiment === null && summary === null && count === null) return null;
  return { sentiment, summary, topics, count };
}

/** "bullish +0.4" / "bearish −0.6" / "neutral 0.0" / "not rated". */
export function sentimentLabel(sentiment: number | null | undefined): string {
  if (sentiment === null || sentiment === undefined || !Number.isFinite(sentiment)) return 'not rated';
  const v = Math.round(sentiment * 10) / 10;
  const word = v > 0.15 ? 'bullish' : v < -0.15 ? 'bearish' : 'neutral';
  const num = v < 0 ? `${MINUS}${Math.abs(v).toFixed(1)}` : v > 0 ? `+${v.toFixed(1)}` : '0.0';
  return `${word} ${num}`;
}

export function sentimentTone(sentiment: number | null | undefined): 'pos' | 'neg' | null {
  if (sentiment === null || sentiment === undefined || !Number.isFinite(sentiment)) return null;
  if (sentiment > 0.15) return 'pos';
  if (sentiment < -0.15) return 'neg';
  return null;
}

/** "every 60 s" / "every 5 min". */
export function cadenceLabel(everySeconds: number): string {
  if (!Number.isFinite(everySeconds) || everySeconds <= 0) return '';
  if (everySeconds < 120) return `every ${Math.round(everySeconds)} s`;
  if (everySeconds < 3600) return `every ${Math.round((everySeconds / 60) * 10) / 10} min`;
  return `every ${Math.round((everySeconds / 3600) * 10) / 10} h`;
}
