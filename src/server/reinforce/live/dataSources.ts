import type { LiveDataSource, LiveDataSourceState } from '../../../shared/reinforce';
import {
  DATA_SOURCE_CATALOGUE,
  DATA_SOURCE_LIMITS,
  catalogueEntry,
  dataSourcesProblem,
  describeDataSourceList,
  fromCatalogue,
  historySourcesProblem,
  mentionsCrypto,
  sanitizeDataSources,
  sanitizeHistorySources,
  suggestDataSources,
  type CatalogueDataSource,
} from '../../../shared/liveDataSources';
import type { OllamaClient } from '../../ollama/types';
import { callModelJson, isAbortLike } from '../llm';

/**
 * SPEC-PHASE3.md §21.1 — extra data sources of a LIVE run. {@link DataSourcePoller} polls every enabled source on its
 * own cadence (back-off 2 s → 60 s on errors, 15 s request timeout, the source list re-read at every tick so edits of
 * the HOT field take effect without a restart); {@link withContext} merges the latest values into an observation under
 * `context.<id>` / `context.<id>_at`. RSS sources keep the newest headlines; with `sentiment` the judge model rates
 * them once per poll (−1 … 1) and writes a one-line summary.
 */

export {
  DATA_SOURCE_CATALOGUE,
  DATA_SOURCE_LIMITS,
  catalogueEntry,
  dataSourcesProblem,
  describeDataSourceList,
  fromCatalogue,
  historySourcesProblem,
  mentionsCrypto,
  sanitizeDataSources,
  sanitizeHistorySources,
  suggestDataSources,
  type CatalogueDataSource,
};

export const DATA_SOURCE_DEFAULTS = {
  tickMs: 1000,
  backoffMinMs: 2000,
  backoffMaxMs: 60_000,
  requestTimeoutMs: 15_000,
  /** JSON size of one kept http value */
  maxValueChars: 4096,
  /** a non-JSON body is kept as text up to this many characters */
  maxTextChars: 1024,
  maxErrorChars: 200,
  maxPreviewChars: 300,
  maxSummaryChars: 160,
  maxTopics: 5,
} as const;

const USER_AGENT = 'Mozilla/5.0 (compatible; SomnusAIDevTool/1.0; +live data source)';

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function clip(text: string, max: number): string {
  const t = text.replace(/\s+/g, ' ').trim();
  return t.length <= max ? t : `${t.slice(0, max - 1)}…`;
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function stableJson(value: unknown): string {
  try {
    return JSON.stringify(value) ?? 'null';
  } catch {
    return String(value);
  }
}

// ───────────────────────────── values ─────────────────────────────

/** `a.b[0].c` / `a.b.0.c` → the value, or undefined when a segment is missing. */
export function pickPath(value: unknown, jsonPath: string | null | undefined): unknown {
  if (!jsonPath) return value;
  const segments = jsonPath
    .replace(/\[(\d+)\]/g, '.$1')
    .split('.')
    .map((s) => s.trim())
    .filter(Boolean);
  let current: unknown = value;
  for (const seg of segments) {
    if (current === null || current === undefined) return undefined;
    if (Array.isArray(current) && /^\d+$/.test(seg)) current = current[Number(seg)];
    else if (typeof current === 'object') current = (current as Record<string, unknown>)[seg];
    else return undefined;
  }
  return current;
}

/** Keeps only `fields` of a plain object (or of every object in an array); other values pass through. */
export function keepFields(value: unknown, fields: readonly string[] | null | undefined): unknown {
  if (!fields?.length) return value;
  const pick = (obj: Record<string, unknown>) => {
    const out: Record<string, unknown> = {};
    for (const f of fields) if (f in obj) out[f] = obj[f];
    return out;
  };
  if (isPlainObject(value)) return pick(value);
  if (Array.isArray(value)) return value.map((v) => (isPlainObject(v) ? pick(v) : v));
  return value;
}

function shrink(value: unknown, maxItems: number, maxString: number, depth = 0): unknown {
  if (typeof value === 'string') return value.length > maxString ? `${value.slice(0, maxString - 1)}…` : value;
  if (depth > 6) return Array.isArray(value) || isPlainObject(value) ? '…' : value;
  if (Array.isArray(value)) return value.slice(0, maxItems).map((v) => shrink(v, maxItems, maxString, depth + 1));
  if (isPlainObject(value)) {
    const out: Record<string, unknown> = {};
    let n = 0;
    for (const [k, v] of Object.entries(value)) {
      if (n++ >= 60) break;
      out[k] = shrink(v, maxItems, maxString, depth + 1);
    }
    return out;
  }
  return value;
}

/**
 * Caps a kept value at ~`maxChars` of JSON: arrays beyond 20 items and long strings are dropped first, then the caps
 * tighten; a value that still does not fit becomes a clipped JSON string.
 */
export function capValue(value: unknown, maxChars: number = DATA_SOURCE_DEFAULTS.maxValueChars, maxItems: number | null = null): unknown {
  // §22.3: a source may ask for a specific number of array items (e.g. 60 candles); the JSON budget grows with them
  const first = maxItems !== null && maxItems >= 1 ? maxItems : 20;
  if (first > 20) maxChars = Math.max(maxChars, first * 260);
  for (const [items, str] of [
    [first, 400],
    [first, 200],
    [Math.min(10, first), 120],
    [5, 80],
    [2, 40],
  ] as const) {
    const v = shrink(value, items, str);
    if (stableJson(v).length <= maxChars) return v;
  }
  return clip(stableJson(shrink(value, 2, 40)), maxChars);
}

/** The observation with `context` = latest values merged in (unchanged when there is nothing to add). */
export function withContext(observation: unknown, latest: Record<string, unknown>): unknown {
  if (!latest || Object.keys(latest).length === 0) return observation;
  if (isPlainObject(observation)) {
    const existing = isPlainObject(observation.context) ? observation.context : {};
    return { ...observation, context: { ...existing, ...latest } };
  }
  return { value: observation, context: { ...latest } };
}

// ───────────────────────────── RSS / Atom ─────────────────────────────

export interface FeedHeadline {
  title: string;
  /** ISO time of the item (null when the feed gives none) */
  at: string | null;
  source: string;
}

const ENTITIES: Record<string, string> = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ' };

export function decodeXmlText(raw: string): string {
  let t = raw.trim();
  const cdata = /^<!\[CDATA\[([\s\S]*?)\]\]>$/.exec(t);
  if (cdata) t = cdata[1];
  t = t.replace(/<!\[CDATA\[([\s\S]*?)\]\]>/g, '$1').replace(/<[^>]+>/g, ' ');
  t = t.replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/gi, (m, code: string) => {
    if (code[0] === '#') {
      const n = code[1].toLowerCase() === 'x' ? parseInt(code.slice(2), 16) : parseInt(code.slice(1), 10);
      return Number.isFinite(n) && n > 0 && n < 0x110000 ? String.fromCodePoint(n) : m;
    }
    return ENTITIES[code.toLowerCase()] ?? m;
  });
  // titles often carry entity-encoded markup ("&lt;b&gt;…&lt;/b&gt;"): strip what looks like a tag after decoding
  t = t.replace(/<\/?[a-z][^<>]*>/gi, ' ');
  return t.replace(/\s+/g, ' ').trim();
}

function tagText(block: string, tag: string): string | null {
  const re = new RegExp(`<${tag}(?:\\s[^>]*)?>([\\s\\S]*?)<\\/${tag}\\s*>`, 'i');
  const m = re.exec(block);
  return m ? decodeXmlText(m[1]) : null;
}

function hostOf(url: string): string {
  try {
    return new URL(url).hostname.replace(/^www\./, '');
  } catch {
    return 'feed';
  }
}

/** RSS 2.0 / Atom → newest-first headlines (a small regex parser; no dependency). Throws when nothing feed-like is found. */
export function parseFeedXml(xml: string, feedUrl: string, maxItems: number = DATA_SOURCE_LIMITS.defaultItems): { title: string; headlines: FeedHeadline[] } {
  const text = xml.replace(/^﻿/, '');
  const itemRe = /<(item|entry)(?:\s[^>]*)?>([\s\S]*?)<\/\1\s*>/gi;
  const items: string[] = [];
  let m: RegExpExecArray | null;
  while ((m = itemRe.exec(text)) !== null) items.push(m[2]);
  const headIndex = text.search(/<(item|entry)(?:\s[^>]*)?>/i);
  const head = headIndex >= 0 ? text.slice(0, headIndex) : text;
  const feedTitle = tagText(head, 'title') || hostOf(feedUrl);
  if (!items.length && !/<(rss|feed|rdf:RDF)\b/i.test(text)) throw new Error(`the response is not an RSS or Atom feed: ${clip(text, 120)}`);
  const headlines: { h: FeedHeadline; ts: number; order: number }[] = [];
  items.forEach((block, order) => {
    const title = tagText(block, 'title');
    if (!title) return;
    const when = tagText(block, 'pubDate') ?? tagText(block, 'published') ?? tagText(block, 'updated') ?? tagText(block, 'dc:date');
    const date = when ? new Date(when) : null;
    const valid = !!date && Number.isFinite(date.getTime());
    let source: string | null = null;
    const src = /<source(?:\s[^>]*)?>([\s\S]*?)<\/source\s*>/i.exec(block);
    if (src) source = tagText(src[1], 'title') ?? decodeXmlText(src[1]);
    headlines.push({ h: { title: clip(title, 200), at: valid ? date!.toISOString() : null, source: clip(source || feedTitle, 80) }, ts: valid ? date!.getTime() : 0, order });
  });
  headlines.sort((a, b) => b.ts - a.ts || a.order - b.order);
  return { title: feedTitle, headlines: headlines.slice(0, Math.max(1, maxItems)).map((x) => x.h) };
}

// ───────────────────────────── sentiment ─────────────────────────────

export interface HeadlineSentiment {
  /** −1 bearish … +1 bullish */
  sentiment: number;
  summary: string;
  topics: string[];
}

const SENTIMENT_SCHEMA = {
  type: 'object',
  properties: {
    sentiment: { type: 'number' },
    summary: { type: 'string' },
    topics: { type: 'array', items: { type: 'string' } },
  },
  required: ['sentiment', 'summary', 'topics'],
} as const;

export function parseSentimentReply(value: unknown): HeadlineSentiment {
  if (!isPlainObject(value)) throw new Error('the reply must be a JSON object');
  const raw = typeof value.sentiment === 'string' ? Number(value.sentiment) : value.sentiment;
  if (typeof raw !== 'number' || !Number.isFinite(raw)) throw new Error('"sentiment" must be a number between -1 and 1');
  const sentiment = Math.round(Math.min(1, Math.max(-1, raw)) * 100) / 100;
  const summary = typeof value.summary === 'string' ? clip(value.summary, DATA_SOURCE_DEFAULTS.maxSummaryChars) : '';
  if (!summary) throw new Error('"summary" (one short sentence) is required');
  const topics = Array.isArray(value.topics)
    ? value.topics
        .filter((t): t is string => typeof t === 'string' && !!t.trim())
        .map((t) => clip(t, 40))
        .slice(0, DATA_SOURCE_DEFAULTS.maxTopics)
    : [];
  return { sentiment, summary, topics };
}

export function buildSentimentPrompt(label: string, headlines: readonly FeedHeadline[]): { system: string; user: string } {
  return {
    system:
      'You rate news headlines for a trading policy. Reply with ONLY one JSON object: {"sentiment": number from -1 (clearly bearish for the asset / market in question) to 1 (clearly bullish), 0 = neutral or mixed; "summary": one plain sentence of at most 160 characters saying what the headlines are about and which way they lean; "topics": up to 5 short topic words}. No explanations.',
    user: `Source: ${label}\nHeadlines (newest first):\n${headlines.map((h, i) => `${i + 1}. ${h.title}${h.source ? ` — ${h.source}` : ''}${h.at ? ` (${h.at})` : ''}`).join('\n')}`,
  };
}

// ───────────────────────────── the poller ─────────────────────────────

export interface DataSourcePollerDeps {
  getSources: () => LiveDataSource[] | null | undefined;
  /** judge model for `sentiment` sources (none → headlines only) */
  ollama?: OllamaClient | null;
  model?: string | null;
  keepAlive?: string | null;
  signal?: AbortSignal;
  /** called after every finished poll with the state of all sources */
  onState?: (states: LiveDataSourceState[]) => void;
  fetchImpl?: typeof fetch;
  now?: () => number;
  tickMs?: number;
  backoffMinMs?: number;
  backoffMaxMs?: number;
  requestTimeoutMs?: number;
}

interface SourceRecord {
  source: LiveDataSource;
  /** the identity the record was polled with — a change of it clears the value */
  key: string;
  value: unknown;
  at: number | null;
  status: LiveDataSourceState['status'];
  error: string | null;
  nextAt: number;
  backoff: number;
  inFlight: Promise<void> | null;
  /** rss: the headline titles of the last rated poll and the rating (reused while the headlines do not change) */
  ratedKey: string | null;
  rated: HeadlineSentiment | null;
}

function identityOf(s: LiveDataSource): string {
  return stableJson([s.kind, s.url, s.jsonPath ?? null, s.fields ?? null, s.maxItems ?? null, s.sentiment === true]);
}

export class DataSourcePoller {
  private readonly records = new Map<string, SourceRecord>();
  private timer: NodeJS.Timeout | null = null;
  private stopped = false;
  private readonly abort = new AbortController();
  private readonly fetchImpl: typeof fetch;
  private readonly now: () => number;
  private readonly tickMs: number;
  private readonly backoffMinMs: number;
  private readonly backoffMaxMs: number;
  private readonly requestTimeoutMs: number;

  constructor(private readonly deps: DataSourcePollerDeps) {
    this.fetchImpl = deps.fetchImpl ?? ((input, init) => fetch(input, init));
    this.now = deps.now ?? Date.now;
    this.tickMs = Math.max(10, deps.tickMs ?? DATA_SOURCE_DEFAULTS.tickMs);
    this.backoffMinMs = deps.backoffMinMs ?? DATA_SOURCE_DEFAULTS.backoffMinMs;
    this.backoffMaxMs = deps.backoffMaxMs ?? DATA_SOURCE_DEFAULTS.backoffMaxMs;
    this.requestTimeoutMs = deps.requestTimeoutMs ?? DATA_SOURCE_DEFAULTS.requestTimeoutMs;
    deps.signal?.addEventListener('abort', () => void this.stop(), { once: true });
  }

  /** Starts ticking: every enabled source is polled right away, then on its own cadence. */
  start(): void {
    if (this.timer || this.stopped) return;
    this.reload();
    this.timer = setInterval(() => this.tick(), this.tickMs);
    this.timer.unref?.();
    this.tick();
  }

  /** Stops ticking, aborts requests in flight and waits for them to settle. */
  async stop(): Promise<void> {
    this.stopped = true;
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
    this.abort.abort();
    await Promise.allSettled([...this.records.values()].map((r) => r.inFlight ?? Promise.resolve()));
  }

  /** `{ [id]: value, [id + '_at']: epoch ms }` for every enabled source that has a value. */
  latest(): Record<string, unknown> {
    const out: Record<string, unknown> = {};
    for (const r of this.records.values()) {
      if (r.source.enabled === false || r.value === undefined || r.at === null) continue;
      out[r.source.id] = r.value;
      out[`${r.source.id}_at`] = r.at;
    }
    return out;
  }

  states(): LiveDataSourceState[] {
    return [...this.records.values()].map((r) => ({
      id: r.source.id,
      status: r.status,
      lastAt: r.at,
      error: r.error,
      preview: r.value === undefined ? null : previewOf(r.source, r.value),
    }));
  }

  /** Polls one source (or every enabled one) now, regardless of the schedule, and waits for the result. */
  async pollOnce(id?: string): Promise<void> {
    this.reload();
    const targets = [...this.records.values()].filter((r) => (id ? r.source.id === id : r.source.enabled !== false));
    await Promise.all(targets.map((r) => (r.inFlight ? r.inFlight : this.poll(r))));
  }

  /** Re-reads the source list: new ids are added (polled at the next tick), removed ones dropped, changed ones reset. */
  private reload(): void {
    const sources = (this.deps.getSources() ?? []).filter((s) => s && typeof s.id === 'string' && s.id);
    const seen = new Set<string>();
    const now = this.now();
    for (const source of sources) {
      if (seen.has(source.id)) continue;
      seen.add(source.id);
      const key = identityOf(source);
      const existing = this.records.get(source.id);
      if (!existing) {
        this.records.set(source.id, { source, key, value: undefined, at: null, status: 'idle', error: null, nextAt: now, backoff: 0, inFlight: null, ratedKey: null, rated: null });
        continue;
      }
      const wasEnabled = existing.source.enabled !== false;
      const cadenceChanged = existing.source.everySeconds !== source.everySeconds;
      existing.source = source;
      if (existing.key !== key) {
        // a different request: the old value no longer belongs to this id
        existing.key = key;
        existing.value = undefined;
        existing.at = null;
        existing.status = 'idle';
        existing.error = null;
        existing.backoff = 0;
        existing.nextAt = now;
        existing.ratedKey = null;
        existing.rated = null;
      } else if (cadenceChanged && existing.at !== null && existing.status !== 'error') {
        existing.nextAt = Math.min(existing.nextAt, existing.at + everyMs(source));
      }
      if (!wasEnabled && source.enabled !== false) existing.nextAt = now;
      if (source.enabled === false) {
        existing.status = 'idle';
        existing.error = null;
      }
    }
    for (const id of [...this.records.keys()]) if (!seen.has(id)) this.records.delete(id);
  }

  private tick(): void {
    if (this.stopped) return;
    this.reload();
    const now = this.now();
    for (const r of this.records.values()) {
      if (r.source.enabled === false || r.inFlight || r.nextAt > now) continue;
      void this.poll(r);
    }
  }

  private poll(r: SourceRecord): Promise<void> {
    if (this.stopped) return Promise.resolve();
    const run = (async () => {
      const source = r.source;
      const key = r.key;
      try {
        const value = await this.fetchValue(source, r);
        // a source edited meanwhile (other URL / path / fields) gets a fresh poll instead of this result
        if (this.stopped || this.records.get(source.id) !== r || r.key !== key) return;
        r.value = value;
        r.at = this.now();
        r.status = 'ok';
        r.error = null;
        r.backoff = 0;
        r.nextAt = r.at + everyMs(source);
      } catch (err) {
        if (this.stopped || this.records.get(source.id) !== r) return;
        r.status = 'error';
        r.error = clip(errorText(err), DATA_SOURCE_DEFAULTS.maxErrorChars);
        r.backoff = r.backoff ? Math.min(this.backoffMaxMs, r.backoff * 2) : this.backoffMinMs;
        r.nextAt = this.now() + Math.min(r.backoff, everyMs(source));
      }
      this.deps.onState?.(this.states());
    })();
    const tracked: Promise<void> = run.finally(() => {
      if (r.inFlight === tracked) r.inFlight = null;
    });
    r.inFlight = tracked;
    return tracked;
  }

  private async request(url: string, accept: string): Promise<{ status: number; text: string }> {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), this.requestTimeoutMs);
    const onAbort = () => controller.abort();
    this.abort.signal.addEventListener('abort', onAbort, { once: true });
    try {
      const res = await this.fetchImpl(url, {
        method: 'GET',
        headers: { Accept: accept, 'User-Agent': USER_AGENT },
        redirect: 'follow',
        signal: controller.signal,
      });
      const text = await res.text();
      return { status: res.status, text };
    } catch (err) {
      if ((err as Error)?.name === 'AbortError' || isAbortLike(err)) {
        throw new Error(this.abort.signal.aborted ? 'stopped' : `the request timed out after ${Math.round(this.requestTimeoutMs / 1000)} s`);
      }
      throw new Error(errorText(err));
    } finally {
      clearTimeout(timeout);
      this.abort.signal.removeEventListener('abort', onAbort);
    }
  }

  private async fetchValue(source: LiveDataSource, r: SourceRecord): Promise<unknown> {
    if (source.kind === 'rss') return this.fetchFeed(source, r);
    const { status, text } = await this.request(source.url, 'application/json, text/plain;q=0.8, */*;q=0.5');
    if (status < 200 || status >= 300) throw new Error(`HTTP ${status}${text.trim() ? `: ${clip(text, 160)}` : ''}`);
    let body: unknown;
    try {
      body = JSON.parse(text.replace(/^﻿/, ''));
    } catch {
      const t = text.trim();
      if (!t) throw new Error('the response was empty');
      return t.length > DATA_SOURCE_DEFAULTS.maxTextChars ? `${t.slice(0, DATA_SOURCE_DEFAULTS.maxTextChars - 1)}…` : t;
    }
    const picked = pickPath(body, source.jsonPath);
    if (picked === undefined) throw new Error(`"${source.jsonPath}" was not found in the response`);
    return capValue(keepFields(picked, source.fields), DATA_SOURCE_DEFAULTS.maxValueChars, source.maxItems ?? null);
  }

  private async fetchFeed(source: LiveDataSource, r: SourceRecord): Promise<unknown> {
    const { status, text } = await this.request(source.url, 'application/rss+xml, application/atom+xml, application/xml;q=0.9, text/xml;q=0.9, */*;q=0.5');
    if (status < 200 || status >= 300) throw new Error(`HTTP ${status}${text.trim() ? `: ${clip(text, 160)}` : ''}`);
    const maxItems = Math.min(DATA_SOURCE_LIMITS.maxItems, Math.max(1, Math.floor(source.maxItems ?? DATA_SOURCE_LIMITS.defaultItems)));
    const parsed = parseFeedXml(text, source.url, maxItems);
    const value: Record<string, unknown> = { headlines: parsed.headlines, fetchedAt: new Date(this.now()).toISOString() };
    if (!source.sentiment) return value;
    const model = this.deps.model?.trim();
    if (!this.deps.ollama || !model) {
      value.sentiment = null;
      value.summary = null;
      value.topics = [];
      value.sentimentError = 'no judge model is available';
      return value;
    }
    if (!parsed.headlines.length) {
      value.sentiment = null;
      value.summary = null;
      value.topics = [];
      return value;
    }
    const ratedKey = parsed.headlines.map((h) => h.title).join('\n');
    if (r.rated && r.ratedKey === ratedKey) {
      // the same headlines as last time: the rating still holds — no second model call
      Object.assign(value, r.rated);
      return value;
    }
    const prompt = buildSentimentPrompt(source.label || source.id, parsed.headlines);
    try {
      const rated = await callModelJson<HeadlineSentiment>({
        ollama: this.deps.ollama,
        model,
        system: prompt.system,
        user: prompt.user,
        schema: SENTIMENT_SCHEMA as unknown as Record<string, unknown>,
        validate: parseSentimentReply,
        signal: this.abort.signal,
        keepAlive: this.deps.keepAlive ?? undefined,
        numCtx: 8192,
        temperature: 0.1,
        numPredict: 400,
      });
      r.rated = rated;
      r.ratedKey = ratedKey;
      Object.assign(value, rated);
    } catch (err) {
      if (this.abort.signal.aborted) throw new Error('stopped');
      value.sentiment = null;
      value.summary = null;
      value.topics = [];
      value.sentimentError = clip(errorText(err), 160);
    }
    return value;
  }
}

function everyMs(source: LiveDataSource): number {
  const s = typeof source.everySeconds === 'number' && Number.isFinite(source.everySeconds) ? source.everySeconds : DATA_SOURCE_LIMITS.defaultEverySeconds;
  return Math.max(DATA_SOURCE_LIMITS.minEverySeconds, s) * 1000;
}

/**
 * ≤ 300 characters of the latest value. RSS values put the rating first (`{"sentiment":…,"summary":…,…}`) so the
 * dashboard can read it even when the headlines are cut off.
 */
export function previewOf(source: Pick<LiveDataSource, 'kind'>, value: unknown): string {
  let shown: unknown = value;
  if (source.kind === 'rss' && isPlainObject(value)) {
    const headlines = Array.isArray(value.headlines) ? value.headlines : [];
    shown = {
      ...(value.sentiment !== undefined ? { sentiment: value.sentiment } : {}),
      ...(value.summary !== undefined ? { summary: value.summary } : {}),
      ...(Array.isArray(value.topics) ? { topics: value.topics } : {}),
      ...(typeof value.sentimentError === 'string' ? { sentimentError: value.sentimentError } : {}),
      count: headlines.length,
      headlines: headlines.slice(0, 3).map((h) => (isPlainObject(h) ? h.title : h)),
    };
  }
  const text = typeof shown === 'string' ? shown : stableJson(shown);
  return clip(text, DATA_SOURCE_DEFAULTS.maxPreviewChars);
}

/** Stored `live.dataSourceStates` (best effort; invalid rows dropped). */
export function sanitizeDataSourceStates(raw: unknown): LiveDataSourceState[] | null {
  if (!Array.isArray(raw)) return null;
  const out: LiveDataSourceState[] = [];
  const seen = new Set<string>();
  for (const row of raw) {
    if (!isPlainObject(row) || typeof row.id !== 'string' || !row.id.trim() || seen.has(row.id)) continue;
    seen.add(row.id);
    out.push({
      id: row.id,
      status: row.status === 'ok' || row.status === 'error' ? row.status : 'idle',
      lastAt: typeof row.lastAt === 'number' && Number.isFinite(row.lastAt) ? row.lastAt : null,
      error: typeof row.error === 'string' && row.error ? clip(row.error, DATA_SOURCE_DEFAULTS.maxErrorChars) : null,
      preview: typeof row.preview === 'string' && row.preview ? clip(row.preview, DATA_SOURCE_DEFAULTS.maxPreviewChars) : null,
    });
    if (out.length >= DATA_SOURCE_LIMITS.maxSources) break;
  }
  return out.length ? out : null;
}
