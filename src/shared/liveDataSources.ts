/**
 * SPEC-PHASE3.md §21 — extra data sources (`LiveConfig.dataSources`) and old data (`LiveConfig.history`) of LIVE runs:
 * limits, lenient sanitizers (shared by the server's validation and the web forms so both sides agree on the stored
 * shape), the key-less catalogue and the keyword suggestions for drafts. Pure helpers only — no I/O.
 */

import type { LiveDataSource, LiveHistorySource } from './reinforce';

export const DATA_SOURCE_LIMITS = {
  maxSources: 20,
  idChars: 40,
  labelChars: 80,
  urlChars: 2000,
  minEverySeconds: 5,
  maxEverySeconds: 86_400,
  jsonPathChars: 200,
  maxFields: 20,
  fieldChars: 60,
  minItems: 1,
  maxItems: 50,
  /** §22.3: an http source may keep up to this many array items (candles) instead of the default 20 */
  maxHttpItems: 120,
  defaultItems: 10,
  noteChars: 300,
  defaultEverySeconds: 60,
} as const;

export const HISTORY_LIMITS = {
  maxSources: 10,
  idChars: 40,
  pathChars: 1000,
  noteChars: 500,
} as const;

export const DATA_SOURCE_ID_RE = /^[A-Za-z][A-Za-z0-9_-]{0,39}$/;
export const DATA_SOURCE_KINDS: readonly LiveDataSource['kind'][] = ['http', 'rss'];

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function oneLine(value: unknown, max: number): string {
  const t = String(value ?? '')
    .replace(/\s+/g, ' ')
    .trim();
  return t.length <= max ? t : t.slice(0, max).trimEnd();
}

/** "Fear & Greed" → "fear_greed"; empty when nothing usable is left. */
export function slugifyDataSourceId(value: unknown, max = DATA_SOURCE_LIMITS.idChars): string {
  const slug = String(value ?? '')
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, '_')
    .replace(/^[^a-z]+/, '')
    .replace(/_+/g, '_')
    .replace(/[_-]+$/, '');
  return slug.slice(0, max);
}

export function isHttpUrl(value: unknown): value is string {
  if (typeof value !== 'string') return false;
  const t = value.trim();
  if (!/^https?:\/\//i.test(t)) return false;
  try {
    const u = new URL(t);
    return (u.protocol === 'http:' || u.protocol === 'https:') && !!u.hostname;
  } catch {
    return false;
  }
}

function clampNumber(value: unknown, min: number, max: number, fallback: number): number {
  const n = typeof value === 'string' && value.trim() ? Number(value) : value;
  if (typeof n !== 'number' || !Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, Math.round(n)));
}

function uniqueId(wanted: string, used: Set<string>): string {
  let id = wanted;
  if (used.has(id)) {
    let n = 2;
    while (used.has(`${wanted}_${n}`)) n++;
    id = `${wanted}_${n}`;
  }
  used.add(id);
  return id;
}

/**
 * Lenient normalization of a data source list: unusable rows (no http(s) URL, unknown kind) are dropped, numbers are
 * clamped, texts clipped, ids slugged and made unique. Every kept source has the full canonical shape (nulls for
 * unused options) so stored configs compare equal regardless of who wrote them. null / undefined / empty → null.
 */
export function sanitizeDataSources(input: unknown): LiveDataSource[] | null {
  if (input === null || input === undefined) return null;
  if (!Array.isArray(input)) return null;
  const used = new Set<string>();
  const out: LiveDataSource[] = [];
  input.forEach((raw, i) => {
    if (out.length >= DATA_SOURCE_LIMITS.maxSources) return;
    if (!isPlainObject(raw)) return;
    const url = typeof raw.url === 'string' ? raw.url.trim() : '';
    if (!isHttpUrl(url) || url.length > DATA_SOURCE_LIMITS.urlChars) return;
    const kindRaw = raw.kind === undefined || raw.kind === null || raw.kind === '' ? 'http' : raw.kind;
    if (kindRaw !== 'http' && kindRaw !== 'rss') return;
    const kind = kindRaw as LiveDataSource['kind'];
    const wanted = slugifyDataSourceId(raw.id) || slugifyDataSourceId(raw.label) || `source_${i + 1}`;
    const id = uniqueId(wanted, used);
    const label = oneLine(raw.label, DATA_SOURCE_LIMITS.labelChars) || id;
    const everySeconds = clampNumber(raw.everySeconds, DATA_SOURCE_LIMITS.minEverySeconds, DATA_SOURCE_LIMITS.maxEverySeconds, DATA_SOURCE_LIMITS.defaultEverySeconds);
    const jsonPath = kind === 'http' && typeof raw.jsonPath === 'string' ? oneLine(raw.jsonPath.replace(/\s+/g, ''), DATA_SOURCE_LIMITS.jsonPathChars) || null : null;
    let fields: string[] | null = null;
    if (kind === 'http' && Array.isArray(raw.fields)) {
      const list = raw.fields
        .filter((f): f is string => typeof f === 'string')
        .map((f) => oneLine(f, DATA_SOURCE_LIMITS.fieldChars))
        .filter(Boolean);
      fields = list.length ? [...new Set(list)].slice(0, DATA_SOURCE_LIMITS.maxFields) : null;
    }
    // rss: headlines kept (1–50); http (§22.3): array items kept per value (1–120, e.g. 60 candles) — null = the default 20
    const maxItems =
      raw.maxItems !== null && raw.maxItems !== undefined && raw.maxItems !== ''
        ? clampNumber(raw.maxItems, DATA_SOURCE_LIMITS.minItems, kind === 'rss' ? DATA_SOURCE_LIMITS.maxItems : DATA_SOURCE_LIMITS.maxHttpItems, DATA_SOURCE_LIMITS.defaultItems)
        : null;
    const sentiment = kind === 'rss' && raw.sentiment === true;
    const note = oneLine(raw.note, DATA_SOURCE_LIMITS.noteChars) || null;
    const enabled = raw.enabled !== false;
    out.push({ id, label, kind, url, everySeconds, jsonPath, fields, maxItems, sentiment, note, enabled });
  });
  return out.length ? out : null;
}

/** Strict check of one data source list for forms and REST input: the first problem, or null when all is well. */
export function dataSourcesProblem(input: unknown): string | null {
  if (input === null || input === undefined) return null;
  if (!Array.isArray(input)) return 'Data sources must be a list.';
  if (input.length > DATA_SOURCE_LIMITS.maxSources) return `At most ${DATA_SOURCE_LIMITS.maxSources} data sources are allowed.`;
  const ids = new Set<string>();
  for (let i = 0; i < input.length; i++) {
    const raw = input[i] as unknown;
    const n = i + 1;
    if (!isPlainObject(raw)) return `Data source ${n} must be an object.`;
    const id = typeof raw.id === 'string' ? raw.id.trim() : '';
    if (!id || !DATA_SOURCE_ID_RE.test(id)) return `Data source ${n}: the id must be a short slug (letters, digits, _ or -, at most ${DATA_SOURCE_LIMITS.idChars} characters), e.g. "binance_ticker".`;
    const key = id.toLowerCase();
    if (ids.has(key)) return `Data source ids must be unique ("${id}" appears twice).`;
    ids.add(key);
    if (raw.label !== undefined && raw.label !== null && (typeof raw.label !== 'string' || raw.label.trim().length > DATA_SOURCE_LIMITS.labelChars)) {
      return `Data source "${id}": the label must be text of at most ${DATA_SOURCE_LIMITS.labelChars} characters.`;
    }
    const kind = raw.kind === undefined || raw.kind === null || raw.kind === '' ? 'http' : raw.kind;
    if (kind !== 'http' && kind !== 'rss') return `Data source "${id}": the kind must be "http" or "rss".`;
    if (!isHttpUrl(raw.url)) return `Data source "${id}": the URL must start with http:// or https://.`;
    if ((raw.url as string).trim().length > DATA_SOURCE_LIMITS.urlChars) return `Data source "${id}": the URL is too long.`;
    if (raw.everySeconds !== undefined && raw.everySeconds !== null && raw.everySeconds !== '') {
      const every = typeof raw.everySeconds === 'string' ? Number(raw.everySeconds) : raw.everySeconds;
      if (typeof every !== 'number' || !Number.isFinite(every) || every < DATA_SOURCE_LIMITS.minEverySeconds || every > DATA_SOURCE_LIMITS.maxEverySeconds) {
        return `Data source "${id}": poll every ${DATA_SOURCE_LIMITS.minEverySeconds}–${DATA_SOURCE_LIMITS.maxEverySeconds} seconds.`;
      }
    }
    if (raw.jsonPath !== undefined && raw.jsonPath !== null) {
      if (typeof raw.jsonPath !== 'string' || raw.jsonPath.trim().length > DATA_SOURCE_LIMITS.jsonPathChars) return `Data source "${id}": the JSON path must be text of at most ${DATA_SOURCE_LIMITS.jsonPathChars} characters.`;
      if (/\s/.test(raw.jsonPath.trim())) return `Data source "${id}": the JSON path must not contain spaces (e.g. data.0).`;
    }
    if (raw.fields !== undefined && raw.fields !== null) {
      if (!Array.isArray(raw.fields) || raw.fields.some((f) => typeof f !== 'string')) return `Data source "${id}": fields must be a list of key names.`;
      if (raw.fields.length > DATA_SOURCE_LIMITS.maxFields) return `Data source "${id}": at most ${DATA_SOURCE_LIMITS.maxFields} fields.`;
      if (raw.fields.some((f: string) => f.trim().length > DATA_SOURCE_LIMITS.fieldChars)) return `Data source "${id}": a field name is too long (at most ${DATA_SOURCE_LIMITS.fieldChars} characters).`;
    }
    if (raw.maxItems !== undefined && raw.maxItems !== null && raw.maxItems !== '') {
      const items = typeof raw.maxItems === 'string' ? Number(raw.maxItems) : raw.maxItems;
      const itemsMax = raw.kind === 'rss' ? DATA_SOURCE_LIMITS.maxItems : DATA_SOURCE_LIMITS.maxHttpItems;
      if (typeof items !== 'number' || !Number.isInteger(items) || items < DATA_SOURCE_LIMITS.minItems || items > itemsMax) {
        return `Data source "${id}": keep ${DATA_SOURCE_LIMITS.minItems}–${itemsMax} items.`;
      }
    }
    if (raw.sentiment !== undefined && raw.sentiment !== null && typeof raw.sentiment !== 'boolean') return `Data source "${id}": sentiment must be true or false.`;
    if (raw.enabled !== undefined && raw.enabled !== null && typeof raw.enabled !== 'boolean') return `Data source "${id}": enabled must be true or false.`;
    if (raw.note !== undefined && raw.note !== null && (typeof raw.note !== 'string' || raw.note.trim().length > DATA_SOURCE_LIMITS.noteChars)) {
      return `Data source "${id}": the note must be text of at most ${DATA_SOURCE_LIMITS.noteChars} characters.`;
    }
  }
  return null;
}

/** Lenient normalization of the history list (§21.2): rows without a path are dropped; no file-system checks. */
export function sanitizeHistorySources(input: unknown): LiveHistorySource[] | null {
  if (input === null || input === undefined || !Array.isArray(input)) return null;
  const used = new Set<string>();
  const out: LiveHistorySource[] = [];
  input.forEach((raw, i) => {
    if (out.length >= HISTORY_LIMITS.maxSources) return;
    if (!isPlainObject(raw)) return;
    const path = typeof raw.path === 'string' ? raw.path.trim() : '';
    if (!path || path.length > HISTORY_LIMITS.pathChars) return;
    const wanted = slugifyDataSourceId(raw.id, HISTORY_LIMITS.idChars) || `history_${i + 1}`;
    const id = uniqueId(wanted, used);
    const note = oneLine(raw.note, HISTORY_LIMITS.noteChars) || null;
    out.push({ id, path, note });
  });
  return out.length ? out : null;
}

/** Strict check of the history list: the first problem, or null. */
export function historySourcesProblem(input: unknown): string | null {
  if (input === null || input === undefined) return null;
  if (!Array.isArray(input)) return 'Old data must be a list of folders or files.';
  if (input.length > HISTORY_LIMITS.maxSources) return `At most ${HISTORY_LIMITS.maxSources} old-data entries are allowed.`;
  const ids = new Set<string>();
  for (let i = 0; i < input.length; i++) {
    const raw = input[i] as unknown;
    const n = i + 1;
    if (!isPlainObject(raw)) return `Old data ${n} must be an object.`;
    const id = typeof raw.id === 'string' ? raw.id.trim() : '';
    if (!id || !DATA_SOURCE_ID_RE.test(id)) return `Old data ${n}: the id must be a short slug (letters, digits, _ or -), e.g. "july_rounds".`;
    const key = id.toLowerCase();
    if (ids.has(key)) return `Old data ids must be unique ("${id}" appears twice).`;
    ids.add(key);
    if (typeof raw.path !== 'string' || !raw.path.trim()) return `Old data "${id}": enter the folder or file of the old episodes.`;
    if (raw.path.trim().length > HISTORY_LIMITS.pathChars) return `Old data "${id}": the path is too long (at most ${HISTORY_LIMITS.pathChars} characters).`;
    if (raw.note !== undefined && raw.note !== null && (typeof raw.note !== 'string' || raw.note.trim().length > HISTORY_LIMITS.noteChars)) {
      return `Old data "${id}": the note must be text of at most ${HISTORY_LIMITS.noteChars} characters.`;
    }
  }
  return null;
}

// ───────────────────────────── catalogue ─────────────────────────────

export type CatalogueDataSource = LiveDataSource & { tags: string[] };

/**
 * Free, key-less sources. Every URL answered on 2026-10-07 from a test machine; Binance futures (fapi.binance.com,
 * funding rate / open interest) and Bybit refused the location (HTTP 451 / 403), so OKX provides those two.
 */
export const DATA_SOURCE_CATALOGUE: readonly CatalogueDataSource[] = [
  {
    id: 'binance_ticker',
    label: 'Binance BTC/USDT 24 h ticker',
    kind: 'http',
    url: 'https://data-api.binance.vision/api/v3/ticker/24hr?symbol=BTCUSDT',
    everySeconds: 60,
    jsonPath: null,
    fields: ['priceChangePercent', 'lastPrice', 'volume', 'quoteVolume', 'count'],
    maxItems: null,
    sentiment: false,
    note: 'BTC/USDT on Binance spot over the last 24 h: percent change, last price, base and quote volume, trade count',
    enabled: true,
    tags: ['crypto', 'bitcoin', 'price'],
  },
  {
    id: 'binance_klines_1m',
    label: 'Binance BTC/USDT 1-minute candles',
    kind: 'http',
    url: 'https://data-api.binance.vision/api/v3/klines?symbol=BTCUSDT&interval=1m&limit=60',
    everySeconds: 60,
    jsonPath: null,
    fields: null,
    maxItems: 60,
    sentiment: false,
    note: 'the last 60 one-minute candles (oldest first) as [open time, open, high, low, close, volume, close time, quote volume, trades, taker buy base volume, taker buy quote volume, ignore] — an hour of volatility and volume baseline for lc_features.regime',
    enabled: true,
    tags: ['crypto', 'bitcoin', 'candles'],
  },
  {
    id: 'okx_funding',
    label: 'OKX BTC perpetual funding rate',
    kind: 'http',
    url: 'https://www.okx.com/api/v5/public/funding-rate?instId=BTC-USDT-SWAP',
    everySeconds: 120,
    jsonPath: 'data.0',
    fields: ['fundingRate', 'nextFundingRate', 'fundingTime', 'nextFundingTime', 'premium'],
    maxItems: null,
    sentiment: false,
    note: 'funding rate of the BTC-USDT perpetual swap on OKX (positive = longs pay shorts, a crowded long side)',
    enabled: true,
    tags: ['crypto', 'bitcoin', 'funding', 'derivatives'],
  },
  {
    id: 'okx_open_interest',
    label: 'OKX BTC perpetual open interest',
    kind: 'http',
    url: 'https://www.okx.com/api/v5/public/open-interest?instId=BTC-USDT-SWAP',
    everySeconds: 120,
    jsonPath: 'data.0',
    fields: ['oi', 'oiCcy', 'oiUsd', 'ts'],
    maxItems: null,
    sentiment: false,
    note: 'open interest of the BTC-USDT perpetual swap on OKX (contracts, in BTC, in USD)',
    enabled: true,
    tags: ['crypto', 'bitcoin', 'open-interest', 'derivatives'],
  },
  {
    id: 'fear_greed',
    label: 'Crypto Fear & Greed index',
    kind: 'http',
    url: 'https://api.alternative.me/fng/?limit=1',
    everySeconds: 600,
    jsonPath: 'data.0',
    fields: ['value', 'value_classification'],
    maxItems: null,
    sentiment: false,
    note: 'Crypto Fear & Greed index (0 = extreme fear … 100 = extreme greed), updated once a day',
    enabled: true,
    tags: ['crypto', 'bitcoin', 'sentiment'],
  },
  {
    id: 'coinbase_spot',
    label: 'Coinbase BTC-USD spot',
    kind: 'http',
    url: 'https://api.coinbase.com/v2/prices/BTC-USD/spot',
    everySeconds: 30,
    jsonPath: 'data',
    fields: null,
    maxItems: null,
    sentiment: false,
    note: 'BTC-USD spot price on Coinbase — a second venue next to Binance',
    enabled: true,
    tags: ['crypto', 'bitcoin', 'price'],
  },
  {
    id: 'news',
    label: 'CoinDesk news',
    kind: 'rss',
    url: 'https://www.coindesk.com/arc/outboundfeeds/rss',
    everySeconds: 300,
    jsonPath: null,
    fields: null,
    maxItems: 10,
    sentiment: true,
    note: 'crypto news headlines rated by the judge model (−1 bearish … +1 bullish)',
    enabled: true,
    tags: ['crypto', 'bitcoin', 'news', 'trading'],
  },
  {
    id: 'news_google',
    label: 'Google News: bitcoin',
    kind: 'rss',
    url: 'https://news.google.com/rss/search?q=bitcoin&hl=en-US&gl=US&ceid=US:en',
    everySeconds: 300,
    jsonPath: null,
    fields: null,
    maxItems: 10,
    sentiment: true,
    note: 'Google News headlines for "bitcoin" rated by the judge model (−1 bearish … +1 bullish)',
    enabled: true,
    tags: ['crypto', 'bitcoin', 'news'],
  },
];

export function catalogueEntry(id: string): CatalogueDataSource | null {
  return DATA_SOURCE_CATALOGUE.find((s) => s.id === id) ?? null;
}

/** A plain LiveDataSource copy of a catalogue entry (without the tags). */
export function fromCatalogue(entry: CatalogueDataSource): LiveDataSource {
  const { tags: _tags, ...source } = entry;
  return { ...source, fields: source.fields ? [...source.fields] : null };
}

export const CRYPTO_WORDS_RE = /\b(bitcoin|btc|crypto|cryptocurrency|polymarket|ethereum|eth|solana|sol|altcoins?|binance|coinbase|stablecoins?)\b/i;
const STOCK_WORDS_RE = /\b(stocks?|equit(?:y|ies)|shares?|nasdaq|s&p|sp500|dow|etfs?)\b/i;
const TRADING_WORDS_RE = /\b(trad(?:e|es|ing|er)|bet|bets|betting|markets?|price|prices|buy|sell|position|positions|order|orders|profit|wager)\b/i;

export function mentionsCrypto(text: string): boolean {
  return CRYPTO_WORDS_RE.test(text);
}

/**
 * Sources a draft should start with, by keyword: bitcoin / btc / crypto / polymarket → the crypto set; stocks / equity →
 * none for now; any trading word → at least the news feed.
 */
export function suggestDataSources(objective: string, feedDescription: string): LiveDataSource[] {
  const text = `${objective}\n${feedDescription}`;
  const picked: LiveDataSource[] = [];
  const add = (entry: CatalogueDataSource) => {
    if (!picked.some((s) => s.id === entry.id)) picked.push(fromCatalogue(entry));
  };
  if (mentionsCrypto(text)) {
    for (const entry of DATA_SOURCE_CATALOGUE) if (entry.tags.includes('crypto')) add(entry);
  } else if (STOCK_WORDS_RE.test(text)) {
    // no key-less equity sources yet
  }
  if (TRADING_WORDS_RE.test(text)) {
    const news = catalogueEntry('news');
    if (news) add(news);
  }
  return picked;
}

/** "Binance BTC/USDT 24 h ticker, CoinDesk news (rated by the judge model)" — for draft replies and summaries. */
export function describeDataSourceList(sources: readonly LiveDataSource[] | null | undefined, max = 8): string {
  const list = (sources ?? []).filter((s) => s.enabled !== false);
  if (!list.length) return 'none';
  const names = list.slice(0, max).map((s) => `${s.label || s.id}${s.kind === 'rss' && s.sentiment ? ' (rated by the judge model)' : ''}`);
  const more = list.length > max ? ` and ${list.length - max} more` : '';
  return `${names.join(', ')}${more}`;
}
