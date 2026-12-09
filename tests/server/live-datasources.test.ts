import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type { LiveConfig, LiveDataSource, LiveDataSourceState } from '../../src/shared/reinforce';
import { HOT_LIVE_FIELDS } from '../../src/shared/reinforceThread';
import { defaultSettings } from '../../src/server/config';
import type { OllamaChatRequest, OllamaChatResult, OllamaClient } from '../../src/server/ollama/types';
import { composeDraftReply, draftRun } from '../../src/server/reinforce/coordinator';
import {
  normalizeLiveConfig as engineNormalizeLiveConfig,
  sanitizeStoredLiveConfig as engineSanitizeStoredLiveConfig,
  sanitizeStoredLiveState,
} from '../../src/server/reinforce/live/config';
import {
  DATA_SOURCE_CATALOGUE,
  DataSourcePoller,
  buildSentimentPrompt,
  capValue,
  dataSourcesProblem,
  historySourcesProblem,
  keepFields,
  parseFeedXml,
  parseSentimentReply,
  pickPath,
  previewOf,
  sanitizeDataSourceStates,
  sanitizeDataSources,
  sanitizeHistorySources,
  suggestDataSources,
  withContext,
} from '../../src/server/reinforce/live/dataSources';
import { CONFIG_FIELD_LABELS, LIVE_KEYS } from '../../src/server/reinforce/thread';
import { normalizeLiveConfig, sanitizeStoredLiveConfig } from '../../src/server/reinforce/validate';

/**
 * SPEC-PHASE3.md §21.1 — extra data sources: the poller against local port-0 servers (JSON with jsonPath / fields, a
 * text body, RSS and Atom feeds, a failing source with back-off, a hot-reloaded list, the sentiment call with a fake
 * judge model), withContext, the catalogue / suggestions and the config validation on both validators.
 */

// ───────────────────────────── local servers ─────────────────────────────

interface TestServer {
  origin: string;
  hits: Record<string, number>;
  close(): Promise<void>;
}

const RSS_XML = `<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:dc="http://purl.org/dc/elements/1.1/"><channel>
<title>Test Desk News</title><link>https://news.example.com</link>
<item><title><![CDATA[Bitcoin slips 3% as ETF outflows &amp; rate fears weigh]]></title><pubDate>Tue, 07 Oct 2026 08:00:00 GMT</pubDate><source url="https://a.example">Alpha Wire</source></item>
<item><title>Miners add capacity &#8212; hash rate at record</title><pubDate>Tue, 07 Oct 2026 09:30:00 GMT</pubDate></item>
<item><title>Exchange lists new &lt;strong&gt;perpetual&lt;/strong&gt; contract</title><pubDate>Mon, 06 Oct 2026 22:00:00 GMT</pubDate></item>
<item><description>no title here</description></item>
</channel></rss>`;

const ATOM_XML = `<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom"><title>Atom Desk</title>
<entry><title type="html">Older entry</title><updated>2026-10-06T10:00:00Z</updated><source><title>Src One</title></source></entry>
<entry><title>Newer entry</title><published>2026-10-07T10:00:00Z</published></entry>
</feed>`;

let server: TestServer;
let failuresLeft = 2;
const slowResponses = new Set<http.ServerResponse>();

async function startServer(): Promise<TestServer> {
  const hits: Record<string, number> = {};
  const srv = http.createServer((req, res) => {
    const url = new URL(req.url ?? '/', 'http://localhost');
    hits[url.pathname] = (hits[url.pathname] ?? 0) + 1;
    const json = (status: number, body: unknown) => {
      res.writeHead(status, { 'content-type': 'application/json' });
      res.end(JSON.stringify(body));
    };
    switch (url.pathname) {
      case '/ticker':
        return json(200, {
          data: [{ lastPrice: '83776.00', priceChangePercent: '-2.593', volume: '12345.6', ignored: 'x'.repeat(5000), nested: { deep: true } }],
          meta: { served: hits['/ticker'] },
        });
      case '/big':
        return json(200, { rows: Array.from({ length: 200 }, (_, i) => ({ i, text: 'y'.repeat(300) })) });
      case '/text':
        res.writeHead(200, { 'content-type': 'text/plain' });
        return res.end(`  plain ${'t'.repeat(2000)}  `);
      case '/rss':
        res.writeHead(200, { 'content-type': 'application/rss+xml' });
        return res.end(RSS_XML);
      case '/atom':
        res.writeHead(200, { 'content-type': 'application/atom+xml' });
        return res.end(ATOM_XML);
      case '/flaky':
        if (failuresLeft > 0) {
          failuresLeft--;
          return json(503, { error: 'try later' });
        }
        return json(200, { ok: true, hit: hits['/flaky'] });
      case '/missing':
        return json(404, { error: 'nope' });
      case '/slow':
        slowResponses.add(res);
        return; // never answers until the test ends
      default:
        return json(404, {});
    }
  });
  await new Promise<void>((resolve) => srv.listen(0, '127.0.0.1', resolve));
  const { port } = srv.address() as AddressInfo;
  return {
    origin: `http://127.0.0.1:${port}`,
    hits,
    close: () =>
      new Promise<void>((resolve) => {
        for (const res of slowResponses) res.destroy();
        srv.closeAllConnections?.();
        srv.close(() => resolve());
      }),
  };
}

beforeAll(async () => {
  server = await startServer();
});

afterAll(async () => {
  await server.close();
});

function src(over: Partial<LiveDataSource> & { id: string; url: string }): LiveDataSource {
  return { label: over.id, kind: 'http', everySeconds: 60, jsonPath: null, fields: null, maxItems: null, sentiment: false, note: null, enabled: true, ...over };
}

async function waitFor(check: () => boolean, timeoutMs = 4000): Promise<void> {
  const until = Date.now() + timeoutMs;
  while (Date.now() < until) {
    if (check()) return;
    await new Promise((r) => setTimeout(r, 10));
  }
  throw new Error('condition not met in time');
}

/** A judge model fake: answers every chat with the scripted content (or throws). */
function fakeOllama(reply: (req: OllamaChatRequest) => string | Error): { client: OllamaClient; calls: OllamaChatRequest[] } {
  const calls: OllamaChatRequest[] = [];
  const client = {
    baseUrl: 'http://fake',
    version: async () => '0.0.0',
    listModels: async () => [],
    getModel: async () => null,
    chatStream: async function* () {},
    chat: async (req: OllamaChatRequest): Promise<OllamaChatResult> => {
      calls.push(req);
      const out = reply(req);
      if (out instanceof Error) throw out;
      return { content: out, thinking: '', toolCalls: [], doneReason: 'stop', promptEvalCount: 0, evalCount: 0, evalDurationNs: 0 };
    },
  } as unknown as OllamaClient;
  return { client, calls };
}

// ───────────────────────────── pure helpers ─────────────────────────────

describe('value helpers', () => {
  it('picks dotted paths, keeps fields and caps big values', () => {
    const body = { data: [{ a: 1, b: 'x', c: 3 }], meta: { n: 2 } };
    expect(pickPath(body, 'data.0.b')).toBe('x');
    expect(pickPath(body, 'data[0].c')).toBe(3);
    expect(pickPath(body, 'meta.missing')).toBeUndefined();
    expect(pickPath(body, null)).toBe(body);
    expect(keepFields({ a: 1, b: 2, c: 3 }, ['a', 'c', 'zz'])).toEqual({ a: 1, c: 3 });
    expect(keepFields([{ a: 1, b: 2 }, 5], ['a'])).toEqual([{ a: 1 }, 5]);
    expect(keepFields('text', ['a'])).toBe('text');

    const big = capValue({ rows: Array.from({ length: 200 }, (_, i) => ({ i, text: 'y'.repeat(300) })) });
    const json = JSON.stringify(big);
    expect(json.length).toBeLessThanOrEqual(4096);
    expect((big as { rows: unknown[] }).rows.length).toBeLessThanOrEqual(20);
    const small = { lastPrice: '1', list: [1, 2, 3] };
    expect(capValue(small)).toEqual(small);
    // a value that cannot be shrunk below the cap becomes a clipped JSON string
    const inner = Object.fromEntries(Array.from({ length: 60 }, (_, i) => [`k${i}`, 'v'.repeat(300)]));
    const wide = Object.fromEntries(Array.from({ length: 60 }, (_, i) => [`o${i}`, inner]));
    const clipped = capValue(wide);
    expect(typeof clipped).toBe('string');
    expect((clipped as string).length).toBeLessThanOrEqual(4096);
  });

  it('withContext merges the latest values under context', () => {
    const latest = { ticker: { lastPrice: '1' }, ticker_at: 123 };
    expect(withContext({ price: 5 }, latest)).toEqual({ price: 5, context: latest });
    expect(withContext({ price: 5, context: { old: 1, ticker: 'stale' } }, latest)).toEqual({ price: 5, context: { old: 1, ...latest } });
    expect(withContext(42, latest)).toEqual({ value: 42, context: latest });
    expect(withContext([1, 2], latest)).toEqual({ value: [1, 2], context: latest });
    const obs = { price: 5 };
    expect(withContext(obs, {})).toBe(obs);
    expect(withContext(null, {})).toBeNull();
  });

  it('parses RSS 2.0 and Atom into newest-first headlines', () => {
    const rss = parseFeedXml(RSS_XML, 'https://news.example.com/rss', 10);
    expect(rss.title).toBe('Test Desk News');
    expect(rss.headlines.map((h) => h.title)).toEqual([
      'Miners add capacity — hash rate at record',
      'Bitcoin slips 3% as ETF outflows & rate fears weigh',
      'Exchange lists new perpetual contract',
    ]);
    expect(rss.headlines[1]).toEqual({ title: 'Bitcoin slips 3% as ETF outflows & rate fears weigh', at: '2026-10-07T08:00:00.000Z', source: 'Alpha Wire' });
    expect(rss.headlines[0].source).toBe('Test Desk News');
    expect(parseFeedXml(RSS_XML, 'https://news.example.com/rss', 2).headlines).toHaveLength(2);

    const atom = parseFeedXml(ATOM_XML, 'https://atom.example.com/feed', 10);
    expect(atom.title).toBe('Atom Desk');
    expect(atom.headlines.map((h) => [h.title, h.source])).toEqual([
      ['Newer entry', 'Atom Desk'],
      ['Older entry', 'Src One'],
    ]);
    expect(() => parseFeedXml('<html><body>not a feed</body></html>', 'https://x.example', 10)).toThrow(/not an RSS or Atom feed/);
    expect(parseFeedXml('<rss version="2.0"><channel><title>Empty</title></channel></rss>', 'https://x.example', 10).headlines).toEqual([]);
  });

  it('validates the sentiment reply and builds a compact prompt', () => {
    expect(parseSentimentReply({ sentiment: '0.734', summary: ' Mostly bullish on ETF inflows. ', topics: ['etf', 'rates', '', 7, 'x', 'y', 'z', 'w'] })).toEqual({
      sentiment: 0.73,
      summary: 'Mostly bullish on ETF inflows.',
      topics: ['etf', 'rates', 'x', 'y', 'z'],
    });
    expect(parseSentimentReply({ sentiment: -7, summary: 'bad', topics: [] }).sentiment).toBe(-1);
    expect(() => parseSentimentReply({ sentiment: 'n/a', summary: 'x' })).toThrow(/sentiment/);
    expect(() => parseSentimentReply({ sentiment: 0 })).toThrow(/summary/);
    expect(parseSentimentReply({ sentiment: 0.2, summary: 's'.repeat(400), topics: [] }).summary.length).toBeLessThanOrEqual(160);
    const prompt = buildSentimentPrompt('CoinDesk', [{ title: 'A', at: null, source: 'X' }]);
    expect(prompt.user).toContain('1. A — X');
    expect(prompt.system).toContain('-1');
  });

  it('previews rss values with the rating first and clips at 300 chars', () => {
    const value = { headlines: Array.from({ length: 10 }, (_, i) => ({ title: `Headline ${i} ${'x'.repeat(80)}`, at: null, source: 's' })), sentiment: -0.4, summary: 'Bearish week.', topics: ['etf'] };
    const preview = previewOf({ kind: 'rss' }, value);
    expect(preview.length).toBeLessThanOrEqual(300);
    expect(preview.startsWith('{"sentiment":-0.4,"summary":"Bearish week.","topics":["etf"],"count":10')).toBe(true);
    expect(previewOf({ kind: 'http' }, { a: 1 })).toBe('{"a":1}');
    expect(previewOf({ kind: 'http' }, 'x'.repeat(500)).length).toBe(300);
  });
});

// ───────────────────────────── the poller ─────────────────────────────

describe('DataSourcePoller', () => {
  it('polls http JSON (jsonPath + fields), text bodies and RSS, and reports states', async () => {
    const states: LiveDataSourceState[][] = [];
    const poller = new DataSourcePoller({
      getSources: () => [
        src({ id: 'ticker', url: `${server.origin}/ticker`, jsonPath: 'data.0', fields: ['lastPrice', 'priceChangePercent', 'nested'] }),
        src({ id: 'text', url: `${server.origin}/text` }),
        src({ id: 'news', label: 'Desk news', url: `${server.origin}/rss`, kind: 'rss', maxItems: 2 }),
        src({ id: 'off', url: `${server.origin}/ticker`, enabled: false }),
      ],
      onState: (s) => states.push(s),
      tickMs: 20,
    });
    try {
      expect(poller.states().map((s) => s.status)).toEqual([]);
      await poller.pollOnce();
      const latest = poller.latest();
      expect(latest.ticker).toEqual({ lastPrice: '83776.00', priceChangePercent: '-2.593', nested: { deep: true } });
      expect(typeof latest.ticker_at).toBe('number');
      expect((latest.text as string).startsWith('plain ')).toBe(true);
      expect((latest.text as string).length).toBeLessThanOrEqual(1024);
      expect(latest.news).toMatchObject({ headlines: [{ title: 'Miners add capacity — hash rate at record' }, { title: expect.stringContaining('Bitcoin slips') }] });
      expect((latest.news as { headlines: unknown[] }).headlines).toHaveLength(2);
      expect(latest.news).not.toHaveProperty('sentiment');
      expect(latest).not.toHaveProperty('off');
      expect(latest).not.toHaveProperty('off_at');

      const s = poller.states();
      expect(s.map((x) => [x.id, x.status])).toEqual([
        ['ticker', 'ok'],
        ['text', 'ok'],
        ['news', 'ok'],
        ['off', 'idle'],
      ]);
      expect(s[0].preview).toBe('{"lastPrice":"83776.00","priceChangePercent":"-2.593","nested":{"deep":true}}');
      expect(s[2].preview).toContain('"count":2');
      expect(s[3]).toEqual({ id: 'off', status: 'idle', lastAt: null, error: null, preview: null });
      expect(states.length).toBeGreaterThanOrEqual(3);
      // withContext ties it together
      expect(withContext({ price: 1 }, poller.latest())).toMatchObject({ price: 1, context: { ticker: { lastPrice: '83776.00' } } });
    } finally {
      await poller.stop();
    }
  });

  it('keeps the old value on errors, backs off, and recovers', async () => {
    failuresLeft = 2;
    let clock = 1_000_000;
    const poller = new DataSourcePoller({
      getSources: () => [src({ id: 'flaky', url: `${server.origin}/flaky`, everySeconds: 5 }), src({ id: 'gone', url: `${server.origin}/missing` })],
      now: () => clock,
      tickMs: 10,
      backoffMinMs: 100,
      backoffMaxMs: 400,
    });
    try {
      await poller.pollOnce();
      let s = poller.states();
      expect(s[0]).toMatchObject({ id: 'flaky', status: 'error', lastAt: null, preview: null });
      expect(s[0].error).toMatch(/HTTP 503/);
      expect(s[1].error).toMatch(/HTTP 404/);
      expect(poller.latest()).toEqual({});
      // back-off: the next attempt is due 100 ms (fake clock) later, not before
      poller.start();
      await new Promise((r) => setTimeout(r, 60));
      expect(server.hits['/flaky']).toBe(1);
      clock += 101;
      await waitFor(() => server.hits['/flaky'] === 2);
      expect(poller.states()[0].status).toBe('error');
      // second failure doubles the wait (200 ms)
      clock += 150;
      await new Promise((r) => setTimeout(r, 60));
      expect(server.hits['/flaky']).toBe(2);
      clock += 60;
      await waitFor(() => server.hits['/flaky'] === 3);
      await waitFor(() => poller.states()[0].status === 'ok');
      s = poller.states();
      expect(s[0].error).toBeNull();
      expect(s[0].lastAt).toBe(clock);
      expect(poller.latest().flaky).toEqual({ ok: true, hit: 3 });
      // a good value stays while later polls fail (not reached here) and is re-polled on its cadence (5 s)
      clock += 4000;
      await new Promise((r) => setTimeout(r, 50));
      expect(server.hits['/flaky']).toBe(3);
      clock += 1100;
      await waitFor(() => server.hits['/flaky'] === 4);
    } finally {
      await poller.stop();
    }
  });

  it('reloads the source list at every tick (add, remove, change)', async () => {
    const list: LiveDataSource[] = [src({ id: 'ticker', url: `${server.origin}/ticker`, jsonPath: 'meta' })];
    const poller = new DataSourcePoller({ getSources: () => list, tickMs: 10 });
    try {
      poller.start();
      await waitFor(() => poller.states()[0]?.status === 'ok');
      expect(poller.latest().ticker).toEqual({ served: expect.any(Number) });
      // add a source: polled at the next tick without a restart
      list.push(src({ id: 'txt', url: `${server.origin}/text` }));
      await waitFor(() => poller.states().length === 2 && poller.states()[1].status === 'ok');
      expect(Object.keys(poller.latest()).sort()).toEqual(['ticker', 'ticker_at', 'txt', 'txt_at']);
      // change the request of a source: the stale value is cleared and the new one fetched
      const before = server.hits['/ticker'];
      list[0] = { ...list[0], jsonPath: 'data.0', fields: ['lastPrice'] };
      await waitFor(() => JSON.stringify(poller.latest().ticker) === '{"lastPrice":"83776.00"}');
      expect(server.hits['/ticker']).toBeGreaterThan(before);
      // remove a source
      list.splice(1, 1);
      await waitFor(() => poller.states().length === 1);
      expect(poller.latest()).not.toHaveProperty('txt');
      // disabling keeps it listed (idle) but out of the context
      list[0] = { ...list[0], enabled: false };
      await waitFor(() => poller.states()[0].status === 'idle');
      expect(poller.latest()).toEqual({});
    } finally {
      await poller.stop();
    }
  });

  it('rates headlines with the judge model once per poll and survives a failing model', async () => {
    const good = fakeOllama(() => '{"sentiment": 0.6, "summary": "Mostly upbeat on mining and listings.", "topics": ["mining", "listings"]}');
    const poller = new DataSourcePoller({
      getSources: () => [src({ id: 'news', label: 'Desk news', url: `${server.origin}/rss`, kind: 'rss', sentiment: true })],
      ollama: good.client,
      model: 'judge:latest',
      tickMs: 10,
    });
    try {
      await poller.pollOnce();
      const value = poller.latest().news as Record<string, unknown>;
      expect(value).toMatchObject({ sentiment: 0.6, summary: 'Mostly upbeat on mining and listings.', topics: ['mining', 'listings'] });
      expect((value.headlines as unknown[]).length).toBe(3);
      expect(good.calls).toHaveLength(1);
      expect(good.calls[0].messages[1].content).toContain('Miners add capacity');
      expect(poller.states()[0].preview).toContain('"sentiment":0.6');
      // the same headlines again: the rating is reused, no second model call
      await poller.pollOnce();
      expect(good.calls).toHaveLength(1);
      expect((poller.latest().news as Record<string, unknown>).sentiment).toBe(0.6);
    } finally {
      await poller.stop();
    }

    const bad = fakeOllama(() => new Error('model exploded'));
    const failing = new DataSourcePoller({
      getSources: () => [src({ id: 'news', url: `${server.origin}/rss`, kind: 'rss', sentiment: true })],
      ollama: bad.client,
      model: 'judge:latest',
    });
    try {
      await failing.pollOnce();
      const value = failing.latest().news as Record<string, unknown>;
      expect(value.sentiment).toBeNull();
      expect(value.summary).toBeNull();
      expect((value.headlines as unknown[]).length).toBe(3);
      expect(String(value.sentimentError)).toContain('model exploded');
      expect(failing.states()[0].status).toBe('ok');
      // two attempts (one corrective retry) per poll at most
      expect(bad.calls.length).toBeLessThanOrEqual(2);
    } finally {
      await failing.stop();
    }

    const none = new DataSourcePoller({ getSources: () => [src({ id: 'news', url: `${server.origin}/atom`, kind: 'rss', sentiment: true })] });
    try {
      await none.pollOnce();
      expect(none.latest().news).toMatchObject({ sentiment: null, sentimentError: 'no judge model is available', headlines: [{ title: 'Newer entry' }, { title: 'Older entry' }] });
    } finally {
      await none.stop();
    }
  });

  it('times out slow requests and stop() aborts requests in flight', async () => {
    const poller = new DataSourcePoller({ getSources: () => [src({ id: 'slow', url: `${server.origin}/slow` })], requestTimeoutMs: 150 });
    try {
      await poller.pollOnce();
      expect(poller.states()[0]).toMatchObject({ status: 'error', error: expect.stringMatching(/timed out/) });
    } finally {
      await poller.stop();
    }
    const stopper = new DataSourcePoller({ getSources: () => [src({ id: 'slow', url: `${server.origin}/slow` })], requestTimeoutMs: 10_000 });
    stopper.start();
    await waitFor(() => (server.hits['/slow'] ?? 0) >= 2);
    const started = Date.now();
    await stopper.stop();
    expect(Date.now() - started).toBeLessThan(2000);
    expect(stopper.latest()).toEqual({});
  });
});

// ───────────────────────────── catalogue & suggestions ─────────────────────────────

describe('catalogue', () => {
  it('holds valid, unique, https entries', () => {
    expect(dataSourcesProblem(DATA_SOURCE_CATALOGUE)).toBeNull();
    const ids = DATA_SOURCE_CATALOGUE.map((s) => s.id);
    expect(new Set(ids).size).toBe(ids.length);
    expect(ids).toEqual(['binance_ticker', 'binance_klines_1m', 'okx_funding', 'okx_open_interest', 'fear_greed', 'coinbase_spot', 'news', 'news_google']);
    for (const s of DATA_SOURCE_CATALOGUE) {
      expect(s.url.startsWith('https://')).toBe(true);
      expect(s.everySeconds).toBeGreaterThanOrEqual(5);
      expect(s.tags.length).toBeGreaterThan(0);
      if (s.kind === 'rss') expect(s.sentiment).toBe(true);
    }
    // the stored form of a catalogue entry is the entry itself (minus tags)
    const stored = sanitizeDataSources(DATA_SOURCE_CATALOGUE.map(({ tags: _t, ...s }) => s));
    expect(stored).toEqual(DATA_SOURCE_CATALOGUE.map(({ tags: _t, ...s }) => s));
  });

  it('suggests the crypto set for crypto words, news for trading words, nothing for stocks', () => {
    const crypto = suggestDataSources('trade the 5-minute BTC rounds on Polymarket', '');
    expect(crypto.map((s) => s.id)).toEqual(['binance_ticker', 'binance_klines_1m', 'okx_funding', 'okx_open_interest', 'fear_greed', 'coinbase_spot', 'news', 'news_google']);
    expect(crypto[0]).not.toHaveProperty('tags');
    expect(suggestDataSources('predict the next move', 'bitcoin price every 10 s').map((s) => s.id)).toContain('binance_ticker');
    expect(suggestDataSources('trade AAPL stock profitably', '')).toEqual([expect.objectContaining({ id: 'news' })]);
    expect(suggestDataSources('learn when to buy and sell', '').map((s) => s.id)).toEqual(['news']);
    expect(suggestDataSources('keep the greenhouse warm', 'sensor readings')).toEqual([]);
  });
});

// ───────────────────────────── config validation ─────────────────────────────

const BASE_CFG: Record<string, unknown> = {
  objective: 'trade the 5-minute BTC rounds',
  feed: { kind: 'http', url: 'http://127.0.0.1:8787/api/state', method: 'GET', headers: {}, body: null, jsonPath: null },
  rewardRules: [{ id: 'r1', sign: '+', description: 'the trade made money', weight: 1 }],
};

describe('config validation', () => {
  it('normalizes a good list on both validators and stores it canonically', () => {
    const input = [
      { id: 'Fear Greed', label: 'F&G', kind: 'http', url: ' https://api.alternative.me/fng/?limit=1 ', everySeconds: '600', jsonPath: 'data.0', fields: ['value', 'value', 'value_classification'], note: 'index' },
      { id: 'news', kind: 'rss', url: 'https://www.coindesk.com/arc/outboundfeeds/rss', everySeconds: 300, maxItems: 5, sentiment: true, enabled: false },
    ];
    const expected: LiveDataSource[] = [
      { id: 'fear_greed', label: 'F&G', kind: 'http', url: 'https://api.alternative.me/fng/?limit=1', everySeconds: 600, jsonPath: 'data.0', fields: ['value', 'value_classification'], maxItems: null, sentiment: false, note: 'index', enabled: true },
      { id: 'news', label: 'news', kind: 'rss', url: 'https://www.coindesk.com/arc/outboundfeeds/rss', everySeconds: 300, jsonPath: null, fields: null, maxItems: 5, sentiment: true, note: null, enabled: false },
    ];
    expect(sanitizeDataSources(input)).toEqual(expected);
    // strict validation wants a real slug id — the lenient slugging is for stored data
    expect(dataSourcesProblem(input)).toMatch(/id must be a short slug/);
    const strictInput = [{ ...input[0], id: 'fear_greed' }, input[1]];
    expect(dataSourcesProblem(strictInput)).toBeNull();
    const a = normalizeLiveConfig({ ...BASE_CFG, dataSources: strictInput }, null, '');
    const b = engineNormalizeLiveConfig({ ...BASE_CFG, dataSources: strictInput });
    expect(a.dataSources).toEqual(expected);
    expect(b.dataSources).toEqual(expected);
    expect(normalizeLiveConfig({ ...BASE_CFG }, null, '')).toMatchObject({ dataSources: null, history: null });
    expect(engineNormalizeLiveConfig({ ...BASE_CFG })).toMatchObject({ dataSources: null, history: null });
    // PATCH: a new list replaces the old one; null clears it
    const base = a as LiveConfig;
    expect(normalizeLiveConfig({ dataSources: null }, base, '').dataSources).toBeNull();
    expect(normalizeLiveConfig({ dataSources: [strictInput[1]] }, base, '').dataSources).toEqual([expected[1]]);
  });

  it('refuses bad lists strictly and drops bad rows leniently', () => {
    const bad: [unknown, RegExp][] = [
      [[{ id: 'x', kind: 'http', url: 'file:///etc/passwd' }], /http:\/\/ or https:\/\//],
      [[{ id: 'x', kind: 'http', url: 'ftp://host/x' }], /http:\/\/ or https:\/\//],
      [[{ id: 'x', kind: 'ws', url: 'https://a.example' }], /kind/],
      [[{ id: 'x', url: 'https://a.example', everySeconds: 1 }], /poll every 5/],
      [[{ id: 'x', url: 'https://a.example', jsonPath: 'data 0' }], /spaces/],
      [[{ id: 'x', url: 'https://a.example', fields: Array.from({ length: 21 }, (_, i) => `f${i}`) }], /at most 20 fields/],
      [[{ id: 'x', url: 'https://a.example', kind: 'rss', maxItems: 51 }], /1–50 items/],
      [[{ id: 'x', url: 'https://a.example', kind: 'http', maxItems: 121 }], /1–120 items/],
      [[{ id: 'x', url: 'https://a.example', note: 'n'.repeat(301) }], /note/],
      [[{ id: 'dup', url: 'https://a.example' }, { id: 'DUP', url: 'https://b.example' }], /unique/],
      [[{ id: 'bad id!', url: 'https://a.example' }], /slug/],
      [Array.from({ length: 21 }, (_, i) => ({ id: `s${i}`, url: 'https://a.example' })), /At most 20/],
      ['nope', /must be a list/],
    ];
    for (const [input, re] of bad) {
      expect(dataSourcesProblem(input)).toMatch(re);
      expect(() => normalizeLiveConfig({ ...BASE_CFG, dataSources: input }, null, '')).toThrow(re);
      expect(() => engineNormalizeLiveConfig({ ...BASE_CFG, dataSources: input })).toThrow(re);
    }
    const mixed = [
      { id: 'ok', url: 'https://a.example/x', everySeconds: 1, maxItems: 500, fields: 'no' },
      { id: 'file', url: 'file:///etc/passwd' },
      { id: 'ws', kind: 'ws', url: 'https://a.example' },
      'junk',
      { id: 'ok', url: 'https://b.example', kind: 'rss', maxItems: 500 },
    ];
    const lenient = sanitizeDataSources(mixed);
    expect(lenient?.map((s) => [s.id, s.everySeconds, s.maxItems, s.fields])).toEqual([
      ['ok', 5, 120, null],
      ['ok_2', 60, 50, null],
    ]);
    expect(sanitizeStoredLiveConfig({ ...BASE_CFG, dataSources: mixed }, '').dataSources).toEqual(lenient);
    expect(engineSanitizeStoredLiveConfig({ ...BASE_CFG, dataSources: mixed })?.dataSources).toEqual(lenient);
    expect(sanitizeStoredLiveConfig({ ...BASE_CFG, dataSources: 'x' }, '').dataSources).toBeNull();
    expect(sanitizeDataSources([])).toBeNull();
  });

  it('validates the history list without touching the file system', () => {
    const input = [
      { id: 'july_rounds', path: 'C:\\data\\does-not-exist\\july', note: ' 608 rounds as JSONL ' },
      { id: 'sept', path: 'data/sept.csv' },
    ];
    expect(historySourcesProblem(input)).toBeNull();
    const expected = [
      { id: 'july_rounds', path: 'C:\\data\\does-not-exist\\july', note: '608 rounds as JSONL' },
      { id: 'sept', path: 'data/sept.csv', note: null },
    ];
    expect(sanitizeHistorySources(input)).toEqual(expected);
    expect(normalizeLiveConfig({ ...BASE_CFG, history: input }, null, '').history).toEqual(expected);
    expect(engineNormalizeLiveConfig({ ...BASE_CFG, history: input }).history).toEqual(expected);
    for (const [bad, re] of [
      [[{ id: 'x' }], /enter the folder or file/],
      [[{ id: 'x', path: 'p'.repeat(1001) }], /too long/],
      [[{ id: 'a', path: 'x' }, { id: 'a', path: 'y' }], /unique/],
      [[{ id: 'x', path: 'p', note: 'n'.repeat(501) }], /note/],
      [Array.from({ length: 11 }, (_, i) => ({ id: `h${i}`, path: 'p' })), /At most 10/],
    ] as [unknown, RegExp][]) {
      expect(historySourcesProblem(bad)).toMatch(re);
      expect(() => normalizeLiveConfig({ ...BASE_CFG, history: bad }, null, '')).toThrow(re);
    }
    expect(sanitizeHistorySources([{ id: 'x' }, { id: 'ok', path: ' p ' }, 'junk'])).toEqual([{ id: 'ok', path: 'p', note: null }]);
    expect(sanitizeStoredLiveConfig({ ...BASE_CFG, history: [{ path: 'only/path' }] }, '').history).toEqual([{ id: 'history_1', path: 'only/path', note: null }]);
  });

  it('is HOT and labelled on the server side', () => {
    expect(HOT_LIVE_FIELDS).toContain('dataSources');
    expect(HOT_LIVE_FIELDS).toContain('history');
    expect(LIVE_KEYS).toContain('dataSources');
    expect(LIVE_KEYS).toContain('history');
    expect(CONFIG_FIELD_LABELS['live.dataSources']).toBe('Data sources');
    expect(CONFIG_FIELD_LABELS['live.history']).toBe('Old data');
  });

  it('keeps data source states and evidence in stored live state', () => {
    const states = [
      { id: 'news', status: 'ok', lastAt: 5, error: null, preview: '{"sentiment":0.2}' },
      { id: 'bad', status: 'weird', lastAt: 'x', error: 'e'.repeat(500), preview: 7 },
      { id: 'news', status: 'ok', lastAt: 6, error: null, preview: null },
      'junk',
    ];
    expect(sanitizeDataSourceStates(states)).toEqual([
      { id: 'news', status: 'ok', lastAt: 5, error: null, preview: '{"sentiment":0.2}' },
      { id: 'bad', status: 'idle', lastAt: null, error: expect.stringMatching(/^e+…$/), preview: null },
    ]);
    expect(sanitizeDataSourceStates([])).toBeNull();
    const evidence = {
      at: 10,
      sources: [{ id: 'live', episodes: 12, rows: 3000 }, 'junk'],
      findings: ['the move side wins 73 % after 150 s', ''],
      reportPath: '.localclaude/live/evidence.md',
      calibrationPath: '.localclaude/live/calibration.json',
      signals: [{ name: 'chgPct', lift: 12.5 }, { name: 'x' }],
      adapterOk: true,
      adapterDetail: 'ok',
    };
    const state = sanitizeStoredLiveState({ dataSourceStates: states, evidence });
    expect(state.dataSourceStates).toHaveLength(2);
    expect(state.evidence).toEqual({
      at: 10,
      sources: [{ id: 'live', episodes: 12, rows: 3000 }],
      findings: ['the move side wins 73 % after 150 s'],
      reportPath: '.localclaude/live/evidence.md',
      calibrationPath: '.localclaude/live/calibration.json',
      signals: [{ name: 'chgPct', lift: 12.5 }],
      adapterOk: true,
      adapterDetail: 'ok',
    });
    const older = sanitizeStoredLiveState({ evidence: { at: 'x' } });
    expect(older).not.toHaveProperty('dataSourceStates');
    expect(older).not.toHaveProperty('evidence');
  });
});

// ───────────────────────────── the coordinator draft ─────────────────────────────

describe('coordinator draft', () => {
  it('pre-fills the crypto sources for a bitcoin run and says so', async () => {
    const draft = await draftRun({
      text: 'Learn to trade the 5-minute BTC Up/Down rounds on Polymarket every 5 seconds. + when the round is won, − when it is lost.',
      workspace: '',
      kind: null,
      settings: defaultSettings(),
      ollama: null,
      model: '',
    });
    expect(draft.config.kind).toBe('live');
    expect(draft.config.live?.dataSources?.map((s) => s.id)).toEqual(['binance_ticker', 'binance_klines_1m', 'okx_funding', 'okx_open_interest', 'fear_greed', 'coinbase_spot', 'news', 'news_google']);
    expect(draft.reply).toContain('- Extra data: Binance BTC/USDT 24 h ticker, Binance BTC/USDT 1-minute candles, OKX BTC perpetual funding rate, OKX BTC perpetual open interest, Crypto Fear & Greed index, Coinbase BTC-USD spot, CoinDesk news (rated by the judge model), Google News: bitcoin (rated by the judge model)');

    const plain = await draftRun({
      text: 'Learn to keep the greenhouse at 24 degrees from the sensor readings every 10 seconds. + when the temperature stays within 1 degree.',
      workspace: '',
      kind: 'live',
      settings: defaultSettings(),
      ollama: null,
      model: '',
    });
    expect(plain.config.live?.dataSources ?? null).toBeNull();
    expect(plain.reply).not.toContain('Extra data');
  });

  it('lists old data in the draft reply', () => {
    const live = normalizeLiveConfig({ ...BASE_CFG, history: [{ id: 'july', path: 'C:\\data\\july' }] }, null, '');
    const reply = composeDraftReply({
      config: { kind: 'live', goal: live.objective, workspace: '', successCriteria: '', checks: [], appStartCommand: null, appUrl: null, appReadyPattern: null, builderModel: 'm', judgeModel: null, effort: 'medium', contextWindow: 16384, maxIterations: 8, maxMinutes: null, targetScore: 90, patience: 3, stepsPerIteration: 40, yolo: true, keepBest: true, live },
      modelReply: '',
      missing: [],
      suggested: false,
      modelProblem: null,
    });
    expect(reply).toContain('- Old data: `C:\\data\\july` — measured for the starting point');
    expect(reply).not.toContain('Extra data');
  });
});

describe('§22.3 http sources may keep more array items (candles)', () => {
  it('capValue keeps 60 candles when the source asks for 60 and still caps at 20 by default', async () => {
    const { capValue } = await import('../../src/server/reinforce/live/dataSources');
    const candles = Array.from({ length: 60 }, (_, i) => [1_700_000_000_000 + i * 60_000, '100.1', '100.2', '100.0', '100.15', '12.34567', 1_700_000_059_999 + i * 60_000, '1234.5678', 321, '6.1', '610.2', '0']);
    expect((capValue(candles) as unknown[]).length).toBe(20);
    const kept = capValue(candles, undefined, 60) as unknown[];
    expect(kept.length).toBe(60);
    expect(JSON.stringify(kept).length).toBeLessThanOrEqual(60 * 260);
    expect((capValue(candles, undefined, 5) as unknown[]).length).toBe(5);
  });
  it('the sanitizer accepts maxItems for http sources up to 120 and clamps beyond', async () => {
    const { sanitizeDataSources } = await import('../../src/shared/liveDataSources');
    const [a, b, c] = sanitizeDataSources([
      { id: 'k', url: 'https://a.example/klines', kind: 'http', everySeconds: 60, maxItems: 60 },
      { id: 'l', url: 'https://a.example/klines', kind: 'http', everySeconds: 60, maxItems: 500 },
      { id: 'n', url: 'https://a.example/rss', kind: 'rss', everySeconds: 60, maxItems: 500 },
    ])!;
    expect(a.maxItems).toBe(60);
    expect(b.maxItems).toBe(120);
    expect(c.maxItems).toBe(50);
  });
});
