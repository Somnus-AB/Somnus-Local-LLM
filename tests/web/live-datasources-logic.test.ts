import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it, vi } from 'vitest';
import type { ReinforceConfig } from '../../src/shared/protocol';
import type { LiveConfig, LiveDataSource, LiveDataSourceState } from '../../src/shared/reinforce';
import { HOT_LIVE_FIELDS } from '../../src/shared/reinforceThread';
import { DATA_SOURCE_CATALOGUE } from '../../src/shared/liveDataSources';
import {
  editIssues,
  fieldAvailability,
  fieldLabel,
  formatFieldValue,
  isHotField,
  normalizeEditedConfig,
} from '../../src/web/components/reinforce/chat/threadLogic';
import {
  LIVE_CONFIG_LABELS,
  buildLivePatch,
  buildLiveReinforceConfig,
  defaultLiveDraft,
  draftFromConfig,
  liveEditLocks,
  patchFeed,
  patchLive,
  selectFeedKind,
  validateLiveDraft,
  validateLiveEdit,
} from '../../src/web/components/reinforce/live/liveLogic';
import {
  addCatalogueSource,
  addDataSource,
  addHistorySource,
  cadenceLabel,
  catalogueChoices,
  cleanSourceId,
  dataSourceRows,
  dataSourceStatusClass,
  describeDataSources,
  describeHistory,
  fieldsToText,
  newsFromPreview,
  removeDataSource,
  sentimentLabel,
  sentimentTone,
  textToFields,
  updateDataSource,
  updateHistorySource,
} from '../../src/web/components/reinforce/live/dataSourcesLogic';

// The history editor embeds the project folder field (store + REST); a plain input stands in for it here.
vi.mock('../../src/web/components/reinforce/FolderField', () => ({
  FolderField: (p: { id: string; value: string }) => createElement('input', { id: p.id, defaultValue: p.value, 'data-testid': 'folder-field' }),
}));

import { DataSourcesCard } from '../../src/web/components/reinforce/live/DataSourcesCard';
import { DataSourcesEditor, HistoryEditor } from '../../src/web/components/reinforce/live/DataSourcesEditor';

/** SPEC-PHASE3.md §21 in the web client: labels, round trips, the editors' helpers and the dashboard card. */

const INIT = { workspace: '', builderModel: '', effort: 'medium' as const, contextWindow: 32768 };

const TICKER: LiveDataSource = {
  id: 'binance_ticker',
  label: 'Binance ticker',
  kind: 'http',
  url: 'https://data-api.binance.vision/api/v3/ticker/24hr?symbol=BTCUSDT',
  everySeconds: 60,
  jsonPath: null,
  fields: ['lastPrice', 'priceChangePercent'],
  maxItems: null,
  sentiment: false,
  note: '24 h stats',
  enabled: true,
};
const NEWS: LiveDataSource = {
  id: 'news',
  label: 'CoinDesk news',
  kind: 'rss',
  url: 'https://www.coindesk.com/arc/outboundfeeds/rss',
  everySeconds: 300,
  jsonPath: null,
  fields: null,
  maxItems: 10,
  sentiment: true,
  note: null,
  enabled: true,
};

function savedConfig(live: Partial<LiveConfig> = {}): ReinforceConfig {
  let d = defaultLiveDraft({ ...INIT, builderModel: 'qwen3.6:latest' });
  d = patchLive(d, { objective: 'trade the 5-minute BTC rounds', rewardRules: [{ id: 'r1', sign: '+', description: 'the trade made money', weight: 1 }], ...live });
  d = selectFeedKind(d, 'http');
  d = patchFeed(d, 'http', { url: 'http://127.0.0.1:8787/api/state' });
  d = { ...d, workspace: 'C:\\work\\desk' };
  return buildLiveReinforceConfig(d);
}

describe('labels and HOT fields', () => {
  it('labels both fields everywhere and treats them as HOT', () => {
    expect(LIVE_CONFIG_LABELS.dataSources).toBe('Data sources');
    expect(LIVE_CONFIG_LABELS.history).toBe('Old data');
    expect(fieldLabel('live.dataSources')).toBe('Data sources');
    expect(fieldLabel('live.history')).toBe('Old data');
    for (const key of ['dataSources', 'history']) {
      expect(HOT_LIVE_FIELDS).toContain(key);
      expect(isHotField(`live.${key}`)).toBe(true);
      expect(fieldAvailability('running', `live.${key}`).disabled).toBe(false);
    }
    expect(formatFieldValue('live.dataSources', [TICKER, { ...NEWS, enabled: false }])).toBe('2 · binance_ticker, news (off)');
    expect(formatFieldValue('live.dataSources', null)).toBe('none');
    expect(formatFieldValue('live.history', [{ id: 'july', path: 'C:\\data\\july', note: null }])).toBe('1 · C:\\data\\july');
    expect(formatFieldValue('live.history', [])).toBe('none');
  });
});

describe('round trips', () => {
  it('keeps the lists through the wizard draft and defaults them to null', () => {
    const cfg = savedConfig({ dataSources: [TICKER, NEWS], history: [{ id: 'july', path: 'C:\\data\\july', note: '608 rounds' }] });
    expect(cfg.live).toMatchObject({ dataSources: [TICKER, NEWS], history: [{ id: 'july', path: 'C:\\data\\july', note: '608 rounds' }] });
    const draft = draftFromConfig(cfg, INIT);
    expect(buildLiveReinforceConfig(draft)).toEqual(cfg);

    const old = savedConfig();
    delete (old.live as Partial<LiveConfig>).dataSources;
    delete (old.live as Partial<LiveConfig>).history;
    expect(buildLiveReinforceConfig(draftFromConfig(old, INIT)).live).toMatchObject({ dataSources: null, history: null });
    // rows the user left empty are dropped; a list of only empty rows is "none"
    const blank = patchLive(draftFromConfig(old, INIT), { dataSources: [{ ...TICKER, url: '' }], history: [{ id: 'h1', path: '', note: null }] });
    expect(buildLiveReinforceConfig(blank).live).toMatchObject({ dataSources: null, history: null });
  });

  it('sends only the changed list — also while running — and clears it with null', () => {
    const base = draftFromConfig(savedConfig({ dataSources: [TICKER] }), INIT);
    const added = patchLive(base, { dataSources: [TICKER, NEWS] });
    const running = buildLivePatch(base, added, liveEditLocks('running'));
    expect(running.refused).toEqual([]);
    expect(running.changed).toEqual(['Data sources']);
    expect(running.request.config).toEqual({ live: { dataSources: [TICKER, NEWS] } });

    const cleared = patchLive(base, { dataSources: [] });
    expect(buildLivePatch(base, cleared).request.config).toEqual({ live: { dataSources: null } });

    const withHistory = patchLive(base, { history: [{ id: 'july', path: ' C:\\data\\july ', note: '' }] });
    expect(buildLivePatch(base, withHistory, liveEditLocks('running')).request.config).toEqual({ live: { history: [{ id: 'july', path: 'C:\\data\\july', note: null }] } });
    // untouched: nothing sent
    expect(buildLivePatch(base, { ...base, step: 2 }).request).toEqual({});
  });

  it('validates the lists in the wizard and blocks saving only on changed fields', () => {
    const base = draftFromConfig(savedConfig(), INIT);
    const bad = patchLive(base, { dataSources: [{ ...TICKER, url: 'file:///etc/passwd' }] });
    const issues = validateLiveDraft(bad, []);
    expect(issues.find((i) => i.field === 'dataSources')?.message).toMatch(/http:\/\/ or https:\/\//);
    expect(issues.find((i) => i.field === 'dataSources')?.step).toBe(1);
    expect(validateLiveEdit(bad, base).blocking.map((i) => i.field)).toEqual(['dataSources']);
    expect(validateLiveEdit(bad, bad).blocking).toEqual([]);
    const badHistory = patchLive(base, { history: [{ id: 'h1', path: '', note: null }] });
    expect(validateLiveDraft(badHistory, []).find((i) => i.field === 'history')?.message).toMatch(/enter the folder or file/);
    expect(validateLiveDraft(patchLive(base, { dataSources: [TICKER, NEWS] }), []).some((i) => i.field === 'dataSources')).toBe(false);
  });

  it('normalizes and checks SETTINGS edits', () => {
    const cfg = savedConfig();
    const edited: ReinforceConfig = {
      ...cfg,
      live: { ...(cfg.live as LiveConfig), dataSources: [{ ...TICKER, label: '  Ticker ' }, { ...NEWS, url: '' }], history: [{ id: 'x', path: '  p  ', note: null }] },
    };
    const normalized = normalizeEditedConfig(edited);
    expect(normalized.live?.dataSources).toEqual([{ ...TICKER, label: 'Ticker' }]);
    expect(normalized.live?.history).toEqual([{ id: 'x', path: 'p', note: null }]);
    const broken: ReinforceConfig = { ...cfg, live: { ...(cfg.live as LiveConfig), dataSources: [{ ...TICKER, everySeconds: 1 }] } };
    expect(editIssues(broken, ['live.dataSources'], [])).toEqual([expect.stringMatching(/poll every 5/)]);
    expect(editIssues(broken, ['live.objective'], [])).toEqual([]);
  });
});

describe('editor helpers', () => {
  it('adds, updates and removes sources and picks from the catalogue', () => {
    let list = addDataSource([]);
    expect(list).toEqual([expect.objectContaining({ id: 'source_1', kind: 'http', url: '', everySeconds: 60, enabled: true })]);
    list = addCatalogueSource(list, 'news');
    expect(list[1]).toEqual(expect.objectContaining({ id: 'news', kind: 'rss', sentiment: true, maxItems: 10 }));
    expect(list[1]).not.toHaveProperty('tags');
    list = addCatalogueSource(list, 'news');
    expect(list.map((s) => s.id)).toEqual(['source_1', 'news', 'news_2']);
    expect(addCatalogueSource(list, 'nope')).toEqual(list);
    expect(catalogueChoices(list).map((s) => s.id)).toEqual(DATA_SOURCE_CATALOGUE.map((s) => s.id).filter((id) => id !== 'news'));

    list = updateDataSource(list, 'source_1', { kind: 'rss' });
    expect(list[0]).toMatchObject({ kind: 'rss', maxItems: 10, jsonPath: null, fields: null });
    list = updateDataSource(list, 'source_1', { kind: 'http', jsonPath: 'data' });
    expect(list[0]).toMatchObject({ kind: 'http', maxItems: null, sentiment: false, jsonPath: 'data' });
    list = updateDataSource(list, 'source_1', { id: cleanSourceId('My Source!', 'source_1') });
    expect(list[0].id).toBe('my_source');
    expect(cleanSourceId('   ', 'keep')).toBe('keep');
    expect(removeDataSource(list, 'news_2').map((s) => s.id)).toEqual(['my_source', 'news']);
    expect(textToFields(' lastPrice, volume volume ')).toEqual(['lastPrice', 'volume']);
    expect(textToFields('')).toBeNull();
    expect(fieldsToText(['a', 'b'])).toBe('a, b');
    expect(describeDataSources([TICKER, { ...NEWS, enabled: false }])).toBe('2 · binance_ticker, news (off)');
    expect(describeHistory(null)).toBe('none');

    let history = addHistorySource([]);
    history = updateHistorySource(history, 'history_1', { path: 'C:\\old' });
    expect(history).toEqual([{ id: 'history_1', path: 'C:\\old', note: null }]);
    expect(addHistorySource(history)[1].id).toBe('history_2');
  });
});

describe('dashboard card helpers', () => {
  const states: LiveDataSourceState[] = [
    { id: 'binance_ticker', status: 'ok', lastAt: 100_000 - 12_000, error: null, preview: '{"lastPrice":"83776.00"}' },
    { id: 'news', status: 'ok', lastAt: 100_000 - 90_000, error: null, preview: '{"sentiment":-0.4,"summary":"Bearish week on ETF outflows.","topics":["etf","rates"],"count":10,"headlines":["A","B","C"]}' },
    { id: 'removed', status: 'error', lastAt: null, error: 'HTTP 404', preview: null },
  ];

  it('reads the news rating from full and clipped previews', () => {
    expect(newsFromPreview(states[1].preview)).toEqual({ sentiment: -0.4, summary: 'Bearish week on ETF outflows.', topics: ['etf', 'rates'], count: 10 });
    const clipped = '{"sentiment":0.6,"summary":"Upbeat on mining \\"capacity\\" and listings.","topics":["mining","listings"],"count":10,"headlines":["Miners add capa…';
    expect(newsFromPreview(clipped)).toEqual({ sentiment: 0.6, summary: 'Upbeat on mining "capacity" and listings.', topics: ['mining', 'listings'], count: 10 });
    expect(newsFromPreview('{"count":3,"headlines":["A"]}')).toEqual({ sentiment: null, summary: null, topics: [], count: 3 });
    expect(newsFromPreview('{"sentiment":null,"summary":null,"topics":[],"sentimentError":"model exploded","count":3,"headl…')).toEqual({ sentiment: null, summary: null, topics: [], count: 3 });
    expect(newsFromPreview('plain text')).toBeNull();
    expect(newsFromPreview(null)).toBeNull();
  });

  it('labels sentiment, status and cadence', () => {
    expect(sentimentLabel(0.42)).toBe('bullish +0.4');
    expect(sentimentLabel(-0.6)).toBe('bearish −0.6');
    expect(sentimentLabel(0.04)).toBe('neutral 0.0');
    expect(sentimentLabel(0.1)).toBe('neutral +0.1');
    expect(sentimentLabel(null)).toBe('not rated');
    expect(sentimentTone(0.5)).toBe('pos');
    expect(sentimentTone(-0.5)).toBe('neg');
    expect(sentimentTone(0)).toBeNull();
    expect(dataSourceStatusClass('ok')).toBe('is-ok');
    expect(dataSourceStatusClass('error')).toBe('is-bad');
    expect(dataSourceStatusClass('idle')).toBe('is-feed-idle');
    expect(cadenceLabel(60)).toBe('every 60 s');
    expect(cadenceLabel(300)).toBe('every 5 min');
    expect(cadenceLabel(7200)).toBe('every 2 h');
  });

  it('builds one row per source with relative times', () => {
    const rows = dataSourceRows([TICKER, NEWS, { ...TICKER, id: 'spare', enabled: false }], states, 100_000);
    expect(rows.map((r) => [r.source.id, r.status, r.statusLabel, r.ago])).toEqual([
      ['binance_ticker', 'ok', 'OK', '12 s ago'],
      ['news', 'ok', 'OK', '1 min ago'],
      ['spare', 'off', 'Off', 'never'],
      ['removed', 'error', 'Error', 'never'],
    ]);
    expect(rows[0].news).toBeNull();
    expect(rows[1].news).toMatchObject({ sentiment: -0.4, summary: 'Bearish week on ETF outflows.' });
    expect(rows[3].error).toBe('HTTP 404');
    expect(dataSourceRows(null, null, 0)).toEqual([]);
  });

  it('renders the card and the editors', () => {
    const cfg = savedConfig({ dataSources: [TICKER, NEWS] }).live as LiveConfig;
    const html = renderToStaticMarkup(createElement(DataSourcesCard, { cfg, live: { dataSourceStates: states }, now: 100_000 }));
    expect(html).toContain('data-testid="data-sources-card"');
    expect(html).toContain('Binance ticker');
    expect(html).toContain('context.binance_ticker');
    expect(html).toContain('12 s ago');
    expect(html).toContain('bearish −0.4');
    expect(html).toContain('Bearish week on ETF outflows.');
    expect(html).toContain('etf · rates');
    expect(html).toContain('HTTP 404');
    expect(html).toContain('{&quot;lastPrice&quot;:&quot;83776.00&quot;}');

    const editor = renderToStaticMarkup(createElement(DataSourcesEditor, { sources: [TICKER, NEWS], onChange: () => {} }));
    expect(editor).toContain('data-testid="data-source-row"');
    expect(editor).toContain('Add from catalogue');
    expect(editor).toContain('Add custom');
    expect(editor).toContain('lastPrice, priceChangePercent');
    expect(editor).toContain('Rate the headlines with the judge model');
    expect(editor).not.toContain('>CoinDesk news · every 5 min<');
    const empty = renderToStaticMarkup(createElement(DataSourcesEditor, { sources: [], onChange: () => {} }));
    expect(empty).toContain('No extra data yet');
    expect(empty).toContain('Crypto Fear &amp; Greed index · every 10 min');

    const history = renderToStaticMarkup(createElement(HistoryEditor, { sources: [{ id: 'july', path: 'C:\\data\\july', note: null }], onChange: () => {} }));
    expect(history).toContain('data-testid="history-row"');
    expect(history).toContain('data-testid="folder-field"');
    expect(history).toContain('Add folder or file');
  });
});
