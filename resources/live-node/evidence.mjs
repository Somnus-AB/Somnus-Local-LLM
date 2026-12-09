// Measures the EVIDENCE of a LIVE run from old episodes and from its own observations (SPEC-PHASE3.md §21.2) — same
// semantics and outputs as python/localclaude_live/evidence.py.
// Usage: node evidence.mjs --adapter .localclaude/live/history_adapter.mjs [--history past=C:/data/history ...]
//          --observations .localclaude/live/observations.jsonl --out-json calibration.json --out-md evidence.md
//          [--buckets 10] [--max-rows 400000] [--since <epoch ms>]
// The ADAPTER exports SIDES, EPISODE_SECONDS (number or null), historyEpisodes(path) (async generator / iterable of
// { id, source, outcome, rows }), liveRow(observation), liveEpisodeId(observation), liveOutcome(observation) →
// [episodeId, outcome] | null. row = { elapsed, signals: { name: number }, price: { side: number | null } }.
// With --out-train <file> [--train-fraction 0.6] it also writes a TRAIN-ONLY table from the first fraction of every
// history source's episodes (in episode-id order — the order history_replay.mjs slices by) plus all live episodes, so
// the history replay never judges a policy on rounds its calibration was fitted on.
// The OUTCOME LAG (§21.8) is measured on {seq, at, observation} lines: per episode, the seconds from its last observation
// to the first observation revealing its outcome (not after a feed gap > 30 s, not above 6 episodes).
// Prints {"ok","sources":[{"id","episodes","rows"}],"findings":[...],"signals":[{"name","lift"}],"adapterOk",
// "adapterDetail","error","episodeSeconds","sides","trainEpisodes","outcomeLagSeconds":{"p50","p95","max","n"}|null} as
// the last line; exit 0 when ok. With at least 3 lag measurements a finding says how long outcomes take to be revealed.

import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { pathToFileURL } from 'node:url';
import { exitWhenFlushed, installOrderGuard, setupStdio } from './protocol.mjs';

const MIN_CELL_N = 30;
const PRICE_BINS = 10;
const MAGNITUDE_QUANTILES = [0.2, 0.4, 0.6, 0.8, 0.95];
const MAX_FINDINGS = 12;
const MAX_MD_BYTES = 24 * 1024;
const MAX_SIGNALS = 40;
const LIVE_ID = 'live';
const NO_EDGE_POINTS = 3;
const DISAGREE_POINTS = 10;
// §21.8 outcome lag: a reveal after a feed gap longer than this is not measured (the app or the feed was off)
const LAG_GAP_SECONDS = 30;
// ... nor a lag longer than this many episodes (the outcome was only seen after a long pause)
const LAG_MAX_EPISODES = 6;
// lag measurements needed before the finding (and the engine's reward delay) relies on them
const LAG_MIN_ROUNDS = 3;

// ───────────────────────────── small helpers ─────────────────────────────

function num(value) {
  if (typeof value === 'boolean' || value === null || value === undefined) return null;
  const f = Number(value);
  return Number.isFinite(f) ? f : null;
}

function quantile(sortedValues, q) {
  if (!sortedValues.length) return 0;
  const pos = (sortedValues.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.min(lo + 1, sortedValues.length - 1);
  const frac = pos - lo;
  return sortedValues[lo] + (sortedValues[hi] - sortedValues[lo]) * frac;
}

/** Like Python's `f"{value:.3g}"`. */
function fmt(value, digits = 3) {
  if (value === null || value === undefined) return '?';
  if (value === 0) return '0';
  if (Math.abs(value) >= 100) return value.toFixed(0);
  const s = Number(value.toPrecision(digits));
  return String(s);
}

const pct = (value) => (value === null || value === undefined ? '?' : value.toFixed(0));
const signed2 = (value) => `${value >= 0 ? '+' : '-'}${Math.abs(value).toFixed(2)}`;

/** A win rate at least 2.5 standard errors away from 50 % (|winRate − 50| ≥ 125 / √n). */
function significantRate(winRate, n) {
  return n >= MIN_CELL_N && Math.abs(winRate - 50) >= 125 / Math.sqrt(n);
}

/** Sort key chunks putting episode ids in time order: digit runs compare as numbers ("ep9" < "ep10", slugs with timestamps). */
function naturalChunks(episodeId) {
  const text = episodeId === null || episodeId === undefined ? '' : String(episodeId);
  return text.split(/(\d+)/).filter((c) => c !== '').map((c) => (/^\d+$/.test(c) ? [0, Number(c)] : [1, c]));
}

function compareEpisodeIds(a, b) {
  const x = naturalChunks(a);
  const y = naturalChunks(b);
  for (let i = 0; i < Math.min(x.length, y.length); i++) {
    if (x[i][0] !== y[i][0]) return x[i][0] - y[i][0];
    if (x[i][1] < y[i][1]) return -1;
    if (x[i][1] > y[i][1]) return 1;
  }
  return x.length - y.length;
}

/** The episodes of one source in time order (stable). */
function sortEpisodes(episodes) {
  return episodes.map((ep, i) => [ep, i]).sort((a, b) => compareEpisodeIds(a[0].id, b[0].id) || a[1] - b[1]).map(([ep]) => ep);
}

/** The first `fraction` of a source's episodes in time order — the part a train-only table is fitted on. */
function trainSlice(episodes, fraction) {
  const ordered = sortEpisodes(episodes);
  return ordered.slice(0, Math.floor(ordered.length * Math.max(0, Math.min(1, fraction))));
}

function oneLine(err) {
  const text = err instanceof Error ? `${err.name}: ${err.message}` : String(err);
  return text.replace(/\s+/g, ' ').slice(0, 200);
}

class Problems {
  constructor() {
    this.notes = [];
    this.errors = new Map();
  }

  note(text) {
    if (!this.notes.includes(text)) this.notes.push(text);
  }

  error(where, err) {
    const cur = this.errors.get(where) ?? { count: 0, first: '' };
    this.errors.set(where, { count: cur.count + 1, first: cur.first || oneLine(err) });
  }

  lines() {
    const out = [...this.notes];
    for (const [where, { count, first }] of this.errors) out.push(`${where} raised on ${count} call${count === 1 ? '' : 's'}: ${first}`);
    return out;
  }
}

// ───────────────────────────── the adapter ─────────────────────────────

class Adapter {
  constructor(mod) {
    this.module = mod;
    const sides = mod.SIDES;
    if (!Array.isArray(sides) || sides.length < 2 || !sides.every((s) => typeof s === 'string' && s)) {
      throw new TypeError('SIDES must be a list of at least two side names (strings)');
    }
    this.sides = sides.map(String);
    this.lower = new Map(this.sides.map((s) => [s.toLowerCase(), s]));
    const e = num(mod.EPISODE_SECONDS);
    this.episodeSeconds = e !== null && e > 0 ? e : null;
    this.fns = {};
    for (const [name, aliases] of [
      ['historyEpisodes', ['historyEpisodes', 'history_episodes']],
      ['liveRow', ['liveRow', 'live_row']],
      ['liveEpisodeId', ['liveEpisodeId', 'live_episode_id']],
      ['liveOutcome', ['liveOutcome', 'live_outcome']],
    ]) {
      const fn = aliases.map((a) => mod[a]).find((f) => typeof f === 'function');
      if (!fn) throw new TypeError(`the adapter must export ${name}()`);
      this.fns[name] = fn;
    }
  }

  sideOf(value) {
    return typeof value === 'string' ? (this.lower.get(value.trim().toLowerCase()) ?? null) : null;
  }

  normalizeRow(raw) {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
    const elapsed = num(raw.elapsed);
    if (elapsed === null) return null;
    const signals = {};
    let count = 0;
    if (raw.signals && typeof raw.signals === 'object' && !Array.isArray(raw.signals)) {
      for (const [key, value] of Object.entries(raw.signals)) {
        const v = num(value);
        if (v !== null && key) {
          signals[key] = v;
          if (++count >= MAX_SIGNALS) break;
        }
      }
    }
    const price = {};
    if (raw.price && typeof raw.price === 'object' && !Array.isArray(raw.price)) {
      for (const [key, value] of Object.entries(raw.price)) {
        const side = this.sideOf(key);
        if (side === null) continue;
        const p = num(value);
        price[side] = p !== null && p > 0 && p <= 1 ? p : null;
      }
    }
    return { elapsed, signals, price };
  }

  outcomePair(value) {
    if (Array.isArray(value) && value.length === 2) {
      const side = this.sideOf(value[1]);
      if (side !== null && value[0] !== null && value[0] !== undefined) return [value[0], side];
    }
    if (value && typeof value === 'object' && !Array.isArray(value)) {
      const ep = value.episode_id ?? value.episodeId ?? value.episode ?? value.id;
      const side = this.sideOf(value.outcome);
      if (side !== null && ep !== null && ep !== undefined) return [ep, side];
    }
    return null;
  }
}

// ───────────────────────────── reading history and live rows ─────────────────────────────

async function readHistory(adapter, sourceId, source, maxRows, rowsSoFar, problems) {
  const stats = { episodes: 0, rows: 0, noOutcome: 0, invalidRows: 0 };
  const episodes = [];
  let total = rowsSoFar;
  try {
    const iterator = await adapter.fns.historyEpisodes(source);
    for await (const raw of iterator ?? []) {
      if (!raw || typeof raw !== 'object') {
        stats.invalidRows++;
        continue;
      }
      const outcome = adapter.sideOf(raw.outcome);
      if (outcome === null) {
        stats.noOutcome++;
        continue;
      }
      const rows = [];
      for (const r of Array.isArray(raw.rows) ? raw.rows : []) {
        const row = adapter.normalizeRow(r);
        if (!row) {
          stats.invalidRows++;
          continue;
        }
        rows.push(row);
      }
      if (!rows.length) {
        stats.invalidRows++;
        continue;
      }
      rows.sort((a, b) => a.elapsed - b.elapsed);
      episodes.push({ id: raw.id, source: sourceId, outcome, rows });
      stats.episodes++;
      stats.rows += rows.length;
      total += rows.length;
      if (total >= maxRows) {
        problems.note(`${sourceId}: stopped after ${maxRows} rows (--max-rows)`);
        break;
      }
    }
  } catch (err) {
    problems.error(`historyEpisodes(${sourceId})`, err);
  }
  return { episodes, stats };
}

/** { at: epoch ms | null, observation } per line — bare observations carry no `at`. */
async function* observationLines(file, since) {
  const rl = readline.createInterface({ input: fs.createReadStream(file, { encoding: 'utf8' }), crlfDelay: Infinity });
  let index = 0;
  for await (const raw of rl) {
    const text = raw.replace(/^\uFEFF/, '').trim();
    if (!text) continue;
    let rec;
    try {
      rec = JSON.parse(text);
    } catch {
      continue;
    }
    index++;
    if (rec && typeof rec === 'object' && !Array.isArray(rec) && 'observation' in rec && ('seq' in rec || 'at' in rec)) {
      const at = num(rec.at);
      if (since !== null && at !== null && at < since) continue;
      yield { at, observation: rec.observation };
    } else {
      yield { at: null, observation: rec };
    }
  }
}

/**
 * Live episodes with outcomes, counts, and the OUTCOME LAGS (§21.8): seconds from an episode's last observation to the
 * first observation revealing its outcome. Measured only on `{seq, at, observation}` lines, never across a feed gap of
 * more than LAG_GAP_SECONDS, never above LAG_MAX_EPISODES x EPISODE_SECONDS.
 */
async function readLive(adapter, file, since, maxRows, problems) {
  const stats = { observations: 0, rows: 0, episodes: 0, revealed: 0, withOutcome: 0 };
  const lags = [];
  if (!file || !fs.existsSync(file)) {
    if (file) problems.note(`observations file ${file} does not exist`);
    return { episodes: [], stats, lags };
  }
  const open = new Map();
  const order = [];
  const settled = new Map();
  const lastSeen = new Map();
  let previousAt = null;
  const maxLag = adapter.episodeSeconds ? LAG_MAX_EPISODES * adapter.episodeSeconds : null;
  for await (const { at, observation: obs } of observationLines(file, since)) {
    stats.observations++;
    const afterGap = at !== null && previousAt !== null && (at - previousAt) / 1000 > LAG_GAP_SECONDS;
    if (at !== null) previousAt = at;
    let revealed = null;
    try {
      revealed = adapter.outcomePair(await adapter.fns.liveOutcome(obs));
    } catch (err) {
      problems.error('liveOutcome', err);
    }
    if (revealed && !settled.has(revealed[0])) {
      settled.set(revealed[0], revealed[1]);
      stats.revealed++;
      const seen = lastSeen.get(revealed[0]);
      if (at !== null && seen !== undefined && !afterGap) {
        const lag = (at - seen) / 1000;
        if (lag >= 0 && (maxLag === null || lag <= maxLag)) lags.push(lag);
      }
    }
    let episodeId;
    let rawRow;
    try {
      episodeId = await adapter.fns.liveEpisodeId(obs);
      rawRow = await adapter.fns.liveRow(obs);
    } catch (err) {
      problems.error('liveRow / liveEpisodeId', err);
      continue;
    }
    if (episodeId !== null && episodeId !== undefined && at !== null) lastSeen.set(episodeId, at);
    if (episodeId === null || episodeId === undefined || rawRow === null || rawRow === undefined || settled.has(episodeId)) continue;
    const row = adapter.normalizeRow(rawRow);
    if (!row) continue;
    let ep = open.get(episodeId);
    if (!ep) {
      ep = { id: episodeId, source: LIVE_ID, outcome: null, rows: [] };
      open.set(episodeId, ep);
      order.push(episodeId);
    }
    ep.rows.push(row);
    stats.rows++;
    if (stats.rows >= maxRows) {
      problems.note(`${LIVE_ID}: stopped after ${maxRows} rows (--max-rows)`);
      break;
    }
  }
  stats.episodes = order.length;
  const episodes = [];
  for (const id of order) {
    const ep = open.get(id);
    const outcome = settled.get(id);
    if (outcome === undefined) continue;
    ep.outcome = outcome;
    ep.rows.sort((a, b) => a.elapsed - b.elapsed);
    episodes.push(ep);
  }
  stats.withOutcome = episodes.length;
  return { episodes, stats, lags };
}

const tenth = (value) => Math.floor(value * 10 + 0.5) / 10;

/** { p50, p95, max, n } of the measured outcome lags in seconds (one decimal), or null without measurements. */
function outcomeLagSummary(lags) {
  if (!lags.length) return null;
  const ordered = [...lags].sort((a, b) => a - b);
  return { p50: tenth(quantile(ordered, 0.5)), p95: tenth(quantile(ordered, 0.95)), max: tenth(ordered[ordered.length - 1]), n: ordered.length };
}

/** The plain finding about the outcome lag (at least LAG_MIN_ROUNDS measurements), else null. */
function outcomeLagFinding(lags) {
  if (lags.length < LAG_MIN_ROUNDS) return null;
  const ordered = [...lags].sort((a, b) => a - b);
  const lo = Math.floor(ordered[0] + 0.5);
  const hi = Math.floor(ordered[ordered.length - 1] + 0.5);
  const mid = Math.floor(quantile(ordered, 0.5) + 0.5);
  const span = lo !== hi ? `${lo}–${hi} s` : `${hi} s`;
  return `Outcomes are revealed ${span} after an episode's last observation (median ${mid} s, n = ${ordered.length}) — rewards must wait that long.`;
}

// ───────────────────────────── measuring ─────────────────────────────

function bucketEdges(adapter, episodes, buckets) {
  if (adapter.episodeSeconds) {
    const width = adapter.episodeSeconds / buckets;
    return Array.from({ length: buckets + 1 }, (_, i) => Math.round(i * width * 1e6) / 1e6);
  }
  const elapsed = episodes.flatMap((ep) => ep.rows.map((r) => r.elapsed)).sort((a, b) => a - b);
  if (!elapsed.length) return Array.from({ length: buckets + 1 }, (_, i) => i);
  const edges = Array.from({ length: buckets + 1 }, (_, i) => quantile(elapsed, i / buckets));
  for (let i = 1; i < edges.length; i++) if (edges[i] <= edges[i - 1]) edges[i] = edges[i - 1] + 1e-9;
  return edges;
}

function bucketIndex(elapsed, edges) {
  if (elapsed <= edges[0]) return 0;
  for (let i = 0; i < edges.length - 1; i++) if (elapsed < edges[i + 1]) return i;
  return edges.length - 2;
}

/** [episode, bucket, row] — one row per episode and bucket: the one nearest the bucket's middle. */
function representativeRows(episodes, edges) {
  const out = [];
  for (const ep of episodes) {
    const best = new Map();
    for (const row of ep.rows) {
      const b = bucketIndex(row.elapsed, edges);
      const mid = (edges[b] + edges[b + 1]) / 2;
      const dist = Math.abs(row.elapsed - mid);
      const cur = best.get(b);
      if (!cur || dist < cur.dist) best.set(b, { dist, row });
    }
    for (const b of [...best.keys()].sort((a, c) => a - c)) out.push([ep, b, best.get(b).row]);
  }
  return out;
}

class Cell {
  constructor() {
    this.n = 0;
    this.wins = 0;
    this.priced = 0;
    this.sumPrice = 0;
  }

  add(won, price) {
    this.n++;
    if (won) this.wins++;
    if (price !== null && price !== undefined) {
      this.priced++;
      this.sumPrice += price;
    }
  }

  get winRate() {
    return this.n ? (100 * this.wins) / this.n : 0;
  }

  get avgPrice() {
    return this.priced ? this.sumPrice / this.priced : null;
  }

  get ev() {
    const avg = this.avgPrice;
    if (avg === null || avg <= 0 || !this.n) return null;
    return this.wins / this.n / avg - 1;
  }

  toJSON() {
    const out = { n: this.n, winRate: Math.round(this.winRate * 100) / 100 };
    const avg = this.avgPrice;
    if (avg !== null) {
      out.avgPrice = Math.round(avg * 1e4) / 1e4;
      out.ev = Math.round((this.ev ?? 0) * 1e4) / 1e4;
    }
    return out;
  }
}

const key = (b, k) => `${b}|${k}`;

class SignalSpec {
  constructor(name, values) {
    this.name = name;
    const negatives = values.filter((v) => v < 0).length;
    const positives = values.filter((v) => v > 0).length;
    const shareNeg = values.length ? negatives / values.length : 0;
    const sharePos = values.length ? positives / values.length : 0;
    this.signed = shareNeg >= 0.05 && sharePos >= 0.05;
    const sorted = [...values].sort((a, b) => a - b);
    this.center = this.signed ? 0 : quantile(sorted, 0.5);
    const magnitudes = values.map((v) => Math.abs(v - this.center)).sort((a, b) => a - b);
    this.edges = [0, ...MAGNITUDE_QUANTILES.map((q) => quantile(magnitudes, q))];
    this.cells = new Map();
    this.groupCells = { history: new Map(), [LIVE_ID]: new Map() };
    this.lift = 0;
    this.bestCell = null;
    this.significant = false;
    this.bestBin = null;
  }

  binOf(value) {
    const delta = value - this.center;
    const magnitude = Math.abs(delta);
    let k = 0;
    for (const e of this.edges.slice(1)) if (magnitude >= e) k++;
    return [delta === 0 ? null : delta > 0 ? '+' : '-', k];
  }

  binLabel(k) {
    if (k >= this.edges.length - 1) return `≥ ${fmt(this.edges[this.edges.length - 1])}`;
    return `${fmt(this.edges[k])}–${fmt(this.edges[k + 1])}`;
  }

  rank() {
    this.lift = 0;
    this.bestCell = null;
    this.significant = false;
    this.bestBin = null;
    for (const [k, cell] of this.cells) {
      if (cell.n < MIN_CELL_N) continue;
      const lift = Math.abs(cell.winRate - 50);
      if (lift > this.lift || (lift === this.lift && this.bestCell === null)) {
        this.lift = lift;
        this.bestCell = k;
      }
    }
    this.lift = Math.round(this.lift * 100) / 100;
    let bestLift = 0;
    let aggregateLift = 0;
    let bestEvBin = null;
    let bestEv = 0;
    for (let k = 0; k < this.edges.length; k++) {
      const cells = [...this.cells.entries()].filter(([ck, c]) => Number(ck.split('|')[1]) === k && c.n >= MIN_CELL_N).map(([, c]) => c);
      const n = cells.reduce((a, c) => a + c.n, 0);
      if (!n) continue;
      const rate = (100 * cells.reduce((a, c) => a + c.wins, 0)) / n;
      aggregateLift = Math.max(aggregateLift, Math.abs(rate - 50));
      if (significantRate(rate, n) && Math.abs(rate - 50) > bestLift) {
        bestLift = Math.abs(rate - 50);
        this.bestBin = k;
        this.significant = true;
      }
      // the bin that PAYS best (n-weighted EV of buying the signal's side at its price) — a 99 % cell priced 0.99
      // earns nothing; the finding should point at the cell with the return
      if (significantRate(rate, n) && rate >= 50) {
        const priced = cells.filter((c) => c.ev !== null);
        const nP = priced.reduce((a, c) => a + c.n, 0);
        if (nP) {
          const evK = priced.reduce((a, c) => a + (c.ev ?? 0) * c.n, 0) / nP;
          if (evK > bestEv) {
            bestEv = evK;
            bestEvBin = k;
          }
        }
      }
    }
    if (bestEvBin !== null && bestEv >= 0.02) this.bestBin = bestEvBin;
    // a signal whose evidence does not survive the check is ranked by its (small) bin-aggregate lift, so one chance
    // cell among sixty never makes it "a signal with evidence"
    if (!this.significant) this.lift = Math.round(aggregateLift * 100) / 100;
  }
}

class Measurement {
  constructor(adapter, episodes, buckets) {
    this.adapter = adapter;
    this.episodes = episodes;
    this.buckets = buckets;
    this.edges = bucketEdges(adapter, episodes, buckets);
    this.rows = representativeRows(episodes, this.edges);
    this.signals = new Map();
    this.priceCells = new Map();
    this.sources = new Map();
    this.baseWins = new Map(adapter.sides.map((s) => [s, 0]));
    for (const ep of episodes) {
      this.sources.set(ep.source, (this.sources.get(ep.source) ?? 0) + 1);
      this.baseWins.set(ep.outcome, (this.baseWins.get(ep.outcome) ?? 0) + 1);
    }
    this.measure();
  }

  bucketLabel(b) {
    const lo = this.edges[b];
    const hi = this.edges[b + 1];
    return this.adapter.episodeSeconds ? `${lo.toFixed(0)}–${hi.toFixed(0)} s` : `elapsed ${fmt(lo)}–${fmt(hi)}`;
  }

  bucketStart(b) {
    return this.adapter.episodeSeconds ? `${this.edges[b].toFixed(0)} s` : `elapsed ${fmt(this.edges[b])}`;
  }

  measure() {
    const values = new Map();
    for (const [, , row] of this.rows) {
      for (const [name, v] of Object.entries(row.signals)) {
        if (!values.has(name)) values.set(name, []);
        values.get(name).push(v);
      }
    }
    for (const [name, vals] of values) {
      if (this.signals.size >= MAX_SIGNALS) break;
      this.signals.set(name, new SignalSpec(name, vals));
    }
    const sides = this.adapter.sides;
    for (const [ep, b, row] of this.rows) {
      const outcome = ep.outcome;
      const group = ep.source === LIVE_ID ? LIVE_ID : 'history';
      for (const side of sides) {
        const price = row.price[side];
        if (price === null || price === undefined) continue;
        const p = Math.min(PRICE_BINS - 1, Math.floor(price * PRICE_BINS));
        const k = key(b, p);
        if (!this.priceCells.has(k)) this.priceCells.set(k, new Cell());
        this.priceCells.get(k).add(outcome === side, price);
      }
      for (const [name, v] of Object.entries(row.signals)) {
        const spec = this.signals.get(name);
        if (!spec) continue;
        const [sign, k] = spec.binOf(v);
        if (sign === null) continue;
        const pointed = sign === '+' ? sides[0] : sides[1];
        const won = outcome === pointed;
        const price = row.price[pointed] ?? null;
        const ck = key(b, k);
        if (!spec.cells.has(ck)) spec.cells.set(ck, new Cell());
        spec.cells.get(ck).add(won, price);
        const gc = spec.groupCells[group];
        if (!gc.has(ck)) gc.set(ck, new Cell());
        gc.get(ck).add(won, price);
      }
    }
    for (const spec of this.signals.values()) spec.rank();
  }

  ranked() {
    return [...this.signals.values()].sort((a, b) => b.lift - a.lift || (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
  }

  // ───── findings ─────

  findings() {
    const out = [];
    const sides = this.adapter.sides;
    const total = this.episodes.length;
    if (!total) return ['No episode with a known outcome was found — nothing could be measured yet.'];
    const share = (100 * (this.baseWins.get(sides[0]) ?? 0)) / total;
    const src = [...this.sources.entries()]
      .sort((a, b) => b[1] - a[1])
      .map(([k, v]) => `${k} ${v}`)
      .join(', ');
    out.push(`${sides[0]} won ${share.toFixed(0)} % of the ${total} episodes with a known outcome (${src}).`);
    if (total < MIN_CELL_N) out.push(`Only ${total} episodes have outcomes — cells need ${MIN_CELL_N}, so no signal can be trusted yet; the tables fill in as episodes settle.`);
    const ranked = this.ranked();
    for (const spec of ranked.filter((s) => s.significant && s.lift >= NO_EDGE_POINTS).slice(0, 3)) {
      const sentence = this.signalFinding(spec);
      if (sentence) out.push(sentence);
    }
    out.push(...this.priceFindings());
    out.push(...this.disagreements());
    const hasBig = (s) => [...s.cells.values()].some((c) => c.n >= MIN_CELL_N);
    const flat = ranked.filter((s) => s.cells.size && !s.significant && hasBig(s)).map((s) => s.name);
    if (flat.length) {
      out.push(`${flat.slice(0, 6).join(', ')}${flat.length > 6 ? ' and others' : ''} show no edge: no |value| bin moves the win rate further from 50 % than chance would (2.5 standard errors over its cells with n ≥ ${MIN_CELL_N}).`);
    }
    const thin = ranked.filter((s) => s.cells.size && !hasBig(s)).map((s) => s.name);
    if (thin.length && total >= MIN_CELL_N) out.push(`Too few episodes per cell yet for ${thin.slice(0, 6).join(', ')}${thin.length > 6 ? ' and others' : ''} (no cell reaches n ${MIN_CELL_N}).`);
    return out.slice(0, MAX_FINDINGS).map((f) => f.slice(0, 300));
  }

  signalFinding(spec) {
    const sides = this.adapter.sides;
    const bestK = spec.bestBin;
    if (bestK === null) return null;
    const bestCells = [...spec.cells.entries()]
      .filter(([ck, c]) => Number(ck.split('|')[1]) === bestK && c.n >= MIN_CELL_N)
      .map(([ck, c]) => [Number(ck.split('|')[0]), c]);
    const nAll = bestCells.reduce((a, [, c]) => a + c.n, 0);
    const rate = nAll ? (100 * bestCells.reduce((a, [, c]) => a + c.wins, 0)) / nAll : 50;
    const favours = rate >= 50;
    const picked = bestCells.sort((a, b) => a[0] - b[0]).filter(([, c]) => (c.winRate >= 50) === favours);
    if (!picked.length) return null;
    const rates = picked.map(([, c]) => (favours ? c.winRate : 100 - c.winRate));
    const ns = picked.map(([, c]) => c.n);
    const prices = picked.map(([, c]) => c.avgPrice).filter((p) => p !== null);
    const evs = picked.map(([, c]) => c.ev).filter((e) => e !== null);
    const who = favours ? `the ${spec.name} side` : `the side AGAINST ${spec.name}`;
    const when = picked.length > 1 ? `From ${this.bucketStart(picked[0][0])} on` : `At ${this.bucketLabel(picked[0][0])}`;
    const where = spec.signed ? `|${spec.name}| is ${spec.binLabel(bestK)}` : `${spec.name} is ${spec.binLabel(bestK)} away from its median ${fmt(spec.center)}`;
    const rng = (vals, f) => {
      const lo = f(Math.min(...vals));
      const hi = f(Math.max(...vals));
      return lo === hi ? lo : `${lo}–${hi}`;
    };
    let text = `${when}, when ${where} ${who} wins ${rng(rates, pct)} %`;
    if (favours && prices.length) {
      text += ` but is priced ${rng(prices, (p) => p.toFixed(2))}`;
      if (evs.length) {
        const lo = Math.min(...evs);
        const hi = Math.max(...evs);
        text += ` → EV ${signed2(lo)}${hi !== lo ? `…${signed2(hi)}` : ''} per $`;
      }
    }
    text += ` (n ${rng(ns, String)}; ${sides[0]} when ${spec.name} is above ${fmt(spec.center)}, ${sides[1]} below).`;
    return text;
  }

  priceGroup(buckets, leader) {
    const agg = new Cell();
    let first = null;
    for (const [ck, cell] of this.priceCells) {
      const [b, p] = ck.split('|').map(Number);
      if (!buckets.has(b)) continue;
      if ((p >= PRICE_BINS / 2) !== leader) continue;
      agg.n += cell.n;
      agg.wins += cell.wins;
      agg.priced += cell.priced;
      agg.sumPrice += cell.sumPrice;
      first = first === null || b < first ? b : first;
    }
    return [agg, first];
  }

  priceFindings() {
    const out = [];
    const nB = this.edges.length - 1;
    const third = Math.max(1, Math.floor(nB / 3));
    const late = new Set(Array.from({ length: nB - Math.max(0, nB - third) }, (_, i) => Math.max(0, nB - third) + i));
    const early = new Set(Array.from({ length: third }, (_, i) => i));
    for (const [label, buckets] of [['after', late], ['before', early]]) {
      const [agg, first] = this.priceGroup(buckets, true);
      if (agg.n < MIN_CELL_N || agg.ev === null || first === null) continue;
      const maxB = Math.max(...buckets);
      const at = label === 'after' ? this.bucketStart(first) : maxB + 1 < nB ? this.bucketStart(maxB + 1) : this.bucketLabel(maxB);
      const ev = agg.ev;
      const verdict = Math.abs(ev) < 0.03 ? 'the market is calibrated' : ev > 0 ? 'the leader is underpriced' : 'the leader is overpriced';
      out.push(`Buying the price leader ${label} ${at} has EV ${signed2(ev)} per $ (wins ${agg.winRate.toFixed(0)} % at an average price of ${agg.avgPrice.toFixed(2)}, n ${agg.n}) — ${verdict}.`);
    }
    const [agg, first] = this.priceGroup(late, false);
    if (agg.n >= MIN_CELL_N && agg.ev !== null && first !== null) {
      out.push(`Buying the cheaper side after ${this.bucketStart(first)} has EV ${signed2(agg.ev)} per $ (wins ${agg.winRate.toFixed(0)} % at ${agg.avgPrice.toFixed(2)}, n ${agg.n}).`);
    }
    return out.slice(0, 3);
  }

  disagreements() {
    const out = [];
    for (const spec of this.ranked()) {
      for (const [ck, h] of spec.groupCells.history) {
        const l = spec.groupCells[LIVE_ID].get(ck);
        if (!l || h.n < MIN_CELL_N || l.n < MIN_CELL_N) continue;
        if (Math.abs(h.winRate - l.winRate) > DISAGREE_POINTS) {
          const [b, k] = ck.split('|').map(Number);
          out.push(`History and live disagree on ${spec.name} at ${this.bucketLabel(b)}, bin ${spec.binLabel(k)}: the ${spec.name} side wins ${h.winRate.toFixed(0)} % in the history but ${l.winRate.toFixed(0)} % live (n ${h.n} / ${l.n}).`);
          if (out.length >= 2) return out;
        }
      }
    }
    return out;
  }

  // ───── outputs ─────

  calibration(sources, extra = null) {
    const signals = {};
    for (const spec of this.ranked()) {
      const cells = {};
      for (const ck of [...spec.cells.keys()].sort((a, b) => {
        const [ab, ak] = a.split('|').map(Number);
        const [bb, bk] = b.split('|').map(Number);
        return ab - bb || ak - bk;
      })) {
        cells[ck] = spec.cells.get(ck).toJSON();
      }
      signals[spec.name] = {
        edges: spec.edges.map((e) => Math.round(e * 1e6) / 1e6),
        center: Math.round(spec.center * 1e6) / 1e6,
        signed: spec.signed,
        lift: spec.lift,
        significant: spec.significant,
        cells,
      };
    }
    const priceCells = {};
    for (const ck of [...this.priceCells.keys()].sort((a, b) => {
      const [ab, ak] = a.split('|').map(Number);
      const [bb, bk] = b.split('|').map(Number);
      return ab - bb || ak - bk;
    })) {
      priceCells[ck] = this.priceCells.get(ck).toJSON();
    }
    return {
      episodeSeconds: this.adapter.episodeSeconds,
      buckets: this.edges.map((e) => Math.round(e * 1e6) / 1e6),
      sides: [...this.adapter.sides],
      minCellN: MIN_CELL_N,
      signals,
      price: { cells: priceCells },
      generatedAt: Date.now(),
      sources,
      episodes: this.episodes.length,
      ...(extra ?? {}),
    };
  }

  markdown(sources, findings, detail) {
    const sides = this.adapter.sides;
    const cellText = (c) => (c ? `${c.winRate.toFixed(0)} % (${c.n}${c.ev !== null ? `, EV ${signed2(c.ev)}` : ''})` : '—');
    const parts = ['# Evidence measured by the run\n'];
    parts.push(
      `Generated ${new Date().toISOString().replace('T', ' ').slice(0, 19)}. Sources: ${sources.map((s) => `${s.id} ${s.episodes} episodes / ${s.rows} rows`).join(', ') || 'none'}. Sides: ${sides.join(' / ')}. ${
        this.adapter.episodeSeconds ? `Episode length ${this.adapter.episodeSeconds} s in ${this.buckets} buckets.` : `No fixed episode length — ${this.buckets} elapsed deciles.`
      }${detail ? ` Adapter: ${detail}` : ''}\n`,
    );
    parts.push(`## Findings\n${findings.map((f, i) => `${i + 1}. ${f}`).join('\n')}\n`);
    const ranked = this.ranked();
    parts.push(
      `## Signals ranked (lift = max |win rate − 50| over cells with n ≥ 30)\n| signal | lift (pp) | center | best cell | cells with n ≥ 30 |\n|---|---|---|---|---|\n${ranked
        .map((s) => {
          const best = s.bestCell ? `${this.bucketLabel(Number(s.bestCell.split('|')[0]))}, ${s.binLabel(Number(s.bestCell.split('|')[1]))}` : '—';
          return `| ${s.name} | ${s.lift.toFixed(1)} | ${fmt(s.center)}${s.signed ? ' (signed)' : ' (median)'} | ${best} | ${[...s.cells.values()].filter((c) => c.n >= MIN_CELL_N).length} |`;
        })
        .join('\n')}\n`,
    );
    const priceHeader = `| bucket | ${Array.from({ length: PRICE_BINS }, (_, p) => `${(p / PRICE_BINS).toFixed(1)}–${((p + 1) / PRICE_BINS).toFixed(1)}`).join(' | ')} |`;
    const priceSep = `|---|${'---|'.repeat(PRICE_BINS)}`;
    const priceRows = [];
    for (let b = 0; b < this.edges.length - 1; b++) {
      priceRows.push(`| ${this.bucketLabel(b)} | ${Array.from({ length: PRICE_BINS }, (_, p) => cellText(this.priceCells.get(key(b, p)))).join(' | ')} |`);
    }
    parts.push(`## Price calibration — how often a side priced like this won (n, EV per $)\n${[priceHeader, priceSep, ...priceRows].join('\n')}\n`);
    let text = parts.join('\n');
    for (const [index, spec] of ranked.entries()) {
      const header = `| bucket | ${spec.edges.map((_, k) => spec.binLabel(k)).join(' | ')} |`;
      const sep = `|---|${'---|'.repeat(spec.edges.length)}`;
      const rows = [];
      for (let b = 0; b < this.edges.length - 1; b++) {
        rows.push(`| ${this.bucketLabel(b)} | ${spec.edges.map((_, k) => cellText(spec.cells.get(key(b, k)))).join(' | ')} |`);
      }
      const where = spec.signed ? `|${spec.name}|` : `|${spec.name} − ${fmt(spec.center)}|`;
      const table = `\n## ${spec.name} — win rate of the side it points to (${sides[0]} above ${fmt(spec.center)}, ${sides[1]} below) by bucket × ${where} bin\n${[header, sep, ...rows].join('\n')}\n`;
      if (Buffer.byteLength(text + table, 'utf8') > MAX_MD_BYTES - 200) {
        text += `\n(Tables of ${ranked.slice(index).map((s) => s.name).join(', ')} omitted to stay under 24 KB — see calibration.json.)\n`;
        break;
      }
      text += table;
    }
    return text;
  }
}

// ───────────────────────────── main ─────────────────────────────

function parseArgv(argv) {
  const out = { history: [] };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (!a.startsWith('--')) continue;
    let k = a.slice(2);
    let v;
    const eq = k.indexOf('=');
    if (eq >= 0) {
      v = k.slice(eq + 1);
      k = k.slice(0, eq);
    } else {
      v = argv[i + 1];
      i++;
    }
    if (k === 'history') out.history.push(v);
    else out[k] = v;
  }
  return out;
}

function writeAtomic(file, text) {
  fs.mkdirSync(path.dirname(path.resolve(file)), { recursive: true });
  const tmp = `${file}.tmp`;
  fs.writeFileSync(tmp, text, 'utf8');
  fs.renameSync(tmp, file);
}

async function main() {
  const args = parseArgv(process.argv.slice(2));
  const out = setupStdio();
  process.env.LOCALCLAUDE_ACTION_MODE = 'shadow';
  installOrderGuard();
  const buckets = Math.max(2, Math.min(50, Number(args.buckets) || 10));
  const maxRows = Math.max(1000, Number(args['max-rows']) || 400_000);
  const since = args.since !== undefined && args.since !== '' && Number.isFinite(Number(args.since)) ? Number(args.since) : null;
  const problems = new Problems();
  const result = { ok: false, sources: [], findings: [], signals: [], adapterOk: false, adapterDetail: '', error: null, episodeSeconds: null, sides: [], trainEpisodes: null, outcomeLagSeconds: null };
  let adapter;
  try {
    const abs = path.resolve(String(args.adapter ?? ''));
    if (!args.adapter || !fs.existsSync(abs)) throw new Error(`${abs} does not exist`);
    adapter = new Adapter(await import(pathToFileURL(abs).href));
  } catch (err) {
    result.error = `The history adapter failed to load: ${oneLine(err)}`;
    result.adapterDetail = result.error;
    out.emit(result);
    return 1;
  }
  result.episodeSeconds = adapter.episodeSeconds;
  result.sides = [...adapter.sides];

  const episodes = [];
  const sources = [];
  const details = [];
  const history = [];
  for (const item of args.history) {
    const eq = String(item).indexOf('=');
    if (eq < 0) {
      problems.note(`--history ${JSON.stringify(item)} is not id=path`);
      continue;
    }
    history.push([String(item).slice(0, eq).trim() || `history${history.length + 1}`, String(item).slice(eq + 1).trim()]);
  }
  let existingHistory = 0;
  let historyEpisodes = 0;
  let historyRows = 0;
  let totalRows = 0;
  const bySource = new Map();
  for (const [id, source] of history) {
    if (!fs.existsSync(source)) {
      problems.note(`${id}: path ${source} does not exist`);
      sources.push({ id, episodes: 0, rows: 0 });
      continue;
    }
    existingHistory++;
    const { episodes: eps, stats } = await readHistory(adapter, id, source, maxRows, totalRows, problems);
    bySource.set(id, eps);
    episodes.push(...eps);
    totalRows += stats.rows;
    historyEpisodes += stats.episodes;
    historyRows += stats.rows;
    sources.push({ id, episodes: stats.episodes, rows: stats.rows });
    const extra = [];
    if (stats.noOutcome) extra.push(`${stats.noOutcome} without outcome skipped`);
    if (stats.invalidRows) extra.push(`${stats.invalidRows} invalid rows / episodes skipped`);
    details.push(`${id}: ${stats.episodes} episodes with outcomes, ${stats.rows} rows${extra.length ? ` (${extra.join(', ')})` : ''}`);
  }
  const { episodes: liveEps, stats: liveStats, lags: liveLags } = await readLive(adapter, args.observations, since, maxRows, problems);
  result.outcomeLagSeconds = outcomeLagSummary(liveLags);
  if (args.observations) {
    episodes.push(...liveEps);
    sources.push({ id: LIVE_ID, episodes: liveStats.withOutcome, rows: liveStats.rows });
    details.push(`${LIVE_ID}: ${liveStats.rows} rows in ${liveStats.episodes} episodes from ${liveStats.observations} observations, ${liveStats.revealed} outcomes revealed, ${liveStats.withOutcome} episodes measured`);
  }
  const historyOk = !history.length || existingHistory === 0 || (historyEpisodes > 0 && historyRows > 0);
  const liveOk = !args.observations || liveStats.observations === 0 || liveStats.rows > 0;
  if (history.length && existingHistory && !(historyEpisodes > 0 && historyRows > 0)) problems.note('the history sources produced no episode with rows and an outcome');
  if (args.observations && liveStats.observations > 0 && liveStats.rows === 0) problems.note('liveRow() / liveEpisodeId() produced no row from the live observations');
  result.adapterOk = Boolean(historyOk && liveOk && (historyEpisodes > 0 || liveStats.rows > 0));
  result.adapterDetail = [...details, ...problems.lines()].join(' · ').slice(0, 1500);
  result.sources = sources;

  try {
    const m = new Measurement(adapter, episodes, buckets);
    let findings = m.findings();
    const lagFinding = outcomeLagFinding(liveLags);
    if (lagFinding) findings = [...findings.slice(0, MAX_FINDINGS - 1), lagFinding];
    result.findings = findings;
    result.signals = m.ranked().map((s) => ({ name: s.name, lift: s.lift }));
    const outputs = [
      [args['out-json'], JSON.stringify(m.calibration(sources), null, 1)],
      [args['out-md'], m.markdown(sources, findings, result.adapterDetail)],
    ];
    if (args['out-train']) {
      // the train-only table: the first --train-fraction of every history source (time order) + all live episodes
      const raw = Number(args['train-fraction']);
      const fraction = Math.max(0, Math.min(1, Number.isFinite(raw) && args['train-fraction'] !== undefined ? raw : 0.6));
      const trainEpisodes = [];
      const trainSources = [];
      const holdout = {};
      for (const [id, eps] of bySource) {
        const part = trainSlice(eps, fraction);
        trainEpisodes.push(...part);
        trainSources.push({ id, episodes: part.length, rows: part.reduce((a, ep) => a + ep.rows.length, 0) });
        holdout[id] = { from: part.length, total: eps.length };
      }
      trainEpisodes.push(...liveEps);
      if (args.observations) trainSources.push({ id: LIVE_ID, episodes: liveEps.length, rows: liveEps.reduce((a, ep) => a + ep.rows.length, 0) });
      const train = new Measurement(adapter, trainEpisodes, buckets);
      outputs.push([args['out-train'], JSON.stringify(train.calibration(trainSources, { trainFraction: fraction, holdout }), null, 1)]);
      result.trainEpisodes = trainEpisodes.length;
    }
    if (!result.adapterOk && fs.existsSync(args['out-json'])) {
      // a broken adapter must not wipe the calibration the policy reads — the earlier tables stay
      result.adapterDetail = `${result.adapterDetail} · kept the previous calibration.json`.slice(0, 1500);
    } else {
      for (const [file, text] of outputs) writeAtomic(file, text);
    }
    result.ok = true;
  } catch (err) {
    result.error = `Measuring the evidence failed: ${oneLine(err)}`;
  }
  out.emit(result);
  return result.ok ? 0 : 1;
}

main().then(
  (code) => exitWhenFlushed(code),
  (err) => {
    process.stderr.write(`${err && err.stack ? err.stack : err}\n`);
    exitWhenFlushed(1);
  },
);
