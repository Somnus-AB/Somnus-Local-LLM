// Replays one Node policy version over the HOLDOUT part of the history sources (SPEC-PHASE3.md §21.6, §21.9) — same
// semantics and output as python/localclaude_live/history_replay.py.
// Usage: node history_replay.mjs --policy <dir> --adapter history_adapter.mjs --history past=C:/data/history [...]
//          [--episodes-from 0.6] [--episodes-to 1] [--max-episodes 400] [--calibration calibration-train.json]
//          [--reward reward.mjs] [--delay N] [--rules rules.json] [--sides Up,Down] [--slippage 0.01] [--max-rows 400000]
// Every history source is read through the adapter (historyEpisodes, episodes with a known outcome), put in time
// order (episode id, digit runs compared as numbers) and sliced to [--episodes-from, --episodes-to) — the part the
// train-only calibration (evidence --out-train) was NOT fitted on. The adapter's optional
//   export const FILL_DELAY_SECONDS = 2;   // seconds between an order and its fill (the desk: 2 s); default 0
//   export function syntheticObservation(episode, row, revealed, position) {}   // (alias synthetic_observation)
// turns each row into an observation shaped like the live feed's: `episode` = { id, source, outcome, rows }, `row` the
// current row, `revealed` = [[episodeId, outcome], …] of episodes that ended before this moment, `position` null when
// flat, else the position the replay holds { side, paid, shares, cost: 1, filledElapsed, markBid } (show it where the
// live feed shows open positions); return null when the source cannot look like the live feed. `position` is passed
// only when the function declares a 4th parameter (fn.length ≥ 4 or four names in its parameter list), else it is
// called with three arguments as before. Rows keep a `bid` map ({ side: best bid }) when the adapter's rows carry one.
// Never copy episode.outcome into the observation. Without the function the result is { ok: false, available: false }.
// Orders are blocked (LOCALCLAUDE_ACTION_MODE=shadow); params.json is respected; LOCALCLAUDE_CALIBRATION_PATH points
// lc_calibration at --calibration.
// Scoring (reference-reward semantics, with the desk's fill delay and early exits):
// - BUY: the FIRST "traded": true decision of an episode that is not a SELL names a side (keys side / outcome /
//   choice / direction / bet / position / token / buy / action / type / order; "BUY_UP" works). It fills at the first
//   row whose elapsed ≥ decision elapsed + FILL_DELAY_SECONDS at that row's price: paid = row.price[side] + --slippage
//   (capped at 0.99). No such row before the episode ends (none later, or at/after EPISODE_SECONDS) → not filled:
//   `lateOrders`, neither scored nor extra — the next traded decision may still enter. Later buys in the episode are
//   extraTrades; a trade without side or price is an unscoredTrade.
// - SELL: a "traded": true decision whose action / type / decision contains "SELL" (any case: "SELL", "SELL_UP") or
//   that carries sell: true — never read as a buy of the side it names. With an open position (filled; the sell names
//   its side or none) it sells at the held side's bid at the row FILL_DELAY_SECONDS later (row.bid[side] when the rows
//   carry bids, else max(0.01, price − 2 × slippage)): return bid × shares − 1 per $ (`earlyExits`,
//   `earlyExitReturn`); the round is then over (later traded decisions are extraTrades). A sell that cannot fill is a
//   lateOrder (the position settles); a sell without an open position is a `strayExit`.
// - SETTLEMENT: a position still open at the end earns 1/paid − 1 when its side won, −1 otherwise (`heldToSettlement`).
// --reward scores the stream with the reward module too (history windows like the live engine), reported under "reward".
// Last line: {"ok","available","sources":[{"id","episodes","trades","wins","extraTrades","unscoredTrades","lateOrders",
// "earlyExits","heldToSettlement","returnPerDollar","total","perEpisode"}],"episodes","decisions","trades","wins",
// "winPct","extraTrades","unscoredTrades","lateOrders","earlyExits","earlyExitReturn","heldToSettlement","strayExits",
// "fillDelaySeconds","positionAware","total","returnPerDollar","returnPerEpisode","maxDrawdownPerDollar","bySide",
// "byElapsedBucket","errors","policyErrors","explained","slippage","holdoutFrom","holdoutTo","reward","error"}.

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import {
  applyRules,
  callReward,
  decisionFields,
  effectiveDelay,
  exitWhenFlushed,
  historyWindow,
  installOrderGuard,
  loadPolicy,
  loadRewardModule,
  parseRules,
  setupStdio,
  shortError,
} from './protocol.mjs';

const MAX_SIGNALS = 40;
const SIDE_KEYS = ['side', 'outcome', 'choice', 'direction', 'bet', 'position', 'token', 'buy', 'action', 'type', 'order'];
const SELL_KEYS = ['action', 'type', 'decision'];
const MAX_ERRORS = 5;
const BUCKETS = 10;
const MAX_PAID = 0.99;
const MIN_BID = 0.01;
const EPS = 1e-9;

function num(value) {
  if (typeof value === 'boolean' || value === null || value === undefined) return null;
  const f = Number(value);
  return Number.isFinite(f) ? f : null;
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

// ───────────────────────────── the adapter (as evidence.mjs reads it) ─────────────────────────────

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
    const pick = (aliases) => aliases.map((a) => mod[a]).find((f) => typeof f === 'function') ?? null;
    this.historyEpisodes = pick(['historyEpisodes', 'history_episodes']);
    if (!this.historyEpisodes) throw new TypeError('the adapter must export historyEpisodes()');
    this.synthetic = pick(['syntheticObservation', 'synthetic_observation']);
    const d = num(mod.FILL_DELAY_SECONDS);
    this.fillDelay = d !== null && d > 0 ? d : 0;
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
    const row = { elapsed, signals, price };
    // the optional per-side best bid (what a held position sells at)
    if (raw.bid && typeof raw.bid === 'object' && !Array.isArray(raw.bid)) {
      const bid = {};
      let any = false;
      for (const [key, value] of Object.entries(raw.bid)) {
        const side = this.sideOf(key);
        if (side === null) continue;
        const b = num(value);
        bid[side] = b !== null && b >= 0 && b <= 1 ? b : null;
        any = true;
      }
      if (any) row.bid = bid;
    }
    return row;
  }
}

async function readHistory(adapter, sourceId, source, maxRows, rowsSoFar, problems) {
  const episodes = [];
  let total = rowsSoFar;
  try {
    const iterator = await adapter.historyEpisodes(source);
    for await (const raw of iterator ?? []) {
      if (!raw || typeof raw !== 'object') continue;
      const outcome = adapter.sideOf(raw.outcome);
      if (outcome === null) continue;
      const rows = [];
      for (const r of Array.isArray(raw.rows) ? raw.rows : []) {
        const row = adapter.normalizeRow(r);
        if (row) rows.push(row);
      }
      if (!rows.length) continue;
      rows.sort((a, b) => a.elapsed - b.elapsed);
      episodes.push({ id: raw.id, source: sourceId, outcome, rows });
      total += rows.length;
      if (total >= maxRows) {
        problems.note(`${sourceId}: stopped after ${maxRows} rows (--max-rows)`);
        break;
      }
    }
  } catch (err) {
    problems.error(`historyEpisodes(${sourceId})`, err);
  }
  return episodes;
}

/** Sort key chunks putting episode ids in time order (digit runs compare as numbers) — same as evidence.mjs. */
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

function sortEpisodes(episodes) {
  return episodes.map((ep, i) => [ep, i]).sort((a, b) => compareEpisodeIds(a[0].id, b[0].id) || a[1] - b[1]).map(([ep]) => ep);
}

// ───────────────────────────── scoring ─────────────────────────────

/** The side a traded decision names (one of `sides`), or null when the action does not say. */
function chosenSide(action, sides, depth = 0) {
  if (!action || typeof action !== 'object' || Array.isArray(action) || depth > 1) return null;
  const lower = new Map(sides.map((s) => [s.toLowerCase(), s]));
  const names = [...lower.keys()].sort((a, b) => b.length - a.length);
  for (const key of SIDE_KEYS) {
    const value = action[key];
    if (typeof value === 'string') {
      const text = value.trim().toLowerCase();
      if (lower.has(text)) return lower.get(text);
      for (const name of names) {
        const re = new RegExp(`(?<![a-z0-9])${name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}(?![a-z0-9])`);
        if (re.test(text)) return lower.get(name);
      }
    } else if (value && typeof value === 'object' && !Array.isArray(value)) {
      const found = chosenSide(value, sides, depth + 1);
      if (found !== null) return found;
    }
  }
  return null;
}

/** A decision that SELLS the open position: action / type / decision containing "sell", or sell: true. */
function isSell(action) {
  if (!action || typeof action !== 'object' || Array.isArray(action)) return false;
  if (action.sell === true) return true;
  return SELL_KEYS.some((key) => typeof action[key] === 'string' && action[key].toLowerCase().includes('sell'));
}

/** True when syntheticObservation declares a 4th parameter (the replay's position) or a rest parameter. */
function acceptsPosition(fn) {
  if (typeof fn !== 'function') return false;
  if (fn.length >= 4) return true;
  // fn.length stops at the first parameter with a default value — count the declared names instead
  let text = '';
  try {
    text = Function.prototype.toString.call(fn);
  } catch {
    return false;
  }
  const m = /^[^(]*\(([^)]*)\)/.exec(text) ?? /^\s*(?:async\s+)?([A-Za-z_$][\w$]*)\s*=>/.exec(text);
  if (!m) return false;
  if (m[1].includes('...')) return true;
  let depth = 0;
  let count = m[1].trim() ? 1 : 0;
  for (const ch of m[1]) {
    if ('([{'.includes(ch)) depth++;
    else if (')]}'.includes(ch)) depth--;
    else if (ch === ',' && depth === 0) count++;
  }
  if (/,\s*$/.test(m[1])) count--;
  return count >= 4;
}

/**
 * The row an order decided at rows[i] fills at: the first row whose elapsed ≥ rows[i].elapsed + delay (rows[i] itself
 * without a delay); null when the episode ends first (no such row, or it lies at/after EPISODE_SECONDS).
 */
function fillIndex(rows, i, delay, episodeSeconds) {
  if (delay <= 0) return i;
  const target = rows[i].elapsed + delay;
  for (let j = i + 1; j < rows.length; j++) {
    if (rows[j].elapsed >= target - EPS) return episodeSeconds !== null && rows[j].elapsed >= episodeSeconds ? null : j;
  }
  return null;
}

/** What the held side sells for at this row: row.bid[side] when the rows carry bids, else price − 2 × slippage (≥ 0.01). */
function bidOf(row, side, slippage) {
  const b = row.bid ? num(row.bid[side]) : null;
  if (b !== null) return b;
  const price = num(row.price[side]);
  return price === null ? null : Math.max(MIN_BID, price - 2 * slippage);
}

class Tally {
  constructor() {
    this.trades = 0;
    this.wins = 0;
    this.total = 0;
    this.episodes = 0;
    this.extra = 0;
    this.unscored = 0;
    this.late = 0;
    this.exits = 0;
    this.exitTotal = 0;
    this.held = 0;
    this.stray = 0;
  }

  add(ret) {
    this.trades++;
    if (ret > 0) this.wins++;
    this.total += ret;
  }

  perDollar() {
    return this.trades ? round6(this.total / this.trades) : null;
  }
}

const round6 = (x) => Math.round(x * 1e6) / 1e6;

function bucketEdges(episodeSeconds, maxElapsed) {
  const span = episodeSeconds ? episodeSeconds : Math.max(maxElapsed, 1);
  const width = span / BUCKETS;
  return Array.from({ length: BUCKETS + 1 }, (_, i) => round6(i * width));
}

function bucketIndex(elapsed, edges) {
  if (elapsed <= edges[0]) return 0;
  for (let i = 0; i < edges.length - 1; i++) if (elapsed < edges[i + 1]) return i;
  return edges.length - 2;
}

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

function fraction(value, fallback) {
  const n = Number(value);
  return value === undefined || value === '' || !Number.isFinite(n) ? fallback : Math.max(0, Math.min(1, n));
}

async function main() {
  const args = parseArgv(process.argv.slice(2));
  const out = setupStdio();
  process.env.LOCALCLAUDE_ACTION_MODE = 'shadow';
  installOrderGuard();
  if (args.calibration) process.env.LOCALCLAUDE_CALIBRATION_PATH = path.resolve(String(args.calibration));
  const slippage = Math.max(0, Number(args.slippage ?? 0.01) || 0);
  const fracFrom = fraction(args['episodes-from'], 0.6);
  const fracTo = Math.max(fracFrom, fraction(args['episodes-to'], 1));
  const maxEpisodes = Math.max(1, Number(args['max-episodes']) || 400);
  const maxRows = Math.max(1000, Number(args['max-rows']) || 400_000);
  const result = {
    ok: false,
    available: false,
    sources: [],
    episodes: 0,
    decisions: 0,
    trades: 0,
    wins: 0,
    winPct: null,
    extraTrades: 0,
    unscoredTrades: 0,
    lateOrders: 0,
    earlyExits: 0,
    earlyExitReturn: 0,
    heldToSettlement: 0,
    strayExits: 0,
    fillDelaySeconds: 0,
    positionAware: false,
    total: 0,
    returnPerDollar: null,
    returnPerEpisode: null,
    maxDrawdownPerDollar: 0,
    bySide: {},
    byElapsedBucket: [],
    errors: [],
    policyErrors: 0,
    explained: 0,
    slippage,
    holdoutFrom: fracFrom,
    holdoutTo: fracTo,
    reward: null,
    error: null,
  };
  const problems = new Problems();
  let adapter;
  try {
    const abs = path.resolve(String(args.adapter ?? ''));
    if (!args.adapter || !fs.existsSync(abs)) throw new Error(`${abs} does not exist`);
    adapter = new Adapter(await import(pathToFileURL(abs).href));
  } catch (err) {
    result.error = `The history adapter failed to load: ${oneLine(err)}`;
    out.emit(result);
    return 1;
  }
  if (!adapter.synthetic) {
    result.error = 'the history adapter has no syntheticObservation(episode, row, revealed) — history replay is not available for this run';
    out.emit(result);
    return 1;
  }
  result.available = true;
  const fillDelay = adapter.fillDelay;
  result.fillDelaySeconds = fillDelay;
  const positionAware = acceptsPosition(adapter.synthetic);
  result.positionAware = positionAware;
  const sides = [...adapter.sides];
  let policySides = sides;
  if (args.sides) {
    const names = String(args.sides).split(',').map((s) => s.trim()).filter(Boolean);
    if (names.length >= 2) policySides = [...names.slice(0, sides.length), ...sides.slice(names.length)];
  }
  const toAdapter = new Map(sides.map((s, i) => [policySides[i].toLowerCase(), s]));

  // the holdout slice of every source, in time order; trimmed proportionally to --max-episodes (newest kept)
  let selected = [];
  let totalRows = 0;
  for (const item of args.history) {
    const eq = String(item).indexOf('=');
    if (eq < 0) {
      problems.note(`--history ${JSON.stringify(item)} is not id=path`);
      continue;
    }
    const sourceId = String(item).slice(0, eq).trim() || `history${selected.length + 1}`;
    const source = String(item).slice(eq + 1).trim();
    if (!fs.existsSync(source)) {
      problems.note(`${sourceId}: path ${source} does not exist`);
      selected.push([sourceId, []]);
      continue;
    }
    const eps = await readHistory(adapter, sourceId, source, maxRows, totalRows, problems);
    totalRows += eps.reduce((a, ep) => a + ep.rows.length, 0);
    const ordered = sortEpisodes(eps);
    const n = ordered.length;
    const start = Math.floor(n * fracFrom);
    const end = fracTo >= 1 ? n : Math.floor(n * fracTo);
    selected.push([sourceId, ordered.slice(start, end)]);
  }
  const totalSelected = selected.reduce((a, [, eps]) => a + eps.length, 0);
  if (totalSelected > maxEpisodes) {
    selected = selected.map(([id, eps]) => {
      const keep = eps.length ? Math.max(1, Math.round((eps.length * maxEpisodes) / totalSelected)) : 0;
      return [id, keep ? eps.slice(-keep) : []];
    });
    problems.note(`trimmed to ${selected.reduce((a, [, e]) => a + e.length, 0)} episodes (--max-episodes ${maxEpisodes})`);
  }

  let loadedReward = null;
  let rules = [];
  try {
    if (args.reward) {
      loadedReward = await loadRewardModule(args.reward);
      rules = parseRules(args.rules, args.weights);
    }
  } catch (err) {
    result.error = `The reward module failed to load: ${shortError(err)}`;
    out.emit(result);
    return 1;
  }
  const rewardFn = loadedReward ? loadedReward.reward : null;
  const delay = rewardFn ? effectiveDelay(args.delay, loadedReward, 1) : 0;
  const missingMode = args.missing === 'null' ? 'null' : 'zero';
  const rewardTotals = [];
  let rewardErrors = 0;

  const overall = new Tally();
  const bySide = new Map(sides.map((s) => [s, new Tally()]));
  const bucketTrades = []; // [elapsed of the buy decision, return]
  let curve = 0;
  let peak = 0;
  let drawdown = 0;
  let maxElapsed = 0;
  let policyErrors = 0;
  const recordError = (episodeId, message) => {
    if (result.errors.length < MAX_ERRORS) result.errors.push({ episode: episodeId === null || episodeId === undefined ? null : String(episodeId), message: String(message).slice(0, 600) });
  };
  /** One scored entry closed (sold early or settled) with `ret` per $ staked. */
  const score = (tally, held, ret) => {
    tally.add(ret);
    overall.add(ret);
    bySide.get(held.side).add(ret);
    bucketTrades.push([held.elapsed, ret]);
    maxElapsed = Math.max(maxElapsed, held.elapsed);
    curve += ret;
    peak = Math.max(peak, curve);
    drawdown = Math.max(drawdown, peak - curve);
  };
  /** The open position as the adapter receives it (a fresh object every row). */
  const positionView = (held, row) => {
    const mark = bidOf(row, held.side, slippage);
    return { side: held.side, paid: round6(held.paid), shares: round6(held.shares), cost: 1, filledElapsed: held.filled, markBid: mark === null ? null : round6(mark) };
  };

  for (const [sourceId, eps] of selected) {
    const tally = new Tally();
    tally.episodes = eps.length;
    const stateDir = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-history-replay-'));
    try {
      let policy;
      try {
        policy = await loadPolicy(args.policy, stateDir);
      } catch (err) {
        result.error = `The policy failed to load: ${shortError(err)}`;
        out.emit(result);
        return 1;
      }
      const revealed = [];
      const entries = [];
      let seq = 0;
      for (const ep of eps) {
        const rows = ep.rows;
        const episodeView = { id: ep.id, source: ep.source, outcome: ep.outcome, rows };
        let entered = false; // the round's one entry happened (filled, or traded without a side / price)
        let done = false; // sold early: the round is over for the policy
        let held = null; // the position after a filled buy
        for (let i = 0; i < rows.length; i++) {
          const row = rows[i];
          const openPosition = held !== null && !done && row.elapsed >= held.filled - EPS ? held : null;
          let observation;
          try {
            observation = positionAware
              ? await adapter.synthetic(episodeView, row, [...revealed], openPosition ? positionView(openPosition, row) : null)
              : await adapter.synthetic(episodeView, row, [...revealed]);
          } catch (err) {
            problems.error('syntheticObservation', err);
            continue;
          }
          if (observation === null || observation === undefined) continue;
          seq++;
          result.decisions++;
          let action = null;
          try {
            action = await policy.act(observation);
          } catch (err) {
            policyErrors++;
            recordError(ep.id, shortError(err, 600));
          }
          const fields = decisionFields(action);
          if (fields.reasoning !== null && fields.signals !== null) result.explained++;
          if (fields.traded) {
            if (done) tally.extra++;
            else if (isSell(action)) {
              // never a buy of the side it names: it closes the open position, or it is a stray exit
              const named = chosenSide(action, policySides);
              const side = named ? (toAdapter.get(named.toLowerCase()) ?? null) : null;
              if (openPosition === null || (side !== null && side !== openPosition.side)) tally.stray++;
              else {
                const j = fillIndex(rows, i, fillDelay, adapter.episodeSeconds);
                const bid = j !== null ? bidOf(rows[j], openPosition.side, slippage) : null;
                if (bid === null) {
                  tally.late++;
                  if (j !== null) recordError(ep.id, `no bid or price for ${openPosition.side} at elapsed ${rows[j].elapsed} — the sell could not fill; the position settles`);
                } else {
                  const ret = bid * openPosition.shares - 1;
                  tally.exits++;
                  tally.exitTotal += ret;
                  score(tally, openPosition, ret);
                  done = true;
                }
              }
            } else if (entered) tally.extra++;
            else {
              const named = chosenSide(action, policySides);
              const side = named ? (toAdapter.get(named.toLowerCase()) ?? null) : null;
              if (side === null) {
                entered = true;
                tally.unscored++;
                recordError(ep.id, `the decision said traded but named no side (action keys: ${action && typeof action === 'object' ? Object.keys(action).sort().slice(0, 12).join(', ') : typeof action})`);
              } else {
                const j = fillIndex(rows, i, fillDelay, adapter.episodeSeconds);
                if (j === null) tally.late++; // the round ends before the fill: not scored, the policy may try again
                else {
                  entered = true;
                  const price = rows[j].price[side] ?? null;
                  if (price === null) {
                    tally.unscored++;
                    recordError(ep.id, `no price for ${side} at elapsed ${rows[j].elapsed} — the trade could not be scored`);
                  } else {
                    const paid = Math.min(MAX_PAID, price + slippage);
                    held = { side, paid, shares: 1 / paid, filled: rows[j].elapsed, elapsed: row.elapsed };
                  }
                }
              }
            }
          }
          if (rewardFn) {
            entries.push({ seq, observation, action });
            const scored = entries.length - 1 - delay;
            if (scored >= 0) {
              const { history, t } = historyWindow(entries, scored, delay);
              try {
                const raw = await callReward(rewardFn, history, t);
                const applied = applyRules(raw, rules, missingMode);
                if (applied.total !== null) rewardTotals.push(applied.total);
              } catch (err) {
                rewardErrors++;
                if (rewardErrors === 1) recordError(ep.id, `reward: ${shortError(err, 600)}`);
              }
              const stale = scored - 128;
              if (stale >= 0 && entries[stale].observation !== null) entries[stale] = { seq: entries[stale].seq, observation: null, action: null };
            }
          }
        }
        if (held !== null && !done) {
          tally.held++;
          score(tally, held, held.side === ep.outcome ? 1 / held.paid - 1 : -1);
        }
        revealed.push([ep.id, ep.outcome]);
      }
    } finally {
      fs.rmSync(stateDir, { recursive: true, force: true });
    }
    result.sources.push({
      id: sourceId,
      episodes: tally.episodes,
      trades: tally.trades,
      wins: tally.wins,
      extraTrades: tally.extra,
      unscoredTrades: tally.unscored,
      lateOrders: tally.late,
      earlyExits: tally.exits,
      heldToSettlement: tally.held,
      returnPerDollar: tally.perDollar(),
      total: round6(tally.total),
      perEpisode: tally.episodes ? round6(tally.total / tally.episodes) : null,
    });
    overall.episodes += tally.episodes;
    overall.extra += tally.extra;
    overall.unscored += tally.unscored;
    overall.late += tally.late;
    overall.exits += tally.exits;
    overall.exitTotal += tally.exitTotal;
    overall.held += tally.held;
    overall.stray += tally.stray;
  }

  const edges = bucketEdges(adapter.episodeSeconds, maxElapsed);
  const byBucket = Array.from({ length: BUCKETS }, () => new Tally());
  for (const [elapsed, ret] of bucketTrades) byBucket[bucketIndex(elapsed, edges)].add(ret);
  result.byElapsedBucket = byBucket
    .map((b, i) => ({ bucket: `${edges[i].toFixed(0)}–${edges[i + 1].toFixed(0)} s`, from: edges[i], to: edges[i + 1], trades: b.trades, wins: b.wins, returnPerDollar: b.perDollar() }))
    .filter((b) => b.trades);
  result.bySide = Object.fromEntries([...bySide].map(([s, t]) => [s, { trades: t.trades, wins: t.wins, returnPerDollar: t.perDollar() }]));
  result.episodes = overall.episodes;
  result.trades = overall.trades;
  result.wins = overall.wins;
  result.winPct = overall.trades ? Math.round((10000 * overall.wins) / overall.trades) / 100 : null;
  result.extraTrades = overall.extra;
  result.unscoredTrades = overall.unscored;
  result.lateOrders = overall.late;
  result.earlyExits = overall.exits;
  result.earlyExitReturn = round6(overall.exitTotal);
  result.heldToSettlement = overall.held;
  result.strayExits = overall.stray;
  result.total = round6(overall.total);
  result.returnPerDollar = overall.perDollar();
  result.returnPerEpisode = overall.episodes ? round6(overall.total / overall.episodes) : null;
  result.maxDrawdownPerDollar = round6(drawdown);
  result.policyErrors = policyErrors;
  if (rewardFn) {
    const total = rewardTotals.reduce((a, b) => a + b, 0);
    result.reward = { delay, steps: rewardTotals.length, total: round6(total), perEpisode: overall.episodes ? round6(total / overall.episodes) : null, errors: rewardErrors };
  }
  const notes = problems.lines();
  if (overall.episodes === 0) result.error = `no history episode with an outcome in the holdout slice${notes.length ? ` (${notes.join(' · ')})` : ''}`;
  else if (notes.length) result.notes = notes;
  // errors are reported, not fatal: a policy that fails on some rows still gets its figures (policyErrors says how many)
  result.ok = overall.episodes > 0;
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
