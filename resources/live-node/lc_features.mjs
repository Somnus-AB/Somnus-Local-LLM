// Feature helpers for LIVE policies — engine-owned, no dependencies (Somnus AI DevTool, SPEC-PHASE3.md §21.2).
// The run copies this file into `.localclaude/live/lc_features.mjs` and restores it after every builder session.
// Policies import it from the live folder:
//   const F = await import(pathToFileURL(path.join(process.env.LOCALCLAUDE_LIVE_DIR, 'lc_features.mjs')).href);
// Everything here is RELATIVE (fractions of the episode, z-scores and percentile ranks against a window, rates of
// change), so a policy never compares a raw signal with a magic constant.
//   elapsed_frac(elapsed, episodeSeconds) -> 0 … 1       zscore(values, x) -> (x − mean) / std (0 when std is 0)
//   pct_rank(values, x) -> share of values below x        rate_of_change(values, k) -> relative change over k steps
//   new Rolling(window): push(x) / mean() / std() / zscore(x?) / pct_rank(x?) / slope() / rate_of_change(k)
// camelCase aliases (elapsedFrac, pctRank, rateOfChange) are exported too.

function numbers(values) {
  const out = [];
  for (const v of values ?? []) {
    if (typeof v === 'boolean' || v === null || v === undefined) continue;
    const f = Number(v);
    if (Number.isFinite(f)) out.push(f);
  }
  return out;
}

export function elapsed_frac(elapsed, episodeSeconds) {
  const e = Number(elapsed);
  const total = Number(episodeSeconds);
  if (!Number.isFinite(e) || !Number.isFinite(total) || total <= 0) return 0;
  return Math.min(1, Math.max(0, e / total));
}

export function mean(values) {
  const nums = numbers(values);
  return nums.length ? nums.reduce((a, b) => a + b, 0) / nums.length : 0;
}

/** Population standard deviation (0 for fewer than 2 values). */
export function std(values) {
  const nums = numbers(values);
  if (nums.length < 2) return 0;
  const m = nums.reduce((a, b) => a + b, 0) / nums.length;
  return Math.sqrt(nums.reduce((acc, v) => acc + (v - m) ** 2, 0) / nums.length);
}

export function zscore(values, x) {
  const nums = numbers(values);
  const xs = numbers([x]);
  if (!nums.length || !xs.length) return 0;
  const m = nums.reduce((a, b) => a + b, 0) / nums.length;
  const s = nums.length > 1 ? Math.sqrt(nums.reduce((acc, v) => acc + (v - m) ** 2, 0) / nums.length) : 0;
  return s > 0 ? (xs[0] - m) / s : 0;
}

/** Share of `values` strictly below x plus half of the ties — 0 … 1 (0.5 for empty values). */
export function pct_rank(values, x) {
  const nums = numbers(values);
  const xs = numbers([x]);
  if (!nums.length || !xs.length) return 0.5;
  let below = 0;
  let ties = 0;
  for (const v of nums) {
    if (v < xs[0]) below++;
    else if (v === xs[0]) ties++;
  }
  return (below + 0.5 * ties) / nums.length;
}

/** (v[-1] − v[-1−k]) / |v[-1−k]| — the plain difference when that earlier value is 0; 0 with too few values. */
export function rate_of_change(values, k = 1) {
  const nums = numbers(values);
  const steps = Math.trunc(Number(k));
  if (!(steps >= 1) || nums.length <= steps) return 0;
  const now = nums[nums.length - 1];
  const before = nums[nums.length - 1 - steps];
  return before !== 0 ? (now - before) / Math.abs(before) : now - before;
}

/** Least-squares slope per step (0 with fewer than 2 values). */
export function slope(values) {
  const nums = numbers(values);
  const n = nums.length;
  if (n < 2) return 0;
  const xm = (n - 1) / 2;
  const ym = nums.reduce((a, b) => a + b, 0) / n;
  let sxx = 0;
  let sxy = 0;
  nums.forEach((y, i) => {
    sxx += (i - xm) ** 2;
    sxy += (i - xm) * (y - ym);
  });
  return sxx > 0 ? sxy / sxx : 0;
}

export class Rolling {
  constructor(window = 60) {
    this.window = Math.max(1, Math.trunc(Number(window)) || 1);
    this.values = [];
  }

  push(x) {
    for (const v of numbers([x])) {
      this.values.push(v);
      if (this.values.length > this.window) this.values.shift();
    }
    return this;
  }

  get length() {
    return this.values.length;
  }

  get full() {
    return this.values.length >= this.window;
  }

  get last() {
    return this.values.length ? this.values[this.values.length - 1] : null;
  }

  mean() {
    return mean(this.values);
  }

  std() {
    return std(this.values);
  }

  /** z-score of x against the window (default: the last pushed value against the earlier ones). */
  zscore(x) {
    if (x === undefined || x === null) {
      if (this.values.length < 2) return 0;
      return zscore(this.values.slice(0, -1), this.values[this.values.length - 1]);
    }
    return zscore(this.values, x);
  }

  pct_rank(x) {
    if (x === undefined || x === null) {
      if (this.values.length < 2) return 0.5;
      return pct_rank(this.values.slice(0, -1), this.values[this.values.length - 1]);
    }
    return pct_rank(this.values, x);
  }

  slope() {
    return slope(this.values);
  }

  rate_of_change(k = 1) {
    return rate_of_change(this.values, k);
  }
}

export const elapsedFrac = elapsed_frac;
export const pctRank = pct_rank;
export const rateOfChange = rate_of_change;

// ───────────────────────────── regime helpers (§22.3: "how far from a flip, in what weather") ─────────────────────────────
// Candles are rows like Binance klines: [open time, open, high, low, close, volume, close time, quote volume, trades,
// taker buy base volume, ...] — `context.binance_klines_1m` in a LIVE observation (oldest first).

function candleFloats(candles, index) {
  const out = [];
  for (const row of candles || []) {
    const v = Number(row?.[index]);
    if (Number.isFinite(v)) out.push(v);
  }
  return out;
}

/** Volatility of the BTC price PER SECOND (in % of price) from the closes of the last `minutes` candles (std of 1-minute log returns ÷ √60); 0 when fewer than 6 candles. */
export function sigma_from_candles(candles, minutes = 60) {
  const closes = candleFloats(candles, 4).slice(-(minutes + 1));
  if (closes.length < 7) return 0;
  const rets = [];
  for (let i = 1; i < closes.length; i++) if (closes[i - 1] > 0 && closes[i] > 0) rets.push(100 * Math.log(closes[i] / closes[i - 1]));
  return rets.length >= 6 ? std(rets) / Math.sqrt(60) : 0;
}

/** BTC volume of the last `recent` candles vs the average of the last `base` candles (1 = normal, < 0.7 quiet, > 1.5 busy). */
export function volume_ratio(candles, recent = 10, base = 60) {
  const vols = candleFloats(candles, 5);
  if (vols.length < Math.max(6, recent)) return 1;
  const b = vols.slice(-base);
  const r = vols.slice(-recent);
  const baseMean = b.reduce((a, x) => a + x, 0) / b.length;
  return baseMean > 0 ? r.reduce((a, x) => a + x, 0) / r.length / baseMean : 1;
}

/** Share of the last `minutes` candles' volume from aggressive BUYERS (0 … 1; 0.5 = balanced). */
export function taker_buy_share(candles, minutes = 10) {
  const vols = candleFloats(candles, 5).slice(-minutes);
  const buys = candleFloats(candles, 9).slice(-minutes);
  const total = vols.reduce((a, x) => a + x, 0);
  return total > 0 && buys.length === vols.length ? buys.reduce((a, x) => a + x, 0) / total : 0.5;
}

/** How far the leader is from a flip: |move| / (σ · √seconds left). ≥ 1.5 → a flip needs an unusual move; < 1 → ordinary. */
export function flip_z(movePct, sigmaPerSec, secondsLeft) {
  const m = Math.abs(Number(movePct));
  const s = Number(sigmaPerSec);
  const t = Math.max(1, Number(secondsLeft));
  return Number.isFinite(m) && s > 0 && Number.isFinite(t) ? m / (s * Math.sqrt(t)) : 0;
}

function erf(x) {
  const sign = Math.sign(x);
  x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return sign * y;
}

/** Probability that the side ahead by z is still ahead at the end if BTC just wanders: Φ(z). */
export function hold_probability(z) {
  const x = Number(z);
  return Number.isFinite(x) ? 0.5 * (1 + erf(x / Math.SQRT2)) : 0.5;
}

/** The round's weather in one object: sigma_hour, sigma_10m, sigma (max), vol_ratio, taker_buy_share, z, p_hold, leader, quiet, hour_utc. */
export function regime(candles, movePct, secondsLeft, hourUtc = null) {
  const sigmaHour = sigma_from_candles(candles, 60);
  const sigma10 = sigma_from_candles(candles, 10);
  const sigma = Math.max(sigmaHour, sigma10);
  const mv = Number.isFinite(Number(movePct)) ? Number(movePct) : 0;
  const z = flip_z(mv, sigma, secondsLeft);
  const vr = volume_ratio(candles);
  return { sigma_hour: sigmaHour, sigma_10m: sigma10, sigma, vol_ratio: vr, taker_buy_share: taker_buy_share(candles), z, p_hold: hold_probability(z), leader: mv > 0 ? 'Up' : mv < 0 ? 'Down' : null, quiet: vr < 0.7, hour_utc: hourUtc };
}
