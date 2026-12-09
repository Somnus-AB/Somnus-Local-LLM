import fs from 'node:fs';
import path from 'node:path';
import type { LiveRuntime } from '../../src/server/reinforce/live/paths';

/**
 * Synthetic history for the evidence tests (SPEC-PHASE3.md §21.2): 5-minute episodes, one row every 5 s. The signal
 * `chg_pct` is noise in the first half; from 150 s on its sign predicts the outcome 75 % of the time, and the price
 * of the side it points to LAGS: it is 0.65 (so buying that side has an edge of about +0.10 per $ of payout).
 * `noise` never tells anything. Each episode is one JSON file `episode_<n>.json`:
 * `{ id, outcome, rows: [{ t, chg_pct, noise, price_up }] }`.
 */

export const EPISODE_SECONDS = 300;
export const ROW_EVERY = 5;

function lcg(seed: number): () => number {
  let state = seed >>> 0 || 1;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
}

export interface SyntheticEpisode {
  id: string;
  outcome: 'Up' | 'Down';
  /** `bid_up` / `bid_down`: the best bids (what a held side sells for, §21.9) — only the scripted episodes carry them */
  rows: { t: number; chg_pct: number; noise: number; price_up: number; bid_up?: number; bid_down?: number }[];
}

export function syntheticEpisode(index: number, rand: () => number): SyntheticEpisode {
  const outcome: 'Up' | 'Down' = rand() < 0.5 ? 'Up' : 'Down';
  const sign = outcome === 'Up' ? 1 : -1;
  const rows: SyntheticEpisode['rows'] = [];
  // the signal's side for the second half: right 75 % of the time
  const lateSign = rand() < 0.75 ? sign : -sign;
  const magnitude = 0.01 + rand() * 0.06;
  for (let t = 0; t < EPISODE_SECONDS; t += ROW_EVERY) {
    const early = t < EPISODE_SECONDS / 2;
    const chg = early ? (rand() - 0.5) * 0.02 : lateSign * magnitude * (0.8 + 0.4 * rand());
    // the market prices the signal's side at 0.65 when the signal is strong, else near 0.5 (it lags the 75 % truth)
    const priceSignalSide = early ? 0.5 + (rand() - 0.5) * 0.1 : 0.65;
    const price_up = chg > 0 ? priceSignalSide : 1 - priceSignalSide;
    rows.push({ t, chg_pct: Math.round(chg * 1e5) / 1e5, noise: Math.round((rand() - 0.5) * 2e4) / 1e4, price_up: Math.round(price_up * 1000) / 1000 });
  }
  return { id: `ep${index}`, outcome, rows };
}

/** Writes `count` synthetic episodes into `dir` (one JSON file each). */
export function writeSyntheticHistory(dir: string, count: number, seed = 7): SyntheticEpisode[] {
  fs.mkdirSync(dir, { recursive: true });
  const rand = lcg(seed);
  const episodes: SyntheticEpisode[] = [];
  for (let i = 0; i < count; i++) {
    const ep = syntheticEpisode(i, rand);
    episodes.push(ep);
    fs.writeFileSync(path.join(dir, `episode_${String(i).padStart(4, '0')}.json`), JSON.stringify(ep));
  }
  return episodes;
}

/** Writes the given episodes into `dir` (one JSON file each, in order). */
export function writeEpisodes(dir: string, episodes: SyntheticEpisode[]): SyntheticEpisode[] {
  fs.mkdirSync(dir, { recursive: true });
  episodes.forEach((ep, i) => fs.writeFileSync(path.join(dir, `episode_${String(i).padStart(4, '0')}.json`), JSON.stringify(ep)));
  return episodes;
}

/**
 * Scripted rows for the realistic-replay tests (SPEC-PHASE3.md §21.9): the Up price is 0.5 except 0.40 at 100 s,
 * 0.45 at 101 s, 0.48 at 102–104 s, 0.58 at 150 s, 0.60 at 151 s and 0.62 at 152 s. With `bids` every row carries
 * bid_up = price_up − 0.02 and bid_down = (1 − price_up) − 0.02, except bid_up 0.55 at 150 s and 0.61 at 152 s.
 * Rows at 0, 50, 100, 101, 102, 104, 150, 151, 152, 160, 200, 250, 298, 299 and 300 s.
 */
export const SCRIPTED_TIMES = [0, 50, 100, 101, 102, 104, 150, 151, 152, 160, 200, 250, 298, 299, 300];
const SCRIPTED_UP: Record<number, number> = { 100: 0.4, 101: 0.45, 102: 0.48, 104: 0.48, 150: 0.58, 151: 0.6, 152: 0.62 };
const SCRIPTED_BID_UP: Record<number, number> = { 150: 0.55, 152: 0.61 };

export function scriptedEpisode(id: string, outcome: 'Up' | 'Down', bids: boolean): SyntheticEpisode {
  const r3 = (x: number) => Math.round(x * 1000) / 1000;
  const rows = SCRIPTED_TIMES.map((t) => {
    const price_up = SCRIPTED_UP[t] ?? 0.5;
    const row: SyntheticEpisode['rows'][number] = { t, chg_pct: 0, noise: 0, price_up };
    if (bids) {
      row.bid_up = SCRIPTED_BID_UP[t] ?? r3(price_up - 0.02);
      row.bid_down = r3(1 - price_up - 0.02);
    }
    return row;
  });
  return { id, outcome, rows };
}

/**
 * Live observations in the paper-desk style: `{ round: { slug, elapsed, chg_pct, noise, price_up }, rounds: [{ slug,
 * outcome }] }` — `rounds` lists settled rounds, so the outcome of round k is revealed by the observations of round k+1.
 * Returns `{seq, at, observation}` lines.
 */
export function liveObservationLines(episodes: SyntheticEpisode[], opts: { startAt?: number; every?: number } = {}): string[] {
  const every = opts.every ?? ROW_EVERY;
  const startAt = opts.startAt ?? 1_700_000_000_000;
  const lines: string[] = [];
  let seq = 0;
  const settled: { slug: string; outcome: string }[] = [];
  for (const ep of episodes) {
    for (const row of ep.rows) {
      seq++;
      const observation = {
        round: { slug: `live-${ep.id}`, elapsed: row.t, chg_pct: row.chg_pct, noise: row.noise, price_up: row.price_up },
        rounds: settled.slice(-3),
      };
      lines.push(JSON.stringify({ seq, at: startAt + seq * every * 1000, observation }));
    }
    settled.push({ slug: `live-${ep.id}`, outcome: ep.outcome });
  }
  return lines;
}

/**
 * The history adapter for the synthetic data, per runtime (the contract of SPEC-PHASE3.md §21.2). It includes the
 * optional `synthetic_observation` of §21.6 — observations shaped exactly like {@link liveObservationLines} (round
 * slug `hist-<id>`, the settled results of earlier episodes under `rounds`) — unless `noSynthetic` is set. Rows carry
 * `bid` when the episode rows have bid_up / bid_down (round.bid_up / bid_down in observations). §21.9: `fillDelay`
 * declares FILL_DELAY_SECONDS; `withPosition` makes synthetic_observation take the 4th parameter `position` and put it
 * under `position` in the observation (Node: `'default'` declares it as `position = null`, so fn.length is 3).
 */
export function historyAdapterSource(
  runtime: LiveRuntime,
  opts: { broken?: boolean; noEpisodeLength?: boolean; noSynthetic?: boolean; fillDelay?: number; withPosition?: boolean | 'default' } = {},
): string {
  const episodeSeconds = opts.noEpisodeLength ? (runtime === 'python' ? 'None' : 'null') : String(EPISODE_SECONDS);
  if (runtime === 'python') {
    if (opts.broken) return 'SIDES = ["Up", "Down"]\nEPISODE_SECONDS = 300\n\ndef history_episodes(path):\n    raise RuntimeError("cannot read the history")\n\ndef live_row(observation):\n    return None\n\ndef live_episode_id(observation):\n    return None\n\ndef live_outcome(observation):\n    return None\n';
    const synthetic = opts.noSynthetic
      ? []
      : [
          '',
          '',
          opts.withPosition ? 'def synthetic_observation(episode, row, revealed, position=None):' : 'def synthetic_observation(episode, row, revealed):',
          '    signals = row.get("signals") or {}',
          '    obs = {',
          '        "round": {"slug": f"hist-{episode[\'id\']}", "elapsed": row["elapsed"], "chg_pct": signals.get("chg_pct", 0), "noise": signals.get("noise", 0), "price_up": (row.get("price") or {}).get("Up")},',
          '        "rounds": [{"slug": f"hist-{eid}", "outcome": outcome} for eid, outcome in revealed[-3:]],',
          '    }',
          '    bid = row.get("bid")',
          '    if isinstance(bid, dict):',
          '        obs["round"]["bid_up"] = bid.get("Up")',
          '        obs["round"]["bid_down"] = bid.get("Down")',
          ...(opts.withPosition ? ['    obs["position"] = position'] : []),
          '    return obs',
        ];
    return [
      'import json, os',
      '',
      'SIDES = ["Up", "Down"]',
      `EPISODE_SECONDS = ${episodeSeconds}`,
      ...(opts.fillDelay !== undefined ? [`FILL_DELAY_SECONDS = ${opts.fillDelay}`] : []),
      '',
      '',
      'def _row(r):',
      '    up = r.get("price_up")',
      '    row = {',
      '        "elapsed": r["t"],',
      '        "signals": {"chg_pct": r["chg_pct"], "noise": r["noise"]},',
      '        "price": {"Up": up, "Down": (round(1 - up, 3) if isinstance(up, (int, float)) else None)},',
      '    }',
      '    if r.get("bid_up") is not None or r.get("bid_down") is not None:',
      '        row["bid"] = {"Up": r.get("bid_up"), "Down": r.get("bid_down")}',
      '    return row',
      '',
      '',
      'def history_episodes(path):',
      '    files = sorted(os.listdir(path)) if os.path.isdir(path) else [path]',
      '    for name in files:',
      '        if not name.endswith(".json"):',
      '            continue',
      '        with open(os.path.join(path, name) if os.path.isdir(path) else name, "r", encoding="utf-8") as fh:',
      '            ep = json.load(fh)',
      '        yield {"id": ep["id"], "source": "synthetic", "outcome": ep.get("outcome"), "rows": [_row(r) for r in ep["rows"]]}',
      '',
      '',
      'def live_row(observation):',
      '    r = observation.get("round") if isinstance(observation, dict) else None',
      '    if not isinstance(r, dict) or "elapsed" not in r:',
      '        return None',
      '    return _row({"t": r["elapsed"], "chg_pct": r.get("chg_pct", 0), "noise": r.get("noise", 0), "price_up": r.get("price_up"), "bid_up": r.get("bid_up"), "bid_down": r.get("bid_down")})',
      '',
      '',
      'def live_episode_id(observation):',
      '    r = observation.get("round") if isinstance(observation, dict) else None',
      '    return r.get("slug") if isinstance(r, dict) else None',
      '',
      '',
      'def live_outcome(observation):',
      '    rounds = observation.get("rounds") if isinstance(observation, dict) else None',
      '    if not rounds:',
      '        return None',
      '    last = rounds[-1]',
      '    return (last.get("slug"), last.get("outcome")) if last.get("outcome") in SIDES else None',
      ...synthetic,
      '',
    ].join('\n');
  }
  if (opts.broken) {
    return "export const SIDES = ['Up', 'Down'];\nexport const EPISODE_SECONDS = 300;\nexport async function* historyEpisodes() { throw new Error('cannot read the history'); }\nexport function liveRow() { return null; }\nexport function liveEpisodeId() { return null; }\nexport function liveOutcome() { return null; }\n";
  }
  const params = opts.withPosition === 'default' ? 'episode, row, revealed, position = null' : opts.withPosition ? 'episode, row, revealed, position' : 'episode, row, revealed';
  const synthetic = opts.noSynthetic
    ? []
    : [
        '',
        `export function syntheticObservation(${params}) {`,
        '  const signals = row.signals ?? {};',
        '  const obs = {',
        '    round: { slug: `hist-${episode.id}`, elapsed: row.elapsed, chg_pct: signals.chg_pct ?? 0, noise: signals.noise ?? 0, price_up: (row.price ?? {}).Up ?? null },',
        '    rounds: revealed.slice(-3).map(([id, outcome]) => ({ slug: `hist-${id}`, outcome })),',
        '  };',
        '  if (row.bid) {',
        '    obs.round.bid_up = row.bid.Up ?? null;',
        '    obs.round.bid_down = row.bid.Down ?? null;',
        '  }',
        ...(opts.withPosition ? ['  obs.position = position ?? null;'] : []),
        '  return obs;',
        '}',
      ];
  return [
    "import fs from 'node:fs';",
    "import path from 'node:path';",
    '',
    "export const SIDES = ['Up', 'Down'];",
    `export const EPISODE_SECONDS = ${episodeSeconds};`,
    ...(opts.fillDelay !== undefined ? [`export const FILL_DELAY_SECONDS = ${opts.fillDelay};`] : []),
    '',
    'function row(r) {',
    '  const up = r.price_up;',
    "  const out = { elapsed: r.t, signals: { chg_pct: r.chg_pct, noise: r.noise }, price: { Up: up, Down: typeof up === 'number' ? Math.round((1 - up) * 1000) / 1000 : null } };",
    '  if (r.bid_up != null || r.bid_down != null) out.bid = { Up: r.bid_up ?? null, Down: r.bid_down ?? null };',
    '  return out;',
    '}',
    '',
    'export async function* historyEpisodes(source) {',
    '  const files = fs.statSync(source).isDirectory() ? fs.readdirSync(source).sort().map((f) => path.join(source, f)) : [source];',
    '  for (const file of files) {',
    "    if (!file.endsWith('.json')) continue;",
    "    const ep = JSON.parse(fs.readFileSync(file, 'utf8'));",
    "    yield { id: ep.id, source: 'synthetic', outcome: ep.outcome ?? null, rows: ep.rows.map(row) };",
    '  }',
    '}',
    '',
    'export function liveRow(observation) {',
    '  const r = observation && observation.round;',
    "  if (!r || typeof r.elapsed !== 'number') return null;",
    '  return row({ t: r.elapsed, chg_pct: r.chg_pct ?? 0, noise: r.noise ?? 0, price_up: r.price_up, bid_up: r.bid_up, bid_down: r.bid_down });',
    '}',
    '',
    'export function liveEpisodeId(observation) {',
    '  return observation && observation.round ? observation.round.slug ?? null : null;',
    '}',
    '',
    'export function liveOutcome(observation) {',
    '  const rounds = observation && observation.rounds;',
    '  if (!Array.isArray(rounds) || !rounds.length) return null;',
    '  const last = rounds[rounds.length - 1];',
    '  return SIDES.includes(last.outcome) ? [last.slug, last.outcome] : null;',
    '}',
    ...synthetic,
    '',
  ].join('\n');
}

/**
 * Toy policies for the history replay tests (§21.6), per runtime. `edge`: buys the side the calibration favours once
 * per round from half the round on when the edge clears `min_edge` — and ONLY when the loaded table is a train-only
 * table (`trainFraction` present), so a replay without `--calibration` holds (that is how the tests see the
 * LOCALCLAUDE_CALIBRATION_PATH override). `every`: the same without the once-per-round record (re-enters every row).
 * `against`: buys the side AGAINST chg_pct once per round. `never`: holds. `broken`: throws on every observation.
 * Observations are the paper-desk shape `{ round: { slug, elapsed, chg_pct, noise, price_up }, rounds }`.
 * `script` (§21.9) follows `params.json` → `plan`: a list of {@link PlanStep} — each step fires once per round, at the
 * first observation whose elapsed ≥ `at` (and, with `when_position`, only while the observation's `position` matches
 * those fields; `{}` = any open position), returning its `action`.
 */
export type HistoryToyPolicy = 'edge' | 'every' | 'against' | 'never' | 'broken' | 'script';

export interface PlanStep {
  at: number;
  action: Record<string, unknown>;
  when_position?: Record<string, unknown>;
}

function scriptPolicySource(runtime: LiveRuntime): string {
  if (runtime === 'python') {
    return [
      'class Policy:',
      '    def __init__(self, state_dir, params=None):',
      '        self.plan = list((params or {}).get("plan") or [])',
      '        self.fired = set()',
      '',
      '    @staticmethod',
      '    def _match(have, want):',
      '        if isinstance(want, (int, float)) and not isinstance(want, bool):',
      '            return isinstance(have, (int, float)) and not isinstance(have, bool) and abs(have - want) < 1e-6',
      '        return have == want',
      '',
      '    def act(self, observation):',
      '        r = observation.get("round") or {}',
      '        elapsed = r.get("elapsed") or 0',
      '        position = observation.get("position")',
      '        for i, step in enumerate(self.plan):',
      '            if (r.get("slug"), i) in self.fired or elapsed < step.get("at", 0):',
      '                continue',
      '            need = step.get("when_position")',
      '            if need is not None and (not isinstance(position, dict) or not all(self._match(position.get(k), v) for k, v in need.items())):',
      '                continue',
      '            self.fired.add((r.get("slug"), i))',
      '            return dict(step["action"], reasoning=f"plan step {i}", signals={"elapsed": elapsed})',
      '        return {"action": "HOLD", "traded": False, "reasoning": "waiting for the plan", "signals": {"elapsed": elapsed}}',
      '',
    ].join('\n');
  }
  return [
    'export function createPolicy(stateDir, params) {',
    '  const plan = Array.isArray(params && params.plan) ? params.plan : [];',
    '  const fired = new Set();',
    "  const match = (have, want) => (typeof want === 'number' ? typeof have === 'number' && Math.abs(have - want) < 1e-6 : have === want);",
    '  return {',
    '    act(observation) {',
    '      const r = (observation && observation.round) || {};',
    "      const elapsed = typeof r.elapsed === 'number' ? r.elapsed : 0;",
    '      const position = observation ? observation.position : null;',
    '      for (let i = 0; i < plan.length; i++) {',
    '        const step = plan[i];',
    '        const key = `${r.slug}#${i}`;',
    '        if (fired.has(key) || elapsed < (step.at ?? 0)) continue;',
    '        const need = step.when_position;',
    "        if (need !== undefined && need !== null && (!position || typeof position !== 'object' || !Object.entries(need).every(([k, v]) => match(position[k], v)))) continue;",
    '        fired.add(key);',
    '        return { ...step.action, reasoning: `plan step ${i}`, signals: { elapsed } };',
    '      }',
    "      return { action: 'HOLD', traded: false, reasoning: 'waiting for the plan', signals: { elapsed } };",
    '    },',
    '  };',
    '}',
    '',
  ].join('\n');
}

export function historyToyPolicySource(runtime: LiveRuntime, kind: HistoryToyPolicy): string {
  if (kind === 'script') return scriptPolicySource(runtime);
  if (runtime === 'python') {
    if (kind === 'never') return 'class Policy:\n    def __init__(self, state_dir, params=None):\n        pass\n\n    def act(self, observation):\n        return {"action": "HOLD", "traded": False, "reasoning": "never trades", "signals": {"elapsed": (observation.get("round") or {}).get("elapsed", 0)}}\n';
    if (kind === 'broken') return 'class Policy:\n    def __init__(self, state_dir, params=None):\n        pass\n\n    def act(self, observation):\n        raise RuntimeError("boom")\n';
    return [
      'import os, sys',
      'sys.path.insert(0, os.environ["LOCALCLAUDE_LIVE_DIR"])',
      'import lc_calibration as C',
      '',
      'SIGNAL_WEIGHTS = {"edge": 1}',
      'THRESHOLDS = {"edge": 0.02}',
      '',
      '',
      'class Policy:',
      '    def __init__(self, state_dir, params=None):',
      '        # (the harness sets self.params to the loaded params.json — keep the presets under another name)',
      '        self.presets = {"min_edge": 0.02, "entry_window": [0.5, 0.95], **(params or {})}',
      '        self.last_round = None',
      '',
      '    def act(self, observation):',
      '        r = observation.get("round") or {}',
      '        elapsed = r.get("elapsed") or 0',
      '        frac = elapsed / 300.0',
      '        up = r.get("price_up")',
      '        prices = {"Up": up, "Down": (round(1 - up, 3) if isinstance(up, (int, float)) else None)}',
      '        in_window = self.presets["entry_window"][0] <= frac <= self.presets["entry_window"][1]',
      ...(kind === 'against'
        ? [
            '        chg = r.get("chg_pct") or 0',
            '        side = "Down" if chg > 0 else "Up"',
            '        trade = in_window and chg != 0 and r.get("slug") != self.last_round',
            '        edge = 0.0',
          ]
        : [
            '        table = C.load()',
            '        est = C.estimate(elapsed, {"chg_pct": r.get("chg_pct") or 0, "noise": r.get("noise") or 0}, prices, table=table)',
            '        edge = -1.0 if est["edge"] is None else est["edge"]',
            '        side = est["side"] or "Up"',
            `        trade = in_window and edge >= self.presets["min_edge"] and bool(table and table.get("trainFraction") is not None)${kind === 'every' ? '' : ' and r.get("slug") != self.last_round'}`,
          ]),
      '        if trade:',
      '            self.last_round = r.get("slug")',
      '        return {"action": "BUY" if trade else "HOLD", "side": side, "traded": trade, "reasoning": f"edge {edge:.3f}" if trade else "holding", "signals": {"edge": edge, "frac": frac}}',
      '',
    ].join('\n');
  }
  if (kind === 'never') return "export function createPolicy() { return { act(observation) { return { action: 'HOLD', traded: false, reasoning: 'never trades', signals: { elapsed: (observation.round || {}).elapsed ?? 0 } }; } }; }\n";
  if (kind === 'broken') return "export function createPolicy() { return { act() { throw new Error('boom'); } }; }\n";
  return [
    "import path from 'node:path';",
    "import { pathToFileURL } from 'node:url';",
    "const C = await import(pathToFileURL(path.join(process.env.LOCALCLAUDE_LIVE_DIR, 'lc_calibration.mjs')).href);",
    'export const SIGNAL_WEIGHTS = { edge: 1 };',
    'export const THRESHOLDS = { edge: 0.02 };',
    'export function createPolicy(stateDir, params) {',
    '  const p = { min_edge: 0.02, entry_window: [0.5, 0.95], ...(params || {}) };',
    '  let lastRound = null;',
    '  return {',
    '    act(observation) {',
    '      const r = (observation && observation.round) || {};',
    '      const elapsed = typeof r.elapsed === "number" ? r.elapsed : 0;',
    '      const frac = elapsed / 300;',
    '      const up = typeof r.price_up === "number" ? r.price_up : null;',
    '      const prices = { Up: up, Down: up === null ? null : Math.round((1 - up) * 1000) / 1000 };',
    '      const inWindow = frac >= p.entry_window[0] && frac <= p.entry_window[1];',
    ...(kind === 'against'
      ? [
          '      const chg = r.chg_pct ?? 0;',
          "      const side = chg > 0 ? 'Down' : 'Up';",
          '      const trade = inWindow && chg !== 0 && r.slug !== lastRound;',
          '      const edge = 0;',
        ]
      : [
          '      const table = C.load();',
          '      const est = C.estimate(elapsed, { chg_pct: r.chg_pct ?? 0, noise: r.noise ?? 0 }, prices, null, table);',
          '      const edge = est.edge === null ? -1 : est.edge;',
          "      const side = est.side ?? 'Up';",
          `      const trade = inWindow && edge >= p.min_edge && !!(table && table.trainFraction !== undefined)${kind === 'every' ? '' : ' && r.slug !== lastRound'};`,
        ]),
    '      if (trade) lastRound = r.slug;',
    "      return { action: trade ? 'BUY' : 'HOLD', side, traded: trade, reasoning: trade ? `edge ${edge.toFixed(3)}` : 'holding', signals: { edge, frac } };",
    '    },',
    '  };',
    '}',
    '',
  ].join('\n');
}

export function historyAdapterFileName(runtime: LiveRuntime): string {
  return runtime === 'python' ? 'history_adapter.py' : 'history_adapter.mjs';
}
