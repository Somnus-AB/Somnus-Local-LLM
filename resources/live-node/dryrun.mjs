// Dry run of a Node policy + reward function over up to 20 recorded or sample observations — same semantics as
// python/localclaude_live/dryrun.py.
// Usage: node dryrun.mjs --policy <dir> [--reward reward.mjs] [--rules rules.json] [--delay 1]
//          [--data observations.jsonl] [--samples sample_observations.jsonl] [--count 20] [--missing zero|null]
// --delay defaults to the REWARD_DELAY_STEPS the reward module declares (else 1).
// Prints {"ok","source","observations","steps","scored","summary","errors","rewardErrors","missingRules","meanReward",
//         "actions","error","trades","explained","delay","distinctRewards","holdRewards","tradeRewards",
//         "blockedOrders","signalStats"}
// — `trades` counts decisions marked "traded": true, `explained` those carrying reasoning + signals (SPEC §12.1). `scored` /
// `summary` ("scored N of M") say how many of the M observations got a reward: a delay of d scores M - d steps, so a
// long declared REWARD_DELAY_STEPS simply scores fewer (SPEC §15.2) — zero scored steps is not a failure when the delay
// exceeds the data, only a note. `holdRewards` / `tradeRewards` summarise the reward totals of hold decisions
// (traded false) and trade decisions (count, distinct, min, max, mean) so counterfactual hold scoring is visible.
// Orders are blocked in the dry run (the order guard of protocol.mjs — only LOCALCLAUDE_ACTION_MODE=live sends them):
// `blockedOrders` counts the act() calls during which the guard blocked at least one order (POST / PUT / DELETE …).
// Such a decision is a trade intent and counts in `trades` as well (once, also when it said "traded": true); an act()
// that fails with the blocked order itself is not a policy error (its action is then null).
// `signalStats` summarises the `signals` of every decision per key (at most 24 keys, first seen first):
// { distinct, numeric, min, max, examples } — distinct values (numbers rounded to 6 decimals), whether every value was
// a number, min / max of the numeric values (null without any) and up to 3 distinct example values; a signal with
// distinct 1 never changed (e.g. a field the policy reads that the observations do not carry). {} without signals.

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  applyRules,
  blockedOrderCount,
  callReward,
  decisionFields,
  effectiveDelay,
  historyWindow,
  intArg,
  isOrderBlocked,
  loadPolicy,
  loadRewardModule,
  parseArgs,
  parseRules,
  readRows,
  setupStdio,
  shortError,
  exitWhenFlushed,
} from './protocol.mjs';

/** count / distinct / min / max / mean of reward totals, or null when there are none. */
function distribution(values) {
  if (!values.length) return null;
  const r = (n) => Math.round(n * 1e6) / 1e6;
  return {
    count: values.length,
    distinct: new Set(values.map(r)).size,
    min: r(Math.min(...values)),
    max: r(Math.max(...values)),
    mean: r(values.reduce((a, b) => a + b, 0) / values.length),
  };
}

const MAX_SIGNAL_STAT_KEYS = 24;
const MAX_SIGNAL_EXAMPLES = 3;

/** Per signal key over all decisions: distinct values, numeric or not, numeric min / max, first examples. */
function signalStatsTracker() {
  const keys = new Map();
  const r6 = (n) => Math.round(n * 1e6) / 1e6 + 0;
  return {
    add(signals) {
      if (!signals || typeof signals !== 'object' || Array.isArray(signals)) return;
      for (const [key, value] of Object.entries(signals)) {
        let stat = keys.get(key);
        if (!stat) {
          if (keys.size >= MAX_SIGNAL_STAT_KEYS) continue;
          stat = { seen: new Set(), numeric: true, min: null, max: null, examples: [] };
          keys.set(key, stat);
        }
        let ident;
        if (typeof value === 'number') {
          ident = `n:${r6(value)}`;
          stat.min = stat.min === null ? value : Math.min(stat.min, value);
          stat.max = stat.max === null ? value : Math.max(stat.max, value);
        } else {
          stat.numeric = false;
          ident = typeof value === 'boolean' ? `b:${value}` : `s:${String(value)}`;
        }
        if (!stat.seen.has(ident)) {
          stat.seen.add(ident);
          if (stat.examples.length < MAX_SIGNAL_EXAMPLES) stat.examples.push(value);
        }
      }
    },
    result() {
      const out = {};
      for (const [key, stat] of keys) {
        out[key] = {
          distinct: stat.seen.size,
          numeric: stat.numeric,
          min: stat.min === null ? null : r6(stat.min),
          max: stat.max === null ? null : r6(stat.max),
          examples: [...stat.examples],
        };
      }
      return out;
    },
  };
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const out = setupStdio();
  process.env.LOCALCLAUDE_ACTION_MODE = 'shadow';
  const result = {
    ok: false,
    source: null,
    observations: 0,
    steps: 0,
    errors: [],
    rewardErrors: [],
    missingRules: [],
    meanReward: null,
    actions: [],
    error: null,
    trades: 0,
    explained: 0,
    delay: null,
    distinctRewards: 0,
    scored: 0,
    summary: 'scored 0 of 0',
    holdRewards: null,
    tradeRewards: null,
    blockedOrders: 0,
    signalStats: {},
  };
  const count = Math.max(1, intArg(args.count, 20));
  const recorded = args.data ? readRows(args.data) : [];
  const samples = args.samples ? readRows(args.samples) : [];
  let rows;
  if (recorded.length >= count) {
    rows = recorded.slice(-count);
    result.source = 'recorded';
  } else if (samples.length) {
    rows = samples.slice(0, count);
    result.source = 'samples';
  } else if (recorded.length) {
    rows = recorded;
    result.source = 'recorded';
  } else {
    result.error = 'No observations to dry-run with — record some or write sample_observations.jsonl (one JSON observation per line).';
    out.emit(result);
    return 1;
  }
  result.observations = rows.length;

  const stateDir = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-dryrun-'));
  try {
    let rules;
    let policy;
    let loadedReward;
    try {
      rules = parseRules(args.rules, args.weights);
      policy = await loadPolicy(args.policy, stateDir);
      loadedReward = args.reward ? await loadRewardModule(args.reward) : null;
    } catch (err) {
      result.error = shortError(err);
      out.emit(result);
      return 1;
    }
    const rewardFn = loadedReward ? loadedReward.reward : null;
    const delay = effectiveDelay(args.delay, loadedReward, 1);
    result.delay = delay;
    const missingMode = rewardFn ? (args.missing === 'null' ? 'null' : 'zero') : 'null';
    const entries = [];
    const totals = [];
    const holdTotals = [];
    const tradeTotals = [];
    const missingRules = new Set();
    const signalStats = signalStatsTracker();
    for (let index = 0; index < rows.length; index++) {
      const { seq, observation } = rows[index];
      let action = null;
      const blockedBefore = blockedOrderCount();
      try {
        action = await policy.act(observation);
      } catch (err) {
        // an act() that fails with its own blocked order is a trade intent, not a policy error
        const blockedItself = blockedOrderCount() > blockedBefore && isOrderBlocked(err);
        if (!blockedItself && result.errors.length < 5) result.errors.push({ seq, message: shortError(err, 900) });
      }
      const orderBlocked = blockedOrderCount() > blockedBefore;
      if (orderBlocked) result.blockedOrders++;
      const fields = decisionFields(action);
      signalStats.add(fields.signals);
      if (fields.traded || orderBlocked) result.trades++;
      if (fields.reasoning !== null && fields.signals !== null) result.explained++;
      if (result.actions.length < 3) result.actions.push(action);
      entries.push({ seq, observation, action });
      const scored = index - delay;
      if (scored < 0) continue;
      const { history, t } = historyWindow(entries, scored, delay);
      try {
        const raw = rewardFn ? await callReward(rewardFn, history, t) : {};
        const applied = applyRules(raw, rules, missingMode);
        if (rewardFn) for (const id of applied.missing) missingRules.add(id);
        if (applied.total !== null) {
          totals.push(applied.total);
          (decisionFields(entries[scored].action).traded ? tradeTotals : holdTotals).push(applied.total);
          try {
            await policy.learn(entries[scored].observation, entries[scored].action, applied.total);
          } catch (err) {
            if (result.errors.length < 5) result.errors.push({ seq, message: `learn(): ${shortError(err, 900)}` });
          }
        }
      } catch (err) {
        if (result.rewardErrors.length < 5) result.rewardErrors.push({ seq: entries[scored].seq, message: shortError(err, 900) });
      }
      result.steps++;
    }
    result.missingRules = [...missingRules].sort();
    result.meanReward = totals.length ? Math.round((totals.reduce((a, b) => a + b, 0) / totals.length) * 1e6) / 1e6 : null;
    // how many different totals the reward function produced (1 = it cannot tell good from bad decisions)
    result.distinctRewards = new Set(totals.map((t) => Math.round(t * 1e6) / 1e6)).size;
    result.scored = result.steps;
    result.summary = `scored ${result.steps} of ${result.observations}`;
    result.holdRewards = distribution(holdTotals);
    result.tradeRewards = distribution(tradeTotals);
    result.signalStats = signalStats.result();
    const delayExceedsData = result.steps === 0 && delay >= rows.length;
    result.ok = (result.steps > 0 || delayExceedsData) && !result.errors.length && !result.rewardErrors.length && !result.missingRules.length;
    if (result.steps === 0) {
      result.error = delayExceedsData
        ? `scored 0 of ${rows.length}: the reward delay of ${delay} step(s) exceeds the observations available, so the reward function was not exercised (the policy ran on every observation).`
        : `Not enough observations for a reward delay of ${delay} step(s).`;
    }
    out.emit(result);
    return result.ok ? 0 : 1;
  } finally {
    fs.rmSync(stateDir, { recursive: true, force: true });
  }
}

main().then(
  (code) => exitWhenFlushed(code),
  (err) => {
    process.stderr.write(`${shortError(err)}\n`);
    process.exit(2);
  },
);
