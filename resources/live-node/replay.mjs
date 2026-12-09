// Walk-forward replay of a Node policy version (fresh policy state) — same semantics as
// python/localclaude_live/replay.py.
// Usage: node replay.mjs --policy <dir> [--reward reward.mjs] --data observations.jsonl [--format jsonl|csv]
//          [--from <seq>] [--to <seq>] [--delay 1] [--rules rules.json] [--weights <json>] [--missing zero|null]
//          [--state <dir>] [--steps-out <file>] [--no-learn]
// --delay defaults to the REWARD_DELAY_STEPS the reward module declares (else 1).
// Prints {"meanReward","steps","positiveRate","errors","totalReward","decisions","rewardErrors","missingRules",
//         "avgDecisionMs","firstError","trades","explained","delay","objectiveMetric","objectiveSteps","ruleStats"}
// as the last line — `trades` counts decisions marked "traded": true, `explained` those carrying reasoning + signals
// (SPEC §12.1); `objectiveMetric` is the mean of the reward module's optional objective_metric(history, t) over the
// scored steps (null without one, SPEC §14.1) and `ruleStats` gives per rule id { meanAbs, distinct } (mean absolute
// contribution, number of distinct values — 1 = the rule never changes). --steps-out lines carry
// {"seq","action","error","total","breakdown","raw","reasoning","signals","traded"}.

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  applyRules,
  callObjectiveMetric,
  callReward,
  decisionFields,
  effectiveDelay,
  historyWindow,
  intArg,
  jsonable,
  loadPolicy,
  loadRewardModule,
  parseArgs,
  parseRules,
  readRows,
  setupStdio,
  shortError,
  exitWhenFlushed,
} from './protocol.mjs';

async function main() {
  const args = parseArgs(process.argv.slice(2), ['no-learn']);
  const out = setupStdio();
  process.env.LOCALCLAUDE_ACTION_MODE = 'shadow';
  let tempState = null;
  let stateDir = args.state;
  if (!stateDir) {
    tempState = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-replay-'));
    stateDir = tempState;
  }
  let stepsFd = null;
  try {
    if (!args.policy || !args.data) throw new Error('usage: replay.mjs --policy <dir> --data <file> [...]');
    const rules = parseRules(args.rules, args.weights);
    const policy = await loadPolicy(args.policy, stateDir);
    const loadedReward = args.reward ? await loadRewardModule(args.reward) : null;
    const rewardFn = loadedReward ? loadedReward.reward : null;
    const metricFn = loadedReward ? loadedReward.objectiveMetric : null;
    const from = intArg(args.from, null);
    const to = intArg(args.to, null);
    const delay = effectiveDelay(args.delay, loadedReward, 1);
    const missingMode = rewardFn ? (args.missing === 'null' ? 'null' : 'zero') : 'null';
    const rows = readRows(args.data, args.format).filter((r) => (from === null || r.seq >= from) && (to === null || r.seq <= to));
    if (args['steps-out']) {
      fs.mkdirSync(path.dirname(path.resolve(args['steps-out'])), { recursive: true });
      stepsFd = fs.openSync(args['steps-out'], 'w');
    }

    const entries = [];
    const totals = [];
    const missingRules = new Set();
    let errors = 0;
    let rewardErrors = 0;
    let positive = 0;
    let decisionMs = 0;
    let firstError = null;
    let trades = 0;
    let explained = 0;
    const metrics = [];
    const ruleAbs = new Map();
    const ruleValues = new Map();
    const MAX_DISTINCT_TRACKED = 50;
    for (let index = 0; index < rows.length; index++) {
      const { seq, observation } = rows[index];
      const started = performance.now();
      let action = null;
      let error = null;
      try {
        action = await policy.act(observation);
      } catch (err) {
        errors++;
        error = shortError(err, 600);
        firstError ??= error;
      }
      decisionMs += performance.now() - started;
      const fields = decisionFields(action);
      if (fields.traded) trades++;
      if (fields.reasoning !== null && fields.signals !== null) explained++;
      entries.push({ seq, observation, action, error, fields });
      const scored = index - delay;
      if (scored < 0) continue;
      const entry = entries[scored];
      const { history, t } = historyWindow(entries, scored, delay);
      let total = null;
      let breakdown = {};
      let raw = {};
      try {
        raw = rewardFn ? await callReward(rewardFn, history, t) : {};
        const applied = applyRules(raw, rules, missingMode);
        total = applied.total;
        breakdown = applied.breakdown;
        for (const id of applied.missing) missingRules.add(id);
      } catch (err) {
        rewardErrors++;
        firstError ??= `reward: ${shortError(err, 600)}`;
      }
      if (total !== null) {
        totals.push(total);
        if (total > 0) positive++;
        const metric = await callObjectiveMetric(metricFn, history, t);
        if (metric !== null) metrics.push(metric);
        for (const [rid, value] of Object.entries(breakdown)) {
          if (value === null || value === undefined) continue;
          ruleAbs.set(rid, (ruleAbs.get(rid) ?? 0) + Math.abs(value));
          let seen = ruleValues.get(rid);
          if (!seen) ruleValues.set(rid, (seen = new Set()));
          if (seen.size < MAX_DISTINCT_TRACKED) seen.add(Math.round(value * 1e6) / 1e6);
        }
        if (!args['no-learn']) {
          try {
            await policy.learn(entry.observation, entry.action, total);
          } catch (err) {
            firstError ??= `learn: ${shortError(err, 600)}`;
          }
        }
      }
      if (stepsFd !== null) {
        fs.writeSync(stepsFd, `${JSON.stringify(jsonable({ seq: entry.seq, action: entry.action, error: entry.error, total, breakdown, raw, ...entry.fields }))}\n`);
      }
      const stale = scored - 128;
      if (stale >= 0 && entries[stale].observation !== null) {
        entries[stale] = { seq: entries[stale].seq, observation: null, action: null, error: null, fields: entries[stale].fields };
      }
    }
    const steps = totals.length;
    const totalReward = Math.round(totals.reduce((a, b) => a + b, 0) * 1e6) / 1e6;
    out.emit({
      meanReward: steps ? Math.round((totalReward / steps) * 1e6) / 1e6 : null,
      steps,
      positiveRate: steps ? Math.round((positive / steps) * 1e6) / 1e6 : null,
      errors,
      totalReward,
      decisions: rows.length,
      rewardErrors,
      missingRules: [...missingRules].sort(),
      avgDecisionMs: rows.length ? Math.round((decisionMs / rows.length) * 1000) / 1000 : null,
      firstError,
      trades,
      explained,
      delay,
      objectiveMetric: metrics.length ? Math.round((metrics.reduce((a, b) => a + b, 0) / metrics.length) * 1e6) / 1e6 : null,
      objectiveSteps: metrics.length,
      ruleStats: Object.fromEntries(
        [...ruleAbs.keys()].sort().map((rid) => [rid, { meanAbs: steps ? Math.round((ruleAbs.get(rid) / steps) * 1e6) / 1e6 : 0, distinct: ruleValues.get(rid)?.size ?? 0 }]),
      ),
    });
    return 0;
  } catch (err) {
    out.emit({ meanReward: null, steps: 0, positiveRate: null, errors: 1, totalReward: 0, fatal: shortError(err) });
    return 2;
  } finally {
    if (stepsFd !== null) fs.closeSync(stepsFd);
    if (tempState) fs.rmSync(tempState, { recursive: true, force: true });
  }
}

main().then(
  (code) => exitWhenFlushed(code),
  (err) => {
    process.stderr.write(`${shortError(err)}\n`);
    process.exit(2);
  },
);
