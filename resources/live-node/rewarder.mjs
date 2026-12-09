// Long-lived Node reward host — same protocol as python/localclaude_live/rewarder.py:
//   {"type":"score","seq","t","history":[...],"rules":[{"id","sign","weight"}],"weights"?,"missing"?:"zero"|"null"}
//     → {"type":"reward","seq","total","breakdown","raw","missing"} | {"type":"error","seq","message"}
// Usage: node rewarder.mjs [--reward reward.mjs]   (without --reward every rule is left to the judge)
// Start: {"type":"ready","pid","delay"} — delay = the module's REWARD_DELAY_STEPS (SPEC §13.1.6) or null.
// OBSERVATION CACHE (SPEC §21.8): every observation sent is kept by its seq; an entry {"seq","action","cached":true}
// is filled in from that cache before reward(history, t) runs (the function always sees full {seq, observation,
// action} entries — shared objects, read-only). After each message seqs below the window's lowest are dropped. A
// cached seq this process does not hold → {"type":"error","seq","code":"cache_miss","missing":[...],"message"} (the
// reward function is not called; the engine sends the window in full).

import { applyRules, callReward, loadRewardModule, normalizeSign, parseArgs, readMessages, setupStdio, shortError, exitWhenFlushed } from './protocol.mjs';

/**
 * §21.8: { history with every `cached` entry filled from `cache`, seqs missing from it }. Full entries with an integer
 * seq are cached; afterwards the cache keeps only seqs at or above the window's lowest.
 */
function restoreHistory(entries, cache) {
  const history = [];
  const missing = [];
  let low = null;
  for (const entry of entries) {
    const seq = entry && typeof entry === 'object' ? entry.seq : undefined;
    if (Number.isSafeInteger(seq)) {
      low = low === null ? seq : Math.min(low, seq);
      if (entry.cached === true) {
        if (cache.has(seq)) history.push({ seq, observation: cache.get(seq), action: entry.action ?? null });
        else missing.push(seq);
        continue;
      }
      if (Object.prototype.hasOwnProperty.call(entry, 'observation')) cache.set(seq, entry.observation);
    }
    history.push(entry);
  }
  if (low !== null) for (const key of [...cache.keys()]) if (key < low) cache.delete(key);
  return { history, missing };
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const out = setupStdio();
  let fn = null;
  let delay = null;
  try {
    const loaded = await loadRewardModule(args.reward);
    fn = loaded ? loaded.reward : null;
    delay = loaded ? loaded.delay : null;
  } catch (err) {
    out.emit({ type: 'fatal', message: `Reward function failed to load: ${shortError(err)}` });
    return 2;
  }
  out.emit({ type: 'ready', pid: process.pid, delay });

  const cache = new Map();
  for await (const { msg, problem } of readMessages()) {
    if (!msg) {
      out.emit({ type: 'error', message: problem });
      continue;
    }
    const seq = msg.seq ?? null;
    if (msg.type === 'ping') {
      out.emit({ type: 'pong' });
      continue;
    }
    if (msg.type === 'shutdown') {
      out.emit({ type: 'bye' });
      return 0;
    }
    if (msg.type !== 'score') {
      out.emit({ type: 'error', seq, message: `unknown message type ${JSON.stringify(msg.type)}` });
      continue;
    }
    try {
      const { history, missing: missingSeqs } = restoreHistory(Array.isArray(msg.history) ? msg.history : [], cache);
      if (missingSeqs.length) {
        out.emit({
          type: 'error',
          seq,
          code: 'cache_miss',
          missing: missingSeqs.slice(0, 20),
          message: `the observations of seq ${missingSeqs.slice(0, 5).join(', ')} were never sent to this reward process`,
        });
        continue;
      }
      let t = msg.t;
      if (!Number.isInteger(t)) {
        const found = history.findIndex((e) => e && e.seq === seq);
        t = found >= 0 ? found : history.length - 1;
      }
      const rules = (Array.isArray(msg.rules) ? msg.rules : [])
        .filter((r) => r && r.id !== undefined && r.id !== null)
        .map((r) => ({ id: String(r.id), sign: normalizeSign(r.sign), weight: Number(r.weight ?? 1) }));
      if (msg.weights && typeof msg.weights === 'object') {
        for (const r of rules) if (r.id in msg.weights) r.weight = Number(msg.weights[r.id]);
      }
      const raw = fn ? await callReward(fn, history, t) : {};
      const { total, breakdown, missing } = applyRules(raw, rules, msg.missing === 'null' || !fn ? 'null' : 'zero');
      out.emit({ type: 'reward', seq, total, breakdown, raw, missing });
    } catch (err) {
      out.emit({ type: 'error', seq, message: shortError(err) });
    }
  }
  return 0;
}

main().then(
  (code) => exitWhenFlushed(code),
  (err) => {
    process.stderr.write(`${shortError(err)}\n`);
    process.exit(2);
  },
);
