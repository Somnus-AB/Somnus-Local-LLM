// Runs the reward tests of a LIVE run (Node) and checks that every reward rule is exercised — same semantics as
// python/localclaude_live/reward_test.py.
// Test file contract (reward_test.mjs): export functions named test* (run in export order). Each receives the
// `reward` function as its first argument and MUST call that one (ESM imports can't be instrumented); tests fail by
// throwing (e.g. node:assert). A rule is covered when some reward() call returned a non-zero value for it
// (--allow-null: null counts too).
// Usage: node reward_test.mjs --reward reward.mjs --tests reward_test.mjs [--rules rules.json] [--allow-null]
// Prints {"ok","tests","passed","failed":[{"name","error"}],"uncoveredRules","calls","error","declaredDelay"}
// (declaredDelay = the module's REWARD_DELAY_STEPS or null); exit 0 when ok.

import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { callReward, loadRewardModule, parseArgs, parseRules, setupStdio, shortError, exitWhenFlushed } from './protocol.mjs';

async function main() {
  const args = parseArgs(process.argv.slice(2), ['allow-null']);
  const out = setupStdio();
  process.env.LOCALCLAUDE_ACTION_MODE = 'shadow';
  const result = { ok: false, tests: 0, passed: 0, failed: [], uncoveredRules: [], calls: 0, error: null, declaredDelay: null };
  let rules = [];
  let original;
  try {
    rules = parseRules(args.rules, args.weights);
    const loaded = await loadRewardModule(args.reward);
    if (!loaded) throw new Error('--reward is required');
    original = loaded.reward;
    result.declaredDelay = loaded.delay;
  } catch (err) {
    result.error = `Reward function failed to load: ${shortError(err)}`;
    out.emit(result);
    return 1;
  }
  const covered = new Set();
  const record = (value) => {
    result.calls++;
    const source = value && typeof value === 'object' ? (value.breakdown && typeof value.breakdown === 'object' ? value.breakdown : value) : null;
    if (!source) return;
    for (const [id, magnitude] of Object.entries(source)) {
      if (id === 'total' && source === value) continue;
      if (magnitude === null || magnitude === undefined) {
        if (args['allow-null']) covered.add(id);
      } else if (typeof magnitude === 'boolean' ? magnitude : typeof magnitude === 'number' && magnitude !== 0) covered.add(id);
    }
  };
  // Same shape as the original: synchronous reward functions stay synchronous for the tests.
  const recordingReward = (history, t) => {
    const value = original(history, t);
    if (value && typeof value.then === 'function') {
      return value.then((resolved) => {
        record(resolved);
        return resolved;
      });
    }
    record(value);
    return value;
  };

  let mod;
  try {
    if (!args.tests || !fs.existsSync(args.tests)) throw new Error(`${args.tests ?? '--tests'} does not exist`);
    mod = await import(pathToFileURL(path.resolve(args.tests)).href);
  } catch (err) {
    result.error = `Reward tests failed to import: ${shortError(err)}`;
    out.emit(result);
    return 1;
  }
  const tests = Object.entries(mod).filter(([name, fn]) => /^test/i.test(name) && typeof fn === 'function');
  if (mod.default && typeof mod.default === 'object') {
    for (const [name, fn] of Object.entries(mod.default)) if (typeof fn === 'function') tests.push([name, fn]);
  }
  result.tests = tests.length;
  for (const [name, fn] of tests) {
    try {
      await fn(recordingReward);
      result.passed++;
    } catch (err) {
      result.failed.push({ name, error: shortError(err, 900) });
    }
  }
  result.uncoveredRules = rules.map((r) => r.id).filter((id) => !covered.has(id));
  if (!tests.length) result.error = 'No tests found — export functions named test* from the tests file.';
  result.ok = tests.length > 0 && result.failed.length === 0 && result.uncoveredRules.length === 0;
  out.emit(result);
  return result.ok ? 0 : 1;
}

main().then(
  (code) => exitWhenFlushed(code),
  (err) => {
    process.stderr.write(`${shortError(err)}\n`);
    process.exit(2);
  },
);
