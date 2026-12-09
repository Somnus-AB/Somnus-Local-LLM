// Long-lived Node policy host (JSON lines on stdin/stdout) — same protocol as python/localclaude_live/runner.py:
//   {"type":"observe","seq","observation"} → {"type":"action","seq","action","ms","reasoning","signals","traded"}
//                                           | {"type":"error","seq","message"}
//   (reasoning / signals / traded are lifted out of the action object when the policy provides them — SPEC §12.1)
//   {"type":"learn","seq","observation","action","reward"} (no reply; failures → {"type":"log"})
//   {"type":"save"} → {"type":"saved"} · {"type":"ping"} → {"type":"pong"} · {"type":"shutdown"} → save, {"type":"bye"}
// Start: {"type":"ready","pid","canLearn"} or {"type":"fatal","message"} (exit code 2).
// Usage: node runner.mjs --policy <dir> --state <dir>

import { decisionFields, loadPolicy, paramsRefreshSeconds, parseArgs, readMessages, setupStdio, shortError, exitWhenFlushed } from './protocol.mjs';

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const out = setupStdio();
  if (!args.policy || !args.state) {
    out.emit({ type: 'fatal', message: 'usage: runner.mjs --policy <dir> --state <dir>' });
    return 2;
  }
  let policy;
  try {
    policy = await loadPolicy(args.policy, args.state);
  } catch (err) {
    out.emit({ type: 'fatal', message: `Policy failed to load: ${shortError(err)}` });
    return 2;
  }
  out.emit({ type: 'ready', pid: process.pid, canLearn: policy.canLearn, paramsPath: policy.paramsPath });

  // §14.2: params.json is re-read every LOCALCLAUDE_PARAMS_REFRESH_SECONDS (default 10) — tuning without a rebuild
  const refreshMs = Math.max(50, paramsRefreshSeconds() * 1000);
  let refreshing = false;
  const refresh = async () => {
    if (refreshing) return;
    refreshing = true;
    try {
      if (await policy.refreshParams(refreshMs)) out.emit({ type: 'log', level: 'info', message: `params reloaded from ${policy.paramsPath}` });
    } catch (err) {
      out.emit({ type: 'log', level: 'warn', message: `params reload failed: ${shortError(err, 600)}` });
    } finally {
      refreshing = false;
    }
  };
  const refreshTimer = setInterval(() => void refresh(), refreshMs);
  refreshTimer.unref();

  for await (const { msg, problem } of readMessages()) {
    if (!msg) {
      out.emit({ type: 'error', message: problem });
      continue;
    }
    await refresh();
    const seq = msg.seq ?? null;
    switch (msg.type) {
      case 'observe': {
        const started = performance.now();
        try {
          const action = await policy.act(msg.observation);
          out.emit({ type: 'action', seq, action, ms: Math.round((performance.now() - started) * 1000) / 1000, ...decisionFields(action) });
        } catch (err) {
          out.emit({ type: 'error', seq, message: shortError(err) });
        }
        break;
      }
      case 'learn':
        try {
          if (typeof msg.reward === 'number') await policy.learn(msg.observation, msg.action, msg.reward);
        } catch (err) {
          out.emit({ type: 'log', level: 'warn', seq, message: `learn() failed: ${shortError(err, 600)}` });
        }
        break;
      case 'save':
        try {
          await policy.save();
          out.emit({ type: 'saved' });
        } catch (err) {
          out.emit({ type: 'error', message: `save() failed: ${shortError(err, 600)}` });
        }
        break;
      case 'ping':
        out.emit({ type: 'pong' });
        break;
      case 'shutdown':
        try {
          await policy.save();
        } catch (err) {
          out.emit({ type: 'log', level: 'warn', message: `save() failed: ${shortError(err, 600)}` });
        }
        out.emit({ type: 'bye' });
        return 0;
      default:
        out.emit({ type: 'error', seq, message: `unknown message type ${JSON.stringify(msg.type)}` });
    }
  }
  try {
    await policy.save();
  } catch {
    /* stdin closed — best effort */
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
