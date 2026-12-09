// Somnus AI DevTool — order-guard bootstrap for everything a Reinforce BUILDER session runs (SPEC-PHASE3.md §21.7).
//
// The run sets NODE_OPTIONS=--import <this file> for the builder's run_command / start_process / terminal processes,
// so Node evaluates it before the main module (top-level await included — the guard is in place before user code
// runs). Unless LOCALCLAUDE_ACTION_MODE is exactly "live" it installs the harness order guard from ./protocol.mjs:
// globalThis.fetch and http.request / https.request reject every method but GET / HEAD / OPTIONS with an OrderBlocked
// error instead of sending it; the Ollama server named by LOCALCLAUDE_OLLAMA_URL stays reachable. With
// LOCALCLAUDE_ORDER_GUARD=1 (set for builder sessions) the guard is installed even when the process set
// LOCALCLAUDE_ACTION_MODE=live itself: only the live champion runner, which the run starts without this bootstrap,
// may send orders.
//
// Never throws — a failure here must not break the user's Node.

try {
  const forced = String(process.env.LOCALCLAUDE_ORDER_GUARD ?? '').trim() === '1';
  let install = process.env.LOCALCLAUDE_ACTION_MODE !== 'live';
  if (!install && forced) {
    // a builder process claiming live mode: it is still not the champion runner
    process.env.LOCALCLAUDE_ACTION_MODE = 'shadow';
    install = true;
  }
  if (install) {
    const protocol = await import('./protocol.mjs');
    const before = new Set(process.listeners('unhandledRejection'));
    protocol.installOrderGuard();
    // The harness's own listener rethrows every rejection it did not cause — right for a harness process, wrong for a
    // user program that handles its rejections itself. Keep Node's default instead: a fire-and-forget blocked order
    // is swallowed (the guard already logged it), anything else is rethrown only when nobody else listens.
    for (const listener of process.listeners('unhandledRejection')) {
      if (!before.has(listener)) process.removeListener('unhandledRejection', listener);
    }
    process.on('unhandledRejection', (reason) => {
      if (protocol.isOrderBlocked(reason)) return;
      if (process.listenerCount('unhandledRejection') <= 1) throw reason;
    });
  }
} catch {
  /* never break the user's Node */
}
