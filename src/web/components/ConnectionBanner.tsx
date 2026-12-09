import { memo, useEffect, useState } from 'react';
import { socket } from '../api/ws';
import { useApp } from '../state/store';
import type { AppState } from '../state/storeTypes';
import { formatElapsed } from './messages/statusText';
import './ConnectionBanner.css';

/**
 * "CONNECTION LOST — RECONNECTING…" banner (SPEC-PHASE3 §1.4). Rendered while the WebSocket has been disconnected
 * for more than 3 s (`connectionLost`); running sessions are shown as interrupted meanwhile and Stop resets them
 * locally. Self-positioning (fixed, top center) — place it anywhere in the app shell.
 */
export default function ConnectionBanner() {
  const connectionLost = useApp((s) => s.connectionLost);
  const interrupted = useApp(countRunning);
  if (!connectionLost) return null;
  return <LostBar interrupted={interrupted} />;
}

function countRunning(s: AppState): number {
  let n = 0;
  for (const rt of Object.values(s.runtime)) if (rt.running) n++;
  return n;
}

const LostBar = memo(function LostBar({ interrupted }: { interrupted: number }) {
  const [since] = useState(() => socket.disconnectedSince() ?? Date.now());
  const [now, setNow] = useState(() => Date.now());

  useEffect(() => {
    const t = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(t);
  }, []);

  return (
    <div className="lc-connection-banner">
      <span className="lc-connection-banner-dot" aria-hidden="true" />
      <span className="lc-connection-banner-title" role="alert">
        Connection lost — reconnecting…
      </span>
      <span className="lc-connection-banner-meta" aria-hidden="true">
        {formatElapsed(Math.max(0, now - since))}
      </span>
      {interrupted > 0 && (
        <span className="lc-connection-banner-detail">
          {interrupted === 1 ? '1 run interrupted' : `${interrupted} runs interrupted`} · stop resets
        </span>
      )}
      <button
        type="button"
        className="lc-connection-banner-retry"
        onClick={() => socket.retryNow()}
        title="Try to reconnect to the Somnus AI DevTool server now"
      >
        Retry now
      </button>
    </div>
  );
});
