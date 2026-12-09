import { memo, useEffect, useState } from 'react';
import { clsx } from 'clsx';
import type { SessionRuntimeState } from '../../../shared/protocol';
import { useApp } from '../../state/store';
import { MiniRing } from '../brand';
import { formatElapsed, statusText } from './statusText';

/** Shown for a run whose server connection was lost (SPEC-PHASE3 §1.4) */
export const INTERRUPTED_STATUS_TEXT = 'Interrupted (server connection lost)';
export const STOPPING_STATUS_TEXT = 'Stopping…';

export interface StatusLineProps {
  runtime: SessionRuntimeState;
}

export const StatusLine = memo(function StatusLine({ runtime }: StatusLineProps) {
  const connectionLost = useApp((s) => s.connectionLost);
  const stopping = useApp((s) => s.stopRequestedAt[runtime.sessionId] !== undefined);
  const [now, setNow] = useState(() => Date.now());
  const [phase, setPhase] = useState(() => ({ status: runtime.status, since: Date.now() }));

  // Derived state: remember when the current status began (drives "Loading model…" after 3 s).
  if (phase.status !== runtime.status) setPhase({ status: runtime.status, since: Date.now() });

  useEffect(() => {
    // While interrupted the clock stands still — nothing is known about the run until the server is back.
    if (connectionLost) return;
    const tick = () => setNow(Date.now());
    const t = window.setInterval(tick, 500);
    const first = window.setTimeout(tick, 0);
    return () => {
      window.clearInterval(t);
      window.clearTimeout(first);
    };
  }, [connectionLost]);

  const waitingOnUser =
    !connectionLost && !stopping && (runtime.status === 'waiting_permission' || runtime.status === 'waiting_answer');
  const text = connectionLost
    ? INTERRUPTED_STATUS_TEXT
    : stopping
      ? STOPPING_STATUS_TEXT
      : statusText(runtime.status, runtime.statusDetail, Math.max(0, now - phase.since));
  const elapsed = runtime.startedAt != null ? Math.max(0, now - runtime.startedAt) : null;
  const animated = !connectionLost && !waitingOnUser;

  let hint: React.ReactNode = null;
  if (connectionLost) {
    hint = (
      <>
        <kbd className="lc-kbd">esc</kbd> to reset
      </>
    );
  } else if (stopping) {
    hint = (
      <>
        <kbd className="lc-kbd">esc</kbd> twice to force stop
      </>
    );
  } else if (!waitingOnUser) {
    hint = (
      <>
        <kbd className="lc-kbd">esc</kbd> to interrupt
      </>
    );
  }

  return (
    <div
      className={clsx(
        'lc-runstatus',
        waitingOnUser && 'is-waiting',
        connectionLost && 'is-interrupted',
        stopping && !connectionLost && 'is-stopping',
      )}
      data-status={runtime.status}
    >
      <span className="lc-runstatus-ring" aria-hidden="true">
        <MiniRing size={16} spinning={animated} />
      </span>
      <span className={clsx('lc-runstatus-text', animated && 'lc-shimmer')} role="status" aria-live="polite" title={text}>
        {text}
      </span>
      {elapsed != null && <span className="lc-runstatus-elapsed">{formatElapsed(elapsed)}</span>}
      {hint && <span className="lc-runstatus-hint">{hint}</span>}
    </div>
  );
});
