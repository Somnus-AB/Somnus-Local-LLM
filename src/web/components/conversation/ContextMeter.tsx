import { useCallback, useMemo, useState } from 'react';
import type { Session } from '../../../shared/protocol';
import { Modal } from '../common/Modal';
import { selectCurrentSettings, useApp } from '../../state/store';
import { formatTokens } from '../../lib/format';
import { computeContextUsage, formatContextSize } from './composerLogic';

const RING_SIZE = 18;
const RING_STROKE = 2.4;

export function ContextMeter({ session }: { session: Session | null }) {
  const contextWindow = useApp((s) => selectCurrentSettings(s).contextWindow);
  const autoCompact = useApp((s) => s.settings?.autoCompact ?? true);
  const threshold = useApp((s) => s.settings?.compactThreshold ?? 0.8);
  const running = useApp((s) => (session ? !!s.runtime[session.id]?.running : false));
  const compactingRemote = useApp((s) => (session ? s.runtime[session.id]?.status === 'compacting' : false));
  const compactSession = useApp((s) => s.compactSession);
  const addToast = useApp((s) => s.addToast);
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [busy, setBusy] = useState(false);

  const usage = useMemo(() => computeContextUsage(session, contextWindow), [session, contextWindow]);
  const pct = Math.round(usage.ratio * 100);
  const level = usage.ratio >= 0.95 ? 'danger' : usage.ratio >= threshold ? 'warn' : 'ok';
  const compacting = busy || compactingRemote;
  const messageCount = session?.messages.length ?? 0;

  const radius = (RING_SIZE - RING_STROKE) / 2;
  const circumference = 2 * Math.PI * radius;
  const filled = circumference * Math.min(1, Math.max(0, usage.ratio));

  const usageText = `${usage.estimated ? '≈' : ''}${formatTokens(usage.used)} / ${formatContextSize(usage.window)} tokens (${pct}%)`;
  const compactText = autoCompact ? `Auto-compacts at ${Math.round(threshold * 100)}%` : 'Auto-compact is off';
  const tooltip = compacting
    ? 'Compacting conversation…'
    : `${usageText} · ${compactText}${session && messageCount >= 4 && !running ? ' · Click to compact' : ''}`;

  const closeConfirm = useCallback(() => setConfirmOpen(false), []);

  const onClick = () => {
    if (compacting) return;
    if (!session || messageCount < 4) {
      addToast('info', 'Not enough conversation to compact yet.');
      return;
    }
    if (running) {
      addToast('warning', 'Wait for the current run to finish before compacting.');
      return;
    }
    setConfirmOpen(true);
  };

  const confirm = async () => {
    setConfirmOpen(false);
    setBusy(true);
    try {
      await compactSession();
    } catch (err) {
      addToast('error', err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <button
        type="button"
        className="lc-ctx-meter"
        data-level={level}
        data-busy={compacting || undefined}
        onClick={onClick}
        title={tooltip}
        aria-label={`Context usage: ${tooltip}`}
      >
        <svg
          className="lc-ctx-ring"
          width={RING_SIZE}
          height={RING_SIZE}
          viewBox={`0 0 ${RING_SIZE} ${RING_SIZE}`}
          aria-hidden
        >
          <circle
            className="lc-ctx-track"
            cx={RING_SIZE / 2}
            cy={RING_SIZE / 2}
            r={radius}
            fill="none"
            strokeWidth={RING_STROKE}
          />
          <circle
            className="lc-ctx-value"
            cx={RING_SIZE / 2}
            cy={RING_SIZE / 2}
            r={radius}
            fill="none"
            strokeWidth={RING_STROKE}
            strokeLinecap="round"
            strokeDasharray={`${filled} ${circumference}`}
            transform={`rotate(-90 ${RING_SIZE / 2} ${RING_SIZE / 2})`}
          />
        </svg>
        {usage.ratio >= 0.5 && <span className="lc-ctx-pct">{pct}%</span>}
      </button>
      <Modal
        open={confirmOpen}
        onClose={closeConfirm}
        title="Compact conversation?"
        width={440}
        footer={
          <>
            <button type="button" className="lc-btn" onClick={closeConfirm}>
              Cancel
            </button>
            <button type="button" className="lc-btn lc-btn-primary" onClick={() => void confirm()} autoFocus>
              Compact
            </button>
          </>
        }
      >
        <p className="lc-ctx-confirm-text">
          Older messages will be replaced by a summary so the model has more room to work. The most recent turns
          are kept as they are.
        </p>
        <p className="lc-ctx-confirm-meta">Currently using {usageText}.</p>
      </Modal>
    </>
  );
}
