import { useEffect, type ReactNode } from 'react';
import { clsx } from 'clsx';
import { LoaderCircle, RotateCw } from 'lucide-react';
import { useApp } from '../../state/store';
import { useReinforce } from '../../state/reinforceStore';
import { MessageList } from '../messages';
import BrowserPanel from '../panels/BrowserPanel';
import TerminalPanel from '../panels/TerminalPanel';

export type LiveTab = 'transcript' | 'browser' | 'terminal';

export const LIVE_TABS: readonly { id: LiveTab; label: string }[] = [
  { id: 'transcript', label: 'Transcript' },
  { id: 'browser', label: 'Browser' },
  { id: 'terminal', label: 'Terminal' },
];

export interface SessionTabsProps {
  sessionId: string;
  tab: LiveTab;
  onTabChange: (tab: LiveTab) => void;
  /** Unique prefix for the tab/panel ids */
  idPrefix: string;
  /** Right side of the tab bar (badges, buttons) */
  meta?: ReactNode;
}

/** Live view of a builder (child) session: read-only transcript, the agent's browser and its terminals. */
export function SessionTabs({ sessionId, tab, onTabChange, idPrefix, meta }: SessionTabsProps) {
  const bodyId = `${idPrefix}-body`;
  return (
    <section className="lc-rf-live" aria-label="Builder session">
      <div className="lc-rf-live-head">
        <div className="lc-rf-tabs" role="tablist" aria-label="Builder session views">
          {LIVE_TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              role="tab"
              id={`${idPrefix}-tab-${t.id}`}
              aria-selected={tab === t.id}
              aria-controls={bodyId}
              tabIndex={tab === t.id ? 0 : -1}
              className="lc-rf-tab"
              data-selected={tab === t.id || undefined}
              onClick={() => onTabChange(t.id)}
              onKeyDown={(e) => {
                if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
                e.preventDefault();
                const i = LIVE_TABS.findIndex((x) => x.id === tab);
                const next = LIVE_TABS[(i + (e.key === 'ArrowRight' ? 1 : LIVE_TABS.length - 1)) % LIVE_TABS.length].id;
                onTabChange(next);
                document.getElementById(`${idPrefix}-tab-${next}`)?.focus();
              }}
            >
              {t.label}
            </button>
          ))}
        </div>
        {meta && <div className="lc-rf-live-meta">{meta}</div>}
      </div>
      <div className="lc-rf-live-body" id={bodyId} role="tabpanel" aria-labelledby={`${idPrefix}-tab-${tab}`}>
        {tab === 'transcript' ? (
          <TranscriptView key={sessionId} sessionId={sessionId} />
        ) : tab === 'browser' ? (
          <BrowserPanel key={sessionId} sessionId={sessionId} />
        ) : (
          <TerminalPanel key={sessionId} sessionId={sessionId} />
        )}
      </div>
    </section>
  );
}

/** Read-only MessageList of a builder session, live while it runs. */
export function TranscriptView({ sessionId }: { sessionId: string }) {
  const session = useReinforce((s) => s.transcripts[sessionId]);
  const error = useReinforce((s) => s.transcriptErrors[sessionId]);
  const running = useApp((s) => s.runtime[sessionId]?.running === true);

  useEffect(() => useReinforce.getState().retainTranscript(sessionId), [sessionId]);

  if (!session) {
    return (
      <div className={clsx('lc-rf-live-empty', error && 'is-error')}>
        {error ? (
          <>
            <span className="lc-rf-eyebrow is-danger">Transcript unavailable</span>
            <p>{error}</p>
            <button type="button" className="lc-rf-btn lc-rf-btn-sm" onClick={() => void useReinforce.getState().reloadTranscript(sessionId)}>
              <RotateCw size={12} aria-hidden="true" />
              Retry
            </button>
          </>
        ) : (
          <>
            <LoaderCircle size={16} className="lc-spin" aria-hidden="true" />
            <p>Loading transcript…</p>
          </>
        )}
      </div>
    );
  }

  return (
    <div className="lc-rf-transcript">
      {session.messages.length === 0 && !running ? (
        <div className="lc-rf-live-empty">
          <p>This builder session has no messages.</p>
        </div>
      ) : (
        <MessageList session={session} />
      )}
    </div>
  );
}
