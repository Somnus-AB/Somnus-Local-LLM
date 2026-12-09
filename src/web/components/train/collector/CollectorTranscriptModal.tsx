import { LoaderCircle, RotateCw } from 'lucide-react';
import { useApp } from '../../../state/store';
import { Modal } from '../../common/Modal';
import { MessageList } from '../../messages';
import { useCollectorTranscript } from './useCollectorTranscript';

export interface CollectorTranscriptModalProps {
  open: boolean;
  /** hidden code session of the collector (null → nothing to show) */
  sessionId: string | null;
  onClose: () => void;
  title?: string;
}

/** Read-only transcript of the agent session that built / revised a collector, live while it runs. */
export function CollectorTranscriptModal({ open, sessionId, onClose, title = 'Build transcript' }: CollectorTranscriptModalProps) {
  return (
    <Modal open={open} onClose={onClose} title={title} width={980}>
      {open && sessionId ? (
        <TranscriptBody key={sessionId} sessionId={sessionId} />
      ) : (
        <div className="lc-tr-transcript-empty">No build session yet — it starts after you approve the plan.</div>
      )}
    </Modal>
  );
}

function TranscriptBody({ sessionId }: { sessionId: string }) {
  const { session, error, loading, reload } = useCollectorTranscript(sessionId);
  const running = useApp((s) => s.runtime[sessionId]?.running === true);

  return (
    <div className="lc-tr-transcript">
      <div className="lc-tr-transcript-bar">
        <span className="lc-hud-label">Read-only</span>
        {running && <span className="lc-tr-live">Live</span>}
        <span className="lc-tr-spacer" />
        {session && (
          <span className="lc-tr-muted lc-mono lc-tr-transcript-meta">
            {session.messages.length} message{session.messages.length === 1 ? '' : 's'}
          </span>
        )}
        <button type="button" className="lc-tr-textbtn" onClick={reload} disabled={loading}>
          <RotateCw size={11} aria-hidden="true" />
          Refresh
        </button>
      </div>
      <div className="lc-tr-transcript-body">
        {session ? (
          session.messages.length === 0 && !running ? (
            <div className="lc-tr-transcript-empty">The builder hasn't written anything yet.</div>
          ) : (
            <MessageList session={session} />
          )
        ) : error ? (
          <div className="lc-tr-transcript-empty is-error" role="alert">
            <span>{error}</span>
            <button type="button" className="lc-btn lc-btn-sm" onClick={reload}>
              Retry
            </button>
          </div>
        ) : (
          <div className="lc-tr-transcript-empty">
            <LoaderCircle size={16} className="lc-spin" aria-hidden="true" />
            <span>Loading transcript…</span>
          </div>
        )}
      </div>
    </div>
  );
}
