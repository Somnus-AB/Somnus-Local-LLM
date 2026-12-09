import { Clock, Image as ImageIcon, X } from 'lucide-react';
import type { QueuedMessage } from '../../state/storeTypes';
import { useApp } from '../../state/store';

const EMPTY_QUEUE: QueuedMessage[] = [];

export function QueuedMessages({ sessionId }: { sessionId: string }) {
  const queued = useApp((s) => s.queued[sessionId] ?? EMPTY_QUEUE);
  const removeQueued = useApp((s) => s.removeQueued);
  if (queued.length === 0) return null;

  return (
    <div className="lc-queued" aria-live="polite">
      <div className="lc-queued-label">
        <Clock size={12} aria-hidden />
        {queued.length === 1 ? '1 message queued' : `${queued.length} messages queued`} · sends when the current run
        finishes
      </div>
      <div className="lc-queued-list">
        {queued.map((q, i) => {
          const preview = q.text.trim() || (q.images.length ? 'Image' : '(empty)');
          return (
            <div key={`${i}:${q.text.length}:${q.images.length}`} className="lc-queued-chip" title={q.text}>
              <span className="lc-queued-index">{i + 1}</span>
              <span className="lc-queued-text">{preview}</span>
              {q.images.length > 0 && (
                <span className="lc-badge" title={`${q.images.length} image${q.images.length === 1 ? '' : 's'}`}>
                  <ImageIcon size={11} aria-hidden />
                  {q.images.length}
                </span>
              )}
              <button
                type="button"
                className="lc-queued-remove"
                onClick={() => removeQueued(sessionId, i)}
                title="Remove from queue"
                aria-label={`Remove queued message ${i + 1}`}
              >
                <X size={12} aria-hidden />
              </button>
            </div>
          );
        })}
      </div>
    </div>
  );
}
