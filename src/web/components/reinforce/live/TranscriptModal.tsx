import { useState } from 'react';
import { Modal } from '../../common/Modal';
import BrowserPanel from '../../panels/BrowserPanel';
import TerminalPanel from '../../panels/TerminalPanel';
import { TranscriptView } from '../LivePanel';

export interface TranscriptTarget {
  sessionId: string;
  title: string;
}

type Tab = 'transcript' | 'terminal' | 'browser';

const TABS: { id: Tab; label: string }[] = [
  { id: 'transcript', label: 'Transcript' },
  { id: 'terminal', label: 'Terminal' },
  { id: 'browser', label: 'Browser' },
];

/** Builder (child) session of a live run: read-only transcript, live while it runs, plus its terminals and browser. */
export function TranscriptModal({ target, onClose }: { target: TranscriptTarget | null; onClose: () => void }) {
  if (!target) return null;
  return (
    <Modal open onClose={onClose} title={target.title} width={1080}>
      <TranscriptModalBody key={target.sessionId} sessionId={target.sessionId} />
    </Modal>
  );
}

function TranscriptModalBody({ sessionId }: { sessionId: string }) {
  const [tab, setTab] = useState<Tab>('transcript');
  return (
    <div className="lc-rl-tx">
      <div className="lc-rl-tabs" role="tablist" aria-label="Builder session views">
        {TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            role="tab"
            id={`lc-rl-tx-tab-${t.id}`}
            aria-selected={tab === t.id}
            aria-controls="lc-rl-tx-body"
            tabIndex={tab === t.id ? 0 : -1}
            className="lc-rl-tab"
            data-selected={tab === t.id || undefined}
            onClick={() => setTab(t.id)}
            onKeyDown={(e) => {
              if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
              e.preventDefault();
              const i = TABS.findIndex((x) => x.id === tab);
              const next = TABS[(i + (e.key === 'ArrowRight' ? 1 : TABS.length - 1)) % TABS.length].id;
              setTab(next);
              document.getElementById(`lc-rl-tx-tab-${next}`)?.focus();
            }}
          >
            {t.label}
          </button>
        ))}
      </div>
      <div className="lc-rl-tx-body" id="lc-rl-tx-body" role="tabpanel" aria-labelledby={`lc-rl-tx-tab-${tab}`}>
        {tab === 'transcript' ? (
          <TranscriptView sessionId={sessionId} />
        ) : tab === 'terminal' ? (
          <TerminalPanel sessionId={sessionId} />
        ) : (
          <BrowserPanel sessionId={sessionId} />
        )}
      </div>
    </div>
  );
}
