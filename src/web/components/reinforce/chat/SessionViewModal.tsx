import { useEffect, useState } from 'react';
import { socket } from '../../../api/ws';
import { useApp } from '../../../state/store';
import { Modal } from '../../common/Modal';
import { SessionTabs, type LiveTab } from '../LivePanel';
import type { SessionViewTarget } from './chatTypes';

/**
 * OPEN TRANSCRIPT / OPEN LIVE VIEW: a builder (child) session in a large modal with Transcript, Browser and Terminal
 * tabs, live while the session runs.
 */
export function SessionViewModal({ target, onClose }: { target: SessionViewTarget | null; onClose: () => void }) {
  if (!target) return null;
  return (
    <Modal open onClose={onClose} title={target.title} width={1120}>
      <SessionViewBody key={`${target.sessionId}:${target.tab}`} target={target} />
    </Modal>
  );
}

function SessionViewBody({ target }: { target: SessionViewTarget }) {
  const [tab, setTab] = useState<LiveTab>(target.tab);
  const running = useApp((s) => s.runtime[target.sessionId]?.running === true);

  // A session_state snapshot drives the LIVE badge (and pending prompts elsewhere).
  useEffect(() => {
    socket.send({ type: 'subscribe', sessionId: target.sessionId });
  }, [target.sessionId]);

  return (
    <div className="lc-rf-sv">
      <SessionTabs
        sessionId={target.sessionId}
        tab={tab}
        onTabChange={setTab}
        idPrefix="lc-rf-sv"
        meta={
          running ? (
            <span className="lc-rf-live-badge">
              <span className="lc-rf-dot is-running" aria-hidden="true" />
              Live
            </span>
          ) : (
            <span className="lc-rf-hud">Finished</span>
          )
        }
      />
    </div>
  );
}
