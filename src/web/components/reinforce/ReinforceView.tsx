import { useEffect, useLayoutEffect, useRef } from 'react';
import { useReinforce } from '../../state/reinforceStore';
import { AdvancedSetup } from './AdvancedSetup';
import { RunChat } from './chat/RunChat';
import { GoalRunPage } from './GoalRunPage';
import { LiveRunPage } from './LivePages';
import { ReinforceHome } from './ReinforceHome';
import { SectionErrorBoundary } from './SectionErrorBoundary';

/**
 * Reinforce section (SPEC-PHASE3.md §4.3 / §9.1 / §10.1) — a dedicated full-screen workspace: the chat-first home, the
 * advanced setup (kind chooser → GOAL form / LIVE wizard), or the selected run as a chat (goal and LIVE runs).
 */
export default function ReinforceView() {
  const selectedRunId = useReinforce((s) => s.selectedRunId);
  const homeView = useReinforce((s) => s.homeView);
  const rootRef = useRef<HTMLDivElement>(null);
  const view = selectedRunId ? `run:${selectedRunId}` : homeView;

  useEffect(() => {
    void useReinforce.getState().init();
  }, []);

  // Every page starts at the top.
  useLayoutEffect(() => {
    if (rootRef.current) rootRef.current.scrollTop = 0;
  }, [view]);

  return (
    <div ref={rootRef} className="lc-rf" data-view={selectedRunId ? 'run' : homeView}>
      <SectionErrorBoundary label="Reinforce" resetKey={view}>
        {selectedRunId ? (
          <RunChat key={selectedRunId} runId={selectedRunId} />
        ) : homeView === 'goal' ? (
          <GoalRunPage />
        ) : homeView === 'live' ? (
          <LiveRunPage />
        ) : homeView === 'advanced' ? (
          <AdvancedSetup />
        ) : (
          <ReinforceHome />
        )}
      </SectionErrorBoundary>
    </div>
  );
}
