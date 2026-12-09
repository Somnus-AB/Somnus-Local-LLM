import { useCallback, useMemo, useState } from 'react';
import { TriangleAlert, X } from 'lucide-react';
import type { ReinforceRun } from '../../../../shared/protocol';
import { useReinforce, type RunPanelTab } from '../../../state/reinforceStore';
import { RequirementsCard } from '../AuditParts';
import { useNow } from '../hooks';
import { IterationTimeline, iterationDomId } from '../IterationTimeline';
import { LearningsPanel } from '../LearningsPanel';
import LiveDashboard from '../live/LiveDashboard';
import { PhasePipeline } from '../PhasePipeline';
import { runKind } from '../reinforceLogic';
import { ScoreChart } from '../ScoreChart';
import { SectionErrorBoundary } from '../SectionErrorBoundary';
import type { RunChatActions } from './chatTypes';
import { environmentSummary } from './environmentLogic';
import { RunConsoles } from './RunConsoles';
import { RunSettings } from './RunSettings';
import { editedKeys } from './threadLogic';

const TABS: readonly { id: RunPanelTab; label: string }[] = [
  { id: 'settings', label: 'Settings' },
  { id: 'dashboard', label: 'Dashboard' },
  { id: 'consoles', label: 'Consoles' },
  { id: 'learnings', label: 'Learnings' },
];

/** Right side panel of a run chat: SETTINGS · DASHBOARD · CONSOLES · LEARNINGS. */
export function RunSidePanel({ run, actions }: { run: ReinforceRun; actions: RunChatActions }) {
  const tab = useReinforce((s) => s.panel.tab);
  const unsaved = useReinforce((s) => editedKeys(run.config, s.edits[run.id]).length);
  const kind = runKind(run);
  const envTone = useMemo(() => environmentSummary(run.config.environment, run.environment)?.tone ?? null, [run.config.environment, run.environment]);

  return (
    <aside className="lc-rf-panel" data-tab={tab} aria-label="Run settings and dashboard">
      <div className="lc-rf-panel-head">
        <div className="lc-rf-tabs" role="tablist" aria-label="Run panel">
          {TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              role="tab"
              id={`lc-rf-panel-tab-${t.id}`}
              aria-selected={tab === t.id}
              aria-controls="lc-rf-panel-body"
              tabIndex={tab === t.id ? 0 : -1}
              className="lc-rf-tab"
              data-selected={tab === t.id || undefined}
              onClick={() => useReinforce.getState().setPanel({ tab: t.id })}
              onKeyDown={(e) => {
                if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
                e.preventDefault();
                const i = TABS.findIndex((x) => x.id === tab);
                const next = TABS[(i + (e.key === 'ArrowRight' ? 1 : TABS.length - 1)) % TABS.length].id;
                useReinforce.getState().setPanel({ tab: next });
                document.getElementById(`lc-rf-panel-tab-${next}`)?.focus();
              }}
            >
              {t.label}
              {t.id === 'settings' && unsaved > 0 && (
                <span className="lc-rf-tab-badge" aria-label={`${unsaved} unsaved`}>
                  {unsaved}
                </span>
              )}
              {t.id === 'consoles' && (envTone === 'danger' || envTone === 'warning') && (
                <span className={`lc-rf-tab-alert is-${envTone}`} aria-label={envTone === 'danger' ? 'Environment problem' : 'Environment starting'} />
              )}
              {t.id === 'learnings' && run.learnings.length > 0 && <span className="lc-rf-tab-count">{run.learnings.length}</span>}
            </button>
          ))}
        </div>
        <button
          type="button"
          className="lc-rf-icon-btn"
          onClick={() => useReinforce.getState().setPanel({ open: false })}
          aria-label="Close panel"
          title="Close panel"
        >
          <X size={15} aria-hidden="true" />
        </button>
      </div>
      <div className="lc-rf-panel-body" id="lc-rf-panel-body" role="tabpanel" aria-labelledby={`lc-rf-panel-tab-${tab}`}>
        <SectionErrorBoundary label={TABS.find((t) => t.id === tab)?.label ?? 'Panel'} resetKey={`${run.id}:${tab}`}>
          {tab === 'settings' ? (
            <RunSettings run={run} />
          ) : tab === 'dashboard' ? (
            kind === 'live' ? (
              run.config.live ? (
                <div className="lc-rf-panel-live">
                  <LiveDashboard run={run} embedded />
                </div>
              ) : (
                <div className="lc-rf-callout is-error" role="alert">
                  <TriangleAlert size={14} aria-hidden="true" />
                  <span>This LIVE run has no live configuration, so there is nothing to chart.</span>
                </div>
              )
            ) : (
              <GoalDashboard run={run} actions={actions} />
            )
          ) : tab === 'consoles' ? (
            <RunConsoles run={run} />
          ) : (
            <LearningsPanel learnings={run.learnings} kind={kind} />
          )}
        </SectionErrorBoundary>
      </div>
    </aside>
  );
}

function GoalDashboard({ run, actions }: { run: ReinforceRun; actions: RunChatActions }) {
  const now = useNow(1000, run.status === 'running');
  const [expanded, setExpanded] = useState<ReadonlySet<number>>(() => new Set());

  const toggle = useCallback((index: number) => {
    setExpanded((prev) => {
      const next = new Set(prev);
      if (next.has(index)) next.delete(index);
      else next.add(index);
      return next;
    });
  }, []);

  const reveal = useCallback((index: number) => {
    setExpanded((prev) => (prev.has(index) ? prev : new Set(prev).add(index)));
    window.requestAnimationFrame(() =>
      document.getElementById(iterationDomId(index))?.scrollIntoView({ block: 'nearest', behavior: 'smooth' }),
    );
  }, []);

  return (
    <div className="lc-rf-dash">
      <PhasePipeline run={run} />
      <ScoreChart run={run} onSelectIteration={reveal} />
      <RequirementsCard run={run} />
      <IterationTimeline
        run={run}
        expanded={expanded}
        now={now}
        viewingSessionId={null}
        onToggle={toggle}
        onOpenTranscript={(it) =>
          it.sessionId &&
          actions.openSession({
            sessionId: it.sessionId,
            title: `${run.title || 'Run'} · ${it.index === 0 ? 'Baseline' : `Iteration #${it.index}`}`,
            tab: 'transcript',
          })
        }
        onRestore={actions.requestRestore}
        onOpenImages={actions.openImages}
      />
    </div>
  );
}
