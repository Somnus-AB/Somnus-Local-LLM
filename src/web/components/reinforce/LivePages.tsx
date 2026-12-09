import type { ReinforceRun } from '../../../shared/protocol';
import { useReinforce } from '../../state/reinforceStore';
import LiveWizard from './live/LiveWizard';
import { ReinforceNav } from './ReinforceNav';
import { SectionErrorBoundary } from './SectionErrorBoundary';

/**
 * The LIVE wizard inside the Reinforce workspace: a new LIVE run (advanced setup), a draft LIVE run being edited
 * (saved with PATCH) or a duplicated configuration.
 */
export function LiveRunPage() {
  const target = useReinforce((s) => s.liveWizard);
  const editingRunId = target?.runId ?? null;
  const store = useReinforce.getState;

  return (
    <div className="lc-rf-page" data-kind="live">
      <ReinforceNav
        trail={
          editingRunId
            ? [
                { label: 'Live', tag: true },
                { label: target?.title || 'Draft run', title: editingRunId, onClick: () => store().selectRun(editingRunId) },
                { label: 'Edit draft' },
              ]
            : [{ label: 'Advanced setup', onClick: () => store().showAdvanced() }, { label: 'Live', tag: true }]
        }
      >
        {!editingRunId && (
          <button
            type="button"
            className="lc-rf-btn lc-rf-btn-sm lc-rf-btn-ghost"
            onClick={() => store().startNewRun('goal')}
            title="Build and improve a project instead"
          >
            Switch to goal
            <span className="lc-rf-arrow" aria-hidden="true" />
          </button>
        )}
      </ReinforceNav>
      <div className="lc-rf-page-body is-full">
        <SectionErrorBoundary label="LIVE wizard" resetKey={editingRunId ?? (target ? 'prefill' : 'new')}>
          <LiveWizard
            key={editingRunId ?? (target ? 'prefill' : 'new')}
            initialConfig={target?.config}
            runId={editingRunId ?? undefined}
            onCreated={(run: ReinforceRun) => store().onRunCreated(run)}
            onCancel={() => (editingRunId ? store().selectRun(editingRunId) : store().showHome())}
          />
        </SectionErrorBoundary>
      </div>
    </div>
  );
}
