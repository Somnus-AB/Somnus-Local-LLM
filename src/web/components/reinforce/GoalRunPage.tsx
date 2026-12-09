import { useReinforce } from '../../state/reinforceStore';
import { NewRunForm } from './NewRunForm';
import { ReinforceNav } from './ReinforceNav';

/** Full-page GOAL run form (advanced setup, duplicate a run, or edit a draft run). */
export function GoalRunPage() {
  const editingRunId = useReinforce((s) => s.draft?.editingRunId ?? null);
  const store = useReinforce.getState;
  return (
    <div className="lc-rf-page" data-kind="goal">
      <ReinforceNav
        trail={
          editingRunId
            ? [
                { label: 'Goal', tag: true },
                { label: editingRunId.slice(0, 8), title: editingRunId, onClick: () => store().selectRun(editingRunId) },
                { label: 'Edit draft' },
              ]
            : [{ label: 'Advanced setup', onClick: () => store().showAdvanced() }, { label: 'Goal', tag: true }]
        }
      >
        {!editingRunId && (
          <button
            type="button"
            className="lc-rf-btn lc-rf-btn-sm lc-rf-btn-ghost"
            onClick={() => store().startNewRun('live')}
            title="Learn from streaming data instead"
          >
            Switch to live
            <span className="lc-rf-arrow" aria-hidden="true" />
          </button>
        )}
      </ReinforceNav>
      <div className="lc-rf-page-body">
        <NewRunForm />
      </div>
    </div>
  );
}
