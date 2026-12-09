import { useReinforce } from '../../state/reinforceStore';
import { KindChooser } from './KindChooser';
import { ReinforceNav } from './ReinforceNav';
import { RecentRuns } from './ReinforceHome';

/** ADVANCED SETUP →: the GOAL / LIVE kind chooser leading to the full form and the LIVE wizard. */
export function AdvancedSetup() {
  const summaries = useReinforce((s) => s.summaries);
  return (
    <div className="lc-rf-page" data-kind="advanced">
      <ReinforceNav trail={[{ label: 'Advanced setup' }]}>
        <button
          type="button"
          className="lc-rf-btn lc-rf-btn-sm lc-rf-btn-ghost"
          onClick={() => useReinforce.getState().showHome()}
          title="Describe the run in plain language instead"
        >
          Describe it instead
          <span className="lc-rf-arrow" aria-hidden="true" />
        </button>
      </ReinforceNav>
      <div className="lc-rf-home-body">
        <KindChooser />
        {summaries.length > 0 && <RecentRuns summaries={summaries} />}
      </div>
    </div>
  );
}
