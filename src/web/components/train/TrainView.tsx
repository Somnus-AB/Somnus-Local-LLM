import { useEffect, useRef, useState } from 'react';
import { clsx } from 'clsx';
import type { TrainingEnvStatus } from '../../../shared/training';
import { selectActiveJobCount, useTraining, type TrainTab } from '../../state/trainingStore';
import { NEW_ITEM_EVENT, type NewItemEventDetail } from '../Sidebar';
import { MiniRing } from './brandParts';
import CompareTab from './CompareTab';
import DatasetsTab from './DatasetsTab';
import JobsTab from './JobsTab';
import OverviewTab from './OverviewTab';
import SimpleTrainGuide from './SimpleTrainGuide';
import { StatusChip } from './TrainUi';
import type { StatusTone } from './trainLogic';

/**
 * Train workspace (SPEC-PHASE3.md §5.3 / §9.2): a dedicated full-screen section with its own navigation —
 * OVERVIEW · DATASETS · JOBS · COMPARE.
 */

const TABS: { id: TrainTab; label: string }[] = [
  { id: 'overview', label: 'Overview' },
  { id: 'datasets', label: 'Datasets' },
  { id: 'jobs', label: 'Jobs' },
  { id: 'compare', label: 'Compare' },
];

/** Simple view is the default for new users; the choice is remembered on this PC. */
const MODE_KEY = 'lc.train.mode';
function readSimpleMode(): boolean {
  try {
    return localStorage.getItem(MODE_KEY) !== 'advanced';
  } catch {
    return true;
  }
}

export default function TrainView() {
  const [simple, setSimple] = useState(readSimpleMode);
  const tab = useTraining((s) => s.tab);
  const datasetId = useTraining((s) => s.datasetId);
  const jobId = useTraining((s) => s.jobId);
  const wizardOpen = useTraining((s) => s.wizard !== null);
  const loaded = useTraining((s) => s.loaded);
  const loading = useTraining((s) => s.loading);
  const loadError = useTraining((s) => s.loadError);
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    void useTraining.getState().init();
  }, []);

  useEffect(() => {
    const onNew = (e: Event) => {
      const detail = (e as CustomEvent<NewItemEventDetail>).detail;
      if (detail?.section === 'train') useTraining.getState().openWizard();
    };
    window.addEventListener(NEW_ITEM_EVENT, onNew);
    return () => window.removeEventListener(NEW_ITEM_EVENT, onNew);
  }, []);

  // Every new page starts at the top.
  useEffect(() => {
    scrollRef.current?.scrollTo({ top: 0 });
  }, [tab, datasetId, jobId, wizardOpen]);

  const toggleSimple = () => {
    const next = !simple;
    setSimple(next);
    try {
      localStorage.setItem(MODE_KEY, next ? 'simple' : 'advanced');
    } catch {
      /* private window: the choice simply lasts for this visit */
    }
    if (next) useTraining.getState().setTab('overview');
  };

  return (
    <div className="lc-tr" data-tab={tab} data-mode={simple ? 'simple' : 'advanced'}>
      <TrainNav tab={tab} simple={simple} onToggleSimple={toggleSimple} />
      {loadError && (
        <div className="lc-tr-loaderror" role="alert">
          <span>
            {loaded ? 'Some Train data could not be refreshed: ' : "Couldn't load the Train section: "}
            {loadError}
          </span>
          <button type="button" className="lc-tr-textbtn" onClick={() => void useTraining.getState().reload()} disabled={loading}>
            {loading ? 'Retrying…' : 'Retry'}
          </button>
        </div>
      )}
      <div className="lc-tr-scroll" ref={scrollRef}>
        {simple && tab === 'overview' ? (
          <SimpleTrainGuide />
        ) : (
          <>
            {simple && (
              <button type="button" className="lc-tr-textbtn lc-tr-guide-back" onClick={() => useTraining.getState().setTab('overview')}>
                ← Back to the guide
              </button>
            )}
            {tab === 'overview' ? <OverviewTab /> : tab === 'datasets' ? <DatasetsTab /> : tab === 'jobs' ? <JobsTab /> : <CompareTab />}
          </>
        )}
      </div>
    </div>
  );
}

function envIndicator(env: TrainingEnvStatus | null): { tone: StatusTone | 'warning'; label: string; title: string } {
  if (!env) return { tone: 'muted', label: 'Env', title: 'Checking the training environment' };
  if (env.setupRunning) return { tone: 'running', label: 'Setting up', title: 'The training environment is being set up' };
  if (env.ready) {
    const device = env.device === 'rocm' ? 'ROCm' : env.device === 'cuda' ? 'CUDA' : env.device === 'cpu' ? 'CPU' : 'Ready';
    return { tone: 'ok', label: device, title: env.gpuName ? `Ready · ${env.gpuName}` : 'Training environment ready' };
  }
  return { tone: 'warning', label: 'Not set up', title: 'LoRA and RL jobs need the training environment (Overview → Set up)' };
}

function TrainNav({ tab, simple, onToggleSimple }: { tab: TrainTab; simple: boolean; onToggleSimple: () => void }) {
  const datasetsCount = useTraining((s) => s.datasets.length);
  const jobsCount = useTraining((s) => s.jobs.length);
  const activeJobs = useTraining(selectActiveJobCount);
  const env = useTraining((s) => s.env);
  const indicator = envIndicator(env);
  const counts: Partial<Record<TrainTab, number>> = { datasets: datasetsCount, jobs: jobsCount };

  return (
    <header className="lc-tr-nav">
      <div className="lc-tr-nav-title">
        <span className="lc-eyebrow">04 · Train</span>
      </div>
      <nav className="lc-tr-nav-tabs" role="tablist" aria-label="Train" hidden={simple}>
        {TABS.map((t, i) => (
          <button
            key={t.id}
            type="button"
            role="tab"
            aria-selected={t.id === tab}
            className={clsx('lc-tr-nav-tab', t.id === tab && 'is-active')}
            onClick={() => useTraining.getState().setTab(t.id)}
          >
            <span className="lc-tr-nav-index">{String(i + 1).padStart(2, '0')}</span>
            <span>{t.label}</span>
            {counts[t.id] ? <span className="lc-tr-nav-count">{counts[t.id]}</span> : null}
          </button>
        ))}
      </nav>
      <span className="lc-tr-spacer" />
      {activeJobs > 0 && (
        <button
          type="button"
          className="lc-tr-nav-active"
          onClick={() => {
            const s = useTraining.getState();
            const running = s.jobs.find((j) => j.status === 'running') ?? s.jobs.find((j) => j.status === 'queued');
            if (running) s.openJob(running.id);
          }}
          title="Open the running job"
        >
          <MiniRing size={16} spinning />
          <span>
            {activeJobs} active job{activeJobs === 1 ? '' : 's'}
          </span>
        </button>
      )}
      <button type="button" className="lc-tr-textbtn" onClick={onToggleSimple} aria-pressed={!simple}>
        {simple ? 'Show all tools' : 'Simple view'}
      </button>
      <button type="button" className="lc-tr-nav-env" onClick={() => useTraining.getState().setTab('overview')} title={indicator.title}>
        <StatusChip tone={indicator.tone}>{indicator.label}</StatusChip>
      </button>
      <button type="button" className="lc-btn lc-btn-primary lc-tr-arrowbtn" onClick={() => useTraining.getState().openWizard()}>
        New job →
      </button>
    </header>
  );
}
