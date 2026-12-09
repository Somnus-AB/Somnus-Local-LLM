import { useEffect } from 'react';
import { clsx } from 'clsx';
import type { TrainingJob } from '../../../shared/training';
import { formatDuration, formatRelativeTime } from '../../lib/format';
import { useApp } from '../../state/store';
import { selectActiveJobCount, useTraining, type TrainTab } from '../../state/trainingStore';
import { ProgressBar, useNow } from './TrainUi';
import {
  METHOD_SHORT,
  baseModelLabel,
  bestJobScore,
  formatPercent,
  formatScore,
  isJobActive,
  jobDurationMs,
  jobStatusLabel,
  jobTone,
  normalizeProgress,
  roundProgress,
} from './trainLogic';

/** Sidebar content of the Train section: sub-navigation, jobs with status / phase / progress, datasets count. */
export default function TrainSidebarList() {
  const jobs = useTraining((s) => s.jobs);
  const loaded = useTraining((s) => s.loaded);
  const tab = useTraining((s) => s.tab);
  const jobId = useTraining((s) => s.jobId);
  const datasetsCount = useTraining((s) => s.datasets.length);
  const activeCount = useTraining(selectActiveJobCount);
  const now = useNow(activeCount > 0 ? 1000 : 60_000);

  useEffect(() => {
    void useTraining.getState().init();
  }, []);

  const links: { id: TrainTab; label: string; meta: string | null }[] = [
    { id: 'overview', label: 'Overview', meta: null },
    { id: 'datasets', label: 'Datasets', meta: String(datasetsCount) },
    { id: 'jobs', label: 'Jobs', meta: activeCount > 0 ? `${activeCount} active` : String(jobs.length) },
    { id: 'compare', label: 'Compare', meta: null },
  ];

  return (
    <div className="lc-trs">
      <nav className="lc-trs-links" aria-label="Train pages">
        {links.map((l) => (
          <button
            key={l.id}
            type="button"
            className={clsx('lc-trs-link', tab === l.id && !(l.id === 'jobs' && jobId) && 'is-active')}
            aria-current={tab === l.id ? 'page' : undefined}
            onClick={() => {
              useTraining.getState().setTab(l.id);
              collapseSidebarIfNarrow();
            }}
          >
            <span>{l.label}</span>
            {l.meta && <span className="lc-trs-link-meta">{l.meta}</span>}
          </button>
        ))}
      </nav>

      <div className="lc-session-group-label lc-trs-group">Jobs</div>
      {jobs.length === 0 ? (
        <div className="lc-session-empty">{loaded ? 'Your training jobs will show up here.' : 'Loading…'}</div>
      ) : (
        <ul className="lc-trs-jobs" aria-label="Training jobs">
          {jobs.map((job) => (
            <SidebarJob key={job.id} job={job} active={tab === 'jobs' && jobId === job.id} now={now} />
          ))}
        </ul>
      )}
    </div>
  );
}

function SidebarJob({ job, active, now }: { job: TrainingJob; active: boolean; now: number }) {
  const running = isJobActive(job);
  const progress = normalizeProgress(job.progress);
  const rounds = roundProgress(job);
  const score = bestJobScore(job);
  const meta = running
    ? [
        jobStatusLabel(job),
        rounds && rounds.total > 0 ? `R${Math.max(1, rounds.current)}/${rounds.total}` : null,
        progress !== null ? formatPercent(progress) : null,
      ]
        .filter(Boolean)
        .join(' · ')
    : [METHOD_SHORT[job.config.method], score !== null ? `score ${formatScore(score)}` : jobStatusLabel(job), formatRelativeTime(job.updatedAt, now)]
        .filter(Boolean)
        .join(' · ');
  const tooltip = [
    job.config.name,
    `${METHOD_SHORT[job.config.method]} · ${baseModelLabel(job.config.baseModel)}`,
    running ? `${jobStatusLabel(job)} · ${formatDuration(jobDurationMs(job, now))}` : jobStatusLabel(job),
    job.phaseDetail,
    job.error,
  ]
    .filter(Boolean)
    .join('\n');

  return (
    <li className={clsx('lc-trs-job', active && 'is-active')} data-status={job.status}>
      <button
        type="button"
        className="lc-trs-job-main"
        onClick={() => {
          useTraining.getState().openJob(job.id);
          collapseSidebarIfNarrow();
        }}
        title={tooltip}
        aria-current={active ? 'page' : undefined}
      >
        <span className="lc-trs-job-dot" data-tone={jobTone(job.status)} aria-hidden="true" />
        <span className="lc-trs-job-text">
          <span className="lc-trs-job-name">{job.config.name}</span>
          <span className="lc-trs-job-meta">{meta}</span>
        </span>
      </button>
      {job.status === 'running' && <ProgressBar value={progress} thin label={`${job.config.name} progress`} />}
    </li>
  );
}

function collapseSidebarIfNarrow(): void {
  if (typeof window === 'undefined' || window.innerWidth >= 900) return;
  const s = useApp.getState();
  if (!s.ui.sidebarCollapsed) s.toggleSidebar();
}
