import { useMemo, useState } from 'react';
import { clsx } from 'clsx';
import type { TrainingJob } from '../../../shared/training';
import { formatDuration, formatRelativeTime } from '../../lib/format';
import { selectJob, useTraining } from '../../state/trainingStore';
import JobDetail from './JobDetail';
import JobWizard from './JobWizard';
import { EmptyNote, ProgressBar, StatusChip, useNow } from './TrainUi';
import {
  METHOD_SHORT,
  PHASE_LABELS,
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

/** JOBS: job list, the new-job wizard, or a job's detail. */
export default function JobsTab() {
  const jobId = useTraining((s) => s.jobId);
  const job = useTraining((s) => selectJob(s, s.jobId));
  const wizardOpen = useTraining((s) => s.wizard !== null);
  const loaded = useTraining((s) => s.loaded);

  if (jobId) {
    if (job) return <JobDetail key={job.id} job={job} />;
    return (
      <div className="lc-tr-page">
        <EmptyNote
          action={
            <button type="button" className="lc-btn" onClick={() => useTraining.getState().openJob(null)}>
              ← All jobs
            </button>
          }
        >
          {loaded ? "This job doesn't exist anymore." : 'Loading job…'}
        </EmptyNote>
      </div>
    );
  }
  if (wizardOpen) return <JobWizard />;
  return <JobList />;
}

type JobFilter = 'all' | 'active' | 'finished';

function JobList() {
  const jobs = useTraining((s) => s.jobs);
  const loaded = useTraining((s) => s.loaded);
  const [filter, setFilter] = useState<JobFilter>('all');
  const hasActive = jobs.some(isJobActive);
  const now = useNow(hasActive ? 1000 : 30_000);

  const visible = useMemo(
    () =>
      jobs.filter((j) => (filter === 'all' ? true : filter === 'active' ? isJobActive(j) : !isJobActive(j))),
    [jobs, filter],
  );
  const counts = useMemo(() => {
    let active = 0;
    for (const j of jobs) if (isJobActive(j)) active++;
    return { all: jobs.length, active, finished: jobs.length - active };
  }, [jobs]);

  return (
    <div className="lc-tr-page">
      <header className="lc-tr-page-head">
        <div>
          <div className="lc-eyebrow">Jobs</div>
          <h2 className="lc-display lc-tr-page-title">Your models.</h2>
          <p className="lc-tr-page-lede">
            One GPU job runs at a time; the rest wait in the queue. Specialize jobs need no GPU and run right away.
          </p>
        </div>
        <div className="lc-tr-page-actions">
          <button type="button" className="lc-btn lc-btn-primary lc-btn-lg lc-tr-arrowbtn" onClick={() => useTraining.getState().openWizard()}>
            New training job →
          </button>
        </div>
      </header>

      {jobs.length === 0 ? (
        <EmptyNote
          action={
            <button
              type="button"
              className="lc-btn lc-tr-arrowbtn"
              onClick={() => useTraining.getState().openWizard({ method: 'rl' })}
            >
              Become the best at… →
            </button>
          }
        >
          {loaded ? 'No training jobs yet. Pick a method in the wizard — or just describe what the model should be best at.' : 'Loading jobs…'}
        </EmptyNote>
      ) : (
        <>
          <div className="lc-tr-seg" role="radiogroup" aria-label="Filter jobs">
            {(['all', 'active', 'finished'] as const).map((f) => (
              <button
                key={f}
                type="button"
                role="radio"
                aria-checked={filter === f}
                className={clsx('lc-tr-seg-btn', filter === f && 'is-active')}
                onClick={() => setFilter(f)}
              >
                {f} <span className="lc-tr-seg-count">{counts[f]}</span>
              </button>
            ))}
          </div>
          {visible.length === 0 ? (
            <EmptyNote>{filter === 'active' ? 'Nothing is training right now.' : 'No finished jobs yet.'}</EmptyNote>
          ) : (
            <div className="lc-tr-jobtable">
              <div className="lc-tr-jobhead" aria-hidden="true">
                <span>Model</span>
                <span>Status</span>
                <span className="is-num">Score</span>
                <span className="is-num">Time</span>
              </div>
              <ul className="lc-tr-joblist">
                {visible.map((job) => (
                  <JobRow key={job.id} job={job} now={now} />
                ))}
              </ul>
            </div>
          )}
        </>
      )}
    </div>
  );
}

/** One job in a list (the Overview's recent jobs use the compact variant). */
export function JobRow({ job, now, compact = false }: { job: TrainingJob; now: number; compact?: boolean }) {
  const active = isJobActive(job);
  const progress = normalizeProgress(job.progress);
  const rounds = roundProgress(job);
  const score = bestJobScore(job);
  const phaseText = [
    job.status === 'queued' ? 'Waiting for the GPU' : PHASE_LABELS[job.phase],
    rounds && rounds.total > 0 && job.status === 'running' ? `round ${Math.max(1, rounds.current)}/${rounds.total}` : null,
    progress !== null && job.status === 'running' ? formatPercent(progress) : null,
  ]
    .filter(Boolean)
    .join(' · ');
  const detail = active
    ? (job.phaseDetail ?? phaseText)
    : job.status === 'completed'
      ? job.outputModel
        ? `→ ${job.outputModel}`
        : 'Finished'
      : (job.error ?? (job.status === 'stopped' ? 'Stopped by you' : ''));

  return (
    <li className={clsx('lc-tr-jobrow', compact && 'is-compact')} data-status={job.status}>
      <button type="button" className="lc-tr-jobrow-main" onClick={() => useTraining.getState().openJob(job.id)}>
        <span className="lc-tr-jobrow-name">
          <span className="lc-tr-jobrow-title">{job.config.name}</span>
          <span className="lc-tr-jobrow-sub lc-mono">
            {METHOD_SHORT[job.config.method]} · {baseModelLabel(job.config.baseModel)}
          </span>
        </span>
        <span className="lc-tr-jobrow-state">
          <span className="lc-tr-jobrow-statusline">
            <StatusChip tone={jobTone(job.status)}>{jobStatusLabel(job)}</StatusChip>
            {active && !compact && <span className="lc-tr-jobrow-phase">{phaseText}</span>}
          </span>
          {active && <ProgressBar value={job.status === 'queued' ? 0 : progress} thin label={`${job.config.name} progress`} />}
          {detail && (
            <span className={clsx('lc-tr-jobrow-detail', job.status === 'failed' && 'is-error')} title={detail}>
              {detail}
            </span>
          )}
        </span>
        {!compact && <span className="lc-tr-jobrow-score lc-mono">{score !== null ? formatScore(score) : '—'}</span>}
        <span className="lc-tr-jobrow-time lc-mono" title={new Date(job.createdAt).toLocaleString()}>
          {active ? formatDuration(jobDurationMs(job, now)) : formatRelativeTime(job.updatedAt, now)}
        </span>
      </button>
    </li>
  );
}
