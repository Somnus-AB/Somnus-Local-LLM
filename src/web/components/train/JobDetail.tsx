import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { clsx } from 'clsx';
import type { TrainingJob, TrainingResumePoint, TrainingSample } from '../../../shared/training';
import { trainingApi } from '../../api/trainingApi';
import { errorMessage, formatDuration, formatRelativeTime } from '../../lib/format';
import { useApp } from '../../state/store';
import { selectJobLog, useTraining } from '../../state/trainingStore';
import { MiniRing } from './brandParts';
import { EvalBars, LossChart, RoundsChart } from './TrainCharts';
import { ConfirmModal, EmptyNote, LogConsole, ProgressBar, Stat, StatusChip, useNow } from './TrainUi';
import {
  ALGORITHMS,
  METHOD_SHORT,
  PHASE_LABELS,
  baseModelLabel,
  bestJobScore,
  formatLearningRate,
  formatPercent,
  formatScore,
  isJobActive,
  jobDurationMs,
  jobStatusLabel,
  jobTone,
  methodInfo,
  normalizeProgress,
  parseDownloadDetail,
  pipelineFor,
  pipelineIndex,
  referenceEvals,
  roundProgress,
} from './trainLogic';

/** Job detail: pipeline, progress & download, charts, rounds, samples, log, stop / resume, output model → chat / compare. */
export default function JobDetail({ job }: { job: TrainingJob }) {
  const active = isJobActive(job);
  const now = useNow(active ? 1000 : 60_000);
  const log = useTraining((s) => selectJobLog(s, job.id));
  const datasets = useTraining((s) => s.datasets);
  const [confirmStop, setConfirmStop] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [confirmResume, setConfirmResume] = useState(false);
  const [resuming, setResuming] = useState(false);
  const resumable = !active ? (job.resumable ?? null) : null;
  const progress = normalizeProgress(job.progress);
  const rounds = roundProgress(job);
  const score = bestJobScore(job);
  const refs = referenceEvals(job.evals);
  const info = methodInfo(job.config.method);
  const download = job.phase === 'preparing' ? parseDownloadDetail(job.phaseDetail) : null;
  const datasetNames = job.config.datasetIds.map((id) => datasets.find((d) => d.id === id)?.name ?? 'deleted dataset');

  useEffect(() => {
    if (!active) setStopping(false);
    else setResuming(false);
  }, [active]);

  const baselineModel = useMemo(() => {
    const baseline = [...job.evals].reverse().find((e) => /baseline/i.test(e.label));
    if (baseline) return baseline.model;
    return job.config.method === 'modelfile' ? job.config.baseModel : null;
  }, [job.evals, job.config.method, job.config.baseModel]);

  return (
    <div className="lc-tr-page lc-tr-job">
      <button type="button" className="lc-tr-back" onClick={() => useTraining.getState().openJob(null)}>
        ← All jobs
      </button>

      <header className="lc-tr-detail-head">
        <div className="lc-tr-detail-title">
          <div className="lc-eyebrow">
            Job · {info.title} · {METHOD_SHORT[job.config.method]}
          </div>
          <h2 className="lc-display lc-tr-page-title">{job.config.name}</h2>
          <p className="lc-tr-page-lede lc-mono">
            {baseModelLabel(job.config.baseModel)} → {job.outputModel ?? `${job.config.name}:latest`}
          </p>
        </div>
        <div className="lc-tr-detail-actions">
          <StatusChip tone={jobTone(job.status)}>{jobStatusLabel(job)}</StatusChip>
          {active ? (
            <button type="button" className="lc-btn lc-btn-danger" onClick={() => setConfirmStop(true)} disabled={stopping}>
              {stopping ? 'Stopping…' : '■ Stop'}
            </button>
          ) : (
            <>
              {resumable && (
                <button
                  type="button"
                  className="lc-btn lc-btn-primary"
                  onClick={() => setConfirmResume(true)}
                  disabled={resuming}
                  title={resumeSummary(resumable)}
                >
                  {resuming ? 'Resuming…' : '▶ Resume'}
                </button>
              )}
              <button type="button" className="lc-btn lc-btn-ghost" onClick={() => setConfirmDelete(true)}>
                Delete
              </button>
            </>
          )}
          {job.outputModel && baselineModel && baselineModel !== job.outputModel && (
            <button
              type="button"
              className="lc-btn"
              onClick={() => useTraining.getState().openCompare([job.outputModel as string, baselineModel])}
            >
              Compare →
            </button>
          )}
          {job.outputModel && (
            <button type="button" className="lc-btn lc-btn-primary lc-tr-arrowbtn" onClick={() => void chatWithModel(job.outputModel as string)}>
              Chat with it →
            </button>
          )}
        </div>
      </header>

      <Pipeline job={job} />

      {active && (
        <section className="lc-tr-runstate" aria-label="Progress">
          <div className="lc-tr-runstate-row">
            {job.status === 'running' ? <MiniRing size={18} spinning /> : <span className="lc-tr-queued-mark" aria-hidden="true" />}
            <span className="lc-tr-runstate-phase">{job.status === 'queued' ? 'Queued — waiting for the GPU' : PHASE_LABELS[job.phase]}</span>
            {rounds && rounds.total > 0 && job.status === 'running' && (
              <span className="lc-hud-label">
                Round {Math.max(1, rounds.current)} / {rounds.total}
              </span>
            )}
            <span className="lc-tr-spacer" />
            <span className="lc-mono lc-tr-muted">{formatDuration(jobDurationMs(job, now))}</span>
            {progress !== null && <span className="lc-mono">{formatPercent(progress)}</span>}
          </div>
          {!download && <ProgressBar value={job.status === 'queued' ? 0 : progress} label="Job progress" />}
          {job.phaseDetail && !download && <div className="lc-tr-runstate-detail">{job.phaseDetail}</div>}
          {download && (
            <div className="lc-tr-download">
              <div className="lc-tr-runstate-row">
                <span className="lc-eyebrow">Downloading base model</span>
                <span className="lc-tr-runstate-detail">{download.label}</span>
                <span className="lc-tr-spacer" />
                <span className="lc-mono">
                  {formatAmount(download.done)} / {formatAmount(download.total)} {download.unit} · {formatPercent(download.fraction)}
                </span>
              </div>
              <ProgressBar value={download.fraction} label="Download progress" />
            </div>
          )}
        </section>
      )}

      {job.error && (
        <div className="lc-tr-banner is-error" role="alert">
          <strong>{job.status === 'stopped' ? 'Stopped' : 'Failed'}:</strong> {job.error}
        </div>
      )}
      {resumable && (
        <div className="lc-tr-banner">
          <strong>Can continue:</strong> {resumeSummary(resumable)} Press Resume when the PC is free to train.
        </div>
      )}
      {job.status === 'stopped' && !job.error && (
        <div className="lc-tr-banner">
          Stopped{job.config.method === 'rl' && job.outputModel ? ` — the best accepted round is kept as ${job.outputModel}.` : '.'}
        </div>
      )}
      {job.status === 'completed' && job.outputModel && (
        <div className="lc-tr-outcome">
          <span className="lc-eyebrow">Output model</span>
          <span className="lc-tr-outcome-name lc-mono">{job.outputModel}</span>
          {score !== null && (
            <span className="lc-tr-outcome-score">
              Score <strong>{formatScore(score)}</strong>
              {refs.baseline !== null && <span className="lc-tr-muted"> · baseline {formatScore(refs.baseline)}</span>}
              {refs.teacher !== null && <span className="lc-tr-muted"> · teacher {formatScore(refs.teacher)}</span>}
            </span>
          )}
          <span className="lc-tr-spacer" />
          <button type="button" className="lc-btn lc-btn-primary lc-tr-arrowbtn" onClick={() => void chatWithModel(job.outputModel as string)}>
            Chat with it →
          </button>
        </div>
      )}

      <div className="lc-tr-stats lc-tr-stats-wide">
        <Stat label="Base model" value={baseModelLabel(job.config.baseModel)} title={job.config.baseModel} />
        <Stat label="Best score" value={score !== null ? formatScore(score) : '—'} />
        <Stat label={active ? 'Elapsed' : 'Duration'} value={formatDuration(jobDurationMs(job, now))} />
        <Stat label="Created" value={formatRelativeTime(job.createdAt, now)} title={new Date(job.createdAt).toLocaleString()} />
        <Stat label="Quantization" value={job.config.quantize.toUpperCase()} />
        <Stat label="Device" value={job.config.device.toUpperCase()} />
      </div>

      {job.config.method !== 'modelfile' && (
        <section className="lc-tr-section">
          <div className="lc-tr-section-head">
            <span className="lc-eyebrow">Loss</span>
            <span className="lc-tr-muted">Train loss per step; eval loss on the held-out split.</span>
          </div>
          <div className="lc-tr-card">
            <LossChart metrics={job.metrics} />
          </div>
        </section>
      )}

      {job.config.method === 'rl' && (
        <>
          <section className="lc-tr-section">
            <div className="lc-tr-section-head">
              <span className="lc-eyebrow">Reward &amp; eval per round</span>
              <span className="lc-tr-muted">A round is kept only when the held-out eval improves.</span>
            </div>
            <div className="lc-tr-card">
              <RoundsChart job={job} />
            </div>
          </section>
          <RoundsTable job={job} now={now} />
        </>
      )}

      {job.evals.length > 0 && (
        <section className="lc-tr-section">
          <div className="lc-tr-section-head">
            <span className="lc-eyebrow">Evaluations</span>
          </div>
          <div className="lc-tr-card">
            <EvalBars evals={job.evals} />
          </div>
        </section>
      )}

      {job.config.method === 'rl' && job.rounds.length > 0 && <SampleBrowser job={job} />}

      <section className="lc-tr-section">
        <div className="lc-tr-section-head">
          <span className="lc-eyebrow">Log</span>
        </div>
        <LogConsole text={log} label="Job log" live={job.status === 'running'} emptyText="No output yet." height={320} />
      </section>

      <details className="lc-tr-config">
        <summary className="lc-eyebrow">Configuration</summary>
        <dl className="lc-tr-review">
          <dt>Method</dt>
          <dd>{info.title}</dd>
          <dt>Base model</dt>
          <dd className="lc-mono">{job.config.baseModel}</dd>
          <dt>Datasets</dt>
          <dd>{datasetNames.length > 0 ? datasetNames.join(', ') : '—'}</dd>
          {job.config.method !== 'modelfile' && (
            <>
              <dt>Hyperparameters</dt>
              <dd className="lc-mono">
                {job.config.hyper.epochs} ep · lr {formatLearningRate(job.config.hyper.learningRate)} · r{job.config.hyper.loraRank}/α
                {job.config.hyper.loraAlpha} · batch {job.config.hyper.batchSize}×{job.config.hyper.gradAccum} · seq {job.config.hyper.maxSeqLen}
              </dd>
            </>
          )}
          {job.config.rl && (
            <>
              <dt>Objective</dt>
              <dd>{job.config.rl.objective}</dd>
              <dt>Teacher / judge</dt>
              <dd className="lc-mono">
                {job.config.rl.teacherModel} / {job.config.rl.judgeModel}
              </dd>
              <dt>Rounds</dt>
              <dd className="lc-mono">
                {job.config.rl.rounds} × {job.config.rl.promptsPerRound} prompts × {job.config.rl.samplesPerPrompt} samples · eval{' '}
                {job.config.rl.evalSize} · target {job.config.rl.targetScore} ·{' '}
                {ALGORITHMS.find((a) => a.value === job.config.rl?.algorithm)?.label ?? job.config.rl.algorithm}
              </dd>
              <dt>Sources</dt>
              <dd>
                {[
                  job.config.rl.sources.huggingface && 'Hugging Face',
                  job.config.rl.sources.synthetic && 'Synthetic',
                  job.config.rl.sources.urls.length > 0 && `${job.config.rl.sources.urls.length} URLs`,
                  job.config.rl.sources.folder,
                ]
                  .filter(Boolean)
                  .join(' · ') || '—'}
              </dd>
            </>
          )}
          {job.config.systemPrompt && (
            <>
              <dt>System prompt</dt>
              <dd className="lc-tr-prewrap">{job.config.systemPrompt}</dd>
            </>
          )}
          <dt>Artifacts</dt>
          <dd className="lc-mono">{job.artifactsDir}</dd>
        </dl>
      </details>

      <ConfirmModal
        open={confirmStop}
        title="Stop this job?"
        danger
        confirmLabel="Stop training"
        onCancel={() => setConfirmStop(false)}
        onConfirm={async () => {
          setConfirmStop(false);
          setStopping(true);
          const ok = await useTraining.getState().stopJob(job.id);
          if (!ok) setStopping(false);
        }}
        message={
          <p>
            The training process is stopped and pending Ollama calls are cancelled.
            {job.config.method === 'rl' ? ' Rounds that were already accepted stay available as models.' : ''}
          </p>
        }
      />
      <ConfirmModal
        open={confirmResume && !!resumable}
        title="Continue this training run?"
        confirmLabel="Resume training"
        onCancel={() => setConfirmResume(false)}
        onConfirm={async () => {
          setConfirmResume(false);
          setResuming(true);
          const ok = await useTraining.getState().resumeJob(job.id);
          if (!ok) setResuming(false);
        }}
        message={
          <>
            <p>{resumable ? resumeSummary(resumable) : ''}</p>
            <p>
              Kept: the training data, settings, finished stages and the saved checkpoint. A checkpoint is saved every 50 steps, so up to 49
              steps after it are trained again. The job uses the GPU like a new run and waits if another training job is running.
            </p>
          </>
        }
      />
      <ConfirmModal
        open={confirmDelete}
        title="Delete this job?"
        danger
        confirmLabel="Delete"
        onCancel={() => setConfirmDelete(false)}
        onConfirm={async () => {
          setConfirmDelete(false);
          await useTraining.getState().deleteJob(job.id);
        }}
        message={
          <p>
            The job record, its log, samples and training artifacts are deleted.
            {job.outputModel ? ` The Ollama model ${job.outputModel} is not removed.` : ''}
          </p>
        }
      />
    </div>
  );
}

/** Plain-language line: where a resumed job picks up again. */
function resumeSummary(point: TrainingResumePoint): string {
  if (point.stage === 'sft') return `Training continues from step ${point.step ?? 0}, the last saved checkpoint, instead of starting over.`;
  if (point.stage === 'dpo') {
    return point.step !== null
      ? `The LoRA training is finished and kept; preference training continues from step ${point.step}.`
      : 'The LoRA training is finished and kept; only the preference training runs again.';
  }
  return 'Training is finished and kept; only merging and importing the model into Ollama run again.';
}

function formatAmount(n: number): string {
  return n < 10 ? n.toFixed(1) : String(Math.round(n));
}

/** Switch to Chat with a new conversation whose model is `model` (SPEC-PHASE3.md §5.3 "CHAT WITH IT →"). */
export async function chatWithModel(model: string): Promise<void> {
  const app = useApp.getState();
  try {
    await app.refreshModels();
  } catch {
    // keep going with the list we have
  }
  const models = useApp.getState().models;
  const found = models.find((m) => m.name === model || m.name === `${model}:latest`);
  const s = useApp.getState();
  s.setSection('chat');
  useApp.getState().newSession();
  await useApp.getState().updateSessionSettings({ model: found?.name ?? model });
  if (!found) useApp.getState().addToast('warning', `${model} isn't in Ollama's model list yet — refresh the models if the chat can't find it.`);
}

function Pipeline({ job }: { job: TrainingJob }) {
  const steps = pipelineFor(job.config.method);
  const completed = job.status === 'completed';
  const current = completed ? steps.length - 1 : pipelineIndex(steps, job.phase);
  const halted = job.status === 'failed' || job.status === 'stopped';
  return (
    <ol className="lc-tr-pipeline" aria-label="Pipeline" data-halted={halted || undefined}>
      {steps.map((step, i) => {
        const done = completed || (current >= 0 && i < current);
        const isCurrent = !completed && i === current;
        return (
          <li
            key={step.id}
            className={clsx('lc-tr-pipe', done && 'is-done', isCurrent && 'is-current')}
            aria-current={isCurrent ? 'step' : undefined}
          >
            <span className="lc-tr-pipe-mark" aria-hidden="true">
              {isCurrent && job.status === 'running' ? <MiniRing size={14} spinning /> : done ? '✓' : String(i + 1).padStart(2, '0')}
            </span>
            <span className="lc-tr-pipe-label">{step.label}</span>
          </li>
        );
      })}
    </ol>
  );
}

function RoundsTable({ job, now }: { job: TrainingJob; now: number }) {
  const rounds = useMemo(() => [...job.rounds].sort((a, b) => a.index - b.index), [job.rounds]);
  if (rounds.length === 0) return null;
  return (
    <section className="lc-tr-section">
      <div className="lc-tr-section-head">
        <span className="lc-eyebrow">Rounds</span>
      </div>
      <div className="lc-tr-tablewrap">
        <table className="lc-tr-table lc-tr-rounds">
          <thead>
            <tr>
              <th>Round</th>
              <th className="is-num">Prompts</th>
              <th className="is-num">Samples</th>
              <th className="is-num">Kept</th>
              <th className="is-num">Pairs</th>
              <th className="is-num">Reward</th>
              <th className="is-num">Eval</th>
              <th>Result</th>
              <th>Model</th>
              <th className="is-num">Time</th>
            </tr>
          </thead>
          <tbody>
            {rounds.map((r, i) => (
              <tr key={r.index} title={r.notes || undefined}>
                <td className="lc-mono">R{i + 1}</td>
                <td className="is-num lc-mono">{r.prompts.toLocaleString()}</td>
                <td className="is-num lc-mono">{r.samples.toLocaleString()}</td>
                <td className="is-num lc-mono">{r.keptExamples.toLocaleString()}</td>
                <td className="is-num lc-mono">{r.preferencePairs.toLocaleString()}</td>
                <td className="is-num lc-mono">{formatScore(r.meanReward)}</td>
                <td className="is-num lc-mono">{formatScore(r.evalScore)}</td>
                <td>
                  {r.accepted === true ? (
                    <StatusChip tone="ok">Kept</StatusChip>
                  ) : r.accepted === false ? (
                    <StatusChip tone="error">Rejected</StatusChip>
                  ) : (
                    <StatusChip tone={r.endedAt ? 'muted' : 'running'}>{r.endedAt ? 'Ended' : 'Running'}</StatusChip>
                  )}
                  {r.notes && <div className="lc-tr-cell-sub">{r.notes}</div>}
                </td>
                <td className="lc-mono lc-tr-cell-sub">{r.model ?? '—'}</td>
                <td className="is-num lc-mono">{formatDuration((r.endedAt ?? now) - r.startedAt)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

type SampleSort = 'best' | 'worst' | 'original';
const SAMPLE_PAGE = 12;
const SAMPLE_RELOAD_MS = 10_000;

function SampleBrowser({ job }: { job: TrainingJob }) {
  const rounds = useMemo(() => [...job.rounds].sort((a, b) => a.index - b.index), [job.rounds]);
  const lastIndex = rounds.length > 0 ? rounds[rounds.length - 1].index : null;
  const [picked, setPicked] = useState<number | null>(null);
  const round = picked !== null && rounds.some((r) => r.index === picked) ? picked : lastIndex;
  const roundInfo = rounds.find((r) => r.index === round) ?? null;
  const [samples, setSamples] = useState<TrainingSample[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [sort, setSort] = useState<SampleSort>('best');
  const [limit, setLimit] = useState(SAMPLE_PAGE);
  const [open, setOpen] = useState<Set<number>>(() => new Set());
  const requestRef = useRef(0);
  const lastLoadRef = useRef(0);

  const load = useCallback(
    async (r: number) => {
      const request = ++requestRef.current;
      lastLoadRef.current = Date.now();
      setLoading(true);
      try {
        const result = await trainingApi.getSamples(job.id, r);
        if (request !== requestRef.current) return;
        setSamples(Array.isArray(result) ? result.filter((s) => s.round === r || s.round === undefined) : []);
        setError(null);
      } catch (err) {
        if (request === requestRef.current) setError(errorMessage(err));
      } finally {
        if (request === requestRef.current) setLoading(false);
      }
    },
    [job.id],
  );

  // New round → load now; progress within a round → reload at most every 10 s.
  const roundKey = round;
  const progressKey = `${roundInfo?.samples ?? 0}:${roundInfo?.keptExamples ?? 0}:${roundInfo?.endedAt ?? 0}`;
  const loadedRound = useRef<number | null>(null);
  useEffect(() => {
    if (roundKey === null) return;
    const fresh = loadedRound.current !== roundKey;
    loadedRound.current = roundKey;
    if (fresh) {
      setSamples(null);
      setLimit(SAMPLE_PAGE);
      setOpen(new Set());
    }
    const wait = fresh ? 0 : Math.max(0, SAMPLE_RELOAD_MS - (Date.now() - lastLoadRef.current));
    const timer = window.setTimeout(() => void load(roundKey), wait);
    return () => window.clearTimeout(timer);
  }, [roundKey, progressKey, load]);

  const sorted = useMemo(() => {
    if (!samples) return [];
    const withBest = samples.map((s, i) => ({ s, i, best: s.samples.reduce((m, x) => Math.max(m, x.reward), -Infinity) }));
    if (sort === 'best') withBest.sort((a, b) => b.best - a.best);
    else if (sort === 'worst') withBest.sort((a, b) => a.best - b.best);
    return withBest;
  }, [samples, sort]);

  const toggle = (i: number) =>
    setOpen((prev) => {
      const next = new Set(prev);
      if (next.has(i)) next.delete(i);
      else next.add(i);
      return next;
    });

  return (
    <section className="lc-tr-section" aria-label="Samples">
      <div className="lc-tr-section-head">
        <span className="lc-eyebrow">Samples</span>
        <span className="lc-tr-muted">Prompt → the student's answers with judge rewards; the chosen answer becomes training data.</span>
        <span className="lc-tr-spacer" />
        <select
          className="lc-input lc-select lc-tr-select lc-tr-select-sm"
          value={sort}
          onChange={(e) => setSort(e.target.value as SampleSort)}
          aria-label="Sort samples"
        >
          <option value="best">Best reward first</option>
          <option value="worst">Worst reward first</option>
          <option value="original">Original order</option>
        </select>
      </div>
      <div className="lc-tr-seg" role="radiogroup" aria-label="Round">
        {rounds.map((r, i) => (
          <button
            key={r.index}
            type="button"
            role="radio"
            aria-checked={round === r.index}
            className={clsx('lc-tr-seg-btn', round === r.index && 'is-active')}
            onClick={() => setPicked(r.index)}
          >
            R{i + 1}
            {r.accepted === true ? ' ✓' : r.accepted === false ? ' ×' : ''}
          </button>
        ))}
        {loading && <span className="lc-tr-muted lc-tr-seg-note">Loading…</span>}
      </div>
      {error && (
        <div className="lc-tr-banner is-error" role="alert">
          {error}{' '}
          <button type="button" className="lc-tr-textbtn" onClick={() => round !== null && void load(round)}>
            Retry
          </button>
        </div>
      )}
      {samples === null ? (
        <EmptyNote>{loading ? 'Loading samples…' : 'No samples loaded.'}</EmptyNote>
      ) : sorted.length === 0 ? (
        <EmptyNote>No samples for this round yet — they appear while the student generates answers.</EmptyNote>
      ) : (
        <>
          <ol className="lc-tr-samples">
            {sorted.slice(0, limit).map(({ s, i }) => {
              const expanded = open.has(i);
              const answers = [...s.samples].sort((a, b) => b.reward - a.reward);
              const chosenInSamples = s.chosen !== null && s.samples.some((x) => x.text === s.chosen);
              return (
                <li key={i} className="lc-tr-sample" data-open={expanded || undefined}>
                  <button type="button" className="lc-tr-sample-prompt" onClick={() => toggle(i)} aria-expanded={expanded}>
                    <span className="lc-hud-label">Prompt</span>
                    <span className={clsx('lc-tr-sample-text', !expanded && 'is-clamped')}>{s.prompt}</span>
                    <span className="lc-tr-sample-toggle" aria-hidden="true">
                      {expanded ? '−' : '+'}
                    </span>
                  </button>
                  <ol className="lc-tr-sample-list">
                    {answers.map((a, k) => {
                      const chosen = s.chosen !== null && a.text === s.chosen;
                      return (
                        <li key={k} className={clsx('lc-tr-sample-row', chosen && 'is-chosen')}>
                          <div className="lc-tr-sample-meta">
                            <span className="lc-tr-reward" aria-hidden="true">
                              <span className="lc-tr-reward-fill" style={{ width: `${Math.min(100, Math.max(0, a.reward))}%` }} />
                            </span>
                            <span className="lc-mono lc-tr-reward-value">{formatScore(a.reward, 0)}</span>
                            {chosen && (
                              <span className="lc-hud-label" data-active="">
                                Chosen
                              </span>
                            )}
                          </div>
                          <div className={clsx('lc-tr-sample-text', !expanded && 'is-clamped')}>{a.text}</div>
                        </li>
                      );
                    })}
                  </ol>
                  {s.chosen !== null && !chosenInSamples && (
                    <div className="lc-tr-sample-row is-chosen is-teacher">
                      <div className="lc-tr-sample-meta">
                        <span className="lc-hud-label" data-active="">
                          Teacher answer used
                        </span>
                        <span className="lc-tr-muted">No sample scored ≥ 70</span>
                      </div>
                      <div className={clsx('lc-tr-sample-text', !expanded && 'is-clamped')}>{s.chosen}</div>
                    </div>
                  )}
                </li>
              );
            })}
          </ol>
          {sorted.length > limit && (
            <button type="button" className="lc-btn lc-tr-more" onClick={() => setLimit((l) => l + SAMPLE_PAGE)}>
              Show more ({sorted.length - limit} left)
            </button>
          )}
        </>
      )}
    </section>
  );
}
