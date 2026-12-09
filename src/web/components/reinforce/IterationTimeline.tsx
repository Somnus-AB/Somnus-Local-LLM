import { memo, useState, type ReactNode } from 'react';
import { clsx } from 'clsx';
import { Check, ChevronDown, CircleDot, ScrollText, TriangleAlert, Undo2, X } from 'lucide-react';
import type {
  ReinforceCheckResult,
  ReinforceConfig,
  ReinforceIteration,
  ReinforceRun,
} from '../../../shared/protocol';
import { formatDuration } from '../../lib/format';
import { Markdown } from '../messages';
import { AuditMark, AuditSection } from './AuditParts';
import { MiniRing } from './brandParts';
import type { LightboxImage } from './ScreenshotLightbox';
import {
  canRestoreIteration,
  checkKindLabel,
  checkKindOf,
  completedIterationCount,
  formatDelta,
  formatScore,
  iterationDurationMs,
  phaseLabel,
  shortCommit,
} from './reinforceLogic';

export interface IterationTimelineProps {
  run: ReinforceRun;
  expanded: ReadonlySet<number>;
  now: number;
  /** Session currently shown in the Live panel (highlights its iteration) */
  viewingSessionId: string | null;
  onToggle: (index: number) => void;
  onOpenTranscript: (it: ReinforceIteration) => void;
  onRestore: (it: ReinforceIteration) => void;
  onOpenImages: (images: LightboxImage[], index: number) => void;
}

export function iterationDomId(index: number): string {
  return `lc-rf-iteration-${index}`;
}

export function IterationTimeline({
  run,
  expanded,
  now,
  viewingSessionId,
  onToggle,
  onOpenTranscript,
  onRestore,
  onOpenImages,
}: IterationTimelineProps) {
  const items = [...run.iterations].sort((a, b) => b.index - a.index);
  return (
    <section className="lc-rf-card" aria-label="Iterations">
      <header className="lc-rf-card-head">
        <span className="lc-rf-eyebrow">Iterations</span>
        <span className="lc-rf-card-meta">
          {completedIterationCount(run)} of {run.config.maxIterations} done
        </span>
      </header>
      {items.length === 0 ? (
        <p className="lc-rf-empty-line">
          {run.status === 'draft'
            ? 'Start the run to evaluate the baseline and begin iterating.'
            : 'The baseline evaluation of the untouched folder runs first.'}
        </p>
      ) : (
        <ol className="lc-rf-timeline">
          {items.map((it) => (
            <IterationRow
              key={it.index}
              run={run}
              it={it}
              expanded={expanded.has(it.index)}
              now={it.endedAt === null && run.status === 'running' ? now : 0}
              viewing={!!it.sessionId && it.sessionId === viewingSessionId}
              onToggle={onToggle}
              onOpenTranscript={onOpenTranscript}
              onRestore={onRestore}
              onOpenImages={onOpenImages}
            />
          ))}
        </ol>
      )}
    </section>
  );
}

export type IterationRowState = 'running' | 'kept' | 'reverted' | 'error' | 'interrupted' | 'scored';
type RowState = IterationRowState;

/** Outcome of an iteration for chips and row styling. */
export function iterationRowState(run: ReinforceRun, it: ReinforceIteration): IterationRowState {
  return rowState(run, it);
}

function rowState(run: ReinforceRun, it: ReinforceIteration): RowState {
  if (it.endedAt === null) return run.status === 'running' ? 'running' : 'interrupted';
  if (it.error) return 'error';
  if (it.kept === true) return 'kept';
  if (it.kept === false) return 'reverted';
  return 'scored';
}

function firstLine(text: string): string {
  return text.trim().split(/\r?\n/)[0]?.trim() ?? '';
}

interface IterationRowProps {
  run: ReinforceRun;
  it: ReinforceIteration;
  expanded: boolean;
  /** Only meaningful (non-zero) for the in-progress iteration, so finished rows don't re-render every second */
  now: number;
  viewing: boolean;
  onToggle: (index: number) => void;
  onOpenTranscript: (it: ReinforceIteration) => void;
  onRestore: (it: ReinforceIteration) => void;
  onOpenImages: (images: LightboxImage[], index: number) => void;
}

const IterationRow = memo(function IterationRow({
  run,
  it,
  expanded,
  now,
  viewing,
  onToggle,
  onOpenTranscript,
  onRestore,
  onOpenImages,
}: IterationRowProps) {
  const state = rowState(run, it);
  const bodyId = `${iterationDomId(it.index)}-body`;
  const plan =
    it.index === 0
      ? 'Baseline: the untouched folder, scored before any change'
      : firstLine(it.plan) || (state === 'running' ? `${phaseLabel(it.phase)}…` : 'No plan recorded');
  const duration =
    it.endedAt !== null ? formatDuration(iterationDurationMs(it, it.endedAt)) : state === 'running' ? formatDuration(iterationDurationMs(it, now)) : '—';
  const delta = it.delta ?? 0;

  return (
    <li
      id={iterationDomId(it.index)}
      className={clsx('lc-rf-it', `is-${state}`, expanded && 'is-expanded', viewing && 'is-viewing')}
    >
      <button
        type="button"
        className="lc-rf-it-head"
        aria-expanded={expanded}
        aria-controls={bodyId}
        onClick={() => onToggle(it.index)}
      >
        <span className="lc-rf-it-index">{it.index === 0 ? 'BASE' : `#${String(it.index).padStart(2, '0')}`}</span>
        <span className="lc-rf-it-planwrap">
          <span className="lc-rf-it-plan" title={it.plan || undefined}>
            {plan}
          </span>
          <AuditMark audit={it.audit} />
        </span>
        <span className="lc-rf-it-score">{formatScore(it.score?.total ?? null)}</span>
        <span className={clsx('lc-rf-it-delta', delta > 0 && 'is-up', delta < 0 && 'is-down')}>
          {formatDelta(it.delta)}
        </span>
        <span className={clsx('lc-rf-it-state', `is-${state}`)}>
          {state === 'running' ? (
            <>
              <MiniRing size={12} spinning />
              {phaseLabel(it.phase)}
            </>
          ) : state === 'kept' ? (
            'Kept'
          ) : state === 'reverted' ? (
            'Reverted'
          ) : state === 'error' ? (
            'Error'
          ) : state === 'interrupted' ? (
            'Interrupted'
          ) : it.index === 0 ? (
            'Baseline'
          ) : (
            'Scored'
          )}
        </span>
        <span className="lc-rf-it-time">{duration}</span>
        <span className="lc-rf-it-commit" title={it.commit ?? undefined}>
          {shortCommit(it.commit)}
        </span>
        <ChevronDown size={14} className="lc-rf-it-caret" aria-hidden="true" />
      </button>
      {expanded && (
        <IterationDetails
          id={bodyId}
          run={run}
          it={it}
          onOpenTranscript={onOpenTranscript}
          onRestore={onRestore}
          onOpenImages={onOpenImages}
        />
      )}
    </li>
  );
});

function DetailBlock({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="lc-rf-block">
      <div className="lc-rf-block-label">{label}</div>
      <div className="lc-rf-block-body">{children}</div>
    </div>
  );
}

/** Expanded body of an iteration: plan, check results, judge, screenshots, learnings, report, transcript & restore. */
export function IterationDetails({
  id,
  run,
  it,
  onOpenTranscript,
  onRestore,
  onOpenImages,
}: {
  id: string;
  run: ReinforceRun;
  it: ReinforceIteration;
  onOpenTranscript: (it: ReinforceIteration) => void;
  onRestore: (it: ReinforceIteration) => void;
  onOpenImages: (images: LightboxImage[], index: number) => void;
}) {
  const name = it.index === 0 ? 'Baseline' : `Iteration #${it.index}`;
  const images: LightboxImage[] = it.screenshots.map((image, i) => ({
    image,
    caption: `${name} · ${image.origin ?? `Screenshot ${i + 1}`}`,
  }));
  const restorable = canRestoreIteration(run, it);
  const score = it.score;
  const hasJudge = !!score && (score.judgeSummary.trim() !== '' || score.issues.length > 0);
  const empty =
    !it.error && !it.plan.trim() && !score && !it.audit && images.length === 0 && it.learnings.length === 0 && !it.builderReport.trim();

  return (
    <div id={id} className="lc-rf-it-body">
      {it.error && (
        <div className="lc-rf-callout is-error" role="alert">
          <TriangleAlert size={14} aria-hidden="true" />
          <span>{it.error}</span>
        </div>
      )}
      {empty && <p className="lc-rf-muted">Nothing recorded for this iteration yet.</p>}
      {it.plan.trim() && (
        <DetailBlock label="Plan">
          <p className="lc-rf-prose">{it.plan}</p>
        </DetailBlock>
      )}
      {score && (
        <DetailBlock label={`Checks · total ${formatScore(score.total)}`}>
          <CheckResults config={run.config} results={score.results} />
        </DetailBlock>
      )}
      {score && hasJudge && (
        <DetailBlock label="Judge">
          {score.judgeSummary.trim() && <p className="lc-rf-prose">{score.judgeSummary}</p>}
          {score.issues.length > 0 && (
            <ul className="lc-rf-bullets is-issues">
              {score.issues.map((issue, i) => (
                <li key={`${i}:${issue}`}>{issue}</li>
              ))}
            </ul>
          )}
        </DetailBlock>
      )}
      {it.audit && <AuditSection audit={it.audit} total={score?.total ?? null} />}
      {images.length > 0 && (
        <DetailBlock label={`Screenshots · ${images.length}`}>
          <div className="lc-rf-shots">
            {images.map((img, i) => (
              <button
                key={img.image.id}
                type="button"
                className="lc-rf-shot"
                onClick={() => onOpenImages(images, i)}
                title={img.caption}
              >
                <img src={img.image.url} alt={img.caption} loading="lazy" draggable={false} />
                {img.image.origin && <span className="lc-rf-shot-caption">{img.image.origin}</span>}
              </button>
            ))}
          </div>
        </DetailBlock>
      )}
      {it.learnings.length > 0 && (
        <DetailBlock label="Learnings">
          <ul className="lc-rf-bullets">
            {it.learnings.map((l, i) => (
              <li key={`${i}:${l}`}>{l}</li>
            ))}
          </ul>
        </DetailBlock>
      )}
      {it.builderReport.trim() && (
        <DetailBlock label="Builder report">
          <div className="lc-rf-report">
            <Markdown content={it.builderReport} />
          </div>
        </DetailBlock>
      )}
      {(it.sessionId || it.commit) && (
        <div className="lc-rf-it-actions">
          {it.sessionId && (
            <button type="button" className="lc-rf-btn lc-rf-btn-sm" onClick={() => onOpenTranscript(it)}>
              <ScrollText size={13} aria-hidden="true" />
              Open transcript
              <span className="lc-rf-arrow" aria-hidden="true" />
            </button>
          )}
          {it.commit && (
            <button
              type="button"
              className="lc-rf-btn lc-rf-btn-sm"
              disabled={!restorable}
              onClick={() => onRestore(it)}
              title={
                restorable
                  ? `Reset the run branch to commit ${shortCommit(it.commit)}`
                  : 'Pause or stop the run before restoring a version'
              }
            >
              <Undo2 size={13} aria-hidden="true" />
              Restore this version
            </button>
          )}
          {it.commit && <span className="lc-rf-mono-faint">commit {shortCommit(it.commit)}</span>}
        </div>
      )}
    </div>
  );
}

function CheckResults({ config, results }: { config: ReinforceConfig; results: ReinforceCheckResult[] }) {
  if (results.length === 0) return <p className="lc-rf-muted">No check results were recorded.</p>;
  return (
    <ul className="lc-rf-results">
      {results.map((r) => (
        <CheckResultRow key={r.checkId} result={r} kind={checkKindOf(config, r.checkId)} />
      ))}
    </ul>
  );
}

function CheckResultRow({ result, kind }: { result: ReinforceCheckResult; kind: ReturnType<typeof checkKindOf> }) {
  const [open, setOpen] = useState(false);
  const state = result.passed === true ? 'pass' : result.passed === false ? 'fail' : 'scored';
  const hasDetail = result.detail.trim() !== '';
  const pct = Math.max(0, Math.min(100, Number.isFinite(result.score) ? result.score : 0));
  return (
    <li className={clsx('lc-rf-result', `is-${state}`, open && 'is-open')}>
      <button
        type="button"
        className="lc-rf-result-head"
        onClick={() => hasDetail && setOpen((v) => !v)}
        aria-expanded={hasDetail ? open : undefined}
        data-static={!hasDetail || undefined}
      >
        <span className="lc-rf-result-glyph" aria-label={state === 'pass' ? 'Passed' : state === 'fail' ? 'Failed' : 'Scored'}>
          {state === 'pass' ? <Check size={12} strokeWidth={2.6} /> : state === 'fail' ? <X size={12} strokeWidth={2.6} /> : <CircleDot size={12} />}
        </span>
        <span className="lc-rf-result-label">{result.label}</span>
        {kind && <span className="lc-rf-result-kind">{checkKindLabel(kind)}</span>}
        <span className="lc-rf-result-bar" aria-hidden="true">
          <span style={{ width: `${pct}%` }} />
        </span>
        <span className="lc-rf-result-score">{formatScore(result.score)}</span>
        {hasDetail && <ChevronDown size={12} className="lc-rf-result-caret" aria-hidden="true" />}
      </button>
      {open && hasDetail && <pre className="lc-rf-result-detail">{result.detail}</pre>}
    </li>
  );
}
