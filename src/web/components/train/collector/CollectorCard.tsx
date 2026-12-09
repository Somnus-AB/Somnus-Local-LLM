import { Fragment, useEffect, useId, useMemo, useState, type KeyboardEvent } from 'react';
import { clsx } from 'clsx';
import { Copy, ExternalLink, FileText, Square, Trash2 } from 'lucide-react';
import type { DataCollector, UpdateCollectorRequest } from '../../../../shared/collector';
import type { DatasetInfo } from '../../../../shared/training';
import { errorMessage, formatDuration, formatRelativeTime, shortModelName } from '../../../lib/format';
import { useApp } from '../../../state/store';
import { useTraining, type CollectorAction } from '../../../state/trainingStore';
import { MiniRing } from '../brandParts';
import { ConfirmModal, EmptyNote, Field, LogConsole, NumberField, OllamaModelSelect, ProgressBar, Stat, StatusChip, useNow } from '../TrainUi';
import {
  COLLECTOR_STATUS_LABELS,
  RUN_TRIGGER_LABELS,
  collectorActions,
  collectorStatusDetail,
  collectorStatusLabel,
  collectorTone,
  currentRun,
  formatUntil,
  isCollectorActive,
  lastFinishedRun,
  runDurationMs,
  runStatusLabel,
  runTone,
  runsNewestFirst,
  scheduleChoices,
  scheduleLabel,
} from './collectorLogic';
import { CollectorTranscriptModal } from './CollectorTranscriptModal';
import { ApprovedPlan, PlanReview } from './PlanReview';

export interface CollectorCardProps {
  collector: DataCollector;
  dataset: DatasetInfo;
}

/**
 * Dataset detail collector card (SPEC-PHASE3.md §10.2): status with MiniRing, plan review, build/run progress with the
 * build transcript, stats, schedule + next run, RUN NOW / STOP, revise input, folder path, settings and the runs table.
 */
export function CollectorCard({ collector, dataset }: CollectorCardProps) {
  const busy = useTraining((s) => s.collectorBusy[collector.id] ?? null);
  const active = isCollectorActive(collector.status);
  const now = useNow(active ? 1000 : 30_000);
  const actions = collectorActions(collector);
  const [transcriptOpen, setTranscriptOpen] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const run = currentRun(collector);
  const last = lastFinishedRun(collector);
  const reviewing = collector.status === 'planning' || collector.status === 'awaiting_approval';

  return (
    <section className="lc-tr-collector" data-status={collector.status} aria-label="Data collector">
      <header className="lc-tr-collector-head">
        <span className="lc-tr-collector-ring" data-active={active || undefined}>
          <MiniRing size={22} spinning={active} />
        </span>
        <div className="lc-tr-collector-title">
          <div className="lc-tr-collector-eyebrow">
            <span className="lc-eyebrow">Data collector</span>
            <StatusChip tone={collectorTone(collector)}>{collectorStatusLabel(collector)}</StatusChip>
          </div>
          <p className="lc-tr-collector-detail">{collectorStatusDetail(collector)}</p>
        </div>
        <div className="lc-tr-collector-actions">
          {collector.sessionId && (
            <button type="button" className="lc-btn" onClick={() => setTranscriptOpen(true)}>
              <FileText size={14} aria-hidden="true" />
              {collector.status === 'building' ? 'Open build transcript' : 'Build transcript'}
            </button>
          )}
          {actions.canStop ? (
            <button
              type="button"
              className="lc-btn lc-btn-danger"
              onClick={() => void useTraining.getState().stopCollector(collector.id)}
              disabled={busy === 'stop'}
            >
              <Square size={11} aria-hidden="true" />
              {busy === 'stop' ? 'Stopping…' : 'Stop'}
            </button>
          ) : (
            <button
              type="button"
              className="lc-btn lc-btn-primary lc-tr-arrowbtn"
              onClick={() => void useTraining.getState().runCollector(collector.id)}
              disabled={!actions.canRun || !!busy}
              title={actions.runHint ?? 'Fetch new data now'}
            >
              {busy === 'run' ? 'Starting…' : 'Run now →'}
            </button>
          )}
          <button
            type="button"
            className="lc-icon-btn"
            onClick={() => setConfirmDelete(true)}
            disabled={busy === 'delete'}
            aria-label="Delete collector"
            title="Delete the collector (the dataset and its examples stay)"
          >
            <Trash2 size={14} aria-hidden="true" />
          </button>
        </div>
      </header>

      <blockquote className="lc-tr-collector-desc">{collector.description}</blockquote>

      {collector.error && !active && (
        <div className="lc-tr-banner is-error" role="alert">
          {collector.error}
        </div>
      )}

      {active && (
        <div className="lc-tr-build" role="status">
          <div className="lc-tr-build-row">
            <span className="lc-eyebrow">{COLLECTOR_STATUS_LABELS[collector.status]}</span>
            <span className="lc-tr-spacer" />
            {run && (
              <span className="lc-mono lc-tr-muted">
                {run.newItems.toLocaleString()} new · {run.duplicates.toLocaleString()} duplicate{run.duplicates === 1 ? '' : 's'}
                {run.newExamples > 0 ? ` · ${run.newExamples.toLocaleString()} examples` : ''} · {formatDuration(runDurationMs(run, now))}
              </span>
            )}
          </div>
          <ProgressBar value={null} label={`${COLLECTOR_STATUS_LABELS[collector.status]} in progress`} />
          {collector.status === 'building' && collector.sessionId && (
            <button type="button" className="lc-tr-textbtn lc-tr-collector-watch" onClick={() => setTranscriptOpen(true)}>
              Watch the builder →
            </button>
          )}
          {run && run.logTail && <LogConsole text={run.logTail} label="Collector output" live height={170} />}
        </div>
      )}

      {collector.status === 'awaiting_approval' &&
        (collector.plan && collector.plan.sources.length > 0 ? (
          <PlanReview collector={collector} />
        ) : (
          <EmptyNote>The planner found no usable sources. Delete this collector and describe the data differently.</EmptyNote>
        ))}

      {!reviewing && (
        <>
          <div className="lc-tr-stats lc-tr-collector-stats">
            <Stat label="Raw items" value={collector.totalItems.toLocaleString()} />
            <Stat
              label="Examples"
              value={collector.totalExamples.toLocaleString()}
              title={`${dataset.examples.toLocaleString()} examples in ${dataset.name} overall`}
            />
            <Stat label="Runs" value={collector.runs.length} />
            <Stat
              label="Last run"
              value={last ? formatRelativeTime(last.endedAt ?? last.startedAt, now) : '—'}
              title={last ? new Date(last.endedAt ?? last.startedAt).toLocaleString() : undefined}
            />
            <Stat label="Next run" value={nextRunValue(collector, now)} />
          </div>
          <div className="lc-tr-collector-grid">
            <ScheduleControl collector={collector} busy={busy} now={now} />
            <FolderBlock collector={collector} />
          </div>
          <ReviseBox collector={collector} busy={busy} />
          <CollectorSettings collector={collector} dataset={dataset} busy={busy} />
          <RunsTable collector={collector} now={now} />
          {collector.plan && <ApprovedPlan plan={collector.plan} />}
        </>
      )}

      <CollectorTranscriptModal
        open={transcriptOpen}
        sessionId={collector.sessionId}
        onClose={() => setTranscriptOpen(false)}
        title={`Build transcript · ${dataset.name}`}
      />
      <ConfirmModal
        open={confirmDelete}
        title="Delete data collector?"
        danger
        confirmLabel="Delete collector"
        onCancel={() => setConfirmDelete(false)}
        onConfirm={async () => {
          setConfirmDelete(false);
          await useTraining.getState().deleteCollector(collector.id);
        }}
        message={
          <>
            <p>
              The collector stops{collector.schedule.everyHours !== null ? ' and no longer looks for new data on its schedule' : ''}.
            </p>
            <p>
              <strong>{dataset.name}</strong> keeps its {dataset.examples.toLocaleString()} examples.
            </p>
          </>
        }
      />
    </section>
  );
}

function nextRunValue(c: DataCollector, now: number): string {
  if (c.schedule.everyHours === null) return 'Off';
  if (isCollectorActive(c.status)) return 'After this step';
  if (!c.entrypoint) return 'After the build';
  if (c.schedule.nextRunAt === null) return 'Not scheduled';
  const until = formatUntil(c.schedule.nextRunAt, now, true);
  return until === 'now' ? 'Due now' : `In ${until}`;
}

// ───────────────────────────── schedule ─────────────────────────────

function ScheduleControl({ collector, busy, now }: { collector: DataCollector; busy: CollectorAction | null; now: number }) {
  const labelId = useId();
  const current = collector.schedule.everyHours;
  const choose = (value: number | null) => {
    if (value !== current) void useTraining.getState().updateCollector(collector.id, { everyHours: value });
  };

  let note: string;
  if (current === null) note = 'Off — the collector runs only when you press Run now.';
  else if (!collector.entrypoint) note = `${scheduleLabel(current)}, starting once the collector is built.`;
  else if (collector.schedule.nextRunAt !== null) {
    const until = formatUntil(collector.schedule.nextRunAt, now, true);
    note = `${scheduleLabel(current)} · next run ${until === 'now' ? 'is due now' : `in ${until}`} (${new Date(collector.schedule.nextRunAt).toLocaleString()}).`;
  } else note = `${scheduleLabel(current)}.`;

  return (
    <div className="lc-tr-collector-block">
      <span className="lc-eyebrow" id={labelId}>
        Find new data every
      </span>
      <div className="lc-tr-seg" role="radiogroup" aria-labelledby={labelId}>
        {scheduleChoices(current).map((c) => (
          <button
            key={c.label}
            type="button"
            role="radio"
            aria-checked={c.value === current}
            className={clsx('lc-tr-seg-btn', c.value === current && 'is-active')}
            onClick={() => choose(c.value)}
            disabled={busy === 'update'}
          >
            {c.label}
          </button>
        ))}
      </div>
      <p className="lc-tr-note">{note}</p>
      {current !== null && (
        <p className="lc-tr-note">Each run keeps only items it hasn't seen before. A run missed while the app was closed happens shortly after it starts.</p>
      )}
    </div>
  );
}

// ───────────────────────────── folder ─────────────────────────────

function FolderBlock({ collector }: { collector: DataCollector }) {
  const [copied, setCopied] = useState(false);
  const desktop = typeof window !== 'undefined' ? window.localClaudeDesktop : undefined;
  const canOpen = typeof desktop?.openPath === 'function';

  useEffect(() => {
    if (!copied) return;
    const timer = window.setTimeout(() => setCopied(false), 1500);
    return () => window.clearTimeout(timer);
  }, [copied]);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(collector.folder);
      setCopied(true);
    } catch {
      useApp.getState().addToast('warning', "Couldn't copy to the clipboard.");
    }
  };

  const open = async () => {
    try {
      await desktop?.openPath?.(collector.folder);
    } catch (err) {
      useApp.getState().addToast('error', `Couldn't open the folder: ${errorMessage(err)}`);
    }
  };

  return (
    <div className="lc-tr-collector-block">
      <span className="lc-eyebrow">Collector folder</span>
      <div className="lc-tr-pathrow">
        <code className="lc-tr-path" title={collector.folder}>
          {collector.folder || '—'}
        </code>
        <button type="button" className="lc-tr-textbtn" onClick={() => void copy()} disabled={!collector.folder}>
          <Copy size={11} aria-hidden="true" />
          {copied ? 'Copied' : 'Copy'}
        </button>
        {canOpen && (
          <button type="button" className="lc-tr-textbtn" onClick={() => void open()} disabled={!collector.folder}>
            <ExternalLink size={11} aria-hidden="true" />
            Open
          </button>
        )}
      </div>
      <p className="lc-tr-note">
        {collector.entrypoint
          ? `${collector.entrypoint} · ${collector.runtime === 'python' ? 'Python' : 'Node.js'} · raw items in raw/items.jsonl`
          : 'The program appears here once it is built.'}
        {!canOpen && ' Copy the path to open it in Explorer.'}
      </p>
    </div>
  );
}

// ───────────────────────────── revise ─────────────────────────────

function ReviseBox({ collector, busy }: { collector: DataCollector; busy: CollectorAction | null }) {
  const id = useId();
  const actions = collectorActions(collector);
  const [text, setText] = useState('');

  const send = async () => {
    const instruction = text.trim();
    if (!instruction || !actions.canRevise || busy) return;
    if (await useTraining.getState().reviseCollector(collector.id, instruction)) {
      setText('');
      useApp.getState().addToast('success', 'Sent — the builder updates the collector and test-runs it.');
    }
  };

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      void send();
    }
  };

  return (
    <form
      className="lc-tr-revise"
      onSubmit={(e) => {
        e.preventDefault();
        void send();
      }}
    >
      <label className="lc-eyebrow" htmlFor={id}>
        Change the collector
      </label>
      <div className={clsx('lc-tr-revise-box', !actions.canRevise && 'is-disabled')}>
        <textarea
          id={id}
          className="lc-tr-revise-input"
          rows={1}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={onKeyDown}
          placeholder="Tell the collector what to change… e.g. also collect the comments, skip posts older than 2024"
          disabled={!actions.canRevise}
          maxLength={4000}
        />
        <button type="submit" className="lc-btn lc-tr-arrowbtn" disabled={!text.trim() || !actions.canRevise || !!busy}>
          {busy === 'revise' ? 'Sending…' : 'Send →'}
        </button>
      </div>
      <p className="lc-tr-note">
        {actions.reviseHint ?? 'The builder session gets your instruction, updates the program and test-runs it before the next run.'}
      </p>
    </form>
  );
}

// ───────────────────────────── settings ─────────────────────────────

interface SettingsForm {
  maxItemsPerRun: number;
  pairsPerItem: number;
  builderModel: string;
  teacherModel: string;
}

function seedSettings(c: DataCollector): SettingsForm {
  return { maxItemsPerRun: c.maxItemsPerRun, pairsPerItem: c.pairsPerItem, builderModel: c.builderModel, teacherModel: c.teacherModel };
}

function CollectorSettings({ collector, dataset, busy }: { collector: DataCollector; dataset: DatasetInfo; busy: CollectorAction | null }) {
  const models = useApp((s) => s.models);
  const toolModels = useMemo(() => models.filter((m) => m.capabilities.tools), [models]);
  const ids = { builder: useId(), teacher: useId() };
  const [open, setOpen] = useState(false);
  const [form, setForm] = useState<SettingsForm>(() => seedSettings(collector));

  const patch: UpdateCollectorRequest = {};
  if (form.maxItemsPerRun !== collector.maxItemsPerRun) patch.maxItemsPerRun = form.maxItemsPerRun;
  if (form.pairsPerItem !== collector.pairsPerItem) patch.pairsPerItem = form.pairsPerItem;
  if (form.builderModel && form.builderModel !== collector.builderModel) patch.builderModel = form.builderModel;
  if (form.teacherModel && form.teacherModel !== collector.teacherModel) patch.teacherModel = form.teacherModel;
  const dirty = Object.keys(patch).length > 0;

  const save = async () => {
    if (!dirty || busy) return;
    if (await useTraining.getState().updateCollector(collector.id, patch)) {
      useApp.getState().addToast('success', 'Collector settings saved.');
    }
  };

  return (
    <details
      className="lc-tr-collector-settings"
      open={open}
      onToggle={(e) => {
        const isOpen = e.currentTarget.open;
        setOpen(isOpen);
        if (isOpen) setForm(seedSettings(collector));
      }}
    >
      <summary>
        <span className="lc-eyebrow">Settings</span>
        <span className="lc-tr-muted lc-mono lc-tr-collector-settings-sum">
          {collector.maxItemsPerRun.toLocaleString()} items/run · {collector.pairsPerItem}{' '}
          {dataset.kind === 'preference' ? 'pairs' : 'examples'}/item · builder {shortModelName(collector.builderModel) || 'auto'} ·
          teacher {shortModelName(collector.teacherModel) || 'auto'}
        </span>
      </summary>
      {open && (
        <form
          className="lc-tr-collector-settings-body"
          onSubmit={(e) => {
            e.preventDefault();
            void save();
          }}
        >
          <div className="lc-tr-formgrid">
            <NumberField
              label="Max items per run"
              value={form.maxItemsPerRun}
              onChange={(v) => setForm((f) => ({ ...f, maxItemsPerRun: v }))}
              min={1}
              max={100000}
              integer
              help="New raw items fetched per run; anything beyond waits for the next run."
            />
            <NumberField
              label={dataset.kind === 'preference' ? 'Pairs per item' : 'Examples per item'}
              value={form.pairsPerItem}
              onChange={(v) => setForm((f) => ({ ...f, pairsPerItem: v }))}
              min={1}
              max={10}
              integer
              help="Training examples the teacher writes from each new raw item."
            />
            <Field label="Builder model" htmlFor={ids.builder} help="Used when the collector is revised.">
              <OllamaModelSelect id={ids.builder} value={form.builderModel} onChange={(v) => setForm((f) => ({ ...f, builderModel: v }))} models={toolModels} />
            </Field>
            <Field label="Teacher model" htmlFor={ids.teacher} help="Converts new raw items into examples on every run.">
              <OllamaModelSelect id={ids.teacher} value={form.teacherModel} onChange={(v) => setForm((f) => ({ ...f, teacherModel: v }))} models={models} />
            </Field>
          </div>
          <div className="lc-tr-collector-settings-foot">
            <span className="lc-tr-spacer" />
            <button type="button" className="lc-btn lc-btn-ghost" onClick={() => setForm(seedSettings(collector))} disabled={!dirty}>
              Reset
            </button>
            <button type="submit" className="lc-btn lc-btn-primary lc-tr-arrowbtn" disabled={!dirty || !!busy}>
              {busy === 'update' ? 'Saving…' : 'Save →'}
            </button>
          </div>
        </form>
      )}
    </details>
  );
}

// ───────────────────────────── runs ─────────────────────────────

function RunsTable({ collector, now }: { collector: DataCollector; now: number }) {
  const runs = useMemo(() => runsNewestFirst(collector.runs), [collector.runs]);
  const [openId, setOpenId] = useState<string | null>(null);

  return (
    <section className="lc-tr-section" aria-label="Collector runs">
      <div className="lc-tr-section-head">
        <span className="lc-eyebrow">Runs</span>
        <span className="lc-tr-muted lc-mono">{runs.length}</span>
      </div>
      {runs.length === 0 ? (
        <EmptyNote>No runs yet — the first one is the test run after the build.</EmptyNote>
      ) : (
        <div className="lc-tr-tablewrap">
          <table className="lc-tr-table lc-tr-runs">
            <thead>
              <tr>
                <th>Trigger</th>
                <th>Started</th>
                <th className="is-num">Duration</th>
                <th>Status</th>
                <th className="is-num">New items</th>
                <th className="is-num">New examples</th>
                <th className="is-num">Duplicates</th>
                <th className="is-num">Errors</th>
              </tr>
            </thead>
            <tbody>
              {runs.map((r) => {
                const expandable = !!r.logTail || r.errors.length > 0;
                const open = expandable && openId === r.id;
                return (
                  <Fragment key={r.id}>
                    <tr
                      className={clsx(expandable && 'lc-tr-row-click', open && 'is-open')}
                      onClick={expandable ? () => setOpenId(open ? null : r.id) : undefined}
                      aria-expanded={expandable ? open : undefined}
                      title={expandable ? 'Show output' : undefined}
                    >
                      <td>
                        <span className="lc-hud-label">{RUN_TRIGGER_LABELS[r.trigger]}</span>
                      </td>
                      <td className="lc-tr-cell-sub" title={new Date(r.startedAt).toLocaleString()}>
                        {formatRelativeTime(r.startedAt, now)}
                      </td>
                      <td className="is-num lc-mono">{formatDuration(runDurationMs(r, now))}</td>
                      <td>
                        <StatusChip tone={runTone(r.status)}>{runStatusLabel(r.status)}</StatusChip>
                      </td>
                      <td className="is-num lc-mono">{r.newItems.toLocaleString()}</td>
                      <td className="is-num lc-mono">{r.newExamples.toLocaleString()}</td>
                      <td className="is-num lc-mono">{r.duplicates.toLocaleString()}</td>
                      <td className={clsx('is-num lc-mono', r.errors.length > 0 && 'is-error')}>{r.errors.length}</td>
                    </tr>
                    {open && (
                      <tr className="lc-tr-run-full">
                        <td colSpan={8}>
                          {r.errors.length > 0 && (
                            <ul className="lc-tr-errors">
                              {r.errors.slice(0, 20).map((e, i) => (
                                <li key={i}>{e}</li>
                              ))}
                              {r.errors.length > 20 && <li>… {r.errors.length - 20} more</li>}
                            </ul>
                          )}
                          {r.logTail && <LogConsole text={r.logTail} label="Output" height={200} live={r.endedAt === null} />}
                        </td>
                      </tr>
                    )}
                  </Fragment>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
