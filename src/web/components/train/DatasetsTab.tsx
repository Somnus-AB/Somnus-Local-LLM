import { Fragment, useCallback, useEffect, useId, useRef, useState } from 'react';
import { clsx } from 'clsx';
import { Trash2 } from 'lucide-react';
import type { DataCollector } from '../../../shared/collector';
import type { DatasetExamplesPage, DatasetInfo, DatasetKind } from '../../../shared/training';
import { trainingApi } from '../../api/trainingApi';
import { errorMessage, formatRelativeTime, formatTokens } from '../../lib/format';
import { selectCollectorForDataset, selectDataset, useTraining } from '../../state/trainingStore';
import { CollectorCard, CollectorComposer, CollectorStatusChip } from './collector';
import { collectorOfDataset, exampleSourceOptions } from './collector/collectorLogic';
import { SourcePicker } from './DatasetSources';
import { ConfirmModal, EmptyNote, Field, ProgressBar, Stat, StatusChip, useNow } from './TrainUi';
import { SOURCE_KINDS, describeSource, examplePreview, formatPercent, normalizeProgress, type SourceKind } from './trainLogic';

/**
 * DATASETS (SPEC-PHASE3.md §5.3 / §10.2): "describe the data you want" composer, other ways to add data, the datasets
 * list with collector status chips, and the dataset detail (collector card, sources, build progress, examples).
 */
export default function DatasetsTab() {
  const datasetId = useTraining((s) => s.datasetId);
  const dataset = useTraining((s) => selectDataset(s, s.datasetId));
  const loaded = useTraining((s) => s.loaded);

  if (datasetId) {
    if (dataset) return <DatasetDetail key={dataset.id} dataset={dataset} />;
    return (
      <div className="lc-tr-page">
        <EmptyNote
          action={
            <button type="button" className="lc-btn" onClick={() => useTraining.getState().openDataset(null)}>
              ← All datasets
            </button>
          }
        >
          {loaded ? "This dataset doesn't exist anymore." : 'Loading dataset…'}
        </EmptyNote>
      </div>
    );
  }
  return <DatasetList />;
}

// ───────────────────────────── source intent ─────────────────────────────

/**
 * "Other ways to add data" creates a dataset and then opens the chosen source form on its detail page. The intent is
 * handed over through this tiny module-level channel because the detail page mounts while the create call resolves.
 */
let pendingSourceIntent: { datasetId: string; kind: SourceKind } | null = null;
const intentListeners = new Set<() => void>();

function setSourceIntent(intent: { datasetId: string; kind: SourceKind }): void {
  pendingSourceIntent = intent;
  for (const listener of [...intentListeners]) listener();
}

function takeSourceIntent(datasetId: string): SourceKind | null {
  if (!pendingSourceIntent || pendingSourceIntent.datasetId !== datasetId) return null;
  const kind = pendingSourceIntent.kind;
  pendingSourceIntent = null;
  return kind;
}

// ───────────────────────────── list ─────────────────────────────

function DatasetList() {
  const datasets = useTraining((s) => s.datasets);
  const loaded = useTraining((s) => s.loaded);
  const collectors = useTraining((s) => s.collectors);
  const collectorsError = useTraining((s) => s.collectorsError);
  const collectorsLoading = useTraining((s) => s.collectorsLoading);
  const [pendingDelete, setPendingDelete] = useState<DatasetInfo | null>(null);
  const now = useNow(30_000);

  return (
    <div className="lc-tr-page">
      <header className="lc-tr-page-head">
        <div>
          <div className="lc-eyebrow">Datasets</div>
          <h2 className="lc-display lc-tr-page-title">Your data.</h2>
          <p className="lc-tr-page-lede">
            Describe the data you want: an agent plans the sources, builds a polite collector after you approve, turns what
            it finds into examples and keeps looking for new data.
          </p>
        </div>
      </header>

      <CollectorComposer variant="hero" />

      {collectorsError && (
        <div className="lc-tr-banner is-warn lc-tr-inlineerror" role="alert">
          <span>Data collectors couldn't be loaded: {collectorsError}</span>
          <button
            type="button"
            className="lc-tr-textbtn"
            onClick={() => void useTraining.getState().loadCollectors()}
            disabled={collectorsLoading}
          >
            {collectorsLoading ? 'Retrying…' : 'Retry'}
          </button>
        </div>
      )}

      <OtherWaysToAddData />

      <section className="lc-tr-section" aria-label="All datasets">
        <div className="lc-tr-section-head">
          <span className="lc-eyebrow">All datasets</span>
          {datasets.length > 0 && <span className="lc-tr-muted lc-mono">{datasets.length}</span>}
        </div>
        {datasets.length === 0 ? (
          <EmptyNote>
            {loaded
              ? 'No datasets yet — describe the data you want above, or pick another way to add data.'
              : 'Loading datasets…'}
          </EmptyNote>
        ) : (
          <div className="lc-tr-tablewrap">
            <table className="lc-tr-table">
              <thead>
                <tr>
                  <th>Name</th>
                  <th>Kind</th>
                  <th className="is-num">Examples</th>
                  <th className="is-num">Tokens</th>
                  <th>Sources</th>
                  <th>Updated</th>
                  <th aria-label="Actions" />
                </tr>
              </thead>
              <tbody>
                {datasets.map((d) => {
                  const collector = collectorOfDataset(collectors, d.id);
                  return (
                    <tr key={d.id} className="lc-tr-row-click" onClick={() => useTraining.getState().openDataset(d.id)}>
                      <td>
                        <button
                          type="button"
                          className="lc-tr-rowlink"
                          onClick={(e) => {
                            e.stopPropagation();
                            useTraining.getState().openDataset(d.id);
                          }}
                        >
                          {d.name}
                        </button>
                        {d.description && <div className="lc-tr-cell-sub">{d.description}</div>}
                        {collector && (
                          <div className="lc-tr-cell-chip">
                            <CollectorStatusChip collector={collector} now={now} />
                          </div>
                        )}
                        {d.building && (
                          <div className="lc-tr-cell-progress">
                            <ProgressBar value={normalizeProgress(d.buildProgress)} thin label={`Building ${d.name}`} />
                            <span className="lc-tr-cell-sub">{d.buildDetail ?? 'Building…'}</span>
                          </div>
                        )}
                        {d.error && !d.building && <div className="lc-tr-cell-error">{d.error}</div>}
                      </td>
                      <td>
                        <span className="lc-hud-label">{d.kind}</span>
                      </td>
                      <td className="is-num lc-mono">{d.examples.toLocaleString()}</td>
                      <td className="is-num lc-mono">{formatTokens(d.tokensEstimate)}</td>
                      <td className="lc-tr-cell-sub">{sourceKinds(d)}</td>
                      <td className="lc-tr-cell-sub">{formatRelativeTime(d.updatedAt, now)}</td>
                      <td className="is-actions">
                        <button
                          type="button"
                          className="lc-icon-btn lc-icon-btn-sm"
                          onClick={(e) => {
                            e.stopPropagation();
                            setPendingDelete(d);
                          }}
                          aria-label={`Delete ${d.name}`}
                          title="Delete dataset"
                        >
                          <Trash2 size={14} />
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <ConfirmModal
        open={!!pendingDelete}
        title="Delete dataset?"
        danger
        confirmLabel="Delete"
        onCancel={() => setPendingDelete(null)}
        onConfirm={async () => {
          const d = pendingDelete;
          setPendingDelete(null);
          if (d) await useTraining.getState().deleteDataset(d.id);
        }}
        message={pendingDelete && <DeleteDatasetMessage dataset={pendingDelete} collector={collectorOfDataset(collectors, pendingDelete.id)} />}
      />
    </div>
  );
}

function DeleteDatasetMessage({ dataset, collector }: { dataset: DatasetInfo; collector: DataCollector | null }) {
  return (
    <>
      <p>
        <strong>{dataset.name}</strong> and its {dataset.examples.toLocaleString()} examples will be deleted. Models already
        trained on it are not affected.
      </p>
      {collector && <p>Its data collector is deleted with it and stops looking for new data.</p>}
    </>
  );
}

function sourceKinds(d: DatasetInfo): string {
  if (d.sources.length === 0) return '—';
  const kinds = [...new Set(d.sources.map((s) => s.kind))];
  return kinds.join(' · ');
}

const OTHER_WAYS: SourceKind[] = ['upload', 'huggingface', 'folder', 'synthetic', 'urls', 'sessions', 'claude', 'manual'];

function OtherWaysToAddData() {
  const [intent, setIntent] = useState<SourceKind | 'empty' | null>(null);
  const toggle = (next: SourceKind | 'empty') => setIntent((cur) => (cur === next ? null : next));

  return (
    <section className="lc-tr-otherways" aria-label="Other ways to add data">
      <div className="lc-tr-otherways-bar">
        <span className="lc-eyebrow">Other ways to add data</span>
        <div className="lc-tr-otherways-chips">
          {OTHER_WAYS.map((kind) => {
            const info = SOURCE_KINDS.find((s) => s.kind === kind);
            if (!info) return null;
            return (
              <button
                key={kind}
                type="button"
                className={clsx('lc-tr-optchip', intent === kind && 'is-active')}
                aria-expanded={intent === kind}
                onClick={() => toggle(kind)}
                title={info.description}
              >
                {info.label}
              </button>
            );
          })}
          <button
            type="button"
            className={clsx('lc-tr-optchip', intent === 'empty' && 'is-active')}
            aria-expanded={intent === 'empty'}
            onClick={() => toggle('empty')}
            title="Create an empty dataset and add data later"
          >
            Empty dataset
          </button>
        </div>
      </div>
      {intent && <NewDatasetForm key={intent} intent={intent === 'empty' ? null : intent} onCancel={() => setIntent(null)} />}
    </section>
  );
}

function NewDatasetForm({ intent, onCancel }: { intent: SourceKind | null; onCancel: () => void }) {
  const nameId = useId();
  const descId = useId();
  const info = intent ? (SOURCE_KINDS.find((s) => s.kind === intent) ?? null) : null;
  const allowedKinds: DatasetKind[] = info ? info.datasetKinds : ['chat', 'preference'];
  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [kind, setKind] = useState<DatasetKind>(allowedKinds[0] ?? 'chat');
  const [busy, setBusy] = useState(false);

  const submit = async () => {
    const n = name.trim();
    if (!n || busy) return;
    setBusy(true);
    try {
      const created = await useTraining.getState().createDataset({
        name: n,
        kind,
        ...(description.trim() ? { description: description.trim() } : {}),
      });
      if (created && intent) setSourceIntent({ datasetId: created.id, kind: intent });
    } finally {
      setBusy(false);
    }
  };

  return (
    <form
      className="lc-tr-card lc-tr-newds"
      onSubmit={(e) => {
        e.preventDefault();
        void submit();
      }}
    >
      <div className="lc-tr-newds-head">
        <div>
          <div className="lc-eyebrow">New dataset{info ? ` · ${info.label}` : ''}</div>
          <p className="lc-tr-note">
            {info
              ? `${info.description} The dataset is created first, then the ${info.label.toLowerCase()} form opens.`
              : 'An empty dataset — add data to it from its page.'}
          </p>
        </div>
        <button type="button" className="lc-icon-btn" onClick={onCancel} aria-label="Close">
          ×
        </button>
      </div>
      <div className="lc-tr-newds-grid">
        <Field label="Name" htmlFor={nameId}>
          <input
            id={nameId}
            className="lc-input"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="PostgreSQL Q&A"
            maxLength={120}
            autoFocus
          />
        </Field>
        <Field label="Description (optional)" htmlFor={descId}>
          <input
            id={descId}
            className="lc-input"
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            placeholder="What is in it and what it is for"
            maxLength={500}
          />
        </Field>
      </div>
      <div className="lc-tr-newds-foot">
        <div className="lc-tr-seg" role="radiogroup" aria-label="Dataset kind">
          {(['chat', 'preference'] as const).map((k) => {
            const allowed = allowedKinds.includes(k);
            return (
              <button
                key={k}
                type="button"
                role="radio"
                aria-checked={kind === k}
                className={clsx('lc-tr-seg-btn', kind === k && 'is-active')}
                onClick={() => setKind(k)}
                disabled={!allowed}
                title={
                  !allowed
                    ? `${info?.label ?? 'This source'} produces chat examples`
                    : k === 'chat'
                      ? 'Prompt → answer conversations (Specialize, LoRA, RL extra prompts)'
                      : 'Prompt with a chosen and a rejected answer (preference data)'
                }
              >
                {k}
              </button>
            );
          })}
        </div>
        <span className="lc-tr-spacer" />
        <button type="button" className="lc-btn lc-btn-ghost" onClick={onCancel}>
          Cancel
        </button>
        <button type="submit" className="lc-btn lc-btn-primary lc-tr-arrowbtn" disabled={!name.trim() || busy}>
          {busy ? 'Creating…' : info ? `Create & add ${info.label.toLowerCase()} →` : 'Create dataset →'}
        </button>
      </div>
    </form>
  );
}

// ───────────────────────────── detail ─────────────────────────────

function DatasetDetail({ dataset }: { dataset: DatasetInfo }) {
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [sourceKind, setSourceKind] = useState<SourceKind | null>(null);
  const [addCollector, setAddCollector] = useState(false);
  const pickerRef = useRef<HTMLDivElement>(null);
  const now = useNow(60_000);
  const progress = normalizeProgress(dataset.buildProgress);
  const jobsUsing = useTraining((s) => s.jobs.filter((j) => j.config.datasetIds.includes(dataset.id)).length);
  const collector = useTraining((s) => selectCollectorForDataset(s, dataset.id));
  const collectorsError = useTraining((s) => s.collectorsError);
  const collectorsLoaded = useTraining((s) => s.collectorsLoaded);
  const collectorsLoading = useTraining((s) => s.collectorsLoading);

  // Open the source form chosen under "Other ways to add data" (after TrainView's scroll-to-top).
  useEffect(() => {
    let frame = 0;
    const check = () => {
      const kind = takeSourceIntent(dataset.id);
      if (!kind) return;
      setSourceKind(kind);
      window.cancelAnimationFrame(frame);
      frame = window.requestAnimationFrame(() => pickerRef.current?.scrollIntoView({ block: 'start', behavior: 'smooth' }));
    };
    check();
    intentListeners.add(check);
    return () => {
      intentListeners.delete(check);
      window.cancelAnimationFrame(frame);
    };
  }, [dataset.id]);

  return (
    <div className="lc-tr-page">
      <button type="button" className="lc-tr-back" onClick={() => useTraining.getState().openDataset(null)}>
        ← All datasets
      </button>
      <header className="lc-tr-detail-head">
        <div className="lc-tr-detail-title">
          <div className="lc-eyebrow">
            Dataset · {dataset.kind}
            {collector ? ' · collected' : ''}
          </div>
          <h2 className="lc-display lc-tr-page-title">{dataset.name}</h2>
          {dataset.description && <p className="lc-tr-page-lede">{dataset.description}</p>}
        </div>
        <div className="lc-tr-detail-actions">
          {dataset.building ? (
            <StatusChip tone="running">Building</StatusChip>
          ) : dataset.error ? (
            <StatusChip tone="error">Build failed</StatusChip>
          ) : (
            <StatusChip tone={dataset.examples > 0 ? 'ok' : 'muted'}>{dataset.examples > 0 ? 'Ready' : 'Empty'}</StatusChip>
          )}
          <button
            type="button"
            className="lc-btn"
            onClick={() => useTraining.getState().openWizard({ method: 'lora', datasetIds: [dataset.id] })}
            disabled={dataset.kind !== 'chat' || dataset.examples === 0}
            title={dataset.kind !== 'chat' ? 'Fine-tuning uses chat datasets' : undefined}
          >
            Train on it →
          </button>
          <button type="button" className="lc-btn lc-btn-danger" onClick={() => setConfirmDelete(true)}>
            Delete
          </button>
        </div>
      </header>

      <div className="lc-tr-stats lc-tr-stats-wide">
        <Stat label="Examples" value={dataset.examples.toLocaleString()} />
        <Stat label="Tokens (est.)" value={formatTokens(dataset.tokensEstimate)} />
        <Stat label="Sources" value={dataset.sources.length} />
        <Stat label="Used by jobs" value={jobsUsing} />
        <Stat label="Updated" value={formatRelativeTime(dataset.updatedAt, now)} />
      </div>

      {dataset.building && (
        <div className="lc-tr-build" role="status">
          <div className="lc-tr-build-row">
            <span className="lc-eyebrow">Building</span>
            <span className="lc-tr-build-detail">{dataset.buildDetail ?? 'Working…'}</span>
            <span className="lc-tr-spacer" />
            <span className="lc-mono">{formatPercent(progress)}</span>
          </div>
          <ProgressBar value={progress} label="Dataset build progress" />
        </div>
      )}
      {dataset.error && !dataset.building && (
        <div className="lc-tr-banner is-error" role="alert">
          {dataset.error}
        </div>
      )}

      {collector ? (
        <CollectorCard collector={collector} dataset={dataset} />
      ) : collectorsError && !collectorsLoaded ? (
        <div className="lc-tr-banner is-warn lc-tr-inlineerror" role="alert">
          <span>Data collectors couldn't be loaded: {collectorsError}</span>
          <button
            type="button"
            className="lc-tr-textbtn"
            onClick={() => void useTraining.getState().loadCollectors()}
            disabled={collectorsLoading}
          >
            {collectorsLoading ? 'Retrying…' : 'Retry'}
          </button>
        </div>
      ) : (
        <section className="lc-tr-section" aria-label="Data collector">
          <div className="lc-tr-section-head">
            <span className="lc-eyebrow">Data collector</span>
            <span className="lc-tr-muted">Keep this dataset growing — describe what to collect and it re-runs on a schedule.</span>
            <span className="lc-tr-spacer" />
            <button type="button" className="lc-tr-textbtn" aria-expanded={addCollector} onClick={() => setAddCollector((o) => !o)}>
              {addCollector ? 'Close' : 'Add a collector →'}
            </button>
          </div>
          {addCollector && <CollectorComposer dataset={dataset} variant="inline" autoFocus onCreated={() => setAddCollector(false)} />}
        </section>
      )}

      <div ref={pickerRef} className="lc-tr-anchor">
        <SourcePicker dataset={dataset} openKind={sourceKind} onOpenKindChange={setSourceKind} />
      </div>

      {dataset.sources.length > 0 && (
        <section className="lc-tr-section">
          <div className="lc-tr-section-head">
            <span className="lc-eyebrow">Sources</span>
          </div>
          <ol className="lc-tr-sources">
            {dataset.sources.map((src, i) => (
              <li key={i}>
                <span className="lc-hud-label">{src.kind}</span>
                <span className="lc-tr-sources-text" title={describeSource(src)}>
                  {src.kind === 'collector' && collector && src.collectorId === collector.id
                    ? `Data collector · “${collector.description.length > 80 ? `${collector.description.slice(0, 77)}…` : collector.description}”`
                    : describeSource(src)}
                </span>
              </li>
            ))}
          </ol>
        </section>
      )}

      <ExamplesTable dataset={dataset} collector={collector} />

      <ConfirmModal
        open={confirmDelete}
        title="Delete dataset?"
        danger
        confirmLabel="Delete"
        onCancel={() => setConfirmDelete(false)}
        onConfirm={async () => {
          setConfirmDelete(false);
          await useTraining.getState().deleteDataset(dataset.id);
        }}
        message={<DeleteDatasetMessage dataset={dataset} collector={collector} />}
      />
    </div>
  );
}

const PAGE_SIZE = 20;
const RELOAD_THROTTLE_MS = 2000;

function ExamplesTable({ dataset, collector }: { dataset: DatasetInfo; collector: DataCollector | null }) {
  const [offset, setOffset] = useState(0);
  const [page, setPage] = useState<DatasetExamplesPage | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [expanded, setExpanded] = useState<number | null>(null);
  const [pendingDelete, setPendingDelete] = useState<number | null>(null);
  const [source, setSource] = useState<string | null>(null);
  const requestRef = useRef(0);
  const lastLoadRef = useRef(0);
  const lastKeyRef = useRef('');

  const sourceOptions = exampleSourceOptions(dataset);
  const activeSource = source && sourceOptions.some((o) => o.key === source) ? source : null;

  const load = useCallback(
    async (off: number) => {
      const request = ++requestRef.current;
      lastLoadRef.current = Date.now();
      setLoading(true);
      try {
        const result = await trainingApi.getExamples(dataset.id, off, PAGE_SIZE, activeSource);
        if (request !== requestRef.current) return;
        setPage(result);
        setError(null);
      } catch (err) {
        if (request === requestRef.current) setError(errorMessage(err));
      } finally {
        if (request === requestRef.current) setLoading(false);
      }
    },
    [dataset.id, activeSource],
  );

  // Paging and filter changes load right away; dataset updates (a build or collector run streaming) are throttled.
  useEffect(() => {
    const key = `${activeSource ?? ''}|${offset}`;
    const immediate = lastLoadRef.current === 0 || key !== lastKeyRef.current;
    lastKeyRef.current = key;
    const wait = immediate ? 0 : Math.max(0, RELOAD_THROTTLE_MS - (Date.now() - lastLoadRef.current));
    const timer = window.setTimeout(() => void load(offset), wait);
    return () => window.clearTimeout(timer);
  }, [load, offset, activeSource, dataset.examples, dataset.updatedAt]);

  useEffect(() => {
    if (page && offset > 0 && offset >= page.total) setOffset(Math.max(0, Math.floor((page.total - 1) / PAGE_SIZE) * PAGE_SIZE));
  }, [page, offset]);

  const chooseSource = (key: string | null) => {
    if (key === activeSource) return;
    setSource(key);
    setOffset(0);
    setExpanded(null);
    setPage(null);
  };

  const total = page?.total ?? (activeSource ? 0 : dataset.examples);
  const rows = page?.examples ?? [];
  // A server without source filtering answers with every example; say so instead of mislabeling the rows. With more
  // than one source, a filtered page that still counts every example means the filter was not applied.
  const collectorFilter = !!activeSource && !!collector && activeSource === `collector:${collector.id}`;
  const filterIgnored =
    !!activeSource &&
    !!page &&
    dataset.examples > 0 &&
    page.total === dataset.examples &&
    (collectorFilter ? collector.totalExamples !== dataset.examples : sourceOptions.length > 1);

  return (
    <section className="lc-tr-section">
      <div className="lc-tr-section-head">
        <span className="lc-eyebrow">Examples</span>
        <span className="lc-tr-muted lc-mono">
          {total === 0 ? '0' : `${(offset + 1).toLocaleString()}–${Math.min(offset + PAGE_SIZE, total).toLocaleString()} of ${total.toLocaleString()}`}
        </span>
        {sourceOptions.length > 0 && (
          <div className="lc-tr-filter" role="radiogroup" aria-label="Filter examples by source">
            <button
              type="button"
              role="radio"
              aria-checked={activeSource === null}
              className={clsx('lc-tr-optchip', activeSource === null && 'is-active')}
              onClick={() => chooseSource(null)}
            >
              All sources
            </button>
            {sourceOptions.map((o) => (
              <button
                key={o.key}
                type="button"
                role="radio"
                aria-checked={activeSource === o.key}
                className={clsx('lc-tr-optchip', activeSource === o.key && 'is-active')}
                onClick={() => chooseSource(o.key)}
              >
                {o.label}
              </button>
            ))}
          </div>
        )}
        <span className="lc-tr-spacer" />
        <button
          type="button"
          className="lc-tr-textbtn"
          disabled={offset === 0 || loading}
          onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
        >
          ← Prev
        </button>
        <button
          type="button"
          className="lc-tr-textbtn"
          disabled={offset + PAGE_SIZE >= total || loading}
          onClick={() => setOffset(offset + PAGE_SIZE)}
        >
          Next →
        </button>
      </div>
      {error && (
        <div className="lc-tr-banner is-error" role="alert">
          {error}{' '}
          <button type="button" className="lc-tr-textbtn" onClick={() => void load(offset)}>
            Retry
          </button>
        </div>
      )}
      {filterIgnored && (
        <div className="lc-tr-banner is-warn" role="status">
          The server returned every example — filtering by source isn't available yet, so all{' '}
          {dataset.examples.toLocaleString()} examples are shown
          {collectorFilter && collector ? ` (${collector.totalExamples.toLocaleString()} came from the collector)` : ''}.
        </div>
      )}
      {rows.length === 0 ? (
        <EmptyNote>
          {loading
            ? 'Loading examples…'
            : activeSource
              ? 'No examples from this source yet.'
              : collector
                ? 'No examples yet. They appear after the collector’s first run — or add data with one of the sources above.'
                : 'No examples yet. Add data with one of the sources above.'}
        </EmptyNote>
      ) : (
        <div className="lc-tr-tablewrap">
          <table className={clsx('lc-tr-table lc-tr-examples', loading && 'is-loading')}>
            <thead>
              <tr>
                <th className="is-num">#</th>
                <th>Prompt</th>
                <th>{dataset.kind === 'preference' ? 'Chosen' : 'Response'}</th>
                <th>{dataset.kind === 'preference' ? 'Rejected' : 'Turns'}</th>
                <th aria-label="Actions" />
              </tr>
            </thead>
            <tbody>
              {rows.map((ex, i) => {
                const index = (page?.offset ?? offset) + i;
                const preview = examplePreview(ex);
                const open = expanded === index;
                return (
                  <Fragment key={index}>
                    <tr className={clsx('lc-tr-row-click', open && 'is-open')} onClick={() => setExpanded(open ? null : index)}>
                      <td className="is-num lc-mono">{index + 1}</td>
                      <td>
                        <div className="lc-tr-clamp">{preview.prompt || <span className="lc-tr-muted">(empty)</span>}</div>
                      </td>
                      <td>
                        <div className="lc-tr-clamp">{preview.response || <span className="lc-tr-muted">(empty)</span>}</div>
                      </td>
                      <td>
                        {dataset.kind === 'preference' ? (
                          <div className="lc-tr-clamp">{preview.extra}</div>
                        ) : (
                          <span className="lc-mono">
                            {preview.turns}
                            {preview.extra ? ' · system' : ''}
                          </span>
                        )}
                      </td>
                      <td className="is-actions">
                        <button
                          type="button"
                          className="lc-icon-btn lc-icon-btn-sm"
                          onClick={(e) => {
                            e.stopPropagation();
                            setPendingDelete(index);
                          }}
                          aria-label={`Delete example ${index + 1}`}
                          title={activeSource ? 'Show all sources to delete examples' : 'Delete example'}
                          disabled={dataset.building || !!activeSource}
                        >
                          <Trash2 size={14} />
                        </button>
                      </td>
                    </tr>
                    {open && (
                      <tr className="lc-tr-example-full">
                        <td />
                        <td colSpan={4}>
                          {'messages' in ex ? (
                            <div className="lc-tr-messages">
                              {ex.messages.map((m, mi) => (
                                <div key={mi} className="lc-tr-message" data-role={m.role}>
                                  <span className="lc-hud-label">{m.role}</span>
                                  <div className="lc-tr-message-text">{m.content}</div>
                                </div>
                              ))}
                            </div>
                          ) : (
                            <div className="lc-tr-messages">
                              <div className="lc-tr-message" data-role="user">
                                <span className="lc-hud-label">prompt</span>
                                <div className="lc-tr-message-text">{ex.prompt}</div>
                              </div>
                              <div className="lc-tr-message" data-role="chosen">
                                <span className="lc-hud-label">chosen</span>
                                <div className="lc-tr-message-text">{ex.chosen}</div>
                              </div>
                              <div className="lc-tr-message" data-role="rejected">
                                <span className="lc-hud-label">rejected</span>
                                <div className="lc-tr-message-text">{ex.rejected}</div>
                              </div>
                            </div>
                          )}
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

      <ConfirmModal
        open={pendingDelete !== null}
        title="Delete example?"
        danger
        confirmLabel="Delete"
        onCancel={() => setPendingDelete(null)}
        onConfirm={async () => {
          const index = pendingDelete;
          setPendingDelete(null);
          if (index === null) return;
          const ok = await useTraining.getState().deleteExample(dataset.id, index);
          if (ok) {
            setExpanded(null);
            void load(offset);
          }
        }}
        message={<p>Example #{(pendingDelete ?? 0) + 1} will be removed from {dataset.name}.</p>}
      />
    </section>
  );
}
