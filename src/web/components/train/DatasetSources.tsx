import { useEffect, useId, useMemo, useRef, useState, type ReactNode } from 'react';
import { clsx } from 'clsx';
import type { ChatExample, ClaudeProjectInfo, DatasetInfo, DatasetSource, HfDatasetHit, HfDatasetInfo, PreferenceExample } from '../../../shared/training';
import { trainingApi } from '../../api/trainingApi';
import { errorMessage, formatBytes, formatRelativeTime } from '../../lib/format';
import { useApp } from '../../state/store';
import { useTraining } from '../../state/trainingStore';
import { EmptyNote, Field, FolderInput, NumberField, OllamaModelSelect } from './TrainUi';
import {
  DEFAULT_FOLDER_INCLUDE,
  SOURCE_KINDS,
  checkJsonl,
  formatMinutesRange,
  guessMapping,
  mappingComplete,
  mappingTargets,
  pickTeacherModel,
  validateExample,
  type JsonlCheck,
  type SourceKind,
} from './trainLogic';

export interface SourcePickerProps {
  dataset: DatasetInfo;
  /** Controlled open form (e.g. opened from "Other ways to add data"); uncontrolled when omitted */
  openKind?: SourceKind | null;
  onOpenKindChange?: (kind: SourceKind | null) => void;
}

/** "Add data" cards and one form per DatasetSource kind (SPEC-PHASE3.md §5.3 DATASETS). */
export function SourcePicker({ dataset, openKind, onOpenKindChange }: SourcePickerProps) {
  const [localKind, setLocalKind] = useState<SourceKind | null>(null);
  const controlled = openKind !== undefined;
  const requested = controlled ? openKind : localKind;
  // Only kinds this dataset can take (a chat-only form never opens on a preference dataset).
  const kind = requested && SOURCE_KINDS.some((s) => s.kind === requested && s.datasetKinds.includes(dataset.kind)) ? requested : null;
  const setKind = (next: SourceKind | null) => {
    if (!controlled) setLocalKind(next);
    onOpenKindChange?.(next);
  };

  return (
    <section className="lc-tr-section" aria-label="Add data">
      <div className="lc-tr-section-head">
        <span className="lc-eyebrow">Add data</span>
        {dataset.building && <span className="lc-tr-muted">A build is running — new sources can be added when it finishes.</span>}
      </div>
      <div className="lc-tr-sourcegrid">
        {SOURCE_KINDS.map((s) => {
          const supported = s.datasetKinds.includes(dataset.kind);
          return (
            <button
              key={s.kind}
              type="button"
              className={clsx('lc-tr-sourcecard', kind === s.kind && 'is-active')}
              onClick={() => setKind(kind === s.kind ? null : s.kind)}
              disabled={!supported}
              aria-expanded={kind === s.kind}
              title={supported ? s.description : `Produces chat examples — not available for a ${dataset.kind} dataset`}
            >
              <span className="lc-tr-sourcecard-top">
                <span className="lc-hud-label">{s.index}</span>
                <span className="lc-tr-sourcecard-arrow" aria-hidden="true">
                  {kind === s.kind ? '−' : '+'}
                </span>
              </span>
              <span className="lc-tr-sourcecard-label">{s.label}</span>
              <span className="lc-tr-sourcecard-desc">{supported ? s.description : 'Chat datasets only'}</span>
            </button>
          );
        })}
      </div>
      {kind && <SourceForm key={kind} kind={kind} dataset={dataset} onClose={() => setKind(null)} />}
    </section>
  );
}

interface FormProps {
  dataset: DatasetInfo;
  onClose: () => void;
}

function SourceForm({ kind, dataset, onClose }: FormProps & { kind: SourceKind }) {
  switch (kind) {
    case 'folder':
      return <FolderForm dataset={dataset} onClose={onClose} />;
    case 'sessions':
      return <SessionsForm dataset={dataset} onClose={onClose} />;
    case 'claude':
      return <ClaudeForm dataset={dataset} onClose={onClose} />;
    case 'huggingface':
      return <HuggingFaceForm dataset={dataset} onClose={onClose} />;
    case 'synthetic':
      return <SyntheticForm dataset={dataset} onClose={onClose} />;
    case 'urls':
      return <UrlsForm dataset={dataset} onClose={onClose} />;
    case 'upload':
      return <UploadForm dataset={dataset} onClose={onClose} />;
    case 'manual':
      return <ManualForm dataset={dataset} onClose={onClose} />;
    case 'collector':
      // Collectors are created with "Describe the data you want" (collector/CollectorComposer), not as a source form.
      return null;
  }
}

function FormShell({
  title,
  description,
  children,
  errors,
  submitLabel = 'Add & build →',
  submitting,
  canSubmit,
  onSubmit,
  onClose,
  building,
  extra,
}: {
  title: string;
  description: ReactNode;
  children: ReactNode;
  errors: string[];
  submitLabel?: string;
  submitting: boolean;
  canSubmit: boolean;
  onSubmit: () => void;
  onClose: () => void;
  building: boolean;
  extra?: ReactNode;
}) {
  return (
    <form
      className="lc-tr-sourceform"
      onSubmit={(e) => {
        e.preventDefault();
        if (canSubmit && !submitting && !building) onSubmit();
      }}
    >
      <div className="lc-tr-sourceform-head">
        <div>
          <div className="lc-eyebrow">{title}</div>
          <p className="lc-tr-note">{description}</p>
        </div>
        <button type="button" className="lc-icon-btn" onClick={onClose} aria-label="Close">
          ×
        </button>
      </div>
      <div className="lc-tr-sourceform-body">{children}</div>
      {errors.length > 0 && (
        <ul className="lc-tr-errors">
          {errors.map((e) => (
            <li key={e}>{e}</li>
          ))}
        </ul>
      )}
      <div className="lc-tr-sourceform-foot">
        {extra}
        <span className="lc-tr-spacer" />
        <button type="button" className="lc-btn lc-btn-ghost" onClick={onClose}>
          Cancel
        </button>
        <button
          type="submit"
          className="lc-btn lc-btn-primary lc-tr-arrowbtn"
          disabled={!canSubmit || submitting || building}
          title={building ? 'Wait until the current build finishes' : undefined}
        >
          {submitting ? 'Adding…' : submitLabel}
        </button>
      </div>
    </form>
  );
}

function useTeacher(): [string, (v: string) => void] {
  const models = useApp((s) => s.models);
  const [teacher, setTeacher] = useState('');
  const fallback = useMemo(() => pickTeacherModel(models), [models]);
  return [teacher || fallback, setTeacher];
}

async function submitSource(dataset: DatasetInfo, source: DatasetSource, setBusy: (b: boolean) => void, onClose: () => void) {
  setBusy(true);
  try {
    const ok = await useTraining.getState().addSource(dataset.id, source);
    if (ok) {
      useApp.getState().addToast('success', 'Source added — the dataset is building.');
      onClose();
    }
  } finally {
    setBusy(false);
  }
}

// ───────────────────────────── folder ─────────────────────────────

function FolderForm({ dataset, onClose }: FormProps) {
  const models = useApp((s) => s.models);
  const pathId = useId();
  const includeId = useId();
  const teacherId = useId();
  const [path, setPath] = useState('');
  const [include, setInclude] = useState(DEFAULT_FOLDER_INCLUDE);
  const [teacher, setTeacher] = useTeacher();
  const [pairs, setPairs] = useState(3);
  const [busy, setBusy] = useState(false);
  const errors: string[] = [];
  if (path.trim() && !/^([A-Za-z]:[\\/]|\\\\|\/)/.test(path.trim())) errors.push('Use an absolute folder path.');
  const canSubmit = !!path.trim() && !!include.trim() && !!teacher && errors.length === 0;

  return (
    <FormShell
      title="Folder"
      description="Reads text and code files (≤ 1 MB each), splits them into ~1,500-token chunks and asks the teacher for question/answer pairs. A local teacher takes roughly 10–40 s per chunk."
      errors={errors}
      submitting={busy}
      canSubmit={canSubmit}
      building={dataset.building}
      onClose={onClose}
      onSubmit={() =>
        void submitSource(
          dataset,
          { kind: 'folder', path: path.trim(), include: include.trim(), teacherModel: teacher, pairsPerChunk: pairs },
          setBusy,
          onClose,
        )
      }
    >
      <Field label="Folder" htmlFor={pathId} className="is-wide">
        <FolderInput id={pathId} value={path} onChange={setPath} />
      </Field>
      <Field label="Include (glob)" htmlFor={includeId} className="is-wide" hint="Relative to the folder. node_modules, .git and binaries are skipped.">
        <input id={includeId} className="lc-input lc-mono" value={include} onChange={(e) => setInclude(e.target.value)} spellCheck={false} />
      </Field>
      <Field label="Teacher model" htmlFor={teacherId} help="Writes the Q&A pairs. Bigger models write better data but are slower.">
        <OllamaModelSelect id={teacherId} value={teacher} onChange={setTeacher} models={models} />
      </Field>
      <NumberField label="Pairs per chunk" value={pairs} onChange={setPairs} min={1} max={20} integer help="Question/answer pairs generated from each chunk." />
    </FormShell>
  );
}

// ───────────────────────────── sessions ─────────────────────────────

function SessionsForm({ dataset, onClose }: FormProps) {
  const sessions = useApp((s) => s.sessions);
  const [query, setQuery] = useState('');
  const [selected, setSelected] = useState<Set<string>>(() => new Set());
  const [busy, setBusy] = useState(false);
  const now = Date.now();

  const visible = useMemo(() => {
    const q = query.trim().toLowerCase();
    return sessions.filter((s) => s.messageCount > 0 && (!q || s.title.toLowerCase().includes(q)));
  }, [sessions, query]);

  const toggle = (id: string) =>
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  const allVisibleSelected = visible.length > 0 && visible.every((s) => selected.has(s.id));

  return (
    <FormShell
      title="Chat sessions"
      description="Uses the user and assistant text of each turn. Tool calls, tool output and images are skipped."
      errors={[]}
      submitting={busy}
      canSubmit={selected.size > 0}
      building={dataset.building}
      onClose={onClose}
      submitLabel={`Add ${selected.size || ''} session${selected.size === 1 ? '' : 's'} →`.replace('  ', ' ')}
      onSubmit={() => void submitSource(dataset, { kind: 'sessions', sessionIds: [...selected] }, setBusy, onClose)}
      extra={<span className="lc-tr-muted lc-mono">{selected.size} selected</span>}
    >
      <div className="lc-tr-sessionpick is-wide">
        <div className="lc-tr-sessionpick-bar">
          <input
            className="lc-input"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter by title"
            aria-label="Filter sessions"
          />
          <button
            type="button"
            className="lc-tr-textbtn"
            disabled={visible.length === 0}
            onClick={() =>
              setSelected((prev) => {
                const next = new Set(prev);
                for (const s of visible) {
                  if (allVisibleSelected) next.delete(s.id);
                  else next.add(s.id);
                }
                return next;
              })
            }
          >
            {allVisibleSelected ? 'Unselect all' : 'Select all'}
          </button>
        </div>
        {visible.length === 0 ? (
          <EmptyNote>{sessions.length === 0 ? 'No conversations yet.' : 'No matching conversations.'}</EmptyNote>
        ) : (
          <ul className="lc-tr-checklist">
            {visible.map((s) => (
              <li key={s.id}>
                <label className={clsx('lc-tr-checkrow', selected.has(s.id) && 'is-checked')}>
                  <input type="checkbox" checked={selected.has(s.id)} onChange={() => toggle(s.id)} />
                  <span className="lc-tr-checkrow-main">{s.title || 'Untitled'}</span>
                  <span className="lc-hud-label">{s.mode}</span>
                  <span className="lc-tr-muted lc-mono">
                    {s.messageCount} msg · {formatRelativeTime(s.updatedAt, now)}
                  </span>
                </label>
              </li>
            ))}
          </ul>
        )}
      </div>
    </FormShell>
  );
}

// ───────────────────────────── Claude Code chats ─────────────────────────────

function ClaudeForm({ dataset, onClose }: FormProps) {
  const [projects, setProjects] = useState<ClaudeProjectInfo[] | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [selected, setSelected] = useState<Set<string>>(() => new Set());
  const [includeThinking, setIncludeThinking] = useState(true);
  const [maxExamples, setMaxExamples] = useState(2000);
  const [sinceDays, setSinceDays] = useState(0);
  const [busy, setBusy] = useState(false);
  const now = Date.now();

  useEffect(() => {
    let cancelled = false;
    trainingApi
      .claudeProjects()
      .then((list) => {
        if (cancelled) return;
        setProjects(list);
        setSelected(new Set(list.map((p) => p.id)));
      })
      .catch((err) => {
        if (!cancelled) setLoadError(errorMessage(err));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const toggle = (id: string) =>
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  const all = projects ?? [];
  const allSelected = all.length > 0 && all.every((p) => selected.has(p.id));
  const totalBytes = all.filter((p) => selected.has(p.id)).reduce((n, p) => n + p.bytes, 0);

  return (
    <FormShell
      title="Claude Code chats"
      description={
        <>
          Reads the Claude Code transcripts in <code>~/.claude/projects</code>: every prompt you gave Claude, what it thought, the tools it
          called, what came back and how it reported. Long turns are split into windows that fit the trainer. API keys, tokens and
          password-like values are redacted; images are dropped. Nothing leaves this machine.
        </>
      }
      errors={loadError ? [loadError] : []}
      submitting={busy}
      canSubmit={selected.size > 0 && !loadError}
      building={dataset.building}
      onClose={onClose}
      submitLabel="Import & build →"
      onSubmit={() =>
        void submitSource(
          dataset,
          {
            kind: 'claude',
            projects: allSelected ? [] : [...selected],
            includeThinking,
            sinceDays: sinceDays > 0 ? sinceDays : null,
            maxExamples,
          },
          setBusy,
          onClose,
        )
      }
      extra={
        <span className="lc-tr-muted lc-mono">
          {selected.size} project{selected.size === 1 ? '' : 's'} · {formatBytes(totalBytes)}
        </span>
      }
    >
      <div className="lc-tr-sessionpick is-wide">
        <div className="lc-tr-sessionpick-bar">
          <span className="lc-tr-note">{projects === null && !loadError ? 'Looking for transcripts…' : `${all.length} projects with transcripts`}</span>
          <button
            type="button"
            className="lc-tr-textbtn"
            disabled={all.length === 0}
            onClick={() => setSelected(allSelected ? new Set() : new Set(all.map((p) => p.id)))}
          >
            {allSelected ? 'Unselect all' : 'Select all'}
          </button>
        </div>
        {projects !== null && all.length === 0 ? (
          <EmptyNote>No Claude Code transcripts found on this machine.</EmptyNote>
        ) : (
          <ul className="lc-tr-checklist">
            {all.map((p) => (
              <li key={p.id}>
                <label className={clsx('lc-tr-checkrow', selected.has(p.id) && 'is-checked')}>
                  <input type="checkbox" checked={selected.has(p.id)} onChange={() => toggle(p.id)} />
                  <span className="lc-tr-checkrow-main" title={p.id}>
                    {p.cwd ?? p.id}
                  </span>
                  <span className="lc-tr-muted lc-mono">
                    {p.sessions} session{p.sessions === 1 ? '' : 's'} · {formatBytes(p.bytes)} · {formatRelativeTime(p.lastModified, now)}
                  </span>
                </label>
              </li>
            ))}
          </ul>
        )}
      </div>
      <NumberField label="Max examples" value={maxExamples} onChange={setMaxExamples} min={1} max={50000} integer help="Stops after this many examples. Each long turn gives up to 6 windows." />
      <NumberField label="Only the last N days" value={sinceDays} onChange={setSinceDays} min={0} max={3650} integer help="0 = all sessions." />
      <Field label="Thinking" className="is-wide">
        <label className="lc-tr-checkinline">
          <input type="checkbox" checked={includeThinking} onChange={(e) => setIncludeThinking(e.target.checked)} />
          Keep Claude's thinking as a &lt;think&gt; block before each reply (teaches the reasoning, costs tokens)
        </label>
      </Field>
    </FormShell>
  );
}

// ───────────────────────────── Hugging Face ─────────────────────────────

function HuggingFaceForm({ dataset, onClose }: FormProps) {
  const tokenSet = useApp((s) => !!s.settings?.huggingfaceTokenSet);
  const searchId = useId();
  const repoId = useId();
  const configId = useId();
  const splitId = useId();
  const [query, setQuery] = useState('');
  const [hits, setHits] = useState<HfDatasetHit[] | null>(null);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [manualRepo, setManualRepo] = useState('');
  const [repo, setRepo] = useState<string | null>(null);
  const [gated, setGated] = useState(false);
  const [info, setInfo] = useState<HfDatasetInfo | null>(null);
  const [infoLoading, setInfoLoading] = useState(false);
  const [infoError, setInfoError] = useState<string | null>(null);
  const [config, setConfig] = useState<string | null>(null);
  const [split, setSplit] = useState('');
  const [mapping, setMapping] = useState<Record<string, string>>({});
  const [useAuto, setUseAuto] = useState(true);
  const [maxRows, setMaxRows] = useState(2000);
  const [busy, setBusy] = useState(false);
  const searchReq = useRef(0);
  const infoReq = useRef(0);

  useEffect(() => {
    const q = query.trim();
    if (q.length < 2) {
      searchReq.current++;
      setHits(null);
      setSearching(false);
      setSearchError(null);
      return;
    }
    const request = ++searchReq.current;
    setSearching(true);
    const timer = window.setTimeout(async () => {
      try {
        const result = await trainingApi.searchHfDatasets(q);
        if (request !== searchReq.current) return;
        setHits(Array.isArray(result) ? result : []);
        setSearchError(null);
      } catch (err) {
        if (request === searchReq.current) setSearchError(errorMessage(err));
      } finally {
        if (request === searchReq.current) setSearching(false);
      }
    }, 400);
    return () => window.clearTimeout(timer);
  }, [query]);

  const loadInfo = async (name: string, cfg: string | null, spl: string | null, first: boolean) => {
    const request = ++infoReq.current;
    setInfoLoading(true);
    setInfoError(null);
    try {
      const result = await trainingApi.hfDatasetInfo(name, cfg, spl);
      if (request !== infoReq.current) return;
      setInfo(result);
      if (first) {
        const firstConfig = cfg ?? result.splits[0]?.config ?? result.configs[0] ?? null;
        setConfig(firstConfig);
        const splits = result.splits.filter((s) => s.config === firstConfig);
        setSplit(spl ?? (splits.find((s) => s.split === 'train') ?? splits[0])?.split ?? 'train');
      }
      setMapping((prev) => {
        const valid = Object.fromEntries(Object.entries(prev).filter(([, col]) => result.columns.includes(col)));
        return { ...guessMapping(result.columns, dataset.kind), ...valid };
      });
    } catch (err) {
      if (request === infoReq.current) {
        setInfoError(errorMessage(err));
        if (first) setInfo(null);
      }
    } finally {
      if (request === infoReq.current) setInfoLoading(false);
    }
  };

  const choose = (name: string, isGated: boolean) => {
    setRepo(name);
    setGated(isGated);
    setInfo(null);
    setConfig(null);
    setSplit('');
    setMapping({});
    setUseAuto(true);
    void loadInfo(name, null, null, true);
  };

  const autoAllowed =
    !!info?.detectedSchema &&
    (dataset.kind === 'preference' ? info.detectedSchema === 'preference' : info.detectedSchema !== 'preference');
  const usingAuto = autoAllowed && useAuto;
  const splitsForConfig = info ? info.splits.filter((s) => config === null || s.config === config) : [];
  const configs = info ? [...new Set([...info.configs, ...info.splits.map((s) => s.config)])] : [];
  const selectedSplit = splitsForConfig.find((s) => s.split === split);

  const errors: string[] = [];
  if (repo && info && !usingAuto && !mappingComplete(mapping, dataset.kind)) {
    errors.push('Map the required columns (or pick another dataset).');
  }
  if (gated && !tokenSet) errors.push('This dataset is gated: add a Hugging Face token in Settings and accept its terms on huggingface.co.');
  const canSubmit = !!repo && !!info && !!split && errors.length === 0 && maxRows >= 1;

  return (
    <FormShell
      title="Hugging Face"
      description="Searches the Hub, previews rows via the datasets server and imports up to the row limit. Common schemas (messages, conversations, instruction/output, prompt/response, question/answer, chosen/rejected) map automatically."
      errors={errors}
      submitting={busy}
      canSubmit={canSubmit}
      building={dataset.building}
      onClose={onClose}
      submitLabel="Import & build →"
      onSubmit={() =>
        repo &&
        void submitSource(
          dataset,
          {
            kind: 'huggingface',
            repo,
            config,
            split,
            maxRows,
            mapping: usingAuto ? null : Object.fromEntries(Object.entries(mapping).filter(([, v]) => !!v)),
          },
          setBusy,
          onClose,
        )
      }
    >
      <Field label="Search datasets" htmlFor={searchId} className="is-wide">
        <input
          id={searchId}
          className="lc-input"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="sql, gsm8k, customer support, python instruct…"
          spellCheck={false}
          autoComplete="off"
        />
      </Field>
      {(searching || searchError || hits) && (
        <div className="lc-tr-hits is-wide" aria-busy={searching}>
          {searchError ? (
            <div className="lc-tr-banner is-error">{searchError}</div>
          ) : searching && !hits ? (
            <div className="lc-tr-muted">Searching the Hub…</div>
          ) : hits && hits.length === 0 ? (
            <div className="lc-tr-muted">No datasets found.</div>
          ) : (
            hits?.map((h) => (
              <button
                key={h.id}
                type="button"
                className={clsx('lc-tr-hit', repo === h.id && 'is-active')}
                onClick={() => choose(h.id, h.gated)}
              >
                <span className="lc-tr-hit-top">
                  <span className="lc-tr-hit-id lc-mono">{h.id}</span>
                  {h.gated && <span className="lc-hud-label is-warn">Gated</span>}
                  <span className="lc-tr-spacer" />
                  <span className="lc-tr-muted lc-mono">
                    ↓ {compact(h.downloads)} · ♥ {compact(h.likes)}
                  </span>
                </span>
                {h.description && <span className="lc-tr-hit-desc">{h.description}</span>}
              </button>
            ))
          )}
        </div>
      )}
      <Field label="Or enter a repo id" htmlFor={repoId} className="is-wide">
        <div className="lc-tr-inline">
          <input
            id={repoId}
            className="lc-input lc-mono"
            value={manualRepo}
            onChange={(e) => setManualRepo(e.target.value)}
            placeholder="b-mc2/sql-create-context"
            spellCheck={false}
          />
          <button
            type="button"
            className="lc-btn"
            disabled={!/^[\w.-]+\/[\w.-]+$/.test(manualRepo.trim())}
            onClick={() => choose(manualRepo.trim(), false)}
          >
            Load
          </button>
        </div>
      </Field>

      {repo && (
        <div className="lc-tr-hfinfo is-wide">
          <div className="lc-tr-hfinfo-head">
            <span className="lc-hud-label">Selected</span>
            <span className="lc-mono">{repo}</span>
            {infoLoading && <span className="lc-tr-muted">Loading preview…</span>}
          </div>
          {infoError && <div className="lc-tr-banner is-error">{infoError}</div>}
          {info && (
            <>
              <div className="lc-tr-formgrid">
                <Field label="Config" htmlFor={configId}>
                  <select
                    id={configId}
                    className="lc-input lc-select lc-tr-select"
                    value={config ?? ''}
                    onChange={(e) => {
                      const cfg = e.target.value || null;
                      setConfig(cfg);
                      const splits = info.splits.filter((s) => s.config === cfg);
                      const nextSplit = (splits.find((s) => s.split === 'train') ?? splits[0])?.split ?? split;
                      setSplit(nextSplit);
                      void loadInfo(repo, cfg, nextSplit, false);
                    }}
                    disabled={configs.length <= 1}
                  >
                    {configs.length === 0 && <option value="">default</option>}
                    {configs.map((c) => (
                      <option key={c} value={c}>
                        {c}
                      </option>
                    ))}
                  </select>
                </Field>
                <Field
                  label="Split"
                  htmlFor={splitId}
                  hint={selectedSplit?.numRows != null ? `${selectedSplit.numRows.toLocaleString()} rows` : undefined}
                >
                  <select
                    id={splitId}
                    className="lc-input lc-select lc-tr-select"
                    value={split}
                    onChange={(e) => {
                      setSplit(e.target.value);
                      void loadInfo(repo, config, e.target.value, false);
                    }}
                  >
                    {splitsForConfig.length === 0 && <option value={split}>{split || 'train'}</option>}
                    {splitsForConfig.map((s) => (
                      <option key={`${s.config}/${s.split}`} value={s.split}>
                        {s.split}
                      </option>
                    ))}
                  </select>
                </Field>
                <NumberField
                  label="Max rows"
                  value={maxRows}
                  onChange={setMaxRows}
                  min={1}
                  max={200000}
                  integer
                  help="Rows imported from the start of the split. A few thousand good examples beat a huge noisy import."
                />
              </div>

              <div className="lc-tr-mapping">
                <div className="lc-tr-mapping-head">
                  <span className="lc-eyebrow">Columns</span>
                  {info.detectedSchema ? (
                    <span className="lc-tr-muted">
                      Detected schema: <span className="lc-mono">{info.detectedSchema}</span>
                      {!autoAllowed && ` — doesn't fit a ${dataset.kind} dataset, map the columns`}
                    </span>
                  ) : (
                    <span className="lc-tr-muted">No known schema — map the columns below.</span>
                  )}
                  {autoAllowed && (
                    <label className="lc-tr-checkinline">
                      <input type="checkbox" checked={!useAuto} onChange={(e) => setUseAuto(!e.target.checked)} />
                      Map manually
                    </label>
                  )}
                </div>
                {!usingAuto && (
                  <div className="lc-tr-formgrid">
                    {mappingTargets(dataset.kind).map((t) => (
                      <Field key={t.key} label={`${t.label}${t.required ? '' : ' (optional)'}`}>
                        <select
                          className={clsx('lc-input lc-select lc-tr-select', t.required && !mapping[t.key] && 'is-invalid')}
                          value={mapping[t.key] ?? ''}
                          onChange={(e) => setMapping((m) => ({ ...m, [t.key]: e.target.value }))}
                          aria-label={t.label}
                        >
                          <option value="">{t.required ? 'Choose a column' : '—'}</option>
                          {info.columns.map((c) => (
                            <option key={c} value={c}>
                              {c}
                            </option>
                          ))}
                        </select>
                      </Field>
                    ))}
                  </div>
                )}
              </div>

              {info.preview.length > 0 && (
                <div className="lc-tr-tablewrap lc-tr-preview">
                  <table className="lc-tr-table">
                    <thead>
                      <tr>
                        {info.columns.map((c) => (
                          <th key={c} className={clsx(Object.values(mapping).includes(c) && !usingAuto && 'is-mapped')}>
                            {c}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {info.preview.slice(0, 5).map((row, i) => (
                        <tr key={i}>
                          {info.columns.map((c) => (
                            <td key={c}>
                              <div className="lc-tr-clamp">{cellText(row[c])}</div>
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </>
          )}
        </div>
      )}
    </FormShell>
  );
}

function compact(n: number): string {
  if (!Number.isFinite(n)) return '0';
  if (n >= 1e6) return `${Math.round(n / 1e5) / 10}M`;
  if (n >= 1e3) return `${Math.round(n / 100) / 10}k`;
  return String(n);
}

function cellText(value: unknown): string {
  if (value === null || value === undefined) return '';
  if (typeof value === 'string') return value.length > 400 ? `${value.slice(0, 400)}…` : value;
  let s: string;
  try {
    s = JSON.stringify(value);
  } catch {
    s = String(value);
  }
  return s.length > 400 ? `${s.slice(0, 400)}…` : s;
}

// ───────────────────────────── synthetic ─────────────────────────────

function SyntheticForm({ dataset, onClose }: FormProps) {
  const models = useApp((s) => s.models);
  const topicId = useId();
  const teacherId = useId();
  const [topic, setTopic] = useState('');
  const [teacher, setTeacher] = useTeacher();
  const [count, setCount] = useState(200);
  const [busy, setBusy] = useState(false);
  const estimate = formatMinutesRange((count * 8) / 60, (count * 30) / 60);

  return (
    <FormShell
      title="Synthetic"
      description={`The teacher brainstorms diverse prompts across sub-topics and difficulty levels (deduplicated), then answers each one. With a local teacher: ${estimate} for ${count} examples.`}
      errors={[]}
      submitting={busy}
      canSubmit={topic.trim().length >= 3 && !!teacher}
      building={dataset.building}
      onClose={onClose}
      onSubmit={() =>
        void submitSource(dataset, { kind: 'synthetic', topic: topic.trim(), teacherModel: teacher, count }, setBusy, onClose)
      }
    >
      <Field label="Topic" htmlFor={topicId} className="is-wide" hint="Be specific: audience, style and what a great answer looks like.">
        <textarea
          id={topicId}
          className="lc-input"
          rows={3}
          value={topic}
          onChange={(e) => setTopic(e.target.value)}
          placeholder="PostgreSQL query writing for analysts: joins, window functions, CTEs — answers explain the query briefly."
        />
      </Field>
      <Field label="Teacher model" htmlFor={teacherId} help="Writes prompts and answers. The quality of this model is the ceiling for the data.">
        <OllamaModelSelect id={teacherId} value={teacher} onChange={setTeacher} models={models} />
      </Field>
      <NumberField label="Examples" value={count} onChange={setCount} min={10} max={5000} integer />
    </FormShell>
  );
}

// ───────────────────────────── urls ─────────────────────────────

function UrlsForm({ dataset, onClose }: FormProps) {
  const models = useApp((s) => s.models);
  const urlsId = useId();
  const teacherId = useId();
  const [text, setText] = useState('');
  const [teacher, setTeacher] = useTeacher();
  const [pairs, setPairs] = useState(3);
  const [busy, setBusy] = useState(false);
  const urls = text
    .split(/\s+/)
    .map((u) => u.trim())
    .filter(Boolean);
  const invalid = urls.filter((u) => !/^https?:\/\/\S+$/i.test(u));
  const errors = invalid.length > 0 ? [`Not a web address: ${invalid.slice(0, 3).join(', ')}${invalid.length > 3 ? '…' : ''}`] : [];
  if (urls.length > 200) errors.push('Add at most 200 pages at once.');

  return (
    <FormShell
      title="Web pages"
      description="Fetches each page, extracts the readable text, chunks it and has the teacher write question/answer pairs. Pages that need a login or JavaScript to render may come back empty."
      errors={errors}
      submitting={busy}
      canSubmit={urls.length > 0 && errors.length === 0 && !!teacher}
      building={dataset.building}
      onClose={onClose}
      onSubmit={() =>
        void submitSource(dataset, { kind: 'urls', urls, teacherModel: teacher, pairsPerChunk: pairs }, setBusy, onClose)
      }
    >
      <Field label="URLs (one per line)" htmlFor={urlsId} className="is-wide" hint={`${urls.length} page${urls.length === 1 ? '' : 's'}`}>
        <textarea
          id={urlsId}
          className="lc-input lc-mono"
          rows={5}
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder={'https://www.postgresql.org/docs/current/tutorial-window.html\nhttps://…'}
          spellCheck={false}
        />
      </Field>
      <Field label="Teacher model" htmlFor={teacherId}>
        <OllamaModelSelect id={teacherId} value={teacher} onChange={setTeacher} models={models} />
      </Field>
      <NumberField label="Pairs per chunk" value={pairs} onChange={setPairs} min={1} max={20} integer />
    </FormShell>
  );
}

// ───────────────────────────── upload ─────────────────────────────

const MAX_UPLOAD_BYTES = 200 * 1024 * 1024;

function UploadForm({ dataset, onClose }: FormProps) {
  const inputId = useId();
  const [file, setFile] = useState<{ name: string; size: number } | null>(null);
  const [check, setCheck] = useState<JsonlCheck | null>(null);
  const [reading, setReading] = useState(false);
  const [readError, setReadError] = useState<string | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [busy, setBusy] = useState(false);

  const accept = async (f: File) => {
    setReadError(null);
    setCheck(null);
    setFile({ name: f.name, size: f.size });
    if (f.size > MAX_UPLOAD_BYTES) {
      setReadError(`${formatBytes(f.size)} is too large to upload from the browser (max ${formatBytes(MAX_UPLOAD_BYTES)}).`);
      return;
    }
    setReading(true);
    try {
      const text = await f.text();
      setCheck(checkJsonl(text, dataset.kind));
    } catch (err) {
      setReadError(`Couldn't read the file: ${errorMessage(err)}`);
    } finally {
      setReading(false);
    }
  };

  const example =
    dataset.kind === 'preference'
      ? '{"prompt": "…", "chosen": "a better answer", "rejected": "a worse answer"}'
      : '{"messages": [{"role": "system", "content": "…"}, {"role": "user", "content": "…"}, {"role": "assistant", "content": "…"}]}';

  const errors: string[] = [];
  if (readError) errors.push(readError);
  if (check && check.valid === 0 && check.total > 0) errors.push('No valid examples in this file.');

  return (
    <FormShell
      title="Upload JSONL"
      description={
        <>
          One JSON object per line (a JSON array works too). Format:
          <code className="lc-tr-code">{example}</code>
        </>
      }
      errors={errors}
      submitting={busy}
      canSubmit={!!file && !!check && check.valid > 0 && !readError}
      building={dataset.building}
      onClose={onClose}
      submitLabel={check ? `Upload ${check.valid.toLocaleString()} examples →` : 'Upload →'}
      onSubmit={async () => {
        if (!file || !check) return;
        setBusy(true);
        try {
          const ok = await useTraining.getState().uploadJsonl(dataset.id, file.name, check.text);
          if (ok) {
            useApp.getState().addToast('success', `Uploaded ${file.name}.`);
            onClose();
          }
        } finally {
          setBusy(false);
        }
      }}
    >
      <label
        htmlFor={inputId}
        className={clsx('lc-tr-drop is-wide', dragOver && 'is-over')}
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          const f = e.dataTransfer.files?.[0];
          if (f) void accept(f);
        }}
      >
        <input
          id={inputId}
          type="file"
          accept=".jsonl,.json,.txt,.ndjson,application/json,text/plain"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) void accept(f);
            e.target.value = '';
          }}
        />
        <span className="lc-eyebrow">{file ? file.name : 'Drop a .jsonl file or click to choose'}</span>
        {file && <span className="lc-tr-muted lc-mono">{formatBytes(file.size)}</span>}
        {reading && <span className="lc-tr-muted">Checking lines…</span>}
      </label>
      {check && (
        <div className="lc-tr-jsonlcheck is-wide" role="status">
          <span className="lc-mono">
            {check.valid.toLocaleString()} valid · {(check.total - check.valid).toLocaleString()} invalid of{' '}
            {check.total.toLocaleString()} lines
          </span>
          {check.errors.length > 0 && (
            <ul className="lc-tr-errors is-soft">
              {check.errors.slice(0, 6).map((e) => (
                <li key={e.line}>
                  Line {e.line}: {e.message}
                </li>
              ))}
            </ul>
          )}
          {check.valid > 0 && check.valid < check.total && (
            <span className="lc-tr-muted">Invalid lines are sent too; the server skips them and reports what it imported.</span>
          )}
        </div>
      )}
    </FormShell>
  );
}

// ───────────────────────────── manual ─────────────────────────────

function ManualForm({ dataset, onClose }: FormProps) {
  const ids = { a: useId(), b: useId(), c: useId() };
  const [a, setA] = useState('');
  const [b, setB] = useState('');
  const [c, setC] = useState('');
  const [added, setAdded] = useState(0);
  const [busy, setBusy] = useState(false);
  const pref = dataset.kind === 'preference';

  const example: ChatExample | PreferenceExample = pref
    ? { prompt: a.trim(), chosen: b.trim(), rejected: c.trim() }
    : {
        messages: [
          ...(c.trim() ? [{ role: 'system' as const, content: c.trim() }] : []),
          { role: 'user' as const, content: a.trim() },
          { role: 'assistant' as const, content: b.trim() },
        ],
      };
  const valid = pref
    ? validateExample(example, 'preference') === null
    : !!a.trim() && !!b.trim() && validateExample(example, 'chat') === null;

  return (
    <FormShell
      title="Manual"
      description={
        pref
          ? 'Write a prompt with a clearly better and a clearly worse answer.'
          : 'Write the answer exactly the way you want the model to answer — tone, length and format included.'
      }
      errors={[]}
      submitting={busy}
      canSubmit={valid}
      building={dataset.building}
      onClose={onClose}
      submitLabel="Add example →"
      extra={added > 0 ? <span className="lc-tr-muted lc-mono">{added} added</span> : undefined}
      onSubmit={async () => {
        setBusy(true);
        try {
          const ok = await useTraining.getState().addExamples(dataset.id, [example]);
          if (ok) {
            setAdded((n) => n + 1);
            setA('');
            setB('');
            if (pref) setC('');
          }
        } finally {
          setBusy(false);
        }
      }}
    >
      {!pref && (
        <Field label="System prompt (optional)" htmlFor={ids.c} className="is-wide">
          <textarea id={ids.c} className="lc-input" rows={2} value={c} onChange={(e) => setC(e.target.value)} />
        </Field>
      )}
      <Field label={pref ? 'Prompt' : 'User'} htmlFor={ids.a} className="is-wide">
        <textarea id={ids.a} className="lc-input" rows={3} value={a} onChange={(e) => setA(e.target.value)} />
      </Field>
      <Field label={pref ? 'Chosen answer' : 'Assistant'} htmlFor={ids.b} className="is-wide">
        <textarea id={ids.b} className="lc-input" rows={5} value={b} onChange={(e) => setB(e.target.value)} />
      </Field>
      {pref && (
        <Field label="Rejected answer" htmlFor={ids.c} className="is-wide">
          <textarea id={ids.c} className="lc-input" rows={4} value={c} onChange={(e) => setC(e.target.value)} />
        </Field>
      )}
    </FormShell>
  );
}
