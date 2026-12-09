import { useCallback, useEffect, useState, type FormEvent } from 'react';
import { clsx } from 'clsx';
import { ChevronDown, Database, FolderPlus, Globe, Play, Search, Square, Trash2 } from 'lucide-react';
import { formatBytes } from '../../lib/format';
import { CollectionDetails } from './CollectionDetails';
import {
  DEFAULT_WEB_PAGES,
  MAX_WEB_PAGES,
  WEB_SCOPES,
  describeLibrarySource,
  type LibraryCollection,
  type LibraryHit,
  type LibraryModelStatus,
  type LibrarySource,
  type WebScope,
} from '../../../shared/library';
import type { DatasetInfo } from '../../../shared/training';
import { libraryApi } from '../../api/libraryApi';
import { trainingApi } from '../../api/trainingApi';
import { useApp } from '../../state/store';
import '../../styles/library.css';

/**
 * Library: the user's own text (folders, chats, training datasets) in a local vector database, searchable by meaning.
 * Embeddings come from a local Ollama model; nothing leaves the PC. Code sessions search it with `search_library`.
 */

const POLL_MS = 1500;

function message(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

export default function LibraryView() {
  const [model, setModel] = useState<LibraryModelStatus | null>(null);
  const [collections, setCollections] = useState<LibraryCollection[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const [m, c] = await Promise.all([libraryApi.model(), libraryApi.list()]);
      setModel(m);
      setCollections(c);
      setError(null);
    } catch (err) {
      setError(message(err));
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  // Follow updates and the model download while they run.
  const busy = (model?.pulling ?? null) !== null || (collections ?? []).some((c) => c.status === 'indexing');
  useEffect(() => {
    if (!busy) return;
    const t = window.setInterval(() => void refresh(), POLL_MS);
    return () => window.clearInterval(t);
  }, [busy, refresh]);

  const ready = Boolean(model?.installed);

  return (
    <div className="lc-lib">
      <header className="lc-lib-head">
        <h1 className="lc-lib-title">Library</h1>
        <p className="lc-lib-lede">
          Your RAG builder: turn folders of documents (PDF, Word, Excel, text, code), web pages such as API documentation, your chats and your training datasets into a local
          vector database, searchable by meaning. Connect a collection to a chat with the <strong>Library</strong> button under the message
          box, and answers use and cite your own material. Code sessions can search it too. Everything is stored and searched on this PC.
        </p>
      </header>

      {error && (
        <p className="lc-lib-error" role="alert">
          {error}
        </p>
      )}

      {model && !ready && <ModelCard model={model} onChange={refresh} />}

      {ready && collections && collections.some((c) => c.chunks > 0) && <SearchPanel />}

      <section className="lc-lib-panel" aria-labelledby="lib-collections">
        <h2 id="lib-collections" className="lc-lib-h2">
          Collections
        </h2>
        {collections === null ? (
          <p className="lc-lib-text">Loading…</p>
        ) : collections.length === 0 ? (
          <p className="lc-lib-text">No collections yet. Create one below: pick a folder, your chats, or a dataset.</p>
        ) : (
          <ul className="lc-lib-list">
            {collections.map((c) => (
              <CollectionRow key={c.id} c={c} canUpdate={ready && !collections.some((x) => x.status === 'indexing')} onChange={refresh} />
            ))}
          </ul>
        )}
      </section>

      <NewCollection ready={ready} onCreated={refresh} />
    </div>
  );
}

function ModelCard({ model, onChange }: { model: LibraryModelStatus; onChange: () => Promise<void> }) {
  const [starting, setStarting] = useState(false);
  const install = async () => {
    setStarting(true);
    try {
      await libraryApi.installModel();
      await onChange();
    } catch (err) {
      useApp.getState().addToast('error', message(err));
    } finally {
      setStarting(false);
    }
  };
  return (
    <section className="lc-lib-panel lc-lib-model" aria-labelledby="lib-model">
      <h2 id="lib-model" className="lc-lib-h2">
        One-time setup: the embedding model
      </h2>
      {!model.ollamaRunning ? (
        <p className="lc-lib-text">Ollama is not running. Start it (see This PC), then come back here.</p>
      ) : (
        <>
          <p className="lc-lib-text">
            The Library turns text into numbers with <code>{model.model}</code>, a small model that runs through Ollama on this PC. It is
            downloaded once (about {model.sizeMb} MB).
          </p>
          {model.pulling !== null ? (
            <Progress label="Downloading" fraction={model.pulling} />
          ) : (
            <button type="button" className="lc-btn lc-btn-primary" onClick={() => void install()} disabled={starting}>
              Download {model.model} (about {model.sizeMb} MB)
            </button>
          )}
          {model.error && <p className="lc-lib-error">{model.error}</p>}
        </>
      )}
    </section>
  );
}

function SearchPanel() {
  const [query, setQuery] = useState('');
  const [hits, setHits] = useState<LibraryHit[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const search = async (e: FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    setBusy(true);
    try {
      setHits(await libraryApi.search(query.trim()));
      setError(null);
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy(false);
    }
  };
  return (
    <section className="lc-lib-panel" aria-labelledby="lib-search">
      <h2 id="lib-search" className="lc-lib-h2">
        Search
      </h2>
      <form className="lc-lib-search" onSubmit={(e) => void search(e)} role="search">
        <input
          className="lc-lib-input"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Ask in plain words, e.g. how do we handle refunds?"
          aria-label="Search the Library"
        />
        <button type="submit" className="lc-btn lc-btn-primary" disabled={busy || !query.trim()}>
          <Search size={14} aria-hidden="true" /> Search
        </button>
      </form>
      {error && <p className="lc-lib-error">{error}</p>}
      {hits && hits.length === 0 && <p className="lc-lib-text">No matches.</p>}
      {hits && hits.length > 0 && (
        <ol className="lc-lib-hits">
          {hits.map((h, i) => (
            <li key={`${h.collectionId}-${h.ref}-${h.location}-${i}`} className="lc-lib-hit">
              <div className="lc-lib-hit-head">
                <span className="lc-lib-hit-ref">{h.ref}</span>
                {h.location && <span className="lc-lib-meta">{h.location}</span>}
                <span className="lc-lib-meta">{h.collectionName}</span>
                <span className="lc-lib-score" title="How close in meaning (higher is closer)">
                  {Math.round(h.score * 100)}%
                </span>
              </div>
              <pre className="lc-lib-hit-text">{h.text}</pre>
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}

const describeSource = describeLibrarySource;

function CollectionRow({ c, canUpdate, onChange }: { c: LibraryCollection; canUpdate: boolean; onChange: () => Promise<void> }) {
  const act = async (fn: () => Promise<unknown>) => {
    try {
      await fn();
    } catch (err) {
      useApp.getState().addToast('error', message(err));
    }
    await onChange();
  };
  const indexing = c.status === 'indexing';
  const [open, setOpen] = useState(false);
  return (
    <li className="lc-lib-row lc-lib-row-wrap" data-status={c.status}>
      <div className="lc-lib-row-main">
        <div className="lc-lib-row-title">
          <Database size={14} aria-hidden="true" />
          <span>{c.name}</span>
        </div>
        <div className="lc-lib-meta">{c.sources.map(describeSource).join(' · ')}</div>
        <div className="lc-lib-meta">
          {c.status === 'empty'
            ? 'Not indexed yet'
            : `${c.items} item${c.items === 1 ? '' : 's'}, ${c.chunks} piece${c.chunks === 1 ? '' : 's'} · ${formatBytes(c.sizeBytes)}${c.indexedAt ? ` · updated ${new Date(c.indexedAt).toLocaleString()}` : ''}`}
          {c.instructions ? ' · has instructions' : ''}
        </div>
        {indexing && c.progress && <Progress label={c.progress.phase} fraction={c.progress.total ? c.progress.done / c.progress.total : null} detail={`${c.progress.done} of ${c.progress.total}`} />}
        {c.error && <p className="lc-lib-warn">{c.error}</p>}
        {c.notes.length > 0 && (
          <ul className="lc-lib-notes">
            {c.notes.map((n) => (
              <li key={n}>{n}</li>
            ))}
          </ul>
        )}
      </div>
      <div className="lc-lib-row-actions">
        <button type="button" className="lc-btn" onClick={() => setOpen((v) => !v)} aria-expanded={open} title="Contents, connected chats, instructions and a test">
          <ChevronDown size={12} aria-hidden="true" style={{ transform: open ? 'rotate(180deg)' : undefined }} /> {open ? 'Close' : 'Open'}
        </button>
        {indexing ? (
          <button type="button" className="lc-btn" onClick={() => void act(() => libraryApi.stop(c.id))}>
            <Square size={12} aria-hidden="true" /> Stop
          </button>
        ) : (
          <button type="button" className="lc-btn" disabled={!canUpdate} onClick={() => void act(() => libraryApi.update(c.id))} title="Index new and changed items">
            <Play size={12} aria-hidden="true" /> Update
          </button>
        )}
        <button
          type="button"
          className="lc-btn lc-lib-danger"
          aria-label={`Delete collection ${c.name}`}
          onClick={() => {
            if (window.confirm(`Delete the collection "${c.name}" and its vectors (${formatBytes(c.sizeBytes)})? Your files, chats and datasets are not touched; only the index is removed, and chats that use it stop getting passages from it.`)) {
              void act(() => libraryApi.remove(c.id));
            }
          }}
        >
          <Trash2 size={12} aria-hidden="true" />
        </button>
      </div>
      {open && <CollectionDetails c={c} onChange={onChange} />}
    </li>
  );
}

function Progress({ label, fraction, detail }: { label: string; fraction: number | null; detail?: string }) {
  const pct = fraction === null ? null : Math.round(Math.max(0, Math.min(1, fraction)) * 100);
  return (
    <div className="lc-lib-progress">
      <div className="lc-lib-meta">
        {label}
        {pct !== null ? ` · ${pct}%` : ''}
        {detail ? ` · ${detail}` : ''}
      </div>
      <div className="lc-lib-bar" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct ?? undefined} aria-label={label}>
        <div className={clsx('lc-lib-bar-fill', pct === null && 'is-indeterminate')} style={{ width: pct === null ? undefined : `${pct}%` }} />
      </div>
    </div>
  );
}

function NewCollection({ ready, onCreated }: { ready: boolean; onCreated: () => Promise<void> }) {
  const [name, setName] = useState('');
  const [folders, setFolders] = useState<string[]>([]);
  const [folderInput, setFolderInput] = useState('');
  const [sessions, setSessions] = useState(false);
  const [webSources, setWebSources] = useState<Extract<LibrarySource, { kind: 'web' }>[]>([]);
  const [webUrl, setWebUrl] = useState('');
  const [webScope, setWebScope] = useState<WebScope>('section');
  const [webPages, setWebPages] = useState(DEFAULT_WEB_PAGES);
  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [picked, setPicked] = useState<Record<string, boolean>>({});
  const [maxExamples, setMaxExamples] = useState(20000);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    trainingApi
      .listDatasets()
      .then(setDatasets)
      .catch(() => setDatasets([]));
  }, []);

  const desktop = typeof window !== 'undefined' ? window.localClaudeDesktop : undefined;
  const addFolder = async () => {
    if (desktop) {
      const p = await desktop.pickFolder().catch(() => null);
      if (p && !folders.includes(p)) setFolders([...folders, p]);
      return;
    }
    const p = folderInput.trim();
    if (p && !folders.includes(p)) setFolders([...folders, p]);
    setFolderInput('');
  };

  const addWeb = () => {
    let url = webUrl.trim();
    if (!url) return;
    if (!/^[a-z][a-z0-9+.-]*:\/\//i.test(url)) url = `https://${url}`;
    if (!webSources.some((w) => w.url === url)) setWebSources([...webSources, { kind: 'web', url, scope: webScope, maxPages: webScope === 'page' ? 1 : webPages }]);
    setWebUrl('');
    if (!name.trim()) {
      try {
        setName(new URL(url).hostname.replace(/^www\./, ''));
      } catch {
        /* the server explains a bad address */
      }
    }
  };

  const sources: LibrarySource[] = [
    ...folders.map((path): LibrarySource => ({ kind: 'folder', path })),
    ...webSources,
    ...(sessions ? [{ kind: 'sessions' } as LibrarySource] : []),
    ...datasets.filter((d) => picked[d.id]).map((d): LibrarySource => ({ kind: 'dataset', datasetId: d.id, maxExamples })),
  ];

  const create = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    try {
      const c = await libraryApi.create(name.trim(), sources);
      if (ready) await libraryApi.update(c.id);
      setName('');
      setFolders([]);
      setWebSources([]);
      setSessions(false);
      setPicked({});
      setError(null);
      await onCreated();
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="lc-lib-panel" aria-labelledby="lib-new">
      <h2 id="lib-new" className="lc-lib-h2">
        New collection
      </h2>
      <form className="lc-lib-form" onSubmit={(e) => void create(e)}>
        <label className="lc-lib-field">
          <span>Name</span>
          <input className="lc-lib-input" value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Work notes" maxLength={80} />
        </label>

        <fieldset className="lc-lib-field">
          <legend>Folders</legend>
          {folders.length > 0 && (
            <ul className="lc-lib-chips">
              {folders.map((f) => (
                <li key={f} className="lc-lib-chip">
                  <span>{f}</span>
                  <button type="button" aria-label={`Remove ${f}`} onClick={() => setFolders(folders.filter((x) => x !== f))}>
                    ×
                  </button>
                </li>
              ))}
            </ul>
          )}
          <div className="lc-lib-search">
            {!desktop && (
              <input
                className="lc-lib-input"
                value={folderInput}
                onChange={(e) => setFolderInput(e.target.value)}
                placeholder="Full folder path, e.g. C:\Users\you\Documents\notes"
                aria-label="Folder path"
              />
            )}
            <button type="button" className="lc-btn" onClick={() => void addFolder()} disabled={!desktop && !folderInput.trim()}>
              <FolderPlus size={14} aria-hidden="true" /> {desktop ? 'Add a folder…' : 'Add'}
            </button>
          </div>
          <p className="lc-lib-hint">Text and code files up to 1 MB, PDF, Word and Excel files up to 50 MB (tables are read row by row). Build folders like node_modules are skipped. To clean a single file first, use Clean data.</p>
        </fieldset>

        <fieldset className="lc-lib-field">
          <legend>Web pages</legend>
          {webSources.length > 0 && (
            <ul className="lc-lib-chips">
              {webSources.map((w) => (
                <li key={w.url} className="lc-lib-chip">
                  <span>{describeLibrarySource(w)}</span>
                  <button type="button" aria-label={`Remove ${w.url}`} onClick={() => setWebSources(webSources.filter((x) => x.url !== w.url))}>
                    ×
                  </button>
                </li>
              ))}
            </ul>
          )}
          <div className="lc-lib-search lc-lib-web">
            <input
              className="lc-lib-input"
              value={webUrl}
              onChange={(e) => setWebUrl(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  e.preventDefault();
                  addWeb();
                }
              }}
              placeholder="https://docs.example.com/api/"
              aria-label="Web address"
            />
            <select className="lc-lib-input lc-lib-select" value={webScope} onChange={(e) => setWebScope(e.target.value as WebScope)} aria-label="How much to read" title={WEB_SCOPES.find((x) => x.id === webScope)?.hint}>
              {WEB_SCOPES.map((x) => (
                <option key={x.id} value={x.id}>
                  {x.label}
                </option>
              ))}
            </select>
            {webScope !== 'page' && (
              <label className="lc-lib-inline">
                <span>up to</span>
                <input
                  type="number"
                  className="lc-lib-input lc-lib-number"
                  min={1}
                  max={MAX_WEB_PAGES}
                  value={webPages}
                  onChange={(e) => setWebPages(Math.max(1, Math.min(MAX_WEB_PAGES, Math.floor(Number(e.target.value) || 1))))}
                  aria-label="Page limit"
                />
                <span>pages</span>
              </label>
            )}
            <button type="button" className="lc-btn" onClick={addWeb} disabled={!webUrl.trim()}>
              <Globe size={14} aria-hidden="true" /> Add
            </button>
          </div>
          <p className="lc-lib-hint">
            Documentation, API references, guides: Somnus reads the page{webScope === 'page' ? '' : ' and the pages it links to'} as clean text (headings, code examples and tables kept,
            menus dropped), one page at a time, and follows the site's robots.txt. Pages that need a login, or only show text after JavaScript runs, cannot be read.
            Update reads them again for the latest version.
          </p>
        </fieldset>

        <label className="lc-lib-check">
          <input type="checkbox" checked={sessions} onChange={(e) => setSessions(e.target.checked)} />
          <span>My chats and sessions</span>
        </label>

        {datasets.length > 0 && (
          <fieldset className="lc-lib-field">
            <legend>Training datasets</legend>
            {datasets.map((d) => (
              <label key={d.id} className="lc-lib-check">
                <input type="checkbox" checked={Boolean(picked[d.id])} onChange={(e) => setPicked({ ...picked, [d.id]: e.target.checked })} />
                <span>
                  {d.name} <span className="lc-lib-meta">({d.examples.toLocaleString()} examples)</span>
                </span>
              </label>
            ))}
            <label className="lc-lib-inline">
              <span>Index at most</span>
              <input
                type="number"
                className="lc-lib-input lc-lib-number"
                min={100}
                step={100}
                value={maxExamples}
                onChange={(e) => setMaxExamples(Math.max(100, Math.floor(Number(e.target.value) || 100)))}
              />
              <span>examples per dataset</span>
            </label>
          </fieldset>
        )}

        {error && <p className="lc-lib-error">{error}</p>}
        <div>
          <button type="submit" className="lc-btn lc-btn-primary" disabled={busy || !name.trim() || sources.length === 0}>
            {ready ? 'Create and index' : 'Create (index after the model is installed)'}
          </button>
        </div>
      </form>
    </section>
  );
}
