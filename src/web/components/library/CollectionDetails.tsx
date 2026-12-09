import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import { clsx } from 'clsx';
import { MessageSquarePlus, Unlink, X } from 'lucide-react';
import {
  DEFAULT_WEB_PAGES,
  LIBRARY_INSTRUCTION_PRESETS,
  WEB_SCOPES,
  describeLibrarySource,
  type LibraryCollection,
  type LibraryDetails,
  type LibraryPiece,
  type LibrarySource,
  type WebScope,
} from '../../../shared/library';
import type { LibraryPassage, SessionSummary } from '../../../shared/protocol';
import { libraryApi } from '../../api/libraryApi';
import { api } from '../../api/rest';
import { formatBytes } from '../../lib/format';
import { useApp } from '../../state/store';

/**
 * Everything about one Library collection (RAG): what is in it, the vectors and disk space, which chats use it, how the
 * model should use it, and a "test a question" box that shows the exact text a chat model would get.
 */

type Tab = 'overview' | 'instructions' | 'test' | 'contents';

function message(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

const describeSource = describeLibrarySource;

export function CollectionDetails({ c, onChange }: { c: LibraryCollection; onChange: () => Promise<void> }) {
  const [tab, setTab] = useState<Tab>('overview');
  return (
    <div className="lc-lib-details">
      <div className="lc-lib-tabs" role="tablist" aria-label={`${c.name} details`}>
        {(
          [
            ['overview', 'Overview'],
            ['instructions', 'How the model uses it'],
            ['test', 'Test a question'],
            ['contents', 'Contents'],
          ] as const
        ).map(([id, label]) => (
          <button key={id} type="button" role="tab" aria-selected={tab === id} className={clsx('lc-lib-tab', tab === id && 'is-active')} onClick={() => setTab(id)}>
            {label}
          </button>
        ))}
      </div>
      {tab === 'overview' && <Overview c={c} onChange={onChange} />}
      {tab === 'instructions' && <Instructions c={c} onChange={onChange} />}
      {tab === 'test' && <TestQuestion c={c} />}
      {tab === 'contents' && <Contents c={c} />}
    </div>
  );
}

function Overview({ c, onChange }: { c: LibraryCollection; onChange: () => Promise<void> }) {
  const [sessions, setSessions] = useState<SessionSummary[] | null>(null);
  const [pick, setPick] = useState('');

  const load = useCallback(() => {
    api
      .listSessions({ includeChildren: false })
      .then(setSessions)
      .catch(() => setSessions([]));
  }, []);
  useEffect(load, [load]);

  const connected = useMemo(() => (sessions ?? []).filter((s) => s.libraryIds?.includes(c.id)), [sessions, c.id]);
  const others = useMemo(() => (sessions ?? []).filter((s) => !s.libraryIds?.includes(c.id)).slice(0, 50), [sessions, c.id]);

  const setLink = async (s: SessionSummary, on: boolean) => {
    const current = s.libraryIds ?? [];
    const next = on ? [...current, c.id] : current.filter((x) => x !== c.id);
    try {
      await api.updateSession(s.id, { settings: { libraryIds: next } });
      load();
    } catch (err) {
      useApp.getState().addToast('error', message(err));
    }
  };

  const newChat = async () => {
    const st = useApp.getState();
    st.setSection('chat');
    st.newSession();
    await useApp.getState().updateSessionSettings({ libraryIds: [c.id] });
  };

  const removeSource = async (i: number) => {
    if (!window.confirm(`Remove "${describeSource(c.sources[i])}" from ${c.name}? Its pieces are taken out of the index now. The files themselves are not touched.`)) return;
    try {
      await libraryApi.removeSource(c.id, i, c.sources[i]);
    } catch (err) {
      useApp.getState().addToast('error', message(err));
    }
    await onChange();
  };

  return (
    <div className="lc-lib-overview">
      <dl className="lc-lib-stats">
        <div>
          <dt>Items</dt>
          <dd>{c.items.toLocaleString()}</dd>
        </div>
        <div>
          <dt>Pieces (vectors)</dt>
          <dd>{c.chunks.toLocaleString()}</dd>
        </div>
        <div>
          <dt>Vector size</dt>
          <dd>{c.dims ? `${c.dims} numbers` : '—'}</dd>
        </div>
        <div>
          <dt>On disk</dt>
          <dd>{formatBytes(c.sizeBytes)}</dd>
        </div>
        <div>
          <dt>Embedding model</dt>
          <dd>{c.model}</dd>
        </div>
        <div>
          <dt>Last indexed</dt>
          <dd>{c.indexedAt ? new Date(c.indexedAt).toLocaleString() : 'never'}</dd>
        </div>
      </dl>

      <h3 className="lc-lib-h3">Sources</h3>
      <ul className="lc-lib-sources">
        {c.sources.map((s, i) => (
          <li key={`${i}-${describeSource(s)}`}>
            <span title={describeSource(s)}>{describeSource(s)}</span>
            {c.sources.length > 1 && (
              <button type="button" className="lc-icon-btn lc-icon-btn-xs" onClick={() => void removeSource(i)} aria-label={`Remove source ${describeSource(s)}`} title="Remove this source">
                <X size={12} aria-hidden />
              </button>
            )}
          </li>
        ))}
      </ul>
      <AddWebSource c={c} onChange={onChange} />

      <h3 className="lc-lib-h3">Chats that use it</h3>
      {sessions === null ? (
        <p className="lc-lib-text">Loading…</p>
      ) : connected.length === 0 ? (
        <p className="lc-lib-text">No chat uses this collection yet.</p>
      ) : (
        <ul className="lc-lib-chats">
          {connected.map((s) => (
            <li key={s.id}>
              <button type="button" className="lc-lib-link" onClick={() => void useApp.getState().selectSession(s.id)} title="Open this chat">
                {s.title || 'Untitled'}
              </button>
              <span className="lc-lib-meta">
                {s.mode === 'code' ? 'Code' : 'Chat'} · {s.messageCount} messages · {new Date(s.updatedAt).toLocaleDateString()}
              </span>
              <button type="button" className="lc-btn lc-btn-sm" onClick={() => void setLink(s, false)} title="Stop using this collection in that chat">
                <Unlink size={12} aria-hidden /> Disconnect
              </button>
            </li>
          ))}
        </ul>
      )}
      <div className="lc-lib-connect">
        <button type="button" className="lc-btn lc-btn-primary" onClick={() => void newChat()} disabled={c.chunks === 0}>
          <MessageSquarePlus size={14} aria-hidden /> New chat with this collection
        </button>
        {others.length > 0 && (
          <>
            <select value={pick} onChange={(e) => setPick(e.target.value)} aria-label="Pick a chat to connect">
              <option value="">Connect an existing chat…</option>
              {others.map((s) => (
                <option key={s.id} value={s.id}>
                  {(s.title || 'Untitled').slice(0, 60)} ({s.mode})
                </option>
              ))}
            </select>
            <button
              type="button"
              className="lc-btn"
              disabled={!pick}
              onClick={() => {
                const s = others.find((x) => x.id === pick);
                setPick('');
                if (s) void setLink(s, true);
              }}
            >
              Connect
            </button>
          </>
        )}
      </div>
    </div>
  );
}

function Instructions({ c, onChange }: { c: LibraryCollection; onChange: () => Promise<void> }) {
  const [text, setText] = useState(c.instructions);
  const [busy, setBusy] = useState(false);
  const dirty = text.trim() !== c.instructions.trim();
  const save = async () => {
    setBusy(true);
    try {
      await libraryApi.edit(c.id, { instructions: text });
      useApp.getState().addToast('success', `Saved. New messages in chats that use "${c.name}" follow these instructions.`);
      await onChange();
    } catch (err) {
      useApp.getState().addToast('error', message(err));
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="lc-lib-instructions">
      <p className="lc-lib-text">
        Tell the model what this collection is and how to use it. These instructions are sent with every passage from it, after the
        standard guidance (use the passages when relevant, cite them like [1], say so when they do not answer the question). Small local
        models follow short, direct sentences best.
      </p>
      <div className="lc-lib-presets">
        {LIBRARY_INSTRUCTION_PRESETS.map((p) => (
          <button key={p.label} type="button" className="lc-chip-option" onClick={() => setText((t) => (t.trim() ? `${t.trim()}\n${p.text}` : p.text))} title={p.text}>
            + {p.label}
          </button>
        ))}
      </div>
      <textarea
        className="lc-lib-textarea"
        value={text}
        onChange={(e) => setText(e.target.value)}
        maxLength={2000}
        rows={6}
        placeholder={`e.g. "These are the 2024 sales exports of our shop. Amounts are in SEK. Answer only from them."`}
        aria-label="Instructions for the model"
      />
      <div className="lc-lib-row-actions">
        <span className="lc-lib-meta">{text.length} / 2000</span>
        <button type="button" className="lc-btn lc-btn-primary" disabled={!dirty || busy} onClick={() => void save()}>
          Save instructions
        </button>
      </div>
    </div>
  );
}

function TestQuestion({ c }: { c: LibraryCollection }) {
  const [query, setQuery] = useState('');
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<{ passages: LibraryPassage[]; note: string | null; prompt: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const run = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      setResult(await libraryApi.preview(c.id, query));
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="lc-lib-test">
      <p className="lc-lib-text">Type a question the way you would in a chat. You'll see which passages it finds and the exact text the model gets. Nothing is sent to a model.</p>
      <form className="lc-lib-search" onSubmit={(e) => void run(e)}>
        <input className="lc-lib-input" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="e.g. What did Delta pay in February?" aria-label="Test question" />
        <button type="submit" className="lc-btn lc-btn-primary" disabled={busy || !query.trim() || c.chunks === 0}>
          {busy ? 'Searching…' : 'Test'}
        </button>
      </form>
      {error && <p className="lc-lib-error">{error}</p>}
      {result && (
        <>
          {result.note && <p className="lc-lib-warn">{result.note}</p>}
          {result.passages.length > 0 && (
            <ol className="lc-lib-hits">
              {result.passages.map((p) => (
                <li key={p.n} className="lc-lib-hit">
                  <div className="lc-lib-hit-head">
                    <span className="lc-lib-hit-ref">
                      [{p.n}] {p.ref}
                    </span>
                    {p.location && <span className="lc-lib-meta">{p.location}</span>}
                    <span className="lc-lib-score">{Math.round(p.score * 100)}%</span>
                  </div>
                </li>
              ))}
            </ol>
          )}
          <h3 className="lc-lib-h3">What the model receives</h3>
          <pre className="lc-lib-prompt">{result.prompt}</pre>
        </>
      )}
    </div>
  );
}

/** Adds a web address (e.g. API documentation) to an existing collection and reads it right away. */
function AddWebSource({ c, onChange }: { c: LibraryCollection; onChange: () => Promise<void> }) {
  const [url, setUrl] = useState('');
  const [scope, setScope] = useState<WebScope>('section');
  const [busy, setBusy] = useState(false);
  const add = async (e: FormEvent) => {
    e.preventDefault();
    let u = url.trim();
    if (!u) return;
    if (!/^[a-z][a-z0-9+.-]*:\/\//i.test(u)) u = `https://${u}`;
    setBusy(true);
    try {
      await libraryApi.addSources(c.id, [{ kind: 'web', url: u, scope, maxPages: scope === 'page' ? 1 : DEFAULT_WEB_PAGES }]);
      setUrl('');
      await libraryApi.update(c.id).catch((err: unknown) => useApp.getState().addToast('error', message(err)));
    } catch (err) {
      useApp.getState().addToast('error', message(err));
    } finally {
      setBusy(false);
      await onChange();
    }
  };
  return (
    <form className="lc-lib-connect" onSubmit={(e) => void add(e)}>
      <input className="lc-lib-input" value={url} onChange={(e) => setUrl(e.target.value)} placeholder="Add a web address, e.g. https://docs.example.com/api/" aria-label="Add a web address" />
      <select className="lc-lib-input" value={scope} onChange={(e) => setScope(e.target.value as WebScope)} aria-label="How much to read">
        {WEB_SCOPES.map((x) => (
          <option key={x.id} value={x.id}>
            {x.label}
          </option>
        ))}
      </select>
      <button type="submit" className="lc-btn" disabled={busy || !url.trim() || c.status === 'indexing'}>
        {busy ? 'Adding…' : 'Add and read'}
      </button>
    </form>
  );
}

function Contents({ c }: { c: LibraryCollection }) {
  const [details, setDetails] = useState<LibraryDetails | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  const [pieces, setPieces] = useState<LibraryPiece[] | null>(null);
  const [piecesError, setPiecesError] = useState<string | null>(null);
  const [filter, setFilter] = useState('');
  // the item whose pieces were asked for last: a slow answer for another item is ignored
  const wanted = useRef<string | null>(null);

  useEffect(() => {
    libraryApi.details(c.id).then(setDetails, (err: unknown) => setError(message(err)));
  }, [c.id, c.chunks]);

  const show = async (key: string) => {
    if (open === key) {
      setOpen(null);
      return;
    }
    setOpen(key);
    setPieces(null);
    setPiecesError(null);
    wanted.current = key;
    try {
      const got = await libraryApi.pieces(c.id, key);
      if (wanted.current === key) setPieces(got);
    } catch (err) {
      if (wanted.current === key) setPiecesError(message(err));
    }
  };

  if (error) return <p className="lc-lib-error">{error}</p>;
  if (!details) return <p className="lc-lib-text">Loading…</p>;
  if (details.items.length === 0) return <p className="lc-lib-text">Nothing is indexed yet. Click Update to read the sources.</p>;
  const shown = details.items.filter((it) => !filter || it.ref.toLowerCase().includes(filter.toLowerCase()));
  return (
    <div className="lc-lib-contents">
      <input className="lc-lib-input" value={filter} onChange={(e) => setFilter(e.target.value)} placeholder="Filter by name" aria-label="Filter items" />
      <p className="lc-lib-meta">
        {shown.length.toLocaleString()} of {details.items.length.toLocaleString()} items{details.truncated ? ' (the list is cut at 2,000)' : ''}. Click one to see its pieces.
      </p>
      <ul className="lc-lib-items">
        {shown.slice(0, 500).map((it) => (
          <li key={it.key}>
            <button type="button" className="lc-lib-item" onClick={() => void show(it.key)} aria-expanded={open === it.key}>
              <span className="lc-lib-item-ref" title={it.ref}>
                {it.ref}
              </span>
              <span className="lc-lib-meta">
                {it.pieces} piece{it.pieces === 1 ? '' : 's'} · {it.chars.toLocaleString()} characters
              </span>
            </button>
            {open === it.key && (
              <div className="lc-lib-pieces">
                {piecesError ? (
                  <p className="lc-lib-error">{piecesError}</p>
                ) : pieces === null ? (
                  <p className="lc-lib-text">Loading…</p>
                ) : (
                  pieces.map((p, i) => (
                    <div key={i} className="lc-lib-piece">
                      <div className="lc-lib-meta">
                        Piece {i + 1}
                        {p.location ? ` · ${p.location}` : ''}
                      </div>
                      <pre className="lc-lib-hit-text">{p.text}</pre>
                    </div>
                  ))
                )}
              </div>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}
