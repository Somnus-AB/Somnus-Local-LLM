import { useCallback, useEffect, useMemo, useState } from 'react';
import { clsx } from 'clsx';
import { BookOpen, Brain, Check, Database, FileSpreadsheet, HardDrive, MessageSquare, Trash2 } from 'lucide-react';
import type { CleanSummary } from '../../../shared/clean';
import { describeLibrarySource, type LibraryCollection } from '../../../shared/library';
import type { SessionSummary } from '../../../shared/protocol';
import { cleanApi } from '../../api/cleanApi';
import { knowledgeApi, type KnowledgeCard } from '../../api/knowledgeApi';
import { libraryApi } from '../../api/libraryApi';
import { api, request } from '../../api/rest';
import { formatBytes } from '../../lib/format';
import { useApp } from '../../state/store';
import '../../styles/data.css';

/**
 * Saved data: everything Somnus keeps on this PC in one place: chats and sessions, Library (RAG) collections, cleaned
 * files, memory (knowledge cards) and the disk space of each kind, with open and delete actions.
 */

type Tab = 'chats' | 'library' | 'clean' | 'memory' | 'storage';

interface StorageArea {
  key: string;
  label: string;
  description: string;
  bytes: number;
  files: number;
  partial: boolean;
}

function message(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function when(ts: number | string): string {
  const d = new Date(ts);
  return Number.isNaN(d.getTime()) ? '' : d.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' });
}

export default function DataView() {
  const [tab, setTab] = useState<Tab>('chats');
  const tabs: { id: Tab; label: string; icon: typeof MessageSquare }[] = [
    { id: 'chats', label: 'Chats and sessions', icon: MessageSquare },
    { id: 'library', label: 'Library (RAG)', icon: BookOpen },
    { id: 'clean', label: 'Cleaned files', icon: FileSpreadsheet },
    { id: 'memory', label: 'Memory', icon: Brain },
    { id: 'storage', label: 'Disk space', icon: HardDrive },
  ];
  return (
    <div className="lc-data">
      <header className="lc-data-head">
        <h1 className="lc-data-title">Saved data</h1>
        <p className="lc-data-lede">
          Everything Somnus keeps on this PC: your chats, Library collections and their vectors, cleaned files and the memory the models built.
          Open anything, or delete what you no longer need. Deleting here cannot be undone.
        </p>
      </header>
      <nav className="lc-data-tabs" role="tablist">
        {tabs.map(({ id, label, icon: Icon }) => (
          <button key={id} type="button" role="tab" aria-selected={tab === id} className={clsx('lc-data-tab', tab === id && 'is-active')} onClick={() => setTab(id)}>
            <Icon size={14} aria-hidden /> {label}
          </button>
        ))}
      </nav>
      {tab === 'chats' && <ChatsTab />}
      {tab === 'library' && <LibraryTab />}
      {tab === 'clean' && <CleanTab />}
      {tab === 'memory' && <MemoryTab />}
      {tab === 'storage' && <StorageTab />}
    </div>
  );
}

// ───────────────────────────── chats ─────────────────────────────

function ChatsTab() {
  const [sessions, setSessions] = useState<SessionSummary[] | null>(null);
  const [collections, setCollections] = useState<LibraryCollection[]>([]);
  const [query, setQuery] = useState('');
  const [mode, setMode] = useState<'all' | 'chat' | 'code'>('all');
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const [s, c] = await Promise.all([api.listSessions({ includeChildren: false }), libraryApi.list().catch(() => [])]);
      setSessions(s);
      setCollections(c);
      setError(null);
    } catch (err) {
      setError(message(err));
    }
  }, []);
  useEffect(() => {
    void load();
  }, [load]);

  const names = useMemo(() => new Map(collections.map((c) => [c.id, c.name])), [collections]);
  const shown = useMemo(() => {
    const q = query.trim().toLowerCase();
    return (sessions ?? []).filter((s) => (mode === 'all' || s.mode === mode) && (!q || s.title.toLowerCase().includes(q) || s.model.toLowerCase().includes(q)));
  }, [sessions, query, mode]);

  const toggle = (id: string) =>
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  const allShown = shown.length > 0 && shown.every((s) => selected.has(s.id));

  const removeSelected = async () => {
    const ids = shown.filter((s) => selected.has(s.id)).map((s) => s.id);
    if (ids.length === 0) return;
    if (!window.confirm(`Delete ${ids.length} chat${ids.length === 1 ? '' : 's'} and all their messages? This cannot be undone.`)) return;
    setBusy(true);
    // deleteSession reports its own errors (a toast) and never throws: count what is still there afterwards
    for (const id of ids) await useApp.getState().deleteSession(id);
    const left = new Set(useApp.getState().sessions.map((s) => s.id));
    const failed = ids.filter((id) => left.has(id)).length;
    setBusy(false);
    setSelected(new Set());
    if (failed) useApp.getState().addToast('error', `${failed} could not be deleted (a run may still be active).`);
    await load();
  };

  if (error) return <p className="lc-data-error">{error}</p>;
  if (!sessions) return <p className="lc-data-muted">Loading…</p>;
  return (
    <section className="lc-data-panel">
      <div className="lc-data-toolbar">
        <input className="lc-data-input" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search by title or model" aria-label="Search chats" />
        <select className="lc-data-select" value={mode} onChange={(e) => setMode(e.target.value as typeof mode)} aria-label="Kind">
          <option value="all">Chat and Code</option>
          <option value="chat">Chat only</option>
          <option value="code">Code only</option>
        </select>
        <span className="lc-data-spacer" />
        <button type="button" className="lc-btn lc-lib-danger" disabled={busy || !shown.some((s) => selected.has(s.id))} onClick={() => void removeSelected()}>
          <Trash2 size={13} aria-hidden /> Delete selected
        </button>
      </div>
      <p className="lc-data-muted">
        {shown.length} of {sessions.length} chats and sessions.
      </p>
      {shown.length > 0 && (
        <div className="lc-data-table-wrap">
          <table className="lc-data-table">
            <thead>
              <tr>
                <th>
                  <input
                    type="checkbox"
                    checked={allShown}
                    onChange={() => setSelected(allShown ? new Set() : new Set(shown.map((s) => s.id)))}
                    aria-label="Select all shown"
                  />
                </th>
                <th>Title</th>
                <th>Kind</th>
                <th>Model</th>
                <th>Messages</th>
                <th>Library</th>
                <th>Last used</th>
              </tr>
            </thead>
            <tbody>
              {shown.map((s) => (
                <tr key={s.id} className={clsx(selected.has(s.id) && 'is-selected')}>
                  <td>
                    <input type="checkbox" checked={selected.has(s.id)} onChange={() => toggle(s.id)} aria-label={`Select ${s.title}`} />
                  </td>
                  <td>
                    <button type="button" className="lc-lib-link" onClick={() => void useApp.getState().selectSession(s.id)} title="Open">
                      {s.title || 'Untitled'}
                    </button>
                    {s.workspace && <div className="lc-data-sub">{s.workspace}</div>}
                  </td>
                  <td>{s.mode === 'code' ? 'Code' : 'Chat'}</td>
                  <td className="lc-data-mono">{s.model || '—'}</td>
                  <td>{s.messageCount}</td>
                  <td>{s.libraryIds?.length ? s.libraryIds.map((id) => names.get(id) ?? 'deleted collection').join(', ') : '—'}</td>
                  <td>{when(s.updatedAt)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

// ───────────────────────────── library ─────────────────────────────

function LibraryTab() {
  const [collections, setCollections] = useState<LibraryCollection[] | null>(null);
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [error, setError] = useState<string | null>(null);
  const load = useCallback(async () => {
    try {
      const [c, s] = await Promise.all([libraryApi.list(), api.listSessions({ includeChildren: false }).catch(() => [])]);
      setCollections(c);
      setSessions(s);
      setError(null);
    } catch (err) {
      setError(message(err));
    }
  }, []);
  useEffect(() => {
    void load();
  }, [load]);

  const remove = async (c: LibraryCollection) => {
    if (!window.confirm(`Delete the collection "${c.name}" and its vectors (${formatBytes(c.sizeBytes)})? The original files are not touched.`)) return;
    try {
      await libraryApi.remove(c.id);
    } catch (err) {
      useApp.getState().addToast('error', message(err));
    }
    await load();
  };

  if (error) return <p className="lc-data-error">{error}</p>;
  if (!collections) return <p className="lc-data-muted">Loading…</p>;
  const total = collections.reduce((n, c) => n + c.sizeBytes, 0);
  return (
    <section className="lc-data-panel">
      <div className="lc-data-toolbar">
        <span className="lc-data-muted">
          {collections.length} collection{collections.length === 1 ? '' : 's'} · {countLabel(collections.reduce((n, c) => n + c.chunks, 0), 'vector')} ·{' '}
          {formatBytes(total)}
        </span>
        <span className="lc-data-spacer" />
        <button type="button" className="lc-btn" onClick={() => useApp.getState().setSection('library')}>
          <Database size={13} aria-hidden /> Open the Library
        </button>
      </div>
      {collections.length === 0 ? (
        <p className="lc-data-muted">No collections. Build one on the Library page or from Clean data.</p>
      ) : (
        <div className="lc-data-table-wrap">
          <table className="lc-data-table">
            <thead>
              <tr>
                <th>Collection</th>
                <th>Items</th>
                <th>Vectors</th>
                <th>Size</th>
                <th>Used by</th>
                <th>Instructions</th>
                <th>Indexed</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {collections.map((c) => {
                const users = sessions.filter((s) => s.libraryIds?.includes(c.id));
                return (
                  <tr key={c.id}>
                    <td>
                      {c.name}
                      <div className="lc-data-sub">{c.sources.map(describeLibrarySource).join(' · ')}</div>
                    </td>
                    <td>{c.items.toLocaleString()}</td>
                    <td>
                      {c.chunks.toLocaleString()}
                      {c.dims ? <div className="lc-data-sub">{c.dims} numbers each</div> : null}
                    </td>
                    <td>{formatBytes(c.sizeBytes)}</td>
                    <td title={users.map((u) => u.title).join('\n')}>{users.length ? `${users.length} chat${users.length === 1 ? '' : 's'}` : '—'}</td>
                    <td>{c.instructions ? <Check size={14} aria-label="yes" /> : '—'}</td>
                    <td>{c.indexedAt ? when(c.indexedAt) : 'never'}</td>
                    <td>
                      <button type="button" className="lc-icon-btn lc-icon-btn-xs" onClick={() => void remove(c)} aria-label={`Delete ${c.name}`} title="Delete the collection and its vectors">
                        <Trash2 size={13} aria-hidden />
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
  );
}

// ───────────────────────────── cleaned files ─────────────────────────────

function CleanTab() {
  const [items, setItems] = useState<CleanSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const load = useCallback(async () => {
    try {
      setItems(await cleanApi.list());
      setError(null);
    } catch (err) {
      setError(message(err));
    }
  }, []);
  useEffect(() => {
    void load();
  }, [load]);
  const remove = async (c: CleanSummary) => {
    if (!window.confirm(`Delete the cleaned result of ${c.fileName}? A Library collection made from it keeps its vectors until you update or delete it.`)) return;
    try {
      await cleanApi.remove(c.id);
    } catch (err) {
      useApp.getState().addToast('error', message(err));
    }
    await load();
  };
  if (error) return <p className="lc-data-error">{error}</p>;
  if (!items) return <p className="lc-data-muted">Loading…</p>;
  return (
    <section className="lc-data-panel">
      <div className="lc-data-toolbar">
        <span className="lc-data-muted">{items.length} cleaned file{items.length === 1 ? '' : 's'}</span>
        <span className="lc-data-spacer" />
        <button type="button" className="lc-btn" onClick={() => useApp.getState().setSection('clean')}>
          <FileSpreadsheet size={13} aria-hidden /> Open Clean data
        </button>
      </div>
      {items.length === 0 ? (
        <p className="lc-data-muted">Nothing cleaned yet.</p>
      ) : (
        <div className="lc-data-table-wrap">
          <table className="lc-data-table">
            <thead>
              <tr>
                <th>File</th>
                <th>Kind</th>
                <th>Tables</th>
                <th>Text</th>
                <th>Original size</th>
                <th>Cleaned</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {items.map((c) => (
                <tr key={c.id}>
                  <td>{c.fileName}</td>
                  <td>{c.fileKind}</td>
                  <td>{c.tables.length ? c.tables.map((t) => `${t.rows}×${t.columns}`).join(', ') : '—'}</td>
                  <td>{c.textChars ? `${c.textChars.toLocaleString()} chars` : '—'}</td>
                  <td>{formatBytes(c.sizeBytes)}</td>
                  <td>{when(c.createdAt)}</td>
                  <td>
                    <button type="button" className="lc-icon-btn lc-icon-btn-xs" onClick={() => void remove(c)} aria-label={`Delete ${c.fileName}`}>
                      <Trash2 size={13} aria-hidden />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

// ───────────────────────────── memory ─────────────────────────────

function MemoryTab() {
  const [cards, setCards] = useState<KnowledgeCard[] | null>(null);
  const [inbox, setInbox] = useState<KnowledgeCard[]>([]);
  const [query, setQuery] = useState('');
  const [open, setOpen] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const load = useCallback(async () => {
    try {
      const [c, i] = await Promise.all([knowledgeApi.cards('', null), knowledgeApi.inbox()]);
      setCards(c.cards);
      setInbox(i.cards);
      useApp.getState().setKnowledgeInbox(i.cards.length);
      setError(null);
    } catch (err) {
      setError(message(err));
    }
  }, []);
  useEffect(() => {
    void load();
  }, [load]);

  const act = async (fn: () => Promise<unknown>) => {
    try {
      await fn();
    } catch (err) {
      useApp.getState().addToast('error', message(err));
    }
    await load();
  };

  if (error) return <p className="lc-data-error">{error}</p>;
  if (!cards) return <p className="lc-data-muted">Loading…</p>;
  const q = query.trim().toLowerCase();
  const match = (c: KnowledgeCard) => !q || c.title.toLowerCase().includes(q) || c.body.toLowerCase().includes(q) || c.tags.some((t) => t.toLowerCase().includes(q));
  const renderCard = (c: KnowledgeCard, isInbox: boolean) => (
    <li key={c.id} className="lc-data-card">
      <button type="button" className="lc-data-card-head" onClick={() => setOpen(open === c.id ? null : c.id)} aria-expanded={open === c.id}>
        <span className="lc-data-card-title">{c.title}</span>
        <span className="lc-data-sub">
          {c.scope} · {c.source} · used {c.uses}× · {c.created.slice(0, 10)}
          {c.tags.length ? ` · ${c.tags.join(', ')}` : ''}
        </span>
      </button>
      {open === c.id && <pre className="lc-data-card-body">{c.body}</pre>}
      <div className="lc-data-card-actions">
        {isInbox && (
          <button type="button" className="lc-btn lc-btn-sm" onClick={() => void act(() => knowledgeApi.accept(c.id))}>
            <Check size={12} aria-hidden /> Keep
          </button>
        )}
        <button
          type="button"
          className="lc-btn lc-btn-sm lc-lib-danger"
          onClick={() => {
            if (window.confirm(`Delete "${c.title}" from memory?`)) void act(() => knowledgeApi.remove(c.id));
          }}
        >
          <Trash2 size={12} aria-hidden /> Delete
        </button>
      </div>
    </li>
  );
  return (
    <section className="lc-data-panel">
      <p className="lc-data-muted">
        Memory is what the models learned in past sessions (and what you wrote yourself): short cards that are given to the model when they
        match the task. New cards wait in the inbox until you keep them.
      </p>
      <input className="lc-data-input lc-data-wide" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search memory" aria-label="Search memory" />
      {inbox.length > 0 && (
        <>
          <h2 className="lc-data-h2">Inbox ({inbox.length})</h2>
          <ul className="lc-data-cards">{inbox.filter(match).map((c) => renderCard(c, true))}</ul>
        </>
      )}
      <h2 className="lc-data-h2">Kept ({cards.length})</h2>
      {cards.length === 0 ? <p className="lc-data-muted">No memory cards yet.</p> : <ul className="lc-data-cards">{cards.filter(match).map((c) => renderCard(c, false))}</ul>}
    </section>
  );
}

// ───────────────────────────── storage ─────────────────────────────

function StorageTab() {
  const [data, setData] = useState<{ dataDir: string; areas: StorageArea[] } | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    request<{ dataDir: string; areas: StorageArea[] }>('GET', '/api/data/storage', undefined, { timeoutMs: 120_000 }).then(setData, (err: unknown) => setError(message(err)));
  }, []);
  if (error) return <p className="lc-data-error">{error}</p>;
  if (!data) return <p className="lc-data-muted">Measuring… (large training folders take a moment)</p>;
  const total = data.areas.reduce((n, a) => n + a.bytes, 0);
  const max = Math.max(1, ...data.areas.map((a) => a.bytes));
  return (
    <section className="lc-data-panel">
      <p className="lc-data-muted">
        Data folder: <code>{data.dataDir}</code> · {formatBytes(total)} in total
      </p>
      <ul className="lc-data-storage">
        {data.areas.map((a) => (
          <li key={a.key}>
            <div className="lc-data-storage-head">
              <span className="lc-data-card-title">{a.label}</span>
              <span>
                {formatBytes(a.bytes)}
                {a.partial ? '+' : ''} · {countLabel(a.files, 'file')}
              </span>
            </div>
            {a.description && <div className="lc-data-sub">{a.description}</div>}
            <div className="lc-data-bar">
              <div style={{ width: `${Math.max(0.5, (a.bytes / max) * 100)}%` }} />
            </div>
          </li>
        ))}
      </ul>
    </section>
  );
}

/** "1 vector", "2,048 vectors". */
function countLabel(n: number, one: string): string {
  return `${n.toLocaleString()} ${n === 1 ? one : `${one}s`}`;
}
