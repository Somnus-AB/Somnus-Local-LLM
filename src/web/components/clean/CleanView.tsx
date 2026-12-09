import { useCallback, useEffect, useRef, useState, type DragEvent } from 'react';
import { clsx } from 'clsx';
import { BookOpen, Download, FileUp, Loader2, Trash2, TriangleAlert, Wand2 } from 'lucide-react';
import { CLEAN_ACCEPT, CLEAN_MAX_BYTES, type CleanCell, type CleanResult, type CleanSummary, type CleanTable } from '../../../shared/clean';
import type { LibraryCollection } from '../../../shared/library';
import { cleanApi } from '../../api/cleanApi';
import { libraryApi } from '../../api/libraryApi';
import { formatBytes } from '../../lib/format';
import { useApp } from '../../state/store';
import '../../styles/clean.css';

/**
 * Clean data: drop any file (CSV/text in any encoding, Excel xlsx/xlsb/xls/ods, PDF, Word, JSON, HTML); the server
 * finds the tables and text in it and cleans them. The user downloads the result (CSV, Excel, JSON, text) or adds it
 * to a Library collection so Chat can answer from it.
 */

const SHOWN_ROWS = 50;
const SHOWN_TEXT = 4000;

function message(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

export default function CleanView() {
  const [history, setHistory] = useState<CleanSummary[] | null>(null);
  const [current, setCurrent] = useState<CleanResult | null>(null);
  const [queue, setQueue] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const addToast = useApp((s) => s.addToast);

  const refresh = useCallback(async () => {
    try {
      setHistory(await cleanApi.list());
    } catch (err) {
      setError(message(err));
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const handleFiles = useCallback(
    async (files: File[]) => {
      if (files.length === 0) return;
      setError(null);
      setQueue(files.map((f) => f.name));
      let last: CleanResult | null = null;
      for (const f of files) {
        try {
          if (f.size > CLEAN_MAX_BYTES) throw new Error(`${f.name} is larger than ${formatBytes(CLEAN_MAX_BYTES)}.`);
          last = await cleanApi.upload(f);
          setCurrent(last);
        } catch (err) {
          setError(message(err));
        }
        setQueue((q) => q.slice(1));
      }
      setQueue([]);
      await refresh();
      if (last && files.length > 1) addToast('success', `Cleaned ${files.length} files. The last one is shown; pick the others from the list.`);
    },
    [refresh, addToast],
  );

  const onDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    void handleFiles([...e.dataTransfer.files]);
  };

  const open = async (id: string) => {
    try {
      setCurrent(await cleanApi.get(id));
      setError(null);
    } catch (err) {
      setError(message(err));
    }
  };

  const remove = async (id: string) => {
    try {
      await cleanApi.remove(id);
      if (current?.id === id) setCurrent(null);
      await refresh();
    } catch (err) {
      setError(message(err));
    }
  };

  const busy = queue.length > 0;

  return (
    <div className="lc-clean">
      <header className="lc-clean-head">
        <h1 className="lc-clean-title">Clean data</h1>
        <p className="lc-clean-lede">
          Drop any file: CSV or text in any encoding, Excel (xlsx, xlsb, xls, ods), PDF, Word, JSON or HTML. Somnus finds the tables and
          text in it, fixes headers, numbers, dates and broken lines, and tells you what it changed. Download the result or add it to your
          Library so Chat can answer from it. Everything happens on this PC.
        </p>
      </header>

      <div
        className={clsx('lc-clean-drop', dragging && 'is-dragging', busy && 'is-busy')}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        onClick={() => !busy && inputRef.current?.click()}
        onKeyDown={(e) => {
          if ((e.key === 'Enter' || e.key === ' ') && !busy) {
            e.preventDefault();
            inputRef.current?.click();
          }
        }}
        role="button"
        tabIndex={0}
        aria-label="Choose files to clean"
      >
        {busy ? (
          <>
            <Loader2 size={22} className="lc-spin" aria-hidden />
            <span>
              Reading and cleaning <strong>{queue[0]}</strong>
              {queue.length > 1 ? ` (${queue.length - 1} more waiting)` : ''}…
            </span>
          </>
        ) : (
          <>
            <FileUp size={22} aria-hidden />
            <span>
              <strong>Drop files here</strong> or click to choose. Up to {formatBytes(CLEAN_MAX_BYTES)} each.
            </span>
          </>
        )}
        <input
          ref={inputRef}
          type="file"
          multiple
          accept={`${CLEAN_ACCEPT},*/*`}
          className="lc-visually-hidden"
          tabIndex={-1}
          aria-hidden
          onChange={(e) => {
            const files = [...(e.target.files ?? [])];
            e.target.value = '';
            void handleFiles(files);
          }}
        />
      </div>

      {error && (
        <p className="lc-clean-error" role="alert">
          {error}
        </p>
      )}

      <div className="lc-clean-body">
        <aside className="lc-clean-list" aria-label="Cleaned files">
          <h2 className="lc-clean-h2">Cleaned files</h2>
          {history === null ? (
            <p className="lc-clean-muted">Loading…</p>
          ) : history.length === 0 ? (
            <p className="lc-clean-muted">Nothing yet. Drop a file above.</p>
          ) : (
            <ul>
              {history.map((h) => (
                <li key={h.id} className={clsx(current?.id === h.id && 'is-active')}>
                  <button type="button" className="lc-clean-list-item" onClick={() => void open(h.id)} title={h.fileName}>
                    <span className="lc-clean-list-name">{h.fileName}</span>
                    <span className="lc-clean-list-meta">
                      {h.tables.length ? `${h.tables.length} table${h.tables.length === 1 ? '' : 's'}` : 'text'} · {formatBytes(h.sizeBytes)}
                    </span>
                  </button>
                  <button type="button" className="lc-icon-btn lc-icon-btn-xs" onClick={() => void remove(h.id)} title="Delete this result" aria-label={`Delete ${h.fileName}`}>
                    <Trash2 size={13} aria-hidden />
                  </button>
                </li>
              ))}
            </ul>
          )}
        </aside>

        <section className="lc-clean-result" aria-live="polite">
          {current ? <ResultView key={current.id} result={current} /> : <EmptyResult />}
        </section>
      </div>
    </div>
  );
}

function EmptyResult() {
  return (
    <div className="lc-clean-empty">
      <Wand2 size={26} aria-hidden />
      <p>Pick a cleaned file, or drop a new one. You'll see each table found, what was fixed, and what you should check.</p>
    </div>
  );
}

function ResultView({ result }: { result: CleanResult }) {
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const addToast = useApp((s) => s.addToast);

  const download = async (format: 'csv' | 'xlsx' | 'json' | 'txt', table?: number) => {
    setBusy(`${format}${table ?? ''}`);
    setError(null);
    try {
      await cleanApi.download(result.id, format, table);
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy(null);
    }
  };

  return (
    <>
      <div className="lc-clean-result-head">
        <div>
          <h2 className="lc-clean-file">{result.fileName}</h2>
          <p className="lc-clean-muted">
            {result.fileKind} · {formatBytes(result.sizeBytes)} · {result.tables.length} table{result.tables.length === 1 ? '' : 's'}
            {result.texts.length ? ` · ${result.texts.reduce((n, t) => n + t.text.length, 0).toLocaleString()} characters of text` : ''}
          </p>
        </div>
        <div className="lc-clean-actions">
          {result.tables.length > 0 && (
            <button type="button" className="lc-btn lc-btn-primary" disabled={!!busy} onClick={() => void download('xlsx')} title="All tables, one sheet each">
              <Download size={14} aria-hidden /> Excel
            </button>
          )}
          <button type="button" className="lc-btn" disabled={!!busy} onClick={() => void download('json')}>
            JSON
          </button>
          <button type="button" className="lc-btn" disabled={!!busy} onClick={() => void download('txt')} title="Text, with tables written as one line per row">
            Text
          </button>
        </div>
      </div>
      {error && <p className="lc-clean-error">{error}</p>}

      {result.notes.length > 0 && (
        <ul className="lc-clean-notes">
          {result.notes.map((n, i) => (
            <li key={i}>{n}</li>
          ))}
        </ul>
      )}

      <AddToLibrary result={result} onDone={(msg, ok) => addToast(ok ? 'success' : 'error', msg)} />

      {result.tables.map((t, i) => (
        <TableCard key={i} table={t} busy={busy === `csv${i}`} onCsv={() => void download('csv', i)} />
      ))}

      {result.texts.map((t, i) => (
        <details key={i} className="lc-clean-card" open={result.tables.length === 0 && i === 0}>
          <summary className="lc-clean-card-head">
            <span className="lc-clean-card-title">{t.name}</span>
            <span className="lc-clean-muted">{t.text.length.toLocaleString()} characters</span>
          </summary>
          {t.fixes.length > 0 && (
            <ul className="lc-clean-fixes">
              {t.fixes.map((f, j) => (
                <li key={j}>{f}</li>
              ))}
            </ul>
          )}
          <pre className="lc-clean-text">
            {t.text.slice(0, SHOWN_TEXT)}
            {t.text.length > SHOWN_TEXT ? '\n…' : ''}
          </pre>
        </details>
      ))}
    </>
  );
}

function TableCard({ table, busy, onCsv }: { table: CleanTable; busy: boolean; onCsv: () => void }) {
  const rows = table.rows.slice(0, SHOWN_ROWS);
  return (
    <div className="lc-clean-card">
      <div className="lc-clean-card-head">
        <div>
          <span className="lc-clean-card-title">{table.name}</span>
          <span className="lc-clean-muted">
            {' '}
            · {table.rowCount.toLocaleString()} rows × {table.columns.length} columns · {table.where}
          </span>
        </div>
        <button type="button" className="lc-btn lc-btn-sm" disabled={busy} onClick={onCsv}>
          <Download size={13} aria-hidden /> CSV
        </button>
      </div>
      {table.fixes.length > 0 && (
        <ul className="lc-clean-fixes">
          {table.fixes.map((f, j) => (
            <li key={j}>{f}</li>
          ))}
        </ul>
      )}
      {table.warnings.length > 0 && (
        <ul className="lc-clean-warnings">
          {table.warnings.map((w, j) => (
            <li key={j}>
              <TriangleAlert size={13} aria-hidden /> {w}
            </li>
          ))}
        </ul>
      )}
      <div className="lc-clean-table-wrap">
        <table className="lc-clean-table">
          <thead>
            <tr>
              {table.columns.map((c, i) => (
                <th key={i} title={c.original && c.original !== c.name ? `In the file: "${c.original}"` : undefined}>
                  <span className="lc-clean-col-name">{c.name}</span>
                  <span className="lc-clean-col-type" data-type={c.type}>
                    {c.type}
                    {c.oddValues ? ` · ${c.oddValues} odd` : ''}
                  </span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i}>
                {r.map((v, j) => (
                  <td key={j} data-type={table.columns[j]?.type}>
                    {show(v)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {table.rowCount > rows.length && (
        <p className="lc-clean-muted lc-clean-more">
          Showing the first {rows.length} of {table.rowCount.toLocaleString()} rows. The downloads have them all.
        </p>
      )}
    </div>
  );
}

function show(v: CleanCell): string {
  if (v === null) return '';
  if (typeof v === 'boolean') return v ? 'yes' : 'no';
  if (typeof v === 'number') return Number.isInteger(v) ? String(v) : String(Math.round(v * 1e6) / 1e6);
  return v;
}

function AddToLibrary({ result, onDone }: { result: CleanResult; onDone: (msg: string, ok: boolean) => void }) {
  const [collections, setCollections] = useState<LibraryCollection[] | null>(null);
  const [target, setTarget] = useState('new');
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    libraryApi.list().then(setCollections, () => setCollections([]));
  }, []);

  const add = async () => {
    setBusy(true);
    try {
      const r = await cleanApi.toLibrary(result.id, target === 'new' ? {} : { collectionId: target });
      onDone(r.message, r.started);
    } catch (err) {
      onDone(message(err), false);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="lc-clean-library">
      <BookOpen size={15} aria-hidden />
      <span>Use it in Chat: add it to the Library, then pick the collection with the Library button under the message box.</span>
      <select value={target} onChange={(e) => setTarget(e.target.value)} aria-label="Library collection" disabled={busy}>
        <option value="new">New collection "{result.fileName}"</option>
        {(collections ?? []).map((c) => (
          <option key={c.id} value={c.id}>
            Add to "{c.name}"
          </option>
        ))}
      </select>
      <button type="button" className="lc-btn" disabled={busy} onClick={() => void add()}>
        {busy ? 'Adding…' : 'Add to Library'}
      </button>
    </div>
  );
}
