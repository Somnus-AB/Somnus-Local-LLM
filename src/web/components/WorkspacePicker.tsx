import { Fragment, useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from 'react';
import { clsx } from 'clsx';
import {
  ArrowUp,
  Check,
  ChevronRight,
  Folder,
  FolderOpen,
  FolderSearch,
  HardDrive,
  House,
  LoaderCircle,
  RotateCw,
  X,
} from 'lucide-react';
import type { BrowseEntry, BrowseResult } from '../../shared/protocol';
import { api } from '../api/rest';
import { basename, errorMessage, samePath, splitPathSegments } from '../lib/format';
import { selectCurrentWorkspace, useApp } from '../state/store';
import { Modal } from './common/Modal';

/** Project folder picker (SPEC.md §11.4): recent folders, path input, and a server-side folder browser. */
export default function WorkspacePicker() {
  const open = useApp((s) => s.ui.workspacePickerOpen);
  if (!open) return null;
  return <WorkspacePickerDialog />;
}

function WorkspacePickerDialog() {
  const workspace = useApp(selectCurrentWorkspace);
  const recent = useApp((s) => s.settings?.recentWorkspaces);
  const close = useCallback(() => useApp.getState().setWorkspacePickerOpen(false), []);

  const [listing, setListing] = useState<BrowseResult | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [filter, setFilter] = useState('');
  const [pathInput, setPathInput] = useState(workspace ?? '');
  const [submitting, setSubmitting] = useState(false);
  const requestRef = useRef(0);
  const listRef = useRef<HTMLDivElement>(null);
  const desktop = typeof window !== 'undefined' ? window.localClaudeDesktop : undefined;

  const browse = useCallback(async (path?: string, fallbackToHome = false): Promise<void> => {
    const request = ++requestRef.current;
    setLoading(true);
    setError(null);
    try {
      const result = await api.browse(path);
      if (request !== requestRef.current) return;
      setListing(result);
      setSelected(null);
      setFilter('');
      listRef.current?.scrollTo({ top: 0 });
    } catch (err) {
      if (request !== requestRef.current) return;
      if (fallbackToHome && path !== undefined) {
        void browse(undefined, false);
        return;
      }
      setError(errorMessage(err));
    } finally {
      if (request === requestRef.current) setLoading(false);
    }
  }, []);

  useEffect(() => {
    void browse(workspace ?? undefined, true);
    // Only the initial location depends on the workspace; later navigation is user-driven.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [browse]);

  const choose = async (path: string) => {
    const p = path.trim();
    if (!p || submitting) return;
    setSubmitting(true);
    try {
      await useApp.getState().setWorkspace(p);
    } finally {
      setSubmitting(false);
    }
  };

  const pickNative = async () => {
    if (!desktop) return;
    try {
      const picked = await desktop.pickFolder();
      if (picked) await choose(picked);
    } catch (err) {
      useApp.getState().addToast('error', `Couldn't open the folder dialog: ${errorMessage(err)}`);
    }
  };

  const removeRecent = (path: string) => {
    const s = useApp.getState();
    if (!s.settings) return;
    void s.updateSettings({ recentWorkspaces: s.settings.recentWorkspaces.filter((p) => p !== path) });
  };

  const isRootsView = listing?.path === '';
  const entries = useMemo<BrowseEntry[]>(() => {
    if (!listing) return [];
    let base = listing.entries.filter((e) => e.isDirectory);
    if (base.length === 0 && listing.path === '') {
      base = listing.roots.map((r) => ({ name: r, path: r, isDirectory: true }));
    }
    const q = filter.trim().toLowerCase();
    return q ? base.filter((e) => e.name.toLowerCase().includes(q)) : base;
  }, [listing, filter]);

  useEffect(() => {
    if (!selected || !listRef.current) return;
    const rows = listRef.current.querySelectorAll<HTMLElement>('[data-path]');
    for (const row of rows) {
      if (row.dataset.path === selected) {
        row.scrollIntoView({ block: 'nearest' });
        break;
      }
    }
  }, [selected]);

  const onListKeyDown = (e: ReactKeyboardEvent<HTMLDivElement>) => {
    const idx = selected ? entries.findIndex((x) => x.path === selected) : -1;
    if (e.key === 'ArrowDown' && entries.length > 0) {
      e.preventDefault();
      setSelected(entries[Math.min(entries.length - 1, idx + 1)].path);
    } else if (e.key === 'ArrowUp' && entries.length > 0) {
      e.preventDefault();
      setSelected(entries[Math.max(0, idx - 1)].path);
    } else if (e.key === 'Enter' && idx >= 0) {
      e.preventDefault();
      void browse(entries[idx].path);
    } else if (e.key === 'Backspace' && listing && listing.parent !== null) {
      e.preventDefault();
      void browse(listing.parent);
    }
  };

  const target = selected ?? (listing?.path ? listing.path : null);
  const segments = listing?.path ? splitPathSegments(listing.path) : [];
  const windowsLike =
    listing?.roots.some((r) => /^[A-Za-z]:/.test(r)) ??
    (typeof navigator !== 'undefined' && /Windows/i.test(navigator.userAgent));
  const showRoots = !!listing && listing.roots.length > 1;

  return (
    <Modal
      open
      onClose={close}
      title="Choose a project folder"
      width={680}
      footer={
        <div className="lc-wsp-footer">
          <span className="lc-picker-target" title={target ?? undefined}>
            {target ? (
              <>
                <FolderOpen size={14} />
                <span className="lc-mono">{target}</span>
              </>
            ) : (
              <span>Select a folder below</span>
            )}
          </span>
          <button type="button" className="lc-btn lc-btn-ghost" onClick={close}>
            Cancel
          </button>
          <button
            type="button"
            className="lc-btn lc-btn-primary lc-arrow"
            disabled={!target || submitting}
            onClick={() => target && void choose(target)}
          >
            {submitting && <LoaderCircle size={14} className="lc-spin" />}
            Select this folder
          </button>
        </div>
      }
    >
      <div className="lc-wsp">
        {recent && recent.length > 0 && (
          <section className="lc-picker-section">
            <div className="lc-picker-label">Recent</div>
            <ul className="lc-picker-recent">
              {recent.map((p) => {
                const current = samePath(p, workspace);
                return (
                  <li key={p} className={clsx('lc-picker-recent-row', current && 'is-current')}>
                    <button
                      type="button"
                      className="lc-picker-recent-main"
                      onClick={() => void choose(p)}
                      title={p}
                      disabled={submitting}
                    >
                      <Folder size={16} />
                      <span className="lc-picker-recent-name">{basename(p)}</span>
                      <span className="lc-picker-recent-path">{p}</span>
                      {current && <Check size={15} className="lc-picker-check" aria-label="Current folder" />}
                    </button>
                    <button
                      type="button"
                      className="lc-icon-btn lc-icon-btn-xs lc-picker-recent-remove"
                      onClick={() => removeRecent(p)}
                      title="Remove from recent"
                      aria-label={`Remove ${p} from recent folders`}
                    >
                      <X size={13} />
                    </button>
                  </li>
                );
              })}
            </ul>
          </section>
        )}

        <section className="lc-picker-section">
          <div className="lc-picker-label">Open a folder by path</div>
          <form
            className="lc-picker-path"
            onSubmit={(e) => {
              e.preventDefault();
              void choose(pathInput);
            }}
          >
            <input
              className="lc-input lc-mono"
              value={pathInput}
              onChange={(e) => setPathInput(e.target.value)}
              placeholder={windowsLike ? 'C:\\Users\\you\\projects\\my-app' : '/home/you/projects/my-app'}
              spellCheck={false}
              autoComplete="off"
              aria-label="Folder path"
            />
            <button type="submit" className="lc-btn" disabled={!pathInput.trim() || submitting}>
              Open
            </button>
          </form>
        </section>

        <section className="lc-picker-section">
          <div className="lc-wsp-label-row">
            <span className="lc-picker-label">Browse</span>
            {desktop && (
              <button type="button" className="lc-btn lc-btn-sm" onClick={() => void pickNative()} disabled={submitting}>
                <FolderSearch size={14} />
                Browse…
              </button>
            )}
          </div>
          <div className="lc-browser">
            <div className="lc-browser-toolbar">
              <button
                type="button"
                className="lc-icon-btn lc-icon-btn-sm"
                onClick={() => listing && listing.parent !== null && void browse(listing.parent)}
                disabled={!listing || listing.parent === null || loading}
                title="Up one level (Backspace)"
                aria-label="Up one level"
              >
                <ArrowUp size={15} />
              </button>
              <button
                type="button"
                className="lc-icon-btn lc-icon-btn-sm"
                onClick={() => void browse()}
                title="Home folder"
                aria-label="Home folder"
              >
                <House size={15} />
              </button>
              <button
                type="button"
                className="lc-icon-btn lc-icon-btn-sm"
                onClick={() => void browse(listing ? listing.path : undefined)}
                title="Refresh"
                aria-label="Refresh"
                disabled={loading}
              >
                <RotateCw size={14} />
              </button>
              <nav className="lc-breadcrumbs" aria-label="Current folder">
                {isRootsView ? (
                  <span className="lc-crumb is-current">{windowsLike ? 'This PC' : 'Computer'}</span>
                ) : (
                  segments.map((seg, i) => (
                    <Fragment key={seg.path}>
                      {i > 0 && <ChevronRight size={12} className="lc-crumb-sep" aria-hidden="true" />}
                      <button
                        type="button"
                        className={clsx('lc-crumb', i === segments.length - 1 && 'is-current')}
                        onClick={() => void browse(seg.path)}
                        title={seg.path}
                      >
                        {seg.label}
                      </button>
                    </Fragment>
                  ))
                )}
              </nav>
              <input
                className="lc-input lc-browser-filter"
                value={filter}
                onChange={(e) => setFilter(e.target.value)}
                placeholder="Filter"
                aria-label="Filter folders"
                spellCheck={false}
              />
            </div>

            {showRoots && listing && (
              <div className="lc-browser-roots" aria-label="Drives">
                {listing.roots.map((root) => {
                  const active = !!listing.path && listing.path.toLowerCase().startsWith(root.toLowerCase());
                  return (
                    <button
                      key={root}
                      type="button"
                      className={clsx('lc-root-chip', active && 'is-active')}
                      onClick={() => void browse(root)}
                      title={root}
                    >
                      <HardDrive size={12} />
                      {root}
                    </button>
                  );
                })}
              </div>
            )}

            <div
              className="lc-browser-list"
              ref={listRef}
              tabIndex={0}
              role="listbox"
              aria-label="Folders"
              aria-busy={loading}
              onKeyDown={onListKeyDown}
            >
              {loading && !listing ? (
                <div className="lc-browser-state">
                  <LoaderCircle size={18} className="lc-spin" />
                  Loading folders…
                </div>
              ) : error ? (
                <div className="lc-browser-state is-error">
                  <span>{error}</span>
                  <button type="button" className="lc-btn lc-btn-sm" onClick={() => void browse()}>
                    Go to home folder
                  </button>
                </div>
              ) : entries.length === 0 ? (
                <div className="lc-browser-state">{filter.trim() ? 'No matching folders' : 'No subfolders'}</div>
              ) : (
                entries.map((entry) => (
                  <div
                    key={entry.path}
                    role="option"
                    aria-selected={selected === entry.path}
                    data-path={entry.path}
                    className={clsx('lc-browser-row', selected === entry.path && 'is-selected')}
                    onClick={() => setSelected(entry.path)}
                    onDoubleClick={() => void browse(entry.path)}
                    title={`${entry.path}\nDouble-click to open`}
                  >
                    {isRootsView ? <HardDrive size={15} /> : <Folder size={15} />}
                    <span className="lc-browser-row-name">{entry.name}</span>
                    <button
                      type="button"
                      className="lc-browser-enter"
                      tabIndex={-1}
                      onClick={(e) => {
                        e.stopPropagation();
                        void browse(entry.path);
                      }}
                      aria-label={`Open ${entry.name}`}
                      title="Open"
                    >
                      <ChevronRight size={14} />
                    </button>
                  </div>
                ))
              )}
              {loading && listing && (
                <span className="lc-browser-loading" aria-hidden="true">
                  <LoaderCircle size={14} className="lc-spin" />
                </span>
              )}
            </div>
          </div>
        </section>
      </div>
    </Modal>
  );
}
