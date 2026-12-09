import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import { clsx } from 'clsx';
import { ArrowUp, ChevronDown, ChevronRight, Folder, FolderOpen, FolderPlus, HardDrive, House, LoaderCircle } from 'lucide-react';
import type { BrowseEntry, BrowseResult } from '../../../shared/protocol';
import { api } from '../../api/rest';
import { basename, errorMessage, samePath } from '../../lib/format';
import { useReinforce } from '../../state/reinforceStore';
import { useApp } from '../../state/store';
import { Modal } from '../common/Modal';
import { Popover } from '../common/Popover';

export interface FolderFieldProps {
  id: string;
  value: string;
  onChange: (path: string) => void;
  invalid?: boolean;
  /**
   * §20: when set (even empty), a NEW FOLDER button creates an empty folder in `<home>/Somnus Projects` named after this
   * goal text and fills the field with it. Leave undefined where the folder is not a project folder.
   */
  newFolderGoal?: string;
}

export const NEW_FOLDER_TITLE = 'Create a new empty project folder in "Somnus Projects", named after the goal';

/**
 * Project folder input for a run: typed path, recent folders, a folder browser (native dialog in the desktop app,
 * server-side browser otherwise) and — for project folders — NEW FOLDER. Independent of the main store's session/draft
 * workspace.
 */
export function FolderField({ id, value, onChange, invalid, newFolderGoal }: FolderFieldProps) {
  const recent = useApp((s) => s.settings?.recentWorkspaces);
  const [menuOpen, setMenuOpen] = useState(false);
  const [browseOpen, setBrowseOpen] = useState(false);
  const [creating, setCreating] = useState(false);
  const recentRef = useRef<HTMLButtonElement>(null);
  const desktop = typeof window !== 'undefined' ? window.localClaudeDesktop : undefined;
  const windowsLike = typeof navigator !== 'undefined' && /Windows/i.test(navigator.userAgent);
  const closeMenu = useCallback(() => setMenuOpen(false), []);

  const browse = async () => {
    if (!desktop) {
      setBrowseOpen(true);
      return;
    }
    try {
      const picked = await desktop.pickFolder();
      if (picked) onChange(picked);
    } catch (err) {
      useApp.getState().addToast('error', `Couldn't open the folder dialog: ${errorMessage(err)}`);
    }
  };

  const createFolder = async () => {
    if (creating) return;
    setCreating(true);
    try {
      const created = await useReinforce.getState().newFolder({ goal: newFolderGoal?.trim() || undefined });
      if (created) onChange(created);
    } finally {
      setCreating(false);
    }
  };

  return (
    <div className={clsx('lc-rf-folder', invalid && 'is-invalid')}>
      <div className="lc-rf-folder-input">
        <FolderOpen size={14} className="lc-rf-folder-icon" aria-hidden="true" />
        <input
          id={id}
          className="lc-rf-input lc-rf-mono"
          value={value}
          onChange={(e) => onChange(e.target.value)}
          placeholder={windowsLike ? 'C:\\Users\\you\\projects\\my-app' : '/home/you/projects/my-app'}
          spellCheck={false}
          autoComplete="off"
          aria-invalid={invalid || undefined}
        />
      </div>
      {recent && recent.length > 0 && (
        <button
          ref={recentRef}
          type="button"
          className="lc-rf-btn lc-rf-btn-sm"
          onClick={() => setMenuOpen((v) => !v)}
          aria-haspopup="menu"
          aria-expanded={menuOpen}
        >
          Recent
          <ChevronDown size={12} aria-hidden="true" />
        </button>
      )}
      <button type="button" className="lc-rf-btn lc-rf-btn-sm" onClick={() => void browse()}>
        Browse…
      </button>
      {newFolderGoal !== undefined && (
        <button type="button" className="lc-rf-btn lc-rf-btn-sm lc-rf-newfolder-btn" disabled={creating} onClick={() => void createFolder()} title={NEW_FOLDER_TITLE}>
          {creating ? <LoaderCircle size={12} className="lc-spin" aria-hidden="true" /> : <FolderPlus size={12} aria-hidden="true" />}
          New folder
        </button>
      )}

      <Popover open={menuOpen} onClose={closeMenu} anchorRef={recentRef} placement="bottom-end" className="lc-rf-recent-menu">
        <div role="menu" aria-label="Recent folders">
          {(recent ?? []).map((p) => (
            <button
              key={p}
              type="button"
              role="menuitem"
              className="lc-menu-item lc-rf-recent-item"
              data-current={samePath(p, value) || undefined}
              onClick={() => {
                onChange(p);
                setMenuOpen(false);
              }}
              title={p}
            >
              <Folder size={14} aria-hidden="true" />
              <span className="lc-rf-recent-name">{basename(p)}</span>
              <span className="lc-rf-recent-path">{p}</span>
            </button>
          ))}
        </div>
      </Popover>

      {browseOpen && (
        <FolderBrowserDialog
          initial={value}
          onClose={() => setBrowseOpen(false)}
          onSelect={(p) => {
            onChange(p);
            setBrowseOpen(false);
          }}
        />
      )}
    </div>
  );
}

/** Server-side folder browser (used when the native desktop folder dialog isn't available). */
export function FolderBrowserDialog({
  initial,
  onClose,
  onSelect,
}: {
  initial: string;
  onClose: () => void;
  onSelect: (path: string) => void;
}) {
  const [listing, setListing] = useState<BrowseResult | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const requestRef = useRef(0);
  const listRef = useRef<HTMLDivElement>(null);

  const browse = useCallback(async (path?: string, fallbackToHome = false): Promise<void> => {
    const request = ++requestRef.current;
    setLoading(true);
    setError(null);
    try {
      const result = await api.browse(path);
      if (request !== requestRef.current) return;
      setListing(result);
      setSelected(null);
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
    void browse(initial.trim() || undefined, true);
    // Only the initial location depends on `initial`; later navigation is user-driven.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [browse]);

  const rootsView = listing?.path === '';
  const entries = useMemo<BrowseEntry[]>(() => {
    if (!listing) return [];
    const dirs = listing.entries.filter((e) => e.isDirectory);
    if (dirs.length === 0 && listing.path === '') return listing.roots.map((r) => ({ name: r, path: r, isDirectory: true }));
    return dirs;
  }, [listing]);

  const target = selected ?? (listing?.path ? listing.path : null);

  const onListKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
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

  useEffect(() => {
    if (!selected || !listRef.current) return;
    for (const row of listRef.current.querySelectorAll<HTMLElement>('[data-path]')) {
      if (row.dataset.path === selected) {
        row.scrollIntoView({ block: 'nearest' });
        break;
      }
    }
  }, [selected]);

  return (
    <Modal
      open
      onClose={onClose}
      title="Choose the project folder"
      width={640}
      footer={
        <div className="lc-rf-fb-footer">
          <span className="lc-rf-fb-target" title={target ?? undefined}>
            {target ?? 'Select a folder below'}
          </span>
          <button type="button" className="lc-rf-btn lc-rf-btn-ghost" onClick={onClose}>
            Cancel
          </button>
          <button
            type="button"
            className="lc-rf-btn lc-rf-btn-primary"
            disabled={!target}
            onClick={() => target && onSelect(target)}
          >
            Use this folder
          </button>
        </div>
      }
    >
      <div className="lc-rf-fb">
        <div className="lc-rf-fb-bar">
          <button
            type="button"
            className="lc-rf-icon-btn"
            onClick={() => listing && listing.parent !== null && void browse(listing.parent)}
            disabled={!listing || listing.parent === null || loading}
            title="Up one level (Backspace)"
            aria-label="Up one level"
          >
            <ArrowUp size={15} aria-hidden="true" />
          </button>
          <button type="button" className="lc-rf-icon-btn" onClick={() => void browse()} title="Home folder" aria-label="Home folder">
            <House size={15} aria-hidden="true" />
          </button>
          <span className="lc-rf-fb-path" title={listing?.path || undefined}>
            {rootsView ? 'This PC' : (listing?.path ?? '')}
          </span>
          {loading && listing && <LoaderCircle size={14} className="lc-spin" aria-hidden="true" />}
        </div>
        {listing && listing.roots.length > 1 && (
          <div className="lc-rf-fb-roots" aria-label="Drives">
            {listing.roots.map((root) => (
              <button
                key={root}
                type="button"
                className={clsx(
                  'lc-rf-chip',
                  !!listing.path && listing.path.toLowerCase().startsWith(root.toLowerCase()) && 'is-active',
                )}
                onClick={() => void browse(root)}
              >
                <HardDrive size={11} aria-hidden="true" />
                {root}
              </button>
            ))}
          </div>
        )}
        <div
          ref={listRef}
          className="lc-rf-fb-list"
          role="listbox"
          aria-label="Folders"
          aria-busy={loading}
          tabIndex={0}
          onKeyDown={onListKeyDown}
        >
          {loading && !listing ? (
            <div className="lc-rf-fb-state">
              <LoaderCircle size={16} className="lc-spin" aria-hidden="true" />
              Loading folders…
            </div>
          ) : error ? (
            <div className="lc-rf-fb-state is-error">
              <span>{error}</span>
              <button type="button" className="lc-rf-btn lc-rf-btn-sm" onClick={() => void browse()}>
                Go to home folder
              </button>
            </div>
          ) : entries.length === 0 ? (
            <div className="lc-rf-fb-state">No subfolders</div>
          ) : (
            entries.map((entry) => (
              <div
                key={entry.path}
                role="option"
                aria-selected={selected === entry.path}
                data-path={entry.path}
                className={clsx('lc-rf-fb-row', selected === entry.path && 'is-selected')}
                onClick={() => setSelected(entry.path)}
                onDoubleClick={() => void browse(entry.path)}
                title={`${entry.path}\nDouble-click to open`}
              >
                {rootsView ? <HardDrive size={14} aria-hidden="true" /> : <Folder size={14} aria-hidden="true" />}
                <span className="lc-rf-fb-name">{entry.name}</span>
                <button
                  type="button"
                  className="lc-rf-fb-enter"
                  tabIndex={-1}
                  onClick={(e) => {
                    e.stopPropagation();
                    void browse(entry.path);
                  }}
                  aria-label={`Open ${entry.name}`}
                  title="Open"
                >
                  <ChevronRight size={13} aria-hidden="true" />
                </button>
              </div>
            ))
          )}
        </div>
      </div>
    </Modal>
  );
}
