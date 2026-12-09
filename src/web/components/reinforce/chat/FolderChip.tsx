import { useCallback, useRef, useState } from 'react';
import { Check, ChevronDown, FolderOpen, FolderPlus, FolderSearch, X } from 'lucide-react';
import { basename, errorMessage, samePath, shortenPath } from '../../../lib/format';
import { useReinforce } from '../../../state/reinforceStore';
import { useApp } from '../../../state/store';
import { Popover } from '../../common/Popover';
import { FolderBrowserDialog, NEW_FOLDER_TITLE } from '../FolderField';

const EMPTY: string[] = [];

/**
 * Folder chip of the chat-first composer: recent project folders, the native folder dialog (desktop app) or the
 * server-side folder browser, a new empty folder named after the description (§20 NEW FOLDER), and "decide later"
 * (the coordinator asks for the folder when it is needed).
 */
export function FolderChip({
  value,
  onChange,
  disabled = false,
  goal,
}: {
  value: string;
  onChange: (path: string) => void;
  disabled?: boolean;
  /** text the NEW FOLDER item names the folder after (the composer's description) */
  goal?: string;
}) {
  const recent = useApp((s) => s.settings?.recentWorkspaces ?? EMPTY);
  const [open, setOpen] = useState(false);
  const [browseOpen, setBrowseOpen] = useState(false);
  const [creating, setCreating] = useState(false);
  const anchorRef = useRef<HTMLButtonElement>(null);
  const close = useCallback(() => setOpen(false), []);

  const createFolder = async () => {
    setOpen(false);
    if (creating) return;
    setCreating(true);
    try {
      const created = await useReinforce.getState().newFolder({ goal: goal?.trim() || undefined });
      if (created) onChange(created);
    } finally {
      setCreating(false);
    }
  };

  const browse = async () => {
    setOpen(false);
    const desktop = typeof window !== 'undefined' ? window.localClaudeDesktop : undefined;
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

  return (
    <>
      <button
        ref={anchorRef}
        type="button"
        className="lc-composer-pill lc-rf-folder-chip"
        data-empty={!value || undefined}
        data-open={open || undefined}
        disabled={disabled}
        onClick={() => setOpen((v) => !v)}
        aria-haspopup="menu"
        aria-expanded={open}
        title={value || 'Project folder (optional, the coordinator asks when it needs one)'}
      >
        <FolderOpen size={13} aria-hidden="true" />
        <span className="lc-composer-pill-text">{value ? basename(value) || value : 'Folder'}</span>
        <ChevronDown size={12} className="lc-composer-pill-caret" aria-hidden="true" />
      </button>
      <Popover open={open} onClose={close} anchorRef={anchorRef} placement="bottom-start" className="lc-picker lc-recent-menu">
        {recent.length > 0 && (
          <>
            <div className="lc-menu-label">Recent projects</div>
            <div role="menu" className="lc-picker-list" aria-label="Recent projects">
              {recent.map((p) => (
                <button
                  key={p}
                  type="button"
                  role="menuitem"
                  className="lc-menu-item lc-recent-item"
                  onClick={() => {
                    onChange(p);
                    setOpen(false);
                  }}
                  title={p}
                >
                  <FolderOpen size={14} aria-hidden="true" className="lc-recent-icon" />
                  <span className="lc-picker-item-main">
                    <span className="lc-picker-item-title">{basename(p) || p}</span>
                    <span className="lc-picker-item-desc">{shortenPath(p, 60)}</span>
                  </span>
                  <span className="lc-picker-item-trail">{samePath(p, value) && <Check size={15} aria-hidden="true" />}</span>
                </button>
              ))}
            </div>
            <div className="lc-menu-sep" />
          </>
        )}
        <button type="button" role="menuitem" className="lc-menu-item" onClick={() => void browse()}>
          <FolderSearch size={14} aria-hidden="true" className="lc-recent-icon" />
          <span className="lc-picker-item-title">Choose a folder…</span>
        </button>
        <button type="button" role="menuitem" className="lc-menu-item" disabled={creating} onClick={() => void createFolder()} title={NEW_FOLDER_TITLE}>
          <FolderPlus size={14} aria-hidden="true" className="lc-recent-icon" />
          <span className="lc-picker-item-title">New empty folder</span>
        </button>
        {value && (
          <button
            type="button"
            role="menuitem"
            className="lc-menu-item"
            onClick={() => {
              onChange('');
              setOpen(false);
            }}
          >
            <X size={14} aria-hidden="true" className="lc-recent-icon" />
            <span className="lc-picker-item-title">No folder yet — decide later</span>
          </button>
        )}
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
    </>
  );
}
