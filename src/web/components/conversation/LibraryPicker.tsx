import { useCallback, useEffect, useRef, useState } from 'react';
import { BookOpen, Check, ChevronDown } from 'lucide-react';
import type { LibraryCollection } from '../../../shared/library';
import { libraryApi } from '../../api/libraryApi';
import { Popover } from '../common/Popover';
import { selectCurrentSettings, useApp } from '../../state/store';
import { useOpenState } from './useMenuNavigation';

/**
 * Connects Library collections to the current chat or session (RAG): each message then gets the closest passages from
 * them, and the answer can cite them. Shown in the composer next to the model picker.
 */

export interface LibraryPickerProps {
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
  /** Controlled use (e.g. a Reinforce run): the connected ids and where changes go. Without these it edits the current session. */
  value?: string[];
  onChange?: (ids: string[]) => void;
  placement?: 'top-end' | 'bottom-start';
  /** what the answers are for, in the menu heading (default "Answer from your Library") */
  heading?: string;
  note?: string;
  disabled?: boolean;
}

export function LibraryPicker({ open: openProp, onOpenChange, value, onChange, placement = 'top-end', heading, note, disabled }: LibraryPickerProps) {
  const [open, setOpen] = useOpenState(openProp, onOpenChange);
  const settings = useApp(selectCurrentSettings);
  const updateSessionSettings = useApp((s) => s.updateSessionSettings);
  const anchorRef = useRef<HTMLButtonElement>(null);
  const [collections, setCollections] = useState<LibraryCollection[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  const connected = value ?? settings.libraryIds ?? [];

  const load = useCallback(() => {
    libraryApi
      .list()
      .then((list) => {
        setCollections(list);
        setError(null);
      })
      .catch((err: unknown) => setError(err instanceof Error ? err.message : String(err)));
  }, []);

  // Load once for the trigger's label, and again each time the menu opens (collections change on the Library page).
  useEffect(load, [load]);
  useEffect(() => {
    if (open) load();
  }, [open, load]);

  const toggle = (id: string) => {
    const next = connected.includes(id) ? connected.filter((x) => x !== id) : [...connected, id];
    if (onChange) onChange(next);
    else void updateSessionSettings({ libraryIds: next });
  };

  const known = collections ? connected.filter((id) => collections.some((c) => c.id === id)) : connected;
  const label = known.length === 0 ? 'Library' : known.length === 1 ? (collections?.find((c) => c.id === known[0])?.name ?? 'Library') : `${known.length} collections`;
  const title =
    known.length === 0
      ? 'Connect Library collections: answers then use and cite your own documents (RAG)'
      : `Answers use your Library: ${known.map((id) => collections?.find((c) => c.id === id)?.name ?? id).join(', ')}`;

  return (
    <>
      <button
        ref={anchorRef}
        type="button"
        className="lc-composer-pill lc-library-pill"
        data-open={open || undefined}
        data-on={known.length > 0 || undefined}
        onClick={() => setOpen(!open)}
        disabled={disabled}
        title={title}
        aria-label={title}
        aria-haspopup="menu"
        aria-expanded={open}
      >
        <BookOpen size={14} aria-hidden />
        <span className="lc-composer-pill-text">{label}</span>
        <ChevronDown size={12} className="lc-composer-pill-caret" aria-hidden />
      </button>
      <Popover open={open} onClose={() => setOpen(false)} anchorRef={anchorRef} placement={placement} className="lc-picker lc-library-menu">
        <div className="lc-menu-label">{heading ?? 'Answer from your Library'}</div>
        <div className="lc-picker-note">
          {note ?? 'Each message gets the closest passages from the collections you tick, and the answer cites them as [1], [2].'}
        </div>
        {error && <div className="lc-picker-note lc-library-menu-error">Couldn't load the Library: {error}</div>}
        {collections && collections.length === 0 && (
          <div className="lc-picker-note">No collections yet. Make one on the Library page, or add a cleaned file from Clean data.</div>
        )}
        <div role="menu" className="lc-picker-list">
          {(collections ?? []).map((c) => {
            const on = connected.includes(c.id);
            const empty = c.chunks === 0;
            return (
              <button
                key={c.id}
                type="button"
                role="menuitemcheckbox"
                aria-checked={on}
                className="lc-menu-item"
                onClick={() => toggle(c.id)}
                title={empty ? `${c.name} is not indexed yet: update it on the Library page` : c.name}
              >
                <span className="lc-picker-item-main">
                  <span className="lc-picker-item-title">{c.name}</span>
                  <span className="lc-picker-item-desc">
                    {c.status === 'indexing' ? 'Indexing…' : empty ? 'Not indexed yet' : `${c.items.toLocaleString()} item${c.items === 1 ? '' : 's'} · ${c.chunks.toLocaleString()} piece${c.chunks === 1 ? '' : 's'}`}
                  </span>
                </span>
                <span className="lc-picker-item-trail">{on && <Check size={15} aria-hidden />}</span>
              </button>
            );
          })}
        </div>
        <div className="lc-menu-sep" />
        <button
          type="button"
          className="lc-menu-item lc-library-menu-open"
          onClick={() => {
            setOpen(false);
            useApp.getState().setSection('library');
          }}
        >
          Open the Library…
        </button>
      </Popover>
    </>
  );
}
