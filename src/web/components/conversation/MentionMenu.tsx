import { useEffect, useImperativeHandle, useRef, useState, type Ref, type RefObject } from 'react';
import { File, Folder, LoaderCircle } from 'lucide-react';
import type { FileSuggestion } from '../../../shared/protocol';
import { api } from '../../api/rest';
import { Popover } from '../common/Popover';
import { useMenuNavigation, useScrollActiveIntoView, type MenuHandle } from './useMenuNavigation';

export interface MentionMenuProps {
  open: boolean;
  anchorRef: RefObject<HTMLElement | null>;
  workspace: string;
  query: string;
  onSelect: (suggestion: FileSuggestion) => void;
  onClose: () => void;
  handleRef: Ref<MenuHandle>;
}

const DEBOUNCE_MS = 120;

function splitPath(p: string): { dir: string; base: string } {
  const clean = p.replace(/\\/g, '/').replace(/\/+$/, '');
  const i = clean.lastIndexOf('/');
  return i === -1 ? { dir: '', base: clean } : { dir: clean.slice(0, i + 1), base: clean.slice(i + 1) };
}

export function MentionMenu({ open, anchorRef, workspace, query, onSelect, onClose, handleRef }: MentionMenuProps) {
  const [items, setItems] = useState<FileSuggestion[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const requestSeq = useRef(0);
  const listRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open || !workspace) return;
    const seq = ++requestSeq.current;
    const controller = new AbortController();
    setLoading(true);
    const timer = window.setTimeout(
      () => {
        api
          .suggestFiles(workspace, query, controller.signal)
          .then((res) => {
            if (requestSeq.current !== seq) return;
            setItems(Array.isArray(res) ? res.slice(0, 50) : []);
            setError(null);
          })
          .catch((err: unknown) => {
            if (controller.signal.aborted || requestSeq.current !== seq) return;
            setItems([]);
            setError(err instanceof Error ? err.message : String(err));
          })
          .finally(() => {
            if (requestSeq.current === seq) setLoading(false);
          });
      },
      query ? DEBOUNCE_MS : 0,
    );
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [open, workspace, query]);

  // Invalidate in-flight requests when closing so a late response can't flash stale results on reopen.
  useEffect(() => {
    if (open) return;
    requestSeq.current++;
    setLoading(false);
  }, [open]);

  const nav = useMenuNavigation({
    count: items.length,
    onSelect: (i) => {
      const item = items[i];
      if (item) onSelect(item);
    },
  });
  const { setActive, handleKey } = nav;

  useEffect(() => {
    setActive(0);
  }, [items, setActive]);

  useScrollActiveIntoView(listRef, nav.active, open);

  useImperativeHandle(
    handleRef,
    () => ({
      handleKeyDown: (e) => {
        if (!open || items.length === 0) return false;
        return handleKey(e);
      },
    }),
    [open, items.length, handleKey],
  );

  return (
    <Popover
      open={open}
      onClose={onClose}
      anchorRef={anchorRef}
      placement="top-start"
      matchWidth
      className="lc-picker lc-inline-menu lc-mention-menu"
    >
      <div className="lc-menu-label lc-picker-label-row">
        <span>Files &amp; folders</span>
        {loading && <LoaderCircle size={12} className="lc-e2-spin" aria-label="Searching" />}
      </div>
      <div ref={listRef} role="listbox" aria-label="File suggestions" className="lc-picker-list">
        {items.map((s, i) => {
          const { dir, base } = splitPath(s.path);
          return (
            <button
              key={s.path + (s.isDirectory ? '/' : '')}
              type="button"
              role="option"
              aria-selected={nav.active === i}
              className="lc-menu-item lc-mention-item"
              data-active={nav.active === i}
              onMouseEnter={() => setActive(i)}
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => onSelect(s)}
              title={s.path}
              tabIndex={-1}
            >
              {s.isDirectory ? (
                <Folder size={14} aria-hidden className="lc-mention-icon" data-dir />
              ) : (
                <File size={14} aria-hidden className="lc-mention-icon" />
              )}
              <span className="lc-mention-path">
                <span className="lc-mention-base">
                  {base}
                  {s.isDirectory ? '/' : ''}
                </span>
                {dir && <span className="lc-mention-dir">{dir}</span>}
              </span>
            </button>
          );
        })}
        {items.length === 0 && (
          <div className="lc-picker-empty">
            {loading
              ? 'Searching…'
              : error
                ? `Couldn't list files: ${error}`
                : query
                  ? `No files match “${query}”`
                  : 'No files found in this project'}
          </div>
        )}
      </div>
      <div className="lc-picker-footer">
        <span className="lc-kbd">Enter</span> insert · <span className="lc-kbd">Esc</span> dismiss · the file's
        contents are sent with your message
      </div>
    </Popover>
  );
}
