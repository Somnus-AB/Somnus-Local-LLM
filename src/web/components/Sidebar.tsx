import { memo, useCallback, useEffect, useMemo, useState, type ReactNode } from 'react';
import { clsx } from 'clsx';
import { Moon, PanelLeftClose, Pencil, RotateCw, Search, Settings, Sun, Trash2, X } from 'lucide-react';
import type { Mode, SessionSummary } from '../../shared/protocol';
import { basename, formatRelativeTime, groupSessionsByDate } from '../lib/format';
import { useApp } from '../state/store';
import type { AppSection, AppState } from '../state/storeTypes';
import { Logo } from './brand';
import { Modal } from './common/Modal';
import { useReinforceActive, useTrainingActive } from './liveActivity';
import ReinforceSidebarList from './reinforce/ReinforceSidebarList';
import TrainSidebarList from './train/TrainSidebarList';

// ───────────────────────────── sections ─────────────────────────────

export interface SectionInfo {
  id: AppSection;
  label: string;
  title: string;
  newLabel: string;
}

/** Sidebar section switcher order: 01 CHAT · 02 CODE · 03 REINFORCE · 04 TRAIN */
export const SECTIONS: readonly SectionInfo[] = [
  { id: 'chat', label: 'Chat', title: 'Chat — talk to your local models', newLabel: 'New chat' },
  { id: 'code', label: 'Code', title: 'Code — autonomous developer agent', newLabel: 'New session' },
  { id: 'reinforce', label: 'Reinforce', title: 'Reinforce — build · test · score · learn loop', newLabel: 'New run' },
  { id: 'train', label: 'Train', title: 'Train — your own local models', newLabel: 'New job' },
  { id: 'library', label: 'Library (RAG)', title: 'Library (RAG) — your own documents and web pages, searchable by meaning; connect them in Chat, Code and Reinforce', newLabel: '' },
  { id: 'clean', label: 'Clean data', title: 'Clean data — drop any file, get clean tables and text', newLabel: '' },
  { id: 'data', label: 'Saved data', title: 'Saved data — everything Somnus keeps on this PC: chats, Library collections, cleaned files, memory and disk space', newLabel: '' },
  { id: 'pc', label: 'This PC', title: 'This PC — what this computer can run well', newLabel: '' },
  { id: 'guide', label: 'Guide', title: 'Guide — how everything works, with videos', newLabel: '' },
];

/**
 * Window event fired when the user asks for a new Reinforce run / training job (sidebar button, Ctrl+N).
 * `detail: { section: 'reinforce' | 'train' }` — the feature views open their "new" form in response.
 */
export const NEW_ITEM_EVENT = 'lc:new-item';
export interface NewItemEventDetail {
  section: AppSection;
}

/** "New …" for a section (default: the current one): a new chat/session, or the Reinforce/Train new-item form. */
export function startNewItem(section?: AppSection): void {
  const s = useApp.getState();
  const target = section ?? s.section;
  if (s.section !== target) s.setSection(target);
  if (target === 'chat' || target === 'code') {
    useApp.getState().newSession();
    focusComposer();
  } else if (typeof window !== 'undefined') {
    window.dispatchEvent(new CustomEvent<NewItemEventDetail>(NEW_ITEM_EVENT, { detail: { section: target } }));
  }
  collapseSidebarIfNarrow();
}

// ───────────────────────────── shared bits used by other shell components ─────────────────────────────

/** Focus the composer textarea once the conversation view has re-rendered. */
export function focusComposer(): void {
  if (typeof window === 'undefined') return;
  window.setTimeout(() => {
    const el = document.querySelector<HTMLTextAreaElement>('.lc-center textarea:not([disabled])');
    el?.focus();
  }, 50);
}

function collapseSidebarIfNarrow(): void {
  if (typeof window === 'undefined' || window.innerWidth >= 900) return;
  const s = useApp.getState();
  if (!s.ui.sidebarCollapsed) s.toggleSidebar();
}

export interface ConfirmDialogProps {
  open: boolean;
  title: string;
  message: ReactNode;
  confirmLabel?: string;
  danger?: boolean;
  onConfirm: () => void | Promise<void>;
  onCancel: () => void;
}

export function ConfirmDialog({
  open,
  title,
  message,
  confirmLabel = 'Confirm',
  danger = false,
  onConfirm,
  onCancel,
}: ConfirmDialogProps) {
  const [busy, setBusy] = useState(false);
  const confirm = async () => {
    if (busy) return;
    setBusy(true);
    try {
      await onConfirm();
    } finally {
      setBusy(false);
    }
  };
  return (
    <Modal
      open={open}
      onClose={onCancel}
      title={title}
      width={440}
      footer={
        <>
          <button type="button" className="lc-btn lc-btn-ghost" onClick={onCancel}>
            Cancel
          </button>
          <button
            type="button"
            className={clsx('lc-btn', danger ? 'lc-btn-danger-solid' : 'lc-btn-primary')}
            onClick={() => void confirm()}
            disabled={busy}
            autoFocus
          >
            {confirmLabel}
          </button>
        </>
      }
    >
      <div className="lc-confirm-message">{message}</div>
    </Modal>
  );
}

function useNow(intervalMs: number): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), intervalMs);
    return () => window.clearInterval(timer);
  }, [intervalMs]);
  return now;
}

/** True when a session of `mode` (not a Reinforce child session) has a running run. */
function modeRunning(s: AppState, mode: Mode): boolean {
  for (const id in s.runtime) {
    if (!s.runtime[id]?.running) continue;
    const summary = s.sessions.find((x) => x.id === id);
    const session = s.sessionsById[id];
    if ((summary?.origin ?? session?.origin) != null) continue;
    if ((summary?.mode ?? session?.mode) === mode) return true;
  }
  return false;
}

// ───────────────────────────── sidebar ─────────────────────────────

export default function Sidebar() {
  const section = useApp((s) => s.section);
  const mode = useApp((s) => s.mode);
  const collapsed = useApp((s) => s.ui.sidebarCollapsed);
  const info = SECTIONS.find((x) => x.id === section) ?? SECTIONS[1];

  return (
    <aside
      className="lc-sidebar"
      data-collapsed={collapsed ? 'true' : 'false'}
      data-section={section}
      aria-label="Sidebar"
      aria-hidden={collapsed || undefined}
      inert={collapsed}
    >
      <div className="lc-sidebar-head">
        <Logo />
        <button
          type="button"
          className="lc-icon-btn"
          onClick={() => useApp.getState().toggleSidebar()}
          title="Collapse sidebar (Ctrl+B)"
          aria-label="Collapse sidebar"
        >
          <PanelLeftClose size={17} />
        </button>
      </div>

      <SectionSwitcher section={section} />

      {info.newLabel && (
        <button type="button" className="lc-new-btn" onClick={() => startNewItem()} title={`${info.newLabel} (Ctrl+N)`}>
          <span className="lc-new-label">{info.newLabel}</span>
          <span className="lc-new-kbd" aria-hidden="true">
            <kbd className="lc-kbd">Ctrl</kbd>
            <kbd className="lc-kbd">N</kbd>
          </span>
          <span className="lc-new-arrow" aria-hidden="true">
            →
          </span>
        </button>
      )}

      {section === 'reinforce' ? (
        <div className="lc-sidebar-feature">
          <ReinforceSidebarList />
        </div>
      ) : section === 'train' ? (
        <div className="lc-sidebar-feature">
          <TrainSidebarList />
        </div>
      ) : section === 'pc' || section === 'library' || section === 'clean' || section === 'data' || section === 'guide' ? null : (
        <SessionBrowser mode={mode} />
      )}

      <SidebarFooter />
    </aside>
  );
}

function SectionSwitcher({ section }: { section: AppSection }) {
  const chatRunning = useApp((s) => modeRunning(s, 'chat'));
  const codeRunning = useApp((s) => modeRunning(s, 'code'));
  const reinforceRunning = useReinforceActive();
  const trainRunning = useTrainingActive();
  const running: Record<AppSection, boolean> = {
    chat: chatRunning,
    code: codeRunning,
    reinforce: reinforceRunning,
    train: trainRunning,
    pc: false,
    library: false,
    clean: false,
    data: false,
    guide: false,
  };

  return (
    <nav className="lc-sections" aria-label="Sections">
      {SECTIONS.map((item, i) => {
        const active = item.id === section;
        return (
          <button
            key={item.id}
            type="button"
            className={clsx('lc-section-tab', active && 'is-active')}
            aria-current={active ? 'page' : undefined}
            title={item.title}
            onClick={() => useApp.getState().setSection(item.id)}
          >
            <span className="lc-section-index">{String(i + 1).padStart(2, '0')}</span>
            <span className="lc-section-label">{item.label}</span>
            {running[item.id] && (
              <span className="lc-section-dot" role="status" aria-label={`${item.label}: running`} title="Running" />
            )}
          </button>
        );
      })}
    </nav>
  );
}

function SessionBrowser({ mode }: { mode: Mode }) {
  const sessions = useApp((s) => s.sessions);
  const activeSessionId = useApp((s) => s.activeSessionId);
  const runtime = useApp((s) => s.runtime);
  const [query, setQuery] = useState('');
  const [pendingDelete, setPendingDelete] = useState<SessionSummary | null>(null);
  const now = useNow(60_000);

  const groups = useMemo(() => {
    const q = query.trim().toLowerCase();
    const filtered = sessions.filter(
      (x) =>
        x.mode === mode &&
        !x.origin &&
        (!q ||
          x.title.toLowerCase().includes(q) ||
          (x.mode === 'code' && !!x.workspace && basename(x.workspace).toLowerCase().includes(q))),
    );
    return groupSessionsByDate(filtered, now);
  }, [sessions, mode, query, now]);

  const onSelect = useCallback((id: string) => {
    void useApp.getState().selectSession(id);
    collapseSidebarIfNarrow();
  }, []);
  const onRename = useCallback((id: string, title: string) => {
    void useApp.getState().renameSession(id, title);
  }, []);
  const onRequestDelete = useCallback((summary: SessionSummary) => setPendingDelete(summary), []);

  const pendingDeleteRunning = pendingDelete ? !!runtime[pendingDelete.id]?.running : false;
  const searchLabel = mode === 'chat' ? 'Search chats' : 'Search sessions';

  return (
    <>
      <div className="lc-search">
        <Search size={13} className="lc-search-icon" aria-hidden="true" />
        <input
          className="lc-search-input"
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Escape' && query) {
              e.preventDefault();
              e.stopPropagation();
              setQuery('');
            }
          }}
          placeholder={searchLabel}
          aria-label={searchLabel}
          spellCheck={false}
        />
        {query && (
          <button
            type="button"
            className="lc-search-clear"
            onClick={() => setQuery('')}
            aria-label="Clear search"
            title="Clear search"
          >
            <X size={13} />
          </button>
        )}
      </div>

      <nav className="lc-session-list" aria-label={mode === 'chat' ? 'Chats' : 'Sessions'}>
        {groups.length === 0 ? (
          <div className="lc-session-empty">
            {query.trim()
              ? 'No matches'
              : mode === 'chat'
                ? 'Your chats will show up here.'
                : 'Your coding sessions will show up here.'}
          </div>
        ) : (
          groups.map((group) => (
            <section key={group.label} className="lc-session-group">
              <div className="lc-session-group-label">{group.label}</div>
              <ul>
                {group.items.map((item) => (
                  <SessionRow
                    key={item.id}
                    summary={item}
                    active={item.id === activeSessionId}
                    running={!!runtime[item.id]?.running}
                    now={now}
                    onSelect={onSelect}
                    onRename={onRename}
                    onRequestDelete={onRequestDelete}
                  />
                ))}
              </ul>
            </section>
          ))
        )}
      </nav>

      <ConfirmDialog
        open={!!pendingDelete}
        title={mode === 'chat' ? 'Delete chat?' : 'Delete session?'}
        message={
          pendingDelete ? (
            <>
              <strong>{pendingDelete.title || 'Untitled'}</strong> will be permanently deleted.
              {pendingDeleteRunning ? ' Its current run will be stopped.' : ''} This can't be undone.
            </>
          ) : null
        }
        confirmLabel="Delete"
        danger
        onCancel={() => setPendingDelete(null)}
        onConfirm={async () => {
          if (!pendingDelete) return;
          const id = pendingDelete.id;
          setPendingDelete(null);
          await useApp.getState().deleteSession(id);
        }}
      />
    </>
  );
}

interface SessionRowProps {
  summary: SessionSummary;
  active: boolean;
  running: boolean;
  now: number;
  onSelect(id: string): void;
  onRename(id: string, title: string): void;
  onRequestDelete(summary: SessionSummary): void;
}

const SessionRow = memo(function SessionRow({
  summary,
  active,
  running,
  now,
  onSelect,
  onRename,
  onRequestDelete,
}: SessionRowProps) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState('');

  const startEdit = () => {
    setDraft(summary.title);
    setEditing(true);
  };
  const finish = (commit: boolean) => {
    if (!editing) return;
    setEditing(false);
    const next = draft.trim();
    if (commit && next && next !== summary.title) onRename(summary.id, next);
  };

  const title = summary.title || 'Untitled';
  const meta =
    summary.mode === 'code'
      ? `${summary.workspace ? basename(summary.workspace) : 'No folder'} · ${formatRelativeTime(summary.updatedAt, now)}`
      : null;
  const tooltip = [title, summary.mode === 'code' ? summary.workspace : null, formatRelativeTime(summary.updatedAt, now)]
    .filter(Boolean)
    .join('\n');

  return (
    <li className={clsx('lc-session-row', active && 'is-active', editing && 'is-editing', running && 'is-running')}>
      {editing ? (
        <input
          className="lc-input lc-session-rename"
          autoFocus
          value={draft}
          maxLength={200}
          aria-label="Title"
          onChange={(e) => setDraft(e.target.value)}
          onFocus={(e) => e.currentTarget.select()}
          onBlur={() => finish(true)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') {
              e.preventDefault();
              finish(true);
            } else if (e.key === 'Escape') {
              e.preventDefault();
              e.stopPropagation();
              finish(false);
            }
          }}
        />
      ) : (
        <>
          <button
            type="button"
            className="lc-session-main"
            onClick={() => onSelect(summary.id)}
            onDoubleClick={startEdit}
            title={tooltip}
            aria-current={active ? 'page' : undefined}
          >
            <span className="lc-session-title">{title}</span>
            {meta && <span className="lc-session-meta">{meta}</span>}
          </button>
          {running && <span className="lc-session-running" role="status" aria-label="Running" title="Running" />}
          <div className="lc-session-actions">
            <button
              type="button"
              className="lc-icon-btn lc-icon-btn-xs"
              onClick={startEdit}
              title="Rename"
              aria-label={`Rename ${title}`}
            >
              <Pencil size={12} />
            </button>
            <button
              type="button"
              className="lc-icon-btn lc-icon-btn-xs"
              onClick={() => onRequestDelete(summary)}
              title="Delete"
              aria-label={`Delete ${title}`}
            >
              <Trash2 size={12} />
            </button>
          </div>
        </>
      )}
    </li>
  );
});

function SidebarFooter() {
  const ollama = useApp((s) => s.ollama);
  const connected = useApp((s) => s.connected);
  const [retrying, setRetrying] = useState(false);

  const retry = async () => {
    if (retrying) return;
    setRetrying(true);
    try {
      await useApp.getState().refreshModels();
    } finally {
      setRetrying(false);
    }
  };

  const state: 'ok' | 'offline' | 'server' | 'unknown' = !connected
    ? 'server'
    : !ollama
      ? 'unknown'
      : ollama.ok
        ? 'ok'
        : 'offline';
  const label = state === 'ok' ? `Ollama ${ollama?.version ?? ''}`.trim() : state === 'server' ? 'Server' : 'Ollama';
  const word = state === 'ok' ? 'Online' : state === 'offline' ? 'Offline' : state === 'server' ? 'Reconnecting' : 'Checking';
  const tooltip =
    state === 'ok'
      ? `Connected to Ollama at ${ollama?.url ?? ''}`
      : state === 'offline'
        ? (ollama?.error ?? `Can't reach Ollama at ${ollama?.url ?? ''}`)
        : state === 'server'
          ? 'Not connected to the Somnus AI DevTool server — reconnecting automatically'
          : 'Checking the Ollama connection';

  return (
    <div className="lc-sidebar-footer">
      <button
        type="button"
        className="lc-icon-btn lc-footer-settings"
        onClick={() => useApp.getState().setSettingsOpen(true)}
        title="Settings (Ctrl+,)"
        aria-label="Settings"
      >
        <Settings size={16} />
      </button>
      <ThemeToggle />
      <div className={clsx('lc-status', `is-${state}`)} title={tooltip} role="status">
        <span className="lc-status-text">{label}</span>
        <span className="lc-status-dot" aria-hidden="true" />
        <span className="lc-status-word">{word}</span>
        {state === 'offline' && (
          <button
            type="button"
            className="lc-icon-btn lc-icon-btn-xs"
            onClick={() => void retry()}
            title="Retry"
            aria-label="Retry connecting to Ollama"
            disabled={retrying}
          >
            <RotateCw size={12} className={retrying ? 'lc-spin' : undefined} />
          </button>
        )}
      </div>
    </div>
  );
}

/** One click between the light and dark look (Settings → Appearance also offers "System"). */
function ThemeToggle() {
  const resolved = useApp((s) => s.ui.resolvedTheme);
  const toLight = resolved !== 'light';
  const label = toLight ? 'Switch to light mode' : 'Switch to dark mode';
  return (
    <button
      type="button"
      className="lc-icon-btn lc-footer-theme"
      onClick={() => void useApp.getState().updateSettings({ theme: toLight ? 'light' : 'dark' })}
      title={label}
      aria-label={label}
    >
      {toLight ? <Sun size={16} /> : <Moon size={16} />}
    </button>
  );
}
