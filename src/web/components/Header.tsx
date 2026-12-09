import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type ComponentType,
  type KeyboardEvent as ReactKeyboardEvent,
  type ReactNode,
} from 'react';
import { clsx } from 'clsx';
import {
  ChevronDown,
  Ellipsis,
  Eraser,
  Folder,
  FolderPlus,
  GitCompare,
  Globe,
  ListTodo,
  PanelLeftOpen,
  Shrink,
  SquarePen,
  SquareTerminal,
  Trash2,
} from 'lucide-react';
import type { ChatMessage } from '../../shared/protocol';
import { basename, shortModelName } from '../lib/format';
import { selectActiveSession, selectCurrentSettings, selectCurrentWorkspace, useApp } from '../state/store';
import type { RightPanelTab } from '../state/storeTypes';
import { Popover } from './common/Popover';
import { BookOpen } from 'lucide-react';
import { useConsoleErrorCount, useRunningTerminalCount } from './liveActivity';
import { ConfirmDialog, focusComposer } from './Sidebar';

const changedFilesCache = new WeakMap<ChatMessage[], number>();

/** Number of distinct files changed by edit tools in a message list (memoized per messages array). */
function countChangedFiles(messages: ChatMessage[]): number {
  const cached = changedFilesCache.get(messages);
  if (cached !== undefined) return cached;
  const paths = new Set<string>();
  for (const m of messages) {
    if (m.role === 'tool' && m.display?.kind === 'diff') paths.add(m.display.path);
  }
  changedFilesCache.set(messages, paths.size);
  return paths.size;
}

export default function Header() {
  const mode = useApp((s) => s.mode);
  const sessionId = useApp((s) => s.activeSessionId);
  const title = useApp(
    (s) => selectActiveSession(s)?.title ?? s.sessions.find((x) => x.id === s.activeSessionId)?.title ?? null,
  );
  const loaded = useApp((s) => selectActiveSession(s) !== null);
  const messageCount = useApp((s) => selectActiveSession(s)?.messages.length ?? 0);
  const workspace = useApp(selectCurrentWorkspace);
  const model = useApp((s) => selectCurrentSettings(s).model);
  const modelInstalled = useApp((s) => {
    const name = selectCurrentSettings(s).model;
    return !name || s.models.length === 0 || s.models.some((m) => m.name === name);
  });
  const running = useApp((s) => !!(s.activeSessionId && s.runtime[s.activeSessionId]?.running));
  const sidebarCollapsed = useApp((s) => s.ui.sidebarCollapsed);
  const rightPanel = useApp((s) => s.ui.rightPanel);
  const todoStats = useApp((s) => {
    const session = selectActiveSession(s);
    if (!session || session.todos.length === 0) return '';
    const done = session.todos.filter((t) => t.status === 'completed').length;
    return `${done}/${session.todos.length}`;
  });
  const changedFiles = useApp((s) => {
    const session = selectActiveSession(s);
    return session ? countChangedFiles(session.messages) : 0;
  });
  const runningProcesses = useApp((s) =>
    s.activeSessionId
      ? s.processes.filter((p) => p.sessionId === s.activeSessionId && p.status === 'running').length
      : 0,
  );
  const devtoolsSessionId = mode === 'code' ? sessionId : null;
  const runningTerminals = useRunningTerminalCount(devtoolsSessionId);
  const consoleErrors = useConsoleErrorCount(devtoolsSessionId);
  const knowledgeInbox = useApp((s) => s.knowledgeInbox);

  const [editing, setEditing] = useState(false);
  const [draftTitle, setDraftTitle] = useState('');
  const [menuOpen, setMenuOpen] = useState(false);
  const [confirm, setConfirm] = useState<null | 'clear' | 'delete'>(null);
  const menuButtonRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    setEditing(false);
    setMenuOpen(false);
  }, [sessionId]);

  useEffect(() => {
    if (!menuOpen) return;
    const timer = window.setTimeout(() => {
      document
        .querySelector<HTMLElement>('.lc-header-menu [role="menuitem"]:not([aria-disabled="true"])')
        ?.focus();
    }, 0);
    return () => window.clearTimeout(timer);
  }, [menuOpen]);

  const closeMenu = useCallback(() => setMenuOpen(false), []);

  const startEdit = () => {
    if (!sessionId || title === null) return;
    setDraftTitle(title);
    setEditing(true);
  };
  const finishEdit = (commit: boolean) => {
    if (!editing) return;
    setEditing(false);
    const next = draftTitle.trim();
    if (commit && sessionId && next && next !== title) void useApp.getState().renameSession(sessionId, next);
  };

  const onMenuKeyDown = (e: ReactKeyboardEvent<HTMLDivElement>) => {
    if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(e.key)) return;
    e.preventDefault();
    const items = Array.from(
      e.currentTarget.querySelectorAll<HTMLElement>('[role="menuitem"]:not([aria-disabled="true"])'),
    );
    if (items.length === 0) return;
    const idx = items.indexOf(document.activeElement as HTMLElement);
    let next = 0;
    if (e.key === 'ArrowDown') next = idx < 0 ? 0 : (idx + 1) % items.length;
    else if (e.key === 'ArrowUp') next = idx <= 0 ? items.length - 1 : idx - 1;
    else if (e.key === 'End') next = items.length - 1;
    items[next].focus();
  };

  const canCompact = !!sessionId && loaded && !running && messageCount >= 4;
  const canClear = !!sessionId && loaded && !running && messageCount > 0;
  const noun = mode === 'chat' ? 'chat' : 'session';
  const terminalCount = runningProcesses + runningTerminals;

  return (
    <header className="lc-header">
      <div className="lc-header-left">
        {sidebarCollapsed && (
          <>
            <button
              type="button"
              className="lc-icon-btn"
              onClick={() => useApp.getState().toggleSidebar()}
              title="Open sidebar (Ctrl+B)"
              aria-label="Open sidebar"
            >
              <PanelLeftOpen size={17} />
            </button>
            <button
              type="button"
              className="lc-icon-btn"
              onClick={() => {
                useApp.getState().newSession();
                focusComposer();
              }}
              title={`New ${noun} (Ctrl+N)`}
              aria-label={`New ${noun}`}
            >
              <SquarePen size={16} />
            </button>
            <span className="lc-header-divider" aria-hidden="true" />
          </>
        )}

        <span className="lc-header-section" aria-hidden="true">
          {mode === 'chat' ? '01 · Chat' : '02 · Code'}
        </span>

        {sessionId ? (
          editing ? (
            <input
              className="lc-input lc-header-title-input"
              autoFocus
              value={draftTitle}
              maxLength={200}
              aria-label="Conversation title"
              onChange={(e) => setDraftTitle(e.target.value)}
              onFocus={(e) => e.currentTarget.select()}
              onBlur={() => finishEdit(true)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  e.preventDefault();
                  finishEdit(true);
                } else if (e.key === 'Escape') {
                  e.preventDefault();
                  e.stopPropagation();
                  finishEdit(false);
                }
              }}
            />
          ) : (
            <button
              type="button"
              className="lc-header-title"
              onClick={startEdit}
              title={title ? `${title}\nClick to rename` : undefined}
              disabled={title === null}
            >
              {title ?? 'Loading…'}
            </button>
          )
        ) : (
          <span className="lc-header-title is-draft">{mode === 'chat' ? 'New chat' : 'New session'}</span>
        )}

        {mode === 'code' && (
          <button
            type="button"
            className={clsx('lc-hud-label', 'lc-ws-chip', !workspace && 'is-empty')}
            onClick={() => useApp.getState().setWorkspacePickerOpen(true)}
            title={workspace ? `${workspace}\nClick to change the project folder` : 'Choose a project folder'}
            aria-label={workspace ? `Project folder: ${workspace}` : 'Choose a project folder'}
          >
            {workspace ? <Folder size={12} aria-hidden="true" /> : <FolderPlus size={12} aria-hidden="true" />}
            <span className="lc-ws-chip-text">{workspace ? basename(workspace) : 'Choose folder'}</span>
            <ChevronDown size={11} aria-hidden="true" />
          </button>
        )}

        {model ? (
          <span
            className={clsx('lc-badge lc-model-badge', !modelInstalled && 'is-warning')}
            title={modelInstalled ? `Model: ${model}` : `${model} is not installed in Ollama`}
          >
            {shortModelName(model)}
          </span>
        ) : (
          <span className="lc-badge lc-model-badge is-warning" title="No model selected">
            No model
          </span>
        )}
      </div>

      <div className="lc-header-right">
        {mode === 'code' && (
          <div className="lc-header-toggles">
            <PanelToggle tab="tasks" label="Tasks" icon={ListTodo} count={todoStats} active={rightPanel === 'tasks'} />
            <PanelToggle
              tab="changes"
              label="Changes"
              icon={GitCompare}
              count={changedFiles > 0 ? String(changedFiles) : ''}
              active={rightPanel === 'changes'}
            />
            <PanelToggle
              tab="terminal"
              label="Terminal"
              icon={SquareTerminal}
              count={terminalCount > 0 ? String(terminalCount) : ''}
              countLabel="running"
              active={rightPanel === 'terminal'}
            />
            <PanelToggle
              tab="browser"
              label="Browser"
              icon={Globe}
              count={consoleErrors > 0 ? String(consoleErrors) : ''}
              countLabel={consoleErrors === 1 ? 'console error' : 'console errors'}
              tone="danger"
              active={rightPanel === 'browser'}
            />
            <PanelToggle
              tab="knowledge"
              label="Knowledge"
              icon={BookOpen}
              count={knowledgeInbox > 0 ? String(knowledgeInbox) : ''}
              countLabel={knowledgeInbox === 1 ? 'card to review' : 'cards to review'}
              active={rightPanel === 'knowledge'}
            />
          </div>
        )}

        <button
          ref={menuButtonRef}
          type="button"
          className="lc-icon-btn"
          onClick={() => setMenuOpen((open) => !open)}
          title="More actions"
          aria-label="More actions"
          aria-haspopup="menu"
          aria-expanded={menuOpen}
        >
          <Ellipsis size={17} />
        </button>
        <Popover
          open={menuOpen}
          onClose={closeMenu}
          anchorRef={menuButtonRef}
          placement="bottom-end"
          className="lc-header-menu"
        >
          <div role="menu" aria-label="Conversation actions" onKeyDown={onMenuKeyDown}>
            <div className="lc-menu-label">Conversation</div>
            <MenuItem
              icon={<Shrink size={14} />}
              label="Compact conversation"
              disabled={!canCompact}
              hint={
                !sessionId
                  ? 'Start a conversation first'
                  : running
                    ? 'Not available while a run is active'
                    : messageCount < 4
                      ? 'Needs a longer conversation'
                      : 'Summarize older messages to free up context'
              }
              onSelect={() => {
                closeMenu();
                void useApp.getState().compactSession();
              }}
            />
            <MenuItem
              icon={<Eraser size={14} />}
              label="Clear conversation"
              disabled={!canClear}
              hint={
                !sessionId
                  ? 'Start a conversation first'
                  : running
                    ? 'Not available while a run is active'
                    : 'Remove all messages from this conversation'
              }
              onSelect={() => {
                closeMenu();
                setConfirm('clear');
              }}
            />
            <div className="lc-menu-sep" role="separator" />
            <MenuItem
              icon={<Trash2 size={14} />}
              label={`Delete ${noun}`}
              danger
              disabled={!sessionId}
              hint={sessionId ? `Permanently delete this ${noun}` : 'Start a conversation first'}
              onSelect={() => {
                closeMenu();
                setConfirm('delete');
              }}
            />
          </div>
        </Popover>
      </div>

      <ConfirmDialog
        open={confirm === 'clear'}
        title="Clear conversation?"
        message="All messages in this conversation will be removed. Settings and the project folder are kept. This can't be undone."
        confirmLabel="Clear"
        danger
        onCancel={() => setConfirm(null)}
        onConfirm={async () => {
          setConfirm(null);
          await useApp.getState().clearSession();
        }}
      />
      <ConfirmDialog
        open={confirm === 'delete'}
        title={`Delete ${noun}?`}
        message={
          <>
            <strong>{title ?? 'This conversation'}</strong> will be permanently deleted.
            {running ? ' Its current run will be stopped.' : ''} This can't be undone.
          </>
        }
        confirmLabel="Delete"
        danger
        onCancel={() => setConfirm(null)}
        onConfirm={async () => {
          const id = sessionId;
          setConfirm(null);
          if (id) await useApp.getState().deleteSession(id);
        }}
      />
    </header>
  );
}

function PanelToggle({
  tab,
  label,
  icon: Icon,
  count,
  countLabel,
  tone,
  active,
}: {
  tab: RightPanelTab;
  label: string;
  icon: ComponentType<{ size?: number; 'aria-hidden'?: boolean | 'true' }>;
  count: string;
  countLabel?: string;
  tone?: 'danger';
  active: boolean;
}) {
  return (
    <button
      type="button"
      className={clsx('lc-panel-toggle', active && 'is-active')}
      onClick={() => {
        const s = useApp.getState();
        s.setRightPanel(s.ui.rightPanel === tab ? null : tab);
      }}
      title={active ? `Hide ${label}` : `Show ${label}`}
      aria-label={count ? `${label} (${count}${countLabel ? ` ${countLabel}` : ''})` : label}
      aria-pressed={active}
    >
      <Icon size={15} aria-hidden="true" />
      <span className="lc-panel-toggle-label">{label}</span>
      {count && (
        <span className="lc-panel-toggle-count" data-tone={tone}>
          {count}
        </span>
      )}
    </button>
  );
}

function MenuItem({
  icon,
  label,
  disabled = false,
  danger = false,
  hint,
  onSelect,
}: {
  icon: ReactNode;
  label: string;
  disabled?: boolean;
  danger?: boolean;
  hint?: string;
  onSelect: () => void;
}) {
  return (
    <button
      type="button"
      role="menuitem"
      className={clsx('lc-menu-item', danger && 'lc-menu-danger')}
      aria-disabled={disabled || undefined}
      title={hint}
      onClick={() => {
        if (!disabled) onSelect();
      }}
    >
      {icon}
      <span>{label}</span>
    </button>
  );
}
