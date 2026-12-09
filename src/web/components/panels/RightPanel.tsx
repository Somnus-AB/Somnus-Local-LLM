import { useCallback, useEffect, useRef, useState, type CSSProperties, type KeyboardEvent, type PointerEvent } from 'react';
import { BookOpen, GitCompare, Globe, ListTodo, Maximize2, Minimize2, SquareTerminal, X, type LucideIcon } from 'lucide-react';
import type { RightPanelTab } from '../../state/storeTypes';
import { selectActiveSession, useApp } from '../../state/store';
import { PANEL_DEFAULT_WIDTH, clampPanelWidth, expandedPanelWidth } from '../../state/devtoolsLogic';
import { useConsoleErrorCount, useDevtoolsInit, useRunningTerminalCount } from '../../state/devtoolsStore';
import BrowserPanel from './BrowserPanel';
import { ChangesPanel, useSessionChanges } from './ChangesPanel';
import { KnowledgePanel } from './KnowledgePanel';
import { TasksPanel } from './TasksPanel';
import TerminalPanel from './TerminalPanel';

/**
 * Right panel (SPEC-PHASE2 §P7): Tasks · Changes · Terminal · Browser. Resizable from its left edge (320 px – 70 % of
 * the window, persisted) with an expand toggle (60 %). Stays mounted while closed so devtools events are handled and
 * the agent can auto-open the Terminal / Browser tab (followAgentPanels).
 */

const TABS: { id: RightPanelTab; label: string; icon: LucideIcon }[] = [
  { id: 'tasks', label: 'Tasks', icon: ListTodo },
  { id: 'changes', label: 'Changes', icon: GitCompare },
  { id: 'terminal', label: 'Terminal', icon: SquareTerminal },
  { id: 'browser', label: 'Browser', icon: Globe },
  { id: 'knowledge', label: 'Knowledge', icon: BookOpen },
];

const WIDTH_KEY = 'localclaude.rightPanelWidth';
const EXPANDED_KEY = 'localclaude.rightPanelExpanded';

function viewportWidth(): number {
  return typeof window === 'undefined' ? 1440 : window.innerWidth;
}

function loadWidth(): number {
  try {
    const v = Number(window.localStorage.getItem(WIDTH_KEY));
    if (Number.isFinite(v) && v > 0) return v;
  } catch {
    /* storage unavailable */
  }
  return PANEL_DEFAULT_WIDTH;
}

function loadExpanded(): boolean {
  try {
    return window.localStorage.getItem(EXPANDED_KEY) === '1';
  } catch {
    return false;
  }
}

function persist(key: string, value: string) {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    /* storage unavailable */
  }
}

export default function RightPanel() {
  useDevtoolsInit();
  const tab = useApp((s) => s.ui.rightPanel);
  const setRightPanel = useApp((s) => s.setRightPanel);
  const session = useApp(selectActiveSession);
  const sessionId = useApp((s) => s.activeSessionId);
  const runningProcesses = useApp((s) =>
    sessionId ? s.processes.reduce((n, p) => (p.sessionId === sessionId && p.status === 'running' ? n + 1 : n), 0) : 0,
  );
  const runningTerminals = useRunningTerminalCount(sessionId);
  const consoleErrors = useConsoleErrorCount(sessionId);
  const changes = useSessionChanges(session);
  const knowledgeInbox = useApp((s) => s.knowledgeInbox);

  const [width, setWidth] = useState(loadWidth);
  const [expanded, setExpanded] = useState(loadExpanded);
  const [vw, setVw] = useState(viewportWidth);
  const [dragging, setDragging] = useState(false);
  const drag = useRef<{ startX: number; startWidth: number } | null>(null);
  const tabRefs = useRef<Record<RightPanelTab, HTMLButtonElement | null>>({
    tasks: null,
    changes: null,
    terminal: null,
    browser: null,
    knowledge: null,
  });

  useEffect(() => {
    const onResize = () => setVw(viewportWidth());
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, []);

  const effectiveWidth = expanded ? expandedPanelWidth(vw) : clampPanelWidth(width, vw);

  const setExpandedPersist = useCallback((value: boolean) => {
    setExpanded(value);
    persist(EXPANDED_KEY, value ? '1' : '0');
  }, []);

  const onPointerDown = (e: PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    drag.current = { startX: e.clientX, startWidth: effectiveWidth };
    if (expanded) {
      setWidth(effectiveWidth);
      setExpandedPersist(false);
    }
    setDragging(true);
  };
  const onPointerMove = (e: PointerEvent<HTMLDivElement>) => {
    if (!drag.current) return;
    const next = drag.current.startWidth + (drag.current.startX - e.clientX);
    setWidth(clampPanelWidth(next, viewportWidth()));
  };
  const onPointerUp = (e: PointerEvent<HTMLDivElement>) => {
    if (!drag.current) return;
    drag.current = null;
    setDragging(false);
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
    setWidth((w) => {
      persist(WIDTH_KEY, String(Math.round(w)));
      return w;
    });
  };
  const onResizerKey = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
    e.preventDefault();
    const step = e.shiftKey ? 60 : 20;
    const next = clampPanelWidth(effectiveWidth + (e.key === 'ArrowLeft' ? step : -step), viewportWidth());
    if (expanded) setExpandedPersist(false);
    setWidth(next);
    persist(WIDTH_KEY, String(next));
  };

  if (tab === null) return null;

  const todos = session?.todos ?? [];
  const todoDone = todos.filter((t) => t.status === 'completed').length;
  const terminalCount = runningTerminals + runningProcesses;
  const counts: Record<RightPanelTab, string | null> = {
    tasks: todos.length ? `${todoDone}/${todos.length}` : null,
    changes: changes.files.length ? String(changes.files.length) : null,
    terminal: terminalCount ? String(terminalCount) : null,
    browser: consoleErrors ? String(consoleErrors) : null,
    knowledge: knowledgeInbox ? String(knowledgeInbox) : null,
  };
  const countTitles: Record<RightPanelTab, string | undefined> = {
    tasks: undefined,
    changes: undefined,
    terminal: terminalCount ? `${terminalCount} running` : undefined,
    browser: consoleErrors ? `${consoleErrors} console error${consoleErrors === 1 ? '' : 's'}` : undefined,
    knowledge: knowledgeInbox ? `${knowledgeInbox} card${knowledgeInbox === 1 ? '' : 's'} to review` : undefined,
  };

  const onTabKey = (e: KeyboardEvent<HTMLButtonElement>) => {
    if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
    e.preventDefault();
    const i = TABS.findIndex((t) => t.id === tab);
    const next = TABS[(i + (e.key === 'ArrowRight' ? 1 : TABS.length - 1)) % TABS.length].id;
    setRightPanel(next);
    tabRefs.current[next]?.focus();
  };

  const fill = tab === 'terminal' || tab === 'browser';
  const style: CSSProperties = { width: effectiveWidth, maxWidth: '100vw' };

  return (
    <aside
      className="lc-rp"
      style={style}
      aria-label="Session panel"
      data-expanded={expanded || undefined}
      data-dragging={dragging || undefined}
    >
      <div
        className="lc-rp-resizer"
        role="separator"
        aria-orientation="vertical"
        aria-label="Resize panel"
        aria-valuenow={effectiveWidth}
        aria-valuemin={clampPanelWidth(0, vw)}
        aria-valuemax={clampPanelWidth(Number.MAX_SAFE_INTEGER, vw)}
        tabIndex={0}
        data-dragging={dragging || undefined}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
        onDoubleClick={() => {
          setExpandedPersist(false);
          setWidth(PANEL_DEFAULT_WIDTH);
          persist(WIDTH_KEY, String(PANEL_DEFAULT_WIDTH));
        }}
        onKeyDown={onResizerKey}
        title="Drag to resize · double-click to reset"
      />
      <div className="lc-rp-header">
        <div className="lc-rp-tabs" role="tablist" aria-label="Panels">
          {TABS.map((t) => {
            const Icon = t.icon;
            const selected = t.id === tab;
            return (
              <button
                key={t.id}
                ref={(el) => {
                  tabRefs.current[t.id] = el;
                }}
                type="button"
                role="tab"
                id={`lc-rp-tab-${t.id}`}
                aria-selected={selected}
                aria-controls="lc-rp-body"
                tabIndex={selected ? 0 : -1}
                className="lc-rp-tab"
                data-selected={selected || undefined}
                onClick={() => setRightPanel(t.id)}
                onKeyDown={onTabKey}
                title={t.label}
              >
                <Icon size={14} aria-hidden />
                <span>{t.label}</span>
                {counts[t.id] && (
                  <span
                    className="lc-rp-tab-count"
                    data-live={(t.id === 'terminal' && terminalCount > 0) || undefined}
                    data-tone={t.id === 'browser' ? 'danger' : undefined}
                    title={countTitles[t.id]}
                  >
                    {counts[t.id]}
                  </span>
                )}
              </button>
            );
          })}
        </div>
        <button
          type="button"
          className="lc-icon-btn lc-rp-expand"
          onClick={() => setExpandedPersist(!expanded)}
          title={expanded ? 'Restore panel width' : 'Expand panel'}
          aria-label={expanded ? 'Restore panel width' : 'Expand panel'}
          aria-pressed={expanded}
        >
          {expanded ? <Minimize2 size={15} aria-hidden /> : <Maximize2 size={15} aria-hidden />}
        </button>
        <button
          type="button"
          className="lc-icon-btn lc-rp-close"
          onClick={() => setRightPanel(null)}
          title="Close panel"
          aria-label="Close panel"
        >
          <X size={16} aria-hidden />
        </button>
      </div>
      <div
        className="lc-rp-body"
        id="lc-rp-body"
        role="tabpanel"
        aria-labelledby={`lc-rp-tab-${tab}`}
        data-fill={fill || undefined}
      >
        {tab === 'tasks' && <TasksPanel session={session} />}
        {tab === 'changes' && <ChangesPanel session={session} />}
        {tab === 'terminal' && <TerminalPanel sessionId={sessionId} />}
        {tab === 'browser' && <BrowserPanel sessionId={sessionId} />}
        {tab === 'knowledge' && <KnowledgePanel session={session} />}
      </div>
    </aside>
  );
}
