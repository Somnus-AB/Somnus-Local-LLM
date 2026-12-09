import '@xterm/xterm/css/xterm.css';
import { memo, useEffect, useId, useMemo, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from 'react';
import { FitAddon } from '@xterm/addon-fit';
import { Terminal as XTerm, type ITheme } from '@xterm/xterm';
import { Bot, Plus, SquareTerminal, X } from 'lucide-react';
import { useShallow } from 'zustand/react/shallow';
import type { ProcessInfo, TerminalInfo } from '../../../shared/protocol';
import { devtoolsApi } from '../../api/devtoolsApi';
import { socket } from '../../api/ws';
import { shortenPath } from '../../lib/format';
import {
  estimateTerminalSize,
  mergeReplay,
  parseTerminalTabKey,
  pickTerminalTab,
  sortProcesses,
  sortTerminals,
  terminalStatusLabel,
  terminalTabKey,
} from '../../state/devtoolsLogic';
import {
  resizeTerminal,
  sendTerminalInput,
  useDevtools,
  useDevtoolsInit,
  useSessionTerminals,
} from '../../state/devtoolsStore';
import { useApp } from '../../state/store';
import { copyText } from '../messages/CopyButton';
import { ProcessLogView, processStatus } from './ProcessesPanel';

/**
 * Terminal tab (SPEC-PHASE2 §P7): sub-tabs for the session's terminals (live xterm, user and agent) and background
 * processes (read-only logs), plus "+" to open a terminal in the session's project folder.
 */

const EMPTY_PROCESSES: ProcessInfo[] = [];
/** A focus request (tab click / new terminal) is honored by a terminal view mounting within this window */
const FOCUS_WINDOW_MS = 4000;

const SHELL_LABELS: Record<TerminalInfo['shell'], string> = {
  powershell: 'PowerShell',
  cmd: 'cmd',
  bash: 'Bash',
};

const DARK_ANSI: ITheme = {
  black: '#2b2b2b',
  red: '#ff6b6b',
  green: '#7ee2a8',
  yellow: '#f0c674',
  blue: '#82aaff',
  magenta: '#c792ea',
  cyan: '#89ddff',
  white: '#d6d6d6',
  brightBlack: '#6e6e6e',
  brightRed: '#ff8f8f',
  brightGreen: '#a6f0c6',
  brightYellow: '#ffe08a',
  brightBlue: '#a9c7ff',
  brightMagenta: '#ddb6f6',
  brightCyan: '#b4ecff',
  brightWhite: '#ffffff',
};

const LIGHT_ANSI: ITheme = {
  black: '#0a0a0a',
  red: '#c62828',
  green: '#1b7f4b',
  yellow: '#8a6100',
  blue: '#1f5fbf',
  magenta: '#8e3fb0',
  cyan: '#0b7285',
  white: '#6b6b6b',
  brightBlack: '#555555',
  brightRed: '#e53935',
  brightGreen: '#2e9e5f',
  brightYellow: '#a67c00',
  brightBlue: '#2f74d9',
  brightMagenta: '#a45cc4',
  brightCyan: '#1098ad',
  brightWhite: '#1a1a1a',
};

let colorProbe: CanvasRenderingContext2D | null | undefined;

/** Resolves a CSS color (e.g. a token value) to a form xterm parses (#rrggbb / rgba()). */
function cssColor(value: string, fallback: string): string {
  const v = value.trim();
  if (!v) return fallback;
  if (colorProbe === undefined) {
    try {
      colorProbe = document.createElement('canvas').getContext('2d');
    } catch {
      colorProbe = null;
    }
  }
  if (!colorProbe) return v;
  colorProbe.fillStyle = fallback;
  colorProbe.fillStyle = v;
  return String(colorProbe.fillStyle);
}

function xtermTheme(el: HTMLElement, light: boolean): ITheme {
  const cs = getComputedStyle(el);
  const background = cssColor(cs.getPropertyValue('--code-bg'), light ? '#fafafa' : '#0c0c0c');
  const foreground = cssColor(cs.getPropertyValue('--text'), light ? '#0a0a0a' : '#ffffff');
  return {
    background,
    foreground,
    cursor: foreground,
    cursorAccent: background,
    selectionBackground: light ? 'rgba(10, 10, 10, 0.18)' : 'rgba(255, 255, 255, 0.24)',
    selectionInactiveBackground: light ? 'rgba(10, 10, 10, 0.1)' : 'rgba(255, 255, 255, 0.12)',
    scrollbarSliderBackground: light ? 'rgba(10, 10, 10, 0.16)' : 'rgba(255, 255, 255, 0.14)',
    scrollbarSliderHoverBackground: light ? 'rgba(10, 10, 10, 0.28)' : 'rgba(255, 255, 255, 0.24)',
    scrollbarSliderActiveBackground: light ? 'rgba(10, 10, 10, 0.36)' : 'rgba(255, 255, 255, 0.32)',
    ...(light ? LIGHT_ANSI : DARK_ANSI),
  };
}

function monoFont(el: HTMLElement): string {
  return (
    getComputedStyle(el).getPropertyValue('--font-mono').trim() ||
    "'Geist Mono Variable', 'Geist Mono', 'Cascadia Code', Consolas, monospace"
  );
}

function isWindowsClient(): boolean {
  return typeof navigator !== 'undefined' && /Windows/i.test(navigator.userAgent);
}

/** Ctrl+Shift+C copies; Ctrl+C with a selection copies instead of interrupting; Ctrl(+Shift)+V pastes natively. */
function handleTerminalKey(ev: KeyboardEvent, term: XTerm): boolean {
  if (ev.type !== 'keydown') return true;
  const mod = ev.ctrlKey || ev.metaKey;
  const key = ev.key.toLowerCase();
  if (mod && ev.shiftKey && key === 'c') {
    const selection = term.getSelection();
    if (selection) void copyText(selection);
    ev.preventDefault();
    return false;
  }
  if (mod && !ev.shiftKey && !ev.altKey && key === 'c' && term.hasSelection()) {
    void copyText(term.getSelection());
    term.clearSelection();
    ev.preventDefault();
    return false;
  }
  // Let the browser fire its native paste event; xterm's paste handler sends the text.
  if (mod && !ev.altKey && key === 'v') return false;
  return true;
}

export interface TerminalPanelProps {
  sessionId: string | null;
}

export default function TerminalPanel({ sessionId }: TerminalPanelProps) {
  useDevtoolsInit();
  const uid = useId();
  const terminals = useSessionTerminals(sessionId);
  const processes = useApp(
    useShallow((s) => (sessionId ? s.processes.filter((p) => p.sessionId === sessionId) : EMPTY_PROCESSES)),
  );
  const selected = useDevtools((s) => (sessionId ? s.selectedTerminalTab[sessionId] : undefined));
  const bodyRef = useRef<HTMLDivElement>(null);
  const [focusAt, setFocusAt] = useState(0);

  const sortedTerminals = useMemo(() => sortTerminals(terminals), [terminals]);
  const sortedProcesses = useMemo(() => sortProcesses(processes), [processes]);
  const activeKey = pickTerminalTab(selected, terminals, processes);
  const active = parseTerminalTabKey(activeKey);
  const activeTerminal = active?.kind === 'terminal' ? (terminals.find((t) => t.id === active.id) ?? null) : null;
  const activeProcess = active?.kind === 'process' ? (processes.find((p) => p.id === active.id) ?? null) : null;

  if (!sessionId) {
    return (
      <div className="lc-dt-empty">
        <SquareTerminal size={22} aria-hidden className="lc-dt-empty-icon" />
        <div className="lc-dt-empty-eyebrow">Terminal</div>
        <div className="lc-dt-empty-text">
          Start a session to open terminals. Terminals the agent opens and background processes it starts appear here.
        </div>
      </div>
    );
  }

  const openTerminal = () => {
    const el = bodyRef.current;
    const size = el ? estimateTerminalSize(el.clientWidth - 20, el.clientHeight - 40) : undefined;
    useDevtools.getState().createTerminal(sessionId, size);
    setFocusAt(Date.now());
  };

  const select = (key: string) => {
    useDevtools.getState().selectTerminalTab(sessionId, key);
    setFocusAt(Date.now());
  };

  const keys = [
    ...sortedTerminals.map((t) => terminalTabKey('terminal', t.id)),
    ...sortedProcesses.map((p) => terminalTabKey('process', p.id)),
  ];
  const tabDomId = (key: string) => `${uid}-tab-${key.replace(/[^a-zA-Z0-9_-]/g, '_')}`;

  const onTabKey = (e: ReactKeyboardEvent<HTMLButtonElement>) => {
    if ((e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') || keys.length === 0) return;
    e.preventDefault();
    const i = Math.max(0, keys.indexOf(activeKey ?? ''));
    const next = keys[(i + (e.key === 'ArrowRight' ? 1 : keys.length - 1)) % keys.length];
    useDevtools.getState().selectTerminalTab(sessionId, next);
    requestAnimationFrame(() => document.getElementById(tabDomId(next))?.focus());
  };

  return (
    <div className="lc-dt-term">
      <div className="lc-dt-subtabs" role="tablist" aria-label="Terminals and processes">
        {sortedTerminals.map((t) => {
          const key = terminalTabKey('terminal', t.id);
          const isSelected = key === activeKey;
          const dot = t.status === 'running' ? 'running' : t.exitCode ? 'failed' : 'exited';
          return (
            <div key={key} className="lc-dt-subtab" data-selected={isSelected || undefined}>
              <button
                id={tabDomId(key)}
                type="button"
                role="tab"
                aria-selected={isSelected}
                tabIndex={isSelected ? 0 : -1}
                className="lc-dt-subtab-btn"
                onClick={() => select(key)}
                onKeyDown={onTabKey}
                title={`${t.name} · ${terminalStatusLabel(t)}\n${t.cwd}`}
              >
                <span className="lc-dt-dot" data-state={dot} aria-hidden />
                <span className="lc-dt-subtab-label">{t.name}</span>
                {t.createdBy === 'agent' && (
                  <span className="lc-dt-tag" title="Opened by the agent">
                    <Bot size={10} aria-hidden />
                    Agent
                  </span>
                )}
              </button>
              <button
                type="button"
                className="lc-dt-subtab-close"
                onClick={() => useDevtools.getState().closeTerminal(t.id)}
                title={t.status === 'running' ? `Close ${t.name} (ends its shell)` : `Close ${t.name}`}
                aria-label={`Close ${t.name}`}
              >
                <X size={12} aria-hidden />
              </button>
            </div>
          );
        })}
        {sortedProcesses.map((p) => {
          const key = terminalTabKey('process', p.id);
          const isSelected = key === activeKey;
          const { state, label } = processStatus(p);
          return (
            <div key={key} className="lc-dt-subtab is-process" data-selected={isSelected || undefined}>
              <button
                id={tabDomId(key)}
                type="button"
                role="tab"
                aria-selected={isSelected}
                tabIndex={isSelected ? 0 : -1}
                className="lc-dt-subtab-btn"
                onClick={() => select(key)}
                onKeyDown={onTabKey}
                title={`${p.command}\n${label} · background process ${p.id}`}
              >
                <span className="lc-dt-dot" data-state={state === 'ok' ? 'exited' : state} aria-hidden />
                <span className="lc-dt-subtab-label">{p.name || p.command}</span>
                <span className="lc-dt-subtab-id">{p.id}</span>
              </button>
            </div>
          );
        })}
        <button
          type="button"
          className="lc-dt-subtab-add"
          onClick={openTerminal}
          title="New terminal in the project folder"
          aria-label="New terminal"
        >
          <Plus size={14} aria-hidden />
        </button>
      </div>
      <div
        className="lc-dt-term-body"
        ref={bodyRef}
        role="tabpanel"
        aria-labelledby={activeKey ? tabDomId(activeKey) : undefined}
      >
        {activeTerminal ? (
          <XtermView key={activeTerminal.id} terminal={activeTerminal} focusAt={focusAt} />
        ) : activeProcess ? (
          <ProcessLogView key={activeProcess.id} proc={activeProcess} />
        ) : (
          <div className="lc-dt-empty">
            <SquareTerminal size={22} aria-hidden className="lc-dt-empty-icon" />
            <div className="lc-dt-empty-eyebrow">No terminals</div>
            <div className="lc-dt-empty-text">
              Open a terminal in the project folder, or let the agent open one for interactive programs. Dev servers
              and watchers the agent starts appear here too.
            </div>
            <button type="button" className="lc-btn lc-dt-cta" onClick={openTerminal}>
              Open terminal <span aria-hidden>→</span>
            </button>
          </div>
        )}
      </div>
    </div>
  );
}

const XtermView = memo(function XtermView({ terminal, focusAt }: { terminal: TerminalInfo; focusAt: number }) {
  const hostRef = useRef<HTMLDivElement>(null);
  const termRef = useRef<XTerm | null>(null);
  const running = terminal.status === 'running';
  const runningRef = useRef(running);
  runningRef.current = running;
  const resolvedTheme = useApp((s) => s.ui.resolvedTheme);
  const themeRef = useRef(resolvedTheme);
  themeRef.current = resolvedTheme;
  const sizeRef = useRef({ cols: terminal.cols, rows: terminal.rows });
  const [replay, setReplay] = useState<'loading' | 'ready' | 'failed'>('loading');
  const id = terminal.id;

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    let disposed = false;

    const term = new XTerm({
      fontFamily: monoFont(host),
      fontSize: 13,
      lineHeight: 1.15,
      cursorBlink: runningRef.current,
      disableStdin: !runningRef.current,
      scrollback: 10_000,
      theme: xtermTheme(host, themeRef.current === 'light'),
      ...(isWindowsClient() ? { windowsPty: { backend: 'conpty' as const } } : {}),
    });
    const fit = new FitAddon();
    term.loadAddon(fit);
    term.open(host);
    termRef.current = term;

    let sizeTimer: ReturnType<typeof setTimeout> | undefined;
    const syncSize = () => {
      clearTimeout(sizeTimer);
      sizeTimer = setTimeout(() => {
        if (disposed || !runningRef.current) return;
        const { cols, rows } = term;
        if (cols === sizeRef.current.cols && rows === sizeRef.current.rows) return;
        sizeRef.current = { cols, rows };
        resizeTerminal(id, cols, rows);
      }, 60);
    };
    const doFit = () => {
      if (disposed || host.clientWidth < 24 || host.clientHeight < 24) return;
      try {
        fit.fit();
      } catch {
        return;
      }
      syncSize();
    };

    let copyTimer: ReturnType<typeof setTimeout> | undefined;
    const subscriptions = [
      term.onData((data) => {
        if (runningRef.current) sendTerminalInput(id, data);
      }),
      term.onSelectionChange(() => {
        clearTimeout(copyTimer);
        copyTimer = setTimeout(() => {
          if (disposed) return;
          const text = term.getSelection();
          if (text) void copyText(text);
        }, 250);
      }),
    ];
    term.attachCustomKeyEventHandler((ev) => handleTerminalKey(ev, term));

    // Replay the buffer first; live chunks that arrive meanwhile are queued and de-duplicated against it.
    const queued: string[] = [];
    let replaying = true;
    const off = socket.onEvent((ev) => {
      if (ev.type !== 'terminal_output' || ev.terminalId !== id || typeof ev.data !== 'string') return;
      if (replaying) queued.push(ev.data);
      else term.write(ev.data);
    });
    devtoolsApi.terminalBuffer(id).then(
      (res) => {
        if (disposed) return;
        replaying = false;
        term.write(mergeReplay(typeof res?.data === 'string' ? res.data : '', queued));
        queued.length = 0;
        setReplay('ready');
      },
      () => {
        if (disposed) return;
        replaying = false;
        term.write(queued.join(''));
        queued.length = 0;
        setReplay('failed');
      },
    );

    let raf = 0;
    const observer =
      typeof ResizeObserver !== 'undefined'
        ? new ResizeObserver(() => {
            cancelAnimationFrame(raf);
            raf = requestAnimationFrame(doFit);
          })
        : null;
    observer?.observe(host);
    doFit();
    const fonts = typeof document !== 'undefined' ? document.fonts : undefined;
    if (fonts?.ready) {
      void fonts.ready.then(() => {
        if (disposed) return;
        term.options.fontFamily = monoFont(host);
        doFit();
      });
    }

    return () => {
      disposed = true;
      off();
      observer?.disconnect();
      cancelAnimationFrame(raf);
      clearTimeout(sizeTimer);
      clearTimeout(copyTimer);
      for (const s of subscriptions) s.dispose();
      term.dispose();
      termRef.current = null;
    };
  }, [id]);

  useEffect(() => {
    const term = termRef.current;
    if (!term) return;
    term.options.cursorBlink = running;
    term.options.disableStdin = !running;
  }, [running]);

  useEffect(() => {
    const term = termRef.current;
    const host = hostRef.current;
    if (term && host) term.options.theme = xtermTheme(host, resolvedTheme === 'light');
  }, [resolvedTheme]);

  useEffect(() => {
    if (focusAt > 0 && Date.now() - focusAt < FOCUS_WINDOW_MS) termRef.current?.focus();
  }, [focusAt]);

  return (
    <div className="lc-dt-xterm" data-status={terminal.status}>
      <div className="lc-dt-term-info">
        <span className="lc-dt-term-info-cwd" title={terminal.cwd}>
          {shortenPath(terminal.cwd, 60)}
        </span>
        <span className="lc-dt-term-info-fact">{SHELL_LABELS[terminal.shell] ?? terminal.shell}</span>
        {terminal.pid != null && <span className="lc-dt-term-info-fact">PID {terminal.pid}</span>}
        <span className="lc-dt-spacer" />
        {replay === 'failed' && <span className="lc-dt-term-note">Earlier output unavailable</span>}
        <button
          type="button"
          className="lc-dt-mini-btn"
          onClick={() => termRef.current?.clear()}
          title="Clear the scrollback (the shell keeps running) · Ctrl+Shift+C copy · Ctrl+V paste"
        >
          Clear
        </button>
      </div>
      <div className="lc-dt-xterm-wrap">
        <div className="lc-dt-xterm-host" ref={hostRef} />
      </div>
      {!running && (
        <div className="lc-dt-term-exit" role="status">
          <span>{terminalStatusLabel(terminal)}</span>
          <button
            type="button"
            className="lc-dt-mini-btn"
            onClick={() => useDevtools.getState().closeTerminal(terminal.id)}
          >
            Close terminal
          </button>
        </div>
      )}
    </div>
  );
});
