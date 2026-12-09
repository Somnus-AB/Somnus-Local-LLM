import {
  memo,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ClipboardEvent,
  type CSSProperties,
  type FormEvent,
  type KeyboardEvent as ReactKeyboardEvent,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
} from 'react';
import {
  ArrowLeft,
  ArrowRight,
  Ban,
  Camera,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  Globe,
  LoaderCircle,
  RotateCw,
  TriangleAlert,
  X,
} from 'lucide-react';
import type { BrowserInputEvent, BrowserState, ConsoleEntry, ImageRef } from '../../../shared/protocol';
import { devtoolsApi, imageExtension } from '../../api/devtoolsApi';
import { socket } from '../../api/ws';
import { errorMessage } from '../../lib/format';
import {
  AGENT_ACTIVE_MS,
  cdpModifiers,
  consoleLevelLabel,
  consoleLocation,
  isAgentActive,
  isErrorEntry,
  keyText,
  mapToViewport,
  mouseButtonName,
  normalizeBrowserUrl,
  pressedButtonName,
  shortUrl,
  shouldForwardKey,
  wheelDeltaPixels,
} from '../../state/devtoolsLogic';
import {
  attachToComposer,
  requestBrowserScreenshot,
  sendBrowserInput,
  useBrowserState,
  useConsoleEntries,
  useConsoleErrorCount,
  useDevtools,
  useDevtoolsInit,
  watchBrowser,
} from '../../state/devtoolsStore';
import { useApp } from '../../state/store';
import { canAttachImages } from '../conversation/imagePolicy';
import { ImageLightbox, imageRefToItem } from '../messages/ImageLightbox';

/**
 * Browser tab (SPEC-PHASE2 §P7): toolbar, live CDP screencast on a canvas with mouse/wheel/keyboard passthrough,
 * "Agent is using the browser" pill, console drawer, and screenshot → composer attachment.
 */

const QUICK_URLS = ['localhost:5173', 'localhost:3000', 'localhost:8080'];
const DEFAULT_VIEWPORT = { width: 1280, height: 800 };
/** Minimum interval between hover mouse moves sent to the page (drags are sent every frame) */
const HOVER_MOVE_INTERVAL_MS = 40;

function useDocumentVisible(): boolean {
  const [visible, setVisible] = useState(
    () => typeof document === 'undefined' || document.visibilityState !== 'hidden',
  );
  useEffect(() => {
    const onChange = () => setVisible(document.visibilityState !== 'hidden');
    document.addEventListener('visibilitychange', onChange);
    return () => document.removeEventListener('visibilitychange', onChange);
  }, []);
  return visible;
}

function openExternal(url: string): void {
  const desktop = typeof window !== 'undefined' ? window.localClaudeDesktop : undefined;
  if (desktop) void desktop.openExternal(url);
  else window.open(url, '_blank', 'noopener,noreferrer');
}

function base64ToBytes(b64: string): Uint8Array<ArrayBuffer> {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

type DecodedFrame = { source: CanvasImageSource; width: number; height: number; release(): void };

async function decodeFrame(b64: string): Promise<DecodedFrame> {
  if (typeof createImageBitmap === 'function') {
    const bitmap = await createImageBitmap(new Blob([base64ToBytes(b64)], { type: 'image/jpeg' }));
    return { source: bitmap, width: bitmap.width, height: bitmap.height, release: () => bitmap.close() };
  }
  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error('Frame could not be decoded'));
    el.src = `data:image/jpeg;base64,${b64}`;
  });
  return { source: img, width: img.naturalWidth, height: img.naturalHeight, release: () => undefined };
}

function formatClock(ts: number): string {
  const d = new Date(ts);
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

export interface BrowserPanelProps {
  sessionId: string | null;
}

export default function BrowserPanel({ sessionId }: BrowserPanelProps) {
  useDevtoolsInit();
  const state = useBrowserState(sessionId);
  const visible = useDocumentVisible();
  const [preview, setPreview] = useState<ImageRef | null>(null);
  const previewItems = useMemo(() => (preview ? [imageRefToItem(preview, null, 'Browser screenshot')] : []), [preview]);

  useEffect(() => {
    if (sessionId) void useDevtools.getState().loadBrowser(sessionId);
  }, [sessionId]);

  useEffect(() => {
    if (!sessionId || !visible) return undefined;
    return watchBrowser(sessionId);
  }, [sessionId, visible]);

  if (!sessionId) {
    return (
      <div className="lc-dt-empty">
        <Globe size={22} aria-hidden className="lc-dt-empty-icon" />
        <div className="lc-dt-empty-eyebrow">Browser</div>
        <div className="lc-dt-empty-text">
          Start a session to use the browser. The agent's browser appears here while it opens and tests pages.
        </div>
      </div>
    );
  }

  return (
    <div className="lc-dt-browser">
      <BrowserToolbar key={sessionId} sessionId={sessionId} state={state} onPreview={setPreview} />
      <div className="lc-dt-loadbar" data-active={state?.loading || undefined} aria-hidden />
      {state?.open && state.tabs.length > 1 && (
        <div className="lc-dt-btabs" aria-label="Open pages">
          {state.tabs.map((t) => (
            <span
              key={t.index}
              className="lc-dt-btab"
              data-active={t.active || undefined}
              title={`${t.title || 'Untitled'}\n${t.url}`}
            >
              {t.title || shortUrl(t.url, 40) || 'New tab'}
            </span>
          ))}
        </div>
      )}
      {state?.error && (
        <div className="lc-dt-browser-error" role="alert">
          <TriangleAlert size={14} aria-hidden />
          <span>{state.error}</span>
        </div>
      )}
      <BrowserViewport key={`view-${sessionId}`} sessionId={sessionId} state={state} />
      <ConsoleDrawer sessionId={sessionId} />
      <ImageLightbox items={previewItems} index={preview ? 0 : null} onClose={() => setPreview(null)} />
    </div>
  );
}

// ───────────────────────────── toolbar ─────────────────────────────

function BrowserToolbar({
  sessionId,
  state,
  onPreview,
}: {
  sessionId: string;
  state: BrowserState | null;
  onPreview: (image: ImageRef) => void;
}) {
  const addToast = useApp((s) => s.addToast);
  const url = state?.url && state.url !== 'about:blank' ? state.url : '';
  const [draft, setDraft] = useState(url);
  const [editing, setEditing] = useState(false);
  const [shooting, setShooting] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const open = !!state?.open;

  useEffect(() => {
    if (!editing) setDraft(url);
  }, [url, editing]);

  const navigate = (raw: string) => {
    const result = normalizeBrowserUrl(raw);
    if (!result.ok) {
      addToast('warning', result.error);
      return;
    }
    setDraft(result.url);
    setEditing(false);
    inputRef.current?.blur();
    useDevtools.getState().browserNavigate(sessionId, result.url);
  };

  const onSubmit = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    navigate(draft);
  };

  const command = (cmd: 'back' | 'forward' | 'reload' | 'close') => useDevtools.getState().browserCommand(sessionId, cmd);

  const screenshot = async () => {
    if (shooting) return;
    setShooting(true);
    try {
      const image = await requestBrowserScreenshot(sessionId);
      const policy = canAttachImages(useApp.getState());
      if (!policy.allowed) {
        onPreview(image);
        addToast('warning', policy.hint ?? "The current model can't read images.");
        return;
      }
      const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
      const file = await devtoolsApi.imageFile(image, `browser-screenshot-${stamp}.${imageExtension(image.mimeType)}`);
      if (attachToComposer([file])) {
        addToast('success', 'Screenshot attached to your message.');
      } else {
        onPreview(image);
        addToast('info', 'Open the conversation to attach screenshots to a message.');
      }
    } catch (err) {
      addToast('error', `Couldn't take a screenshot: ${errorMessage(err)}`);
    } finally {
      setShooting(false);
    }
  };

  const external = url && /^https?:/i.test(url) ? url : null;

  return (
    <form className="lc-dt-toolbar" onSubmit={onSubmit} role="toolbar" aria-label="Browser controls">
      <button
        type="button"
        className="lc-dt-tool-btn"
        onClick={() => command('back')}
        disabled={!open}
        title="Back"
        aria-label="Back"
      >
        <ArrowLeft size={15} aria-hidden />
      </button>
      <button
        type="button"
        className="lc-dt-tool-btn"
        onClick={() => command('forward')}
        disabled={!open}
        title="Forward"
        aria-label="Forward"
      >
        <ArrowRight size={15} aria-hidden />
      </button>
      <button
        type="button"
        className="lc-dt-tool-btn"
        onClick={() => command('reload')}
        disabled={!open}
        title="Reload"
        aria-label="Reload"
      >
        <RotateCw size={14} aria-hidden className={state?.loading ? 'lc-spin' : undefined} />
      </button>
      <input
        ref={inputRef}
        className="lc-dt-url"
        value={draft}
        onChange={(e) => {
          setDraft(e.target.value);
          setEditing(true);
        }}
        onFocus={(e) => {
          setEditing(true);
          e.currentTarget.select();
        }}
        onBlur={() => setEditing(false)}
        onKeyDown={(e) => {
          if (e.key === 'Escape') {
            e.preventDefault();
            e.stopPropagation();
            setDraft(url);
            setEditing(false);
            e.currentTarget.blur();
          }
        }}
        placeholder="Enter a URL — e.g. localhost:5173"
        spellCheck={false}
        autoComplete="off"
        aria-label="Address"
        title={state?.title ? `${state.title}\n${url}` : url || undefined}
      />
      <button
        type="button"
        className="lc-dt-tool-btn"
        onClick={() => void screenshot()}
        disabled={!open || shooting}
        title="Take a screenshot and attach it to your message"
        aria-label="Screenshot"
      >
        {shooting ? <LoaderCircle size={14} className="lc-spin" aria-hidden /> : <Camera size={15} aria-hidden />}
      </button>
      <button
        type="button"
        className="lc-dt-tool-btn"
        onClick={() => external && openExternal(external)}
        disabled={!external}
        title="Open in your browser"
        aria-label="Open in your browser"
      >
        <ExternalLink size={14} aria-hidden />
      </button>
      {open && (
        <button
          type="button"
          className="lc-dt-tool-btn"
          onClick={() => command('close')}
          title="Close the agent's browser for this session"
          aria-label="Close browser"
        >
          <X size={15} aria-hidden />
        </button>
      )}
    </form>
  );
}

// ───────────────────────────── live view ─────────────────────────────

const BrowserViewport = memo(function BrowserViewport({
  sessionId,
  state,
}: {
  sessionId: string;
  state: BrowserState | null;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [frame, setFrame] = useState<{ w: number; h: number } | null>(null);
  const [, setTick] = useState(0);
  const open = !!state?.open;
  const viewport = state?.viewport?.width ? state.viewport : frame ? { width: frame.w, height: frame.h } : DEFAULT_VIEWPORT;
  const viewportRef = useRef(viewport);
  viewportRef.current = viewport;
  const lastAgentActionAt = state?.lastAgentActionAt ?? null;
  const showCanvas = open || frame !== null;

  // Re-render when the "agent is using the browser" window ends.
  useEffect(() => {
    if (lastAgentActionAt == null) return;
    const remaining = lastAgentActionAt + AGENT_ACTIVE_MS - Date.now();
    if (remaining <= 0) return;
    const timer = setTimeout(() => setTick((n) => n + 1), remaining + 30);
    return () => clearTimeout(timer);
  }, [lastAgentActionAt]);

  // Screencast frames: decode one at a time, always drawing the newest pending frame.
  useEffect(() => {
    let disposed = false;
    let busy = false;
    let pending: string | null = null;
    const draw = async (data: string) => {
      busy = true;
      try {
        const decoded = await decodeFrame(data);
        const canvas = canvasRef.current;
        if (disposed || !canvas) {
          decoded.release();
          return;
        }
        if (canvas.width !== decoded.width || canvas.height !== decoded.height) {
          canvas.width = decoded.width;
          canvas.height = decoded.height;
        }
        canvas.getContext('2d')?.drawImage(decoded.source, 0, 0);
        decoded.release();
        const w = decoded.width;
        const h = decoded.height;
        setFrame((prev) => (prev && prev.w === w && prev.h === h ? prev : { w, h }));
      } catch {
        // A corrupt frame is skipped; the next one replaces it.
      } finally {
        busy = false;
        if (pending !== null && !disposed) {
          const next = pending;
          pending = null;
          void draw(next);
        }
      }
    };
    const off = socket.onEvent((e) => {
      if (e.type !== 'browser_frame' || e.sessionId !== sessionId || typeof e.data !== 'string') return;
      if (busy) pending = e.data;
      else void draw(e.data);
    });
    return () => {
      disposed = true;
      off();
    };
  }, [sessionId]);

  // The page was closed: drop the last frame.
  useEffect(() => {
    if (open) return;
    setFrame(null);
    const canvas = canvasRef.current;
    canvas?.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height);
  }, [open]);

  const point = (clientX: number, clientY: number) => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    return mapToViewport(clientX - rect.left, clientY - rect.top, rect.width, rect.height, viewportRef.current);
  };
  const pointRef = useRef(point);
  pointRef.current = point;

  const send = (event: BrowserInputEvent) => sendBrowserInput(sessionId, event);

  // Wheel needs a non-passive listener so the panel doesn't scroll instead of the page.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const acc = { dx: 0, dy: 0, x: 0, y: 0 };
    let raf = 0;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const d = wheelDeltaPixels(e.deltaX, e.deltaY, e.deltaMode, viewportRef.current.height);
      acc.dx += d.deltaX;
      acc.dy += d.deltaY;
      acc.x = e.clientX;
      acc.y = e.clientY;
      if (raf) return;
      raf = requestAnimationFrame(() => {
        raf = 0;
        const p = pointRef.current(acc.x, acc.y);
        if (p && (acc.dx !== 0 || acc.dy !== 0)) {
          sendBrowserInput(sessionId, { type: 'wheel', x: p.x, y: p.y, deltaX: acc.dx, deltaY: acc.dy });
        }
        acc.dx = 0;
        acc.dy = 0;
      });
    };
    canvas.addEventListener('wheel', onWheel, { passive: false });
    return () => {
      canvas.removeEventListener('wheel', onWheel);
      cancelAnimationFrame(raf);
    };
  }, [sessionId, showCanvas]);

  const move = useRef<{ x: number; y: number; buttons: number } | null>(null);
  const moveRaf = useRef(0);
  const lastMoveSent = useRef(0);
  useEffect(() => () => cancelAnimationFrame(moveRaf.current), []);

  const onMouseMove = (e: ReactMouseEvent<HTMLCanvasElement>) => {
    move.current = { x: e.clientX, y: e.clientY, buttons: e.buttons };
    if (moveRaf.current) return;
    moveRaf.current = requestAnimationFrame(() => {
      moveRaf.current = 0;
      const m = move.current;
      if (!m) return;
      const pressed = pressedButtonName(m.buttons);
      const now = performance.now();
      if (!pressed && now - lastMoveSent.current < HOVER_MOVE_INTERVAL_MS) return;
      const p = pointRef.current(m.x, m.y);
      if (!p) return;
      lastMoveSent.current = now;
      send({ type: 'mouse', action: 'move', x: p.x, y: p.y, button: pressed ?? 'left', clickCount: 0 });
    });
  };

  const onMouseButton = (action: 'down' | 'up') => (e: ReactMouseEvent<HTMLCanvasElement>) => {
    if (action === 'down') {
      e.preventDefault();
      e.currentTarget.focus({ preventScroll: true });
    }
    const p = point(e.clientX, e.clientY);
    if (!p) return;
    send({ type: 'mouse', action, x: p.x, y: p.y, button: mouseButtonName(e.button), clickCount: Math.max(1, e.detail || 1) });
  };

  const onPointerDown = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // capture is best-effort (drag outside the canvas)
    }
  };
  const onPointerUp = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
  };

  const onKey = (action: 'down' | 'up') => (e: ReactKeyboardEvent<HTMLCanvasElement>) => {
    if (e.nativeEvent.isComposing || !shouldForwardKey(e)) return;
    e.preventDefault();
    e.stopPropagation();
    const text = action === 'down' ? keyText(e) : undefined;
    send({
      type: 'key',
      action,
      key: e.key,
      code: e.code,
      ...(text !== undefined ? { text } : {}),
      modifiers: cdpModifiers(e),
    });
  };

  const onPaste = (e: ClipboardEvent<HTMLCanvasElement>) => {
    const text = e.clipboardData.getData('text/plain');
    if (!text) return;
    e.preventDefault();
    send({ type: 'text', text });
  };

  const agentActive = isAgentActive(lastAgentActionAt, Date.now());
  const aspect = frame ? frame.w / frame.h : viewport.width / Math.max(1, viewport.height);
  const frameStyle = { aspectRatio: String(aspect), '--lc-dt-aspect': String(aspect) } as CSSProperties;

  return (
    <div className="lc-dt-viewport" data-empty={!showCanvas || undefined}>
      {showCanvas ? (
        <div className="lc-dt-frame" style={frameStyle}>
          <canvas
            ref={canvasRef}
            className="lc-dt-canvas"
            tabIndex={0}
            aria-label={`Live view of ${state?.title || shortUrl(state?.url) || 'the page'}. Click to interact.`}
            onMouseDown={onMouseButton('down')}
            onMouseUp={onMouseButton('up')}
            onMouseMove={onMouseMove}
            onPointerDown={onPointerDown}
            onPointerUp={onPointerUp}
            onPointerCancel={onPointerUp}
            onContextMenu={(e) => e.preventDefault()}
            onKeyDown={onKey('down')}
            onKeyUp={onKey('up')}
            onPaste={onPaste}
          />
          {!frame && (
            <div className="lc-dt-frame-wait">
              <LoaderCircle size={15} className="lc-spin" aria-hidden />
              Waiting for the page…
            </div>
          )}
          {agentActive && (
            <div className="lc-dt-agent-pill" role="status">
              <span className="lc-dt-agent-dot" aria-hidden />
              Agent is using the browser
            </div>
          )}
        </div>
      ) : (
        <div className="lc-dt-empty">
          <Globe size={22} aria-hidden className="lc-dt-empty-icon" />
          <div className="lc-dt-empty-eyebrow">Browser</div>
          <div className="lc-dt-empty-text">The agent's browser will appear here. Enter a URL to open a page.</div>
          <div className="lc-dt-chips">
            {QUICK_URLS.map((u) => (
              <button
                key={u}
                type="button"
                className="lc-dt-chip"
                onClick={() => {
                  const r = normalizeBrowserUrl(u);
                  if (r.ok) useDevtools.getState().browserNavigate(sessionId, r.url);
                }}
              >
                {u}
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
});

// ───────────────────────────── console ─────────────────────────────

function ConsoleDrawer({ sessionId }: { sessionId: string }) {
  const entries = useConsoleEntries(sessionId);
  const errorCount = useConsoleErrorCount(sessionId);
  const open = useDevtools((s) => s.consoleOpen);
  const [filter, setFilter] = useState<'all' | 'errors'>('all');
  const listRef = useRef<HTMLDivElement>(null);
  const stick = useRef(true);
  const shown = useMemo(() => (filter === 'errors' ? entries.filter(isErrorEntry) : entries), [entries, filter]);

  useLayoutEffect(() => {
    const el = listRef.current;
    if (el && stick.current) el.scrollTop = el.scrollHeight;
  }, [shown, open]);

  return (
    <section className="lc-dt-console" data-open={open || undefined} aria-label="Browser console">
      <div className="lc-dt-console-head">
        <button
          type="button"
          className="lc-dt-console-toggle"
          onClick={() => useDevtools.getState().setConsoleOpen(!open)}
          aria-expanded={open}
        >
          {open ? <ChevronDown size={13} aria-hidden /> : <ChevronUp size={13} aria-hidden />}
          <span>Console</span>
          {errorCount > 0 && (
            <span className="lc-dt-count" data-tone="danger" title={`${errorCount} error${errorCount === 1 ? '' : 's'}`}>
              {errorCount}
            </span>
          )}
          {entries.length > 0 && <span className="lc-dt-console-total">{entries.length} messages</span>}
        </button>
        <span className="lc-dt-spacer" />
        {open && (
          <>
            <div className="lc-dt-seg" role="radiogroup" aria-label="Console filter">
              {(['all', 'errors'] as const).map((f) => (
                <button
                  key={f}
                  type="button"
                  role="radio"
                  aria-checked={filter === f}
                  data-active={filter === f || undefined}
                  className="lc-dt-seg-btn"
                  onClick={() => setFilter(f)}
                >
                  {f === 'all' ? 'All' : 'Errors'}
                </button>
              ))}
            </div>
            <button
              type="button"
              className="lc-dt-tool-btn"
              onClick={() => useDevtools.getState().clearConsole(sessionId)}
              disabled={entries.length === 0}
              title="Clear console"
              aria-label="Clear console"
            >
              <Ban size={13} aria-hidden />
            </button>
          </>
        )}
      </div>
      {open && (
        <div
          ref={listRef}
          className="lc-dt-console-list"
          role="log"
          aria-live="off"
          onScroll={(e) => {
            const el = e.currentTarget;
            stick.current = el.scrollTop + el.clientHeight >= el.scrollHeight - 12;
          }}
        >
          {shown.length === 0 ? (
            <div className="lc-dt-console-empty">{filter === 'errors' ? 'No errors' : 'No console messages yet'}</div>
          ) : (
            shown.map((entry) => <ConsoleRow key={`${entry.id}-${entry.timestamp}`} entry={entry} />)
          )}
        </div>
      )}
    </section>
  );
}

const ConsoleRow = memo(function ConsoleRow({ entry }: { entry: ConsoleEntry }) {
  const location = consoleLocation(entry);
  return (
    <div className="lc-dt-console-row" data-level={entry.level}>
      <span className="lc-dt-console-time">{formatClock(entry.timestamp)}</span>
      <span className="lc-dt-console-level">{consoleLevelLabel(entry.level)}</span>
      <span className="lc-dt-console-text">{entry.text}</span>
      {location && (
        <span className="lc-dt-console-loc" title={entry.url ?? undefined}>
          {location}
        </span>
      )}
    </div>
  );
});
