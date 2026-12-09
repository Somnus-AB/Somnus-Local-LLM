/**
 * Pure helpers for the devtools panels (Terminal / Browser) and `devtoolsStore.ts`.
 * No React and no DOM globals, so everything here is unit-tested in node (tests/web/devtools-logic.test.ts).
 */
import type { ConsoleEntry, ProcessInfo, TerminalInfo } from '../../shared/protocol';

// ───────────────────────────── right panel ─────────────────────────────

export const PANEL_MIN_WIDTH = 320;
export const PANEL_DEFAULT_WIDTH = 420;
export const PANEL_MAX_FRACTION = 0.7;
export const PANEL_EXPANDED_FRACTION = 0.6;

/** Panel width clamped to 320 px … 70 % of the viewport (never below the minimum). */
export function clampPanelWidth(width: number, viewportWidth: number): number {
  const max = Math.max(PANEL_MIN_WIDTH, Math.floor(viewportWidth * PANEL_MAX_FRACTION));
  const w = Number.isFinite(width) ? Math.round(width) : PANEL_DEFAULT_WIDTH;
  return Math.min(max, Math.max(PANEL_MIN_WIDTH, w));
}

/** Width of the expanded panel: 60 % of the viewport (within the normal limits). */
export function expandedPanelWidth(viewportWidth: number): number {
  return clampPanelWidth(viewportWidth * PANEL_EXPANDED_FRACTION, viewportWidth);
}

// ───────────────────────────── terminals ─────────────────────────────

/**
 * Joins the REST replay buffer (`GET /api/terminals/:id/buffer`) with live `terminal_output` chunks that arrived
 * while the buffer was loading. Chunks sent before the server took the snapshot are already at the end of the buffer:
 * the longest run of leading queued chunks that the buffer ends with is dropped so nothing is printed twice.
 */
export function mergeReplay(buffer: string, queued: readonly string[]): string {
  if (queued.length === 0) return buffer;
  let skip = 0;
  let acc = '';
  for (let i = 0; i < queued.length; i++) {
    acc += queued[i];
    if (acc.length > buffer.length) break;
    if (buffer.endsWith(acc)) skip = i + 1;
  }
  return buffer + queued.slice(skip).join('');
}

export type TerminalTabKind = 'terminal' | 'process';

/** Sub-tab key inside the Terminal panel: "t:<terminalId>" or "p:<processId>". */
export function terminalTabKey(kind: TerminalTabKind, id: string): string {
  return `${kind === 'terminal' ? 't' : 'p'}:${id}`;
}

export function parseTerminalTabKey(key: string | null | undefined): { kind: TerminalTabKind; id: string } | null {
  if (!key) return null;
  const m = /^([tp]):(.+)$/.exec(key);
  if (!m) return null;
  return { kind: m[1] === 't' ? 'terminal' : 'process', id: m[2] };
}

export function sortTerminals(list: readonly TerminalInfo[]): TerminalInfo[] {
  return [...list].sort((a, b) => a.createdAt - b.createdAt || a.id.localeCompare(b.id, undefined, { numeric: true }));
}

export function sortProcesses(list: readonly ProcessInfo[]): ProcessInfo[] {
  return [...list].sort((a, b) => a.startedAt - b.startedAt || a.id.localeCompare(b.id, undefined, { numeric: true }));
}

function newest<T>(items: readonly T[], time: (item: T) => number): T | null {
  let best: T | null = null;
  for (const item of items) if (best === null || time(item) >= time(best)) best = item;
  return best;
}

/**
 * The sub-tab to show: the selected one if it still exists, else the newest running terminal, the newest terminal,
 * the newest running process, the newest process — or null when the session has none.
 */
export function pickTerminalTab(
  selected: string | null | undefined,
  terminals: readonly TerminalInfo[],
  processes: readonly ProcessInfo[],
): string | null {
  const parsed = parseTerminalTabKey(selected);
  if (parsed && selected) {
    const exists =
      parsed.kind === 'terminal' ? terminals.some((t) => t.id === parsed.id) : processes.some((p) => p.id === parsed.id);
    if (exists) return selected;
  }
  const term =
    newest(
      terminals.filter((t) => t.status === 'running'),
      (t) => t.createdAt,
    ) ?? newest(terminals, (t) => t.createdAt);
  if (term) return terminalTabKey('terminal', term.id);
  const proc =
    newest(
      processes.filter((p) => p.status === 'running'),
      (p) => p.startedAt,
    ) ?? newest(processes, (p) => p.startedAt);
  return proc ? terminalTabKey('process', proc.id) : null;
}

export function terminalStatusLabel(t: Pick<TerminalInfo, 'status' | 'exitCode'>): string {
  if (t.status === 'running') return 'Running';
  return t.exitCode === null ? 'Exited' : `Exited (${t.exitCode})`;
}

/** Terminals and background processes of a session that are still running (Terminal tab badge). */
export function countRunning(
  terminals: readonly Pick<TerminalInfo, 'sessionId' | 'status'>[],
  processes: readonly Pick<ProcessInfo, 'sessionId' | 'status'>[],
  sessionId: string | null,
): number {
  if (!sessionId) return 0;
  let n = 0;
  for (const t of terminals) if (t.sessionId === sessionId && t.status === 'running') n++;
  for (const p of processes) if (p.sessionId === sessionId && p.status === 'running') n++;
  return n;
}

/** Rough xterm grid size for an element (13 px mono) — used for the initial pty size of a new terminal. */
export function estimateTerminalSize(widthPx: number, heightPx: number): { cols: number; rows: number } {
  const cols = Math.floor((Number.isFinite(widthPx) ? widthPx : 0) / 7.8);
  const rows = Math.floor((Number.isFinite(heightPx) ? heightPx : 0) / 17);
  return { cols: Math.min(400, Math.max(40, cols)), rows: Math.min(200, Math.max(10, rows)) };
}

// ───────────────────────────── browser ─────────────────────────────

export type NormalizedUrl = { ok: true; url: string } | { ok: false; error: string };

const LOCAL_HOST_RE = /^(?:localhost|127(?:\.\d{1,3}){3}|0\.0\.0\.0|\[::1?\])(?::\d+)?(?:[/?#]|$)/i;
const IPV4_RE = /^\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?(?:[/?#]|$)/;
const ALLOWED_PROTOCOLS = new Set(['http:', 'https:', 'file:', 'about:', 'data:', 'view-source:']);

/**
 * What the user typed in the Browser panel's URL bar → a URL for `browser_navigate`.
 * `localhost:5173` → http://localhost:5173/, `example.com` → https://example.com/, `C:\app\index.html` → file:///C:/app/index.html.
 */
export function normalizeBrowserUrl(input: string): NormalizedUrl {
  let t = input.trim();
  if (t.length >= 2 && t.startsWith('"') && t.endsWith('"')) t = t.slice(1, -1).trim();
  if (!t) return { ok: false, error: 'Enter a URL to open.' };
  if (/^(?:javascript|vbscript):/i.test(t)) return { ok: false, error: "Script URLs can't be opened." };

  let candidate: string;
  if (/^[a-zA-Z]:[\\/]/.test(t)) candidate = `file:///${encodeURI(t.replace(/\\/g, '/'))}`;
  else if (/^\\\\[^\\]/.test(t)) candidate = `file:${encodeURI(t.replace(/\\/g, '/'))}`;
  else if (t.startsWith('/')) candidate = `file://${encodeURI(t)}`;
  else if (/^[a-z][a-z0-9+.-]*:\/\//i.test(t) || /^(?:about|data|view-source):/i.test(t)) candidate = t;
  else if (/\s/.test(t)) return { ok: false, error: "URLs can't contain spaces." };
  else if (LOCAL_HOST_RE.test(t) || IPV4_RE.test(t) || /^[\w-]+:\d+(?:[/?#]|$)/.test(t)) candidate = `http://${t}`;
  else if (/^[^/?#:]*\.[a-z]{2,}(?::\d+)?(?:[/?#]|$)/i.test(t)) candidate = `https://${t}`;
  else candidate = `http://${t}`;

  try {
    const url = new URL(candidate);
    if (!ALLOWED_PROTOCOLS.has(url.protocol)) {
      return { ok: false, error: `${url.protocol.replace(/:$/, '')}: URLs aren't supported in the agent's browser.` };
    }
    return { ok: true, url: url.href };
  } catch {
    return { ok: false, error: "That doesn't look like a valid URL." };
  }
}

/** Compact URL for labels: "localhost:5173/todos", "app/index.html" for file URLs. */
export function shortUrl(url: string | null | undefined, max = 60): string {
  if (!url) return '';
  let out = url;
  try {
    const u = new URL(url);
    if (u.protocol === 'http:' || u.protocol === 'https:') {
      out = u.host + (u.pathname === '/' ? '' : u.pathname) + u.search + u.hash;
    } else if (u.protocol === 'file:') {
      let p = decodeURIComponent(u.pathname);
      if (/^\/[a-zA-Z]:\//.test(p)) p = p.slice(1);
      out = (u.host ? `//${u.host}` : '') + p;
      if (out.length > max) out = out.split('/').filter(Boolean).slice(-2).join('/');
    }
  } catch {
    // not a parseable URL — shown as is
  }
  return out.length > max ? `${out.slice(0, Math.max(1, max - 1))}…` : out;
}

/** Maps a point on the displayed (scaled) frame to CSS pixels in the page viewport. */
export function mapToViewport(
  offsetX: number,
  offsetY: number,
  displayWidth: number,
  displayHeight: number,
  viewport: { width: number; height: number },
): { x: number; y: number } {
  if (!(displayWidth > 0) || !(displayHeight > 0)) return { x: 0, y: 0 };
  const round = (v: number) => Math.round(v * 10) / 10;
  const x = Math.min(viewport.width, Math.max(0, (offsetX / displayWidth) * viewport.width));
  const y = Math.min(viewport.height, Math.max(0, (offsetY / displayHeight) * viewport.height));
  return { x: round(x), y: round(y) };
}

/** CDP `Input.dispatch*Event` modifier bit field: Alt 1, Ctrl 2, Meta 4, Shift 8. */
export function cdpModifiers(e: { altKey: boolean; ctrlKey: boolean; metaKey: boolean; shiftKey: boolean }): number {
  return (e.altKey ? 1 : 0) | (e.ctrlKey ? 2 : 0) | (e.metaKey ? 4 : 0) | (e.shiftKey ? 8 : 0);
}

/** MouseEvent.button → CDP button name. */
export function mouseButtonName(button: number): 'left' | 'middle' | 'right' {
  return button === 1 ? 'middle' : button === 2 ? 'right' : 'left';
}

/** MouseEvent.buttons (pressed buttons bit field) → the primary pressed button, or null. */
export function pressedButtonName(buttons: number): 'left' | 'middle' | 'right' | null {
  if (buttons & 1) return 'left';
  if (buttons & 2) return 'right';
  if (buttons & 4) return 'middle';
  return null;
}

/** Text a keydown inserts in the page (CDP keyDown `text`): printable characters and Enter; none for shortcuts. */
export function keyText(e: { key: string; ctrlKey: boolean; metaKey: boolean; altKey: boolean }): string | undefined {
  if (e.key === 'Enter') return '\r';
  if ([...e.key].length !== 1) return undefined;
  // Ctrl+Alt is AltGr on Windows keyboard layouts (e.g. "@" on German keyboards) and does produce text.
  if (e.metaKey || (e.ctrlKey && !e.altKey)) return undefined;
  return e.key;
}

/** Keys the canvas forwards to the page. Paste shortcuts are left to the native `paste` event (sent as text). */
export function shouldForwardKey(e: { key: string; ctrlKey: boolean; metaKey: boolean; altKey: boolean; shiftKey: boolean }): boolean {
  if (e.key === 'Unidentified' || e.key === 'Process' || e.key === 'Dead') return false;
  if ((e.ctrlKey || e.metaKey) && !e.altKey && e.key.toLowerCase() === 'v') return false;
  if (e.shiftKey && e.key === 'Insert') return false;
  return true;
}

/** WheelEvent deltas in pixels (deltaMode 1 = lines, 2 = pages). */
export function wheelDeltaPixels(
  deltaX: number,
  deltaY: number,
  deltaMode: number,
  pageHeight: number,
): { deltaX: number; deltaY: number } {
  const factor = deltaMode === 1 ? 16 : deltaMode === 2 ? (pageHeight > 0 ? pageHeight : 800) : 1;
  return { deltaX: deltaX * factor, deltaY: deltaY * factor };
}

export const AGENT_ACTIVE_MS = 3000;

/** "Agent is using the browser" while the last agent action is less than 3 s old. */
export function isAgentActive(lastAgentActionAt: number | null | undefined, now: number, windowMs = AGENT_ACTIVE_MS): boolean {
  if (lastAgentActionAt == null) return false;
  const age = now - lastAgentActionAt;
  return age < windowMs && age > -windowMs;
}

// ───────────────────────────── console ─────────────────────────────

/** Console entries kept per session in the client */
export const CONSOLE_LIMIT = 500;

export function isErrorEntry(e: Pick<ConsoleEntry, 'level'>): boolean {
  return e.level === 'error' || e.level === 'pageerror' || e.level === 'network';
}

export function countErrors(entries: readonly Pick<ConsoleEntry, 'level'>[]): number {
  let n = 0;
  for (const e of entries) if (isErrorEntry(e)) n++;
  return n;
}

function compareEntries(a: ConsoleEntry, b: ConsoleEntry): number {
  return a.timestamp - b.timestamp || a.id - b.id;
}

const entryKey = (e: ConsoleEntry) => `${e.id}|${e.timestamp}`;

/**
 * Merges console entries (REST snapshot and/or events): dedupes by id+timestamp, hides entries at or before
 * `clearedAt` (the user pressed Clear), keeps the newest `limit`. Returns `existing` itself when nothing changed.
 */
export function mergeConsoleEntries(
  existing: readonly ConsoleEntry[],
  incoming: readonly ConsoleEntry[],
  clearedAt: number | null,
  limit = CONSOLE_LIMIT,
): ConsoleEntry[] {
  const byKey = new Map<string, ConsoleEntry>();
  for (const e of existing) byKey.set(entryKey(e), e);
  for (const e of incoming) {
    if (e && typeof e.id === 'number' && typeof e.timestamp === 'number') byKey.set(entryKey(e), e);
  }
  const all = [...byKey.values()].filter((e) => clearedAt === null || e.timestamp > clearedAt).sort(compareEntries);
  const capped = all.length > limit ? all.slice(all.length - limit) : all;
  if (capped.length === existing.length && capped.every((e, i) => e === existing[i])) return existing as ConsoleEntry[];
  return capped;
}

/** Fast path for a single `browser_console` event. */
export function appendConsoleEntry(
  existing: readonly ConsoleEntry[],
  entry: ConsoleEntry,
  clearedAt: number | null,
  limit = CONSOLE_LIMIT,
): ConsoleEntry[] {
  if (!entry || typeof entry.id !== 'number' || typeof entry.timestamp !== 'number') return existing as ConsoleEntry[];
  if (clearedAt !== null && entry.timestamp <= clearedAt) return existing as ConsoleEntry[];
  const last = existing[existing.length - 1];
  if (!last || compareEntries(last, entry) < 0) {
    const next = existing.length >= limit ? existing.slice(existing.length - limit + 1) : existing.slice();
    next.push(entry);
    return next;
  }
  return mergeConsoleEntries(existing, [entry], clearedAt, limit);
}

export function consoleLevelLabel(level: ConsoleEntry['level']): string {
  switch (level) {
    case 'warning':
      return 'WARN';
    case 'error':
      return 'ERROR';
    case 'pageerror':
      return 'PAGE';
    case 'network':
      return 'NET';
    case 'info':
      return 'INFO';
    case 'log':
    default:
      return 'LOG';
  }
}

/** "localhost:5173/app.js:12" */
export function consoleLocation(entry: Pick<ConsoleEntry, 'url' | 'line'>): string {
  if (!entry.url) return '';
  return `${shortUrl(entry.url, 48)}${entry.line != null ? `:${entry.line}` : ''}`;
}

// ───────────────────────────── follow agent ─────────────────────────────

export interface FollowAgentInput {
  /** settings.followAgentPanels */
  enabled: boolean;
  /** The right panel exists only in the Code section */
  inCodeSection: boolean;
  activeSessionId: string | null;
  sessionId: string;
  rightPanel: string | null;
  /** This tab was already considered for the current run */
  alreadyFollowed: boolean;
}

/** Open the Terminal/Browser tab for the agent's first use in a run — only when the right panel is closed. */
export function shouldFollowAgent(i: FollowAgentInput): boolean {
  return i.enabled && i.inCodeSection && i.activeSessionId === i.sessionId && !i.alreadyFollowed && i.rightPanel === null;
}
