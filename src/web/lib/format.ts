import type { SessionSummary } from '../../shared/protocol';

/** Display formatting helpers for the web UI (SPEC.md §11.3). All functions are pure. */

const SECOND = 1000;
const MINUTE = 60 * SECOND;
const HOUR = 60 * MINUTE;
const DAY = 24 * HOUR;
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

function startOfDay(ms: number): number {
  const d = new Date(ms);
  d.setHours(0, 0, 0, 0);
  return d.getTime();
}

/** Start of the local day `days` days before the day containing `ms` (DST-safe). */
function startOfDayOffset(ms: number, days: number): number {
  const d = new Date(ms);
  d.setHours(0, 0, 0, 0);
  d.setDate(d.getDate() - days);
  return d.getTime();
}

function calendarDaysBetween(earlier: number, later: number): number {
  return Math.round((startOfDay(later) - startOfDay(earlier)) / DAY);
}

function trimTrailingZero(s: string): string {
  return s.endsWith('.0') ? s.slice(0, -2) : s;
}

/** "just now", "5m ago", "3h ago", "Yesterday", "4d ago", "Mar 4", "Mar 4, 2024". `ms` is an epoch timestamp. */
export function formatRelativeTime(ms: number, now: number = Date.now()): string {
  if (!Number.isFinite(ms)) return '';
  const diff = now - ms;
  if (diff < 45 * SECOND) return 'just now';
  if (diff < HOUR) return `${Math.max(1, Math.floor(diff / MINUTE))}m ago`;
  if (diff < DAY) return `${Math.floor(diff / HOUR)}h ago`;
  const days = calendarDaysBetween(ms, now);
  if (days <= 1) return 'Yesterday';
  if (days < 7) return `${days}d ago`;
  const d = new Date(ms);
  const label = `${MONTHS[d.getMonth()]} ${d.getDate()}`;
  return d.getFullYear() === new Date(now).getFullYear() ? label : `${label}, ${d.getFullYear()}`;
}

/** "850ms", "12s", "2m 5s", "1h 3m" */
export function formatDuration(ms: number): string {
  const value = Number.isFinite(ms) && ms > 0 ? ms : 0;
  const rounded = Math.round(value);
  if (rounded < 1000) return `${rounded}ms`;
  const totalSeconds = Math.floor(value / 1000);
  if (totalSeconds < 60) return `${totalSeconds}s`;
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  if (minutes < 60) return `${minutes}m ${seconds}s`;
  const hours = Math.floor(minutes / 60);
  return `${hours}h ${minutes % 60}m`;
}

/** "512 B", "4.7 KB", "20 GB" (binary units) */
export function formatBytes(n: number): string {
  if (!Number.isFinite(n) || n <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB', 'PB'];
  let value = n;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit++;
  }
  if (unit === 0) return `${Math.round(value)} B`;
  let shown = value < 10 ? Math.round(value * 10) / 10 : Math.round(value);
  if (shown >= 1024 && unit < units.length - 1) {
    shown = 1;
    unit++;
  }
  return `${shown} ${units[unit]}`;
}

/** "950", "12.3k", "32k" (exact multiples of 1024 are shown as whole k, e.g. 32768 → "32k"), "1.2M" */
export function formatTokens(n: number): string {
  if (!Number.isFinite(n) || n <= 0) return '0';
  const v = Math.round(n);
  if (v < 1000) return String(v);
  if (v >= 1024 * 1024 && v % (1024 * 1024) === 0) return `${v / (1024 * 1024)}M`;
  if (v % 1024 === 0 && v < 1024 * 1024) return `${v / 1024}k`;
  const k = Math.round(v / 100) / 10;
  if (k >= 1000) return `${trimTrailingZero((Math.round(v / 100_000) / 10).toFixed(1))}M`;
  return `${trimTrailingZero(k.toFixed(1))}k`;
}

/** Last path segment; handles both `\` and `/`. Drive roots stay recognizable ("C:\"). */
export function basename(p: string): string {
  if (!p) return '';
  const trimmed = p.replace(/[\\/]+$/, '');
  if (!trimmed) return p.startsWith('\\') ? '\\' : '/';
  if (/^[A-Za-z]:$/.test(trimmed)) return `${trimmed.toUpperCase()}\\`;
  const parts = trimmed.split(/[\\/]/);
  return parts[parts.length - 1] || trimmed;
}

/** True when a path looks like a Windows path (drive letter, UNC or backslashes). */
export function isWindowsPath(p: string): boolean {
  return /^[A-Za-z]:/.test(p) || p.startsWith('\\\\') || p.includes('\\');
}

function normalizeForCompare(p: string): string {
  let s = p.trim();
  if (isWindowsPath(s)) {
    s = s.replace(/\//g, '\\');
    if (!/^[A-Za-z]:\\$/.test(s)) s = s.replace(/\\+$/, '');
    if (/^[A-Za-z]:$/.test(s)) s += '\\';
    return s.toLowerCase();
  }
  return s.length > 1 ? s.replace(/\/+$/, '') : s;
}

/** Path equality: case-insensitive and separator-agnostic for Windows paths, ignores trailing separators. */
export function samePath(a: string | null | undefined, b: string | null | undefined): boolean {
  if (!a || !b) return a === b;
  return normalizeForCompare(a) === normalizeForCompare(b);
}

/** Shortens a path to at most `max` characters by eliding middle segments: "C:\…\project\src". */
export function shortenPath(p: string, max = 48): string {
  if (!p || p.length <= max) return p;
  const sep = p.includes('\\') ? '\\' : '/';
  const parts = p.split(/[\\/]/).filter((part, i) => part !== '' || i === 0);
  const ellipsis = '…';
  const fallback = () => ellipsis + p.slice(p.length - Math.max(1, max - 1));
  if (parts.length < 2) return fallback();
  const head = parts[0];
  const rest = parts.slice(1);
  let tail: string[] = [];
  for (let i = rest.length - 1; i >= 0; i--) {
    const candidate = [rest[i], ...tail];
    const s = head + sep + ellipsis + sep + candidate.join(sep);
    if (s.length > max) break;
    tail = candidate;
  }
  if (tail.length === 0 || tail.length === rest.length) return fallback();
  return head + sep + ellipsis + sep + tail.join(sep);
}

export interface PathSegment {
  /** Text shown in a breadcrumb */
  label: string;
  /** Absolute path up to and including this segment */
  path: string;
}

/** Breadcrumb segments: "C:\Users\me" → [C:\ → C:\], [Users → C:\Users], [me → C:\Users\me]. */
export function splitPathSegments(p: string): PathSegment[] {
  if (!p) return [];
  const segments: PathSegment[] = [];
  const unc = /^\\\\([^\\/]+)[\\/]+([^\\/]+)/.exec(p);
  const drive = /^([A-Za-z]:)/.exec(p);
  let root = '';
  let rest = p;
  let sep = '/';
  if (unc) {
    root = `\\\\${unc[1]}\\${unc[2]}\\`;
    rest = p.slice(unc[0].length);
    sep = '\\';
    segments.push({ label: `\\\\${unc[1]}\\${unc[2]}`, path: root });
  } else if (drive) {
    root = `${drive[1].toUpperCase()}\\`;
    rest = p.slice(2);
    sep = '\\';
    segments.push({ label: root, path: root });
  } else if (p.startsWith('/')) {
    root = '/';
    rest = p.slice(1);
    segments.push({ label: '/', path: '/' });
  } else if (p.includes('\\')) {
    sep = '\\';
  }
  let acc = root;
  for (const part of rest.split(/[\\/]+/)) {
    if (!part) continue;
    acc = acc === '' ? part : acc.endsWith(sep) ? acc + part : acc + sep + part;
    segments.push({ label: part, path: acc });
  }
  return segments;
}

export interface SessionGroup {
  label: string;
  items: SessionSummary[];
}

/** Groups summaries into Today / Yesterday / Previous 7 days / Older (by updatedAt, newest first). */
export function groupSessionsByDate(s: SessionSummary[], now: number = Date.now()): SessionGroup[] {
  const today = startOfDayOffset(now, 0);
  const yesterday = startOfDayOffset(now, 1);
  const week = startOfDayOffset(now, 7);
  const groups: SessionGroup[] = [
    { label: 'Today', items: [] },
    { label: 'Yesterday', items: [] },
    { label: 'Previous 7 days', items: [] },
    { label: 'Older', items: [] },
  ];
  const sorted = [...s].sort((a, b) => b.updatedAt - a.updatedAt);
  for (const item of sorted) {
    const t = item.updatedAt;
    if (t >= today) groups[0].items.push(item);
    else if (t >= yesterday) groups[1].items.push(item);
    else if (t >= week) groups[2].items.push(item);
    else groups[3].items.push(item);
  }
  return groups.filter((g) => g.items.length > 0);
}

/** "qwen3.6:latest" → "qwen3.6"; other tags are kept ("qwen3.5:122b"). */
export function shortModelName(name: string): string {
  if (!name) return '';
  return name.endsWith(':latest') ? name.slice(0, -':latest'.length) : name;
}

/** Best-effort human message for an unknown thrown value. */
export function errorMessage(err: unknown): string {
  if (err instanceof Error) return err.message || err.name;
  if (typeof err === 'string') return err;
  try {
    return JSON.stringify(err);
  } catch {
    return String(err);
  }
}
