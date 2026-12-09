import fs from 'node:fs';
import fsp from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { randomBytes } from 'node:crypto';
import type { Effort, GlobalSettings, PermissionMode } from '../shared/protocol';
import { HttpError } from './security';

/**
 * Data directory & global settings (SPEC.md §3, §5).
 * Data dir: setDataDir() override › $LOCALCLAUDE_DATA_DIR › ~/.localclaude
 * Contents: settings.json, sessions/<id>.json, optional LOCALCLAUDE.md (global memory).
 */

// ───────────────────────────── data dir ─────────────────────────────

let dataDirOverride: string | null = null;

function expandHome(p: string): string {
  if (p === '~') return os.homedir();
  if (p.startsWith('~/') || p.startsWith('~\\')) return path.join(os.homedir(), p.slice(2));
  return p;
}

export function getDataDir(): string {
  if (dataDirOverride) return dataDirOverride;
  const env = process.env.LOCALCLAUDE_DATA_DIR;
  if (env && env.trim()) return path.resolve(expandHome(env.trim()));
  return path.join(os.homedir(), '.localclaude');
}

/** Overrides the data dir for this process (used by startServer({dataDir}) and tests). */
export function setDataDir(dir: string): void {
  if (typeof dir !== 'string' || !dir.trim()) throw new Error('setDataDir: directory must be a non-empty string');
  dataDirOverride = path.resolve(expandHome(dir.trim()));
}

/** The explicit override set with setDataDir(), or null when $LOCALCLAUDE_DATA_DIR / ~/.localclaude is used. */
export function getDataDirOverride(): string | null {
  return dataDirOverride;
}

/** Restores a previously captured override (null → back to $LOCALCLAUDE_DATA_DIR / ~/.localclaude). */
export function restoreDataDirOverride(dir: string | null): void {
  dataDirOverride = dir;
}

/** Case-insensitive on Windows, exact elsewhere. */
export function pathKey(p: string): string {
  const resolved = path.resolve(p);
  return process.platform === 'win32' ? resolved.toLowerCase() : resolved;
}

export function samePath(a: string, b: string): boolean {
  return pathKey(a) === pathKey(b);
}

// ───────────────────────────── atomic writes ─────────────────────────────

/** Windows: antivirus / indexers / editors briefly lock files → rename fails with EPERM/EBUSY/EACCES. Retry. */
const RETRYABLE_FS_CODES = new Set(['EPERM', 'EBUSY', 'EACCES', 'EAGAIN', 'ENOTEMPTY', 'EMFILE']);
const MAX_FS_RETRIES = 12;

function retryDelayMs(attempt: number): number {
  return Math.min(25 * 2 ** attempt, 500);
}

function isRetryable(err: unknown): boolean {
  const code = (err as NodeJS.ErrnoException | null)?.code;
  return typeof code === 'string' && RETRYABLE_FS_CODES.has(code);
}

function tempPathFor(file: string): string {
  return `${file}.${process.pid}.${randomBytes(4).toString('hex')}.tmp`;
}

/** Runs an async fs operation, retrying transient Windows lock errors with backoff. */
export async function withFsRetry<T>(op: () => Promise<T>): Promise<T> {
  for (let attempt = 0; ; attempt++) {
    try {
      return await op();
    } catch (err) {
      if (!isRetryable(err) || attempt >= MAX_FS_RETRIES) throw err;
      await new Promise((r) => setTimeout(r, retryDelayMs(attempt)));
    }
  }
}

function sleepSync(ms: number): void {
  Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms);
}

function withFsRetrySync<T>(op: () => T): T {
  for (let attempt = 0; ; attempt++) {
    try {
      return op();
    } catch (err) {
      if (!isRetryable(err) || attempt >= MAX_FS_RETRIES) throw err;
      sleepSync(retryDelayMs(attempt));
    }
  }
}

/** Crash-safe write: write + fsync a temp file next to the target, then rename over it (with retries). */
export async function writeFileAtomic(file: string, data: string): Promise<void> {
  await fsp.mkdir(path.dirname(file), { recursive: true });
  const tmp = tempPathFor(file);
  try {
    const handle = await fsp.open(tmp, 'w');
    try {
      await handle.writeFile(data, 'utf8');
      await handle.sync();
    } finally {
      await handle.close();
    }
    await withFsRetry(() => fsp.rename(tmp, file));
  } catch (err) {
    await fsp.rm(tmp, { force: true }).catch(() => {});
    throw err;
  }
}

/** Synchronous variant of {@link writeFileAtomic}. */
export function writeFileAtomicSync(file: string, data: string): void {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  const tmp = tempPathFor(file);
  try {
    const fd = fs.openSync(tmp, 'w');
    try {
      fs.writeFileSync(fd, data, 'utf8');
      fs.fsyncSync(fd);
    } finally {
      fs.closeSync(fd);
    }
    withFsRetrySync(() => fs.renameSync(tmp, file));
  } catch (err) {
    try {
      fs.rmSync(tmp, { force: true });
    } catch {
      /* ignore */
    }
    throw err;
  }
}

/** Renames a broken file out of the way (`<file>.corrupt`, or `<file>.<timestamp>.corrupt` if taken). */
export function quarantineFileSync(file: string): string | null {
  let target = `${file}.corrupt`;
  if (fs.existsSync(target)) target = `${file}.${Date.now()}.corrupt`;
  try {
    withFsRetrySync(() => fs.renameSync(file, target));
    return target;
  } catch {
    return null;
  }
}

// ───────────────────────────── Ollama URL ─────────────────────────────

export const DEFAULT_OLLAMA_URL = 'http://127.0.0.1:11434';

/**
 * Normalizes an OLLAMA_HOST-style value into a base URL, following Ollama's own rules:
 *  "0.0.0.0:11434" → "http://127.0.0.1:11434", "myhost" → "http://myhost:11434", "http://host" → "http://host",
 *  "https://host/" → "https://host", "[::1]:11434" → "http://[::1]:11434". Unspecified hosts (0.0.0.0, ::) become
 *  127.0.0.1. Throws on unsupported schemes / invalid ports / unparsable hosts.
 */
export function normalizeOllamaUrl(input: string): string {
  let s = String(input ?? '').trim();
  if (!s) throw new Error('URL is empty');
  let scheme = 'http';
  let defaultPort = '11434';
  const schemeMatch = /^([a-zA-Z][a-zA-Z0-9+.-]*):\/\/(.*)$/.exec(s);
  if (schemeMatch) {
    scheme = schemeMatch[1].toLowerCase();
    s = schemeMatch[2];
    if (scheme === 'http') defaultPort = '80';
    else if (scheme === 'https') defaultPort = '443';
    else throw new Error(`Unsupported URL scheme "${scheme}" (use http or https)`);
  }
  // Drop query / fragment, split off an optional path prefix (reverse proxies).
  s = s.replace(/[?#].*$/, '');
  const slash = s.indexOf('/');
  const hostport = slash >= 0 ? s.slice(0, slash) : s;
  let basePath = slash >= 0 ? s.slice(slash) : '';
  basePath = basePath.replace(/\/+$/, '');

  let host: string;
  let port: string;
  let ipv6 = false;
  const bracketed = /^\[([^\]]*)\](?::(\d*))?$/.exec(hostport);
  if (bracketed) {
    host = bracketed[1];
    port = bracketed[2] || defaultPort;
    ipv6 = true;
  } else {
    const colons = (hostport.match(/:/g) ?? []).length;
    if (colons === 0) {
      host = hostport;
      port = defaultPort;
    } else if (colons === 1) {
      const idx = hostport.indexOf(':');
      host = hostport.slice(0, idx);
      port = hostport.slice(idx + 1) || defaultPort;
    } else {
      host = hostport;
      port = defaultPort;
      ipv6 = true;
    }
  }
  host = host.toLowerCase();
  if (!host || host === '0.0.0.0' || host === '::' || host === '0:0:0:0:0:0:0:0') {
    host = '127.0.0.1';
    ipv6 = false;
  }
  if (!/^\d{1,5}$/.test(port) || Number(port) < 1 || Number(port) > 65535) {
    throw new Error(`Invalid port "${port}"`);
  }
  const hostPart = ipv6 ? `[${host}]` : host;
  const isDefaultPort = (scheme === 'http' && port === '80') || (scheme === 'https' && port === '443');
  const result = `${scheme}://${hostPart}${isDefaultPort ? '' : `:${port}`}${basePath}`;
  let parsed: URL;
  try {
    parsed = new URL(result);
  } catch {
    throw new Error(`Invalid URL "${input}"`);
  }
  if (!parsed.hostname) throw new Error(`Invalid URL "${input}"`);
  return result;
}

function defaultOllamaUrl(): string {
  const env = process.env.OLLAMA_HOST;
  if (env && env.trim()) {
    try {
      return normalizeOllamaUrl(env);
    } catch {
      /* fall through to the default */
    }
  }
  return DEFAULT_OLLAMA_URL;
}

// ───────────────────────────── defaults & validation ─────────────────────────────

export function defaultSettings(): GlobalSettings {
  return {
    ollamaUrl: defaultOllamaUrl(),
    defaultChatModel: null,
    defaultCodeModel: null,
    defaultEffort: 'medium',
    defaultContextWindow: 32768,
    defaultPermissionMode: 'default',
    keepAlive: '30m',
    maxAgentTurns: 60,
    autoCompact: true,
    compactThreshold: 0.8,
    commandTimeoutMs: 120000,
    theme: 'dark',
    recentWorkspaces: [],
    chatSystemPrompt: '',
    codeSystemPrompt: '',
    shell: process.platform === 'win32' ? 'powershell' : 'bash',
    visionModel: null,
    autoVisionRouting: true,
    enableTerminalTools: true,
    enableBrowserTools: true,
    enableVisionTools: true,
    enableMcpTools: true,
    browserChannel: 'auto',
    browserExecutablePath: '',
    browserHeadless: true,
    browserViewport: { width: DEFAULT_BROWSER_VIEWPORT.width, height: DEFAULT_BROWSER_VIEWPORT.height },
    followAgentPanels: true,
    huggingfaceToken: '',
    huggingfaceTokenSet: false,
    trainingDevice: 'auto',
  };
}

export const DEFAULT_BROWSER_VIEWPORT = { width: 1280, height: 800 } as const;
export const BROWSER_VIEWPORT_LIMITS = { minWidth: 320, maxWidth: 3840, minHeight: 240, maxHeight: 2160 } as const;

export const EFFORTS: readonly Effort[] = ['off', 'low', 'medium', 'high'];
export const PERMISSION_MODES: readonly PermissionMode[] = ['default', 'acceptEdits', 'plan', 'bypass'];
export const MIN_CONTEXT_WINDOW = 512;
export const MAX_CONTEXT_WINDOW = 4 * 1024 * 1024;
export const MAX_RECENT_WORKSPACES = 10;
const MAX_PROMPT_CHARS = 200_000;

function fail(message: string): never {
  throw new Error(message);
}

function vEnum<T extends string>(allowed: readonly T[]) {
  return (v: unknown): T =>
    typeof v === 'string' && (allowed as readonly string[]).includes(v)
      ? (v as T)
      : fail(`must be one of ${allowed.map((a) => `"${a}"`).join(', ')}`);
}

function vInt(min: number, max: number) {
  return (v: unknown): number =>
    typeof v === 'number' && Number.isInteger(v) && v >= min && v <= max
      ? v
      : fail(`must be an integer between ${min} and ${max}`);
}

function vModelName(v: unknown): string | null {
  if (v === null) return null;
  if (typeof v !== 'string') fail('must be a model name or null');
  const t = v.trim();
  if (t.length > 300) fail('is too long');
  return t || null;
}

function vPrompt(v: unknown): string {
  if (typeof v !== 'string') fail('must be a string');
  if (v.length > MAX_PROMPT_CHARS) fail(`must be at most ${MAX_PROMPT_CHARS} characters`);
  return v;
}

const GO_DURATION = /^-?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:ns|us|µs|ms|s|m|h))+$/;

/** Ollama keep_alive: Go duration ("30m", "1h30m", "-1m" = forever, "0"); bare integers are seconds. */
function vKeepAlive(v: unknown): string {
  if (typeof v === 'number' && Number.isFinite(v)) v = String(Math.trunc(v));
  if (typeof v !== 'string') fail('must be a duration such as "30m", "1h" or "-1m"');
  const t = v.trim();
  if (t === '0') return '0';
  if (/^-\d+$/.test(t)) return '-1m';
  if (/^\d+$/.test(t)) return `${t}s`;
  if (t.length > 32 || !GO_DURATION.test(t)) fail('must be a duration such as "30m", "1h" or "-1m"');
  return t;
}

function vUrl(v: unknown): string {
  if (typeof v !== 'string') fail('must be a URL such as "http://127.0.0.1:11434"');
  try {
    return normalizeOllamaUrl(v);
  } catch (err) {
    return fail(`is not a valid URL: ${(err as Error).message}`);
  }
}

function vWorkspaces(v: unknown): string[] {
  if (!Array.isArray(v)) fail('must be an array of folder paths');
  const out: string[] = [];
  const seen = new Set<string>();
  for (const item of v) {
    if (typeof item !== 'string' || !item.trim()) fail('must contain only non-empty strings');
    if (item.length > 4096) fail('contains a path that is too long');
    const resolved = path.resolve(expandHome(item.trim()));
    const key = pathKey(resolved);
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(resolved);
    if (out.length >= MAX_RECENT_WORKSPACES) break;
  }
  return out;
}

function vBool(v: unknown): boolean {
  return typeof v === 'boolean' ? v : fail('must be true or false');
}

/** Absolute path of a browser executable, or '' (use the channel). Quotes from Explorer's "Copy as path" are stripped. */
function vExecutablePath(v: unknown): string {
  if (typeof v !== 'string') fail('must be an absolute file path or ""');
  let t = v.trim();
  if (t.length >= 2 && t.startsWith('"') && t.endsWith('"')) t = t.slice(1, -1).trim();
  if (!t) return '';
  if (t.length > 4096) fail('is too long');
  if (/[ -]/.test(t)) fail('contains invalid characters');
  const expanded = expandHome(t);
  if (!path.isAbsolute(expanded)) fail('must be an absolute path to the browser executable (e.g. msedge.exe or chrome.exe)');
  return path.normalize(expanded);
}

function vViewport(v: unknown): { width: number; height: number } {
  const L = BROWSER_VIEWPORT_LIMITS;
  const message = `must be { width, height } with integer width ${L.minWidth}–${L.maxWidth} and height ${L.minHeight}–${L.maxHeight}`;
  if (!isPlainObject(v)) fail(message);
  const { width, height } = v;
  if (typeof width !== 'number' || !Number.isInteger(width) || width < L.minWidth || width > L.maxWidth) fail(message);
  if (typeof height !== 'number' || !Number.isInteger(height) || height < L.minHeight || height > L.maxHeight) fail(message);
  return { width, height };
}

/** Hugging Face token: null clears it (→ ''). */
function vHuggingfaceToken(v: unknown): string {
  if (v === null) return '';
  if (typeof v !== 'string') fail('must be a string');
  const t = v.trim();
  if (t.length > 512) fail('is too long');
  if (/[\s -]/.test(t)) fail('must not contain spaces or control characters');
  return t;
}

/** Keys a client can write. `huggingfaceTokenSet` is computed from `huggingfaceToken`. */
export type WritableSettingsKey = Exclude<keyof GlobalSettings, 'huggingfaceTokenSet'>;

type Validators = { [K in WritableSettingsKey]: (v: unknown) => GlobalSettings[K] };

const validators: Validators = {
  ollamaUrl: vUrl,
  defaultChatModel: vModelName,
  defaultCodeModel: vModelName,
  defaultEffort: vEnum(EFFORTS),
  defaultContextWindow: vInt(MIN_CONTEXT_WINDOW, MAX_CONTEXT_WINDOW),
  defaultPermissionMode: vEnum(PERMISSION_MODES),
  keepAlive: vKeepAlive,
  maxAgentTurns: vInt(1, 1000),
  autoCompact: (v) => (typeof v === 'boolean' ? v : fail('must be true or false')),
  compactThreshold: (v) =>
    typeof v === 'number' && Number.isFinite(v) && v >= 0.05 && v <= 1 ? v : fail('must be a number between 0.05 and 1'),
  commandTimeoutMs: vInt(1000, 600000),
  theme: vEnum(['system', 'light', 'dark'] as const),
  recentWorkspaces: vWorkspaces,
  chatSystemPrompt: vPrompt,
  codeSystemPrompt: vPrompt,
  shell: vEnum(['powershell', 'cmd', 'bash'] as const),
  visionModel: vModelName,
  autoVisionRouting: vBool,
  enableTerminalTools: vBool,
  enableBrowserTools: vBool,
  enableVisionTools: vBool,
  enableMcpTools: vBool,
  browserChannel: vEnum(['auto', 'msedge', 'chrome'] as const),
  browserExecutablePath: vExecutablePath,
  browserHeadless: vBool,
  browserViewport: vViewport,
  followAgentPanels: vBool,
  huggingfaceToken: vHuggingfaceToken,
  trainingDevice: vEnum(['auto', 'gpu', 'cpu'] as const),
};

/** Settings keys that can be written (PUT /api/settings, settings.json). */
export const SETTINGS_KEYS = Object.keys(validators) as WritableSettingsKey[];

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

/**
 * Validates a settings patch (PUT /api/settings). Unknown keys are ignored; invalid values throw HttpError(400).
 * Returns the normalized patch.
 *
 * Hugging Face token: GET responses always carry `huggingfaceToken: ''`, so an empty/blank value in a patch means
 * "unchanged" (a client echoing settings back never wipes the token). `null`, or `huggingfaceTokenSet: false` without
 * a new token, clears it. `huggingfaceTokenSet` is otherwise read-only.
 */
export function validateSettingsPatch(patch: unknown): Partial<GlobalSettings> {
  if (!isPlainObject(patch)) throw new HttpError(400, 'Settings must be a JSON object.');
  const out: Record<string, unknown> = {};
  for (const key of SETTINGS_KEYS) {
    if (!Object.prototype.hasOwnProperty.call(patch, key) || patch[key] === undefined) continue;
    const value = patch[key];
    if (key === 'huggingfaceToken' && typeof value === 'string' && value.trim() === '') continue;
    try {
      out[key] = validators[key](value);
    } catch (err) {
      throw new HttpError(400, `Invalid setting "${key}": ${(err as Error).message}.`);
    }
  }
  if (patch.huggingfaceTokenSet === false && !Object.prototype.hasOwnProperty.call(out, 'huggingfaceToken')) {
    out.huggingfaceToken = '';
  }
  return out as Partial<GlobalSettings>;
}

/** Merges a raw settings object (e.g. settings.json) over the defaults, dropping invalid values key by key. */
export function sanitizeSettings(raw: unknown): GlobalSettings {
  const result = defaultSettings() as unknown as Record<string, unknown>;
  if (isPlainObject(raw)) {
    for (const key of SETTINGS_KEYS) {
      if (!Object.prototype.hasOwnProperty.call(raw, key) || raw[key] === undefined) continue;
      try {
        result[key] = validators[key](raw[key]);
      } catch {
        /* keep default */
      }
    }
  }
  const settings = result as unknown as GlobalSettings;
  settings.huggingfaceTokenSet = settings.huggingfaceToken !== '';
  return settings;
}

/** Settings as sent to clients: the Hugging Face token itself never leaves the server. */
export function toPublicSettings(settings: GlobalSettings): GlobalSettings {
  return { ...settings, huggingfaceToken: '', huggingfaceTokenSet: settings.huggingfaceToken !== '' };
}

/** The persisted form of the settings (computed keys omitted). */
function toStoredSettings(settings: GlobalSettings): Omit<GlobalSettings, 'huggingfaceTokenSet'> {
  const { huggingfaceTokenSet: _computed, ...stored } = settings;
  return stored;
}

// ───────────────────────────── settings store ─────────────────────────────

/** Settings for one data dir, cached in memory. Shared per directory so every caller sees the same values. */
export class SettingsStore {
  private cache: GlobalSettings | null = null;

  constructor(readonly dataDir: string) {}

  get file(): string {
    return path.join(this.dataDir, 'settings.json');
  }

  private read(): GlobalSettings {
    let text: string;
    try {
      text = fs.readFileSync(this.file, 'utf8');
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code !== 'ENOENT') {
        console.error(`[localclaude] could not read ${this.file}:`, (err as Error).message);
      }
      return defaultSettings();
    }
    try {
      return sanitizeSettings(JSON.parse(text.replace(/^﻿/, '')));
    } catch {
      const moved = quarantineFileSync(this.file);
      console.error(
        `[localclaude] ${this.file} is not valid JSON — using defaults${moved ? ` (old file moved to ${moved})` : ''}`,
      );
      return defaultSettings();
    }
  }

  /** Current settings (a fresh copy — callers may not mutate the cache). */
  get(): GlobalSettings {
    if (!this.cache) this.cache = this.read();
    return structuredClone(this.cache);
  }

  /** Validates (HttpError 400 on invalid input), merges, persists atomically and returns the new settings. */
  update(patch: unknown): GlobalSettings {
    const valid = validateSettingsPatch(patch);
    const current = this.cache ?? this.read();
    const next: GlobalSettings = { ...current, ...valid };
    next.huggingfaceTokenSet = next.huggingfaceToken !== '';
    writeFileAtomicSync(this.file, JSON.stringify(toStoredSettings(next), null, 2) + '\n');
    this.cache = next;
    return structuredClone(next);
  }

  /** Drops the in-memory cache (next get() re-reads the file). */
  invalidate(): void {
    this.cache = null;
  }
}

const settingsStores = new Map<string, SettingsStore>();

export function getSettingsStore(dataDir: string = getDataDir()): SettingsStore {
  const key = pathKey(dataDir);
  let store = settingsStores.get(key);
  if (!store) {
    store = new SettingsStore(path.resolve(dataDir));
    settingsStores.set(key, store);
  }
  return store;
}

/** Settings for the current data dir, defaults merged in. */
export function loadSettings(): GlobalSettings {
  return getSettingsStore().get();
}

/** Validates + persists a patch for the current data dir. Throws HttpError(400) on invalid values. */
export function saveSettings(patch: Partial<GlobalSettings>): GlobalSettings {
  return getSettingsStore().update(patch);
}
