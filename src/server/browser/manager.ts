import fs from 'node:fs';
import type { Browser, BrowserContext, CDPSession, ConsoleMessage, Dialog, Frame, Page, Request, Response } from 'playwright-core';
import type { BrowserInputEvent, BrowserState, BrowserTab, ConsoleEntry, GlobalSettings } from '../../shared/protocol';
import { DEFAULT_BROWSER_VIEWPORT, defaultSettings } from '../config';
import { isOwnServerUrl } from '../security';
import { cdpKeyDetails } from './keys';
import {
  BrowserError,
  cleanPlaywrightMessage,
  describeNavigationError,
  isClosedError,
  isLocalBrowserUrl,
  isTimeoutError,
  normalizeBrowserUrl,
  stripHash,
} from './urls';

/**
 * Agent browser (SPEC-PHASE2 §P4): one shared Chromium-based browser (installed Microsoft Edge or Google Chrome via
 * playwright-core), a BrowserContext per LocalClaude session with tracked tabs, console/network capture, auto-dismissed
 * dialogs, a CDP screencast while someone watches, input passthrough and automatic relaunch after a crash.
 */

export { BrowserError } from './urls';

export interface BrowserFrame {
  /** base64 JPEG */
  data: string;
  /** CSS pixels of the page viewport the frame shows (map client coordinates against these) */
  width: number;
  height: number;
}

export interface NavigateOptions {
  newTab?: boolean;
  byAgent?: boolean;
  /** Directory relative file paths ("index.html") resolve against — normally the session workspace */
  base?: string | null;
}

export interface NavigateResult {
  url: string;
  title: string;
  status: number | null;
}

export interface ScreenshotResult {
  /** PNG bytes */
  data: Buffer;
  width: number;
  height: number;
  url: string;
}

export interface ConsoleQuery {
  /** Only entries the agent has not read yet (advances the agent's read cursor) */
  onlyNew?: boolean;
  /** 'error' = error + pageerror + network, 'warning' = those + warnings, 'all' (default) */
  level?: 'error' | 'warning' | 'all';
  /** Only entries with id > sinceId (does not move the read cursor) */
  sinceId?: number;
}

export interface EvaluateResult {
  ok: boolean;
  /** 'string' | 'number' | 'object' | 'array' | 'element' | 'undefined' | 'error' | … */
  type: string;
  text: string;
}

type Viewport = { width: number; height: number };
type BrowserCommandName = 'back' | 'forward' | 'reload' | 'close';

const CONSOLE_LIMIT = 1000;
const CONSOLE_TEXT_LIMIT = 4000;
const MAX_FPS = 12;
const FRAME_INTERVAL_MS = Math.ceil(1000 / MAX_FPS);
const STATE_COALESCE_MS = 40;
const NAV_TIMEOUT_MS = 30_000;
const LOAD_WAIT_MS = 10_000;
const CLOSE_TIMEOUT_MS = 10_000;
const LAUNCH_TIMEOUT_MS = 30_000;
const IDLE_BROWSER_CLOSE_MS = 60_000;
const RELAUNCH_DELAY_MS = 500;
const RELAUNCH_WINDOW_MS = 60_000;
const MAX_RELAUNCHES = 3;
const LOADING_STALE_MS = 45_000;
const NAV_PENDING_STALE_MS = 10_000;
const STALE_REQUEST_MS = 10_000;
const FIRST_FRAME_FALLBACK_MS = 300;
const EVAL_TIMEOUT_MS = 30_000;

export const NO_PAGE_MESSAGE = 'No page is open in the browser. Open one first with the browser tool\'s "open" action.';

interface PageRecord {
  page: Page;
  title: string;
  docUrl: string;
  /** timestamp of a main-frame navigation request that has not committed yet (0 = none) */
  navPendingSince: number;
  inflight: Map<Request, number>;
  lastNetworkAt: number;
  cdp: Promise<CDPSession> | null;
}

interface FramePayload {
  data: string;
  sessionId: number;
  metadata: { deviceWidth?: number; deviceHeight?: number };
}

interface Screencast {
  record: PageRecord;
  cdp: CDPSession;
  handler: (ev: FramePayload) => void;
  frames: number;
}

interface SessionRecord {
  id: string;
  context: BrowserContext | null;
  contextBrowser: Browser | null;
  contextPromise: Promise<BrowserContext> | null;
  pagePromise: Promise<Page> | null;
  pages: PageRecord[];
  active: PageRecord | null;
  viewport: Viewport | null;
  console: ConsoleEntry[];
  nextConsoleId: number;
  agentReadId: number;
  errorCount: number;
  loading: boolean;
  loadingSince: number;
  lastAgentActionAt: number | null;
  error: string | null;
  watchers: Set<string>;
  cast: Screencast | null;
  castQueue: Promise<void>;
  lastFrameAt: number;
  pendingFrame: BrowserFrame | null;
  frameTimer: NodeJS.Timeout | null;
  stateTimer: NodeJS.Timeout | null;
  buttons: number;
  generation: number;
  restore: { urls: string[]; activeIndex: number } | null;
}

type PlaywrightModule = typeof import('playwright-core');

let playwrightPromise: Promise<PlaywrightModule> | null = null;

function loadPlaywright(): Promise<PlaywrightModule> {
  if (!playwrightPromise) {
    playwrightPromise = import('playwright-core').catch((err: unknown) => {
      playwrightPromise = null;
      throw new BrowserError(
        'playwright_missing',
        `The browser automation library (playwright-core) could not be loaded: ${err instanceof Error ? err.message : String(err)}. Reinstall dependencies with npm install.`,
      );
    });
  }
  return playwrightPromise;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, Math.max(0, ms)));
}

function withTimeout<T>(promise: Promise<T>, ms: number, onTimeout?: () => Error): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => reject(onTimeout ? onTimeout() : new Error(`Timed out after ${ms} ms`)), ms);
    timer.unref?.();
    promise.then(
      (v) => {
        clearTimeout(timer);
        resolve(v);
      },
      (e) => {
        clearTimeout(timer);
        reject(e);
      },
    );
  });
}

function firstLine(text: string): string {
  return (text.split('\n')[0] ?? '').trim();
}

function clip(text: string, max: number): string {
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}

export function isErrorLevel(level: ConsoleEntry['level']): boolean {
  return level === 'error' || level === 'pageerror' || level === 'network';
}

function matchesLevel(level: ConsoleEntry['level'], filter: 'error' | 'warning' | 'all'): boolean {
  if (filter === 'all') return true;
  if (filter === 'warning') return level === 'warning' || isErrorLevel(level);
  return isErrorLevel(level);
}

/** Width/height from a PNG's IHDR chunk. */
export function pngSize(buf: Buffer): Viewport | null {
  if (buf.length < 24) return null;
  if (buf.readUInt32BE(0) !== 0x89504e47 || buf.readUInt32BE(4) !== 0x0d0a1a0a) return null;
  return { width: buf.readUInt32BE(16), height: buf.readUInt32BE(20) };
}

function validViewport(v: unknown): Viewport | null {
  if (!v || typeof v !== 'object') return null;
  const { width, height } = v as { width?: unknown; height?: unknown };
  if (typeof width !== 'number' || typeof height !== 'number') return null;
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 100 || height < 100) return null;
  return { width, height };
}

interface LaunchAttempt {
  label: string;
  options: { channel?: string; executablePath?: string };
}

/** Browsers to try, in order: explicit executable › channel (auto: Edge, then Chrome). */
export function browserLaunchAttempts(settings: Pick<GlobalSettings, 'browserExecutablePath' | 'browserChannel'>): LaunchAttempt[] {
  const exe = (settings.browserExecutablePath ?? '').trim();
  if (exe) return [{ label: exe, options: { executablePath: exe } }];
  const edge: LaunchAttempt = { label: 'Microsoft Edge', options: { channel: 'msedge' } };
  const chrome: LaunchAttempt = { label: 'Google Chrome', options: { channel: 'chrome' } };
  if (settings.browserChannel === 'msedge') return [edge];
  if (settings.browserChannel === 'chrome') return [chrome];
  return [edge, chrome];
}

function launchKey(settings: GlobalSettings): string {
  return JSON.stringify([(settings.browserExecutablePath ?? '').trim(), settings.browserChannel, settings.browserHeadless !== false]);
}

/** Runs in the page (Runtime.callFunctionOn, `this` = the evaluated value): readable text for any JS value. */
const SERIALIZE_FUNCTION = `async function () {
  let value = this;
  if (typeof value === 'function') value = await value();
  else if (value && typeof value === 'object' && typeof value.then === 'function') value = await value;
  const clip = (s, n) => (s.length > n ? s.slice(0, n) + '…' : s);
  const isNode = (v) => typeof Node !== 'undefined' && v instanceof Node;
  const describeNode = (n) => {
    if (n.nodeType === 1) return clip(n.outerHTML, 2000);
    if (n.nodeType === 3) return JSON.stringify(clip(n.textContent || '', 1000));
    if (n.nodeType === 9) return '#document (title: ' + JSON.stringify(n.title || '') + ')';
    return n.nodeName;
  };
  const type = value === null ? 'null' : Array.isArray(value) ? 'array' : isNode(value) ? 'element' : typeof value;
  if (type === 'string') return { type, text: value };
  if (['undefined', 'number', 'boolean', 'bigint', 'symbol', 'null'].includes(type)) return { type, text: String(value) };
  if (type === 'function') return { type, text: clip(String(value), 2000) };
  if (type === 'element') return { type, text: describeNode(value) };
  const seen = new WeakSet();
  let count = 0;
  const replacer = function (key, v) {
    if (++count > 20000) return '[…]';
    if (typeof v === 'bigint') return v.toString() + 'n';
    if (typeof v === 'function') return '[Function' + (v.name ? ' ' + v.name : '') + ']';
    if (typeof v === 'symbol') return v.toString();
    if (v === undefined) return key === '' ? v : '[undefined]';
    if (typeof v === 'number' && !Number.isFinite(v)) return String(v);
    if (v && typeof v === 'object') {
      if (isNode(v)) {
        if (v.nodeType === 1) {
          const text = (v.textContent || '').trim().replace(/\\s+/g, ' ');
          return '<' + v.tagName.toLowerCase() + (v.id ? '#' + v.id : '') + '>' + (text ? ' ' + clip(text, 80) : '');
        }
        return describeNode(v);
      }
      if (typeof Window !== 'undefined' && v instanceof Window) return '[Window]';
      if (v instanceof Error) return { name: v.name, message: v.message, stack: v.stack };
      if (v instanceof Map) return { '[Map]': Array.from(v.entries()) };
      if (v instanceof Set) return { '[Set]': Array.from(v) };
      if ((typeof NodeList !== 'undefined' && v instanceof NodeList) || (typeof HTMLCollection !== 'undefined' && v instanceof HTMLCollection)) return Array.from(v);
      if (seen.has(v)) return '[Circular]';
      seen.add(v);
    }
    return v;
  };
  try {
    const text = JSON.stringify(value, replacer, 2);
    return { type, text: text === undefined ? String(value) : clip(text, 200000) };
  } catch (e) {
    return { type, text: String(value) };
  }
}`;

interface CdpRemoteObject {
  type: string;
  subtype?: string;
  value?: unknown;
  unserializableValue?: string;
  description?: string;
  objectId?: string;
}

interface CdpExceptionDetails {
  text: string;
  lineNumber?: number;
  exception?: { description?: string; className?: string };
}

function describeException(details: CdpExceptionDetails): string {
  const description = details.exception?.description ?? '';
  const text = description || details.text || 'Uncaught exception';
  return text.split('\n').slice(0, 8).join('\n');
}

export class BrowserManager {
  private readonly sessions = new Map<string, SessionRecord>();
  private readonly frameListeners = new Set<(sessionId: string, frame: BrowserFrame) => void>();
  private readonly stateListeners = new Set<(state: BrowserState) => void>();
  private readonly consoleListeners = new Set<(sessionId: string, entry: ConsoleEntry) => void>();
  private browser: Browser | null = null;
  private browserKey: string | null = null;
  private launching: Promise<Browser> | null = null;
  /** Bumped by closeAll(): launches and restores started before it are abandoned */
  private epoch = 0;
  private readonly expectedDisconnects = new WeakSet<Browser>();
  private idleTimer: NodeJS.Timeout | null = null;
  private relaunchTimer: NodeJS.Timeout | null = null;
  private relaunchTimes: number[] = [];
  private settingsProvider: (() => GlobalSettings) | null = null;
  private lastSeenSettings: GlobalSettings | null = null;

  // ───────────────────────── configuration ─────────────────────────

  /** Server wiring: where browser settings (channel, path, headless, viewport) come from. */
  configure(opts: { getSettings: () => GlobalSettings }): void {
    this.settingsProvider = opts.getSettings;
  }

  /** Settings seen with a tool call; used when configure() was never called (tests, embedded use). */
  noteSettings(settings: GlobalSettings | null | undefined): void {
    if (settings && typeof settings === 'object') this.lastSeenSettings = settings;
  }

  private settings(): GlobalSettings {
    if (this.settingsProvider) {
      try {
        return this.settingsProvider();
      } catch {
        /* fall back below */
      }
    }
    return this.lastSeenSettings ?? defaultSettings();
  }

  private viewportSetting(): Viewport {
    return validViewport(this.settings().browserViewport) ?? { ...DEFAULT_BROWSER_VIEWPORT };
  }

  // ───────────────────────── events ─────────────────────────

  onFrame(cb: (sessionId: string, frame: BrowserFrame) => void): () => void {
    this.frameListeners.add(cb);
    return () => {
      this.frameListeners.delete(cb);
    };
  }

  onState(cb: (state: BrowserState) => void): () => void {
    this.stateListeners.add(cb);
    return () => {
      this.stateListeners.delete(cb);
    };
  }

  onConsole(cb: (sessionId: string, entry: ConsoleEntry) => void): () => void {
    this.consoleListeners.add(cb);
    return () => {
      this.consoleListeners.delete(cb);
    };
  }

  private emitState(sessionId: string): void {
    if (this.stateListeners.size === 0) return;
    const state = this.getState(sessionId);
    for (const cb of [...this.stateListeners]) {
      try {
        cb(state);
      } catch {
        /* listener errors are not ours */
      }
    }
  }

  private scheduleState(s: SessionRecord): void {
    if (s.stateTimer) return;
    s.stateTimer = setTimeout(() => {
      s.stateTimer = null;
      this.emitState(s.id);
    }, STATE_COALESCE_MS);
    s.stateTimer.unref?.();
  }

  private emitFrame(sessionId: string, frame: BrowserFrame): void {
    for (const cb of [...this.frameListeners]) {
      try {
        cb(sessionId, frame);
      } catch {
        /* ignore */
      }
    }
  }

  // ───────────────────────── state ─────────────────────────

  getState(sessionId: string): BrowserState {
    const s = this.sessions.get(sessionId);
    const viewport = s?.viewport ?? this.viewportSetting();
    if (!s) {
      return {
        sessionId,
        open: false,
        url: null,
        title: null,
        loading: false,
        tabs: [],
        viewport: { ...viewport },
        consoleErrorCount: 0,
        lastAgentActionAt: null,
        error: null,
      };
    }
    const active = s.active;
    return {
      sessionId,
      open: !!s.context && s.pages.length > 0,
      url: active ? active.page.url() : null,
      title: active ? active.title : null,
      loading: s.loading && !!active && Date.now() - s.loadingSince < LOADING_STALE_MS,
      tabs: this.tabsOf(s),
      viewport: { ...viewport },
      consoleErrorCount: s.errorCount,
      lastAgentActionAt: s.lastAgentActionAt,
      error: s.error,
    };
  }

  /** The session's active page, or null when none is open (never launches anything). */
  activePage(sessionId: string): Page | null {
    const rec = this.sessions.get(sessionId)?.active ?? null;
    return rec && !rec.page.isClosed() ? rec.page : null;
  }

  isOpen(sessionId: string): boolean {
    return this.activePage(sessionId) !== null;
  }

  /** Record that the agent is using the browser now ("Agent is using the browser" pill). */
  markAgentAction(sessionId: string): void {
    const s = this.session(sessionId);
    s.lastAgentActionAt = Date.now();
    this.scheduleState(s);
  }

  private session(sessionId: string): SessionRecord {
    let s = this.sessions.get(sessionId);
    if (!s) {
      s = {
        id: sessionId,
        context: null,
        contextBrowser: null,
        contextPromise: null,
        pagePromise: null,
        pages: [],
        active: null,
        viewport: null,
        console: [],
        nextConsoleId: 1,
        agentReadId: 0,
        errorCount: 0,
        loading: false,
        loadingSince: 0,
        lastAgentActionAt: null,
        error: null,
        watchers: new Set(),
        cast: null,
        castQueue: Promise.resolve(),
        lastFrameAt: 0,
        pendingFrame: null,
        frameTimer: null,
        stateTimer: null,
        buttons: 0,
        generation: 0,
        restore: null,
      };
      this.sessions.set(sessionId, s);
    }
    return s;
  }

  private tabsOf(s: SessionRecord): BrowserTab[] {
    return s.pages.map((rec, index) => ({ index, url: rec.page.url(), title: rec.title, active: rec === s.active }));
  }

  private requireActive(sessionId: string): PageRecord {
    const rec = this.sessions.get(sessionId)?.active ?? null;
    if (!rec || rec.page.isClosed()) throw new BrowserError('no_page', NO_PAGE_MESSAGE);
    return rec;
  }

  private setLoading(s: SessionRecord, loading: boolean): void {
    if (s.loading === loading) return;
    s.loading = loading;
    s.loadingSince = Date.now();
    this.scheduleState(s);
  }

  // ───────────────────────── browser lifecycle ─────────────────────────

  private hasOpenContexts(): boolean {
    for (const s of this.sessions.values()) if (s.context || s.contextPromise) return true;
    return false;
  }

  private async getBrowser(): Promise<Browser> {
    const settings = this.settings();
    const key = launchKey(settings);
    if (this.browser && this.browser.isConnected()) {
      if (this.browserKey === key || this.hasOpenContexts()) return this.browser;
      // browser settings changed and nothing is open: restart with the new settings
      const old = this.browser;
      this.browser = null;
      this.browserKey = null;
      this.expectedDisconnects.add(old);
      await withTimeout(old.close(), CLOSE_TIMEOUT_MS).catch(() => {});
    }
    if (!this.launching) {
      const epoch = this.epoch;
      const launching = this.launch(settings).then(async (browser) => {
        if (epoch !== this.epoch) {
          this.expectedDisconnects.add(browser);
          await withTimeout(browser.close(), CLOSE_TIMEOUT_MS).catch(() => {});
          throw new BrowserError('closed', 'The browser was shut down while it was starting.');
        }
        this.browser = browser;
        this.browserKey = key;
        browser.on('disconnected', () => this.onDisconnected(browser));
        return browser;
      });
      this.launching = launching;
      launching
        .finally(() => {
          if (this.launching === launching) this.launching = null;
        })
        .catch(() => {});
    }
    return this.launching;
  }

  private async launch(settings: GlobalSettings): Promise<Browser> {
    const pw = await loadPlaywright();
    const attempts = browserLaunchAttempts(settings);
    const exe = (settings.browserExecutablePath ?? '').trim();
    if (exe) {
      let exists = false;
      try {
        exists = fs.statSync(exe).isFile();
      } catch {
        exists = false;
      }
      if (!exists) {
        throw new BrowserError(
          'no_browser',
          `The browser path set in Settings does not exist: ${exe}. Fix the path, or clear it to use Microsoft Edge or Google Chrome.`,
        );
      }
    }
    const failures: string[] = [];
    for (const attempt of attempts) {
      try {
        return await pw.chromium.launch({
          ...attempt.options,
          headless: settings.browserHeadless !== false,
          timeout: LAUNCH_TIMEOUT_MS,
          handleSIGINT: false,
          handleSIGTERM: false,
          handleSIGHUP: false,
        });
      } catch (err) {
        failures.push(`${attempt.label}: ${firstLine(cleanPlaywrightMessage(err))}`);
      }
    }
    if (exe) {
      throw new BrowserError(
        'no_browser',
        `Could not start the browser at ${exe} (${failures[0] ?? 'unknown error'}). Fix the browser path in Settings or clear it to use Microsoft Edge or Google Chrome.`,
      );
    }
    if (attempts.length === 1) {
      throw new BrowserError(
        'no_browser',
        `Could not start ${attempts[0].label} (${failures[0] ?? 'unknown error'}). Install it, or choose another browser or set a browser path in Settings.`,
      );
    }
    throw new BrowserError(
      'no_browser',
      `No supported browser found (Microsoft Edge or Google Chrome). Set a browser path in Settings. (${failures.join('; ')})`,
    );
  }

  private onDisconnected(browser: Browser): void {
    if (this.browser === browser) {
      this.browser = null;
      this.browserKey = null;
    }
    const expected = this.expectedDisconnects.has(browser);
    let affected = false;
    for (const s of this.sessions.values()) {
      if (!s.context || s.contextBrowser !== browser) continue;
      this.detachContext(s, !expected);
      affected = true;
    }
    if (!expected && (affected || [...this.sessions.values()].some((s) => s.restore))) this.scheduleRelaunch();
  }

  private onContextClosed(s: SessionRecord, context: BrowserContext): void {
    if (s.context !== context) return; // closed by us
    const expected = s.contextBrowser ? this.expectedDisconnects.has(s.contextBrowser) : false;
    this.detachContext(s, !expected);
    if (!expected) this.scheduleRelaunch();
  }

  private detachContext(s: SessionRecord, unexpected: boolean): void {
    if (unexpected && s.pages.length) {
      const urls = s.pages.map((r) => r.page.url());
      const activeIndex = s.active ? Math.max(0, s.pages.indexOf(s.active)) : 0;
      s.restore = { urls, activeIndex };
      s.error = 'The browser closed unexpectedly — restarting it…';
    }
    this.dropScreencast(s);
    s.context = null;
    s.contextBrowser = null;
    for (const rec of s.pages) rec.inflight.clear();
    s.pages = [];
    s.active = null;
    s.loading = false;
    s.buttons = 0;
    this.scheduleState(s);
    this.scheduleIdleClose();
  }

  private scheduleRelaunch(): void {
    if (this.relaunchTimer) return;
    this.relaunchTimer = setTimeout(() => {
      this.relaunchTimer = null;
      void this.relaunch();
    }, RELAUNCH_DELAY_MS);
    this.relaunchTimer.unref?.();
  }

  private async relaunch(): Promise<void> {
    const pending = [...this.sessions.values()].filter((s) => s.restore);
    if (!pending.length) return;
    const now = Date.now();
    this.relaunchTimes = this.relaunchTimes.filter((t) => now - t < RELAUNCH_WINDOW_MS);
    if (this.relaunchTimes.length >= MAX_RELAUNCHES) {
      for (const s of pending) {
        s.restore = null;
        s.error =
          'The browser keeps closing unexpectedly, so it was not restarted again. Open a page to try again, or choose another browser in Settings.';
        this.scheduleState(s);
      }
      return;
    }
    this.relaunchTimes.push(now);
    const epoch = this.epoch;
    await Promise.all(pending.map((s) => this.restoreSession(s, epoch)));
  }

  private async restoreSession(s: SessionRecord, epoch: number): Promise<void> {
    const restore = s.restore;
    if (!restore) return;
    s.restore = null;
    const generation = s.generation;
    try {
      const context = await this.ensureContext(s);
      const records: PageRecord[] = [];
      for (const url of restore.urls) {
        if (epoch !== this.epoch || generation !== s.generation) return;
        const page = await context.newPage();
        records.push(this.recordFor(s, page));
        if (/^(?:https?|file):/i.test(url)) {
          await page.goto(url, { waitUntil: 'domcontentloaded', timeout: NAV_TIMEOUT_MS }).catch(() => {});
        }
      }
      if (epoch !== this.epoch || generation !== s.generation) return;
      const active = records[Math.min(restore.activeIndex, records.length - 1)];
      if (active && s.pages.includes(active)) this.setActive(s, active);
      s.error = null;
      this.pushConsole(s, {
        level: 'warning',
        text: `The browser closed unexpectedly and was restarted; reopened ${records.length} tab${records.length === 1 ? '' : 's'}.`,
        url: null,
        line: null,
      });
      for (const rec of records) void this.refreshTitle(s, rec);
    } catch (err) {
      if (generation !== s.generation) return;
      s.error = `The browser closed unexpectedly and could not be restarted: ${err instanceof Error ? firstLine(cleanPlaywrightMessage(err)) : String(err)}`;
    }
    this.scheduleState(s);
  }

  private cancelIdleClose(): void {
    if (this.idleTimer) clearTimeout(this.idleTimer);
    this.idleTimer = null;
  }

  private scheduleIdleClose(): void {
    if (this.idleTimer || !this.browser || this.hasOpenContexts()) return;
    this.idleTimer = setTimeout(() => {
      this.idleTimer = null;
      if (this.hasOpenContexts() || this.launching) return;
      const browser = this.browser;
      if (!browser) return;
      this.browser = null;
      this.browserKey = null;
      this.expectedDisconnects.add(browser);
      void withTimeout(browser.close(), CLOSE_TIMEOUT_MS).catch(() => {});
    }, IDLE_BROWSER_CLOSE_MS);
    this.idleTimer.unref?.();
  }

  private async ensureContext(s: SessionRecord): Promise<BrowserContext> {
    if (s.context) return s.context;
    if (!s.contextPromise) {
      const generation = s.generation;
      const promise = (async () => {
        const browser = await this.getBrowser();
        const viewport = this.viewportSetting();
        let context: BrowserContext;
        try {
          context = await browser.newContext({ viewport, deviceScaleFactor: 1 });
        } catch (err) {
          if (isClosedError(err)) throw new BrowserError('closed', 'The browser closed while opening a window. Try again.');
          throw new BrowserError('action_failed', `Could not open a browser window: ${firstLine(cleanPlaywrightMessage(err))}`);
        }
        if (generation !== s.generation) {
          await withTimeout(context.close(), CLOSE_TIMEOUT_MS).catch(() => {});
          throw new BrowserError('closed', 'The browser for this session was closed while it was starting.');
        }
        s.context = context;
        s.contextBrowser = browser;
        s.viewport = viewport;
        s.error = null;
        // Never let the agent's browser load or call Somnus itself (its UI could change settings or approve prompts).
        await context.route((u) => isOwnServerUrl(u), (route) => route.abort('blockedbyclient')).catch(() => {});
        context.setDefaultNavigationTimeout(NAV_TIMEOUT_MS);
        context.setDefaultTimeout(15_000);
        context.on('page', (page) => {
          if (s.context !== context) return;
          this.setActive(s, this.recordFor(s, page));
        });
        context.on('close', () => this.onContextClosed(s, context));
        this.cancelIdleClose();
        this.scheduleState(s);
        return context;
      })();
      s.contextPromise = promise;
      promise
        .finally(() => {
          if (s.contextPromise === promise) s.contextPromise = null;
        })
        .catch(() => {});
    }
    return s.contextPromise;
  }

  /** Lazily launches the browser (shared) and a BrowserContext + page for the session; returns the active page. */
  async ensurePage(sessionId: string): Promise<Page> {
    const s = this.session(sessionId);
    if (s.active && !s.active.page.isClosed()) return s.active.page;
    if (!s.pagePromise) {
      const generation = s.generation;
      const promise = (async () => {
        const context = await this.ensureContext(s);
        if (s.active && !s.active.page.isClosed()) return s.active.page;
        let page: Page;
        try {
          page = await context.newPage();
        } catch (err) {
          if (isClosedError(err)) throw new BrowserError('closed', 'The browser closed while opening a page. Try again.');
          throw new BrowserError('action_failed', `Could not open a new tab: ${firstLine(cleanPlaywrightMessage(err))}`);
        }
        if (generation !== s.generation) {
          await page.close().catch(() => {});
          throw new BrowserError('closed', 'The browser for this session was closed.');
        }
        this.setActive(s, this.recordFor(s, page));
        return page;
      })();
      s.pagePromise = promise;
      promise
        .finally(() => {
          if (s.pagePromise === promise) s.pagePromise = null;
        })
        .catch(() => {});
    }
    return s.pagePromise;
  }

  // ───────────────────────── pages & instrumentation ─────────────────────────

  private recordFor(s: SessionRecord, page: Page): PageRecord {
    const existing = s.pages.find((r) => r.page === page);
    if (existing) return existing;
    const rec: PageRecord = {
      page,
      title: '',
      docUrl: page.url(),
      navPendingSince: 0,
      inflight: new Map(),
      lastNetworkAt: 0,
      cdp: null,
    };
    s.pages.push(rec);
    this.instrument(s, rec);
    this.scheduleState(s);
    return rec;
  }

  private setActive(s: SessionRecord, rec: PageRecord): void {
    if (!s.pages.includes(rec)) return;
    if (s.active !== rec) {
      s.active = rec;
      s.loading = false;
      s.buttons = 0;
      void rec.page.bringToFront().catch(() => {});
    }
    this.syncScreencast(s);
    this.scheduleState(s);
  }

  private instrument(s: SessionRecord, rec: PageRecord): void {
    const page = rec.page;
    const live = () => s.pages.includes(rec);
    page.on('console', (msg) => {
      if (live()) this.onConsoleMessage(s, msg);
    });
    page.on('pageerror', (err) => {
      if (live()) this.onPageError(s, err);
    });
    page.on('request', (req) => {
      if (live()) this.onRequest(s, rec, req);
    });
    page.on('requestfinished', (req) => {
      rec.inflight.delete(req);
      rec.lastNetworkAt = Date.now();
    });
    page.on('requestfailed', (req) => {
      rec.inflight.delete(req);
      rec.lastNetworkAt = Date.now();
      if (live()) this.onRequestFailed(s, rec, req);
    });
    page.on('response', (res) => {
      if (live()) this.onResponse(s, res);
    });
    page.on('framenavigated', (frame) => {
      if (live()) this.onFrameNavigated(s, rec, frame);
    });
    page.on('domcontentloaded', () => {
      if (live()) void this.refreshTitle(s, rec);
    });
    page.on('load', () => {
      if (!live()) return;
      if (s.active === rec) this.setLoading(s, false);
      void this.refreshTitle(s, rec);
    });
    page.on('dialog', (dialog) => this.onDialog(s, rec, dialog));
    page.on('crash', () => {
      if (!live()) return;
      this.pushConsole(s, {
        level: 'pageerror',
        text: 'The page crashed (its renderer process died). Open the URL again to reload it.',
        url: page.url(),
        line: null,
      });
      if (s.active === rec) this.setLoading(s, false);
    });
    page.on('close', () => this.onPageClosed(s, rec));
  }

  private onRequest(s: SessionRecord, rec: PageRecord, req: Request): void {
    const type = req.resourceType();
    if (type !== 'eventsource' && type !== 'websocket') {
      rec.inflight.set(req, Date.now());
      rec.lastNetworkAt = Date.now();
    }
    let mainFrameNavigation = false;
    try {
      mainFrameNavigation = req.isNavigationRequest() && req.frame() === rec.page.mainFrame();
    } catch {
      mainFrameNavigation = false; // service worker requests have no frame
    }
    if (!mainFrameNavigation) return;
    rec.navPendingSince = Date.now();
    if (s.active === rec) {
      // a new document starts: its error count starts from zero (entries stay in the log)
      if (s.errorCount !== 0) {
        s.errorCount = 0;
        this.scheduleState(s);
      }
      this.setLoading(s, true);
    }
  }

  private onRequestFailed(s: SessionRecord, rec: PageRecord, req: Request): void {
    const errorText = req.failure()?.errorText ?? 'failed';
    try {
      if (req.isNavigationRequest() && req.frame() === rec.page.mainFrame()) rec.navPendingSince = 0;
    } catch {
      /* no frame */
    }
    if (/ERR_ABORTED/.test(errorText)) return; // cancelled by navigation / the page itself
    const url = req.url();
    let hint = '';
    if (/ERR_CONNECTION_REFUSED/.test(errorText) && isLocalBrowserUrl(url)) hint = ' — nothing is listening on that port (is the server running?)';
    this.pushConsole(s, { level: 'network', text: `${req.method()} ${url} failed: ${errorText}${hint}`, url, line: null });
  }

  private onResponse(s: SessionRecord, res: Response): void {
    const status = res.status();
    if (status < 400) return;
    const url = res.url();
    this.pushConsole(s, { level: 'network', text: `${status} ${res.request().method()} ${url}`, url, line: null });
  }

  private onFrameNavigated(s: SessionRecord, rec: PageRecord, frame: Frame): void {
    if (frame !== rec.page.mainFrame()) return;
    const url = frame.url();
    const newDocument = rec.navPendingSince !== 0 || stripHash(url) !== stripHash(rec.docUrl);
    rec.navPendingSince = 0;
    rec.docUrl = url;
    if (newDocument && url !== 'about:blank' && !url.startsWith('chrome-error://')) {
      this.pushConsole(s, { level: 'info', text: `Navigated to ${url}`, url, line: null });
    }
    void this.refreshTitle(s, rec);
    this.scheduleState(s);
  }

  private onConsoleMessage(s: SessionRecord, msg: ConsoleMessage): void {
    const type = msg.type();
    if (type === 'endGroup' || type === 'clear' || type === 'profile' || type === 'profileEnd') return;
    const text = msg.text();
    // Chromium's own "Failed to load resource" lines duplicate the network entries (and favicon misses)
    if (/^Failed to load resource: /.test(text)) return;
    const level: ConsoleEntry['level'] =
      type === 'error' || type === 'assert' ? 'error' : type === 'warning' ? 'warning' : type === 'info' ? 'info' : 'log';
    let url: string | null = null;
    let line: number | null = null;
    try {
      const loc = msg.location();
      if (loc?.url) {
        url = loc.url;
        line = typeof loc.lineNumber === 'number' ? loc.lineNumber + 1 : null;
      }
    } catch {
      /* no location */
    }
    this.pushConsole(s, { level, text: text || `(console.${type})`, url, line });
  }

  private onPageError(s: SessionRecord, err: Error): void {
    const name = err?.name || 'Error';
    const message = err?.message ?? String(err);
    const head = message.startsWith(name) ? message : `${name}: ${message}`;
    const frames = String(err?.stack ?? '')
      .split('\n')
      .map((l) => l.trim())
      .filter((l) => l.startsWith('at '))
      .slice(0, 4);
    let url: string | null = null;
    let line: number | null = null;
    const loc = /((?:https?|file):\/\/[^\s)]+?):(\d+)(?::\d+)?\)?$/.exec(frames[0] ?? '');
    if (loc) {
      url = loc[1];
      line = Number(loc[2]);
    }
    const text = [head, ...frames.map((f) => `    ${f}`)].join('\n');
    this.pushConsole(s, { level: 'pageerror', text, url, line });
  }

  private onDialog(s: SessionRecord, rec: PageRecord, dialog: Dialog): void {
    const type = dialog.type();
    const accept = type === 'beforeunload';
    if (s.pages.includes(rec)) {
      this.pushConsole(s, {
        level: 'warning',
        text: `Dialog (${type}): ${dialog.message()}${accept ? ' — accepted automatically' : ' — dismissed automatically'}`,
        url: rec.page.url(),
        line: null,
      });
    }
    (accept ? dialog.accept() : dialog.dismiss()).catch(() => {});
  }

  private onPageClosed(s: SessionRecord, rec: PageRecord): void {
    const index = s.pages.indexOf(rec);
    if (index === -1) return;
    s.pages.splice(index, 1);
    rec.inflight.clear();
    if (s.active === rec) {
      s.active = null;
      s.loading = false;
      const next = s.pages[index] ?? s.pages[index - 1];
      if (next) this.setActive(s, next);
      else this.syncScreencast(s);
    }
    this.scheduleState(s);
  }

  private pushConsole(s: SessionRecord, entry: Omit<ConsoleEntry, 'id' | 'timestamp'>): void {
    const full: ConsoleEntry = {
      id: s.nextConsoleId++,
      level: entry.level,
      text: clip(entry.text, CONSOLE_TEXT_LIMIT),
      url: entry.url,
      line: entry.line,
      timestamp: Date.now(),
    };
    s.console.push(full);
    if (s.console.length > CONSOLE_LIMIT) s.console.splice(0, s.console.length - CONSOLE_LIMIT);
    if (isErrorLevel(full.level)) {
      s.errorCount++;
      this.scheduleState(s);
    }
    for (const cb of [...this.consoleListeners]) {
      try {
        cb(s.id, { ...full });
      } catch {
        /* ignore */
      }
    }
  }

  private async refreshTitle(s: SessionRecord, rec: PageRecord): Promise<string> {
    if (rec.page.isClosed()) return rec.title;
    try {
      const title = await rec.page.title();
      if (title !== rec.title) {
        rec.title = title;
        if (s.pages.includes(rec)) this.scheduleState(s);
      }
    } catch {
      /* navigating — keep the previous title */
    }
    return rec.title;
  }

  private cdpFor(rec: PageRecord): Promise<CDPSession> {
    if (!rec.cdp) {
      const promise = rec.page.context().newCDPSession(rec.page);
      rec.cdp = promise;
      promise.catch(() => {
        if (rec.cdp === promise) rec.cdp = null;
      });
    }
    return rec.cdp;
  }

  // ───────────────────────── screencast ─────────────────────────

  /** Clients (WebSocket connections) watching a session's live view; the screencast runs while ≥ 1 watches. */
  setWatching(sessionId: string, clientId: string, watching: boolean): void {
    if (!sessionId || !clientId) return;
    let s = this.sessions.get(sessionId);
    if (!s) {
      if (!watching) return;
      s = this.session(sessionId);
    }
    const had = s.watchers.has(clientId);
    if (watching) s.watchers.add(clientId);
    else s.watchers.delete(clientId);
    this.syncScreencast(s);
    if (watching && !had && s.active) void this.sendSnapshotFrame(s);
    if (s.watchers.size === 0) {
      this.clearPendingFrame(s);
      this.forgetIfIdle(s);
    }
  }

  /** A client disconnected: stop watching every session. */
  unwatchAll(clientId: string): void {
    for (const s of [...this.sessions.values()]) {
      if (!s.watchers.delete(clientId)) continue;
      this.syncScreencast(s);
      if (s.watchers.size === 0) {
        this.clearPendingFrame(s);
        this.forgetIfIdle(s);
      }
    }
  }

  watcherCount(sessionId: string): number {
    return this.sessions.get(sessionId)?.watchers.size ?? 0;
  }

  private forgetIfIdle(s: SessionRecord): void {
    if (
      !s.context &&
      !s.contextPromise &&
      !s.pagePromise &&
      s.watchers.size === 0 &&
      s.pages.length === 0 &&
      s.console.length === 0 &&
      !s.restore &&
      !s.error &&
      this.sessions.get(s.id) === s
    ) {
      if (s.stateTimer) clearTimeout(s.stateTimer);
      s.stateTimer = null;
      this.sessions.delete(s.id);
    }
  }

  private clearPendingFrame(s: SessionRecord): void {
    if (s.frameTimer) clearTimeout(s.frameTimer);
    s.frameTimer = null;
    s.pendingFrame = null;
  }

  private syncScreencast(s: SessionRecord): void {
    s.castQueue = s.castQueue.then(() => this.applyScreencast(s)).catch(() => {});
  }

  private wantedCastRecord(s: SessionRecord): PageRecord | null {
    const rec = s.active;
    if (s.watchers.size === 0 || !rec || rec.page.isClosed() || !s.pages.includes(rec)) return null;
    return rec;
  }

  /** Detach the current screencast without waiting on CDP (its page may be gone). */
  private dropScreencast(s: SessionRecord): void {
    const cast = s.cast;
    if (!cast) return;
    s.cast = null;
    cast.cdp.off('Page.screencastFrame', cast.handler);
    if (!cast.record.page.isClosed()) cast.cdp.send('Page.stopScreencast').catch(() => {});
  }

  private async applyScreencast(s: SessionRecord): Promise<void> {
    const want = this.wantedCastRecord(s);
    if (s.cast && s.cast.record === want) return;
    this.dropScreencast(s);
    if (!want) {
      this.clearPendingFrame(s);
      return;
    }
    let cdp: CDPSession;
    try {
      cdp = await this.cdpFor(want);
    } catch {
      return;
    }
    if (this.wantedCastRecord(s) !== want || s.cast) return;
    const cast: Screencast = { record: want, cdp, handler: () => {}, frames: 0 };
    cast.handler = (ev: FramePayload) => {
      cdp.send('Page.screencastFrameAck', { sessionId: ev.sessionId }).catch(() => {});
      if (s.cast !== cast) return;
      cast.frames++;
      const vp = want.page.viewportSize() ?? s.viewport ?? this.viewportSetting();
      this.queueFrame(s, {
        data: ev.data,
        width: Math.round(ev.metadata?.deviceWidth || vp.width),
        height: Math.round(ev.metadata?.deviceHeight || vp.height),
      });
    };
    cdp.on('Page.screencastFrame', cast.handler);
    s.cast = cast;
    const vp = want.page.viewportSize() ?? s.viewport ?? this.viewportSetting();
    try {
      await cdp.send('Page.startScreencast', {
        format: 'jpeg',
        quality: 70,
        maxWidth: vp.width,
        maxHeight: vp.height,
        everyNthFrame: 1,
      });
    } catch {
      if (s.cast === cast) {
        s.cast = null;
        cdp.off('Page.screencastFrame', cast.handler);
      }
      return;
    }
    if (s.cast !== cast) {
      cdp.send('Page.stopScreencast').catch(() => {});
      return;
    }
    // Static pages may not paint again after the screencast starts: make sure the viewer gets a picture.
    const fallback = setTimeout(() => {
      if (s.cast === cast && cast.frames === 0) void this.sendSnapshotFrame(s);
    }, FIRST_FRAME_FALLBACK_MS);
    fallback.unref?.();
  }

  private queueFrame(s: SessionRecord, frame: BrowserFrame): void {
    if (s.watchers.size === 0) return;
    const now = Date.now();
    const due = s.lastFrameAt + FRAME_INTERVAL_MS;
    if (now >= due && !s.frameTimer) {
      s.lastFrameAt = now;
      this.emitFrame(s.id, frame);
      return;
    }
    s.pendingFrame = frame; // drop intermediate frames, keep the newest
    if (!s.frameTimer) {
      s.frameTimer = setTimeout(
        () => {
          s.frameTimer = null;
          const next = s.pendingFrame;
          s.pendingFrame = null;
          if (next && s.watchers.size > 0) {
            s.lastFrameAt = Date.now();
            this.emitFrame(s.id, next);
          }
        },
        Math.max(0, due - now),
      );
      s.frameTimer.unref?.();
    }
  }

  private async sendSnapshotFrame(s: SessionRecord): Promise<void> {
    const rec = s.active;
    if (!rec || s.watchers.size === 0 || rec.page.isClosed()) return;
    try {
      const buf = await rec.page.screenshot({ type: 'jpeg', quality: 70, timeout: 5000 });
      if (s.active !== rec || s.watchers.size === 0) return;
      const vp = rec.page.viewportSize() ?? s.viewport ?? this.viewportSetting();
      this.queueFrame(s, { data: buf.toString('base64'), width: vp.width, height: vp.height });
    } catch {
      /* page busy or closed — the screencast will deliver frames */
    }
  }

  // ───────────────────────── navigation & commands ─────────────────────────

  async navigate(sessionId: string, rawUrl: string, opts: NavigateOptions = {}): Promise<NavigateResult> {
    const parsed = normalizeBrowserUrl(rawUrl, opts.base ?? null);
    if ('error' in parsed) throw new BrowserError('invalid_url', parsed.error.replace(/^Error:\s*/, ''));
    const url = parsed.url;
    const s = this.session(sessionId);
    if (opts.byAgent) this.markAgentAction(sessionId);

    let rec: PageRecord;
    if (opts.newTab && s.context && s.pages.length > 0) {
      let page: Page;
      try {
        page = await s.context.newPage();
      } catch (err) {
        throw new BrowserError('action_failed', `Could not open a new tab: ${firstLine(cleanPlaywrightMessage(err))}`);
      }
      rec = this.recordFor(s, page);
      this.setActive(s, rec);
    } else {
      const page = await this.ensurePage(sessionId);
      const found = s.pages.find((r) => r.page === page);
      if (!found) throw new BrowserError('closed', 'The browser page was closed. Open the page again.');
      rec = found;
    }
    const page = rec.page;
    if (s.active === rec) this.setLoading(s, true);

    let response: Response | null;
    try {
      response = await this.goto(page, url.href);
    } catch (err) {
      const message = describeNavigationError(err, url, NAV_TIMEOUT_MS);
      if (s.pages.includes(rec)) {
        s.error = message;
        if (s.active === rec) this.setLoading(s, false);
        this.scheduleState(s);
      }
      if (!page.isClosed()) await page.waitForLoadState('load', { timeout: 2000 }).catch(() => {});
      throw new BrowserError(isTimeoutError(err) ? 'timeout' : 'navigation_failed', message);
    }
    await page.waitForLoadState('load', { timeout: LOAD_WAIT_MS }).catch(() => {});
    await this.waitForNetworkQuiet(rec, 2000, 300);
    if (s.pages.includes(rec)) {
      s.error = null;
      if (s.active === rec) this.setLoading(s, false);
    }
    const title = await this.refreshTitle(s, rec);
    if (opts.byAgent) this.markAgentAction(sessionId);
    this.scheduleState(s);
    return { url: page.url(), title, status: response ? response.status() : null };
  }

  private async goto(page: Page, href: string): Promise<Response | null> {
    for (let attempt = 0; ; attempt++) {
      try {
        return await page.goto(href, { waitUntil: 'domcontentloaded', timeout: NAV_TIMEOUT_MS });
      } catch (err) {
        const message = err instanceof Error ? err.message : '';
        const interrupted = /is interrupted by another navigation to "([^"]*)"/.exec(message);
        if (interrupted && interrupted[1].startsWith('chrome-error://') && attempt === 0) {
          // a previous failed navigation's error page committed late — try once more
          await page.waitForLoadState('load', { timeout: 3000 }).catch(() => {});
          continue;
        }
        if (interrupted && !interrupted[1].startsWith('chrome-error://')) {
          // the page redirected itself (script / meta refresh) — that is a successful open
          await page.waitForLoadState('domcontentloaded', { timeout: NAV_TIMEOUT_MS }).catch(() => {});
          return null;
        }
        throw err;
      }
    }
  }

  async command(sessionId: string, cmd: BrowserCommandName): Promise<void> {
    if (cmd === 'close') return this.closeSession(sessionId);
    if (cmd !== 'back' && cmd !== 'forward' && cmd !== 'reload') {
      throw new BrowserError('invalid_input', `Unknown browser command "${String(cmd)}". Use back, forward, reload or close.`);
    }
    const s = this.sessions.get(sessionId);
    const rec = this.requireActive(sessionId);
    if (!s) throw new BrowserError('no_page', NO_PAGE_MESSAGE);
    const page = rec.page;
    try {
      const options = { waitUntil: 'domcontentloaded' as const, timeout: NAV_TIMEOUT_MS };
      if (cmd === 'back') await page.goBack(options);
      else if (cmd === 'forward') await page.goForward(options);
      else await page.reload(options);
    } catch (err) {
      let message: string;
      try {
        message = describeNavigationError(err, new URL(page.url()), NAV_TIMEOUT_MS);
      } catch {
        message = firstLine(cleanPlaywrightMessage(err));
      }
      s.error = message;
      this.scheduleState(s);
      throw new BrowserError('navigation_failed', message);
    }
    s.error = null;
    await this.refreshTitle(s, rec);
    this.scheduleState(s);
  }

  // ───────────────────────── tabs ─────────────────────────

  listTabs(sessionId: string): BrowserTab[] {
    const s = this.sessions.get(sessionId);
    return s ? this.tabsOf(s) : [];
  }

  private tabByIndex(sessionId: string, index: number): { s: SessionRecord; rec: PageRecord } {
    const s = this.sessions.get(sessionId);
    if (!s || s.pages.length === 0) throw new BrowserError('no_page', NO_PAGE_MESSAGE);
    const rec = Number.isInteger(index) ? s.pages[index] : undefined;
    if (!rec) {
      const list = this.tabsOf(s)
        .map((t) => `${t.index}: ${t.title ? `"${clip(t.title, 60)}" ` : ''}${t.url}`)
        .join('; ');
      throw new BrowserError('not_found', `There is no tab ${String(index)}. Open tabs: ${list}.`);
    }
    return { s, rec };
  }

  async switchTab(sessionId: string, index: number): Promise<BrowserTab[]> {
    const { s, rec } = this.tabByIndex(sessionId, index);
    this.setActive(s, rec);
    await this.refreshTitle(s, rec);
    return this.tabsOf(s);
  }

  async closeTab(sessionId: string, index: number): Promise<BrowserTab[]> {
    const { s, rec } = this.tabByIndex(sessionId, index);
    await withTimeout(rec.page.close({ runBeforeUnload: false }), CLOSE_TIMEOUT_MS).catch(() => {});
    this.onPageClosed(s, rec);
    return this.tabsOf(s);
  }

  // ───────────────────────── input passthrough ─────────────────────────

  async input(sessionId: string, event: BrowserInputEvent): Promise<void> {
    const s = this.sessions.get(sessionId);
    const rec = this.requireActive(sessionId);
    if (!s) throw new BrowserError('no_page', NO_PAGE_MESSAGE);
    if (!event || typeof event !== 'object') throw new BrowserError('invalid_input', 'Invalid browser input event.');
    const num = (value: unknown, name: string): number => {
      if (typeof value !== 'number' || !Number.isFinite(value)) {
        throw new BrowserError('invalid_input', `Invalid browser input event: "${name}" must be a number.`);
      }
      return value;
    };
    const cdp = await this.cdpFor(rec).catch((err: unknown) => {
      throw new BrowserError('closed', `The page is not available: ${firstLine(cleanPlaywrightMessage(err))}`);
    });
    try {
      switch (event.type) {
        case 'mouse': {
          const bits: Record<string, number> = { left: 1, right: 2, middle: 4 };
          const button = event.button in bits ? event.button : 'left';
          const x = num(event.x, 'x');
          const y = num(event.y, 'y');
          if (event.action === 'down') s.buttons |= bits[button];
          else if (event.action === 'up') s.buttons &= ~bits[button];
          else if (event.action !== 'move') throw new BrowserError('invalid_input', 'Invalid mouse action (use down, up or move).');
          const held = s.buttons & 1 ? 'left' : s.buttons & 2 ? 'right' : s.buttons & 4 ? 'middle' : 'none';
          await cdp.send('Input.dispatchMouseEvent', {
            type: event.action === 'down' ? 'mousePressed' : event.action === 'up' ? 'mouseReleased' : 'mouseMoved',
            x,
            y,
            button: event.action === 'move' ? held : button,
            buttons: s.buttons,
            clickCount: event.action === 'move' ? 0 : Math.min(3, Math.max(1, Math.trunc(Number(event.clickCount) || 1))),
          });
          break;
        }
        case 'wheel':
          await cdp.send('Input.dispatchMouseEvent', {
            type: 'mouseWheel',
            x: num(event.x, 'x'),
            y: num(event.y, 'y'),
            deltaX: num(event.deltaX, 'deltaX'),
            deltaY: num(event.deltaY, 'deltaY'),
          });
          break;
        case 'key': {
          if (typeof event.key !== 'string' || !event.key) throw new BrowserError('invalid_input', 'Invalid key event: "key" is required.');
          const code = typeof event.code === 'string' ? event.code : '';
          const modifiers = Number.isInteger(event.modifiers) ? event.modifiers & 15 : 0;
          const details = cdpKeyDetails(event.key, code, typeof event.text === 'string' ? event.text : undefined, modifiers);
          const down = event.action !== 'up';
          if (event.action !== 'down' && event.action !== 'up') throw new BrowserError('invalid_input', 'Invalid key action (use down or up).');
          await cdp.send('Input.dispatchKeyEvent', {
            type: down ? (details.text ? 'keyDown' : 'rawKeyDown') : 'keyUp',
            key: event.key,
            code,
            modifiers,
            windowsVirtualKeyCode: details.windowsVirtualKeyCode,
            nativeVirtualKeyCode: details.windowsVirtualKeyCode,
            ...(down && details.text ? { text: details.text, unmodifiedText: details.text } : {}),
            location: details.location,
            isKeypad: details.isKeypad,
          });
          break;
        }
        case 'text':
          if (typeof event.text !== 'string') throw new BrowserError('invalid_input', 'Invalid text event: "text" must be a string.');
          if (event.text) await cdp.send('Input.insertText', { text: event.text });
          break;
        default:
          throw new BrowserError('invalid_input', `Unknown browser input event type "${String((event as { type?: unknown }).type)}".`);
      }
    } catch (err) {
      if (err instanceof BrowserError) throw err;
      if (rec.page.isClosed() || isClosedError(err) || /Session closed|Target closed/i.test(String(err))) {
        throw new BrowserError('closed', 'The page was closed.');
      }
      throw new BrowserError('action_failed', `Browser input failed: ${firstLine(cleanPlaywrightMessage(err))}`);
    }
  }

  // ───────────────────────── reading the page ─────────────────────────

  async screenshot(sessionId: string, opts: { fullPage?: boolean; selector?: string } = {}): Promise<ScreenshotResult> {
    const rec = this.requireActive(sessionId);
    const page = rec.page;
    let data: Buffer;
    const selector = typeof opts.selector === 'string' ? opts.selector.trim() : '';
    try {
      if (selector) {
        const locator = page.locator(selector);
        let count: number;
        try {
          count = await locator.count();
        } catch (err) {
          throw new BrowserError('invalid_input', `Invalid selector "${selector}": ${firstLine(cleanPlaywrightMessage(err))}`);
        }
        if (count === 0) {
          throw new BrowserError('not_found', `No element matches the selector "${selector}" on ${page.url()}. Take a snapshot to see what is on the page.`);
        }
        data = await locator.first().screenshot({ type: 'png', timeout: 10_000 });
      } else {
        data = await page.screenshot({ type: 'png', fullPage: opts.fullPage === true, timeout: 20_000 });
      }
    } catch (err) {
      if (err instanceof BrowserError) throw err;
      if (isClosedError(err)) throw new BrowserError('closed', 'The page was closed before the screenshot was taken.');
      throw new BrowserError(
        isTimeoutError(err) ? 'timeout' : 'action_failed',
        `Could not take the screenshot: ${firstLine(cleanPlaywrightMessage(err))}`,
      );
    }
    const size = pngSize(data) ?? page.viewportSize() ?? this.viewportSetting();
    return { data, width: size.width, height: size.height, url: page.url() };
  }

  /** Aria snapshot of the page (role/name tree; mode 'ai' adds [ref=eN] handles usable as `aria-ref=eN`), truncated. */
  async snapshot(sessionId: string, maxChars = 8000, opts: { mode?: 'ai' | 'default' } = {}): Promise<string> {
    const rec = this.requireActive(sessionId);
    const page = rec.page;
    const mode = opts.mode ?? 'ai';
    let text: string;
    try {
      text = await page.ariaSnapshot({ mode, timeout: 10_000 });
    } catch (err) {
      if (isClosedError(err)) throw new BrowserError('closed', 'The page was closed.');
      // the page was navigating: wait for the new document and try once more
      await page.waitForLoadState('domcontentloaded', { timeout: 5000 }).catch(() => {});
      try {
        text = await page.ariaSnapshot({ mode, timeout: 10_000 });
      } catch (err2) {
        throw new BrowserError('action_failed', `Could not read the page: ${firstLine(cleanPlaywrightMessage(err2))}`);
      }
    }
    return truncateSnapshot(text.replace(/\s+$/, ''), maxChars);
  }

  consoleEntries(sessionId: string, opts: ConsoleQuery = {}): ConsoleEntry[] {
    const s = this.sessions.get(sessionId);
    if (!s) return [];
    const level = opts.level ?? 'all';
    let list = s.console;
    if (typeof opts.sinceId === 'number') {
      const since = opts.sinceId;
      list = list.filter((e) => e.id > since);
    }
    if (opts.onlyNew) {
      const readId = s.agentReadId;
      list = list.filter((e) => e.id > readId);
      const last = s.console[s.console.length - 1];
      if (last) s.agentReadId = Math.max(s.agentReadId, last.id);
    }
    return list.filter((e) => matchesLevel(e.level, level)).map((e) => ({ ...e }));
  }

  /** Id of the newest console entry (0 when none); pass as `sinceId` to get entries created after this moment. */
  latestConsoleId(sessionId: string): number {
    const s = this.sessions.get(sessionId);
    if (!s) return 0;
    return s.nextConsoleId - 1;
  }

  /**
   * Evaluate JavaScript in the active page like the DevTools console: an expression or statements (the value of the
   * last statement is the result; top-level await works) or a function body using `return`.
   */
  async evaluate(sessionId: string, script: string, opts: { timeoutMs?: number } = {}): Promise<EvaluateResult> {
    const rec = this.requireActive(sessionId);
    const timeoutMs = opts.timeoutMs ?? EVAL_TIMEOUT_MS;
    const cdp = await this.cdpFor(rec).catch((err: unknown) => {
      throw new BrowserError('closed', `The page is not available: ${firstLine(cleanPlaywrightMessage(err))}`);
    });
    const limit = <T>(p: Promise<T>): Promise<T> =>
      withTimeout(
        p,
        timeoutMs,
        () =>
          new BrowserError(
            'timeout',
            `The script did not finish within ${Math.round(timeoutMs / 1000)} s (a promise may never resolve). It may still be running in the page.`,
          ),
      );
    type EvalReply = { result: CdpRemoteObject; exceptionDetails?: CdpExceptionDetails };
    const run = (expression: string, replMode: boolean) =>
      limit(
        cdp.send('Runtime.evaluate', {
          expression,
          replMode,
          awaitPromise: true,
          returnByValue: false,
          userGesture: true,
          allowUnsafeEvalBlockedByCSP: true,
        }) as Promise<EvalReply>,
      );
    try {
      let reply = await run(script, true);
      const exceptionText = reply.exceptionDetails ? describeException(reply.exceptionDetails) : '';
      if (reply.exceptionDetails && /Illegal return statement/.test(exceptionText)) {
        reply = await run(`(async () => {\n${script}\n})()`, false);
      }
      if (reply.exceptionDetails) return { ok: false, type: 'error', text: describeException(reply.exceptionDetails) };
      return await this.serializeRemote(cdp, reply.result, limit);
    } catch (err) {
      if (err instanceof BrowserError) throw err;
      const message = err instanceof Error ? err.message : String(err);
      if (/Inspected target navigated or closed|Execution context was destroyed|Cannot find context/i.test(message)) {
        if (rec.page.isClosed()) return { ok: true, type: 'undefined', text: 'undefined (the page was closed by the script)' };
        return { ok: true, type: 'undefined', text: `undefined (the page navigated while the script ran; now at ${rec.page.url()})` };
      }
      if (rec.page.isClosed() || isClosedError(err)) throw new BrowserError('closed', 'The page was closed.');
      throw new BrowserError('action_failed', `The script could not run: ${firstLine(cleanPlaywrightMessage(err))}`);
    }
  }

  private async serializeRemote(
    cdp: CDPSession,
    obj: CdpRemoteObject,
    limit: <T>(p: Promise<T>) => Promise<T>,
  ): Promise<EvaluateResult> {
    if (obj.objectId) {
      try {
        const out = (await limit(
          cdp.send('Runtime.callFunctionOn', {
            objectId: obj.objectId,
            functionDeclaration: SERIALIZE_FUNCTION,
            returnByValue: true,
            awaitPromise: true,
          }),
        )) as { result: CdpRemoteObject; exceptionDetails?: CdpExceptionDetails };
        if (out.exceptionDetails) return { ok: false, type: 'error', text: describeException(out.exceptionDetails) };
        const value = out.result.value as { type?: unknown; text?: unknown } | undefined;
        return {
          ok: true,
          type: typeof value?.type === 'string' ? value.type : obj.subtype ?? obj.type,
          text: typeof value?.text === 'string' ? value.text : obj.description ?? '',
        };
      } finally {
        cdp.send('Runtime.releaseObject', { objectId: obj.objectId }).catch(() => {});
      }
    }
    if (obj.type === 'undefined') return { ok: true, type: 'undefined', text: 'undefined' };
    if (obj.subtype === 'null') return { ok: true, type: 'null', text: 'null' };
    if (obj.type === 'string') return { ok: true, type: 'string', text: String(obj.value ?? '') };
    if (obj.unserializableValue !== undefined) return { ok: true, type: obj.type, text: obj.unserializableValue };
    if (obj.value !== undefined) return { ok: true, type: obj.type, text: typeof obj.value === 'object' ? JSON.stringify(obj.value) : String(obj.value) };
    return { ok: true, type: obj.type, text: obj.description ?? '' };
  }

  /**
   * Wait for the active page to settle after an action: a started navigation commits and loads, then the network is
   * quiet for `quietMs` (in-flight fetches finish), bounded by `maxMs`.
   */
  async waitForSettled(sessionId: string, opts: { maxMs?: number; quietMs?: number } = {}): Promise<void> {
    const s = this.sessions.get(sessionId);
    const rec = s?.active;
    if (!s || !rec || rec.page.isClosed()) return;
    const maxMs = Math.max(0, opts.maxMs ?? 3000);
    const quietMs = Math.max(0, opts.quietMs ?? 300);
    const deadline = Date.now() + maxMs;
    await sleep(Math.min(100, maxMs)); // let click handlers start their requests / navigations
    while (!rec.page.isClosed()) {
      const remaining = deadline - Date.now();
      if (remaining <= 0) break;
      const navPending = rec.navPendingSince !== 0 && Date.now() - rec.navPendingSince < NAV_PENDING_STALE_MS;
      if (navPending) {
        await sleep(50);
        continue;
      }
      if (s.loading && s.active === rec) {
        await rec.page.waitForLoadState('load', { timeout: remaining }).catch(() => {});
      }
      await this.waitForNetworkQuiet(rec, deadline - Date.now(), quietMs);
      const stillBusy = (rec.navPendingSince !== 0 && Date.now() - rec.navPendingSince < NAV_PENDING_STALE_MS) || (s.loading && s.active === rec);
      if (!stillBusy) break;
    }
    const current = s.active;
    if (current) await this.refreshTitle(s, current);
  }

  private async waitForNetworkQuiet(rec: PageRecord, maxMs: number, quietMs: number): Promise<void> {
    const start = Date.now();
    while (!rec.page.isClosed()) {
      const now = Date.now();
      for (const [req, startedAt] of rec.inflight) if (now - startedAt > STALE_REQUEST_MS) rec.inflight.delete(req);
      if (rec.inflight.size === 0 && now - rec.lastNetworkAt >= quietMs) return;
      if (now - start >= maxMs) return;
      await sleep(Math.min(50, Math.max(1, maxMs - (now - start))));
    }
  }

  // ───────────────────────── closing ─────────────────────────

  /** Closes the session's browser context (all its tabs). Watchers stay subscribed for a later page. */
  async closeSession(sessionId: string): Promise<void> {
    const s = this.sessions.get(sessionId);
    if (!s) return;
    s.generation++;
    s.restore = null;
    const context = s.context;
    this.dropScreencast(s);
    this.clearPendingFrame(s);
    s.context = null;
    s.contextBrowser = null;
    s.contextPromise = null;
    s.pagePromise = null;
    for (const rec of s.pages) rec.inflight.clear();
    s.pages = [];
    s.active = null;
    s.viewport = null;
    s.loading = false;
    s.buttons = 0;
    s.console = [];
    s.errorCount = 0;
    s.agentReadId = s.nextConsoleId - 1;
    s.error = null;
    s.lastAgentActionAt = null;
    if (s.stateTimer) clearTimeout(s.stateTimer);
    s.stateTimer = null;
    if (s.watchers.size === 0) this.sessions.delete(sessionId);
    this.emitState(sessionId);
    if (context) await withTimeout(context.close(), CLOSE_TIMEOUT_MS).catch(() => {});
    this.scheduleIdleClose();
  }

  /** Closes every session's context and the browser process (server shutdown / tests). */
  async closeAll(): Promise<void> {
    this.epoch++;
    if (this.relaunchTimer) clearTimeout(this.relaunchTimer);
    this.relaunchTimer = null;
    this.cancelIdleClose();
    await Promise.allSettled([...this.sessions.keys()].map((id) => this.closeSession(id)));
    const launching = this.launching;
    if (launching) await launching.catch(() => {});
    const browser = this.browser;
    this.browser = null;
    this.browserKey = null;
    if (browser) {
      this.expectedDisconnects.add(browser);
      await withTimeout(browser.close(), CLOSE_TIMEOUT_MS).catch(() => {});
    }
    this.relaunchTimes = [];
  }
}

export function truncateSnapshot(text: string, maxChars: number): string {
  const max = Math.max(200, Math.floor(maxChars));
  if (text.length <= max) return text;
  let cut = text.lastIndexOf('\n', max);
  if (cut < max * 0.5) cut = max;
  return `${text.slice(0, cut)}\n[… snapshot truncated: ${text.length - cut} more characters. Use a CSS selector, the wait action or eval to look at a specific part …]`;
}

/** Process-wide agent browser. */
export const browserManager = new BrowserManager();
