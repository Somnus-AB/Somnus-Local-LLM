import type { Locator, Page } from 'playwright-core';
import type { BrowserState, BrowserTab, ConsoleEntry, ToolDisplay } from '../../shared/protocol';
import { browserManager, NO_PAGE_MESSAGE, truncateSnapshot, type BrowserManager } from '../browser/manager';
import { normalizePlaywrightKey } from '../browser/keys';
import {
  BrowserError,
  cleanPlaywrightMessage,
  isClosedError,
  isLocalBrowserUrl,
  isTimeoutError,
  normalizeBrowserUrl,
  playwrightCallLog,
  shortUrl,
  stripHash,
} from '../browser/urls';
import type { PermissionTarget, ToolContext, ToolDefinition, ToolResult } from './types';
import { abortError, argBool, argInt, argString, errorMessage, formatSeconds, oneLine, truncateMiddle } from './shell';

/** Tool `browser` (SPEC-PHASE2 §P4): the agent's own Chromium browser, one tool with an `action`. */

type Args = Record<string, unknown>;

export type BrowserAction = 'open' | 'snapshot' | 'click' | 'type' | 'press' | 'screenshot' | 'console' | 'eval' | 'wait' | 'tabs' | 'close';
/** Accepted but not advertised: models often ask for these. */
type HistoryAction = 'back' | 'forward' | 'reload';
type AnyAction = BrowserAction | HistoryAction;

export const BROWSER_ACTIONS: readonly BrowserAction[] = ['open', 'snapshot', 'click', 'type', 'press', 'screenshot', 'console', 'eval', 'wait', 'tabs', 'close'];

const ACTION_ALIASES: Record<string, AnyAction> = {
  open: 'open',
  navigate: 'open',
  goto: 'open',
  go_to: 'open',
  visit: 'open',
  load: 'open',
  open_url: 'open',
  snapshot: 'snapshot',
  read: 'snapshot',
  inspect: 'snapshot',
  dom: 'snapshot',
  page: 'snapshot',
  content: 'snapshot',
  click: 'click',
  tap: 'click',
  type: 'type',
  fill: 'type',
  input: 'type',
  enter_text: 'type',
  press: 'press',
  key: 'press',
  keypress: 'press',
  press_key: 'press',
  screenshot: 'screenshot',
  capture: 'screenshot',
  take_screenshot: 'screenshot',
  console: 'console',
  logs: 'console',
  log: 'console',
  errors: 'console',
  eval: 'eval',
  evaluate: 'eval',
  js: 'eval',
  javascript: 'eval',
  script: 'eval',
  run_script: 'eval',
  wait: 'wait',
  wait_for: 'wait',
  tabs: 'tabs',
  tab: 'tabs',
  close: 'close',
  quit: 'close',
  exit: 'close',
  back: 'back',
  go_back: 'back',
  forward: 'forward',
  go_forward: 'forward',
  reload: 'reload',
  refresh: 'reload',
};

export const OPEN_SNAPSHOT_CHARS = 4000;
export const SNAPSHOT_CHARS = 8000;
export const EVAL_RESULT_CHARS = 4000;
const EXCERPT_CHARS = 2000;
const SHORT_EXCERPT_CHARS = 1500;
const CLICK_TIMEOUT_MS = 10_000;
const LOCATE_TIMEOUT_MS = 5000;
const HIDDEN_GRACE_MS = 1500;
const SETTLE_MS = 3000;
export const WAIT_DEFAULT_MS = 10_000;
export const WAIT_MAX_MS = 120_000;
const EVAL_DEFAULT_MS = 30_000;
const CONSOLE_MAX_ENTRIES = 100;
const CONSOLE_ENTRY_CHARS = 1500;
const FIRST_ERRORS = 5;
const MAX_CANDIDATES = 10;

export const PLAN_MODE_BROWSER_REASON =
  'Plan mode is on: you may look at pages (open, snapshot, screenshot, console, wait, tabs) but not click, type, press keys or run scripts. Finish investigating and present your plan; the user will switch modes to execute it.';
export const BROWSER_EVAL_RULE = 'browser-eval';
export const BROWSER_EVAL_LABEL = 'Always allow running JavaScript in web pages in this session';

/** The parts of browser/manager.ts the tool uses (injectable for tests). */
export type BrowserToolManager = Pick<
  BrowserManager,
  | 'getState'
  | 'activePage'
  | 'markAgentAction'
  | 'noteSettings'
  | 'navigate'
  | 'command'
  | 'listTabs'
  | 'switchTab'
  | 'closeTab'
  | 'screenshot'
  | 'snapshot'
  | 'consoleEntries'
  | 'latestConsoleId'
  | 'evaluate'
  | 'waitForSettled'
  | 'closeSession'
>;

export function normalizeBrowserAction(raw: unknown): AnyAction | null {
  const s = (argString(raw) ?? '').trim().toLowerCase().replace(/[\s-]+/g, '_');
  return ACTION_ALIASES[s] ?? null;
}

// ───────────────────────────── small helpers ─────────────────────────────

function firstLine(text: string): string {
  return (text.split('\n')[0] ?? '').trim();
}

function clip(text: string, max: number): string {
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, Math.max(0, ms)));
}

function isAbort(err: unknown): boolean {
  return !!err && typeof err === 'object' && (err as { name?: unknown }).name === 'AbortError';
}

/** Rejects with an AbortError as soon as the run is stopped (the underlying browser action is left to time out). */
async function untilAborted<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
  if (signal.aborted) {
    promise.catch(() => {});
    throw abortError();
  }
  let onAbort: (() => void) | null = null;
  const aborted = new Promise<never>((_, reject) => {
    onAbort = () => reject(abortError());
    signal.addEventListener('abort', onAbort, { once: true });
  });
  try {
    return await Promise.race([promise, aborted]);
  } finally {
    if (onAbort) signal.removeEventListener('abort', onAbort);
    promise.catch(() => {});
  }
}

/** Human-readable message for a failed browser action (no "Error:" prefix). */
export function describeBrowserError(err: unknown): string {
  if (err instanceof BrowserError) return err.message;
  if (isClosedError(err)) return 'The page or browser was closed during the action. Open the page again.';
  const message = firstLine(cleanPlaywrightMessage(err));
  return message || errorMessage(err);
}

function num(value: unknown): number | null {
  const n = typeof value === 'number' ? value : typeof value === 'string' && value.trim() !== '' ? Number(value.trim()) : Number.NaN;
  return Number.isFinite(n) ? n : null;
}

function pageLine(state: BrowserState): string {
  if (!state.url) return 'Page: (none)';
  return `Page: ${state.url}${state.title ? ` — "${state.title}"` : ''}`;
}

/** `[level] text (url:line)` — network entries already contain their URL. */
export function formatConsoleEntry(entry: ConsoleEntry): string {
  const text = clip(entry.text, CONSOLE_ENTRY_CHARS);
  if (!entry.url || entry.level === 'network' || text.includes(entry.url)) return `[${entry.level}] ${text}`;
  return `[${entry.level}] ${text} (${entry.url}${entry.line ? `:${entry.line}` : ''})`;
}

function errorLines(entries: ConsoleEntry[], label: string, max = FIRST_ERRORS): string[] {
  if (!entries.length) return [];
  const lines = [`${label}: ${entries.length}`];
  for (const e of entries.slice(0, max)) lines.push(`  ${formatConsoleEntry(e).replace(/\n/g, '\n    ')}`);
  if (entries.length > max) lines.push(`  … and ${entries.length - max} more — read them all with {"action": "console"}.`);
  return lines;
}

function tabsText(tabs: BrowserTab[]): string {
  if (!tabs.length) return '(no tabs open)';
  return tabs.map((t) => `${t.index}: ${t.active ? '[active] ' : ''}${t.title ? `"${clip(t.title, 80)}" ` : ''}${t.url}`).join('\n');
}

function normalizeRef(raw: unknown): string | null {
  const s = (argString(raw) ?? '')
    .trim()
    .replace(/^\[|\]$/g, '')
    .replace(/^(?:aria-)?ref\s*=\s*/i, '')
    .trim();
  return /^[a-z0-9]+$/i.test(s) ? s : null;
}

function hasTargetArgs(a: Args): boolean {
  return ['ref', 'selector', 'role', 'name', 'label', 'placeholder'].some((k) => {
    const v = argString(a[k]);
    return v !== undefined && v.trim() !== '';
  });
}

// ───────────────────────────── element targets ─────────────────────────────

interface TargetSpec {
  kind: 'ref' | 'selector' | 'role' | 'text' | 'label' | 'placeholder';
  /** e.g. `button "Add"`, `text "Save"`, `selector "#name"`, `ref e5` */
  label: string;
  /** what the user asked for, used to rank candidates when nothing matches */
  query: string;
  /** locators in priority order */
  candidates(page: Page): Locator[];
}

type Role = Parameters<Page['getByRole']>[0];

const CLICKABLE_ROLES: Role[] = ['button', 'link', 'menuitem', 'tab', 'checkbox', 'radio', 'option', 'switch', 'treeitem'];

/**
 * Element target from the arguments. `purpose` decides how `text` is used: for click/wait it's the element's text,
 * for type it's the value to type (so it's never a target).
 */
function targetFromArgs(a: Args, purpose: 'click' | 'type' | 'press' | 'wait'): TargetSpec | null {
  const ref = normalizeRef(a.ref);
  if (ref) {
    return { kind: 'ref', label: `ref ${ref}`, query: ref, candidates: (page) => [page.locator(`aria-ref=${ref}`)] };
  }
  const selector = (argString(a.selector) ?? '').trim();
  if (selector) {
    return { kind: 'selector', label: `selector ${JSON.stringify(selector)}`, query: selector, candidates: (page) => [page.locator(selector)] };
  }
  const role = (argString(a.role) ?? '').trim().toLowerCase();
  const text = purpose === 'type' ? '' : (argString(a.text) ?? '').trim();
  const name = (argString(a.name) ?? '').trim() || (role ? text : '');
  const exact = argBool(a.exact, false);
  if (role) {
    return {
      kind: 'role',
      label: name ? `${role} ${JSON.stringify(name)}` : `${role}`,
      query: name || role,
      candidates: (page) =>
        name
          ? exact
            ? [page.getByRole(role as Role, { name, exact: true })]
            : [page.getByRole(role as Role, { name, exact: true }), page.getByRole(role as Role, { name })]
          : [page.getByRole(role as Role)],
    };
  }
  const label = (argString(a.label) ?? '').trim();
  if (label) {
    return {
      kind: 'label',
      label: `field ${JSON.stringify(label)}`,
      query: label,
      candidates: (page) => [
        page.getByLabel(label, { exact: true }),
        ...(exact
          ? []
          : [page.getByLabel(label), page.getByPlaceholder(label), page.getByRole('textbox', { name: label }), page.getByRole('combobox', { name: label })]),
      ],
    };
  }
  const placeholder = (argString(a.placeholder) ?? '').trim();
  if (placeholder) {
    return {
      kind: 'placeholder',
      label: `field with placeholder ${JSON.stringify(placeholder)}`,
      query: placeholder,
      candidates: (page) => [page.getByPlaceholder(placeholder, { exact: true }), ...(exact ? [] : [page.getByPlaceholder(placeholder)])],
    };
  }
  const byText = text || (argString(a.name) ?? '').trim();
  if (byText) {
    return {
      kind: 'text',
      label: `${JSON.stringify(byText)}`,
      query: byText,
      candidates: (page) => {
        const list: Locator[] = [];
        if (purpose === 'click') for (const r of CLICKABLE_ROLES) list.push(page.getByRole(r, { name: byText, exact: true }));
        list.push(page.getByText(byText, { exact: true }));
        if (!exact) {
          if (purpose === 'click') {
            list.push(page.getByRole('button', { name: byText }), page.getByRole('link', { name: byText }), page.getByLabel(byText));
          }
          list.push(page.getByText(byText));
        }
        return list;
      },
    };
  }
  return null;
}

interface Resolved {
  locator: Locator;
  count: number;
  visible: boolean;
}

/** First candidate with a visible match (waiting up to `timeoutMs` for it to appear); hidden matches as a fallback. */
async function resolveTarget(page: Page, spec: TargetSpec, timeoutMs: number, signal: AbortSignal): Promise<Resolved | null> {
  const started = Date.now();
  let hidden: Resolved | null = null;
  for (;;) {
    for (const loc of spec.candidates(page)) {
      let total: number;
      try {
        total = await loc.count();
      } catch (err) {
        if (page.isClosed() || isClosedError(err)) throw new BrowserError('closed', 'The page was closed.');
        if (spec.kind === 'selector') {
          throw new BrowserError('invalid_input', `Invalid selector ${JSON.stringify(spec.query)}: ${firstLine(cleanPlaywrightMessage(err))}`);
        }
        if (spec.kind === 'ref') {
          throw new BrowserError(
            'not_found',
            `ref ${spec.query} is not on the page (refs belong to the latest snapshot and change when the page changes). Take a new snapshot and use a ref from it.`,
          );
        }
        continue; // e.g. the page is navigating — try the next candidate / next round
      }
      if (total === 0) continue;
      const visibleLoc = loc.filter({ visible: true });
      const visible = await visibleLoc.count().catch(() => 0);
      if (visible > 0) return { locator: visibleLoc.first(), count: visible, visible: true };
      if (!hidden) hidden = { locator: loc.first(), count: total, visible: false };
    }
    const elapsed = Date.now() - started;
    if (hidden && elapsed >= HIDDEN_GRACE_MS) return hidden;
    if (elapsed >= timeoutMs) return hidden;
    if (signal.aborted) throw abortError();
    await sleep(200);
  }
}

function bigrams(s: string): string[] {
  const t = s.toLowerCase().replace(/\s+/g, ' ').trim();
  if (t.length < 2) return t ? [t] : [];
  const out: string[] = [];
  for (let i = 0; i < t.length - 1; i++) out.push(t.slice(i, i + 2));
  return out;
}

/** Dice coefficient of character bigrams (0..1); substring matches score at least 0.6. */
export function textSimilarity(a: string, b: string): number {
  const x = a.toLowerCase().trim();
  const y = b.toLowerCase().trim();
  if (!x || !y) return 0;
  if (x === y) return 1;
  const A = bigrams(x);
  const B = bigrams(y);
  const counts = new Map<string, number>();
  for (const g of B) counts.set(g, (counts.get(g) ?? 0) + 1);
  let hits = 0;
  for (const g of A) {
    const c = counts.get(g) ?? 0;
    if (c > 0) {
      hits++;
      counts.set(g, c - 1);
    }
  }
  const dice = (2 * hits) / (A.length + B.length);
  return x.includes(y) || y.includes(x) ? Math.max(dice, 0.6) : dice;
}

const INTERACTIVE_LINE =
  /^- (?:button|link|textbox|searchbox|checkbox|radio|combobox|listbox|option|menuitem|menuitemcheckbox|menuitemradio|tab|switch|slider|spinbutton|treeitem)\b/;

/** Snapshot lines most similar to `query` (interactive elements first when nothing is similar). */
export function closestSnapshotLines(snapshot: string, query: string, max = MAX_CANDIDATES): string[] {
  const lines = snapshot
    .split('\n')
    .map((l) => l.trim())
    .filter((l) => l.startsWith('- ') && !/^- \/(?:url|placeholder|value):/.test(l));
  const scored = lines.map((line, index) => {
    const names = [...line.matchAll(/"((?:[^"\\]|\\.)*)"/g)].map((m) => m[1]);
    const trailing = /:\s*(.+)$/.exec(line.replace(/"(?:[^"\\]|\\.)*"/g, '""'))?.[1] ?? '';
    const texts = [...names, trailing].filter((t) => t && t !== '""');
    const score = texts.reduce((best, t) => Math.max(best, textSimilarity(query, t)), 0);
    return { line: line.replace(/:$/, ''), index, score, interactive: INTERACTIVE_LINE.test(line) };
  });
  const similar = scored.filter((s) => s.score >= 0.35).sort((p, q) => q.score - p.score || Number(q.interactive) - Number(p.interactive) || p.index - q.index);
  const picked = similar.slice(0, max);
  if (picked.length < max) {
    for (const s of scored) {
      if (picked.length >= max) break;
      if (s.interactive && !picked.includes(s)) picked.push(s);
    }
  }
  const seen = new Set<string>();
  return picked.map((s) => s.line).filter((l) => (seen.has(l) ? false : (seen.add(l), true)));
}

// ───────────────────────────── the tool ─────────────────────────────

const DESCRIPTION =
  'Your own web browser (a real Chromium; the user watches it live). Use it to check web apps you build: start the dev server with start_process, ' +
  '"open" the URL (or an HTML file path), read "console" errors, take a "screenshot" to see the page, and "click" / "type" / "press" to test flows. ' +
  '"snapshot" lists the page\'s elements with refs like [ref=e5]; target them with "ref". ' +
  'Actions: open (url, new_tab), snapshot, click (ref | text | role+name | selector | x+y), type (text + ref | label | placeholder | selector, submit), ' +
  'press (key), screenshot (full_page, selector), console (level, only_new), eval (script), wait (text | selector, timeout_ms), tabs (tab_action, index), close. ' +
  'Example: {"action": "open", "url": "http://localhost:5173"}, then {"action": "click", "text": "Add"}.';

function targetDescription(a: Args, purpose: 'click' | 'type' | 'press' | 'wait'): string | null {
  const spec = targetFromArgs(a, purpose);
  if (spec) return spec.label;
  const x = num(a.x);
  const y = num(a.y);
  if (purpose === 'click' && x !== null && y !== null) return `(${Math.round(x)}, ${Math.round(y)})`;
  return null;
}

export function createBrowserTool(manager: BrowserToolManager = browserManager): ToolDefinition<Args> {
  const mgr = manager;

  function display(sessionId: string, action: string, summary: string, override: Partial<{ url: string | null; title: string | null }> = {}): ToolDisplay {
    const state = mgr.getState(sessionId);
    return {
      kind: 'browser',
      action,
      url: override.url !== undefined ? override.url : state.url,
      title: override.title !== undefined ? override.title : state.title,
      screenshot: null,
      consoleErrors: state.consoleErrorCount,
      summary,
    };
  }

  function finalize(ctx: ToolContext, content: string, extra: Omit<ToolResult, 'content'> = {}): ToolResult {
    return { content: truncateMiddle(content, ctx.maxOutputChars || 40_000, 0.6), ...extra };
  }

  function requirePage(sessionId: string): Page {
    const page = mgr.activePage(sessionId);
    if (!page) throw new BrowserError('no_page', NO_PAGE_MESSAGE);
    return page;
  }

  async function excerpt(sessionId: string, maxChars: number): Promise<string> {
    try {
      return await mgr.snapshot(sessionId, maxChars);
    } catch (err) {
      return `(could not read the page: ${describeBrowserError(err)})`;
    }
  }

  async function notFound(sessionId: string, spec: TargetSpec, what: string): Promise<string> {
    const url = mgr.getState(sessionId).url ?? 'the page';
    let candidates: string[] = [];
    try {
      const snap = await mgr.snapshot(sessionId, 200_000);
      candidates = closestSnapshotLines(snap, spec.query);
    } catch {
      candidates = [];
    }
    const lines = [`Error: no ${what} matching ${spec.label} was found on ${url}.`];
    if (candidates.length) {
      lines.push('Closest elements on the page:', ...candidates.map((c) => `  ${c}`));
      const ref = candidates.map((c) => /\[ref=([a-z0-9]+)\]/i.exec(c)?.[1]).find(Boolean);
      lines.push(
        ref
          ? `Target one of them by ref, e.g. {"ref": "${ref}"}, or by its exact text; take a snapshot to see the whole page.`
          : 'Use the exact text of one of them, or take a snapshot to see the whole page.',
      );
    } else {
      lines.push('The page has no matching or interactive elements. Take a snapshot or a screenshot to see what is on it (it may still be loading — try the wait action).');
    }
    return lines.join('\n');
  }

  /** Common tail of interaction results: where the page is now, what changed, new errors, a snapshot excerpt. */
  async function afterAction(
    sessionId: string,
    before: { url: string; tabs: number; sinceId: number },
    excerptChars = EXCERPT_CHARS,
  ): Promise<string[]> {
    await mgr.waitForSettled(sessionId, { maxMs: SETTLE_MS });
    const state = mgr.getState(sessionId);
    const lines: string[] = [];
    if (state.tabs.length > before.tabs) lines.push(`A new tab opened (${state.tabs.length} tabs); it is now the active tab.`);
    else if (state.tabs.length < before.tabs) lines.push(`A tab closed (${state.tabs.length} left).`);
    if (!state.open) {
      lines.push('The page closed.');
      return lines;
    }
    if (state.url && stripHash(state.url) !== stripHash(before.url)) lines.push(`Navigated to ${state.url}${state.title ? ` — "${state.title}"` : ''}`);
    else lines.push(pageLine(state));
    const errors = mgr.consoleEntries(sessionId, { sinceId: before.sinceId, level: 'error' });
    lines.push(...(errors.length ? errorLines(errors, 'New console errors') : ['No new console errors.']));
    lines.push('', 'Page snapshot (excerpt):', await excerpt(sessionId, excerptChars));
    return lines;
  }

  function snapshotBefore(sessionId: string, page: Page): { url: string; tabs: number; sinceId: number } {
    return { url: page.url(), tabs: mgr.listTabs(sessionId).length, sinceId: mgr.latestConsoleId(sessionId) };
  }

  /** `verb` completes "could not …", e.g. "click", "type into", "press a key in". */
  function actionError(err: unknown, verb: string, spec: TargetSpec | null): string {
    const message = describeBrowserError(err);
    const log = playwrightCallLog(err, 3).filter((l) => !/^waiting for/i.test(l) || /visible|enabled|stable|intercepts/i.test(l));
    const why = log.length ? `\nDetails: ${log.join('; ')}` : '';
    const hint =
      isTimeoutError(err) && spec
        ? `\nThe element ${spec.label} exists but is not usable right now (hidden, disabled, covered by another element or still animating). Take a screenshot to check, or wait for it first.`
        : '';
    return `Error: could not ${verb} ${spec?.label ?? 'the page'}: ${message}${why}${hint}`;
  }

  // ── actions ──

  async function openAction(a: Args, ctx: ToolContext): Promise<ToolResult> {
    const raw = argString(a.url) ?? '';
    const parsed = normalizeBrowserUrl(raw, ctx.workspace);
    if ('error' in parsed) return { content: parsed.error, isError: true, display: display(ctx.sessionId, 'open', 'Invalid URL') };
    const newTab = argBool(a.new_tab, false);
    const sinceId = mgr.latestConsoleId(ctx.sessionId);
    let result: { url: string; title: string; status: number | null };
    try {
      result = await untilAborted(mgr.navigate(ctx.sessionId, raw, { newTab, byAgent: true, base: ctx.workspace }), ctx.signal);
    } catch (err) {
      if (isAbort(err)) throw err;
      return {
        content: `Error: ${describeBrowserError(err)}`,
        isError: true,
        display: display(ctx.sessionId, 'open', `Could not open ${shortUrl(parsed.url.href)}`, { url: parsed.url.href }),
      };
    }
    const state = mgr.getState(ctx.sessionId);
    const isHttp = /^https?:/i.test(result.url);
    const status = isHttp ? result.status : null;
    const lines: string[] = [];
    lines.push(`Opened ${result.url}${status !== null ? ` — HTTP ${status}` : ''}${result.title ? ` — "${result.title}"` : ' (no title)'}`);
    const requested = parsed.url.href;
    if (stripHash(result.url) !== stripHash(requested) && !result.url.startsWith(requested)) lines.push(`(requested ${requested}; the page redirected)`);
    if (status !== null && status >= 400) {
      lines.push(`Warning: the server answered HTTP ${status}${status === 404 ? ' (not found — check the path)' : status >= 500 ? ' (server error — check its output with read_process_output)' : ''}.`);
    }
    if (newTab) lines.push(`Opened in a new tab (${state.tabs.length} tab${state.tabs.length === 1 ? '' : 's'} open).`);
    const errors = mgr.consoleEntries(ctx.sessionId, { sinceId, level: 'error' });
    lines.push(...(errors.length ? errorLines(errors, 'Console errors so far') : ['No console errors so far.']));
    lines.push('', 'Page snapshot:', await excerpt(ctx.sessionId, OPEN_SNAPSHOT_CHARS));
    return finalize(ctx, lines.join('\n'), {
      isError: false,
      display: display(ctx.sessionId, 'open', `Opened ${shortUrl(result.url)}${status !== null ? ` · HTTP ${status}` : ''}`),
    });
  }

  async function snapshotAction(a: Args, ctx: ToolContext): Promise<ToolResult> {
    const page = requirePage(ctx.sessionId);
    mgr.markAgentAction(ctx.sessionId);
    const selector = (argString(a.selector) ?? '').trim();
    let text: string;
    if (selector) {
      const loc = page.locator(selector);
      let count: number;
      try {
        count = await loc.count();
      } catch (err) {
        return { content: `Error: invalid selector ${JSON.stringify(selector)}: ${describeBrowserError(err)}`, isError: true };
      }
      if (count === 0) {
        return {
          content: `Error: no element matches the selector ${JSON.stringify(selector)} on ${page.url()}. Take a snapshot without a selector to see the page.`,
          isError: true,
          display: display(ctx.sessionId, 'snapshot', 'Selector not found'),
        };
      }
      const raw = await untilAborted(loc.first().ariaSnapshot({ mode: 'ai', timeout: 10_000 }), ctx.signal);
      text = truncateSnapshot(raw.replace(/\s+$/, ''), SNAPSHOT_CHARS);
    } else {
      text = await untilAborted(mgr.snapshot(ctx.sessionId, SNAPSHOT_CHARS), ctx.signal);
    }
    const state = mgr.getState(ctx.sessionId);
    const lines = [pageLine(state)];
    if (state.tabs.length > 1) lines.push(`Tabs open: ${state.tabs.length} (see {"action": "tabs"}).`);
    if (state.consoleErrorCount > 0) {
      lines.push(`This page has ${state.consoleErrorCount} console error${state.consoleErrorCount === 1 ? '' : 's'} — read them with {"action": "console"}.`);
    }
    lines.push('', selector ? `Snapshot of ${JSON.stringify(selector)}:` : 'Page snapshot:', text.trim() ? text : '(the page is empty)');
    return finalize(ctx, lines.join('\n'), { display: display(ctx.sessionId, 'snapshot', selector ? `Read ${selector}` : 'Read the page') });
  }

  async function clickAction(a: Args, ctx: ToolContext): Promise<ToolResult> {
    const page = requirePage(ctx.sessionId);
    const before = snapshotBefore(ctx.sessionId, page);
    mgr.markAgentAction(ctx.sessionId);
    const buttonRaw = (argString(a.button) ?? '').trim().toLowerCase();
    const button = buttonRaw === 'right' || buttonRaw === 'middle' ? buttonRaw : 'left';
    const clickCount = argBool(a.double, false) ? 2 : 1;
    const x = num(a.x);
    const y = num(a.y);
    const spec = targetFromArgs(a, 'click');
    let headline: string;
    if (!spec && x !== null && y !== null) {
      try {
        await untilAborted(page.mouse.click(x, y, { button, clickCount }), ctx.signal);
      } catch (err) {
        if (isAbort(err)) throw err;
        return { content: `Error: could not click at (${x}, ${y}): ${describeBrowserError(err)}`, isError: true, display: display(ctx.sessionId, 'click', 'Click failed') };
      }
      headline = `Clicked at (${Math.round(x)}, ${Math.round(y)})${clickCount === 2 ? ' (double click)' : ''}.`;
    } else {
      if (!spec) {
        return {
          content:
            'Error: click needs a target: "ref" (from a snapshot), "text", "role" + "name", "selector", or "x" + "y". Example: {"action": "click", "text": "Add"} or {"action": "click", "ref": "e5"}.',
          isError: true,
        };
      }
      const resolved = await resolveTarget(page, spec, LOCATE_TIMEOUT_MS, ctx.signal);
      if (!resolved) {
        return { content: await notFound(ctx.sessionId, spec, 'element'), isError: true, display: display(ctx.sessionId, 'click', `Not found: ${clip(spec.query, 60)}`) };
      }
      try {
        await untilAborted(resolved.locator.click({ button, clickCount, timeout: CLICK_TIMEOUT_MS }), ctx.signal);
      } catch (err) {
        if (isAbort(err)) throw err;
        return { content: actionError(err, 'click', spec), isError: true, display: display(ctx.sessionId, 'click', `Could not click ${clip(spec.query, 60)}`) };
      }
      headline = `Clicked ${spec.label}${clickCount === 2 ? ' (double click)' : ''}.`;
      if (resolved.count > 1) headline += ` ${resolved.count} elements matched; clicked the first visible one (use a ref or selector to pick another).`;
    }
    const tail = await afterAction(ctx.sessionId, before);
    const label = spec ? spec.query : `${Math.round(x ?? 0)}, ${Math.round(y ?? 0)}`;
    return finalize(ctx, [headline, ...tail].join('\n'), { display: display(ctx.sessionId, 'click', `Clicked "${clip(label, 60)}"`) });
  }

  async function typeAction(a: Args, ctx: ToolContext): Promise<ToolResult> {
    const value = argString(a.text) ?? argString(a.value);
    if (value === undefined) {
      return {
        content: 'Error: type needs "text" (what to type) and a target field, e.g. {"action": "type", "label": "Email", "text": "ada@example.com", "submit": true}.',
        isError: true,
      };
    }
    const page = requirePage(ctx.sessionId);
    const before = snapshotBefore(ctx.sessionId, page);
    mgr.markAgentAction(ctx.sessionId);
    const submit = argBool(a.submit, false);
    const spec = targetFromArgs(a, 'type');
    const shown = JSON.stringify(clip(value, 200));
    let headline: string;
    if (!spec) {
      let focused = false;
      try {
        focused = await page.evaluate(() => {
          const el = document.activeElement;
          return !!el && el !== document.body && el !== document.documentElement;
        });
      } catch {
        focused = false;
      }
      if (!focused) {
        return {
          content:
            'Error: type needs a target field: "label", "placeholder", "ref" (from a snapshot), "selector" or "role" + "name". Example: {"action": "type", "label": "Name", "text": "Ada"}.',
          isError: true,
        };
      }
      try {
        await untilAborted(page.keyboard.insertText(value), ctx.signal);
        if (submit) await untilAborted(page.keyboard.press('Enter'), ctx.signal);
      } catch (err) {
        if (isAbort(err)) throw err;
        return { content: `Error: could not type into the focused element: ${describeBrowserError(err)}`, isError: true };
      }
      headline = `Typed ${shown} into the focused element${submit ? ' and pressed Enter' : ''}.`;
    } else {
      const resolved = await resolveTarget(page, spec, LOCATE_TIMEOUT_MS, ctx.signal);
      if (!resolved) {
        return { content: await notFound(ctx.sessionId, spec, 'input field'), isError: true, display: display(ctx.sessionId, 'type', `Not found: ${clip(spec.query, 60)}`) };
      }
      try {
        const info = await resolved.locator.evaluate((el) => ({
          tag: el.tagName.toLowerCase(),
          type: el instanceof HTMLInputElement ? el.type : '',
        }));
        if (info.tag === 'input' && (info.type === 'checkbox' || info.type === 'radio')) {
          return { content: `Error: ${spec.label} is a ${info.type}; use {"action": "click"} to toggle it.`, isError: true };
        }
        if (info.tag === 'select') {
          await untilAborted(
            resolved.locator.selectOption({ label: value }, { timeout: CLICK_TIMEOUT_MS }).catch(() => resolved.locator.selectOption(value, { timeout: CLICK_TIMEOUT_MS })),
            ctx.signal,
          );
        } else {
          await untilAborted(resolved.locator.fill(value, { timeout: CLICK_TIMEOUT_MS }), ctx.signal);
        }
        if (submit) await untilAborted(resolved.locator.press('Enter', { timeout: CLICK_TIMEOUT_MS }), ctx.signal);
      } catch (err) {
        if (isAbort(err)) throw err;
        return { content: actionError(err, 'type into', spec), isError: true, display: display(ctx.sessionId, 'type', `Could not type into ${clip(spec.query, 60)}`) };
      }
      headline = `${value === '' ? 'Cleared' : `Typed ${shown} into`} ${spec.label}${submit ? ' and pressed Enter' : ''}.`;
      if (resolved.count > 1) headline += ` ${resolved.count} fields matched; used the first visible one.`;
    }
    const tail = await afterAction(ctx.sessionId, before);
    return finalize(ctx, [headline, ...tail].join('\n'), {
      display: display(ctx.sessionId, 'type', `Typed into ${spec ? `"${clip(spec.query, 60)}"` : 'the focused element'}${submit ? ' + Enter' : ''}`),
    });
  }

  async function pressAction(a: Args, ctx: ToolContext): Promise<ToolResult> {
    const key = normalizePlaywrightKey(a.key ?? (hasTargetArgs(a) ? undefined : a.text));
    if (!key) {
      return { content: 'Error: press needs "key", e.g. {"action": "press", "key": "Enter"} or {"action": "press", "key": "Control+A"}.', isError: true };
    }
    const page = requirePage(ctx.sessionId);
    const before = snapshotBefore(ctx.sessionId, page);
    mgr.markAgentAction(ctx.sessionId);
    const spec = hasTargetArgs(a) ? targetFromArgs(a, 'press') : null;
    try {
      if (spec) {
        const resolved = await resolveTarget(page, spec, LOCATE_TIMEOUT_MS, ctx.signal);
        if (!resolved) {
          return { content: await notFound(ctx.sessionId, spec, 'element'), isError: true, display: display(ctx.sessionId, 'press', `Not found: ${clip(spec.query, 60)}`) };
        }
        await untilAborted(resolved.locator.press(key, { timeout: CLICK_TIMEOUT_MS }), ctx.signal);
      } else {
        await untilAborted(page.keyboard.press(key), ctx.signal);
      }
    } catch (err) {
      if (isAbort(err)) throw err;
      const message = describeBrowserError(err);
      if (/Unknown key/i.test(message)) {
        return {
          content: `Error: unknown key ${JSON.stringify(argString(a.key) ?? key)}. Use Playwright key names such as Enter, Escape, Tab, ArrowDown, Backspace, F5, or chords like Control+A / Shift+Tab.`,
          isError: true,
        };
      }
      return { content: actionError(err, 'press a key in', spec), isError: true, display: display(ctx.sessionId, 'press', `Could not press ${key}`) };
    }
    const headline = `Pressed ${key}${spec ? ` in ${spec.label}` : ''}.`;
    const tail = await afterAction(ctx.sessionId, before);
    return finalize(ctx, [headline, ...tail].join('\n'), { display: display(ctx.sessionId, 'press', `Pressed ${key}`) });
  }

  async function screenshotAction(a: Args, ctx: ToolContext): Promise<ToolResult> {
    requirePage(ctx.sessionId);
    mgr.markAgentAction(ctx.sessionId);
    const fullPage = argBool(a.full_page, false);
    const selector = (argString(a.selector) ?? '').trim();
    const shot = await untilAborted(mgr.screenshot(ctx.sessionId, { fullPage, selector: selector || undefined }), ctx.signal);
    const state = mgr.getState(ctx.sessionId);
    const url = shot.url || state.url || '';
    const lines = [
      `Screenshot of ${url || 'the page'}${state.title ? ` — "${state.title}"` : ''} (${shot.width}×${shot.height}${fullPage && !selector ? ', full page' : ''}${selector ? `, element ${JSON.stringify(selector)}` : ''}).`,
    ];
    if (state.consoleErrorCount > 0) {
      lines.push(`The page has ${state.consoleErrorCount} console error${state.consoleErrorCount === 1 ? '' : 's'} — read them with {"action": "console"}.`);
    }
    const question = (argString(a.question) ?? '').trim();
    if (question) lines.push(`Question: ${question}`);
    return {
      content: lines.join('\n'),
      display: display(ctx.sessionId, 'screenshot', 'Took a screenshot', { url: url || null }),
      images: [{ data: shot.data, mimeType: 'image/png', source: 'browser', origin: url || null }],
    };
  }

  async function consoleAction(a: Args, ctx: ToolContext): Promise<ToolResult> {
    const rawLevel = (argString(a.level) ?? '').trim().toLowerCase();
    const level: 'error' | 'warning' | 'all' = /^warn/.test(rawLevel)
      ? 'warning'
      : /^(?:all|log|logs|info|everything|any|debug)$/.test(rawLevel)
        ? 'all'
        : 'error';
    const onlyNew = argBool(a.only_new, true);
    mgr.markAgentAction(ctx.sessionId);
    const entries = mgr.consoleEntries(ctx.sessionId, { onlyNew, level });
    const state = mgr.getState(ctx.sessionId);
    const what = level === 'error' ? 'console errors' : level === 'warning' ? 'console errors and warnings' : 'console entries';
    const where = state.url ? ` on ${state.url}` : '';
    const errorCount = entries.filter((e) => e.level === 'error' || e.level === 'pageerror' || e.level === 'network').length;
    const summary = `Read console · ${errorCount} error${errorCount === 1 ? '' : 's'}`;
    if (!entries.length) {
      const note = !state.open && !state.url ? ' (no page is open — open one first)' : '';
      const text = `No ${onlyNew ? 'new ' : ''}${what}${where}${note}.`;
      return { content: text, display: display(ctx.sessionId, 'console', summary) };
    }
    const shown = entries.slice(-CONSOLE_MAX_ENTRIES);
    const lines = [`${entries.length} ${onlyNew ? 'new ' : ''}${what}${where}:`];
    if (entries.length > shown.length) lines.push(`[… ${entries.length - shown.length} older entries omitted …]`);
    for (const e of shown) lines.push(formatConsoleEntry(e));
    return finalize(ctx, lines.join('\n'), { display: display(ctx.sessionId, 'console', summary) });
  }

  async function evalAction(a: Args, ctx: ToolContext): Promise<ToolResult> {
    const script = argString(a.script) ?? argString(a.code) ?? argString(a.expression) ?? '';
    if (!script.trim()) {
      return {
        content: 'Error: eval needs "script": a JavaScript expression or function body, e.g. {"action": "eval", "script": "document.querySelectorAll(\'li\').length"}.',
        isError: true,
      };
    }
    requirePage(ctx.sessionId);
    mgr.markAgentAction(ctx.sessionId);
    const sinceId = mgr.latestConsoleId(ctx.sessionId);
    const timeoutMs = argInt(a.timeout_ms, EVAL_DEFAULT_MS, 1000, WAIT_MAX_MS);
    const result = await untilAborted(mgr.evaluate(ctx.sessionId, script, { timeoutMs }), ctx.signal);
    const text = truncateMiddle(result.text, EVAL_RESULT_CHARS, 0.8);
    const lines = result.ok ? [`Result (${result.type}):`, text] : ['The script threw an error:', text];
    const errors = mgr.consoleEntries(ctx.sessionId, { sinceId, level: 'error' });
    if (errors.length) lines.push('', ...errorLines(errors, 'New console errors'));
    return finalize(ctx, lines.join('\n'), {
      isError: !result.ok,
      display: display(ctx.sessionId, 'eval', result.ok ? 'Ran a script' : 'Script threw an error'),
    });
  }

  async function waitAction(a: Args, ctx: ToolContext): Promise<ToolResult> {
    const page = requirePage(ctx.sessionId);
    mgr.markAgentAction(ctx.sessionId);
    const timeoutMs = argInt(a.timeout_ms, WAIT_DEFAULT_MS, 100, WAIT_MAX_MS);
    const text = (argString(a.text) ?? '').trim();
    const selector = (argString(a.selector) ?? '').trim();
    const started = Date.now();
    if (!text && !selector) {
      await untilAborted(mgr.waitForSettled(ctx.sessionId, { maxMs: timeoutMs, quietMs: 500 }), ctx.signal);
      const state = mgr.getState(ctx.sessionId);
      const content = [`The page settled after ${formatSeconds(Date.now() - started)} (loaded, network quiet).`, pageLine(state)].join('\n');
      return { content, display: display(ctx.sessionId, 'wait', 'Waited for the page') };
    }
    const label = selector ? `selector ${JSON.stringify(selector)}` : `text ${JSON.stringify(text)}`;
    const locator = selector ? page.locator(selector) : page.getByText(text);
    try {
      await untilAborted(locator.first().waitFor({ state: 'visible', timeout: timeoutMs }), ctx.signal);
    } catch (err) {
      if (isAbort(err)) throw err;
      if (!isTimeoutError(err)) {
        return { content: `Error: could not wait for ${label}: ${describeBrowserError(err)}`, isError: true, display: display(ctx.sessionId, 'wait', 'Wait failed') };
      }
      const state = mgr.getState(ctx.sessionId);
      const lines = [`Error: ${label} did not appear within ${formatSeconds(timeoutMs)}.`, pageLine(state)];
      const errors = mgr.consoleEntries(ctx.sessionId, { level: 'error' }).slice(-FIRST_ERRORS);
      if (state.consoleErrorCount > 0 && errors.length) lines.push(...errorLines(errors, 'Recent console errors'));
      lines.push('', 'Page snapshot (excerpt):', await excerpt(ctx.sessionId, SHORT_EXCERPT_CHARS));
      return finalize(ctx, lines.join('\n'), { isError: true, display: display(ctx.sessionId, 'wait', `Timed out waiting for ${clip(text || selector, 60)}`) });
    }
    await mgr.waitForSettled(ctx.sessionId, { maxMs: 1000 });
    const state = mgr.getState(ctx.sessionId);
    const lines = [`${label.charAt(0).toUpperCase()}${label.slice(1)} appeared after ${formatSeconds(Date.now() - started)}.`, pageLine(state), '', 'Page snapshot (excerpt):', await excerpt(ctx.sessionId, SHORT_EXCERPT_CHARS)];
    return finalize(ctx, lines.join('\n'), { display: display(ctx.sessionId, 'wait', `Waited for ${clip(text || selector, 60)}`) });
  }

  async function tabsAction(a: Args, ctx: ToolContext): Promise<ToolResult> {
    const raw = (argString(a.tab_action) ?? argString(a.tab) ?? 'list').trim().toLowerCase();
    const tabAction = /^(?:switch|select|activate|focus|go|show)$/.test(raw) ? 'switch' : /^(?:close|kill|remove)$/.test(raw) ? 'close' : raw === 'list' || raw === '' ? 'list' : null;
    if (!tabAction) {
      return { content: `Error: "tab_action" must be list, switch or close (got ${JSON.stringify(raw)}). To open a new tab use {"action": "open", "url": "…", "new_tab": true}.`, isError: true };
    }
    mgr.markAgentAction(ctx.sessionId);
    const tabs = mgr.listTabs(ctx.sessionId);
    if (tabAction === 'list') {
      const content = tabs.length ? `Tabs (${tabs.length}):\n${tabsText(tabs)}` : 'No tabs are open. Open a page with {"action": "open", "url": "…"}.';
      return { content, display: display(ctx.sessionId, 'tabs', `Listed ${tabs.length} tab${tabs.length === 1 ? '' : 's'}`) };
    }
    if (!tabs.length) throw new BrowserError('no_page', NO_PAGE_MESSAGE);
    const index = num(a.index);
    if (tabAction === 'switch') {
      if (index === null) return { content: `Error: switching tabs needs "index". Tabs:\n${tabsText(tabs)}`, isError: true };
      const after = await mgr.switchTab(ctx.sessionId, Math.trunc(index));
      const state = mgr.getState(ctx.sessionId);
      const lines = [`Switched to tab ${Math.trunc(index)}.`, pageLine(state), '', `Tabs:\n${tabsText(after)}`, '', 'Page snapshot (excerpt):', await excerpt(ctx.sessionId, SHORT_EXCERPT_CHARS)];
      return finalize(ctx, lines.join('\n'), { display: display(ctx.sessionId, 'tabs', `Switched to tab ${Math.trunc(index)}`) });
    }
    const target = index === null ? tabs.findIndex((t) => t.active) : Math.trunc(index);
    const closing = tabs[target];
    const after = await mgr.closeTab(ctx.sessionId, target);
    const lines = [`Closed tab ${target}${closing ? ` (${closing.title ? `"${clip(closing.title, 80)}" ` : ''}${closing.url})` : ''}.`];
    lines.push(after.length ? `Tabs:\n${tabsText(after)}` : 'No tabs are open any more.');
    return finalize(ctx, lines.join('\n'), { display: display(ctx.sessionId, 'tabs', `Closed tab ${target}`) });
  }

  async function closeAction(_a: Args, ctx: ToolContext): Promise<ToolResult> {
    const state = mgr.getState(ctx.sessionId);
    if (!state.open) {
      await mgr.closeSession(ctx.sessionId);
      return { content: 'The browser was not open in this session.', display: display(ctx.sessionId, 'close', 'Browser was not open', { url: null, title: null }) };
    }
    const count = state.tabs.length;
    await mgr.closeSession(ctx.sessionId);
    return {
      content: `Closed the browser (${count} tab${count === 1 ? '' : 's'}). Open a page again with {"action": "open", "url": "…"}.`,
      display: display(ctx.sessionId, 'close', 'Closed the browser', { url: null, title: null }),
    };
  }

  async function historyAction(action: HistoryAction, ctx: ToolContext): Promise<ToolResult> {
    const page = requirePage(ctx.sessionId);
    const before = snapshotBefore(ctx.sessionId, page);
    mgr.markAgentAction(ctx.sessionId);
    await untilAborted(mgr.command(ctx.sessionId, action), ctx.signal);
    const headline = action === 'reload' ? 'Reloaded the page.' : action === 'back' ? 'Went back.' : 'Went forward.';
    const tail = await afterAction(ctx.sessionId, { ...before, url: action === 'reload' ? '' : before.url });
    return finalize(ctx, [headline, ...tail].join('\n'), { display: display(ctx.sessionId, action, headline.replace(/\.$/, '')) });
  }

  return {
    name: 'browser',
    description: DESCRIPTION,
    parameters: {
      type: 'object',
      properties: {
        action: { type: 'string', enum: [...BROWSER_ACTIONS], description: 'What to do.' },
        url: { type: 'string', description: 'open: URL or HTML file path, e.g. "http://localhost:5173" or "index.html".' },
        new_tab: { type: 'boolean', description: 'open: open in a new tab (default false).' },
        ref: { type: 'string', description: 'click/type/press: element ref from the snapshot, e.g. "e5".' },
        text: { type: 'string', description: 'click: visible text of the element; type: the text to type; wait: text to wait for.' },
        role: { type: 'string', description: 'click/type: ARIA role such as "button", "link", "textbox", "checkbox" (with name).' },
        name: { type: 'string', description: 'click/type: accessible name used with role, e.g. "Add".' },
        selector: { type: 'string', description: 'CSS selector for click/type/press/wait/screenshot/snapshot, e.g. "#save".' },
        label: { type: 'string', description: 'type: label of the input field, e.g. "Email".' },
        placeholder: { type: 'string', description: 'type: placeholder text of the input field.' },
        x: { type: 'number', description: 'click: x coordinate in CSS pixels (with y).' },
        y: { type: 'number', description: 'click: y coordinate in CSS pixels (with x).' },
        submit: { type: 'boolean', description: 'type: press Enter after typing (default false).' },
        key: { type: 'string', description: 'press: key name, e.g. "Enter", "Escape", "ArrowDown", "Control+A".' },
        full_page: { type: 'boolean', description: 'screenshot: capture the whole scrollable page.' },
        question: { type: 'string', description: 'screenshot: optional question about what to look for.' },
        level: { type: 'string', enum: ['error', 'warning', 'all'], description: 'console: which entries (default "error").' },
        only_new: { type: 'boolean', description: 'console: only entries you have not read yet (default true).' },
        script: { type: 'string', description: 'eval: JavaScript expression or function body, e.g. "document.title".' },
        timeout_ms: { type: 'integer', description: 'wait: maximum wait in ms (default 10000, max 120000).' },
        tab_action: { type: 'string', enum: ['list', 'switch', 'close'], description: 'tabs: list, switch or close.' },
        index: { type: 'integer', description: 'tabs: tab index for switch/close.' },
      },
      required: ['action'],
    },
    // Fallback when permissionTarget is not consulted: network semantics on args.url (local/file/no URL → allowed).
    permission: 'network',
    allowedInPlanMode: true,
    describe(args) {
      const a = args ?? {};
      switch (normalizeBrowserAction(a.action)) {
        case 'open': {
          const url = oneLine(a.url, 100);
          return url ? `Open ${url}${argBool(a.new_tab, false) ? ' in a new tab' : ''}` : 'Open a page';
        }
        case 'snapshot':
          return 'Read the page';
        case 'click': {
          const target = targetDescription(a, 'click');
          return target ? `Click ${oneLine(target, 80)}` : 'Click in the page';
        }
        case 'type': {
          const target = targetDescription(a, 'type');
          const text = argString(a.text);
          return `Type${text !== undefined ? ` ${JSON.stringify(oneLine(text, 60))}` : ''}${target ? ` into ${oneLine(target, 60)}` : ''}`;
        }
        case 'press':
          return `Press ${normalizePlaywrightKey(a.key) ?? 'a key'}`;
        case 'screenshot':
          return 'Screenshot of the page';
        case 'console':
          return 'Read the browser console';
        case 'eval':
          return `Run JavaScript in the page: ${oneLine(a.script ?? a.code ?? '', 80)}`.trim();
        case 'wait': {
          const text = oneLine(a.text, 60);
          const selector = oneLine(a.selector, 60);
          return text ? `Wait for "${text}"` : selector ? `Wait for ${selector}` : 'Wait for the page to load';
        }
        case 'tabs': {
          const t = (argString(a.tab_action) ?? 'list').trim().toLowerCase();
          if (t === 'switch') return `Switch to tab ${oneLine(a.index, 10)}`;
          if (t === 'close') return `Close tab ${oneLine(a.index, 10)}`.trim();
          return 'List browser tabs';
        }
        case 'close':
          return 'Close the browser';
        case 'back':
          return 'Go back';
        case 'forward':
          return 'Go forward';
        case 'reload':
          return 'Reload the page';
        default:
          return 'Use the browser';
      }
    },
    permissionTarget(args, ctx): PermissionTarget {
      const a = args ?? {};
      const action = normalizeBrowserAction(a.action);
      switch (action) {
        case 'open': {
          const parsed = normalizeBrowserUrl(a.url, ctx.workspace);
          if ('error' in parsed) return { cls: 'read' }; // execute() reports the invalid URL
          const url = parsed.url;
          if (isLocalBrowserUrl(url)) return { cls: 'read' };
          const host = url.hostname.toLowerCase();
          return {
            cls: 'network',
            url: url.href,
            rule: `network:${host}`,
            label: `Always allow opening pages on ${host} in this session`,
            description: `Open ${url.href} in the browser`,
          };
        }
        case 'eval': {
          const pageUrl = mgr.getState(ctx.sessionId).url;
          const script = oneLine(a.script ?? a.code ?? '', 200);
          if (pageUrl && !isLocalBrowserUrl(pageUrl)) {
            let host = pageUrl;
            try {
              host = new URL(pageUrl).host;
            } catch {
              /* keep the URL */
            }
            return {
              cls: 'execute',
              rule: BROWSER_EVAL_RULE,
              label: BROWSER_EVAL_LABEL,
              description: `Run JavaScript on ${host}: ${script}`,
              planModeDenyReason: PLAN_MODE_BROWSER_REASON,
            };
          }
          return { cls: 'read', planModeDenyReason: PLAN_MODE_BROWSER_REASON };
        }
        case 'click':
        case 'type':
        case 'press':
          return { cls: 'read', planModeDenyReason: PLAN_MODE_BROWSER_REASON };
        default:
          return { cls: 'read' };
      }
    },
    async execute(args, ctx): Promise<ToolResult> {
      const a = args ?? {};
      const action = normalizeBrowserAction(a.action);
      if (!action) {
        return {
          content: `Error: "action" must be one of ${BROWSER_ACTIONS.join(', ')}${a.action !== undefined ? ` (got ${JSON.stringify(a.action)})` : ''}. Example: {"action": "open", "url": "http://localhost:5173"}.`,
          isError: true,
        };
      }
      mgr.noteSettings(ctx.settings);
      if (ctx.signal.aborted) throw abortError();
      try {
        switch (action) {
          case 'open':
            return await openAction(a, ctx);
          case 'snapshot':
            return await snapshotAction(a, ctx);
          case 'click':
            return await clickAction(a, ctx);
          case 'type':
            return await typeAction(a, ctx);
          case 'press':
            return await pressAction(a, ctx);
          case 'screenshot':
            return await screenshotAction(a, ctx);
          case 'console':
            return await consoleAction(a, ctx);
          case 'eval':
            return await evalAction(a, ctx);
          case 'wait':
            return await waitAction(a, ctx);
          case 'tabs':
            return await tabsAction(a, ctx);
          case 'close':
            return await closeAction(a, ctx);
          default:
            return await historyAction(action, ctx);
        }
      } catch (err) {
        if (isAbort(err) || ctx.signal.aborted) throw abortError();
        const summary = err instanceof BrowserError && err.code === 'no_page' ? 'No page open' : `${action} failed`;
        let shown: ToolDisplay | null = null;
        try {
          shown = display(ctx.sessionId, action, summary);
        } catch {
          shown = null;
        }
        return { content: `Error: ${describeBrowserError(err)}`, isError: true, display: shown };
      }
    },
  };
}

export const browserTool: ToolDefinition = createBrowserTool();
