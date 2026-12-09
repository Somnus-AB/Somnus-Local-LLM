import { createHash } from 'node:crypto';
import { DEFAULT_WEB_PAGES, MAX_WEB_PAGES, type WebScope } from '../../shared/library';
import { isOwnServerUrl } from '../security';
import { decodeEntities, isLocalHostname } from '../tools/web';

/**
 * Web pages as a Library source: read a documentation page (an API reference, a guide) and the pages it links to
 * under the same address, as clean text. One page at a time with a short pause, robots.txt respected, redirects only
 * within the same site, never the app itself. Pages are read again on every update; only changed text is embedded.
 */

export interface WebPage {
  url: string;
  title: string;
  /** Markdown-like text: headings, lists, code blocks and tables kept; menus, footers and scripts dropped */
  text: string;
  /** Hash of the text: unchanged pages are not embedded again */
  version: string;
}

export interface CrawlOptions {
  url: string;
  scope: WebScope;
  maxPages: number;
  /** Pause between requests, ms (tests use 0) */
  delayMs?: number;
  fetchImpl?: typeof fetch;
}

export interface CrawlState {
  /** Plain-words notes for the user (skipped pages, limits, JavaScript-only pages) */
  notes: string[];
  /** True when pages could not be fetched (network, timeouts): their old text is kept instead of removed */
  incomplete: boolean;
}

const USER_AGENT = 'SomnusAIDevTool-Library/1.0 (reads pages the user added to their local Library)';
const PAGE_TIMEOUT_MS = 20_000;
const MAX_PAGE_BYTES = 5 * 1024 * 1024;
const MAX_TEXT_CHARS = 400_000;
const MAX_REDIRECTS = 5;
/** Links found but not read stop being collected past this, so one huge page cannot fill memory */
const MAX_QUEUE = 20_000;
const SKIP_EXT = /\.(png|jpe?g|gif|webp|svg|ico|bmp|tiff?|mp[34]|m4a|wav|ogg|webm|mov|avi|zip|gz|tgz|bz2|7z|rar|tar|exe|msi|dmg|pkg|deb|rpm|iso|bin|woff2?|ttf|otf|eot|css|js|mjs|map|wasm)$/i;

// ───────────────────────────── addresses ─────────────────────────────

/** The address the user typed, checked: https (plain http only for this PC), no fragment, never Somnus itself. */
export function normalizeWebUrl(raw: string): URL {
  let s = String(raw ?? '').trim();
  if (!s) throw new Error('Paste the address of a web page, e.g. https://docs.example.com/api/.');
  if (!/^[a-z][a-z0-9+.-]*:\/\//i.test(s)) s = `https://${s}`;
  let url: URL;
  try {
    url = new URL(s);
  } catch {
    throw new Error(`"${raw}" is not a web address.`);
  }
  if (url.protocol !== 'https:' && !(url.protocol === 'http:' && isLocalHostname(url.hostname))) {
    throw new Error('Use an https:// address (plain http only works for pages served on this PC).');
  }
  if (url.username || url.password) throw new Error('Leave user names and passwords out of the address.');
  if (isOwnServerUrl(url)) throw new Error('That address is Somnus itself.');
  url.hash = '';
  return url;
}

/** Pages a crawl may read: the start page only, everything under its folder, or the whole site. */
export function scopePrefix(start: URL, scope: WebScope): string {
  if (scope === 'page') return start.href;
  if (scope === 'site') return `${start.origin}/`;
  const dir = start.pathname.endsWith('/') ? start.pathname : start.pathname.slice(0, start.pathname.lastIndexOf('/') + 1);
  return `${start.origin}${dir || '/'}`;
}

function canonical(url: URL): string {
  const u = new URL(url.href);
  u.hash = '';
  // tracking parameters never change the content
  for (const k of [...u.searchParams.keys()]) if (/^(utm_|fbclid|gclid|ref$)/i.test(k)) u.searchParams.delete(k);
  return u.href;
}

// ───────────────────────────── robots.txt and sitemaps ─────────────────────────────

/** robots.txt rules for every crawler ("*"): allowed(path) with the longest matching rule winning. */
export function parseRobots(txt: string): { allowed(pathname: string): boolean; sitemaps: string[] } {
  const rules: { allow: boolean; path: string }[] = [];
  const sitemaps: string[] = [];
  let agents: string[] = [];
  let inRules = false;
  for (const rawLine of txt.split(/\r?\n/)) {
    const line = rawLine.replace(/#.*/, '').trim();
    const m = /^([a-z-]+)\s*:\s*(.*)$/i.exec(line);
    if (!m) continue;
    const field = m[1].toLowerCase();
    const value = m[2].trim();
    if (field === 'sitemap') {
      if (value) sitemaps.push(value);
      continue;
    }
    if (field === 'user-agent') {
      if (inRules) agents = [];
      inRules = false;
      agents.push(value.toLowerCase());
      continue;
    }
    if (field === 'allow' || field === 'disallow') {
      inRules = true;
      if (agents.includes('*') && value) rules.push({ allow: field === 'allow', path: value });
    }
  }
  const matches = (rule: string, p: string) => {
    const anchored = rule.endsWith('$');
    const body = anchored ? rule.slice(0, -1) : rule;
    const re = new RegExp(`^${body.split('*').map((x) => x.replace(/[.+?^${}()|[\]\\]/g, '\\$&')).join('.*')}${anchored ? '$' : ''}`);
    return re.test(p);
  };
  return {
    sitemaps,
    allowed(pathname: string) {
      let best: { allow: boolean; path: string } | null = null;
      for (const r of rules) if (matches(r.path, pathname) && (!best || r.path.length > best.path.length)) best = r;
      return best ? best.allow : true;
    },
  };
}

/** Page addresses listed in a sitemap (or the sitemaps listed in a sitemap index). */
export function parseSitemap(xml: string): { pages: string[]; sitemaps: string[] } {
  const locs = [...xml.matchAll(/<loc>\s*([^<\s]+)\s*<\/loc>/gi)].map((m) => decodeEntities(m[1]));
  return /<sitemapindex/i.test(xml) ? { pages: [], sitemaps: locs } : { pages: locs, sitemaps: [] };
}

// ───────────────────────────── HTML to text ─────────────────────────────

const VOID = new Set(['area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'param', 'source', 'track', 'wbr']);
const DROP_TAGS = new Set(['script', 'style', 'noscript', 'template', 'svg', 'canvas', 'iframe', 'object', 'head', 'nav', 'header', 'footer', 'aside', 'form', 'button', 'select', 'dialog']);
const DROP_ATTR = /\b(?:role\s*=\s*["']?(?:navigation|banner|contentinfo|search|complementary)|aria-hidden\s*=\s*["']?true|hidden\b(?!\s*=\s*["']?false)|class\s*=\s*["'][^"']*\b(?:sidebar|side-bar|breadcrumbs?|cookie|navbar|nav-bar|site-nav|toc|table-of-contents|skip-link|visually-hidden|sr-only|edit-page|pagination|feedback)\b)/i;

interface Tag {
  name: string;
  start: number;
  end: number;
  closing: boolean;
  selfClosing: boolean;
  attrs: string;
}

function* tags(html: string): Generator<Tag> {
  const re = /<(\/?)([a-zA-Z][\w:-]*)\b((?:[^>"']|"[^"]*"|'[^']*')*)>/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(html))) {
    yield { name: m[2].toLowerCase(), start: m.index, end: re.lastIndex, closing: m[1] === '/', selfClosing: m[3].trim().endsWith('/'), attrs: m[3] };
  }
}

/** Removes whole elements (with everything inside) whose tag or attributes say they are not content. */
function dropElements(html: string, drop: (t: Tag) => boolean): string {
  let out = '';
  let pos = 0;
  let skipping: { name: string; depth: number } | null = null;
  for (const t of tags(html)) {
    if (skipping) {
      if (t.name === skipping.name && !VOID.has(t.name) && !t.selfClosing) {
        skipping.depth += t.closing ? -1 : 1;
        if (skipping.depth === 0) {
          skipping = null;
          pos = t.end;
        }
      }
      continue;
    }
    if (!t.closing && !VOID.has(t.name) && !t.selfClosing && drop(t)) {
      out += html.slice(pos, t.start);
      skipping = { name: t.name, depth: 1 };
    }
  }
  if (!skipping) out += html.slice(pos);
  else out += ''; // unclosed element: drop the rest
  return out;
}

/** The inside of the first element of this tag (or with role="main"), nesting-aware; null when there is none. */
function innerOf(html: string, pick: (t: Tag) => boolean): string | null {
  let open: { name: string; depth: number; from: number } | null = null;
  for (const t of tags(html)) {
    if (!open) {
      if (!t.closing && !VOID.has(t.name) && !t.selfClosing && pick(t)) open = { name: t.name, depth: 1, from: t.end };
      continue;
    }
    if (t.name !== open.name || VOID.has(t.name) || t.selfClosing) continue;
    open.depth += t.closing ? -1 : 1;
    if (open.depth === 0) return html.slice(open.from, t.start);
  }
  return open ? html.slice(open.from) : null;
}

function inlineText(html: string): string {
  return decodeEntities(html.replace(/<br\s*\/?>/gi, ' ').replace(/<[^>]*>/g, ''))
    .replace(/\s+/g, ' ')
    .trim();
}

/** A page as readable, Markdown-like text plus its title. Exported for tests. */
export function htmlToMarkdown(html: string): { title: string; text: string } {
  const titleMatch = /<title[^>]*>([\s\S]*?)<\/title>/i.exec(html);
  let title = titleMatch ? inlineText(titleMatch[1]) : '';
  let s = html.replace(/<!--[\s\S]*?-->/g, '').replace(/<!\[CDATA\[[\s\S]*?\]\]>/g, '');
  s = dropElements(s, (t) => t.name === 'script' || t.name === 'style' || t.name === 'noscript' || t.name === 'template' || t.name === 'head' || t.name === 'svg');
  const main =
    innerOf(s, (t) => t.name === 'main') ??
    innerOf(s, (t) => /\brole\s*=\s*["']?main/i.test(t.attrs)) ??
    innerOf(s, (t) => t.name === 'article') ??
    innerOf(s, (t) => t.name === 'body') ??
    s;
  s = dropElements(main, (t) => DROP_TAGS.has(t.name) || DROP_ATTR.test(t.attrs));

  // Code blocks keep their exact text; they are put back at the end.
  const blocks: string[] = [];
  const keep = (text: string) => `\u0000${blocks.push(text) - 1}\u0000`;
  s = s.replace(/<pre\b([^>]*)>([\s\S]*?)<\/pre>/gi, (_m, attrs: string, body: string) => {
    const lang = /language-([\w+-]+)/i.exec(`${attrs} ${body.slice(0, 200)}`)?.[1] ?? '';
    const code = decodeEntities(body.replace(/<br\s*\/?>/gi, '\n').replace(/<[^>]*>/g, '')).replace(/\n+$/, '');
    return `\n\n${keep(`\`\`\`${lang}\n${code}\n\`\`\``)}\n\n`;
  });
  // Tables as Markdown rows.
  s = s.replace(/<table\b[\s\S]*?<\/table>/gi, (table) => {
    const rows = (table.match(/<tr\b[\s\S]*?<\/tr>/gi) ?? []).map((tr) =>
      (tr.match(/<t[dh]\b[^>]*>[\s\S]*?<\/t[dh]>/gi) ?? []).map((c) => inlineText(c).replace(/\|/g, '\\|')),
    );
    const width = Math.max(0, ...rows.map((r) => r.length));
    if (width === 0) return '\n';
    const line = (r: string[]) => `| ${[...r, ...new Array<string>(width - r.length).fill('')].join(' | ')} |`;
    const out = [line(rows[0]), `|${' --- |'.repeat(width)}`, ...rows.slice(1).map(line)];
    return `\n\n${keep(out.join('\n'))}\n\n`;
  });
  s = s
    .replace(/<code\b[^>]*>([\s\S]*?)<\/code>/gi, (_m, body: string) => {
      const t = inlineText(body);
      return t ? `\`${t}\`` : '';
    })
    .replace(/<h([1-6])\b[^>]*>([\s\S]*?)<\/h\1>/gi, (_m, level: string, body: string) => {
      const t = inlineText(body).replace(/[#¶]+$/, '').trim();
      return t ? `\n\n${'#'.repeat(Number(level))} ${t}\n\n` : '\n';
    })
    .replace(/<li\b[^>]*>/gi, '\n- ')
    .replace(/<(dt)\b[^>]*>/gi, '\n')
    .replace(/<dd\b[^>]*>/gi, '\n  ')
    .replace(/<br\s*\/?>/gi, '\n')
    .replace(/<\/?(p|div|section|article|ul|ol|dl|blockquote|figure|figcaption|details|summary|hr|tr|tbody|thead)\b[^>]*>/gi, '\n')
    .replace(/<[^>]*>/g, '');
  s = decodeEntities(s)
    .split('\n')
    .map((l) => l.replace(/[ \t\f\v ]+/g, ' ').trimEnd())
    .map((l) => (/^\s*- /.test(l) ? l.trim() : l.trim()))
    .join('\n')
    .replace(/^- *$/gm, '')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
  s = s.replace(/\u0000(\d+)\u0000/g, (_m, i: string) => blocks[Number(i)] ?? '');
  if (!title) title = /^#{1,2} (.+)$/m.exec(s)?.[1] ?? '';
  return { title, text: s };
}

/** Links on a page as absolute addresses (no fragments), for the crawl. Exported for tests. */
export function extractLinks(html: string, base: URL): URL[] {
  const baseHref = /<base\b[^>]*href\s*=\s*["']([^"']+)["']/i.exec(html)?.[1];
  let from = base;
  if (baseHref) {
    try {
      from = new URL(decodeEntities(baseHref), base);
    } catch {
      /* keep the page address */
    }
  }
  const out: URL[] = [];
  for (const m of html.matchAll(/<a\b[^>]*?\bhref\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))/gi)) {
    const href = decodeEntities((m[1] ?? m[2] ?? m[3] ?? '').trim());
    if (!href || /^(javascript|mailto|tel|data):/i.test(href) || href.startsWith('#')) continue;
    try {
      const u = new URL(href, from);
      if (u.protocol !== 'http:' && u.protocol !== 'https:') continue;
      u.hash = '';
      out.push(u);
    } catch {
      /* not an address */
    }
  }
  return out;
}

// ───────────────────────────── other page types ─────────────────────────────

/** An OpenAPI / Swagger description as readable text: one section per endpoint. Exported for tests. */
export function openApiText(spec: Record<string, unknown>): string | null {
  const paths = spec.paths;
  if (!(spec.openapi || spec.swagger) || !paths || typeof paths !== 'object') return null;
  const info = (spec.info ?? {}) as Record<string, unknown>;
  const lines: string[] = [`# ${String(info.title ?? 'API')} ${info.version ? `(version ${String(info.version)})` : ''}`.trim()];
  if (typeof info.description === 'string') lines.push('', info.description.trim());
  const servers = Array.isArray(spec.servers) ? (spec.servers as { url?: string }[]).map((x) => x.url).filter(Boolean) : [];
  if (servers.length) lines.push('', `Servers: ${servers.join(', ')}`);
  for (const [route, ops] of Object.entries(paths as Record<string, Record<string, unknown>>)) {
    for (const [method, raw] of Object.entries(ops ?? {})) {
      if (!/^(get|put|post|delete|patch|head|options|trace)$/i.test(method)) continue;
      const op = (raw ?? {}) as Record<string, any>;
      lines.push('', `## ${method.toUpperCase()} ${route}`);
      if (op.summary) lines.push(String(op.summary));
      if (op.description && op.description !== op.summary) lines.push(String(op.description).trim());
      const params = Array.isArray(op.parameters) ? op.parameters : [];
      if (params.length) {
        lines.push('', 'Parameters:');
        for (const p of params) {
          if (!p || typeof p !== 'object') continue;
          const type = p.schema?.type ?? p.type ?? '';
          lines.push(`- ${p.name ?? p.$ref ?? '?'} (${p.in ?? 'ref'}${type ? `, ${type}` : ''}${p.required ? ', required' : ''})${p.description ? `: ${String(p.description).trim()}` : ''}`);
        }
      }
      const body = op.requestBody?.content;
      if (body && typeof body === 'object') lines.push('', `Request body: ${Object.keys(body).join(', ')}${op.requestBody.description ? ` — ${op.requestBody.description}` : ''}`);
      if (op.responses && typeof op.responses === 'object') {
        lines.push('', 'Responses:');
        for (const [code, r] of Object.entries(op.responses as Record<string, any>)) lines.push(`- ${code}: ${r?.description ?? ''}`.trimEnd());
      }
    }
  }
  return lines.join('\n');
}

function looksLikeJsOnly(html: string, text: string): boolean {
  return text.replace(/\s+/g, '').length < 200 && /<script\b/i.test(html) && /id\s*=\s*["'](root|app|__next|__nuxt|svelte)["']|data-reactroot|ng-version/i.test(html);
}

// ───────────────────────────── fetching ─────────────────────────────

interface Fetched {
  url: URL;
  status: number;
  contentType: string;
  body: Buffer;
}

class PageError extends Error {
  constructor(
    message: string,
    /** network / timeout problems: the page may still exist */
    readonly transient: boolean,
  ) {
    super(message);
  }
}

/** GET with redirects followed only within the same site, a time limit and a size limit. */
async function fetchPage(url: URL, fetchImpl: typeof fetch, signal?: AbortSignal): Promise<Fetched> {
  let current = url;
  for (let hop = 0; hop <= MAX_REDIRECTS; hop++) {
    const timeout = AbortSignal.timeout(PAGE_TIMEOUT_MS);
    let res: Response;
    try {
      res = await fetchImpl(current, {
        headers: { 'User-Agent': USER_AGENT, Accept: 'text/html,application/xhtml+xml,text/plain,text/markdown,application/json,application/pdf;q=0.9,*/*;q=0.5' },
        redirect: 'manual',
        signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
      });
    } catch (err) {
      if (signal?.aborted) throw err;
      throw new PageError(timeout.aborted ? 'took too long to answer' : `could not be reached (${err instanceof Error ? ((err.cause as Error)?.message ?? err.message) : String(err)})`, true);
    }
    if (res.status >= 300 && res.status < 400 && res.headers.get('location')) {
      await res.body?.cancel().catch(() => {});
      const next = new URL(res.headers.get('location')!, current);
      next.hash = '';
      if (next.origin !== url.origin) throw new PageError(`moves to another site (${next.origin}), which is not followed`, false);
      current = next;
      continue;
    }
    const contentType = (res.headers.get('content-type') ?? '').toLowerCase();
    const length = Number(res.headers.get('content-length') ?? 0);
    if (length > MAX_PAGE_BYTES) {
      await res.body?.cancel().catch(() => {});
      throw new PageError('is larger than 5 MB', false);
    }
    const chunks: Buffer[] = [];
    let size = 0;
    if (res.body) {
      const reader = res.body.getReader();
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        size += value.length;
        if (size > MAX_PAGE_BYTES) {
          await reader.cancel().catch(() => {});
          throw new PageError('is larger than 5 MB', false);
        }
        chunks.push(Buffer.from(value));
      }
    }
    return { url: current, status: res.status, contentType, body: Buffer.concat(chunks) };
  }
  throw new PageError('redirects too many times', false);
}

function decodeBody(f: Fetched): string {
  const charset = /charset=([\w-]+)/i.exec(f.contentType)?.[1] ?? /<meta[^>]+charset=["']?([\w-]+)/i.exec(f.body.subarray(0, 2048).toString('latin1'))?.[1] ?? 'utf-8';
  try {
    return new TextDecoder(charset.toLowerCase()).decode(f.body);
  } catch {
    return f.body.toString('utf8');
  }
}

/** A fetched page as Library text, or null when it is not something to read (images, scripts, …). */
async function pageText(f: Fetched, readPdf: (buf: Buffer, name: string) => Promise<string>): Promise<{ title: string; text: string; html: string | null } | null> {
  const ct = f.contentType;
  const name = decodeURIComponent(f.url.pathname.split('/').pop() || f.url.hostname);
  if (ct.includes('pdf') || /\.pdf$/i.test(f.url.pathname)) return { title: name, text: await readPdf(f.body, name.endsWith('.pdf') ? name : `${name}.pdf`), html: null };
  const raw = decodeBody(f);
  if (ct.includes('html') || ct.includes('xml+xhtml') || (!ct && /^\s*<(!doctype html|html)/i.test(raw))) {
    const { title, text } = htmlToMarkdown(raw);
    return { title, text, html: raw };
  }
  if (ct.includes('json') || /\.json$/i.test(f.url.pathname)) {
    try {
      const j = JSON.parse(raw) as Record<string, unknown>;
      const api = j && typeof j === 'object' ? openApiText(j) : null;
      return { title: api ? api.split('\n')[0].replace(/^# /, '') : name, text: api ?? JSON.stringify(j, null, 2), html: null };
    } catch {
      return { title: name, text: raw, html: null };
    }
  }
  if (ct.startsWith('text/') || /\.(md|markdown|txt|rst|ya?ml)$/i.test(f.url.pathname)) return { title: name, text: raw, html: null };
  return null;
}

// ───────────────────────────── the crawl ─────────────────────────────

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (ms <= 0 || signal?.aborted) return resolve();
    const t = setTimeout(resolve, ms);
    signal?.addEventListener('abort', () => (clearTimeout(t), resolve()), { once: true });
  });
}

/**
 * Starts a crawl: checks the start page right away (so an unreachable site fails the source and keeps the old text),
 * then yields pages one by one. `state` collects notes while it runs.
 */
export async function startCrawl(
  opts: CrawlOptions,
  readPdf: (buf: Buffer, name: string) => Promise<string>,
  signal?: AbortSignal,
): Promise<{ state: CrawlState; pages: AsyncGenerator<WebPage> }> {
  const fetchImpl = opts.fetchImpl ?? fetch;
  const start = normalizeWebUrl(opts.url);
  const scope = opts.scope;
  const maxPages = Math.max(1, Math.min(MAX_WEB_PAGES, Math.floor(opts.maxPages || DEFAULT_WEB_PAGES)));
  const delay = opts.delayMs ?? 300;
  const prefix = scopePrefix(start, scope);
  const inScope = (u: URL) => (scope === 'page' ? canonical(u) === canonical(start) : u.href.startsWith(prefix)) && !SKIP_EXT.test(u.pathname);
  const state: CrawlState = { notes: [], incomplete: false };

  // robots.txt (a missing or broken one allows everything)
  let robots = parseRobots('');
  if (scope !== 'page') {
    try {
      const r = await fetchPage(new URL('/robots.txt', start.origin), fetchImpl, signal);
      if (r.status === 200 && !r.contentType.includes('html')) robots = parseRobots(decodeBody(r));
    } catch {
      /* no robots.txt */
    }
  }
  if (!robots.allowed(start.pathname)) throw new Error(`${start.origin} asks crawlers not to read ${start.pathname} (robots.txt), so Somnus does not read it.`);

  let first: Fetched;
  try {
    first = await fetchPage(start, fetchImpl, signal);
  } catch (err) {
    throw new Error(`${start.href} ${err instanceof Error ? err.message : String(err)}.`);
  }
  if (first.status >= 400) throw new Error(`${start.href} answered HTTP ${first.status}${first.status === 401 || first.status === 403 ? ' (it needs a login, which Somnus does not use)' : ''}.`);

  const queue: URL[] = [];
  const queued = new Set<string>([canonical(start), canonical(first.url)]);
  const enqueue = (u: URL) => {
    const key = canonical(u);
    if (queued.has(key) || queue.length >= MAX_QUEUE || !inScope(u) || !robots.allowed(u.pathname)) return;
    queued.add(key);
    queue.push(u);
  };

  async function sitemapSeeds(): Promise<void> {
    const candidates = robots.sitemaps.length ? robots.sitemaps : [`${start.origin}/sitemap.xml`];
    const toRead = candidates.slice(0, 5);
    for (let i = 0; i < toRead.length && i < 10; i++) {
      try {
        const u = new URL(toRead[i], start.origin);
        if (u.origin !== start.origin) continue;
        const r = await fetchPage(u, fetchImpl, signal);
        if (r.status !== 200) continue;
        const { pages, sitemaps } = parseSitemap(decodeBody(r));
        for (const p of pages) {
          try {
            enqueue(new URL(p));
          } catch {
            /* bad entry */
          }
        }
        for (const s of sitemaps.slice(0, 10)) if (toRead.length < 10) toRead.push(s);
      } catch {
        /* no sitemap */
      }
    }
  }

  async function* pages(): AsyncGenerator<WebPage> {
    let read = 0;
    let failed = 0;
    let jsOnly = 0;
    let skipped = 0;
    const take = async function* (f: Fetched): AsyncGenerator<WebPage> {
      if (f.status >= 400) {
        failed++;
        return;
      }
      const page = await pageText(f, readPdf).catch(() => null);
      if (!page) {
        skipped++;
        return;
      }
      if (page.html && scope !== 'page') for (const link of extractLinks(page.html, f.url)) enqueue(link);
      if (page.html && looksLikeJsOnly(page.html, page.text)) {
        jsOnly++;
        return;
      }
      const text = page.text.length > MAX_TEXT_CHARS ? page.text.slice(0, MAX_TEXT_CHARS) : page.text;
      if (!text.trim()) {
        skipped++;
        return;
      }
      read++;
      const head = `# ${page.title || f.url.href}\nSource: ${f.url.href}\n\n`;
      const body = head + text;
      yield { url: f.url.href, title: page.title, text: body, version: createHash('sha1').update(body).digest('hex').slice(0, 16) };
    };

    yield* take(first);
    if (scope !== 'page') await sitemapSeeds();
    while (queue.length && read < maxPages && !signal?.aborted) {
      const next = queue.shift()!;
      await sleep(delay, signal);
      if (signal?.aborted) break;
      try {
        yield* take(await fetchPage(next, fetchImpl, signal));
      } catch (err) {
        if (signal?.aborted) break;
        failed++;
        if (err instanceof PageError && err.transient) state.incomplete = true;
      }
    }
    const host = start.host;
    const counted = `Read ${read} page${read === 1 ? '' : 's'} from ${host}`;
    const extra: string[] = [];
    if (queue.length && read >= maxPages) extra.push(`stopped at the limit of ${maxPages} pages; ${queue.length} more were found (raise the limit to read them)`);
    if (failed) extra.push(`${failed} could not be read`);
    if (skipped) extra.push(`${skipped} had no readable text (images, downloads)`);
    state.notes.push(`${counted}${extra.length ? `: ${extra.join('; ')}` : ''}.`);
    if (jsOnly) {
      state.notes.push(
        `${jsOnly} page${jsOnly === 1 ? '' : 's'} on ${host} build${jsOnly === 1 ? 's' : ''} its text with JavaScript, so there is nothing to read in the page itself. ` +
          'Look for a plain version: many documentation sites offer /llms.txt, a "raw" or "print" view, an OpenAPI file (openapi.json), or the docs on GitHub.',
      );
    }
  }

  return { state, pages: pages() };
}
