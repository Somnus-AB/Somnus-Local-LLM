import type { ToolDisplay } from '../../shared/protocol';
import type { ToolDefinition, ToolResult } from './types';
import { CLIENT_HEADER } from '../../shared/protocol';
import { OWN_SERVER_REFUSAL, isOwnServerUrl } from '../security';
import { abortError, argInt, argString, errorMessage, formatBytes, formatSeconds, oneLine, truncateMiddle } from './shell';

type Args = Record<string, unknown>;

const METHODS = new Set(['GET', 'POST', 'PUT', 'PATCH', 'DELETE', 'HEAD', 'OPTIONS']);
const MAX_BODY_BYTES = 5 * 1024 * 1024;

/** Loopback hosts: localhost, *.localhost, 127.0.0.0/8, ::1, 0.0.0.0 (brackets allowed). */
export function isLocalHostname(hostname: string): boolean {
  const h = String(hostname ?? '')
    .trim()
    .toLowerCase()
    .replace(/^\[(.*)\]$/, '$1')
    .replace(/\.$/, '');
  return (
    h === 'localhost' ||
    h.endsWith('.localhost') ||
    h === '::1' ||
    h === '0:0:0:0:0:0:0:1' ||
    h === '0.0.0.0' ||
    /^127(?:\.\d{1,3}){3}$/.test(h)
  );
}

/**
 * Parse a URL given by the model. Adds a scheme when missing (http:// for local hosts and IPs, https:// otherwise;
 * ":3000/x" means localhost). Returns null for invalid or non-http(s) URLs.
 */
export function normalizeRequestUrl(raw: string): URL | null {
  let s = String(raw ?? '')
    .trim()
    .replace(/^["'<]+|[">']+$/g, '');
  if (!s) return null;
  if (/^:\d+/.test(s)) s = `localhost${s}`;
  if (!/^[a-z][a-z0-9+.-]*:\/\//i.test(s)) {
    if (s.startsWith('//')) s = `http:${s}`;
    else {
      const hostPart = (s.split(/[/?#]/)[0] ?? '').replace(/:\d+$/, '');
      const local = isLocalHostname(hostPart) || /^\d{1,3}(?:\.\d{1,3}){3}$/.test(hostPart);
      s = `${local ? 'http' : 'https'}://${s}`;
    }
  }
  try {
    const url = new URL(s);
    if (url.protocol !== 'http:' && url.protocol !== 'https:') return null;
    if (!url.hostname) return null;
    return url;
  } catch {
    return null;
  }
}

const NAMED_ENTITIES: Record<string, string> = {
  amp: '&',
  lt: '<',
  gt: '>',
  quot: '"',
  apos: "'",
  nbsp: ' ',
  copy: '©',
  reg: '®',
  trade: '™',
  hellip: '…',
  mdash: '—',
  ndash: '–',
  lsquo: '‘',
  rsquo: '’',
  ldquo: '“',
  rdquo: '”',
  laquo: '«',
  raquo: '»',
  bull: '•',
  middot: '·',
  times: '×',
  deg: '°',
  euro: '€',
  pound: '£',
  yen: '¥',
  sect: '§',
  para: '¶',
  shy: '',
  iexcl: '¡',
  iquest: '¿',
  cent: '¢',
  micro: 'µ',
  plusmn: '±',
  divide: '÷',
  frac12: '½',
  frac14: '¼',
  frac34: '¾',
  sup2: '²',
  sup3: '³',
  larr: '←',
  rarr: '→',
  uarr: '↑',
  darr: '↓',
  harr: '↔',
  check: '✓',
  agrave: 'à',
  aacute: 'á',
  acirc: 'â',
  atilde: 'ã',
  auml: 'ä',
  aring: 'å',
  aelig: 'æ',
  ccedil: 'ç',
  egrave: 'è',
  eacute: 'é',
  ecirc: 'ê',
  euml: 'ë',
  igrave: 'ì',
  iacute: 'í',
  icirc: 'î',
  iuml: 'ï',
  eth: 'ð',
  ntilde: 'ñ',
  ograve: 'ò',
  oacute: 'ó',
  ocirc: 'ô',
  otilde: 'õ',
  ouml: 'ö',
  oslash: 'ø',
  ugrave: 'ù',
  uacute: 'ú',
  ucirc: 'û',
  uuml: 'ü',
  yacute: 'ý',
  yuml: 'ÿ',
  thorn: 'þ',
  szlig: 'ß',
};

/** Upper-case variants of accented letters (&Eacute; → É); lookups for other names stay case-insensitive. */
function lookupEntity(name: string): string | undefined {
  const exact = NAMED_ENTITIES[name];
  if (exact !== undefined) return exact;
  const lower = name.toLowerCase();
  const value = NAMED_ENTITIES[lower];
  if (value === undefined) return undefined;
  // Capitalized names of letters (Eacute, Auml, AElig, Oslash, THORN) map to the upper-case letter.
  if (name[0] !== lower[0] && /^\p{Ll}$/u.test(value)) return value.toUpperCase();
  return value;
}

export function decodeEntities(text: string): string {
  return text.replace(/&(#\d+|#x[0-9a-f]+|[a-z][a-z0-9]*);/gi, (match, body: string) => {
    if (body[0] === '#') {
      const code = body[1] === 'x' || body[1] === 'X' ? parseInt(body.slice(2), 16) : parseInt(body.slice(1), 10);
      if (Number.isFinite(code) && code > 0 && code <= 0x10ffff) {
        try {
          return String.fromCodePoint(code);
        } catch {
          return match;
        }
      }
      return match;
    }
    return lookupEntity(body) ?? match;
  });
}

/** Convert an HTML document to readable plain text (drops scripts/styles, keeps block structure). */
export function htmlToText(html: string): string {
  const titleMatch = /<title[^>]*>([\s\S]*?)<\/title>/i.exec(html);
  const blocks =
    'p|div|section|article|header|footer|main|nav|aside|h[1-6]|ul|ol|li|tr|table|thead|tbody|blockquote|pre|form|dl|dt|dd|figure|figcaption|details|summary|fieldset|legend|address|hr';
  let s = html
    .replace(/<!--[\s\S]*?-->/g, ' ')
    .replace(/<(script|style|noscript|template|svg|canvas|iframe|object|head)\b[^>]*>[\s\S]*?<\/\1\s*>/gi, ' ')
    .replace(/<br\s*\/?>/gi, '\n')
    .replace(/<li\b[^>]*>/gi, '\n- ')
    .replace(new RegExp(`</(?:${blocks})\\s*>`, 'gi'), '\n')
    .replace(new RegExp(`<(?:${blocks})\\b[^>]*>`, 'gi'), '\n')
    .replace(/<\/t[dh]\s*>/gi, '\t')
    .replace(/<[^>]*>/g, '');
  s = decodeEntities(s);
  s = s
    .split('\n')
    .map((line) => line.replace(/[ \t\f\v ]+/g, ' ').trim())
    .join('\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
  const title = titleMatch ? decodeEntities(titleMatch[1]).replace(/\s+/g, ' ').trim() : '';
  return title && !s.startsWith(title) ? `Title: ${title}\n\n${s}` : s;
}

function collectErrorCodes(err: unknown): string[] {
  const codes = new Set<string>();
  const visit = (e: unknown, depth: number) => {
    if (!e || typeof e !== 'object' || depth > 5) return;
    const obj = e as { code?: unknown; cause?: unknown; errors?: unknown };
    if (typeof obj.code === 'string') codes.add(obj.code);
    if (obj.cause) visit(obj.cause, depth + 1);
    if (Array.isArray(obj.errors)) for (const inner of obj.errors) visit(inner, depth + 1);
  };
  visit(err, 0);
  return [...codes];
}

function describeFetchError(err: unknown, url: URL): string {
  const codes = collectErrorCodes(err);
  const port = url.port || (url.protocol === 'https:' ? '443' : '80');
  const hostPort = `${url.hostname}:${port}`;
  const local = isLocalHostname(url.hostname);
  if (codes.includes('ECONNREFUSED')) {
    return (
      `Connection refused: nothing is listening on ${hostPort}.` +
      (local
        ? ' If this is your own server, start it with start_process and wait until it is ready, and check the port it actually uses with read_process_output.'
        : '')
    );
  }
  if (codes.includes('ENOTFOUND') || codes.includes('EAI_AGAIN')) {
    return `Could not resolve host "${url.hostname}" (DNS lookup failed). Check the URL.`;
  }
  if (codes.includes('ETIMEDOUT') || codes.includes('UND_ERR_CONNECT_TIMEOUT')) {
    return `Timed out connecting to ${hostPort}.`;
  }
  if (codes.includes('ECONNRESET') || codes.includes('UND_ERR_SOCKET') || codes.includes('EPIPE')) {
    return `The connection to ${hostPort} was closed unexpectedly (the server may have crashed or rejected the request).`;
  }
  if (codes.includes('EPROTO') || codes.includes('ERR_SSL_WRONG_VERSION_NUMBER')) {
    return `Protocol error talking to ${hostPort} — is an http:// server being accessed with https:// (or the reverse)?`;
  }
  const tls = codes.find((c) => /CERT|SELF_SIGNED|UNABLE_TO_VERIFY|ERR_TLS/.test(c));
  if (tls) {
    return `TLS certificate error for ${url.host} (${tls}).${local ? ' For a local development server try http:// instead.' : ''}`;
  }
  const cause = (err as { cause?: unknown })?.cause;
  const causeText = cause instanceof Error && cause.message && cause.message !== errorMessage(err) ? ` (${cause.message})` : '';
  return `Request failed: ${errorMessage(err)}${causeText}`;
}

function parseHeaders(raw: unknown): { headers: Record<string, string> } | { error: string } {
  if (raw === undefined || raw === null || raw === '') return { headers: {} };
  let value: unknown = raw;
  if (typeof raw === 'string') {
    try {
      value = JSON.parse(raw);
    } catch {
      const headers: Record<string, string> = {};
      for (const line of raw.split(/\r?\n/)) {
        const idx = line.indexOf(':');
        if (idx > 0) headers[line.slice(0, idx).trim()] = line.slice(idx + 1).trim();
      }
      if (Object.keys(headers).length) return { headers };
      return { error: 'Error: "headers" must be an object like {"Authorization": "Bearer TOKEN"}.' };
    }
  }
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return { error: 'Error: "headers" must be an object like {"Authorization": "Bearer TOKEN"}.' };
  }
  const headers: Record<string, string> = {};
  for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
    if (v === undefined || v === null) continue;
    headers[k] = typeof v === 'string' ? v : typeof v === 'object' ? JSON.stringify(v) : String(v);
  }
  return { headers };
}

function hasHeader(headers: Record<string, string>, name: string): boolean {
  const lower = name.toLowerCase();
  return Object.keys(headers).some((k) => k.toLowerCase() === lower);
}

async function readBodyLimited(res: Response, max: number): Promise<{ bytes: Buffer; truncated: boolean }> {
  if (!res.body) return { bytes: Buffer.alloc(0), truncated: false };
  const reader = res.body.getReader();
  const chunks: Buffer[] = [];
  let total = 0;
  let truncated = false;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (!value) continue;
    const remaining = max - total;
    if (value.byteLength > remaining) {
      chunks.push(Buffer.from(value.buffer, value.byteOffset, remaining));
      total = max;
      truncated = true;
      await reader.cancel().catch(() => {});
      break;
    }
    chunks.push(Buffer.from(value.buffer, value.byteOffset, value.byteLength));
    total += value.byteLength;
  }
  return { bytes: Buffer.concat(chunks, total), truncated };
}

function formatBody(bytes: Buffer, contentType: string | null, method: string, truncated: boolean): string {
  if (method === 'HEAD') return '(no body — HEAD request)';
  if (bytes.length === 0) return '(empty body)';
  const ct = (contentType ?? '').toLowerCase();
  const binary =
    /^(image|audio|video|font)\//.test(ct) ||
    /application\/(octet-stream|pdf|zip|gzip|x-tar|wasm|x-protobuf|vnd\.)/.test(ct) ||
    bytes.subarray(0, 1024).includes(0);
  if (binary) return `(binary body: ${formatBytes(bytes.length)}${truncated ? '+' : ''}${contentType ? `, ${contentType}` : ''})`;
  let text = bytes.toString('utf8');
  if (text.charCodeAt(0) === 0xfeff) text = text.slice(1);
  const note = truncated ? `\n[… body truncated after ${formatBytes(bytes.length)} …]` : '';
  const trimmed = text.trim();
  if (ct.includes('json') || (/^[[{]/.test(trimmed) && !ct.includes('html'))) {
    try {
      return JSON.stringify(JSON.parse(trimmed), null, 2) + note;
    } catch {
      /* not valid (or truncated) JSON — show as text */
    }
  }
  if (ct.includes('html') || /^(?:<!doctype html|<html[\s>])/i.test(trimmed)) {
    return (htmlToText(text) || '(HTML page without visible text)') + note;
  }
  return text + note;
}

export const httpRequestTool: ToolDefinition<Args> = {
  name: 'http_request',
  description:
    'Send an HTTP request and return the status, content type and body (JSON is pretty-printed, HTML is converted to readable text). ' +
    'Use it to check that a local server works, e.g. {"url": "http://localhost:3000/api/health"} or ' +
    '{"url": "http://localhost:3000/api/items", "method": "POST", "body": "{\\"name\\": \\"test\\"}"}.',
  parameters: {
    type: 'object',
    properties: {
      url: { type: 'string', description: 'Full URL including http:// or https://.' },
      method: {
        type: 'string',
        enum: ['GET', 'POST', 'PUT', 'PATCH', 'DELETE', 'HEAD', 'OPTIONS'],
        description: 'HTTP method (default GET).',
      },
      headers: { type: 'object', description: 'Request headers, e.g. {"Authorization": "Bearer TOKEN"}.' },
      body: { type: 'string', description: 'Request body. A JSON string gets Content-Type application/json automatically.' },
      timeout_ms: { type: 'integer', description: 'Timeout in milliseconds (default 30000).' },
    },
    required: ['url'],
  },
  permission: 'network',
  allowedInPlanMode: true,
  describe: (args) => `${(argString(args?.method) ?? 'GET').toUpperCase()} ${oneLine(args?.url ?? '')}`,
  async execute(args, ctx): Promise<ToolResult> {
    const rawUrl = (argString(args.url) ?? '').trim();
    if (!rawUrl) return { content: 'Error: "url" is required, e.g. {"url": "http://localhost:3000/"}.', isError: true };
    const url = normalizeRequestUrl(rawUrl);
    if (!url) {
      return {
        content: `Error: invalid URL "${rawUrl}". Use a full http:// or https:// URL, e.g. http://localhost:3000/api/health.`,
        isError: true,
      };
    }
    if (isOwnServerUrl(url)) return { content: OWN_SERVER_REFUSAL, isError: true };
    const method = ((argString(args.method) ?? '').trim() || 'GET').toUpperCase();
    if (!METHODS.has(method)) {
      return { content: `Error: unsupported method "${method}". Use one of ${[...METHODS].join(', ')}.`, isError: true };
    }
    const parsedHeaders = parseHeaders(args.headers);
    if ('error' in parsedHeaders) return { content: parsedHeaders.error, isError: true };
    const headers = parsedHeaders.headers;
    // The app's client header is reserved for the Somnus window itself (see security.ts).
    if (hasHeader(headers, CLIENT_HEADER)) return { content: OWN_SERVER_REFUSAL, isError: true };

    let body: string | undefined;
    if (args.body !== undefined && args.body !== null && args.body !== '') {
      if (method === 'GET' || method === 'HEAD') {
        return {
          content: `Error: ${method} requests can't have a body. Use POST/PUT/PATCH, or put parameters in the URL query string.`,
          isError: true,
        };
      }
      body = typeof args.body === 'string' ? args.body : JSON.stringify(args.body);
      if (!hasHeader(headers, 'content-type')) {
        const t = body.trim();
        let json = typeof args.body !== 'string';
        if (!json && (t.startsWith('{') || t.startsWith('['))) {
          try {
            JSON.parse(t);
            json = true;
          } catch {
            json = false;
          }
        }
        headers['Content-Type'] = json ? 'application/json' : 'text/plain; charset=utf-8';
      }
    }

    const timeoutMs = argInt(args.timeout_ms, 30_000, 1000, 300_000);
    const fetchUrl = new URL(url.href);
    if (fetchUrl.hostname === '0.0.0.0') fetchUrl.hostname = '127.0.0.1';
    const timeoutController = new AbortController();
    const timer = setTimeout(() => timeoutController.abort(), timeoutMs);
    const signal = AbortSignal.any([ctx.signal, timeoutController.signal]);
    const started = Date.now();
    const baseDisplay = { kind: 'http' as const, method, url: url.href, status: null as number | null, contentType: null as string | null };

    try {
      let res: Response;
      try {
        res = await fetch(fetchUrl, { method, headers, body, signal, redirect: 'follow' });
      } catch (err) {
        if (ctx.signal.aborted) throw abortError();
        const display: ToolDisplay = { ...baseDisplay, durationMs: Date.now() - started };
        if (timeoutController.signal.aborted) {
          return {
            content: `Error: the request to ${url.href} timed out after ${formatSeconds(timeoutMs)} without a response.`,
            isError: true,
            display,
          };
        }
        return { content: `Error: ${describeFetchError(err, url)}`, isError: true, display };
      }

      const contentType = res.headers.get('content-type');
      let bodyText: string;
      try {
        const { bytes, truncated } = await readBodyLimited(res, MAX_BODY_BYTES);
        bodyText = formatBody(bytes, contentType, method, truncated);
      } catch (err) {
        if (ctx.signal.aborted) throw abortError();
        bodyText = timeoutController.signal.aborted
          ? `(timed out after ${formatSeconds(timeoutMs)} while reading the body)`
          : `(failed to read the body: ${errorMessage(err)})`;
      }
      const durationMs = Date.now() - started;
      const headLines = [`HTTP ${res.status}${res.statusText ? ` ${res.statusText}` : ''}`, `Content-Type: ${contentType ?? '(none)'}`];
      if (res.redirected && res.url) headLines.push(`Final URL (after redirects): ${res.url}`);
      const location = res.headers.get('location');
      if (location && res.status >= 300 && res.status < 400) headLines.push(`Location: ${location}`);
      const head = headLines.join('\n');
      const budget = Math.max(500, (ctx.maxOutputChars || 40_000) - head.length - 2);
      return {
        content: `${head}\n\n${truncateMiddle(bodyText, budget, 0.7)}`,
        display: { ...baseDisplay, status: res.status, durationMs, contentType },
      };
    } finally {
      clearTimeout(timer);
    }
  },
};
