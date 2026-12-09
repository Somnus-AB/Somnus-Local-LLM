import path from 'node:path';
import { pathToFileURL, fileURLToPath } from 'node:url';
import { OWN_SERVER_REFUSAL, isOwnServerUrl } from '../security';
import { isLocalHostname } from '../tools/web';

/** Friendly, actionable browser errors (the message is shown to the model and the user as-is). */
export class BrowserError extends Error {
  constructor(
    readonly code:
      | 'invalid_url'
      | 'navigation_failed'
      | 'no_browser'
      | 'playwright_missing'
      | 'no_page'
      | 'closed'
      | 'invalid_input'
      | 'not_found'
      | 'timeout'
      | 'action_failed',
    message: string,
  ) {
    super(message);
    this.name = 'BrowserError';
  }
}

/** Extensions that make a scheme-less argument a file path rather than a host name. */
const FILE_EXTENSIONS = /\.(?:html?|xhtml|svg|pdf|txt|md|json|xml|png|jpe?g|gif|webp|css|js|mjs)$/i;

/** Whether a URL points at this machine: file:, about:, chrome-error: pages and loopback http(s) hosts. */
export function isLocalBrowserUrl(url: URL | string | null | undefined): boolean {
  if (!url) return true;
  let parsed: URL;
  try {
    parsed = typeof url === 'string' ? new URL(url) : url;
  } catch {
    return false;
  }
  if (parsed.protocol === 'file:' || parsed.protocol === 'about:' || parsed.protocol === 'chrome-error:') return true;
  if (parsed.protocol === 'http:' || parsed.protocol === 'https:') return isLocalHostname(parsed.hostname);
  return false;
}

function looksLikeWindowsPath(s: string): boolean {
  return /^[a-zA-Z]:[\\/]/.test(s) || /^\\\\[^\\]+\\[^\\]+/.test(s);
}

/**
 * Parse a URL given by the model or typed by the user into something the browser may open.
 * Accepts http(s) URLs (scheme optional: local hosts/IPs get http://, others https://; ":5173" means localhost),
 * file:// URLs, absolute file paths (C:\site\index.html, /home/me/x.html), relative file paths such as
 * "index.html" or "./dist/index.html" (resolved against `base`, normally the workspace) and about:blank.
 */
export function normalizeBrowserUrl(raw: unknown, base?: string | null): { url: URL } | { error: string } {
  let s = typeof raw === 'string' ? raw : typeof raw === 'number' ? String(raw) : '';
  s = s.trim().replace(/^["'<`]+|[">'`]+$/g, '').trim();
  if (!s) return { error: 'Error: "url" is required, e.g. {"action": "open", "url": "http://localhost:5173"}.' };
  if (/^about:blank$/i.test(s)) return { url: new URL('about:blank') };

  // file URLs: tolerate backslashes and file://C:/x (two slashes)
  if (/^file:/i.test(s)) {
    let f = s.replace(/\\/g, '/');
    f = f.replace(/^file:\/*([a-zA-Z]:\/)/i, 'file:///$1');
    try {
      const url = new URL(f);
      return { url };
    } catch {
      return { error: `Error: invalid file URL "${s}". Use an absolute path such as file:///C:/project/index.html.` };
    }
  }

  // plain file paths
  if (looksLikeWindowsPath(s) || (process.platform !== 'win32' && s.startsWith('/') && !s.startsWith('//'))) {
    return { url: pathToFileURL(path.resolve(s)) };
  }
  const scheme = /^([a-z][a-z0-9+.-]*):/i.exec(s);
  const hasAuthority = /^[a-z][a-z0-9+.-]*:\/\//i.test(s);
  if (!hasAuthority && base) {
    const pathPart = s.split(/[?#]/)[0] ?? '';
    const firstSegment = pathPart.split(/[\\/]/)[0] ?? '';
    const relative = /^\.\.?[\\/]/.test(s);
    // "index.html", "dist/index.html" → files; "example.com/app.js", "localhost/x.html" → hosts
    const fileLike =
      !scheme &&
      FILE_EXTENSIONS.test(pathPart) &&
      (!/[\\/]/.test(pathPart) || (!firstSegment.includes('.') && !isLocalHostname(firstSegment)));
    if (relative || fileLike) return { url: pathToFileURL(path.resolve(base, s)) };
  }

  if (scheme && !hasAuthority && !/^[^/:]+:\d+/.test(s)) {
    const proto = scheme[1].toLowerCase();
    return {
      error: `Error: "${proto}:" URLs can't be opened. Use an http://, https:// or file:// URL (to run JavaScript use the eval action).`,
    };
  }
  if (hasAuthority && !/^(?:https?|file):\/\//i.test(s)) {
    return { error: `Error: unsupported URL scheme in "${s}". Use http://, https:// or file://.` };
  }

  if (/^:\d+/.test(s)) s = `localhost${s}`;
  if (!hasAuthority) {
    if (s.startsWith('//')) s = `http:${s}`;
    else {
      const hostPart = (s.split(/[/?#]/)[0] ?? '').replace(/:\d+$/, '');
      const local = isLocalHostname(hostPart) || /^\d{1,3}(?:\.\d{1,3}){3}$/.test(hostPart);
      s = `${local ? 'http' : 'https'}://${s}`;
    }
  }
  let url: URL;
  try {
    url = new URL(s);
  } catch {
    return { error: `Error: invalid URL "${raw}". Use a full URL such as http://localhost:3000/ or a file path.` };
  }
  if (!url.hostname || /\s/.test(url.hostname)) {
    return { error: `Error: invalid URL "${raw}". Use a full URL such as http://localhost:3000/ or a file path.` };
  }
  // Chromium refuses 0.0.0.0 — a server listening on all interfaces is reachable via 127.0.0.1.
  if (url.hostname === '0.0.0.0') url.hostname = '127.0.0.1';
  if (isOwnServerUrl(url)) return { error: OWN_SERVER_REFUSAL };
  return { url };
}

export function stripHash(url: string | null | undefined): string {
  if (!url) return '';
  const i = url.indexOf('#');
  return i === -1 ? url : url.slice(0, i);
}

/** Compact label for UI summaries: "localhost:5173/login", "index.html", "example.com". */
export function shortUrl(url: string | null | undefined): string {
  if (!url) return '';
  try {
    const u = new URL(url);
    if (u.protocol === 'file:') {
      let p: string;
      try {
        p = fileURLToPath(u);
      } catch {
        p = decodeURIComponent(u.pathname);
      }
      const parts = p.split(/[\\/]/).filter(Boolean);
      return parts.slice(-2).join('/') || p;
    }
    if (u.protocol === 'http:' || u.protocol === 'https:') {
      const rest = `${u.pathname === '/' ? '' : u.pathname}${u.search}${u.hash}`;
      return `${u.host}${rest}`;
    }
    return url;
  } catch {
    return url;
  }
}

function firstLine(text: string): string {
  return (text.split('\n')[0] ?? '').trim();
}

/** Strip Playwright's "page.goto: " prefix, call log and ANSI codes from an error message. */
export function cleanPlaywrightMessage(err: unknown): string {
  const raw = err instanceof Error ? err.message : String(err);
  const withoutAnsi = raw.replace(/\u001b\[[0-9;]*m/g, '');
  const head = withoutAnsi.split(/\n\s*(?:Call log:|=+ logs =+)/)[0] ?? withoutAnsi;
  return head.replace(/^[a-zA-Z]+\.[a-zA-Z]+: /, '').trim();
}

/** Lines of Playwright's call log (e.g. "- element is not visible"), deduplicated, most recent last. */
export function playwrightCallLog(err: unknown, max = 4): string[] {
  const raw = (err instanceof Error ? err.message : String(err)).replace(/\u001b\[[0-9;]*m/g, '');
  const idx = raw.indexOf('Call log:');
  if (idx === -1) return [];
  const lines = raw
    .slice(idx + 'Call log:'.length)
    .split('\n')
    .map((l) => l.trim().replace(/^-\s*/, ''))
    .filter((l) => l && !/^=+/.test(l));
  const unique: string[] = [];
  for (const l of lines) if (!unique.includes(l)) unique.push(l);
  return unique.slice(-max);
}

export function isTimeoutError(err: unknown): boolean {
  return err instanceof Error && (err.name === 'TimeoutError' || /Timeout \d+ms exceeded/.test(err.message));
}

export function isClosedError(err: unknown): boolean {
  return err instanceof Error && /Target (?:page, context or browser )?(?:has been )?closed|Browser has been closed|browser has disconnected|Target closed/i.test(err.message);
}

/** Turn a failed page.goto() into a message that tells a (local) model what to do next. */
export function describeNavigationError(err: unknown, url: URL, timeoutMs = 30_000): string {
  const message = err instanceof Error ? err.message : String(err);
  const netCode = /net::(ERR_[A-Z0-9_]+)/.exec(message)?.[1] ?? null;
  const isHttp = url.protocol === 'http:' || url.protocol === 'https:';
  const port = isHttp ? url.port || (url.protocol === 'https:' ? '443' : '80') : '';
  const hostPort = isHttp ? `${url.hostname}:${port}` : '';
  const local = isLocalBrowserUrl(url);
  const target = url.href;

  if (isClosedError(err)) return `The browser page was closed while opening ${target}. Open the page again.`;
  switch (netCode) {
    case 'ERR_CONNECTION_REFUSED':
      return local
        ? `Nothing is listening on port ${port} (connection refused at ${target}). If this is your own app, start its server first with start_process (e.g. {"command": "npm run dev", "wait_for": "Local:"}), check the port it prints with read_process_output, then open the page again.`
        : `Connection refused by ${hostPort} (${target}). The site may be down or the port may be wrong.`;
    case 'ERR_UNSAFE_PORT':
      return `The browser blocks port ${port} as unsafe (ERR_UNSAFE_PORT). Run the server on a common development port such as 3000, 5173 or 8080 and open that instead.`;
    case 'ERR_NAME_NOT_RESOLVED':
    case 'ERR_NAME_RESOLUTION_FAILED':
      return `Could not resolve host "${url.hostname}" (DNS lookup failed). Check the URL — for a local server use http://localhost:PORT.`;
    case 'ERR_INTERNET_DISCONNECTED':
      return `No internet connection, so ${target} can't be opened. Local pages (http://localhost:PORT or file:// URLs) still work.`;
    case 'ERR_CONNECTION_TIMED_OUT':
    case 'ERR_TIMED_OUT':
      return `Timed out connecting to ${hostPort || target}.${local ? ' Check that the server is running and not stuck (read_process_output).' : ''}`;
    case 'ERR_CONNECTION_RESET':
    case 'ERR_CONNECTION_CLOSED':
    case 'ERR_EMPTY_RESPONSE':
    case 'ERR_INVALID_HTTP_RESPONSE':
      return `The server at ${hostPort} closed the connection without a valid response (${netCode}). It may have crashed or be starting up${local ? ' — check its output with read_process_output' : ''}.`;
    case 'ERR_SSL_PROTOCOL_ERROR':
    case 'ERR_SSL_VERSION_OR_CIPHER_MISMATCH':
      return url.protocol === 'https:'
        ? `TLS handshake with ${hostPort} failed (${netCode}). If the server speaks plain HTTP, open http://${url.host}${url.pathname}${url.search} instead.`
        : `TLS error for ${hostPort} (${netCode}).`;
    case 'ERR_FILE_NOT_FOUND': {
      let p = target;
      try {
        p = fileURLToPath(url);
      } catch {
        /* keep URL */
      }
      return `File not found: ${p}. Check the path (list_directory or glob can find the right file) and use an absolute file:/// URL or a path relative to the project.`;
    }
    case 'ERR_ACCESS_DENIED':
      return `Access denied opening ${target}. Check that the file exists and is readable.`;
    case 'ERR_ABORTED':
      return `The navigation to ${target} was aborted — the URL probably starts a file download, or the page navigated somewhere else first.`;
    case 'ERR_TOO_MANY_REDIRECTS':
      return `${target} redirects in a loop (ERR_TOO_MANY_REDIRECTS). Check the server's redirect rules.`;
    case 'ERR_ADDRESS_INVALID':
    case 'ERR_ADDRESS_UNREACHABLE':
      return `The address ${hostPort || target} can't be reached (${netCode}). For a local server use http://localhost:PORT or http://127.0.0.1:PORT.`;
    case 'ERR_INVALID_URL':
      return `Invalid URL: ${target}.`;
    case 'ERR_BLOCKED_BY_RESPONSE':
    case 'ERR_BLOCKED_BY_CLIENT':
      return `The browser blocked ${target} (${netCode}).`;
    default:
      break;
  }
  if (netCode && netCode.startsWith('ERR_CERT_')) {
    return `TLS certificate error for ${url.host} (${netCode}).${local ? ` For a local development server use http://${url.host}${url.pathname} instead.` : ''}`;
  }
  if (isTimeoutError(err)) {
    return `${target} did not finish loading within ${Math.round(timeoutMs / 1000)} s.${local ? ' If it is your dev server, check read_process_output for errors.' : ''} The page may be partially loaded — try the snapshot or screenshot action.`;
  }
  return `Could not open ${target}: ${firstLine(cleanPlaywrightMessage(err)) || 'unknown error'}.`;
}
