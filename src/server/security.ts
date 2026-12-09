import type { IncomingMessage } from 'node:http';
import type { NextFunction, Request, Response } from 'express';
import { CLIENT_HEADER } from '../shared/protocol';

/**
 * Security layer (SPEC.md §3.1). The agent can run arbitrary commands on this machine, so a malicious website
 * must never be able to drive the local server:
 *  - DNS rebinding: reject requests whose Host header isn't a loopback name.
 *  - CSRF / cross-origin fetches: every /api request (except GET /api/status) must carry `X-LocalClaude: 1`.
 *    A cross-origin page can only send that header after a CORS preflight, which we never approve (no CORS headers
 *    are ever sent).
 *  - Cross-site WebSocket hijacking: WS upgrades need a loopback Host and, when present, an Origin on that same
 *    loopback port (a page on another local port is a different origin).
 *  - The agent's own tools may not reach this server ({@link isOwnServerUrl}).
 */

/** An error carrying an HTTP status; rendered as `{ error: message }` by {@link errorHandler}. */
export class HttpError extends Error {
  constructor(
    public readonly status: number,
    message: string,
  ) {
    super(message);
    this.name = 'HttpError';
  }
}

const LOOPBACK_HOSTNAMES = new Set(['127.0.0.1', 'localhost', '[::1]']);

/**
 * Extracts the hostname from a Host header ("127.0.0.1:3737", "localhost", "[::1]:80").
 * Returns null for malformed values. IPv6 hostnames keep their brackets.
 */
export function hostnameFromHostHeader(host: string | undefined | null): string | null {
  if (typeof host !== 'string') return null;
  const h = host.trim().toLowerCase();
  if (!h) return null;
  if (h.startsWith('[')) {
    const end = h.indexOf(']');
    if (end < 0) return null;
    const rest = h.slice(end + 1);
    if (rest && !/^:\d{1,5}$/.test(rest)) return null;
    return h.slice(0, end + 1);
  }
  const m = /^([^:\s/\\@]+)(?::(\d{1,5}))?$/.exec(h);
  return m ? m[1] : null;
}

/** True when the Host header names this machine's loopback interface. */
export function isAllowedHost(host: string | undefined | null): boolean {
  const name = hostnameFromHostHeader(host);
  return name !== null && LOOPBACK_HOSTNAMES.has(name);
}

/**
 * Origin check for WebSocket upgrades (and a defense-in-depth check for API calls).
 * - no Origin header (non-browser clients such as the e2e runner) → allowed
 * - `null`, `file://…`, non-http(s) schemes, empty or unparsable values → rejected
 * - http(s) origins on 127.0.0.1 / localhost / [::1] with any port → allowed (Vite dev on 5173, Electron, prod)
 */
export function isAllowedOrigin(origin: string | undefined | null): boolean {
  if (origin === undefined || origin === null) return true;
  const o = origin.trim();
  if (!o || o.toLowerCase() === 'null') return false;
  let url: URL;
  try {
    url = new URL(o);
  } catch {
    return false;
  }
  if (url.protocol !== 'http:' && url.protocol !== 'https:') return false;
  return LOOPBACK_HOSTNAMES.has(url.hostname.toLowerCase());
}

/** Port in a Host header or URL, with the scheme default when none is given. */
function portOf(explicit: string, protocol: 'http:' | 'https:'): number {
  return explicit ? Number(explicit) : protocol === 'https:' ? 443 : 80;
}

/**
 * Same-origin check for browser requests: a browser Origin must name a loopback host on the SAME port as the Host
 * header. Other local web pages (a dev server on another port, a page the agent opened) are different origins and
 * may not open the WebSocket, which has no CORS preflight. No Origin header (non-browser clients) → allowed.
 * Through the Vite dev proxy both headers name the dev server's port, so development keeps working.
 */
export function isSameOriginRequest(origin: string | undefined | null, host: string | undefined | null): boolean {
  if (origin === undefined || origin === null) return true;
  if (!isAllowedOrigin(origin) || !isAllowedHost(host)) return false;
  const o = new URL(origin.trim());
  const hostPort = /:(\d{1,5})$/.exec((host ?? '').trim().replace(/^\[[^\]]*\]/, ''))?.[1] ?? '';
  return portOf(o.port, o.protocol as 'http:' | 'https:') === portOf(hostPort, 'http:');
}

// ───────── the app's own address (the agent must never drive the app itself) ─────────

const ownPorts = new Set<number>();

/** Records a port this process serves the app on (startServer calls it; the matching close removes it). */
export function registerOwnPort(port: number): () => void {
  ownPorts.add(port);
  return () => {
    ownPorts.delete(port);
  };
}

/**
 * True when a URL points at this app's own server (loopback host on a port the app serves). The agent's
 * http_request and browser tools refuse these, so a prompt-injected model can't change settings (for example
 * switch to Bypass permissions), approve its own prompts or open the app's UI.
 */
export function isOwnServerUrl(raw: string | URL | null | undefined): boolean {
  if (!raw || ownPorts.size === 0) return false;
  let url: URL;
  try {
    url = typeof raw === 'string' ? new URL(raw) : raw;
  } catch {
    return false;
  }
  const proto = url.protocol;
  if (proto !== 'http:' && proto !== 'https:' && proto !== 'ws:' && proto !== 'wss:') return false;
  const name = url.hostname.toLowerCase();
  const loopback = LOOPBACK_HOSTNAMES.has(name) || name === '::1' || /^127\.\d+\.\d+\.\d+$/.test(name) || name === '0.0.0.0';
  if (!loopback) return false;
  const secure = proto === 'https:' || proto === 'wss:';
  return ownPorts.has(url.port ? Number(url.port) : secure ? 443 : 80);
}

/** Message for refused requests to the app itself. */
export const OWN_SERVER_REFUSAL =
  "Blocked: that address is Somnus itself. The agent may not call the app's own API or open its interface.";

function headerValue(value: string | string[] | undefined): string | undefined {
  if (Array.isArray(value)) return value.length === 1 ? value[0] : value.join(', ');
  return value;
}

/** Hardening headers for every response. Deliberately no CORS headers. */
export function securityHeaders(_req: Request, res: Response, next: NextFunction): void {
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('X-Frame-Options', 'DENY');
  res.setHeader('Content-Security-Policy', "frame-ancestors 'none'");
  res.setHeader('Referrer-Policy', 'no-referrer');
  res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');
  next();
}

/** Rejects requests with a non-loopback Host header (DNS rebinding protection). Applies to every HTTP request. */
export function hostCheck(req: Request, res: Response, next: NextFunction): void {
  if (!isAllowedHost(req.headers.host)) {
    res.status(403).json({ error: 'Forbidden: this server only accepts requests addressed to 127.0.0.1 or localhost.' });
    return;
  }
  next();
}

/**
 * Guard for everything mounted under /api. Must be mounted with `app.use('/api', apiGuard, …)` so that it sees
 * exactly the requests Express routes to the API (Express routing is case-insensitive, so the path is compared
 * case-insensitively here as well).
 */
export function apiGuard(req: Request, res: Response, next: NextFunction): void {
  const p = req.path.toLowerCase().replace(/\/+$/, '');
  const isStatus = (req.method === 'GET' || req.method === 'HEAD') && p === '/status';
  if (isStatus) {
    next();
    return;
  }
  if (!isSameOriginRequest(headerValue(req.headers.origin), req.headers.host)) {
    res.status(403).json({ error: 'Forbidden: cross-origin requests are not allowed.' });
    return;
  }
  if (headerValue(req.headers[CLIENT_HEADER.toLowerCase()]) !== '1') {
    res.status(403).json({ error: `Forbidden: missing ${CLIENT_HEADER} header.` });
    return;
  }
  next();
}

export type UpgradeCheck = { ok: true } | { ok: false; status: number; message: string };

/** Host + Origin validation for WebSocket upgrade requests. */
export function checkUpgradeRequest(req: IncomingMessage): UpgradeCheck {
  if (!isAllowedHost(req.headers.host)) {
    return { ok: false, status: 403, message: 'Forbidden: invalid Host header' };
  }
  if (!isSameOriginRequest(headerValue(req.headers.origin), req.headers.host)) {
    return { ok: false, status: 403, message: 'Forbidden: invalid Origin' };
  }
  return { ok: true };
}

export function errorMessage(err: unknown): string {
  if (err instanceof Error) return err.message || err.name || 'Unknown error';
  if (typeof err === 'string') return err;
  try {
    return JSON.stringify(err) ?? String(err);
  } catch {
    return String(err);
  }
}

/** Express error middleware: renders `{ error }` with a sensible status. Never leaks stack traces. */
export function errorHandler(err: unknown, _req: Request, res: Response, next: NextFunction): void {
  if (res.headersSent) {
    next(err);
    return;
  }
  let status = 500;
  let message = errorMessage(err);
  if (err instanceof HttpError) {
    status = err.status;
  } else if (err && typeof err === 'object') {
    const e = err as { status?: unknown; statusCode?: unknown; type?: unknown };
    const s = typeof e.status === 'number' ? e.status : typeof e.statusCode === 'number' ? e.statusCode : null;
    if (s !== null && s >= 400 && s <= 599) status = s;
    if (e.type === 'entity.parse.failed') {
      status = 400;
      message = 'Invalid JSON in request body.';
    } else if (e.type === 'entity.too.large') {
      status = 413;
      message = 'Request body is too large (limit 25 MB).';
    } else if (e.type === 'encoding.unsupported' || e.type === 'charset.unsupported') {
      status = 415;
    }
  }
  if (status >= 500) console.error('[localclaude] request failed:', err);
  res.status(status).json({ error: message });
}
