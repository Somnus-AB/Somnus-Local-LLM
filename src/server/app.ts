import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import type { Duplex } from 'node:stream';
import { fileURLToPath } from 'node:url';
import express from 'express';
import { WebSocketServer, type WebSocket } from 'ws';
import type {
  BrowserCommand,
  BrowserInputEvent,
  FileAttachment,
  ImageAttachment,
  PermissionDecision,
  ProcessInfo,
  ServerEvent,
} from '../shared/protocol';
import { pythonRootDir, resourcesDir } from './appPaths';
import { getDataDir, getDataDirOverride, restoreDataDirOverride, setDataDir } from './config';
import { createMcpFeature } from './mcp/index';
import { createReinforceService } from './reinforce';
import { createApiRouter } from './routes/api';
import { createFsRouter } from './routes/fs';
import { createKnowledgeRouter } from './routes/knowledge';
import { createSystemRouter } from './routes/system';
import { createLibraryRouter } from './routes/library';
import { createCleanRouter } from './routes/clean';
import { createProvidersRouter } from './routes/providers';
import { createDataRouter } from './routes/data';
import {
  apiGuard,
  checkUpgradeRequest,
  errorHandler,
  errorMessage,
  hostCheck,
  isSameOriginRequest,
  registerOwnPort,
  securityHeaders,
} from './security';
import { Services } from './services';
import { createTrainingService } from './training';
import { imageFilePath, mimeTypeForImageFile, saveImage } from './vision/images';

/** HTTP + WebSocket server (SPEC.md §3, §5.3; SPEC-PHASE2 §P8; SPEC-PHASE3 §4, §5, §10). */

export interface StartServerOptions {
  /** Default: $LOCALCLAUDE_PORT › 3737. 0 = random free port. */
  port?: number;
  /** Loopback only: 127.0.0.1 (default), localhost or ::1 */
  host?: string;
  /** Open the URL in the default browser once listening */
  open?: boolean;
  /** Data directory (also becomes the process-wide getDataDir()) */
  dataDir?: string;
  /** Built web UI directory (default: <bundleDir>/../web, then <cwd>/dist/web) */
  staticDir?: string;
}

export interface RunningServer {
  url: string;
  port: number;
  close(): Promise<void>;
}

const LOOPBACK_BIND_HOSTS = new Set(['127.0.0.1', 'localhost', '::1']);
const DEFAULT_PORT = 3737;
const WS_MAX_PAYLOAD = 64 * 1024 * 1024;
/** Largest single terminal_input frame accepted (a big paste). */
const MAX_TERMINAL_INPUT_CHARS = 1024 * 1024;
const MAX_TERMINAL_NAME_CHARS = 100;
const MAX_BROWSER_URL_CHARS = 8192;
const BROWSER_COMMANDS = new Set<BrowserCommand>(['back', 'forward', 'reload', 'close', 'screenshot']);
const BROWSER_INPUT_TYPES = new Set(['mouse', 'wheel', 'key', 'text']);

/** Servers currently listening in this process; background processes are only all killed when the last one closes. */
let liveInstances = 0;

function resolvePort(port: number | undefined): number {
  if (port !== undefined && port !== null) {
    if (!Number.isInteger(port) || port < 0 || port > 65535) throw new Error(`Invalid port: ${port}`);
    return port;
  }
  const env = process.env.LOCALCLAUDE_PORT;
  if (env && env.trim()) {
    const n = Number(env.trim());
    if (Number.isInteger(n) && n >= 0 && n <= 65535) return n;
    console.warn(`[localclaude] ignoring invalid LOCALCLAUDE_PORT="${env}"`);
  }
  return DEFAULT_PORT;
}

function isBuiltWebDir(dir: string): boolean {
  try {
    // src/web also has an index.html (the Vite source root) — only accept a real build.
    return fs.statSync(path.join(dir, 'index.html')).isFile() && !fs.existsSync(path.join(dir, 'main.tsx'));
  } catch {
    return false;
  }
}

/** Finds the built web UI. Returns null when there is no build. */
export function resolveStaticDir(explicit?: string): string | null {
  if (explicit) {
    const dir = path.resolve(explicit);
    return isBuiltWebDir(dir) ? dir : null;
  }
  const candidates: string[] = [];
  try {
    candidates.push(path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', 'web'));
  } catch {
    /* non-file module URL */
  }
  candidates.push(path.resolve(process.cwd(), 'dist', 'web'));
  return candidates.find(isBuiltWebDir) ?? null;
}

const HINT_HTML = `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Somnus AI DevTool</title>
<style>body{font-family:system-ui,'Segoe UI',sans-serif;background:#0a0a0a;color:#f5f5f5;display:flex;align-items:center;
justify-content:center;min-height:100vh;margin:0}main{max-width:520px;padding:32px;line-height:1.6}
code{background:#1a1a1a;border:1px solid rgba(255,255,255,.12);padding:2px 6px}h1{font-weight:300;letter-spacing:.02em}
a{color:#f5f5f5}</style></head>
<body><main><h1>Somnus AI DevTool server is running</h1>
<p>The web UI hasn't been built yet. Run <code>npm run build</code> and restart the server,
or use <code>npm run dev</code> and open <a href="http://localhost:5173">http://localhost:5173</a>.</p></main></body></html>`;

/** Opens a URL in the default browser (best effort). */
export function openBrowser(url: string): void {
  try {
    const child =
      process.platform === 'win32'
        ? spawn('cmd.exe', ['/d', '/s', '/c', `"start "" "${url}""`], {
            windowsVerbatimArguments: true,
            detached: true,
            stdio: 'ignore',
            windowsHide: true,
          })
        : spawn(process.platform === 'darwin' ? 'open' : 'xdg-open', [url], { detached: true, stdio: 'ignore' });
    child.on('error', (err) => console.error(`[localclaude] could not open a browser (${err.message}). Open ${url} manually.`));
    child.unref();
  } catch (err) {
    console.error(`[localclaude] could not open a browser (${errorMessage(err)}). Open ${url} manually.`);
  }
}

function rejectUpgrade(socket: Duplex, status: number, message: string): void {
  const statusText = http.STATUS_CODES[status] ?? 'Error';
  try {
    socket.end(
      `HTTP/1.1 ${status} ${statusText}\r\nConnection: close\r\nContent-Type: text/plain; charset=utf-8\r\n` +
        `Content-Length: ${Buffer.byteLength(message)}\r\n\r\n${message}`,
    );
  } catch {
    /* ignore */
  }
  const timer = setTimeout(() => socket.destroy(), 1000);
  timer.unref?.();
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function rawToString(data: Buffer | ArrayBuffer | Buffer[]): string {
  if (Buffer.isBuffer(data)) return data.toString('utf8');
  if (Array.isArray(data)) return Buffer.concat(data).toString('utf8');
  return Buffer.from(data).toString('utf8');
}

function safeProcessList(services: Services): ProcessInfo[] {
  try {
    return services.processes.list();
  } catch {
    return [];
  }
}

function finiteNumber(v: unknown): number | undefined {
  return typeof v === 'number' && Number.isFinite(v) ? v : undefined;
}

/** True for terminals / browser sessions that belong to this server's sessions (several servers can share a process). */
function ownsSession(services: Services, sessionId: string | undefined): boolean {
  return !!sessionId && services.store.has(sessionId);
}

// ───────────────────────────── image files ─────────────────────────────

/**
 * GET /api/images/:file (SPEC-PHASE2 §P5): stored images, served WITHOUT the X-LocalClaude header so `<img src>`
 * works. Protection: the app-wide Host check (DNS rebinding), a strict file-name pattern (no path traversal), the
 * Origin check when a browser sends one, and Cross-Origin-Resource-Policy: same-origin (set for every response).
 */
/** Guide videos are plain file names in resources/guide (no folders, no dot files). */
const GUIDE_MEDIA_RE = /^[a-z0-9][a-z0-9-]{0,80}\.(webm|mp4)$/;

/**
 * GET /api/guide-media/:file: the Guide page's videos from resources/guide, served without the X-LocalClaude header
 * so a plain <video src> works (with range requests for seeking). Same protections as stored images.
 */
function serveGuideMedia(req: express.Request, res: express.Response): void {
  const origin = req.headers.origin;
  if (!isSameOriginRequest(Array.isArray(origin) ? origin.join(', ') : origin, req.headers.host)) {
    res.status(403).json({ error: 'Forbidden: cross-origin requests are not allowed.' });
    return;
  }
  const file = String(req.params.file ?? '').toLowerCase();
  const dir = resourcesDir();
  const abs = dir && GUIDE_MEDIA_RE.test(file) ? path.join(dir, 'guide', file) : null;
  if (!abs || !fs.existsSync(abs)) {
    res.status(404).json({ error: 'Video not found.' });
    return;
  }
  res.sendFile(abs, { dotfiles: 'deny', headers: { 'Cache-Control': 'no-cache' } }, (err) => {
    if (err && !res.headersSent) res.status(404).json({ error: 'Video not found.' });
  });
}

function serveImage(req: express.Request, res: express.Response): void {
  const origin = req.headers.origin;
  if (!isSameOriginRequest(Array.isArray(origin) ? origin.join(', ') : origin, req.headers.host)) {
    res.status(403).json({ error: 'Forbidden: cross-origin requests are not allowed.' });
    return;
  }
  const file = String(req.params.file ?? '');
  const abs = imageFilePath(file);
  const mimeType = abs ? mimeTypeForImageFile(file) : null;
  if (!abs || !mimeType) {
    res.status(404).json({ error: 'Image not found.' });
    return;
  }
  res.sendFile(
    abs,
    {
      dotfiles: 'deny',
      headers: {
        'Content-Type': mimeType,
        'Cache-Control': 'private, max-age=31536000, immutable',
        'Content-Security-Policy': "default-src 'none'; frame-ancestors 'none'",
      },
    },
    (err) => {
      if (!err || res.headersSent) return;
      res.status(404).json({ error: 'Image not found.' });
    },
  );
}

// ───────────────────────────── WebSocket messages ─────────────────────────────

/** Handles one client→server WebSocket frame (SPEC.md §5.3, SPEC-PHASE2 §P2/§P8, SPEC-PHASE3 §1.2). */
export function handleClientMessage(services: Services, ws: WebSocket, data: Buffer | ArrayBuffer | Buffer[]): void {
  const reply = (event: ServerEvent) => services.hub.send(ws, event);
  let msg: unknown;
  try {
    msg = JSON.parse(rawToString(data));
  } catch {
    reply({ type: 'error', message: 'Invalid message: expected JSON.' });
    return;
  }
  if (!isPlainObject(msg) || typeof msg.type !== 'string') {
    reply({ type: 'error', message: 'Invalid message: missing "type".' });
    return;
  }
  const type = msg.type;
  const sessionId = typeof msg.sessionId === 'string' && msg.sessionId ? msg.sessionId : undefined;
  const replyError = (message: string, forSession = sessionId) =>
    reply(forSession ? { type: 'error', sessionId: forSession, message } : { type: 'error', message });
  const needSession = (): string | null => {
    if (sessionId) return sessionId;
    replyError(`Invalid "${type}" message: sessionId is required.`);
    return null;
  };
  const needTerminal = (): string | null => {
    if (typeof msg.terminalId === 'string' && msg.terminalId) return msg.terminalId;
    replyError(`Invalid "${type}" message: terminalId is required.`);
    return null;
  };
  const clientId = services.hub.clientId(ws) ?? '';

  try {
    switch (type) {
      case 'ping':
        reply({ type: 'pong' });
        return;
      case 'subscribe': {
        const id = needSession();
        if (id) reply({ type: 'session_state', state: services.runs.getState(id) });
        return;
      }
      case 'send': {
        const id = needSession();
        if (!id) return;
        if (msg.text !== undefined && typeof msg.text !== 'string') {
          replyError('Invalid "send" message: text must be a string.');
          return;
        }
        const text = typeof msg.text === 'string' ? msg.text : '';
        // The agent loop stores the attachments (UserMessage.imageRefs) — pass them through unchanged.
        services.runs
          .start(id, { text, images: msg.images as ImageAttachment[] | undefined, files: msg.files as FileAttachment[] | undefined })
          .catch(() => {});
        return;
      }
      case 'abort': {
        const id = needSession();
        if (id) services.runs.abort(id);
        return;
      }
      case 'force_stop': {
        const id = needSession();
        if (id) services.runs.forceStop(id);
        return;
      }
      case 'permission_response': {
        const id = needSession();
        if (!id) return;
        if (typeof msg.requestId !== 'string' || typeof msg.decision !== 'string') {
          replyError('Invalid "permission_response": requestId and decision are required.');
          return;
        }
        const feedback = typeof msg.feedback === 'string' ? msg.feedback : undefined;
        if (!services.runs.respondPermission(id, msg.requestId, msg.decision as PermissionDecision, feedback)) {
          replyError('That permission request is no longer pending.');
        }
        return;
      }
      case 'question_response': {
        const id = needSession();
        if (!id) return;
        if (typeof msg.requestId !== 'string' || typeof msg.answer !== 'string') {
          replyError('Invalid "question_response": requestId and answer are required.');
          return;
        }
        if (!services.runs.respondQuestion(id, msg.requestId, msg.answer)) {
          replyError('That question is no longer pending.');
        }
        return;
      }

      // ── terminals ──
      case 'terminal_create': {
        const id = needSession();
        if (!id) return;
        const session = services.store.get(id);
        if (!session) {
          replyError('Session not found.');
          return;
        }
        let cwd = session.workspace ?? os.homedir();
        if (typeof msg.cwd === 'string' && msg.cwd.trim()) {
          const requested = msg.cwd.trim();
          cwd = path.isAbsolute(requested) ? path.resolve(requested) : path.resolve(session.workspace ?? os.homedir(), requested);
        }
        const name =
          typeof msg.name === 'string' && msg.name.trim() ? msg.name.replace(/\s+/g, ' ').trim().slice(0, MAX_TERMINAL_NAME_CHARS) : undefined;
        services.terminals.create({
          sessionId: id,
          cwd,
          shell: services.getSettings().shell,
          name,
          cols: finiteNumber(msg.cols),
          rows: finiteNumber(msg.rows),
          createdBy: 'user',
        });
        return;
      }
      case 'terminal_input': {
        const id = needTerminal();
        if (!id) return;
        if (typeof msg.data !== 'string') {
          replyError('Invalid "terminal_input": data must be a string.');
          return;
        }
        if (msg.data.length > MAX_TERMINAL_INPUT_CHARS) {
          replyError('That input is too large to send to the terminal at once.');
          return;
        }
        services.terminals.write(id, msg.data);
        return;
      }
      case 'terminal_resize': {
        const id = needTerminal();
        if (!id) return;
        const cols = finiteNumber(msg.cols);
        const rows = finiteNumber(msg.rows);
        if (cols === undefined || rows === undefined) {
          replyError('Invalid "terminal_resize": cols and rows must be numbers.');
          return;
        }
        services.terminals.resize(id, cols, rows);
        return;
      }
      case 'terminal_close': {
        const id = needTerminal();
        if (!id) return;
        services.terminals.kill(id).catch((err) => replyError(`Could not close the terminal: ${errorMessage(err)}`));
        return;
      }

      // ── browser ──
      case 'browser_watch': {
        const id = needSession();
        if (!id) return;
        if (typeof msg.watching !== 'boolean') {
          replyError('Invalid "browser_watch": watching must be true or false.');
          return;
        }
        if (!clientId) return;
        services.watchBrowser(id, clientId, msg.watching);
        return;
      }
      case 'browser_navigate': {
        const id = needSession();
        if (!id) return;
        if (typeof msg.url !== 'string' || !msg.url.trim() || msg.url.length > MAX_BROWSER_URL_CHARS) {
          replyError('Invalid "browser_navigate": url must be a web address or file path.');
          return;
        }
        const base = services.store.get(id)?.workspace ?? null;
        // User-initiated from the Browser panel: no agent permission prompt.
        services.browser.navigate(id, msg.url.trim(), { base }).catch((err) => replyError(errorMessage(err)));
        return;
      }
      case 'browser_command': {
        const id = needSession();
        if (!id) return;
        const command = msg.command as BrowserCommand;
        if (typeof command !== 'string' || !BROWSER_COMMANDS.has(command)) {
          replyError('Invalid "browser_command": command must be back, forward, reload, close or screenshot.');
          return;
        }
        if (command === 'screenshot') {
          void (async () => {
            try {
              const shot = await services.browser.screenshot(id);
              const image = await saveImage({ data: shot.data, mimeType: 'image/png', source: 'browser', origin: shot.url || null });
              reply({ type: 'browser_screenshot', sessionId: id, image });
            } catch (err) {
              replyError(errorMessage(err));
            }
          })();
          return;
        }
        services.browser.command(id, command).catch((err) => replyError(errorMessage(err)));
        return;
      }
      case 'browser_input': {
        const id = needSession();
        if (!id) return;
        const event = msg.event;
        if (!isPlainObject(event) || typeof event.type !== 'string' || !BROWSER_INPUT_TYPES.has(event.type)) {
          replyError('Invalid "browser_input": event must be a mouse, wheel, key or text event.');
          return;
        }
        // Pointer moves and wheel events arrive in bursts; a failure there (e.g. the page just closed) isn't worth a toast.
        const quiet = event.type === 'wheel' || (event.type === 'mouse' && event.action === 'move');
        services.browser.input(id, event as unknown as BrowserInputEvent).catch((err) => {
          if (!quiet) replyError(errorMessage(err));
        });
        return;
      }
      default:
        reply({ type: 'error', message: `Unknown message type "${type}".` });
    }
  } catch (err) {
    replyError(errorMessage(err));
  }
}

// ───────────────────────────── feature services ─────────────────────────────

/** A router answering 503 for a feature whose service failed to start (the rest of the app keeps working). */
function unavailableRouter(prefix: string, message: string): express.Router {
  const router = express.Router();
  router.use(prefix, (_req, res) => {
    res.status(503).json({ error: message });
  });
  return router;
}

interface FeatureHandle {
  router: express.Router;
  shutdown(): Promise<void>;
  /** Train only: VRAM (GB) of the discrete GPU the training environment sees, null without one — §13.1.2 fallback builder model budget */
  getVramGb?(): Promise<number | null>;
}

function startReinforce(services: Services, training: FeatureHandle): FeatureHandle {
  try {
    const reinforce = createReinforceService({
      dataDir: services.dataDir,
      sessions: services.store,
      runs: services.runs,
      getOllama: () => services.getOllama(),
      getSettings: () => services.getSettings(),
      broadcast: (event) => services.hub.broadcast(event),
      deleteSession: (id) => services.deleteSession(id),
      // §13.1.2: a fallback builder model must fit the GPU the training environment measured (20 GB assumed without it)
      gpuMemoryGb: async () => (training.getVramGb ? await training.getVramGb() : null),
    });
    return { router: reinforce.router, shutdown: () => reinforce.shutdown() };
  } catch (err) {
    const message = `Reinforce could not start: ${errorMessage(err)}`;
    console.error(`[localclaude] ${message}`);
    return { router: unavailableRouter('/reinforce', message), shutdown: async () => {} };
  }
}

/** MCP servers from each workspace's .mcp.json (SPEC-PHASE3 §16): tool provider for Code sessions + /api/mcp. */
function startMcp(services: Services): FeatureHandle {
  try {
    const mcp = createMcpFeature({ getSettings: () => services.getSettings() });
    return { router: mcp.router, shutdown: () => mcp.shutdown() };
  } catch (err) {
    const message = `MCP support could not start: ${errorMessage(err)}`;
    console.error(`[localclaude] ${message}`);
    return { router: unavailableRouter('/mcp', message), shutdown: async () => {} };
  }
}

function startTraining(services: Services): FeatureHandle {
  try {
    const training = createTrainingService({
      dataDir: services.dataDir,
      getSettings: () => services.getSettings(),
      getOllama: () => services.getOllama(),
      broadcast: (event) => services.hub.broadcast(event),
      // Datasets read chat sessions; data collectors (SPEC-PHASE3 §10.2) create hidden builder sessions (origin kind
      // 'collector') in this store and run their turns through the run manager.
      sessions: services.store,
      runs: services.runs,
      pythonDir: pythonRootDir() ?? undefined,
    });
    return { router: training.router, shutdown: () => training.shutdown(), getVramGb: () => training.getVramGb() };
  } catch (err) {
    const message = `Train could not start: ${errorMessage(err)}`;
    console.error(`[localclaude] ${message}`);
    return { router: unavailableRouter('/training', message), shutdown: async () => {} };
  }
}

// ───────────────────────────── server ─────────────────────────────

export async function startServer(opts: StartServerOptions = {}): Promise<RunningServer> {
  const host = opts.host ?? '127.0.0.1';
  if (!LOOPBACK_BIND_HOSTS.has(host)) {
    throw new Error(
      `Refusing to listen on "${host}": Somnus AI DevTool can run commands on this machine, so it only binds to 127.0.0.1, localhost or ::1.`,
    );
  }
  const port = resolvePort(opts.port);
  // setDataDir is process-wide (the prompt builder reads getDataDir()); restore the previous value on close so
  // several servers in one process (tests) don't leak their directories into each other.
  const previousDataDirOverride = getDataDirOverride();
  if (opts.dataDir) setDataDir(opts.dataDir);
  const ownDataDirOverride = opts.dataDir ? getDataDirOverride() : null;
  const restoreDataDir = () => {
    if (ownDataDirOverride !== null && getDataDirOverride() === ownDataDirOverride) {
      restoreDataDirOverride(previousDataDirOverride);
    }
  };
  const services = new Services({ dataDir: getDataDir() });
  services.store.load();
  // The agent browser follows Settings (channel, executable, headless, viewport) live.
  services.browser.configure({ getSettings: () => services.getSettings() });

  // Train first: Reinforce sizes its fallback builder model (§13.1.2) with the training environment's GPU size.
  const training = startTraining(services);
  const reinforce = startReinforce(services, training);
  const mcp = startMcp(services);
  const shutdownFeatures = async () => {
    // Reinforce first pauses its runs (before services.close() aborts their builder sessions); Train stops jobs,
    // dataset builds, the env setup and data collectors; MCP stops the workspace servers it started.
    const results = await Promise.allSettled([reinforce.shutdown(), training.shutdown(), mcp.shutdown()]);
    for (const r of results) {
      if (r.status === 'rejected') console.error('[localclaude] error while stopping a feature service:', errorMessage(r.reason));
    }
  };

  // ───────── HTTP ─────────
  const app = express();
  app.disable('x-powered-by');
  app.use(securityHeaders);
  app.use(hostCheck);
  // Stored images: no X-LocalClaude header (plain <img src> URLs), so this is mounted ahead of the API guard.
  app.get('/api/images/:file', serveImage);
  app.get('/api/guide-media/:file', serveGuideMedia);
  app.use(
    '/api',
    apiGuard,
    express.json({ limit: '25mb' }),
    createApiRouter(services),
    createKnowledgeRouter(services),
    createSystemRouter(services),
    createLibraryRouter(services).router,
    createCleanRouter(services),
    createProvidersRouter(services),
    createDataRouter(services),
    reinforce.router,
    training.router,
    mcp.router,
    createFsRouter(),
    (req: express.Request, res: express.Response) => {
      res.status(404).json({ error: `Not found: ${req.method} ${req.originalUrl.split('?')[0]}` });
    },
  );

  const staticDir = resolveStaticDir(opts.staticDir);
  if (staticDir) {
    app.use(
      express.static(staticDir, {
        index: false,
        setHeaders(res, filePath) {
          if (/[\\/]assets[\\/]/.test(filePath)) res.setHeader('Cache-Control', 'public, max-age=31536000, immutable');
        },
      }),
    );
  }
  // SPA fallback (or the "not built" hint).
  app.use((req, res, next) => {
    if ((req.method !== 'GET' && req.method !== 'HEAD') || path.extname(req.path) || req.path.toLowerCase() === '/ws') {
      next();
      return;
    }
    if (!req.accepts('html')) {
      next();
      return;
    }
    if (!staticDir) {
      res.status(200).type('html').send(HINT_HTML);
      return;
    }
    res.setHeader('Cache-Control', 'no-cache');
    res.sendFile(path.join(staticDir, 'index.html'), (err) => {
      if (err && !res.headersSent) next(err);
    });
  });
  app.use((_req, res) => {
    res.status(404).type('text/plain').send('Not found');
  });
  app.use(errorHandler);

  const server = http.createServer(app);

  // ───────── WebSocket ─────────
  const wss = new WebSocketServer({ noServer: true, maxPayload: WS_MAX_PAYLOAD, perMessageDeflate: false });

  server.on('upgrade', (req: http.IncomingMessage, socket: Duplex, head: Buffer) => {
    socket.on('error', () => socket.destroy());
    let pathname = '';
    try {
      pathname = new URL(req.url ?? '/', 'http://127.0.0.1').pathname;
    } catch {
      pathname = '';
    }
    if (pathname !== '/ws') {
      rejectUpgrade(socket, 404, 'Not Found');
      return;
    }
    const check = checkUpgradeRequest(req);
    if (!check.ok) {
      rejectUpgrade(socket, check.status, check.message);
      return;
    }
    wss.handleUpgrade(req, socket, head, (ws) => wss.emit('connection', ws, req));
  });

  wss.on('connection', (ws: WebSocket) => {
    services.hub.add(ws);
    ws.on('error', () => {
      /* the 'close' event follows */
    });
    ws.on('message', (data) => handleClientMessage(services, ws, data as Buffer | ArrayBuffer | Buffer[]));
    services.hub.send(ws, { type: 'processes_updated', processes: safeProcessList(services) });
    try {
      services.hub.send(ws, {
        type: 'terminals_updated',
        terminals: services.terminals.list().filter((t) => ownsSession(services, t.sessionId)),
      });
    } catch {
      /* the panels also load terminals over REST */
    }
  });

  // ───────── event fan-out ─────────
  const unsubscribers: (() => void)[] = [];
  const subscribe = (what: string, attach: () => () => void) => {
    try {
      unsubscribers.push(attach());
    } catch (err) {
      console.error(`[localclaude] could not subscribe to ${what}:`, errorMessage(err));
    }
  };
  subscribe('process changes', () =>
    services.processes.onChange((processes: ProcessInfo[]) => services.hub.broadcast({ type: 'processes_updated', processes })),
  );
  subscribe('terminal output', () =>
    services.terminals.onOutput((terminalId, data) => {
      if (ownsSession(services, services.terminals.get(terminalId)?.sessionId)) {
        services.hub.broadcast({ type: 'terminal_output', terminalId, data });
      }
    }),
  );
  subscribe('terminal changes', () =>
    services.terminals.onChange((terminals) =>
      services.hub.broadcast({ type: 'terminals_updated', terminals: terminals.filter((t) => ownsSession(services, t.sessionId)) }),
    ),
  );
  subscribe('browser state', () =>
    services.browser.onState((state) => {
      if (ownsSession(services, state.sessionId)) services.hub.broadcast({ type: 'browser_state', state });
    }),
  );
  subscribe('browser console', () =>
    services.browser.onConsole((sessionId, entry) => {
      if (ownsSession(services, sessionId)) services.hub.broadcast({ type: 'browser_console', sessionId, entry });
    }),
  );
  // Screencast frames only go to the connections watching that session's live view.
  subscribe('browser frames', () =>
    services.browser.onFrame((sessionId, frame) => {
      services.hub.broadcastTo((clientId) => services.isWatchingBrowser(sessionId, clientId), {
        type: 'browser_frame',
        sessionId,
        data: frame.data,
        width: frame.width,
        height: frame.height,
      });
    }),
  );
  subscribe('client disconnects', () => services.hub.onDisconnect((clientId) => services.unwatchBrowserClient(clientId)));

  // ───────── listen ─────────
  try {
    await new Promise<void>((resolve, reject) => {
      const onError = (err: NodeJS.ErrnoException) => {
        server.off('listening', onListening);
        reject(
          err.code === 'EADDRINUSE'
            ? new Error(`Port ${port} is already in use. Is Somnus AI DevTool already running? Use --port to choose another port.`)
            : err,
        );
      };
      const onListening = () => {
        server.off('error', onError);
        resolve();
      };
      server.once('error', onError);
      server.once('listening', onListening);
      server.listen(port, host);
    });
  } catch (err) {
    for (const unsubscribe of unsubscribers) unsubscribe();
    wss.close();
    await shutdownFeatures();
    await services.close({ stopAllProcesses: false }).catch(() => {});
    restoreDataDir();
    throw err;
  }
  server.on('error', (err) => console.error('[localclaude] server error:', err));

  liveInstances++;
  services.hub.startHeartbeat();
  const address = server.address();
  const actualPort = typeof address === 'object' && address ? address.port : port;
  const url = `http://${host === '::1' ? '[::1]' : host}:${actualPort}`;
  const unregisterOwnPort = registerOwnPort(actualPort);

  let closing: Promise<void> | null = null;
  const close = (): Promise<void> => {
    if (!closing) {
      closing = (async () => {
        liveInstances = Math.max(0, liveInstances - 1);
        for (const unsubscribe of unsubscribers) unsubscribe();
        const serverClosed = new Promise<void>((resolve) => server.close(() => resolve()));
        server.closeIdleConnections();
        await shutdownFeatures();
        try {
          await services.close({ stopAllProcesses: liveInstances === 0 });
        } catch (err) {
          console.error('[localclaude] error while stopping services:', errorMessage(err));
        }
        await services.hub.closeAll();
        await new Promise<void>((resolve) => wss.close(() => resolve()));
        server.closeAllConnections();
        await serverClosed;
        restoreDataDir();
        unregisterOwnPort();
      })();
    }
    return closing;
  };

  if (opts.open) openBrowser(url);

  return { url, port: actualPort, close };
}
