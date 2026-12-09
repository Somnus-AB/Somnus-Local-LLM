// Somnus AI DevTool desktop shell (SPEC.md §12, SPEC-PHASE3.md §7.2 and §8).
//
// Shows the animated Somnus splash, makes sure the app is built and Ollama is running, starts the bundled server
// (dist/server/app.js) on 127.0.0.1 — preferring port 3737 (then 3738–3747, then any free port) so the app's origin
// stays stable between launches — and shows the web UI in a BrowserWindow. The renderer is sandboxed and only gets
// the tiny `window.localClaudeDesktop` bridge from electron/preload.cjs (native folder picker + open links in the
// default browser).

import { app, BrowserWindow, clipboard, dialog, ipcMain, Menu, session, shell } from 'electron';
import { existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { checkBuild, runNpm } from './buildCheck.mjs';
import { ensureOllama, resolveOllamaUrl } from './ollamaCheck.mjs';

const APP_NAME = 'Somnus AI DevTool';
const APP_ID = 'technology.somnus.aidevtool';
const here = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(here, '..');
const serverBundle = path.join(rootDir, 'dist', 'server', 'app.js');
const webIndex = path.join(rootDir, 'dist', 'web', 'index.html');
const preloadScript = path.join(here, 'preload.cjs');
const splashPage = path.join(here, 'splash.html');
const appIcon = path.join(here, process.platform === 'win32' ? 'icon.ico' : 'icon.png');
const BACKGROUND = '#0a0a0a';

const PREFERRED_PORTS = [3737, 3738, 3739, 3740, 3741, 3742, 3743, 3744, 3745, 3746, 3747];
/** Keep the splash up long enough for the ring animation to play out. */
const SPLASH_MIN_MS = 2800;
const LOCAL_HOSTNAMES = new Set(['127.0.0.1', 'localhost', '[::1]', '::1']);
const EXTERNAL_PROTOCOLS = new Set(['http:', 'https:', 'mailto:']);
/** Web permissions the UI may use (copy buttons, fullscreen). Everything else is refused. */
const ALLOWED_PERMISSIONS = new Set(['clipboard-read', 'clipboard-sanitized-write', 'fullscreen', 'notifications']);
const SERVER_CLOSE_TIMEOUT_MS = 10_000;

/** @type {{ url: string; port: number; close(): Promise<void> } | null} */
let server = null;
let serverClosed = false;
/** @type {string | null} port of the running server, used to recognise our own pages */
let appPort = null;
/** @type {BrowserWindow | null} */
let mainWindow = null;
/** @type {BrowserWindow | null} */
let splashWindow = null;
/** @type {Promise<void>} resolves once the splash page has loaded (its JS API is available) */
let splashLoaded = Promise.resolve();
/** @type {Promise<void> | null} */
let quitting = null;

app.setName(APP_NAME);
if (process.platform === 'win32') app.setAppUserModelId(APP_ID);

if (!app.requestSingleInstanceLock()) {
  // Another instance is already open; it gets focused through its 'second-instance' handler.
  app.quit();
} else {
  app.on('second-instance', () => focusMainWindow());

  app.on('window-all-closed', () => {
    void quitApp();
  });

  app.on('before-quit', (event) => {
    // Make sure agent runs are stopped and background process trees are killed before Electron exits.
    if (server && !serverClosed) {
      event.preventDefault();
      void quitApp();
    }
  });

  app.on('activate', () => {
    // macOS: re-create the window when the dock icon is clicked and the server is still up.
    if (server && !serverClosed && BrowserWindow.getAllWindows().length === 0) createMainWindow(true);
  });

  app.on('web-contents-created', (_event, contents) => hardenWebContents(contents));

  for (const signal of /** @type {const} */ (['SIGINT', 'SIGTERM'])) {
    process.on(signal, () => {
      void quitApp();
    });
  }

  app
    .whenReady()
    .then(startApp)
    .catch((err) => failStartup(`${APP_NAME} failed to start`, err));
}

async function startApp() {
  installPermissionHandlers();
  registerIpcHandlers();
  const splashShownAt = Date.now();
  createSplashWindow();

  // 1. Dependencies and build (rebuilds automatically after the source changed). An installed app ships its build
  // and has no sources or npm, so it never rebuilds.
  try {
    const plan = app.isPackaged ? { install: false, build: false, reason: 'Installed app' } : checkBuild(rootDir);
    if (plan.install) {
      setSplashStatus('Installing dependencies (first run)');
      await runNpm(rootDir, ['install'], onBuildLine);
    }
    if (plan.build) {
      console.log(`[Somnus] Building: ${plan.reason}`);
      setSplashStatus('Building the app');
      await runNpm(rootDir, ['run', 'build'], onBuildLine);
    }
  } catch (err) {
    await failStartup('Build failed', err, 'Run "npm run build" in the app folder to see the full output.');
    return;
  }

  // 2. Ollama (started automatically when it is local and not running).
  setSplashStatus('Checking Ollama');
  const ollamaUp = await ensureOllama(resolveOllamaUrl(), setSplashStatus).catch(() => false);
  if (!ollamaUp) {
    setSplashStatus('Ollama is not running — models unavailable');
    await delay(1800);
  }

  // 3. Local server.
  setSplashStatus('Starting server');
  if (!existsSync(serverBundle)) {
    await failStartup('The server build is missing', new Error(serverBundle), 'Run "npm run build" and start again.');
    return;
  }
  /** @type {{ startServer?: (opts: { port?: number }) => Promise<{ url: string; port: number; close(): Promise<void> }> }} */
  let serverModule;
  try {
    serverModule = await import(pathToFileURL(serverBundle).href);
  } catch (err) {
    await failStartup('Could not load the server', err, 'Try rebuilding with "npm run build".');
    return;
  }
  const startServer = serverModule.startServer;
  if (typeof startServer !== 'function') {
    await failStartup(
      'Could not load the server',
      new Error(`${serverBundle} does not export startServer()`),
      'The build looks outdated or incomplete. Run "npm run build" and try again.',
    );
    return;
  }
  try {
    server = await startServerOnPreferredPort(startServer);
  } catch (err) {
    await failStartup('Could not start the local server', err);
    return;
  }
  appPort = String(server.port);
  if (!existsSync(webIndex)) console.warn(`[Somnus] Web UI build not found at ${webIndex}. Run "npm run build".`);
  console.log(`[Somnus] Server running at ${server.url}`);

  // 4. App window, revealed when both it and the splash animation are ready.
  setSplashStatus('Opening');
  const { win, ready } = createMainWindow(false);
  await Promise.all([ready, delay(Math.max(0, SPLASH_MIN_MS - (Date.now() - splashShownAt)))]);
  await closeSplash();
  if (!win.isDestroyed()) {
    win.show();
    win.focus();
  }
}

/** @param {(opts: { port?: number }) => Promise<{ url: string; port: number; close(): Promise<void> }>} start */
async function startServerOnPreferredPort(start) {
  for (const port of PREFERRED_PORTS) {
    try {
      return await start({ port });
    } catch (err) {
      if (!isPortInUse(err)) throw err;
      console.warn(`[Somnus] Port ${port} is busy, trying the next one`);
    }
  }
  return start({ port: 0 });
}

/** @param {unknown} err */
function isPortInUse(err) {
  const e = /** @type {{ code?: unknown; message?: unknown }} */ (err ?? {});
  return e.code === 'EADDRINUSE' || /EADDRINUSE|already in use/i.test(String(e.message ?? err));
}

// ───────────────────────────── windows ─────────────────────────────

function createSplashWindow() {
  const win = new BrowserWindow({
    width: 640,
    height: 640,
    frame: false,
    resizable: false,
    maximizable: false,
    fullscreenable: false,
    show: false,
    center: true,
    title: APP_NAME,
    icon: appIcon,
    backgroundColor: '#000000',
    webPreferences: { contextIsolation: true, sandbox: true, nodeIntegration: false },
  });
  splashWindow = win;
  win.once('ready-to-show', () => {
    if (!win.isDestroyed()) win.show();
  });
  win.on('closed', () => {
    if (splashWindow === win) splashWindow = null;
    // Closing the splash before the app window exists (e.g. "Close" after a startup error) quits the app.
    if (!mainWindow) void quitApp();
  });
  splashLoaded = win
    .loadFile(splashPage)
    .then(() => undefined)
    .catch((err) => console.error('[Somnus] Splash failed to load:', err));
}

/**
 * Calls a function exposed by splash.html (`setStatus`, `finish`, `fail`).
 * @param {'setStatus' | 'finish' | 'fail'} fn
 * @param {...string} args
 */
async function splashCall(fn, ...args) {
  await splashLoaded;
  const win = splashWindow;
  if (!win || win.isDestroyed()) return;
  const call = `window.${fn} ? window.${fn}(${args.map((a) => JSON.stringify(a)).join(', ')}) : undefined`;
  try {
    await win.webContents.executeJavaScript(call, true);
  } catch {
    /* splash already gone */
  }
}

/** @param {string} text */
function setSplashStatus(text) {
  void splashCall('setStatus', text);
}

/** @param {string} line */
function onBuildLine(line) {
  console.log(`[build] ${line}`);
  if (/vite v\d/i.test(line)) setSplashStatus('Building the interface');
  else if (/build-server|dist[\\/]server/i.test(line)) setSplashStatus('Building the server');
}

async function closeSplash() {
  const win = splashWindow;
  if (!win || win.isDestroyed()) return;
  await Promise.race([splashCall('finish'), delay(900)]);
  if (!win.isDestroyed()) win.destroy();
}

/**
 * @param {boolean} showWhenReady show automatically (otherwise the caller shows it after the splash)
 * @returns {{ win: BrowserWindow; ready: Promise<void> }}
 */
function createMainWindow(showWhenReady) {
  if (!server) throw new Error('The server is not running.');
  const win = new BrowserWindow({
    width: 1440,
    height: 920,
    minWidth: 900,
    minHeight: 600,
    show: false,
    title: APP_NAME,
    icon: appIcon,
    backgroundColor: BACKGROUND,
    autoHideMenuBar: true,
    webPreferences: {
      preload: preloadScript,
      contextIsolation: true,
      sandbox: true,
      nodeIntegration: false,
      webSecurity: true,
      spellcheck: true,
    },
  });
  mainWindow = win;
  // Keep the product name in the title bar regardless of the page's <title>.
  win.on('page-title-updated', (event) => event.preventDefault());

  /** @type {() => void} */
  let markReady = () => {};
  const ready = new Promise((resolve) => {
    markReady = () => resolve(undefined);
  });
  win.once('ready-to-show', () => {
    markReady();
    if (showWhenReady && !win.isDestroyed()) win.show();
  });
  // Never leave the user without a window if the first paint is slow or the page failed to load.
  const fallback = setTimeout(() => {
    markReady();
    if (showWhenReady && !win.isDestroyed() && !win.isVisible()) win.show();
  }, 8000);

  win.on('closed', () => {
    clearTimeout(fallback);
    markReady();
    if (mainWindow === win) mainWindow = null;
  });

  win.webContents.on('did-fail-load', (_event, errorCode, errorDescription, validatedURL, isMainFrame) => {
    // -3 (ERR_ABORTED) happens on ordinary in-page navigations; ignore it.
    if (isMainFrame && errorCode !== -3) {
      console.error(`[Somnus] Failed to load ${validatedURL}: ${errorDescription} (${errorCode})`);
    }
  });

  win.loadURL(server.url).catch((err) => {
    console.error(`[Somnus] Could not open ${server?.url}:`, err);
  });
  return { win, ready };
}

function focusMainWindow() {
  const win = mainWindow ?? splashWindow ?? BrowserWindow.getAllWindows()[0];
  if (!win || win.isDestroyed()) return;
  if (win.isMinimized()) win.restore();
  if (!win.isVisible() && win !== mainWindow) win.show();
  if (win.isVisible()) win.focus();
}

/** @param {number} ms */
function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

// ───────────────────────────── URL helpers ─────────────────────────────

/** @param {string | undefined | null} url */
function parseUrl(url) {
  if (typeof url !== 'string' || url === '') return null;
  try {
    return new URL(url);
  } catch {
    return null;
  }
}

/** True for pages served by our own local server (any loopback alias, same port). @param {string | undefined | null} url */
function isAppUrl(url) {
  const u = parseUrl(url);
  if (!u || appPort === null) return false;
  return u.protocol === 'http:' && LOCAL_HOSTNAMES.has(u.hostname) && u.port === appPort;
}

/** @param {string | undefined | null} url */
function isSafeExternalUrl(url) {
  const u = parseUrl(url);
  return !!u && EXTERNAL_PROTOCOLS.has(u.protocol);
}

/** @param {string} url */
async function openExternalSafe(url) {
  if (!isSafeExternalUrl(url)) {
    console.warn(`[Somnus] Refusing to open non-web URL: ${url}`);
    return;
  }
  try {
    await shell.openExternal(url);
  } catch (err) {
    console.error(`[Somnus] Could not open ${url}:`, err);
  }
}

// ───────────────────────────── security ─────────────────────────────

/** @param {Electron.WebContents} contents */
function hardenWebContents(contents) {
  // Links with target=_blank / window.open → default browser, never a new Electron window.
  contents.setWindowOpenHandler(({ url }) => {
    void openExternalSafe(url);
    return { action: 'deny' };
  });

  // Clicking a plain link to another site must not navigate the app window away.
  contents.on('will-navigate', (event) => {
    if (isAppUrl(event.url)) return;
    event.preventDefault();
    void openExternalSafe(event.url);
  });

  contents.on('will-redirect', (event) => {
    if (event.isMainFrame && !isAppUrl(event.url)) {
      event.preventDefault();
      void openExternalSafe(event.url);
    }
  });

  contents.on('will-attach-webview', (event) => event.preventDefault());

  contents.on('context-menu', (_event, params) => showContextMenu(contents, params));
}

function installPermissionHandlers() {
  session.defaultSession.setPermissionRequestHandler((webContents, permission, callback, details) => {
    const url = details.requestingUrl || webContents.getURL();
    callback(ALLOWED_PERMISSIONS.has(permission) && isAppUrl(url));
  });
  session.defaultSession.setPermissionCheckHandler((_webContents, permission, requestingOrigin) => {
    return ALLOWED_PERMISSIONS.has(permission) && isAppUrl(requestingOrigin);
  });
}

function registerIpcHandlers() {
  ipcMain.handle('lc:pick-folder', async (event) => {
    if (!isAppUrl(event.senderFrame?.url)) throw new Error('The folder picker is only available to the app.');
    const parent = BrowserWindow.fromWebContents(event.sender);
    /** @type {Electron.OpenDialogOptions} */
    const options = {
      title: 'Choose a project folder',
      buttonLabel: 'Select folder',
      properties: ['openDirectory', 'createDirectory'],
    };
    const result = parent ? await dialog.showOpenDialog(parent, options) : await dialog.showOpenDialog(options);
    if (result.canceled || result.filePaths.length === 0) return null;
    return result.filePaths[0];
  });

  ipcMain.handle('lc:open-external', async (event, url) => {
    if (!isAppUrl(event.senderFrame?.url)) throw new Error('Opening links is only available to the app.');
    if (typeof url !== 'string' || !isSafeExternalUrl(url)) {
      throw new Error('Only http(s) and mailto links can be opened.');
    }
    await shell.openExternal(url);
  });
}

// ───────────────────────────── context menu ─────────────────────────────

/**
 * Electron has no built-in right-click menu; give text fields and selections the usual Cut/Copy/Paste.
 * @param {Electron.WebContents} contents
 * @param {Electron.ContextMenuParams} params
 */
function showContextMenu(contents, params) {
  /** @type {Electron.MenuItemConstructorOptions[]} */
  const template = [];
  const { editFlags } = params;

  if (params.isEditable && params.misspelledWord) {
    for (const suggestion of params.dictionarySuggestions.slice(0, 5)) {
      template.push({ label: suggestion, click: () => contents.replaceMisspelling(suggestion) });
    }
    template.push({
      label: 'Add to dictionary',
      click: () => contents.session.addWordToSpellCheckerDictionary(params.misspelledWord),
    });
    template.push({ type: 'separator' });
  }

  if (params.linkURL && isSafeExternalUrl(params.linkURL) && !isAppUrl(params.linkURL)) {
    const link = params.linkURL;
    template.push({ label: 'Open link in browser', click: () => void openExternalSafe(link) });
    template.push({ label: 'Copy link address', click: () => clipboard.writeText(link) });
    template.push({ type: 'separator' });
  }

  if (params.isEditable) {
    template.push(
      { role: 'undo', enabled: editFlags.canUndo },
      { role: 'redo', enabled: editFlags.canRedo },
      { type: 'separator' },
      { role: 'cut', enabled: editFlags.canCut },
      { role: 'copy', enabled: editFlags.canCopy },
      { role: 'paste', enabled: editFlags.canPaste },
      { type: 'separator' },
      { role: 'selectAll', enabled: editFlags.canSelectAll },
    );
  } else if (params.selectionText.trim() !== '') {
    template.push({ role: 'copy', enabled: editFlags.canCopy });
  }

  while (template.length > 0 && template[template.length - 1].type === 'separator') template.pop();
  if (template.length === 0) return;

  const win = BrowserWindow.fromWebContents(contents);
  Menu.buildFromTemplate(template).popup(win ? { window: win } : {});
}

// ───────────────────────────── shutdown ─────────────────────────────

async function closeServer() {
  if (!server || serverClosed) {
    serverClosed = true;
    return;
  }
  serverClosed = true;
  const running = server;
  /** @type {NodeJS.Timeout | undefined} */
  let timer;
  try {
    await Promise.race([
      running.close(),
      new Promise((_resolve, reject) => {
        timer = setTimeout(
          () => reject(new Error(`server did not close within ${SERVER_CLOSE_TIMEOUT_MS / 1000}s`)),
          SERVER_CLOSE_TIMEOUT_MS,
        );
      }),
    ]);
  } catch (err) {
    console.error('[Somnus] Error while stopping the server:', err);
  } finally {
    clearTimeout(timer);
  }
}

function quitApp() {
  if (!quitting) {
    quitting = (async () => {
      await closeServer();
      app.quit();
    })();
  }
  return quitting;
}

/**
 * Shows a startup error on the splash (it stays open until the user closes it), or a dialog if there is no splash.
 * @param {string} title
 * @param {unknown} err
 * @param {string} [hint]
 */
async function failStartup(title, err, hint) {
  console.error(`[Somnus] ${title}:`, err);
  const message = err instanceof Error ? err.message : String(err);
  const detail = [hint, message].filter(Boolean).join('\n\n');
  await closeServer();
  if (splashWindow && !splashWindow.isDestroyed()) {
    await splashCall('fail', title, detail);
    return;
  }
  try {
    dialog.showErrorBox(title, detail);
  } catch {
    // dialogs are unavailable before 'ready'; the console message above is all we can do
  }
  app.exit(1);
}
