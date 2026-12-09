import fsp from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import type { ProjectRunPlan } from '../../shared/reinforce';
import { detectApp, inspectWorkspace, scriptCommand, type WorkspaceInspection } from './suggest';

/**
 * §20 "How to run this project": works out from a project folder what it is (language / framework), how to install,
 * build, test and run it, whether it keeps running as a server (and on which URL) or runs and exits, or is a static
 * page. Pure heuristics over the files `inspectWorkspace` lists (depth 3, ≤ 400 files) plus a few entry files it reads
 * (`WorkspaceInspection.sources`) — cheap enough to run whenever a run is created, started or asked to run its project.
 */

export const EMPTY_FOLDER_SUMMARY = 'The folder is empty — nothing to run yet.';
export const MISSING_FOLDER_SUMMARY = 'The project folder does not exist yet — nothing to run.';
export const UNKNOWN_PROJECT_SUMMARY =
  'Could not tell how to run this project — no start script, Node / Python entry file, go.mod, Cargo.toml, index.html or README run command was found.';

const NPM_DEFAULT_TEST = /no test specified/i;
/** Files that don't make a folder "non-empty" (Reinforce writes .gitignore into new folders). */
const IGNORABLE_FILES = new Set(['.gitignore', '.gitattributes', '.editorconfig', 'desktop.ini', 'thumbs.db', '.ds_store']);
/** Entry files read for detection, at most this many and this many characters each. */
const MAX_SOURCE_FILES = 24;
const MAX_SOURCE_CHARS = 64 * 1024;

const NODE_ENTRY_FILES = [
  'server.js',
  'server.mjs',
  'server.cjs',
  'app.js',
  'app.mjs',
  'app.cjs',
  'index.js',
  'index.mjs',
  'index.cjs',
  'main.js',
  'main.mjs',
  'src/server.js',
  'src/server.mjs',
  'src/app.js',
  'src/index.js',
  'src/index.mjs',
  'src/main.js',
];
const NODE_TS_ENTRY_FILES = ['server.ts', 'index.ts', 'main.ts', 'app.ts', 'src/server.ts', 'src/index.ts', 'src/main.ts', 'src/app.ts'];
const PYTHON_ENTRY_FILES = [
  'app.py',
  'main.py',
  'server.py',
  'run.py',
  'api.py',
  'wsgi.py',
  'asgi.py',
  'streamlit_app.py',
  'manage.py',
  'cli.py',
  '__main__.py',
  'bot.py',
  'src/app.py',
  'src/main.py',
  'app/main.py',
  'app/app.py',
  'api/main.py',
  'backend/main.py',
  'backend/app.py',
];
const PYTHON_NOT_ENTRY = /^(setup|conftest|noxfile|fabfile|tasks)\.py$|^test_|_test\.py$/i;

/** Display names of stack parts. */
const STACK_NAMES: Record<string, string> = {
  node: 'Node',
  python: 'Python',
  go: 'Go',
  rust: 'Rust',
  static: 'Static site',
  vite: 'Vite',
  react: 'React',
  vue: 'Vue',
  svelte: 'Svelte',
  sveltekit: 'SvelteKit',
  next: 'Next.js',
  nuxt: 'Nuxt',
  astro: 'Astro',
  angular: 'Angular',
  cra: 'Create React App',
  express: 'Express',
  fastify: 'Fastify',
  koa: 'Koa',
  nestjs: 'NestJS',
  typescript: 'TypeScript',
  flask: 'Flask',
  fastapi: 'FastAPI',
  django: 'Django',
  streamlit: 'Streamlit',
  gradio: 'Gradio',
  gin: 'Gin',
  echo: 'Echo',
  fiber: 'Fiber',
  actix: 'Actix Web',
  axum: 'Axum',
  rocket: 'Rocket',
  warp: 'warp',
};

/** Readiness lines of common servers. */
const READY = {
  generic: '/listening|running (?:at|on)|started|ready|https?:\\/\\/(?:localhost|127\\.0\\.0\\.1)/i',
  flask: '/Running on/i',
  uvicorn: '/Uvicorn running on|Application startup complete/i',
  django: '/Starting development server|Quit the server/i',
  streamlit: '/You can now view|Local URL/i',
  gradio: '/Running on local URL/i',
} as const;

// ───────────────────────────── small helpers ─────────────────────────────

function normRel(p: string): string {
  return p.replace(/\\/g, '/').replace(/^\.\//, '').replace(/^\/+/, '');
}

function fileSet(ins: Pick<WorkspaceInspection, 'files'>): Map<string, string> {
  return new Map(ins.files.map((f) => [f.toLowerCase(), f]));
}

function localUrl(port: number | string): string {
  return `http://localhost:${port}`;
}

function validPort(raw: string | undefined | null): number | null {
  if (!raw) return null;
  const n = Number(raw);
  return Number.isInteger(n) && n >= 1 && n <= 65535 ? n : null;
}

/** `--port 8080`, `-p 8080`, `PORT=8080`, `--server.port 8080`, `runserver 0.0.0.0:8080`, `:8080` in a command. */
export function portFromCommand(command: string): number | null {
  const m =
    /(?:--(?:server\.)?port[= ]|\s-p\s+|\bPORT=|\$env:PORT\s*=\s*['"]?)(\d{2,5})\b/i.exec(command) ??
    /\brunserver\s+(?:[\w.]+:)?(\d{2,5})\b/i.exec(command) ??
    /(?:localhost|127\.0\.0\.1|0\.0\.0\.0):(\d{2,5})\b/i.exec(command);
  return validPort(m?.[1]);
}

/** The port a server's code listens on, when it says so (Node, Python, Go, Rust patterns). */
export function portFromCode(code: string): number | null {
  const patterns: RegExp[] = [
    /\.listen\(\s*(\d{2,5})\b/,
    /\b(?:PORT|port)\b[^\n;]{0,60}?(?:\|\||\?\?|\bor\b)\s*['"]?(\d{2,5})\b/,
    /\bget(?:env)?\(\s*['"]PORT['"]\s*,\s*['"]?(\d{2,5})\b/,
    /\b(?:server_)?port\s*[=:]\s*['"]?(\d{2,5})\b/i,
    /\(\s*\(\s*['"][^'"]*['"]\s*,\s*(\d{2,5})\s*\)/,
    /(?:ListenAndServe|\.Run|\.Listen|\.Start|bind)\(\s*\(?\s*"[^"\n]*?:(\d{2,5})"/,
    /\bbind\(\s*\(\s*"[\d.]+"\s*,\s*(\d{2,5})\s*\)/,
    /"(?:127\.0\.0\.1|0\.0\.0\.0|localhost):(\d{2,5})"/,
  ];
  for (const re of patterns) {
    const port = validPort(re.exec(code)?.[1]);
    if (port) return port;
  }
  return null;
}

const LOCAL_URL_RE = /\bhttps?:\/\/(?:127\.0\.0\.1|localhost|0\.0\.0\.0|\[::1\])(?::\d{2,5})?(?:\/[^\s`'")<>\]*]*)?/i;

/** The first local http URL in a text (0.0.0.0 → localhost), trailing punctuation removed. */
export function localUrlIn(text: string): string | null {
  const m = LOCAL_URL_RE.exec(text);
  if (!m) return null;
  return m[0].replace(/[.,;:!?]+$/, '').replace('://0.0.0.0', '://localhost');
}

/** Commands that start a long-running server (rather than a program that runs and exits). */
const SERVER_COMMAND_RE =
  /(?:^|\s)(?:(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?(?:dev|serve|start|preview)\b|vite\b|next\s+(?:dev|start)|astro\s+dev|ng\s+serve|nodemon\b|http-server\b|live-server\b|serve\s|uvicorn\b|gunicorn\b|hypercorn\b|flask\s+(?:--app\s+\S+\s+)?run\b|-m\s+flask\b|streamlit\s+run\b|manage\.py\s+runserver\b|-m\s+http\.server\b|docker(?:-compose|\s+compose)\s+up\b)/i;

export function looksLikeServerCommand(command: string): boolean {
  return SERVER_COMMAND_RE.test(command) || portFromCommand(command) !== null;
}

/** Code that starts a server (Node / Python / Go / Rust). */
const SERVER_CODE_RE =
  /\.listen\(|createServer\(|\bexpress\(\)|\bfastify\(|new\s+Koa\(|Bun\.serve\(|Deno\.serve\(|serve_forever\(|HTTPServer\(|web\.run_app\(|uvicorn\.run\(|\bapp\.run\(|ListenAndServe\(|HttpServer::new|TcpListener::bind|axum::serve|rocket::build|warp::serve/;
/** Top-level JS files that are configuration, not programs. */
const NODE_NOT_ENTRY = /(?:^|[.-])(?:config|conf|rc)\.[cm]?js$|^(?:gulpfile|gruntfile|webpack|rollup|eslint|prettier|babel|jest|vitest|vite|tailwind|postcss)\b/i;

type Draft = Omit<ProjectRunPlan, 'summary'> & {
  /** e.g. 'add a "start" script' — shown when no run command was found */
  missing?: string;
};

function draft(kind: ProjectRunPlan['kind'], stack: string[], sources: string[]): Draft {
  return { kind, stack, install: null, build: null, test: null, run: null, url: null, readyPattern: null, sources };
}

function uniq<T>(list: readonly T[]): T[] {
  return [...new Set(list)];
}

// ───────────────────────────── which files to read ─────────────────────────────

/** Entry files worth reading for detection (workspace-relative, as listed), at most {@link MAX_SOURCE_FILES}. */
export function runSourceCandidates(files: readonly string[], packageJson: WorkspaceInspection['packageJson']): string[] {
  const byLower = new Map(files.map((f) => [f.toLowerCase(), f]));
  const out: string[] = [];
  const add = (rel: string | null | undefined) => {
    if (!rel) return;
    const hit = byLower.get(normRel(rel).toLowerCase());
    if (hit && !out.includes(hit)) out.push(hit);
  };
  if (packageJson) {
    try {
      const main = (JSON.parse(packageJson.raw) as { main?: unknown }).main;
      if (typeof main === 'string') add(main);
    } catch {
      /* no main */
    }
    for (const text of Object.values(packageJson.scripts)) add(scriptEntryFile(text));
  }
  for (const f of [...NODE_ENTRY_FILES, ...NODE_TS_ENTRY_FILES]) add(f);
  for (const f of files.filter((x) => !x.includes('/') && /\.(?:m?js|cjs)$/i.test(x) && !NODE_NOT_ENTRY.test(x)).slice(0, 3)) add(f);
  for (const f of PYTHON_ENTRY_FILES) add(f);
  for (const f of files.filter((x) => !x.includes('/') && x.toLowerCase().endsWith('.py') && !PYTHON_NOT_ENTRY.test(x)).slice(0, 6)) add(f);
  for (const f of files.filter((x) => /^[^/]+\/__main__\.py$/i.test(x)).slice(0, 2)) add(f);
  add('go.mod');
  add('main.go');
  for (const f of files.filter((x) => /^cmd\/[^/]+\/main\.go$/i.test(x)).slice(0, 2)) add(f);
  add('Cargo.toml');
  add('src/main.rs');
  for (const f of files.filter((x) => /^docs?\/[^/]+\.(?:md|markdown|txt)$/i.test(x)).slice(0, 3)) add(f);
  return out.slice(0, MAX_SOURCE_FILES);
}

/** Reads the candidate files (first {@link MAX_SOURCE_CHARS} characters each; unreadable files are skipped). */
export async function readRunSources(root: string, candidates: readonly string[]): Promise<Record<string, string>> {
  const out: Record<string, string> = {};
  for (const rel of candidates) {
    try {
      const file = path.join(root, ...rel.split('/'));
      const stat = await fsp.stat(file);
      if (!stat.isFile() || stat.size > 1024 * 1024) continue;
      const handle = await fsp.open(file, 'r');
      try {
        const buf = Buffer.alloc(Math.min(stat.size, MAX_SOURCE_CHARS));
        const { bytesRead } = await handle.read(buf, 0, buf.length, 0);
        out[rel] = buf.subarray(0, bytesRead).toString('utf8').replace(/^\uFEFF/, '');
      } finally {
        await handle.close();
      }
    } catch {
      /* skip unreadable files */
    }
  }
  return out;
}

/** The JS / TS file a package script runs (`node server.js`, `nodemon src/app.js`, `tsx watch src/index.ts`). */
function scriptEntryFile(script: string): string | null {
  const m = /\b(?:node|nodemon|tsx(?:\s+watch)?|ts-node(?:-dev)?|bun(?:\s+run)?)\s+(?:--?[\w-]+(?:[= ]\S+)?\s+)*["']?([\w./\\-]+\.(?:m?js|cjs|m?ts))\b/.exec(script);
  return m ? normRel(m[1]) : null;
}

// ───────────────────────────── per stack ─────────────────────────────

function nodeFrameworks(deps: ReadonlySet<string>, scriptsText: string): string[] {
  const out: string[] = [];
  if (deps.has('next') || /\bnext\b/.test(scriptsText)) out.push('next');
  else if (deps.has('nuxt') || /\bnuxt\b/.test(scriptsText)) out.push('nuxt');
  else if (deps.has('@sveltejs/kit')) out.push('sveltekit');
  else if (deps.has('astro') || /\bastro\b/.test(scriptsText)) out.push('astro');
  else if (deps.has('@angular/core') || /\bng serve\b/.test(scriptsText)) out.push('angular');
  else if (deps.has('react-scripts')) out.push('cra');
  else if (deps.has('vite') || /\bvite\b/.test(scriptsText)) out.push('vite');
  if (!out.includes('next') && !out.includes('cra') && deps.has('react')) out.push('react');
  if (!out.includes('nuxt') && deps.has('vue')) out.push('vue');
  if (!out.includes('sveltekit') && deps.has('svelte')) out.push('svelte');
  if (deps.has('@nestjs/core')) out.push('nestjs');
  else if (deps.has('express')) out.push('express');
  else if (deps.has('fastify')) out.push('fastify');
  else if (deps.has('koa')) out.push('koa');
  return out;
}

const NODE_SERVER_DEPS = ['express', 'fastify', 'koa', '@nestjs/core', '@hapi/hapi', 'hono', 'http-server', 'live-server', 'serve', 'socket.io', 'ws'];
/** Dev servers that reload code themselves. */
export const HOT_RELOAD_STACKS = new Set(['vite', 'next', 'nuxt', 'sveltekit', 'astro', 'angular', 'cra']);

function installCommand(pm: WorkspaceInspection['packageManager']): string {
  return pm === 'yarn' ? 'yarn install' : `${pm} install`;
}

function detectNode(ins: WorkspaceInspection): Draft | null {
  const pkg = ins.packageJson;
  const src = ins.sources ?? {};
  const files = fileSet(ins);
  const find = (rel: string) => files.get(normRel(rel).toLowerCase()) ?? null;
  if (!pkg) {
    // plain Node files without a package.json: a usual entry name, else the only top-level script
    const topLevel = ins.files.filter((f) => !f.includes('/') && /\.(?:m?js|cjs)$/i.test(f) && !NODE_NOT_ENTRY.test(f));
    const entry = NODE_ENTRY_FILES.filter((f) => !f.includes('/')).map(find).find(Boolean) ?? (topLevel.length === 1 ? topLevel[0] : null);
    if (!entry) return null;
    const code = src[entry] ?? '';
    const d = draft(SERVER_CODE_RE.test(code) ? 'server' : 'cli', ['node'], [entry]);
    d.run = `node ${entry}`;
    if (d.kind === 'server') {
      const port = portFromCode(code);
      d.url = port ? localUrl(port) : null;
      d.readyPattern = d.url ? null : READY.generic;
    }
    return d;
  }
  const scripts = pkg.scripts;
  const deps = new Set(pkg.dependencies);
  const pm = ins.packageManager;
  const scriptsText = Object.values(scripts).join('\n');
  const frameworks = nodeFrameworks(deps, scriptsText);
  if (!frameworks.length && (deps.has('typescript') || find('tsconfig.json'))) frameworks.push('typescript');
  const d = draft('cli', ['node', ...frameworks], ['package.json']);
  d.install = pkg.dependencies.length ? installCommand(pm) : null;
  d.test = scripts.test && !NPM_DEFAULT_TEST.test(scripts.test) ? scriptCommand(pm, 'test') : scripts.typecheck ? scriptCommand(pm, 'typecheck') : null;
  d.build = scripts.build ? scriptCommand(pm, 'build') : null;

  const app = detectApp(ins);
  if (app) {
    return { ...d, kind: 'server', run: app.command, url: app.url, readyPattern: app.readyPattern };
  }
  const script = scripts.dev ? 'dev' : scripts.start ? 'start' : scripts.serve ? 'serve' : null;
  let entry: string | null = null;
  let scriptText = '';
  if (script) {
    scriptText = scripts[script];
    d.run = scriptCommand(pm, script);
    entry = scriptEntryFile(scriptText);
    entry = entry ? (find(entry) ?? entry) : null;
  } else {
    let main: string | null = null;
    try {
      const raw = (JSON.parse(pkg.raw) as { main?: unknown }).main;
      main = typeof raw === 'string' ? find(raw) : null;
    } catch {
      main = null;
    }
    entry = main ?? NODE_ENTRY_FILES.map(find).find(Boolean) ?? null;
    if (entry && /\.m?ts$/i.test(entry)) entry = null;
    if (entry) d.run = `node ${entry}`;
    else if (deps.has('tsx') || deps.has('ts-node')) {
      const ts = NODE_TS_ENTRY_FILES.map(find).find(Boolean) ?? null;
      if (ts) {
        entry = ts;
        d.run = `npx ${deps.has('tsx') ? 'tsx' : 'ts-node'} ${ts}`;
      }
    }
    if (!d.run) d.missing = 'add a "start" or "dev" script, or a server.js / index.js';
  }
  if (entry && src[entry] !== undefined) d.sources.push(entry);
  const code = entry ? (src[entry] ?? '') : '';
  const serverDeps = NODE_SERVER_DEPS.some((x) => deps.has(x));
  const isServer = !!d.run && (looksLikeServerCommand(scriptText) || SERVER_CODE_RE.test(code) || (serverDeps && !code));
  if (isServer) {
    d.kind = 'server';
    const port = portFromCommand(scriptText) ?? (code ? portFromCode(code) : null);
    d.url = port ? localUrl(port) : null;
    d.readyPattern = d.url ? null : READY.generic;
  }
  return d;
}

function pyModule(rel: string): { module: string; appDir: string | null } {
  const noExt = rel.replace(/\.py$/i, '');
  if (noExt.startsWith('src/')) return { module: noExt.slice(4).replace(/\//g, '.'), appDir: 'src' };
  return { module: noExt.replace(/\//g, '.'), appDir: null };
}

function hasPythonTests(ins: WorkspaceInspection): boolean {
  return (
    ins.files.some((f) => /(^|\/)(test_[^/]+|[^/]+_test)\.py$/i.test(f)) ||
    /pytest/i.test(`${ins.pyproject ?? ''}\n${ins.requirements ?? ''}`)
  );
}

function detectPython(ins: WorkspaceInspection): Draft | null {
  const src = ins.sources ?? {};
  const files = fileSet(ins);
  const find = (rel: string) => files.get(rel.toLowerCase()) ?? null;
  const pyFiles = ins.files.filter((f) => f.toLowerCase().endsWith('.py'));
  const setupPy = find('setup.py');
  if (!pyFiles.length && ins.requirements === null && ins.pyproject === null && !find('Pipfile')) return null;
  const sources: string[] = [];
  if (ins.requirements !== null) sources.push(find('requirements.txt') ?? 'requirements.txt');
  if (ins.pyproject !== null) sources.push(find('pyproject.toml') ?? 'pyproject.toml');
  const d = draft('cli', ['python'], sources);
  if (ins.requirements !== null) d.install = 'python -m pip install -r requirements.txt';
  else if ((ins.pyproject !== null && /^\s*\[(?:project|tool\.poetry)\]/m.test(ins.pyproject)) || setupPy) d.install = 'python -m pip install -e .';
  d.test = hasPythonTests(ins) ? 'python -m pytest -q' : null;

  const manage = find('manage.py');
  if (manage) {
    d.kind = 'server';
    d.stack.push('django');
    d.sources.push(manage);
    d.run = 'python manage.py runserver';
    d.url = localUrl(8000);
    d.readyPattern = READY.django;
    return d;
  }

  const candidates = uniq([
    ...PYTHON_ENTRY_FILES.map(find).filter((f): f is string => !!f),
    ...pyFiles.filter((f) => !f.includes('/') && !PYTHON_NOT_ENTRY.test(f)),
  ]).filter((f) => src[f] !== undefined);
  const imports = (code: string, name: string) => new RegExp(`^\\s*(?:import\\s+${name}\\b|from\\s+${name}(?:\\.[\\w.]+)?\\s+import\\b)`, 'm').test(code);
  const mainGuard = (code: string) => /if\s+__name__\s*==\s*['"]__main__['"]/.test(code);
  const use = (entry: string) => {
    if (!d.sources.includes(entry)) d.sources.push(entry);
  };

  // Streamlit
  const streamlit = candidates.find((f) => imports(src[f], 'streamlit'));
  if (streamlit) {
    use(streamlit);
    d.kind = 'server';
    d.stack.push('streamlit');
    d.run = `python -m streamlit run ${streamlit} --server.headless true`;
    d.url = localUrl(8501);
    d.readyPattern = READY.streamlit;
    return d;
  }
  // FastAPI
  const fastapi = candidates.find((f) => imports(src[f], 'fastapi') && /\bFastAPI\(/.test(src[f]));
  if (fastapi) {
    use(fastapi);
    const code = src[fastapi];
    d.kind = 'server';
    d.stack.push('fastapi');
    const runCall = /uvicorn\.run\(([^)]*)\)/.exec(code);
    if (runCall && mainGuard(code)) {
      d.run = `python ${fastapi}`;
      d.url = localUrl(validPort(/\bport\s*=\s*(\d{2,5})/.exec(runCall[1])?.[1]) ?? 8000);
    } else {
      const variable = /^(\w+)\s*(?::\s*\w+\s*)?=\s*FastAPI\(/m.exec(code)?.[1] ?? 'app';
      const { module, appDir } = pyModule(fastapi);
      d.run = `python -m uvicorn ${module}:${variable}${appDir ? ` --app-dir ${appDir}` : ''} --port 8000`;
      d.url = localUrl(8000);
    }
    d.readyPattern = READY.uvicorn;
    return d;
  }
  // Flask
  const flask = candidates.find((f) => imports(src[f], 'flask'));
  if (flask) {
    use(flask);
    const code = src[flask];
    d.kind = 'server';
    d.stack.push('flask');
    const runCall = /\.run\(([^)]*)\)/.exec(code);
    if (runCall) {
      d.run = `python ${flask}`;
      d.url = localUrl(validPort(/\bport\s*=\s*(\d{2,5})/.exec(runCall[1])?.[1]) ?? portFromCode(code) ?? 5000);
    } else {
      const { module, appDir } = pyModule(flask);
      d.run = appDir ? `python -m flask --app ${appDir}/${module.replace(/\./g, '/')} run --port 5000` : `python -m flask --app ${module} run --port 5000`;
      d.url = localUrl(5000);
    }
    d.readyPattern = READY.flask;
    return d;
  }
  // Gradio
  const gradio = candidates.find((f) => imports(src[f], 'gradio') && /\.launch\(/.test(src[f]));
  if (gradio) {
    use(gradio);
    d.kind = 'server';
    d.stack.push('gradio');
    d.run = `python ${gradio}`;
    d.url = localUrl(validPort(/server_port\s*=\s*(\d{2,5})/.exec(src[gradio])?.[1]) ?? 7860);
    d.readyPattern = READY.gradio;
    return d;
  }
  // other HTTP servers (http.server, aiohttp, socketserver, …)
  const server = candidates.find((f) => /serve_forever\(|HTTPServer\(|web\.run_app\(|uvicorn\.run\(|\bapp\.run\(/.test(src[f]));
  if (server) {
    use(server);
    d.kind = 'server';
    d.run = `python ${server}`;
    const port = portFromCode(src[server]);
    d.url = port ? localUrl(port) : null;
    d.readyPattern = d.url ? null : READY.generic;
    return d;
  }
  // plain programs
  const packageMain = ins.files.find((f) => /^[^/]+\/__main__\.py$/i.test(f) && !f.toLowerCase().startsWith('tests/'));
  const script =
    ['main.py', 'app.py', 'cli.py', 'run.py', '__main__.py', 'bot.py', 'src/main.py'].map(find).find(Boolean) ??
    (() => {
      const top = pyFiles.filter((f) => !f.includes('/') && !PYTHON_NOT_ENTRY.test(f));
      return top.length === 1 ? top[0] : null;
    })();
  if (script) {
    use(script);
    d.run = `python ${script}`;
  } else if (packageMain) {
    use(packageMain);
    d.run = `python -m ${packageMain.split('/')[0]}`;
  } else {
    d.missing = 'add a main.py (or app.py) entry file';
  }
  return d;
}

function detectGo(ins: WorkspaceInspection): Draft | null {
  const files = fileSet(ins);
  const goMod = files.get('go.mod');
  if (!goMod) return null;
  const src = ins.sources ?? {};
  const modText = (src[goMod] ?? '').toLowerCase();
  const d = draft('cli', ['go'], [goMod]);
  if (/gin-gonic\/gin/.test(modText)) d.stack.push('gin');
  else if (/labstack\/echo/.test(modText)) d.stack.push('echo');
  else if (/gofiber\/fiber/.test(modText)) d.stack.push('fiber');
  d.test = 'go test ./...';
  d.build = 'go build ./...';
  const rootMain = files.get('main.go') ?? null;
  const cmdMain = ins.files.find((f) => /^cmd\/[^/]+\/main\.go$/i.test(f)) ?? null;
  const rootGo = ins.files.some((f) => !f.includes('/') && f.toLowerCase().endsWith('.go'));
  const mainFile = rootMain ?? cmdMain;
  d.run = rootMain || rootGo || !cmdMain ? 'go run .' : `go run ./${cmdMain.split('/').slice(0, 2).join('/')}`;
  const code = mainFile ? (src[mainFile] ?? '') : '';
  if (mainFile && src[mainFile] !== undefined) d.sources.push(mainFile);
  if (SERVER_CODE_RE.test(code) || d.stack.length > 1) {
    d.kind = 'server';
    const port = portFromCode(code) ?? (d.stack.length > 1 && /\.Run\(\s*\)/.test(code) ? 8080 : null);
    d.url = port ? localUrl(port) : null;
    d.readyPattern = d.url ? null : READY.generic;
  }
  return d;
}

function detectRust(ins: WorkspaceInspection): Draft | null {
  const files = fileSet(ins);
  const cargo = files.get('cargo.toml');
  if (!cargo) return null;
  const src = ins.sources ?? {};
  const toml = (src[cargo] ?? '').toLowerCase();
  const d = draft('cli', ['rust'], [cargo]);
  const fw = /^\s*actix-web\s*=/m.test(toml) ? 'actix' : /^\s*axum\s*=/m.test(toml) ? 'axum' : /^\s*rocket\s*=/m.test(toml) ? 'rocket' : /^\s*warp\s*=/m.test(toml) ? 'warp' : null;
  if (fw) d.stack.push(fw);
  d.run = 'cargo run';
  d.test = 'cargo test';
  d.build = 'cargo build';
  const main = files.get('src/main.rs') ?? null;
  const code = main ? (src[main] ?? '') : '';
  if (main && src[main] !== undefined) d.sources.push(main);
  if (fw || SERVER_CODE_RE.test(code)) {
    d.kind = 'server';
    const port = portFromCode(code) ?? (fw === 'rocket' ? 8000 : null);
    d.url = port ? localUrl(port) : null;
    d.readyPattern = d.url ? null : READY.generic;
  }
  return d;
}

function detectStatic(ins: WorkspaceInspection): Draft | null {
  if (!ins.indexHtml) return null;
  const d = draft('static', ['static'], [ins.indexHtml]);
  d.url = pathToFileURL(path.join(ins.workspace, ...ins.indexHtml.split('/'))).href;
  return d;
}

// ───────────────────────────── README / docs fallback ─────────────────────────────

/** Commands that run a project, as they appear in READMEs. */
const README_RUN_RE =
  /^(?:(?:npm|pnpm|bun)\s+(?:start|run\s+(?:dev|start|serve|preview)\b|dev\b)|yarn\s+(?:start|dev|serve|run\s+(?:dev|start|serve))\b|node\s+["']?[\w./\\-]+\.(?:m?js|cjs)\b|npx\s+(?:tsx|ts-node|vite|serve|http-server)\b|python3?\s+(?:-m\s+[\w.]+|["']?[\w./\\-]+\.py\b)|py\s+(?:-3\s+)?["']?[\w./\\-]+\.py\b|uvicorn\s+\S+|flask\s+(?:--app\s+\S+\s+)?run\b|streamlit\s+run\s+\S+|go\s+run\s+\S+|cargo\s+run\b|deno\s+(?:task|run)\s+\S+|dotnet\s+run\b|docker(?:-compose|\s+compose)\s+up\b)/i;
/** Commands that set up or check rather than run. */
const README_NOT_RUN_RE = /\b(?:install|test|tests|pytest|build|lint|format|typecheck|check|ci|clean|migrate|seed|deploy|publish|setup|venv|pip|--version|--help)\b/i;
const RUN_HEADING_RE = /\b(?:run|running|start|starting|usage|launch|quick\s*start|getting\s+started|serve|develop|development|how\s+to\s+use)\b/i;
const START_WORD_RE = /\b(?:start|starts|run|runs|launch|serve|boot|open)\b/i;

function cleanCommand(line: string): string {
  return line
    .trim()
    .replace(/^(?:\$|>|PS[^>]*>|C:\\[^>]*>)\s*/i, '')
    .replace(/\s+#.*$/, '')
    .trim();
}

interface ReadmeHit {
  command: string;
  score: number;
  url: string | null;
}

/** The run command a README / doc documents (fenced blocks, inline `code` on "run"/"start" lines, lines under a run heading). */
export function readmeRunCommand(text: string): { command: string; url: string | null } | null {
  const lines = text.split(/\r?\n/);
  const hits: ReadmeHit[] = [];
  let heading = '';
  let inFence = false;
  let fenceUnderRun = false;
  let prevText = '';
  const near = (i: number) => localUrlIn(lines.slice(i, i + 6).join('\n'));
  const consider = (raw: string, score: number, i: number) => {
    const command = cleanCommand(raw);
    if (!command || command.length > 200 || !README_RUN_RE.test(command) || README_NOT_RUN_RE.test(command)) return;
    hits.push({ command, score, url: near(i) });
  };
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const fence = /^\s*(```|~~~)/.test(line);
    if (fence) {
      inFence = !inFence;
      if (inFence) fenceUnderRun = RUN_HEADING_RE.test(heading) || START_WORD_RE.test(prevText);
      continue;
    }
    if (inFence) {
      consider(line, fenceUnderRun ? 3 : 1, i);
      continue;
    }
    const h = /^\s{0,3}#{1,6}\s+(.*)$/.exec(line);
    if (h) {
      heading = h[1];
      continue;
    }
    for (const m of line.matchAll(/`([^`\n]{2,200})`/g)) {
      const before = line.slice(0, m.index ?? 0);
      const score = START_WORD_RE.test(before) ? 2 : RUN_HEADING_RE.test(heading) ? 2 : 0;
      consider(m[1], score, i);
    }
    if (/^\s{4,}\S/.test(line) && RUN_HEADING_RE.test(heading)) consider(line, 2, i);
    if (line.trim()) prevText = line;
  }
  if (!hits.length) return null;
  const best = hits.reduce((a, b) => (b.score > a.score ? b : a));
  return { command: best.command, url: best.url ?? localUrlIn(text) };
}

function detectReadme(ins: WorkspaceInspection): Draft | null {
  const docs: { name: string; text: string }[] = [];
  if (ins.readme) docs.push({ name: ins.files.find((f) => /^readme(\.md|\.txt)?$/i.test(f)) ?? 'README.md', text: ins.readme });
  for (const [rel, text] of Object.entries(ins.sources ?? {})) {
    if (/^docs?\/[^/]+\.(?:md|markdown|txt)$/i.test(rel)) docs.push({ name: rel, text });
  }
  for (const doc of docs) {
    const hit = readmeRunCommand(doc.text);
    if (!hit) continue;
    const server = looksLikeServerCommand(hit.command) || !!hit.url;
    const stack = /^(?:npm|pnpm|yarn|bun|node|npx)\b/i.test(hit.command)
      ? ['node']
      : /^(?:python3?|py|uvicorn|flask|streamlit)\b/i.test(hit.command)
        ? ['python']
        : /^go\b/i.test(hit.command)
          ? ['go']
          : /^cargo\b/i.test(hit.command)
            ? ['rust']
            : [];
    const d = draft(server ? 'server' : 'cli', stack, [doc.name]);
    d.run = hit.command;
    if (server) {
      const port = portFromCommand(hit.command);
      d.url = hit.url ?? (port ? localUrl(port) : null);
      d.readyPattern = d.url ? null : READY.generic;
    }
    return d;
  }
  return null;
}

// ───────────────────────────── the plan ─────────────────────────────

function stackLabel(stack: readonly string[]): string {
  if (!stack.length) return 'Project';
  const [base, ...rest] = stack;
  const name = STACK_NAMES[base] ?? base.charAt(0).toUpperCase() + base.slice(1);
  const parts = rest.map((s) => STACK_NAMES[s] ?? s);
  return parts.length ? `${name} (${parts.join(' + ')})` : name;
}

/** One plain line, e.g. "Python (Flask) · run `python app.py` → http://localhost:5000 · tests `python -m pytest -q`". */
export function summarizePlan(plan: Omit<ProjectRunPlan, 'summary'> & { missing?: string }): string {
  if (plan.kind === 'static') return `Static site · open \`${plan.sources[0] ?? 'index.html'}\` in the browser${plan.url ? ` → ${plan.url}` : ''}`;
  if (plan.kind === 'unknown' && !plan.run && !plan.stack.length) return UNKNOWN_PROJECT_SUMMARY;
  const parts = [stackLabel(plan.stack)];
  if (plan.run) parts.push(`run \`${plan.run}\`${plan.url ? ` → ${plan.url}` : plan.kind === 'cli' ? ' (runs and exits)' : ''}`);
  else parts.push(`no run command found${plan.missing ? ` — ${plan.missing}` : ''}`);
  if (plan.test) parts.push(`tests \`${plan.test}\``);
  if (plan.build) parts.push(`build \`${plan.build}\``);
  if (plan.install) parts.push(`install \`${plan.install}\``);
  return parts.join(' · ');
}

function finish(d: Draft): ProjectRunPlan {
  const { missing, ...rest } = d;
  const plan: ProjectRunPlan = { ...rest, stack: uniq(rest.stack), sources: uniq(rest.sources), summary: '' };
  plan.summary = summarizePlan({ ...plan, missing });
  return plan;
}

export function emptyPlan(summary: string = EMPTY_FOLDER_SUMMARY): ProjectRunPlan {
  return { kind: 'unknown', stack: [], install: null, build: null, test: null, run: null, url: null, readyPattern: null, sources: [], summary };
}

/** True when the folder has nothing but bookkeeping files. */
export function isEmptyInspection(ins: Pick<WorkspaceInspection, 'files'>): boolean {
  return !ins.files.some((f) => f.includes('/') || !IGNORABLE_FILES.has(f.toLowerCase()));
}

/** The run plan for an inspected folder (sync; uses `ins.sources` for the entry files). */
export function planFromInspection(ins: WorkspaceInspection): ProjectRunPlan {
  if (isEmptyInspection(ins)) return emptyPlan();
  const stacks = [detectNode(ins), detectPython(ins), detectGo(ins), detectRust(ins)].filter((d): d is Draft => d !== null);
  const runnable = stacks.find((d) => d.run);
  if (runnable) return finish(runnable);
  const readme = detectReadme(ins);
  const primary = stacks[0] ?? null;
  if (readme) {
    if (!primary) return finish(readme);
    // the stack's install / test / build, the README's way of running it
    return finish({
      ...primary,
      kind: readme.kind,
      run: readme.run,
      url: readme.url,
      readyPattern: readme.readyPattern,
      sources: [...primary.sources, ...readme.sources],
      missing: undefined,
    });
  }
  const page = detectStatic(ins);
  if (page && (!ins.packageJson || !primary?.run)) return finish(page);
  if (primary) return finish(primary);
  return emptyPlan(UNKNOWN_PROJECT_SUMMARY);
}

/** §20: detects how to run the project in `workspace` (never throws; a missing folder gives an 'unknown' plan). */
export async function detectProject(workspace: string): Promise<ProjectRunPlan> {
  const root = path.resolve(workspace);
  try {
    if (!(await fsp.stat(root)).isDirectory()) return emptyPlan(MISSING_FOLDER_SUMMARY);
  } catch {
    return emptyPlan(MISSING_FOLDER_SUMMARY);
  }
  return planFromInspection(await inspectWorkspace(root));
}

// ───────────────────────────── NEW FOLDER ─────────────────────────────

/** Words left out at the start of a goal when it names a new folder ("Build a todo app" → "todo-app"). */
const SLUG_LEADING_WORDS = new Set([
  'please',
  'i',
  'we',
  'want',
  'need',
  'would',
  'like',
  'to',
  'can',
  'you',
  'build',
  'create',
  'make',
  'write',
  'develop',
  'implement',
  'code',
  'design',
  'me',
  'us',
  'a',
  'an',
  'the',
  'new',
  'simple',
  'small',
]);

/** Letters NFKD does not split into a base letter + accent. */
const SLUG_LETTERS: Record<string, string> = { ß: 'ss', æ: 'ae', ø: 'o', œ: 'oe', đ: 'd', ð: 'd', ł: 'l', þ: 'th' };

/** Folder name from free text: ASCII, lower case, words joined with "-", ≤ `max` characters ('' when nothing is left). */
export function folderSlug(text: string, max = 40): string {
  const ascii = text
    .toLowerCase()
    .replace(/[ßæøœđðłþ]/g, (c) => SLUG_LETTERS[c] ?? '')
    .normalize('NFKD')
    .replace(/[̀-ͯ]/g, '');
  let slug = ascii.replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '');
  if (slug.length > max) {
    slug = slug.slice(0, max);
    const cut = slug.lastIndexOf('-');
    if (cut >= Math.min(12, max - 1)) slug = slug.slice(0, cut);
    slug = slug.replace(/-+$/, '');
  }
  if (/^(?:con|prn|aux|nul|com\d|lpt\d)$/.test(slug)) slug = `${slug}-project`;
  return slug;
}

/** Folder name from a goal: its first line without "Build a …" style lead words, at most 5 words. */
export function goalFolderSlug(goal: string, max = 40): string {
  const line = goal.split(/\r?\n/).map((l) => l.trim()).find(Boolean) ?? '';
  const words = folderSlug(line, 400).split('-').filter(Boolean);
  let start = 0;
  while (start < words.length - 1 && start < 6 && SLUG_LEADING_WORDS.has(words[start])) start++;
  return folderSlug(words.slice(start, start + 5).join(' '), max);
}

function strOrNull(v: unknown, max = 4000): string | null {
  return typeof v === 'string' && v.trim() ? v.trim().slice(0, max) : null;
}

/** A stored / received run plan, validated (null when unusable) — for persisting `ReinforceRun.runPlan`. */
export function sanitizeRunPlan(raw: unknown): ProjectRunPlan | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const v = raw as Record<string, unknown>;
  const kind = v.kind === 'server' || v.kind === 'cli' || v.kind === 'static' || v.kind === 'unknown' ? v.kind : null;
  const summary = strOrNull(v.summary, 2000);
  if (!kind || !summary) return null;
  const list = (x: unknown) => (Array.isArray(x) ? x.filter((s): s is string => typeof s === 'string' && s.trim() !== '').slice(0, 20).map((s) => s.slice(0, 500)) : []);
  return {
    kind,
    stack: list(v.stack),
    install: strOrNull(v.install),
    build: strOrNull(v.build),
    test: strOrNull(v.test),
    run: strOrNull(v.run),
    url: strOrNull(v.url, 2000),
    readyPattern: strOrNull(v.readyPattern, 500),
    sources: list(v.sources),
    summary,
  };
}

/** Same plan (field by field). */
export function samePlan(a: ProjectRunPlan | null | undefined, b: ProjectRunPlan | null | undefined): boolean {
  if (!a || !b) return !a && !b;
  return JSON.stringify(a) === JSON.stringify(b);
}
