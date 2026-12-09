import fs from 'node:fs';
import http from 'node:http';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import express from 'express';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { GlobalSettings, ReinforceRun, ServerEvent, SessionRuntimeState } from '../../src/shared/protocol';
import type { ProjectRunPlan, ProjectRunResult } from '../../src/shared/reinforce';
import type { OllamaClient } from '../../src/server/ollama/types';
import { defaultSettings } from '../../src/server/config';
import { errorHandler } from '../../src/server/security';
import { SessionStore } from '../../src/server/sessions/store';
import { getToolsForSession } from '../../src/server/tools/index';
import { processManager } from '../../src/server/tools/processes';
import type { ToolContext } from '../../src/server/tools/types';
import { buildRunBrief, operatorInstructions } from '../../src/server/reinforce/operator';
import { createReinforceRouter } from '../../src/server/reinforce/router';
import { formatProjectRunResult } from '../../src/server/reinforce/runControlTools';
import { ReinforceService, isProjectAppSpec } from '../../src/server/reinforce/service';

/**
 * §20 "how to run this project" + "run it": GET run-plan, POST run-project (once / background / static / nothing to
 * run / refused while a GOAL run builds), POST new-folder (slug, uniqueness, confinement to an injected root) and the
 * operator's run_project tool. Background runs start a real tiny Node server on a free port in 4100–4999 through the
 * real environment manager; it is stopped by its PID tree afterwards.
 */

type LiveFactory = ConstructorParameters<typeof ReinforceService>[1];

let tmp: string;
let ws: string;
let dataDir: string;
let projectsRoot: string;
let settings: GlobalSettings;
let sessions: SessionStore;
let events: ServerEvent[];
let service: ReinforceService | null;
let server: http.Server | null;
let base: string;
const extraServers: http.Server[] = [];

const fakeLive: LiveFactory = () =>
  ({
    recover: (run: ReinforceRun) => ({ ...run, status: 'paused' as const, phase: 'paused' as const }),
    shutdown: async () => undefined,
    isActive: () => false,
  }) as unknown as ReturnType<LiveFactory>;

const idle = (sessionId: string): SessionRuntimeState => ({
  sessionId,
  running: false,
  status: 'idle',
  statusDetail: null,
  pendingPermission: null,
  pendingQuestion: null,
  startedAt: null,
});

async function startApp(): Promise<void> {
  const ollama = {
    baseUrl: 'http://fake',
    version: async () => '0',
    listModels: async () => [],
    getModel: async () => null,
    chatStream: async function* () {},
    chat: async () => {
      throw new Error('offline');
    },
  } as unknown as OllamaClient;
  service = new ReinforceService(
    {
      dataDir,
      sessions,
      runs: {
        runAndWait: async () => ({ reason: 'completed' }),
        abort: () => false,
        forceStop: () => false,
        isRunning: () => false,
        getState: idle,
      },
      getOllama: () => ollama,
      getSettings: () => settings,
      broadcast: (e) => events.push(e),
      deleteSession: async (id) => sessions.delete(id),
      processes: {
        start: () => {
          throw new Error('unused');
        },
        get: () => undefined,
        waitFor: async () => 'exited',
        waitForQuiet: async () => 'exited',
        readOutput: () => '',
        stop: async () => undefined,
        stopAllForSession: async () => undefined,
      },
      browser: null,
      vision: null,
      guardCommand: async (command) => (/stop-process|taskkill/i.test(command) ? 'Blocked: it could kill Somnus AI DevTool.' : null),
      broadcastIntervalMs: 5,
      saveDebounceMs: 5,
      projectsRoot,
      projectRunTimeoutMs: 20_000,
      projectReadyTimeoutSeconds: 20,
    },
    fakeLive,
  );
  service.load();
  await service.toolsReady;
  const app = express();
  app.use('/api', express.json(), createReinforceRouter(service), (_req: express.Request, res: express.Response) => {
    res.status(404).json({ error: 'Not found' });
  });
  app.use(errorHandler);
  server = http.createServer(app);
  await new Promise<void>((resolve) => server!.listen(0, '127.0.0.1', resolve));
  base = `http://127.0.0.1:${(server!.address() as { port: number }).port}/api`;
}

async function api<T = unknown>(method: string, url: string, body?: unknown): Promise<{ status: number; body: T }> {
  const res = await fetch(`${base}${url}`, {
    method,
    headers: body === undefined ? {} : { 'content-type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const text = await res.text();
  return { status: res.status, body: (text ? JSON.parse(text) : null) as T };
}

async function until(fn: () => boolean, timeoutMs = 5000): Promise<void> {
  const started = Date.now();
  while (!fn()) {
    if (Date.now() - started > timeoutMs) throw new Error('condition not met in time');
    await new Promise((r) => setTimeout(r, 10));
  }
}

/** A free port in 4100–4999 (never the app's 3737–3747, 5173 or 8787). */
async function freePort(): Promise<number> {
  for (let i = 0; i < 50; i++) {
    const port = 4100 + Math.floor(Math.random() * 900);
    const ok = await new Promise<boolean>((resolve) => {
      const probe = net.createServer();
      probe.once('error', () => resolve(false));
      probe.listen(port, () => probe.close(() => resolve(true)));
    });
    if (ok) return port;
  }
  throw new Error('no free port in 4100–4999');
}

async function portAnswers(port: number): Promise<boolean> {
  try {
    const res = await fetch(`http://localhost:${port}/`, { signal: AbortSignal.timeout(1500) });
    await res.body?.cancel();
    return true;
  } catch {
    return false;
  }
}

function write(rel: string, text: string): void {
  const file = path.join(ws, ...rel.split('/'));
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, text);
}

async function createRun(config: Record<string, unknown> = {}): Promise<ReinforceRun> {
  const res = await api<ReinforceRun>('POST', '/reinforce', { config: { goal: 'Build a greeting app', workspace: ws, checks: [], ...config } });
  expect(res.status).toBe(200);
  return res.body;
}

function threadEvents(runId: string): string[] {
  return (service!.get(runId).thread ?? []).flatMap((e) => (e.kind === 'event' ? [`${e.event}: ${e.text}`] : []));
}

function toolContext(sessionId: string): ToolContext {
  return {
    sessionId,
    workspace: ws,
    signal: new AbortController().signal,
    settings,
    onOutput: () => undefined,
    askUser: async () => '',
    setTodos: () => undefined,
    maxOutputChars: 40_000,
  };
}

beforeEach(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-rf-runproj-'));
  ws = path.join(tmp, 'project');
  dataDir = path.join(tmp, 'data');
  projectsRoot = path.join(tmp, 'Somnus Projects');
  fs.mkdirSync(ws);
  fs.mkdirSync(dataDir);
  settings = { ...defaultSettings(), defaultCodeModel: 'coder:latest' };
  sessions = new SessionStore(dataDir, { debounceMs: 5 });
  sessions.load();
  events = [];
  service = null;
  server = null;
});

afterEach(async () => {
  if (server) await new Promise<void>((resolve) => server!.close(() => resolve()));
  for (const s of extraServers.splice(0)) await new Promise<void>((resolve) => s.close(() => resolve()));
  if (service) await service.shutdown();
  for (const s of sessions.list({ includeChildren: true })) {
    if (processManager.list(s.id).some((p) => p.status === 'running')) await processManager.stopAllForSession(s.id);
  }
  await sessions.close();
  fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
});

describe('run plan', () => {
  it('is detected when the run is created, on GET run-plan and when the folder changes', async () => {
    write('main.py', "print('hello')\n");
    await startApp();
    const run = await createRun();
    expect(run.runPlan).toMatchObject({ kind: 'cli', run: 'python main.py', stack: ['python'] });

    write('app.py', "from flask import Flask\napp = Flask(__name__)\nif __name__ == '__main__':\n    app.run(port=5055)\n");
    const plan = await api<ProjectRunPlan>('GET', `/reinforce/${run.id}/run-plan`);
    expect(plan.status).toBe(200);
    expect(plan.body).toMatchObject({ kind: 'server', run: 'python app.py', url: 'http://localhost:5055', stack: ['python', 'flask'] });
    expect(service!.get(run.id).runPlan?.summary).toBe(plan.body.summary);

    // the operator brief shows it
    const brief = buildRunBrief(service!.get(run.id), { states: [] });
    expect(brief).toContain(`How to run (detected): ${plan.body.summary}`);
    expect(operatorInstructions(service!.get(run.id))).toContain('call `run_project`');

    const other = path.join(tmp, 'site');
    fs.mkdirSync(other);
    fs.writeFileSync(path.join(other, 'index.html'), '<h1>Hi</h1>');
    const patched = await api<ReinforceRun>('PATCH', `/reinforce/${run.id}`, { config: { workspace: other } });
    expect(patched.status).toBe(200);
    await until(() => service!.get(run.id).runPlan?.kind === 'static');
    expect(service!.get(run.id).runPlan?.url).toBe(pathToFileURL(path.join(other, 'index.html')).href);

    expect((await api('GET', '/reinforce/0123456789abcdef/run-plan')).status).toBe(404);
  });
});

describe('run project', () => {
  it('once: runs a program that exits and returns its exit code and output', async () => {
    write('hello.mjs', "console.log('hello from the project');\n");
    await startApp();
    const run = await createRun();
    const res = await api<ProjectRunResult>('POST', `/reinforce/${run.id}/run-project`, {});
    expect(res.status).toBe(200);
    expect(res.body).toMatchObject({ ok: true, url: null, processId: null, plan: { kind: 'cli', run: 'node hello.mjs' } });
    expect(res.body.detail).toContain('exited with code 0');
    expect(res.body.output).toContain('hello from the project');
    expect(threadEvents(run.id)).toContain('phase: Ran the project: `node hello.mjs` → exit code 0');

    // a failing program and a command override
    const failed = await api<ProjectRunResult>('POST', `/reinforce/${run.id}/run-project`, { mode: 'once', command: 'node -e "console.log(\'boom here\'); process.exit(3)"' });
    expect(failed.body.ok).toBe(false);
    expect(failed.body.detail).toContain('exited with code 3');
    expect(threadEvents(run.id).at(-1)).toMatch(/^error: Ran the project: .* exited with code 3: boom here$/);

    // the command guard applies
    const blocked = await api<ProjectRunResult>('POST', `/reinforce/${run.id}/run-project`, { command: 'Stop-Process -Name node' });
    expect(blocked.body).toMatchObject({ ok: false });
    expect(blocked.body.detail).toContain('Blocked');

    // validation
    expect((await api('POST', `/reinforce/${run.id}/run-project`, { mode: 'forever' })).status).toBe(400);
    expect((await api('POST', `/reinforce/${run.id}/run-project`, { command: 5 })).status).toBe(400);
    expect((await api('POST', `/reinforce/${run.id}/run-project`, { command: 'a\nb' })).status).toBe(400);
  }, 60_000);

  it('once: a command that never exits is stopped at the timeout', async () => {
    write('hello.mjs', "console.log('x');\n");
    await startApp();
    (service as unknown as { deps: { projectRunTimeoutMs: number } }).deps.projectRunTimeoutMs = 1500;
    const run = await createRun();
    const res = await api<ProjectRunResult>('POST', `/reinforce/${run.id}/run-project`, { mode: 'once', command: 'node -e "setInterval(() => {}, 1000)"' });
    expect(res.body.ok).toBe(false);
    expect(res.body.detail).toMatch(/did not finish within 2 s/);
  }, 60_000);

  it('static pages, empty folders, no folder and active goal runs', async () => {
    await startApp();
    const empty = await createRun();
    const nothing = await api<ProjectRunResult>('POST', `/reinforce/${empty.id}/run-project`);
    expect(nothing.status).toBe(200);
    expect(nothing.body.ok).toBe(false);
    expect(nothing.body.detail).toContain('The folder is empty — nothing to run yet.');
    expect(threadEvents(empty.id).at(-1)).toContain('Could not run the project: The folder is empty');

    write('index.html', '<h1>Hi</h1>');
    const page = await api<ProjectRunResult>('POST', `/reinforce/${empty.id}/run-project`, {});
    expect(page.body).toMatchObject({ ok: true, url: pathToFileURL(path.join(ws, 'index.html')).href, plan: { kind: 'static' } });

    const noFolder = await api<ReinforceRun>('POST', '/reinforce', { config: { goal: 'Later', workspace: ws, checks: [] } });
    expect(noFolder.status).toBe(200);
    const stored = service!.store.get(noFolder.body.id)!;
    stored.run.config = { ...stored.run.config, workspace: '' };
    const refused = await api<{ error: string }>('POST', `/reinforce/${noFolder.body.id}/run-project`, {});
    expect(refused.status).toBe(409);
    expect(refused.body.error).toMatch(/no project folder/);
    expect((await api<ProjectRunPlan>('GET', `/reinforce/${noFolder.body.id}/run-plan`)).body).toMatchObject({ kind: 'unknown', run: null });

    // a GOAL run that is building: its engine starts the app itself
    const entry = service!.store.get(empty.id)!;
    entry.run.status = 'running';
    entry.run.phase = 'building';
    const busy = await api<{ error: string }>('POST', `/reinforce/${empty.id}/run-project`, {});
    expect(busy.status).toBe(409);
    expect(busy.body.error).toMatch(/starts the app itself for its checks/);
    entry.run.status = 'paused';
    entry.run.phase = 'paused';
    expect((await api('POST', `/reinforce/${empty.id}/run-project`, {})).status).toBe(200);
  });

  it('background: starts a server as the environment process "App", waits until it answers, and a GOAL start releases it', async () => {
    const port = await freePort();
    write(
      'server.mjs',
      [
        "import http from 'node:http';",
        `const port = Number(process.env.PORT ?? ${port});`,
        "const server = http.createServer((_req, res) => { res.writeHead(200, { 'content-type': 'text/plain' }); res.end('hello'); });",
        "server.listen(port, () => console.log(`listening on http://localhost:${port}`));",
        '',
      ].join('\n'),
    );
    await startApp();
    const run = await createRun();
    expect(run.runPlan).toMatchObject({ kind: 'server', run: 'node server.mjs', url: `http://localhost:${port}` });

    const res = await api<ProjectRunResult>('POST', `/reinforce/${run.id}/run-project`, {});
    expect(res.status).toBe(200);
    expect(res.body).toMatchObject({ ok: true, url: `http://localhost:${port}`, processId: 'app' });
    expect(res.body.detail).toContain(`running at http://localhost:${port}`);
    expect(await portAnswers(port)).toBe(true);
    const current = service!.get(run.id);
    const spec = current.config.environment?.find((s) => s.id === 'app');
    expect(spec).toMatchObject({ name: 'App', command: 'node server.mjs', readyUrl: `http://localhost:${port}`, restartOnExit: false, keepRunningWhenPaused: true });
    expect(isProjectAppSpec(spec!)).toBe(true);
    expect(current.environment?.find((s) => s.id === 'app')?.status).toBe('ready');
    expect(threadEvents(run.id)).toContain(`phase: Ran the project: \`node server.mjs\` → http://localhost:${port}`);

    // running it again finds it running — no second copy
    const again = await api<ProjectRunResult>('POST', `/reinforce/${run.id}/run-project`, { mode: 'background' });
    expect(again.body).toMatchObject({ ok: true, url: `http://localhost:${port}` });
    expect(service!.get(run.id).config.environment?.filter((s) => s.id === 'app')).toHaveLength(1);

    // a GOAL run that starts stops it and removes the process (the engine starts the app itself)
    await (service as unknown as { releaseProjectApp(id: string): Promise<void> }).releaseProjectApp(run.id);
    expect(service!.get(run.id).config.environment ?? []).toEqual([]);
    let answering = true;
    for (let i = 0; i < 30 && answering; i++) {
      answering = await portAnswers(port);
      if (answering) await new Promise((r) => setTimeout(r, 100));
    }
    expect(answering).toBe(false);
    expect(threadEvents(run.id)).toContain('phase: Stopped the app started with RUN ▶ — the run starts the app itself for its checks.');
  }, 90_000);

  it('background: something already answering on the port is not started twice; a crashing server reports its log', async () => {
    const port = await freePort();
    const other = http.createServer((_req, res) => res.end('other'));
    await new Promise<void>((resolve) => other.listen(port, resolve));
    extraServers.push(other);
    write('server.mjs', `import http from 'node:http';\nhttp.createServer((q, s) => s.end('x')).listen(${port});\n`);
    await startApp();
    const run = await createRun();
    const res = await api<ProjectRunResult>('POST', `/reinforce/${run.id}/run-project`, {});
    expect(res.body.ok).toBe(true);
    expect(res.body.detail).toMatch(/already answers/);

    const crash = await api<ProjectRunResult>('POST', `/reinforce/${run.id}/run-project`, {
      mode: 'background',
      command: 'node -e "console.error(\'cannot start: missing config\'); process.exit(2)"',
    });
    expect(crash.body.ok).toBe(false);
    expect(crash.body.detail).toMatch(/did not (?:start|keep running)/);
    expect(crash.body.output ?? '').toContain('missing config');
    expect(threadEvents(run.id).at(-1)).toMatch(/^error: Ran the project: .* did not start/);
  }, 90_000);
});

describe('new folder', () => {
  it('creates <root>/<slug> from the name or the goal, unique and never outside the root', async () => {
    await startApp();
    const a = await api<{ path: string }>('POST', '/reinforce/new-folder', { name: 'Snake Game' });
    expect(a.status).toBe(200);
    expect(a.body.path).toBe(path.join(projectsRoot, 'snake-game'));
    expect(fs.statSync(a.body.path).isDirectory()).toBe(true);
    const b = await api<{ path: string }>('POST', '/reinforce/new-folder', { name: 'snake game' });
    expect(b.body.path).toBe(path.join(projectsRoot, 'snake-game-2'));
    const c = await api<{ path: string }>('POST', '/reinforce/new-folder', { goal: 'Build a todo app with tags\nand more' });
    expect(c.body.path).toBe(path.join(projectsRoot, 'todo-app-with-tags'));
    const d = await api<{ path: string }>('POST', '/reinforce/new-folder', { name: '../../evil' });
    expect(d.body.path).toBe(path.join(projectsRoot, 'evil'));
    const e = await api<{ path: string }>('POST', '/reinforce/new-folder', {});
    expect(e.body.path).toBe(path.join(projectsRoot, 'project'));
    expect((await api('POST', '/reinforce/new-folder', { name: 5 })).status).toBe(400);
    expect((await api('POST', '/reinforce/new-folder', { goal: 'x'.repeat(100_000) })).status).toBe(400);
    expect(fs.readdirSync(tmp).sort()).toEqual(['Somnus Projects', 'data', 'project'].sort());
    expect(fs.readdirSync(projectsRoot).sort()).toEqual(['evil', 'project', 'snake-game', 'snake-game-2', 'todo-app-with-tags']);
  });
});

describe('run_project operator tool', () => {
  it('runs the project for the operator and reports output and the plan', async () => {
    write('hello.mjs', "console.log('tool says hi');\n");
    await startApp();
    const run = await createRun();
    const operator = service!.operator.ensureSession(service!.get(run.id));
    const tool = getToolsForSession(operator, settings).find((t) => t.name === 'run_project');
    expect(tool).toBeDefined();
    expect(tool!.permission).toBe('execute');
    expect(tool!.permissionTarget?.({ command: 'npm start' }, toolContext(operator.id))).toMatchObject({ cls: 'execute', rule: 'execute:run_project' });

    const result = await tool!.execute({}, toolContext(operator.id));
    expect(result.isError).toBe(false);
    expect(result.content).toContain('exited with code 0');
    expect(result.content).toContain('tool says hi');
    expect(result.content).toContain('How to run (detected): Node · run `node hello.mjs` (runs and exits)');

    const bad = await tool!.execute({ mode: 'sometimes' }, toolContext(operator.id));
    expect(bad.isError).toBe(true);

    const entry = service!.store.get(run.id)!;
    entry.run.status = 'running';
    entry.run.phase = 'evaluating';
    const refused = await tool!.execute({}, toolContext(operator.id));
    expect(refused.isError).toBe(true);
    expect(refused.content).toMatch(/starts the app itself/);
    entry.run.status = 'paused';
    entry.run.phase = 'paused';
  }, 60_000);

  it('formats a result for the model', () => {
    const plan: ProjectRunPlan = {
      kind: 'server',
      stack: ['node'],
      install: null,
      build: null,
      test: null,
      run: 'npm start',
      url: 'http://localhost:4100',
      readyPattern: null,
      sources: ['package.json'],
      summary: 'Node · run `npm start` → http://localhost:4100',
    };
    const text = formatProjectRunResult({ ok: true, detail: 'Started.', url: plan.url, output: 'listening', processId: 'app', plan });
    expect(text).toContain('URL: http://localhost:4100');
    expect(text).toContain('"process_id": "app"');
    expect(text).toContain('```\nlistening\n```');
  });
});
