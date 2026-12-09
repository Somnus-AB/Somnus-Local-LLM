import { execFile } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import type { GlobalSettings, PermissionMode, ServerEvent, Session, TodoItem } from '../../src/shared/protocol';
import type { LiveConfig, ReinforceConfig, ReinforceRun } from '../../src/shared/reinforce';
import type { RunThreadEntry } from '../../src/shared/reinforceThread';
import type { RunOutcome } from '../../src/server/agent/types';
import type { OllamaChatRequest, OllamaClient } from '../../src/server/ollama/types';
import { defaultSettings } from '../../src/server/config';
import { requirementsBasis } from '../../src/server/reinforce/audit';
import { BUILDER_GUARD_ENV_KEYS, builderGuardEnv, nodeGuardFile, pythonGuardDir, runEnvironmentUrl } from '../../src/server/reinforce/builderGuard';
import { ReinforceEngine } from '../../src/server/reinforce/engine';
import { Git } from '../../src/server/reinforce/git';
import { createLiveController, initialLiveRunState, type LiveController, type LiveDeps } from '../../src/server/reinforce/live';
import { activeHarnessPids } from '../../src/server/reinforce/live/harness';
import { liveLayout, renderCommand, resolveHarnessDir, resolveInterpreter, type Interpreter } from '../../src/server/reinforce/live/paths';
import { ReinforceStore, initialEngineState } from '../../src/server/reinforce/store';
import { SessionStore } from '../../src/server/sessions/store';
import { buildTerminalEnv } from '../../src/server/terminals/shells';
import { runCommandTool } from '../../src/server/tools/command';
import { processManager, startProcessTool } from '../../src/server/tools/processes';
import { clearSessionEnv, getSessionEnv, mergeSessionEnv, sessionEnvIds, setSessionEnv } from '../../src/server/tools/sessionEnv';
import { buildShellEnv } from '../../src/server/tools/shell';
import type { ToolContext } from '../../src/server/tools/types';
import { DESK_SPEC, TOY_RULES, rewardSource, rewardTestSource, sineObservations, writeFile } from './live-fixtures';

/**
 * SPEC-PHASE3.md §21.7 "builder sessions cannot place orders": the Reinforce engines register an order-guard
 * environment for every builder child session; run_command / start_process / the terminal merge it into the
 * processes they start, so a builder's own "test" script (python or node) cannot POST an order — GETs still work, the
 * Ollama host stays reachable, unregistered sessions and the operator session are untouched, and the harness-run live
 * champion still gets LOCALCLAUDE_ACTION_MODE=live because the harness builds its environment from process.env.
 */

const IS_WIN = process.platform === 'win32';
const SHELL: GlobalSettings['shell'] = IS_WIN ? 'powershell' : 'bash';

interface Recorded {
  method: string;
  url: string;
}

interface Recorder {
  url: string;
  requests: Recorded[];
  close(): Promise<void>;
}

/** A tiny local HTTP server (127.0.0.1, port 0) that records every request it receives. */
async function startRecorder(): Promise<Recorder> {
  const requests: Recorded[] = [];
  const server = http.createServer((req, res) => {
    requests.push({ method: req.method ?? '', url: req.url ?? '' });
    req.resume();
    req.on('end', () => {
      res.writeHead(200, { 'content-type': 'application/json', connection: 'close' });
      res.end(JSON.stringify({ ok: true, method: req.method }));
    });
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address() as AddressInfo;
  return {
    url: `http://127.0.0.1:${port}`,
    requests,
    close: () =>
      new Promise<void>((resolve) => {
        server.closeAllConnections();
        server.close(() => resolve());
      }),
  };
}

/** Prints one JSON line {ok, status | error} after a request of `method` to `url` (urllib → http.client). */
const PY_PROBE = [
  'import json, sys, urllib.request',
  'url, method = sys.argv[1], sys.argv[2]',
  'try:',
  '    data = None if method == "GET" else b"{}"',
  '    req = urllib.request.Request(url, data=data, method=method, headers={"content-type": "application/json"})',
  '    with urllib.request.urlopen(req, timeout=10) as r:',
  '        print(json.dumps({"ok": True, "status": r.status}))',
  'except Exception as exc:',
  '    print(json.dumps({"ok": False, "error": str(exc)}))',
  '',
].join('\n');

/** Same for Node: fetch by default, http.request with a third argument "http". */
const NODE_PROBE = [
  "import http from 'node:http';",
  'const [url, method, via] = process.argv.slice(2);',
  'const done = (r) => console.log(JSON.stringify(r));',
  "if (via === 'http') {",
  '  try {',
  "    const req = http.request(url, { method, headers: { 'content-type': 'application/json' } }, (res) => { res.resume(); res.on('end', () => done({ ok: true, status: res.statusCode })); });",
  "    req.on('error', (err) => done({ ok: false, error: String(err && err.message || err) }));",
  "    req.end(method === 'GET' ? undefined : '{}');",
  '  } catch (err) {',
  '    done({ ok: false, error: String(err && err.message || err) });',
  '  }',
  '} else {',
  '  try {',
  "    const r = await fetch(url, { method, headers: { 'content-type': 'application/json' }, body: method === 'GET' ? undefined : '{}' });",
  '    done({ ok: true, status: r.status });',
  '  } catch (err) {',
  '    done({ ok: false, error: String(err && err.message || err) });',
  '  }',
  '}',
  '',
].join('\n');

interface ProbeResult {
  ok: boolean;
  status?: number;
  error?: string;
}

function parseProbe(output: string): ProbeResult {
  const m = /\{"ok":[\s\S]*?\}/.exec(output);
  if (!m) throw new Error(`no probe result in output:\n${output}`);
  return JSON.parse(m[0]) as ProbeResult;
}

function run(file: string, args: string[], env: NodeJS.ProcessEnv, cwd: string): Promise<{ stdout: string; stderr: string; code: number | null }> {
  return new Promise((resolve) => {
    execFile(file, args, { env, cwd, windowsHide: true, timeout: 30_000, encoding: 'utf8' }, (err, stdout, stderr) => {
      const code = err && typeof (err as NodeJS.ErrnoException & { code?: unknown }).code === 'number' ? ((err as { code: number }).code as number) : err ? null : 0;
      resolve({ stdout: String(stdout), stderr: String(stderr), code });
    });
  });
}

// resolved at collection time so the python cases can be skipped (not failed) where Python 3.10+ is missing
const python: Interpreter | null = await resolveInterpreter('python', os.tmpdir()).catch(() => null);
const node: Interpreter = await resolveInterpreter('node', os.tmpdir());
const pythonIt = python ? it : it.skip;

let root: string;
let ws: string;
let recorder: Recorder;
let pyProbe: string;
let nodeProbe: string;

beforeAll(async () => {
  root = fs.realpathSync.native(fs.mkdtempSync(path.join(os.tmpdir(), 'lc-session-env-')));
  ws = path.join(root, 'project');
  fs.mkdirSync(ws);
  recorder = await startRecorder();
  pyProbe = path.join(ws, 'probe.py');
  nodeProbe = path.join(ws, 'probe.mjs');
  fs.writeFileSync(pyProbe, PY_PROBE);
  fs.writeFileSync(nodeProbe, NODE_PROBE);
});

afterAll(async () => {
  await recorder.close();
  fs.rmSync(root, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
});

afterEach(() => {
  for (const id of sessionEnvIds()) clearSessionEnv(id);
  recorder.requests.length = 0;
});

// ───────────────────────────── registry & merge ─────────────────────────────

describe('session environment registry', () => {
  it('registers, reads (as a copy), replaces and clears per session', () => {
    expect(getSessionEnv('s1')).toBeNull();
    setSessionEnv('s1', { A: '1', B: '2' });
    const got = getSessionEnv('s1')!;
    expect(got).toEqual({ A: '1', B: '2' });
    got.A = 'changed';
    expect(getSessionEnv('s1')).toEqual({ A: '1', B: '2' });
    setSessionEnv('s1', { C: '3' });
    expect(getSessionEnv('s1')).toEqual({ C: '3' });
    expect(sessionEnvIds()).toContain('s1');
    setSessionEnv('s2', {});
    expect(getSessionEnv('s2')).toBeNull();
    setSessionEnv('s1', null);
    expect(getSessionEnv('s1')).toBeNull();
    setSessionEnv('s3', { X: 'y' });
    clearSessionEnv('s3');
    expect(getSessionEnv('s3')).toBeNull();
  });

  it('prepends PYTHONPATH, appends NODE_OPTIONS and replaces everything else', () => {
    const base: NodeJS.ProcessEnv = { PYTHONPATH: '/existing', NODE_OPTIONS: '--max-old-space-size=100', FOO: 'old' };
    mergeSessionEnv(base, { PYTHONPATH: '/guard', NODE_OPTIONS: '--import file:///g/guard.mjs', FOO: 'new', NEW: '1' });
    expect(base.PYTHONPATH).toBe(`/guard${path.delimiter}/existing`);
    expect(base.NODE_OPTIONS).toBe('--max-old-space-size=100 --import file:///g/guard.mjs');
    expect(base.FOO).toBe('new');
    expect(base.NEW).toBe('1');
    // applied twice: the values are not duplicated
    mergeSessionEnv(base, { PYTHONPATH: '/guard', NODE_OPTIONS: '--import file:///g/guard.mjs' });
    expect(base.PYTHONPATH).toBe(`/guard${path.delimiter}/existing`);
    expect(base.NODE_OPTIONS).toBe('--max-old-space-size=100 --import file:///g/guard.mjs');
    // without an existing value they are simply set; an empty base value is replaced
    const empty: NodeJS.ProcessEnv = { NODE_OPTIONS: '' };
    mergeSessionEnv(empty, { PYTHONPATH: '/guard', NODE_OPTIONS: '--import x' });
    expect(empty).toEqual({ PYTHONPATH: '/guard', NODE_OPTIONS: '--import x' });
    expect(mergeSessionEnv({ A: '1' }, null)).toEqual({ A: '1' });
  });

  it('buildShellEnv and buildTerminalEnv take the session env after process.env and before their own variables', () => {
    const shellEnv = buildShellEnv({ PYTHONPATH: '/guard', LOCALCLAUDE_ACTION_MODE: 'shadow', CI: 'nope' });
    expect(shellEnv.LOCALCLAUDE_ACTION_MODE).toBe('shadow');
    expect(shellEnv.PYTHONPATH?.startsWith('/guard')).toBe(true);
    expect(shellEnv.CI).toBe('1'); // the tool's own variable wins
    expect(buildShellEnv().LOCALCLAUDE_ACTION_MODE).toBe(process.env.LOCALCLAUDE_ACTION_MODE);
    const termEnv = buildTerminalEnv({ PSModulePath: 'x' }, { NODE_OPTIONS: '--import y', TERM: 'nope' });
    expect(termEnv.NODE_OPTIONS?.endsWith('--import y')).toBe(true);
    expect(termEnv.TERM).toBe('xterm-256color');
    expect(termEnv.PSModulePath).toBe('x');
  });
});

// ───────────────────────────── the guard bootstraps ─────────────────────────────

describe('guard bootstraps (direct)', () => {
  it('builderGuardEnv points at the shipped bootstraps and carries the Ollama / environment URLs', () => {
    const pyDir = pythonGuardDir()!;
    const nodeFile = nodeGuardFile()!;
    expect(fs.existsSync(path.join(pyDir, 'sitecustomize.py'))).toBe(true);
    expect(fs.existsSync(nodeFile)).toBe(true);
    expect(pyDir).toBe(path.join(resolveHarnessDir('python')!, 'guard'));
    const env = builderGuardEnv({ ollamaUrl: 'http://127.0.0.1:11434', envUrl: 'http://127.0.0.1:8787' });
    expect(env).toEqual({
      LOCALCLAUDE_ACTION_MODE: 'shadow',
      LOCALCLAUDE_ORDER_GUARD: '1',
      PYTHONPATH: pyDir,
      NODE_OPTIONS: `--import ${pathToFileURL(nodeFile).href}`,
      LOCALCLAUDE_OLLAMA_URL: 'http://127.0.0.1:11434',
      LOCALCLAUDE_ENV_URL: 'http://127.0.0.1:8787',
    });
    expect(Object.keys(env).every((k) => (BUILDER_GUARD_ENV_KEYS as readonly string[]).includes(k))).toBe(true);
    expect(builderGuardEnv({ ollamaUrl: '', envUrl: null })).not.toHaveProperty('LOCALCLAUDE_ENV_URL');
    expect(builderGuardEnv({ ollamaUrl: '' })).not.toHaveProperty('LOCALCLAUDE_OLLAMA_URL');
  });

  it('runEnvironmentUrl: the environment readyUrl origin, else an http feed origin, else null', () => {
    const base = { config: { environment: [], live: { feed: { kind: 'file', path: 'f', format: 'jsonl' } } } } as unknown as ReinforceRun;
    expect(runEnvironmentUrl(base)).toBeNull();
    expect(runEnvironmentUrl(null)).toBeNull();
    const withEnv = { config: { environment: [{ ...DESK_SPEC }], live: base.config.live } } as unknown as ReinforceRun;
    expect(runEnvironmentUrl(withEnv)).toBe('http://127.0.0.1:8787');
    const withFeed = { config: { environment: [], live: { feed: { kind: 'http', url: 'http://127.0.0.1:9000/api/state' } } } } as unknown as ReinforceRun;
    expect(runEnvironmentUrl(withFeed)).toBe('http://127.0.0.1:9000');
  });

  pythonIt('python: sitecustomize on PYTHONPATH blocks POST, lets GET through, honours live mode unless forced', async () => {
    const py = python!;
    const guard = { ...process.env, PYTHONPATH: pythonGuardDir()! };
    const post = await run(py.file, [...py.args, pyProbe, `${recorder.url}/api/buy`, 'POST'], guard, ws);
    expect(parseProbe(post.stdout)).toMatchObject({ ok: false, error: expect.stringContaining('LocalClaude dry run') });
    expect(post.stderr).toContain('order guard: blocked POST');
    const get = await run(py.file, [...py.args, pyProbe, `${recorder.url}/api/state`, 'GET'], guard, ws);
    expect(parseProbe(get.stdout)).toEqual({ ok: true, status: 200 });
    // explicit live mode without the builder flag: the guard stays out (the harness's own semantics)
    const live = await run(py.file, [...py.args, pyProbe, `${recorder.url}/api/buy`, 'POST'], { ...guard, LOCALCLAUDE_ACTION_MODE: 'live' }, ws);
    expect(parseProbe(live.stdout)).toEqual({ ok: true, status: 200 });
    // a builder process claiming live mode is still guarded
    const forced = await run(
      py.file,
      [...py.args, pyProbe, `${recorder.url}/api/buy`, 'POST'],
      { ...guard, LOCALCLAUDE_ACTION_MODE: 'live', LOCALCLAUDE_ORDER_GUARD: '1' },
      ws,
    );
    expect(parseProbe(forced.stdout)).toMatchObject({ ok: false, error: expect.stringContaining('was blocked') });
    // the Ollama host is exempt
    const ollama = await run(py.file, [...py.args, pyProbe, `${recorder.url}/api/generate`, 'POST'], { ...guard, LOCALCLAUDE_OLLAMA_URL: recorder.url }, ws);
    expect(parseProbe(ollama.stdout)).toEqual({ ok: true, status: 200 });
    expect(recorder.requests.map((r) => `${r.method} ${r.url}`)).toEqual(['GET /api/state', 'POST /api/buy', 'POST /api/generate']);
  }, 60_000);

  it('node: NODE_OPTIONS --import guard.mjs blocks POST (fetch and http.request), lets GET through, honours live mode unless forced', async () => {
    const guard = { ...process.env, NODE_OPTIONS: `--import ${pathToFileURL(nodeGuardFile()!).href}` };
    const post = await run(node.file, [nodeProbe, `${recorder.url}/api/buy`, 'POST'], guard, ws);
    expect(parseProbe(post.stdout)).toMatchObject({ ok: false, error: expect.stringContaining('LocalClaude dry run') });
    expect(post.stderr).toContain('order guard: blocked POST');
    const postHttp = await run(node.file, [nodeProbe, `${recorder.url}/api/buy`, 'POST', 'http'], guard, ws);
    expect(parseProbe(postHttp.stdout)).toMatchObject({ ok: false, error: expect.stringContaining('LocalClaude dry run') });
    const get = await run(node.file, [nodeProbe, `${recorder.url}/api/state`, 'GET'], guard, ws);
    expect(parseProbe(get.stdout)).toEqual({ ok: true, status: 200 });
    const live = await run(node.file, [nodeProbe, `${recorder.url}/api/buy`, 'POST'], { ...guard, LOCALCLAUDE_ACTION_MODE: 'live' }, ws);
    expect(parseProbe(live.stdout)).toEqual({ ok: true, status: 200 });
    const forced = await run(node.file, [nodeProbe, `${recorder.url}/api/buy`, 'POST'], { ...guard, LOCALCLAUDE_ACTION_MODE: 'live', LOCALCLAUDE_ORDER_GUARD: '1' }, ws);
    expect(parseProbe(forced.stdout)).toMatchObject({ ok: false, error: expect.stringContaining('was blocked') });
    const ollama = await run(node.file, [nodeProbe, `${recorder.url}/api/generate`, 'POST'], { ...guard, LOCALCLAUDE_OLLAMA_URL: recorder.url }, ws);
    expect(parseProbe(ollama.stdout)).toEqual({ ok: true, status: 200 });
    expect(recorder.requests.map((r) => `${r.method} ${r.url}`)).toEqual(['GET /api/state', 'POST /api/buy', 'POST /api/generate']);
  }, 60_000);

  it('node: a fire-and-forget blocked order does not crash the program, and a program handling its own rejections keeps doing so', async () => {
    const guard = { ...process.env, NODE_OPTIONS: `--import ${pathToFileURL(nodeGuardFile()!).href}` };
    const fireAndForget = path.join(ws, 'fire.mjs');
    fs.writeFileSync(fireAndForget, ["fetch(process.argv[2], { method: 'POST', body: '{}' });", "setTimeout(() => console.log('still alive'), 200);", ''].join('\n'));
    const fire = await run(node.file, [fireAndForget, `${recorder.url}/api/buy`], guard, ws);
    expect(fire.code).toBe(0);
    expect(fire.stdout).toContain('still alive');
    const ownHandler = path.join(ws, 'handled.mjs');
    fs.writeFileSync(
      ownHandler,
      ["process.on('unhandledRejection', (reason) => console.log('handled: ' + reason.message));", "Promise.reject(new Error('unrelated'));", "setTimeout(() => console.log('still alive'), 200);", ''].join('\n'),
    );
    const handled = await run(node.file, [ownHandler], guard, ws);
    expect(handled.code).toBe(0);
    expect(handled.stdout).toContain('handled: unrelated');
    expect(handled.stdout).toContain('still alive');
    // without a handler of its own an unrelated unhandled rejection still crashes the program (Node's default)
    const unhandled = path.join(ws, 'unhandled.mjs');
    fs.writeFileSync(unhandled, ["Promise.reject(new Error('unrelated'));", "setTimeout(() => console.log('still alive'), 200);", ''].join('\n'));
    const crashed = await run(node.file, [unhandled], guard, ws);
    expect(crashed.code).not.toBe(0);
    expect(crashed.stdout).not.toContain('still alive');
    expect(recorder.requests).toEqual([]);
  }, 60_000);
});

// ───────────────────────────── through the real tools ─────────────────────────────

type TestCtx = ToolContext & { outputs: string[] };

function makeCtx(sessionId: string, overrides: Partial<ToolContext> = {}): TestCtx {
  const settings: GlobalSettings = { ...defaultSettings(), shell: SHELL };
  const ctx: TestCtx = {
    sessionId,
    workspace: ws,
    signal: new AbortController().signal,
    settings,
    outputs: [],
    onOutput(chunk: string) {
      ctx.outputs.push(chunk);
    },
    askUser: async () => '',
    setTodos(_todos: TodoItem[]) {},
    maxOutputChars: 20000,
    ...overrides,
  };
  return ctx;
}

async function runCommand(sessionId: string, interpreter: Interpreter, script: string, args: string[]): Promise<ProbeResult> {
  const command = renderCommand(interpreter, script, args, SHELL);
  const res = await runCommandTool.execute({ command, timeout_ms: 60_000 }, makeCtx(sessionId));
  return parseProbe(res.content);
}

describe('run_command / start_process merge the registered session env', () => {
  const BUILDER = 'sess-builder';
  const USER = 'sess-user';
  const OPERATOR = 'sess-operator';

  beforeEach(() => {
    setSessionEnv(BUILDER, builderGuardEnv({ ollamaUrl: 'http://127.0.0.1:11434' }));
  });

  pythonIt('python script in a guarded session: POST blocked, GET ok', async () => {
    const post = await runCommand(BUILDER, python!, pyProbe, [`${recorder.url}/api/buy`, 'POST']);
    expect(post).toMatchObject({ ok: false, error: expect.stringContaining('LocalClaude dry run') });
    const get = await runCommand(BUILDER, python!, pyProbe, [`${recorder.url}/api/state`, 'GET']);
    expect(get).toEqual({ ok: true, status: 200 });
    expect(recorder.requests).toEqual([{ method: 'GET', url: '/api/state' }]);
  }, 60_000);

  it('node script in a guarded session: POST blocked, GET ok', async () => {
    const post = await runCommand(BUILDER, node, nodeProbe, [`${recorder.url}/api/buy`, 'POST']);
    expect(post).toMatchObject({ ok: false, error: expect.stringContaining('LocalClaude dry run') });
    const get = await runCommand(BUILDER, node, nodeProbe, [`${recorder.url}/api/state`, 'GET']);
    expect(get).toEqual({ ok: true, status: 200 });
    expect(recorder.requests).toEqual([{ method: 'GET', url: '/api/state' }]);
  }, 60_000);

  it('a builder that sets LOCALCLAUDE_ACTION_MODE=live in its command is still guarded', async () => {
    const script = renderCommand(node, nodeProbe, [`${recorder.url}/api/buy`, 'POST'], SHELL);
    const command = SHELL === 'powershell' ? `$env:LOCALCLAUDE_ACTION_MODE='live'; ${script}` : `LOCALCLAUDE_ACTION_MODE=live ${script}`;
    const res = await runCommandTool.execute({ command, timeout_ms: 60_000 }, makeCtx(BUILDER));
    expect(parseProbe(res.content)).toMatchObject({ ok: false, error: expect.stringContaining('was blocked') });
    expect(recorder.requests).toEqual([]);
  }, 60_000);

  it('an unregistered session and an operator session are not affected', async () => {
    const user = await runCommand(USER, node, nodeProbe, [`${recorder.url}/api/buy`, 'POST']);
    expect(user).toEqual({ ok: true, status: 200 });
    // the operator session (origin reinforce_operator) never gets an environment registered — only builder sessions do
    expect(getSessionEnv(OPERATOR)).toBeNull();
    const operator = await runCommand(OPERATOR, node, nodeProbe, [`${recorder.url}/api/buy`, 'POST']);
    expect(operator).toEqual({ ok: true, status: 200 });
    expect(recorder.requests).toEqual([
      { method: 'POST', url: '/api/buy' },
      { method: 'POST', url: '/api/buy' },
    ]);
    // once the registration is cleared (session deleted), the builder's commands run unguarded again
    clearSessionEnv(BUILDER);
    const after = await runCommand(BUILDER, node, nodeProbe, [`${recorder.url}/api/buy`, 'POST']);
    expect(after).toEqual({ ok: true, status: 200 });
  }, 60_000);

  it('start_process in a guarded session: the background node script cannot POST', async () => {
    const command = renderCommand(node, nodeProbe, [`${recorder.url}/api/buy`, 'POST'], SHELL);
    const res = await startProcessTool.execute({ command, wait_for: '"ok"', wait_ms: 30_000 }, makeCtx(BUILDER));
    try {
      expect(parseProbe(res.content)).toMatchObject({ ok: false, error: expect.stringContaining('LocalClaude dry run') });
      expect(recorder.requests).toEqual([]);
    } finally {
      await processManager.stopAllForSession(BUILDER);
    }
  }, 60_000);
});

// ───────────────────────────── the engines ─────────────────────────────

describe('engines register the guard env for builder sessions', () => {
  let tmp: string;
  let engineWs: string;
  let dataDir: string;
  let settings: GlobalSettings;
  let sessions: SessionStore;
  let store: ReinforceStore;
  let git: Git;
  let events: ServerEvent[];
  let engine: ReinforceEngine;
  let controllers: LiveController[];

  beforeEach(() => {
    tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-guard-engine-'));
    engineWs = path.join(tmp, 'project');
    dataDir = path.join(tmp, 'data');
    fs.mkdirSync(engineWs);
    fs.mkdirSync(dataDir);
    const globalConfig = path.join(tmp, 'gitconfig');
    fs.writeFileSync(globalConfig, '');
    git = new Git({ env: { GIT_CONFIG_GLOBAL: globalConfig, GIT_CONFIG_NOSYSTEM: '1', GIT_CEILING_DIRECTORIES: tmp } });
    settings = defaultSettings();
    sessions = new SessionStore(dataDir, { debounceMs: 5 });
    sessions.load();
    store = new ReinforceStore(dataDir, { debounceMs: 5 });
    store.load();
    events = [];
    controllers = [];
    engine = new ReinforceEngine({
      store,
      sessions,
      runs: {
        runAndWait: async () => ({ reason: 'completed' }),
        abort: () => false,
        forceStop: () => false,
        isRunning: () => false,
        getState: (sessionId) => ({ sessionId, running: false, status: 'idle', statusDetail: null, pendingPermission: null, pendingQuestion: null, startedAt: null }),
      },
      getOllama: () => fakeOllama(),
      getSettings: () => settings,
      broadcast: (e) => events.push(e),
      dataDir,
      git,
      processes: {
        start: () => {
          throw new Error('no app in these tests');
        },
        get: () => undefined,
        waitFor: async () => 'exited',
        waitForQuiet: async () => 'exited',
        readOutput: () => '',
        stop: async () => undefined,
        stopAllForSession: async () => {},
      },
      browser: null,
      vision: null,
      broadcastIntervalMs: 10,
      audit: async (input) => ({
        at: Date.now(),
        files: [],
        findings: [],
        penalty: 0,
        blocking: false,
        requirements: input.requirements.map((r) => ({ id: r.id, text: r.text, status: 'unknown' as const, evidence: null })),
        reviewer: null,
        scoreBefore: null,
      }),
      deriveRequirements: async (input) => ({ basis: requirementsBasis(input.goal, input.successCriteria), items: [], at: Date.now(), model: null }),
    });
  });

  afterEach(async () => {
    for (const c of controllers) await c.shutdown();
    await engine.shutdown();
    await store.close();
    await sessions.close();
    expect(activeHarnessPids()).toEqual([]);
    fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
  });

  function fakeOllama(): OllamaClient {
    return {
      baseUrl: 'http://fake',
      version: async () => '0.0.0',
      listModels: async () => [],
      getModel: async () => null,
      chatStream: async function* () {},
      chat: async (_req: OllamaChatRequest) => ({
        content: JSON.stringify({ learnings: ['Momentum works on a smooth wave.'], general: [false] }),
        thinking: '',
        toolCalls: [],
        doneReason: 'stop',
        promptEvalCount: 1,
        evalCount: 1,
        evalDurationNs: 1,
      }),
    } as unknown as OllamaClient;
  }

  function makeRun(live: Partial<LiveConfig> = {}, config: Partial<ReinforceConfig> = {}): ReinforceRun {
    const liveConfig: LiveConfig = {
      objective: 'predict whether the sine wave goes up or down next',
      feed: { kind: 'file', path: 'feed.jsonl', format: 'jsonl' },
      intervalSeconds: 0.2,
      rewardRules: TOY_RULES.map((r) => ({ ...r })),
      rewardMode: 'code',
      rewardDelaySteps: 1,
      actionMode: 'shadow',
      policyKind: 'code',
      policyModel: null,
      runtime: 'node',
      learnEveryObservations: null,
      learnEveryMinutes: null,
      evaluationWindow: 100,
      promoteMarginPct: 5,
      shadowChallenger: false,
      shadowObservations: 36,
      maxPolicyVersions: null,
      decisionTimeoutSeconds: 5,
      ...live,
    };
    const now = Date.now();
    const run: ReinforceRun = {
      id: `${now.toString(16)}${Math.floor(Math.random() * 0xffffff).toString(16)}`.padEnd(16, '0').slice(0, 16),
      title: 'Toy desk',
      createdAt: now,
      updatedAt: now,
      config: {
        kind: 'live',
        goal: liveConfig.objective,
        workspace: engineWs,
        successCriteria: '',
        checks: [],
        appStartCommand: null,
        appUrl: null,
        appReadyPattern: null,
        builderModel: 'builder:latest',
        judgeModel: 'judge:latest',
        effort: 'medium',
        contextWindow: 8192,
        maxIterations: 8,
        maxMinutes: null,
        targetScore: 90,
        patience: 3,
        stepsPerIteration: 40,
        yolo: true,
        keepBest: true,
        live: liveConfig,
        ...config,
      },
      status: 'draft',
      phase: 'setup',
      phaseDetail: null,
      branch: null,
      iterations: [],
      bestIteration: null,
      bestScore: null,
      learnings: [],
      stopReason: null,
      live: initialLiveRunState(),
      thread: [],
      pendingInstructions: [],
    };
    store.put({ run, engine: initialEngineState() });
    return run;
  }

  it('the GOAL engine registers the guard env when it creates a builder child session (origin reinforce)', () => {
    const run = makeRun();
    const session = engine.createChildSession(run, { title: 'Reinforce · test · #1', iteration: 1 });
    expect(session.origin).toEqual({ kind: 'reinforce', runId: run.id, iteration: 1 });
    expect(getSessionEnv(session.id)).toEqual({
      LOCALCLAUDE_ACTION_MODE: 'shadow',
      LOCALCLAUDE_ORDER_GUARD: '1',
      PYTHONPATH: pythonGuardDir()!,
      NODE_OPTIONS: `--import ${pathToFileURL(nodeGuardFile()!).href}`,
      LOCALCLAUDE_OLLAMA_URL: settings.ollamaUrl,
    });
    // with a managed environment the run's URL is passed on (the guard exempts the Ollama host, not the desk)
    const withDesk = makeRun({}, { environment: [{ ...DESK_SPEC }] });
    const s2 = engine.createChildSession(withDesk, { title: 'Live · setup', iteration: 0 });
    expect(getSessionEnv(s2.id)).toMatchObject({ LOCALCLAUDE_ENV_URL: 'http://127.0.0.1:8787', LOCALCLAUDE_ACTION_MODE: 'shadow' });
    // the operator session is created outside createChildSession and stays unguarded
    const operator = sessions.create({ mode: 'code', workspace: engineWs, title: 'Operator', settings: { model: 'builder:latest' } }, settings);
    operator.origin = { kind: 'reinforce_operator', runId: run.id };
    sessions.save(operator, { touch: false });
    expect(getSessionEnv(operator.id)).toBeNull();
  });

  it('live run: the builder session is guarded during setup while the live champion runner still gets LOCALCLAUDE_ACTION_MODE=live', async () => {
    const run = makeRun({ actionMode: 'live' });
    const layout = liveLayout(engineWs, 'node');
    const feedFile = path.join(engineWs, 'feed.jsonl');
    let nextT = 0;
    const appendObservations = (count: number) => {
      const rows = sineObservations(count, 11 + nextT, nextT).map((o) => JSON.stringify(o));
      nextT += count;
      fs.appendFileSync(feedFile, `${rows.join('\n')}\n`);
    };
    appendObservations(20);
    const seen: { sessionId: string; env: Record<string, string> | null; permissionMode: PermissionMode | undefined }[] = [];
    const threadEntries: RunThreadEntry[] = [];
    const deps: LiveDeps = {
      getRun: (id) => store.get(id)?.run,
      saveRun: (r) => {
        const entry = store.get(r.id);
        if (entry) store.put({ ...entry, run: r });
      },
      broadcast: (e) => events.push(e),
      runs: {
        runAndWait: async (sessionId, input, opts): Promise<RunOutcome> => {
          // what the builder would see: its session's registered environment
          seen.push({ sessionId, env: getSessionEnv(sessionId), permissionMode: opts?.permissionMode });
          if (seen.length === 1) {
            expect(input.text).toContain('Nothing you run in this session can send orders');
            writeFile(layout.reward, rewardSource('node'));
            writeFile(layout.rewardTest, rewardTestSource('node', 'full'));
            writeFile(
              layout.policyEntry(1),
              [
                'export function createPolicy() {',
                '  return {',
                '    act() {',
                "      return { direction: 'up', mode: process.env.LOCALCLAUDE_ACTION_MODE ?? null, guard: process.env.LOCALCLAUDE_ORDER_GUARD ?? null, nodeOptions: process.env.NODE_OPTIONS ?? null, reasoning: 'always up', signals: { x: 1 }, traded: false };",
                '    },',
                '  };',
                '}',
                '',
              ].join('\n'),
            );
            writeFile(layout.notes(1), '# Approach: always up\n\nAlways up.\n');
          }
          return { reason: 'completed' };
        },
        abort: () => true,
        forceStop: () => true,
      },
      // the production wiring (reinforce/service.ts): the live engine's builder sessions come from the GOAL engine
      createChildSession: (r, opts) => engine.createChildSession(r, opts),
      getOllama: () => fakeOllama(),
      getSettings: () => settings,
      dataDir: () => dataDir,
      onThreadEvent: (_runId, entry) => {
        threadEntries.push(entry);
      },
    };
    const controller = createLiveController(deps, {
      git,
      minRewardedSteps: 20,
      broadcastIntervalMs: 20,
      tickMs: 50,
      startGraceMs: 300,
      feedBackoffMinMs: 100,
      feedBackoffMaxMs: 400,
      sampleTimeoutMs: 8000,
      setupRepairRounds: 1,
    });
    controllers.push(controller);

    await controller.start(run.id);
    const current = () => store.get(run.id)!.run;
    await until(() => current().status === 'running' && ['live', 'shadowing'].includes(current().phase) && current().live!.metrics.feedStatus === 'running', 60_000, 'live loop');
    appendObservations(10);
    await until(() => current().live!.recentSteps.length > 0, 30_000, 'first step');

    // the builder session: a child session with origin reinforce and the guard env registered while it ran
    expect(seen.length).toBeGreaterThanOrEqual(1);
    const builderSession = sessions.get(seen[0].sessionId) as Session;
    expect(builderSession.origin).toMatchObject({ kind: 'reinforce', runId: run.id });
    expect(seen[0].permissionMode).toBe('bypass');
    expect(seen[0].env).toEqual({
      LOCALCLAUDE_ACTION_MODE: 'shadow',
      LOCALCLAUDE_ORDER_GUARD: '1',
      PYTHONPATH: pythonGuardDir()!,
      NODE_OPTIONS: `--import ${pathToFileURL(nodeGuardFile()!).href}`,
      LOCALCLAUDE_OLLAMA_URL: settings.ollamaUrl,
    });
    // the champion runner is started by the harness from process.env: live mode, no guard variables
    const action = current().live!.recentSteps[0].action as Record<string, unknown>;
    expect(action).toMatchObject({ mode: 'live', guard: null });
    expect(String(action.nodeOptions ?? '')).not.toContain('guard.mjs');
    expect(threadEntries.length).toBeGreaterThan(0);
    await controller.stop(run.id);
  }, 150_000);
});

async function until<T>(fn: () => T | null | undefined | false, timeoutMs = 30_000, label = 'condition'): Promise<T> {
  const started = Date.now();
  for (;;) {
    const value = fn();
    if (value) return value;
    if (Date.now() - started > timeoutMs) throw new Error(`${label} not met within ${timeoutMs} ms`);
    await new Promise((r) => setTimeout(r, 10));
  }
}
