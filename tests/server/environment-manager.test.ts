import fs from 'node:fs';
import http from 'node:http';
import net, { type AddressInfo } from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { EnvironmentProcessSpec, EnvironmentProcessState, ReinforceRun } from '../../src/shared/reinforce';
import { defaultSettings } from '../../src/server/config';
import {
  createEnvironmentManager,
  parseReadyPattern,
  type EnvironmentEvent,
  type EnvironmentManager,
  type EnvironmentTimings,
} from '../../src/server/reinforce/environment';
import { Git } from '../../src/server/reinforce/git';
import { processManager } from '../../src/server/tools/processes';

/**
 * Managed environment processes (SPEC-PHASE3.md §11.2) with real child processes: a tiny Node HTTP server started
 * through the processManager in a temp folder. Ports are free ports / port 0; only PIDs started here are stopped.
 */

const SERVER_SCRIPT = [
  "import http from 'node:http';",
  'const port = Number(process.argv[2] ?? 0);',
  'const crashAfterMs = Number(process.argv[3] ?? 0);',
  "const server = http.createServer((_req, res) => { res.writeHead(200, { 'content-type': 'text/plain' }); res.end('ok'); });",
  "server.listen(port, '127.0.0.1', () => { console.log(`READY ${server.address().port}`); });",
  'if (crashAfterMs > 0) setTimeout(() => process.exit(1), crashAfterMs);',
  '',
].join('\n');

const IDLE_SCRIPT = "console.log('starting but never ready');\nsetInterval(() => {}, 1000);\n";
/** §14.2 build step: writes built.txt; `node build.mjs fail` exits 1 after printing the failure. */
const BUILD_SCRIPT = [
  "import fs from 'node:fs';",
  "fs.mkdirSync('data', { recursive: true });",
  "fs.writeFileSync('data/built.txt', String(Date.now()));",
  "if (process.argv[2] === 'fail') { console.error('build broke: missing semicolon'); process.exit(1); }",
  "console.log('build ok');",
  '',
].join('\n');

let root: string;
let ws: string;
let sessionId: string;
let events: { runId: string; states: EnvironmentProcessState[]; event: EnvironmentEvent | null }[];
let managers: EnvironmentManager[];
let servers: http.Server[];

beforeEach(() => {
  root = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-env-'));
  ws = path.join(root, 'ws');
  fs.mkdirSync(ws);
  fs.writeFileSync(path.join(ws, 'server.mjs'), SERVER_SCRIPT);
  fs.writeFileSync(path.join(ws, 'idle.mjs'), IDLE_SCRIPT);
  fs.writeFileSync(path.join(ws, 'build.mjs'), BUILD_SCRIPT);
  sessionId = `env-test-${Math.random().toString(16).slice(2, 10)}`;
  events = [];
  managers = [];
  servers = [];
});

afterEach(async () => {
  for (const m of managers) await m.shutdown();
  await processManager.stopAllForSession(sessionId);
  for (const s of servers) await new Promise<void>((resolve) => s.close(() => resolve()));
  expect(processManager.list(sessionId).filter((p) => p.status === 'running')).toEqual([]);
  fs.rmSync(root, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
});

/** Git with an isolated config (no user identity / hooks) that never looks above the temp root. */
function isolatedGit(): Git {
  const globalConfig = path.join(root, 'gitconfig');
  if (!fs.existsSync(globalConfig)) fs.writeFileSync(globalConfig, '');
  return new Git({ env: { GIT_CONFIG_GLOBAL: globalConfig, GIT_CONFIG_NOSYSTEM: '1', GIT_CEILING_DIRECTORIES: root } });
}

function makeManager(timings: EnvironmentTimings = {}, git: Git = isolatedGit()): EnvironmentManager {
  const manager = createEnvironmentManager({
    processManager,
    getSettings: () => defaultSettings(),
    sessionIdFor: () => sessionId,
    onChange: (runId, states, event) => {
      events.push({ runId, states, event });
    },
    timings: { restartBackoffMs: [150], pollMs: 100, settleMs: 300, ...timings },
    git,
  });
  managers.push(manager);
  return manager;
}

function spec(overrides: Partial<EnvironmentProcessSpec>): EnvironmentProcessSpec {
  return {
    id: 'desk',
    name: 'Desk',
    command: 'node server.mjs 0',
    cwd: null,
    readyUrl: null,
    readyPattern: 'READY',
    readyTimeoutSeconds: 30,
    restartOnExit: true,
    keepRunningWhenPaused: true,
    ...overrides,
  };
}

function makeRun(environment: EnvironmentProcessSpec[]): ReinforceRun {
  return {
    id: `run-${Math.random().toString(16).slice(2, 10)}`,
    config: { workspace: ws, environment },
  } as unknown as ReinforceRun;
}

async function freePort(): Promise<number> {
  const server = net.createServer();
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
  const { port } = server.address() as AddressInfo;
  await new Promise<void>((resolve) => server.close(() => resolve()));
  return port;
}

async function until<T>(fn: () => T | null | undefined | false, timeoutMs = 30_000, label = 'condition'): Promise<T> {
  const started = Date.now();
  for (;;) {
    const value = fn();
    if (value) return value;
    if (Date.now() - started > timeoutMs) throw new Error(`${label} not met within ${timeoutMs} ms`);
    await new Promise((r) => setTimeout(r, 25));
  }
}

const kinds = (runId: string, processId?: string) =>
  events.filter((e) => e.runId === runId && e.event && (!processId || e.event.processId === processId)).map((e) => e.event!.kind);

const running = () => processManager.list(sessionId).filter((p) => p.status === 'running');

describe('environment manager', () => {
  it('parses ready patterns', () => {
    expect(parseReadyPattern('READY')).toBe('READY');
    expect(parseReadyPattern('/listening on \\d+/i')).toEqual(/listening on \d+/i);
    expect(parseReadyPattern('  ')).toBeNull();
  });

  it('starts a process, waits for its readyUrl, never starts a second copy and stops it by PID', async () => {
    const port = await freePort();
    const manager = makeManager();
    const run = makeRun([spec({ command: `node server.mjs ${port}`, readyPattern: null, readyUrl: `http://127.0.0.1:${port}/api` })]);

    const states = await manager.ensure(run);
    expect(states).toMatchObject([{ id: 'desk', status: 'ready', external: false, restarts: 0, error: null }]);
    expect(states[0].pid).toBeGreaterThan(0);
    expect(states[0].processId).toMatch(/^p\d+$/);
    expect(kinds(run.id)).toEqual(['started', 'ready']);
    expect(events.at(-1)!.event!.text).toBe(`Desk (node server.mjs ${port}) is ready at http://127.0.0.1:${port}/api.`);
    expect(running()).toHaveLength(1);

    await manager.ensure(run);
    expect(running()).toHaveLength(1);
    expect(kinds(run.id)).toEqual(['started', 'ready']);
    await until(() => manager.logs(run.id, 'desk', 20).includes(`READY ${port}`), 5000, 'console output');

    await manager.stop(run.id); // keepRunningWhenPaused → stays
    expect(manager.status(run.id)[0].status).toBe('ready');
    await manager.stop(run.id, { includeKeepRunning: true });
    expect(manager.status(run.id)[0]).toMatchObject({ status: 'stopped', pid: null });
    expect(processManager.get(states[0].processId!)?.status).toBe('killed');
    expect(kinds(run.id)).toEqual(['started', 'ready', 'stopped']);
  }, 60_000);

  it('becomes ready when the output matches readyPattern', async () => {
    const manager = makeManager();
    const run = makeRun([spec({ readyPattern: '/READY \\d+/' })]);
    const [state] = await manager.ensure(run);
    expect(state.status).toBe('ready');
    expect(events.at(-1)!.event).toMatchObject({ kind: 'ready', text: expect.stringContaining('its output shows') });
  }, 60_000);

  it('uses a program that already answers on readyUrl as external and never kills it', async () => {
    const server = http.createServer((_req, res) => res.end('desk'));
    servers.push(server);
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
    const { port } = server.address() as AddressInfo;
    const manager = makeManager();
    const run = makeRun([spec({ command: 'node server.mjs 0', readyPattern: null, readyUrl: `http://127.0.0.1:${port}/` })]);

    const [state] = await manager.ensure(run);
    expect(state).toMatchObject({ status: 'ready', external: true, processId: null, pid: null });
    expect(kinds(run.id)).toEqual(['external']);
    expect(processManager.list(sessionId)).toEqual([]);
    expect(manager.logs(run.id, 'desk', 10)).toMatch(/outside Somnus AI DevTool/);

    await manager.ensure(run);
    expect(kinds(run.id)).toEqual(['external']);
    await manager.stop(run.id, { includeKeepRunning: true });
    expect(manager.status(run.id)[0]).toMatchObject({ status: 'ready', external: true });
    await expect(manager.restart(run, 'desk')).rejects.toThrow(/outside Somnus AI DevTool/);
    const res = await fetch(`http://127.0.0.1:${port}/`);
    expect(await res.text()).toBe('desk');
  }, 30_000);

  it('starts an external process here when it stops answering while the run is active', async () => {
    const port = await freePort();
    const external = http.createServer((_req, res) => res.end('desk'));
    servers.push(external);
    await new Promise<void>((resolve) => external.listen(port, '127.0.0.1', () => resolve()));
    const manager = makeManager({ externalProbeMs: 150 });
    const run = makeRun([spec({ command: `node server.mjs ${port}`, readyPattern: null, readyUrl: `http://127.0.0.1:${port}/` })]);
    manager.setActive(run.id, true);
    const [state] = await manager.ensure(run);
    expect(state).toMatchObject({ status: 'ready', external: true, processId: null });
    expect(running()).toEqual([]);

    // the user closes the terminal the desk ran in
    await new Promise<void>((resolve) => external.close(() => resolve()));
    const owned = await until(() => {
      const s = manager.status(run.id)[0];
      return s.status === 'ready' && !s.external ? s : null;
    }, 30_000, 'started here');
    expect(owned.pid).toBeGreaterThan(0);
    expect(kinds(run.id)).toEqual(['external', 'crashed', 'started', 'ready']);
    expect(events.find((e) => e.event?.kind === 'crashed')!.event!.text).toMatch(/stopped answering at http:\/\/127\.0\.0\.1:\d+\/ \(it was running outside Somnus AI DevTool\) — starting it here\./);
    expect(running()).toHaveLength(1);
    const res = await fetch(`http://127.0.0.1:${port}/`);
    expect(await res.text()).toBe('ok');
  }, 60_000);

  it('restarts a process that exits while the run is active, but not while inactive', async () => {
    const manager = makeManager();
    const run = makeRun([spec({ command: 'node server.mjs 0 1500' })]);
    manager.setActive(run.id, true);
    const [first] = await manager.ensure(run);
    expect(first.status).toBe('ready');

    await until(() => kinds(run.id).filter((k) => k === 'ready').length >= 2, 30_000, 'restarted and ready again');
    expect(kinds(run.id).slice(0, 5)).toEqual(['started', 'ready', 'crashed', 'restarted', 'ready']);
    const crashed = events.find((e) => e.event?.kind === 'crashed')!.event!;
    expect(crashed.text).toMatch(/exited.*restarting in 0\.2 s/);
    const after = manager.status(run.id)[0];
    expect(after.restarts).toBeGreaterThanOrEqual(1);
    expect(after.processId).not.toBe(first.processId);

    manager.setActive(run.id, false);
    const readyCount = kinds(run.id).filter((k) => k === 'ready').length;
    await until(() => manager.status(run.id)[0].status === 'crashed', 30_000, 'exit while inactive');
    await new Promise((r) => setTimeout(r, 600));
    expect(kinds(run.id).filter((k) => k === 'ready')).toHaveLength(readyCount);
    expect(running()).toEqual([]);
  }, 60_000);

  it('marks a process failed after too many restarts within the window', async () => {
    const manager = makeManager({ maxRestarts: 2 });
    const run = makeRun([spec({ command: 'node server.mjs 0 300' })]);
    manager.setActive(run.id, true);
    await manager.ensure(run);
    const failed = await until(() => {
      const s = manager.status(run.id)[0];
      return s.status === 'failed' ? s : null;
    }, 45_000, 'failed after repeated crashes');
    expect(failed.restarts).toBe(2);
    expect(failed.error).toMatch(/Restarted 2 times/);
    expect(events.at(-1)!.event).toMatchObject({ kind: 'failed', text: expect.stringContaining('keeps crashing') });
    await new Promise((r) => setTimeout(r, 500));
    expect(manager.status(run.id)[0].status).toBe('failed');
    expect(running()).toEqual([]);
  }, 60_000);

  it('stop respects keepRunningWhenPaused unless includeKeepRunning or a process id is given', async () => {
    const manager = makeManager();
    const run = makeRun([
      spec({ id: 'desk', name: 'Desk', keepRunningWhenPaused: true }),
      spec({ id: 'worker', name: 'Worker', keepRunningWhenPaused: false }),
    ]);
    const states = await manager.ensure(run);
    expect(states.map((s) => [s.id, s.status])).toEqual([
      ['desk', 'ready'],
      ['worker', 'ready'],
    ]);
    expect(running()).toHaveLength(2);

    await manager.stop(run.id);
    expect(manager.status(run.id).map((s) => [s.id, s.status])).toEqual([
      ['desk', 'ready'],
      ['worker', 'stopped'],
    ]);
    expect(running()).toHaveLength(1);

    await manager.start(run, 'worker');
    expect(manager.status(run.id)[1].status).toBe('ready');
    await manager.stop(run.id, { processId: 'desk' });
    expect(manager.status(run.id).map((s) => s.status)).toEqual(['stopped', 'ready']);
    await manager.stop(run.id, { includeKeepRunning: true });
    expect(manager.status(run.id).map((s) => s.status)).toEqual(['stopped', 'stopped']);
    expect(running()).toEqual([]);
  }, 60_000);

  it('refuses blocked commands and reports a readiness timeout with the output tail', async () => {
    const manager = makeManager();
    const run = makeRun([
      spec({ id: 'killer', name: 'Killer', command: 'taskkill /F /IM node.exe' }),
      spec({ id: 'slow', name: 'Slow', command: 'node idle.mjs', readyPattern: 'NEVER PRINTED', readyTimeoutSeconds: 2 }),
      spec({ id: 'outside', name: 'Outside', cwd: '../elsewhere' }),
    ]);
    const states = await manager.ensure(run);
    expect(states[0]).toMatchObject({ id: 'killer', status: 'failed', processId: null });
    expect(states[0].error).toMatch(/^Blocked/);
    expect(states[1]).toMatchObject({ id: 'slow', status: 'failed', pid: null });
    expect(states[1].error).toMatch(/Not ready after 2 s: the output did not contain "NEVER PRINTED"/);
    expect(states[1].error).toContain('starting but never ready');
    expect(processManager.get(states[1].processId!)?.status).toBe('killed');
    expect(states[2]).toMatchObject({ id: 'outside', status: 'failed' });
    expect(states[2].error).toMatch(/outside the project folder/);
    expect(running()).toEqual([]);
    expect(kinds(run.id, 'killer')).toEqual(['failed']);
  }, 60_000);
});

// ───────────────────────────── §14.2 rebuild awareness ─────────────────────────────

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

/** Files a builder (or the process itself) typically writes — only real code must count. */
function writeNoise(): void {
  fs.mkdirSync(path.join(ws, 'data'), { recursive: true });
  fs.writeFileSync(path.join(ws, 'data', 'ticks.csv'), 't,v\n1,2\n');
  fs.writeFileSync(path.join(ws, 'events.jsonl'), '{"a":1}\n');
  fs.writeFileSync(path.join(ws, 'app.log'), 'line\n');
  fs.mkdirSync(path.join(ws, '.localclaude', 'live'), { recursive: true });
  fs.writeFileSync(path.join(ws, '.localclaude', 'live', 'reward.mjs'), 'export function reward() {}\n');
  fs.mkdirSync(path.join(ws, 'node_modules', 'dep'), { recursive: true });
  fs.writeFileSync(path.join(ws, 'node_modules', 'dep', 'index.js'), 'module.exports = 1;\n');
  fs.mkdirSync(path.join(ws, 'rl', 'models', 'v1'), { recursive: true });
  fs.writeFileSync(path.join(ws, 'rl', 'models', 'v1', 'policy.py'), 'x = 1\n');
  fs.writeFileSync(path.join(ws, 'params.json'), '{"threshold": 3}\n');
}

describe('rebuild awareness (§14.2)', () => {
  it('lists the code changed since the start of a process in a plain folder (mtime walk) with the exclusions', async () => {
    const manager = makeManager();
    const run = makeRun([spec({})]);
    const [state] = await manager.ensure(run);
    expect(state.status).toBe('ready');
    const specDesk = run.config.environment![0];
    expect(await manager.codeChangedSince(run, specDesk)).toEqual({ files: [], count: 0, since: expect.any(Number), method: 'mtime' });
    await sleep(40);
    fs.writeFileSync(path.join(ws, 'server.mjs'), `${SERVER_SCRIPT}// touched\n`);
    fs.mkdirSync(path.join(ws, 'lib'));
    fs.writeFileSync(path.join(ws, 'lib', 'util.mjs'), 'export const x = 1;\n');
    writeNoise();
    const report = await manager.codeChangedSince(run, specDesk, { exclude: ['rl/models'] });
    expect(report.method).toBe('mtime');
    expect([...report.files].sort()).toEqual(['lib/util.mjs', 'server.mjs']);
    expect(report.count).toBe(2);
    expect(manager.status(run.id)[0]).toMatchObject({ codeChanged: true, changedFiles: 2 });
    expect(events.at(-1)!.states[0]).toMatchObject({ codeChanged: true, changedFiles: 2 });
    // a process that never started here reports nothing
    expect(await manager.codeChangedSince(run, { ...specDesk, id: 'ghost' })).toEqual({ files: [], count: 0, since: null, method: 'none' });
    await manager.stop(run.id, { includeKeepRunning: true });
  }, 60_000);

  it('lists the code changed since the start in a git repository (tracked diff + new files, mtime-filtered)', async () => {
    const git = isolatedGit();
    await git.init(ws);
    await git.ensureIdentity(ws);
    fs.writeFileSync(path.join(ws, 'notes.txt'), 'older than the start\n'); // committed with the base
    await git.commitAll(ws, 'base');
    fs.writeFileSync(path.join(ws, 'draft.md'), 'untracked before start\n');
    const manager = makeManager({}, git);
    const run = makeRun([spec({})]);
    await manager.ensure(run);
    const specDesk = run.config.environment![0];
    const clean = await manager.codeChangedSince(run, specDesk);
    expect(clean).toMatchObject({ files: [], count: 0, method: 'git' });
    await sleep(40);
    fs.writeFileSync(path.join(ws, 'server.mjs'), `${SERVER_SCRIPT}// v2\n`); // tracked change
    fs.mkdirSync(path.join(ws, 'lib'));
    fs.writeFileSync(path.join(ws, 'lib', 'util.mjs'), 'export const x = 1;\n'); // new file
    writeNoise();
    const report = await manager.codeChangedSince(run, specDesk, { exclude: ['rl/models'] });
    expect(report.method).toBe('git');
    expect([...report.files].sort()).toEqual(['lib/util.mjs', 'server.mjs']);
    expect(report.count).toBe(2);
    // a commit in between (the engine's checkpoints) does not hide the change from the process's point of view
    await git.commitAll(ws, 'checkpoint');
    expect((await manager.codeChangedSince(run, specDesk, { exclude: ['rl/models'] })).count).toBe(2);
    await manager.stop(run.id, { includeKeepRunning: true });
  }, 60_000);

  it('runs the build command then restarts the changed process, leaves hotReload alone and only notes an external one', async () => {
    const port = await freePort();
    const external = http.createServer((_req, res) => res.end('desk'));
    servers.push(external);
    await new Promise<void>((resolve) => external.listen(port, '127.0.0.1', () => resolve()));
    const manager = makeManager();
    const run = makeRun([
      spec({ id: 'desk', name: 'Desk', buildCommand: 'node build.mjs' }),
      spec({ id: 'hot', name: 'Hot', hotReload: true }),
      spec({ id: 'ext', name: 'Ext', readyPattern: null, readyUrl: `http://127.0.0.1:${port}/` }),
    ]);
    const states = await manager.ensure(run);
    expect(states.map((s) => s.status)).toEqual(['ready', 'ready', 'ready']);
    const deskPid = states[0].pid!;
    const hotPid = states[1].pid!;
    expect((await manager.rebuildIfChanged(run, { reason: 'nothing changed' })).map((r) => r.action)).toEqual(['unchanged', 'unchanged', 'unchanged']);
    expect(fs.existsSync(path.join(ws, 'data', 'built.txt'))).toBe(false);

    await sleep(40);
    fs.writeFileSync(path.join(ws, 'server.mjs'), `${SERVER_SCRIPT}// v2\n`);
    const reports = await manager.rebuildIfChanged(run, { reason: 'after the builder session' });
    expect(reports.map((r) => r.action)).toEqual(['rebuilt', 'hot_reload', 'external']);
    expect(reports[0]).toMatchObject({ built: true, changedCount: 1, changedFiles: ['server.mjs'], error: null });
    expect(fs.existsSync(path.join(ws, 'data', 'built.txt'))).toBe(true); // build outputs live in an excluded folder, so they never count as code
    const after = manager.status(run.id);
    expect(after[0]).toMatchObject({ status: 'ready', restarts: 1, codeChanged: false, changedFiles: 0 });
    expect(after[0].pid).not.toBe(deskPid);
    expect(after[1]).toMatchObject({ status: 'ready', restarts: 0, pid: hotPid, codeChanged: true, changedFiles: 1 });
    expect(after[2]).toMatchObject({ status: 'ready', external: true, codeChanged: true });
    expect(kinds(run.id, 'desk')).toEqual(['started', 'ready', 'restarted', 'ready', 'rebuilt']);
    const rebuilt = events.find((e) => e.event?.kind === 'rebuilt')!.event!;
    expect(rebuilt.text).toMatch(/^Rebuilt and restarted Desk to load 1 changed file \(server\.mjs\) \(`node build\.mjs`\) — after the builder session\./);
    expect(kinds(run.id, 'ext')).toEqual(['external', 'external']);
    expect(events.filter((e) => e.event?.processId === 'ext').at(-1)!.event!.text).toMatch(/may be running old code — 1 changed file \(server\.mjs\)/);
    // the build ran as a visible console process of the session and has exited
    const build = processManager.list(sessionId).find((p) => p.name === 'Desk build');
    expect(build).toBeDefined();
    expect(build!.status).not.toBe('running');
    expect(processManager.readOutput(build!.id, { tailLines: 5 })).toContain('build ok');
    // the second call finds nothing new
    expect((await manager.rebuildIfChanged(run, { reason: 'again' })).map((r) => r.action)).toEqual(['unchanged', 'hot_reload', 'external']);
    await manager.stop(run.id, { includeKeepRunning: true });
    expect((await manager.rebuildIfChanged(run, { reason: 'stopped' })).map((r) => r.action)).toEqual(['not_running', 'not_running', 'external']);
  }, 90_000);

  it('keeps the old process running when the build fails and reports the failure with the output tail', async () => {
    const manager = makeManager();
    const run = makeRun([spec({ buildCommand: 'node build.mjs fail' })]);
    const [state] = await manager.ensure(run);
    const pid = state.pid!;
    await sleep(40);
    fs.writeFileSync(path.join(ws, 'server.mjs'), `${SERVER_SCRIPT}// v3\n`);
    const [report] = await manager.rebuildIfChanged(run, { reason: 'after the builder session' });
    expect(report).toMatchObject({ action: 'build_failed', built: false, changedCount: 1, error: expect.stringMatching(/exited with code 1/), outputTail: expect.stringContaining('build broke') });
    expect(manager.status(run.id)[0]).toMatchObject({ status: 'ready', pid, restarts: 0, codeChanged: true });
    expect(kinds(run.id)).toEqual(['started', 'ready', 'build_failed']);
    expect(events.at(-1)!.event!.text).toMatch(/the build \(`node build\.mjs fail`\) failed after 1 changed file \(server\.mjs\).*keeps running on the old code/s);
    expect(events.at(-1)!.event!.text).toContain('build broke');
    // a refused build command never runs
    run.config.environment = [spec({ buildCommand: 'taskkill /F /IM node.exe' })];
    const [refused] = await manager.rebuildIfChanged(run, { reason: 'x' });
    expect(refused).toMatchObject({ action: 'build_failed', error: expect.stringMatching(/refused/) });
    expect(manager.status(run.id)[0].pid).toBe(pid);
    await manager.stop(run.id, { includeKeepRunning: true });
  }, 60_000);
});
