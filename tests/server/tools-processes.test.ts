import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type { GlobalSettings, ProcessInfo, TodoItem, ToolDisplay } from '../../src/shared/protocol';
import type { ToolContext } from '../../src/server/tools/types';
import {
  listProcessesTool,
  processManager,
  readProcessOutputTool,
  startProcessTool,
  stopProcessTool,
} from '../../src/server/tools/processes';

const SETTINGS: GlobalSettings = {
  ollamaUrl: 'http://127.0.0.1:11434',
  defaultChatModel: null,
  defaultCodeModel: null,
  defaultEffort: 'medium',
  defaultContextWindow: 32768,
  defaultPermissionMode: 'default',
  keepAlive: '30m',
  maxAgentTurns: 50,
  autoCompact: true,
  compactThreshold: 0.8,
  commandTimeoutMs: 120000,
  theme: 'system',
  recentWorkspaces: [],
  chatSystemPrompt: '',
  codeSystemPrompt: '',
  shell: 'powershell',
  visionModel: null,
  autoVisionRouting: true,
  enableTerminalTools: true,
  enableBrowserTools: true,
  enableVisionTools: true,
  enableMcpTools: true,
  browserChannel: 'auto',
  browserExecutablePath: '',
  browserHeadless: true,
  browserViewport: { width: 1280, height: 800 },
  followAgentPanels: true,
  huggingfaceToken: '',
  huggingfaceTokenSet: false,
  trainingDevice: 'auto',
};

type TestCtx = ToolContext & { outputs: string[] };

function makeCtx(workspace: string, overrides: Partial<ToolContext> = {}): TestCtx {
  const ctx: TestCtx = {
    sessionId: 'sess-proc',
    workspace,
    signal: new AbortController().signal,
    settings: SETTINGS,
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

function isAlive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch (err) {
    return (err as NodeJS.ErrnoException).code === 'EPERM';
  }
}

async function waitUntil(fn: () => boolean, ms: number): Promise<boolean> {
  const end = Date.now() + ms;
  while (Date.now() < end) {
    if (fn()) return true;
    await new Promise((r) => setTimeout(r, 100));
  }
  return fn();
}

const SERVER_JS = `
const http = require('http');
const server = http.createServer((req, res) => {
  console.log('request ' + req.url);
  res.end('ok');
});
server.listen(0, '127.0.0.1', () => console.log('PID=' + process.pid + ' listening on ' + server.address().port));
`;

let ws: string;
beforeAll(() => {
  ws = fs.realpathSync.native(fs.mkdtempSync(path.join(os.tmpdir(), 'lc-proc-')));
  fs.writeFileSync(path.join(ws, 'server.cjs'), SERVER_JS);
});
afterAll(async () => {
  await processManager.stopAll();
  fs.rmSync(ws, { recursive: true, force: true });
});

describe('background processes', () => {
  it('starts a server, waits for it, reads new output, lists and stops it (tree killed, port released)', async () => {
    const ctx = makeCtx(ws);
    const r = await startProcessTool.execute({ command: 'node server.cjs', wait_for: 'listening on', wait_ms: 30000 }, ctx);
    expect(r.isError).toBe(false);
    expect(r.content).toMatch(/Status: running — the output matched wait_for "listening on"/);
    const match = /PID=(\d+) listening on (\d+)/.exec(r.content);
    expect(match).not.toBeNull();
    const nodePid = Number(match![1]);
    const port = Number(match![2]);
    const display = r.display as Extract<ToolDisplay, { kind: 'process' }>;
    expect(display.kind).toBe('process');
    expect(display.status).toBe('running');
    const id = display.processId;
    expect(id).toMatch(/^p\d+$/);
    expect(ctx.outputs.join('')).toContain('listening on');

    const res = await fetch(`http://127.0.0.1:${port}/hello`);
    expect(await res.text()).toBe('ok');
    expect(await waitUntil(() => processManager.readOutput(id).includes('request /hello'), 10000)).toBe(true);

    const fresh = await readProcessOutputTool.execute({ process_id: id }, ctx);
    expect(fresh.content).toContain('running');
    expect(fresh.content).toContain('request /hello');
    expect(fresh.content).not.toContain('listening on');

    const again = await readProcessOutputTool.execute({ process_id: id }, ctx);
    expect(again.content).toContain('(no new output since the last read)');

    const all = await readProcessOutputTool.execute({ process_id: id, only_new: false }, ctx);
    expect(all.content).toContain('listening on');
    expect(all.content).toContain('request /hello');

    const numericId = await readProcessOutputTool.execute({ process_id: id.slice(1) }, ctx);
    expect(numericId.isError).toBeFalsy();

    const listed = await listProcessesTool.execute({}, ctx);
    expect(listed.content).toContain(id);
    expect(listed.content).toContain('node server.cjs');

    const otherSession = makeCtx(ws, { sessionId: 'someone-else' });
    const denied = await readProcessOutputTool.execute({ process_id: id }, otherSession);
    expect(denied.isError).toBe(true);
    expect(denied.content).toContain(`no process "${id}" in this session`);

    const stopped = await stopProcessTool.execute({ process_id: id }, ctx);
    expect(stopped.content).toContain(`Stopped process ${id}`);
    expect(stopped.content).toContain('listening on');
    expect(processManager.get(id)?.status).toBe('killed');
    expect(await waitUntil(() => !isAlive(nodePid), 5000)).toBe(true);
    await expect(fetch(`http://127.0.0.1:${port}/`)).rejects.toThrow();

    const stoppedAgain = await stopProcessTool.execute({ process_id: id }, ctx);
    expect(stoppedAgain.content).toContain('was not running');
  });

  it('supports /regex/ wait_for and warns about duplicates', async () => {
    const ctx = makeCtx(ws, { sessionId: 'sess-regex' });
    const first = await startProcessTool.execute({ command: 'node server.cjs', wait_for: '/listening on \\d+/' }, ctx);
    expect(first.content).toContain('matched wait_for');
    const second = await startProcessTool.execute({ command: 'node server.cjs', wait_for: '/listening on \\d+/' }, ctx);
    expect(second.content).toContain('was already running the same command');
    await processManager.stopAllForSession('sess-regex');
    expect(processManager.list('sess-regex').every((p) => p.status === 'killed')).toBe(true);
  });

  it('reports a process that exits with an error', async () => {
    const ctx = makeCtx(ws);
    const r = await startProcessTool.execute(
      { command: `node -e "console.error('boom happened'); process.exit(2)"`, wait_for: 'never printed', wait_ms: 20000 },
      ctx,
    );
    expect(r.isError).toBe(true);
    expect(r.content).toContain('Status: exited with code 2');
    expect(r.content).toContain('boom happened');
  });

  it('returns once output settles when wait_for is omitted', async () => {
    const ctx = makeCtx(ws, { sessionId: 'sess-quiet' });
    const started = Date.now();
    const r = await startProcessTool.execute(
      { command: `node -e "console.log('ready now'); setInterval(() => {}, 1000)"`, wait_ms: 30000 },
      ctx,
    );
    expect(Date.now() - started).toBeLessThan(20000);
    expect(r.content).toContain('output settled');
    expect(r.content).toContain('ready now');
    await processManager.stopAllForSession('sess-quiet');
  });

  it('rejects an invalid wait_for regex and unknown process ids', async () => {
    const ctx = makeCtx(ws);
    const bad = await startProcessTool.execute({ command: 'node server.cjs', wait_for: '/(unclosed/' }, ctx);
    expect(bad.isError).toBe(true);
    expect(bad.content).toContain('invalid wait_for regular expression');
    const unknown = await stopProcessTool.execute({ process_id: 'p99999' }, ctx);
    expect(unknown.isError).toBe(true);
  });

  it('stops the process when the start is aborted', async () => {
    const controller = new AbortController();
    const ctx = makeCtx(ws, { sessionId: 'sess-abort', signal: controller.signal });
    const promise = startProcessTool.execute(
      { command: `node -e "setInterval(() => {}, 1000)"`, wait_for: 'never', wait_ms: 30000 },
      ctx,
    );
    await waitUntil(() => processManager.list('sess-abort').length > 0, 5000);
    controller.abort();
    await expect(promise).rejects.toMatchObject({ name: 'AbortError' });
    const [info] = processManager.list('sess-abort');
    expect(info.status).toBe('killed');
  });
});

describe('processManager', () => {
  it('notifies onChange listeners on start and exit', async () => {
    const events: ProcessInfo[][] = [];
    const unsubscribe = processManager.onChange((list) => events.push(list));
    const info = processManager.start({
      sessionId: 'sess-change',
      command: `node -e "setTimeout(() => console.log('bye'), 300)"`,
      cwd: ws,
      shell: 'powershell',
    });
    expect(info.status).toBe('running');
    expect(info.pid).toBeGreaterThan(0);
    const outcome = await processManager.waitFor(info.id, null, 20000);
    unsubscribe();
    expect(outcome).toBe('exited');
    expect(events.some((l) => l.some((p) => p.id === info.id && p.status === 'running'))).toBe(true);
    expect(events.some((l) => l.some((p) => p.id === info.id && p.status === 'exited' && p.exitCode === 0))).toBe(true);
    expect(processManager.readOutput(info.id)).toContain('bye');
  });

  it('times out waitFor and honors an abort signal', async () => {
    const info = processManager.start({
      sessionId: 'sess-wait',
      command: `node -e "setInterval(() => {}, 1000)"`,
      cwd: ws,
      shell: 'powershell',
    });
    expect(await processManager.waitFor(info.id, 'never', 500)).toBe('timeout');
    const controller = new AbortController();
    const pending = processManager.waitFor(info.id, 'never', 30000, controller.signal);
    controller.abort();
    expect(await pending).toBe('aborted');
    const stopped = await processManager.stop(info.id);
    expect(stopped?.status).toBe('killed');
    expect(stopped?.endedAt).not.toBeNull();
  });

  it('bounds the output buffer and keeps the latest lines', async () => {
    const info = processManager.start({
      sessionId: 'sess-big',
      command: `node -e "for (let i = 0; i < 20000; i++) console.log('line ' + i + ' ' + 'x'.repeat(50))"`,
      cwd: ws,
      shell: 'powershell',
    });
    expect(await processManager.waitFor(info.id, null, 60000)).toBe('exited');
    const everything = processManager.readOutput(info.id, { tailLines: 0 });
    expect(everything.length).toBeLessThanOrEqual(512 * 1024 + 100);
    expect(everything).toContain('line 19999');
    expect(everything).not.toContain('line 0 x');
    const tail = processManager.readOutput(info.id, { tailLines: 5 });
    expect(tail.trimEnd().split('\n')).toHaveLength(6);
    expect(tail).toContain('earlier lines omitted');
  });
});
