import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';
import type { GlobalSettings, TodoItem, ToolDisplay } from '../../src/shared/protocol';
import type { ToolContext } from '../../src/server/tools/types';
import { terminalManager } from '../../src/server/terminals/manager';

// The command guard has its own tests; here it only needs a predictable verdict.
vi.mock('../../src/server/tools/commandGuard', () => ({
  checkCommandSafety: (command: string) =>
    /stop-process\s+-name\s+node/i.test(command)
      ? {
          ok: false,
          reason: 'Blocked: this would also kill LocalClaude itself (node.exe) or Ollama.',
        }
      : { ok: true },
  getProtectedPids: async () => [process.pid],
}));

const { resolveTerminalKey, terminalTool } = await import('../../src/server/tools/terminal');

const IS_WIN = process.platform === 'win32';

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
  theme: 'dark',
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

const ASK_JS = `
const readline = require('readline');
const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
rl.question('What is your name? ', (name) => {
  console.log('Hello, ' + name + '!');
  rl.close();
});
`;

let ws: string;
let counter = 0;

function makeCtx(overrides: Partial<ToolContext> = {}): ToolContext {
  return {
    sessionId: `sess-tool-${++counter}`,
    workspace: ws,
    signal: new AbortController().signal,
    settings: SETTINGS,
    onOutput() {},
    askUser: async () => '',
    setTodos(_todos: TodoItem[]) {},
    maxOutputChars: 20000,
    ...overrides,
  };
}

type TerminalDisplay = Extract<ToolDisplay, { kind: 'terminal' }>;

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

beforeAll(() => {
  ws = fs.realpathSync.native(fs.mkdtempSync(path.join(os.tmpdir(), 'lc-term-tool-')));
  fs.writeFileSync(path.join(ws, 'ask.js'), ASK_JS);
  fs.mkdirSync(path.join(ws, 'sub'));
});

afterAll(async () => {
  await terminalManager.killAll();
  fs.rmSync(ws, { recursive: true, force: true });
});

describe('terminal tool definition', () => {
  it('is a single tool with actions and a short description', () => {
    expect(terminalTool.name).toBe('terminal');
    expect(terminalTool.parameters.required).toEqual(['action']);
    expect((terminalTool.parameters.properties.action as { enum: string[] }).enum).toEqual(['open', 'send', 'read', 'close', 'list']);
    expect(terminalTool.description).toContain('run_command');
    expect(terminalTool.description).toContain('start_process');
    expect(terminalTool.description.length).toBeLessThan(1000);
    expect(terminalTool.permission).toBe('execute');
    expect(terminalTool.allowedInPlanMode).toBe(true);
  });

  it('declares per-action permission targets', () => {
    const ctx = { sessionId: 'perm-session', workspace: 'C:\\ws' };
    const target = terminalTool.permissionTarget!;
    expect(target({ action: 'open', command: 'npm init' }, ctx)).toEqual({ cls: 'execute', command: 'npm init', description: 'npm init' });
    expect(target({ action: 'open' }, ctx)).toMatchObject({
      cls: 'execute',
      rule: 'execute:terminal',
      label: 'Always allow terminal input in this session',
    });
    expect(target({ action: 'send', terminal_id: 't1', input: 'y' }, ctx)).toMatchObject({
      cls: 'execute',
      rule: 'execute:terminal',
      label: 'Always allow terminal input in this session',
    });
    expect(target({ action: 'send', terminal_id: 't1', key: 'ctrl+c' }, ctx)).toMatchObject({ cls: 'execute', rule: 'execute:terminal' });
    expect(target({ action: 'read', terminal_id: 't1' }, ctx)).toEqual({ cls: 'read' });
    expect(target({ action: 'list' }, ctx)).toEqual({ cls: 'read' });
    expect(target({ action: 'close', terminal_id: 't1' }, ctx)).toEqual({ cls: 'read' });
    // blocked commands are refused by execute() without asking the user first
    expect(target({ action: 'open', command: 'Stop-Process -Name node -Force' }, ctx).cls).toBe('read');
  });

  it('describes calls for the UI', () => {
    expect(terminalTool.describe({ action: 'open', command: 'npm init' })).toBe('Run npm init in a terminal');
    expect(terminalTool.describe({ action: 'open' })).toBe('Open a terminal');
    expect(terminalTool.describe({ action: 'send', terminal_id: 't2', input: 'Ada' })).toBe('Type "Ada" in t2');
    expect(terminalTool.describe({ action: 'send', terminal_id: 't2', key: 'ctrl+c' })).toBe('Press Ctrl+C in t2');
    expect(terminalTool.describe({ action: 'read', terminal_id: 't2' })).toBe('Read terminal t2');
    expect(terminalTool.describe({ action: 'list' })).toBe('List terminals');
  });

  it('resolves key names and aliases', () => {
    expect(resolveTerminalKey('ctrl+c')?.seq).toBe('\x03');
    expect(resolveTerminalKey('Ctrl+C')?.label).toBe('Ctrl+C');
    expect(resolveTerminalKey('^C')?.seq).toBe('\x03');
    expect(resolveTerminalKey('control-d')?.seq).toBe('\x04');
    expect(resolveTerminalKey('ESC')?.seq).toBe('\x1b');
    expect(resolveTerminalKey('arrow_up')?.seq).toBe('\x1b[A');
    expect(resolveTerminalKey('Return')?.seq).toBe('\r');
    expect(resolveTerminalKey('ctrl+l')?.seq).toBe('\x0c');
    expect(resolveTerminalKey('y')?.seq).toBe('y');
    expect(resolveTerminalKey('bogus')).toBeNull();
  });

  it('reports invalid calls with actionable errors', async () => {
    const ctx = makeCtx();
    const bad = await terminalTool.execute({ action: 'dance' }, ctx);
    expect(bad.isError).toBe(true);
    expect(bad.content).toContain('"action" must be one of open, send, read, close, list');

    const noId = await terminalTool.execute({ action: 'read' }, ctx);
    expect(noId.isError).toBe(true);
    expect(noId.content).toContain('"terminal_id" is required');
    expect(noId.content).toContain('no terminals in this session');

    const unknown = await terminalTool.execute({ action: 'send', terminal_id: 't9999', input: 'x' }, ctx);
    expect(unknown.isError).toBe(true);
    expect(unknown.content).toContain('no terminal "t9999"');

    const list = await terminalTool.execute({ action: 'list' }, ctx);
    expect(list.content).toContain('No terminals in this session');

    const badCwd = await terminalTool.execute({ action: 'open', cwd: 'missing-dir' }, ctx);
    expect(badCwd.isError).toBe(true);
    expect(badCwd.content).toContain('working directory not found');

    const badRegex = await terminalTool.execute({ action: 'open', wait_for: '/(unclosed/' }, ctx);
    expect(badRegex.isError).toBe(true);
    expect(badRegex.content).toContain('invalid wait_for regular expression');
    expect(terminalManager.list(ctx.sessionId)).toEqual([]);
  });
});

describe.runIf(IS_WIN)('terminal tool (ConPTY)', () => {
  it('opens a terminal, runs an interactive program and answers its prompt', async () => {
    const ctx = makeCtx();
    const opened = await terminalTool.execute({ action: 'open', command: 'node ask.js', wait_ms: 20000 }, ctx);
    expect(opened.isError).toBeFalsy();
    const id = (opened.display as TerminalDisplay).terminalId;
    expect(id).toMatch(/^t\d+$/);
    expect(opened.content).toMatch(new RegExp(`^Opened terminal ${id} "Terminal 1" \\(PowerShell, cwd: \\.\\)`));
    expect(opened.content).toContain('Typed: node ask.js');
    expect(opened.content).toContain('may be waiting for input');
    expect(opened.content).toContain('What is your name?');
    expect(opened.display).toMatchObject({ kind: 'terminal', terminalId: id, name: 'Terminal 1', action: 'open', input: 'node ask.js' });
    expect((opened.display as TerminalDisplay).screen).toContain('What is your name?');

    const answered = await terminalTool.execute({ action: 'send', terminal_id: id, input: 'Ada', wait_ms: 20000 }, ctx);
    expect(answered.isError).toBeFalsy();
    expect(answered.content).toContain(`Typed "Ada" + Enter in ${id} "Terminal 1".`);
    expect(answered.content).toContain('Hello, Ada!');
    expect(answered.content).toContain('the shell prompt is back');
    expect(answered.content).not.toMatch(/\x1b/);
    expect(answered.display).toMatchObject({ kind: 'terminal', action: 'send', input: 'Ada' });

    const listed = await terminalTool.execute({ action: 'list' }, ctx);
    expect(listed.content).toContain(`${id}  "Terminal 1"  running`);
    expect(listed.content).toContain('opened by you');

    const read = await terminalTool.execute({ action: 'read', terminal_id: id.slice(1), lines: 5 }, ctx);
    expect(read.isError).toBeFalsy();
    expect(read.content).toContain('Screen (last 5 lines):');
    expect(read.content).toContain('Hello, Ada!');
    expect(read.display).toMatchObject({ kind: 'terminal', action: 'read', input: null });

    const other = await terminalTool.execute({ action: 'read', terminal_id: id }, makeCtx());
    expect(other.isError).toBe(true);
    expect(other.content).toContain(`no terminal "${id}" in this session`);

    const pid = terminalManager.get(id)!.pid!;
    const closed = await terminalTool.execute({ action: 'close', terminal_id: id }, ctx);
    expect(closed.content).toContain(`Closed terminal ${id} "Terminal 1"; its shell and every program running in it were stopped.`);
    expect(closed.display).toMatchObject({ kind: 'terminal', action: 'close' });
    expect(await waitUntil(() => !isAlive(pid), 10000)).toBe(true);
    const afterClose = await terminalTool.execute({ action: 'send', terminal_id: id, input: 'x' }, ctx);
    expect(afterClose.isError).toBe(true);
  }, 90000);

  it('presses Ctrl+C to interrupt a running command and waits for text with wait_for', async () => {
    const ctx = makeCtx();
    const opened = await terminalTool.execute({ action: 'open', name: 'sleeper', cwd: 'sub' }, ctx);
    expect(opened.content).toContain('"sleeper"');
    expect(opened.content).toContain('cwd: sub');
    expect(opened.content).toContain('Status: ready for input.');
    const id = (opened.display as TerminalDisplay).terminalId;

    const sleeping = await terminalTool.execute({ action: 'send', terminal_id: id, input: 'Start-Sleep 30', wait_ms: 1500 }, ctx);
    expect(sleeping.content).toContain('still running after');

    const interrupted = await terminalTool.execute({ action: 'send', terminal_id: id, key: 'ctrl+c', wait_ms: 3000 }, ctx);
    expect(interrupted.isError).toBeFalsy();
    expect(interrupted.content).toContain(`Pressed Ctrl+C in ${id} "sleeper".`);
    expect(interrupted.display).toMatchObject({ kind: 'terminal', action: 'key', input: 'Ctrl+C' });

    const started = Date.now();
    const after = await terminalTool.execute(
      { action: 'send', terminal_id: id, input: 'Write-Output done-after', wait_for: '/^done-after$/m', wait_ms: 20000 },
      ctx,
    );
    expect(after.content).toContain('wait_for "/^done-after$/m" appeared after');
    expect(after.content).toMatch(/^done-after$/m);
    expect(Date.now() - started).toBeLessThan(20000);
    await terminalTool.execute({ action: 'close', terminal_id: id }, ctx);
  }, 90000);

  it('blocks dangerous commands, also when typed in pieces', async () => {
    const ctx = makeCtx();
    const blockedOpen = await terminalTool.execute({ action: 'open', command: 'Stop-Process -Name node -Force' }, ctx);
    expect(blockedOpen.isError).toBe(true);
    expect(blockedOpen.content).toContain('Blocked');
    expect(terminalManager.list(ctx.sessionId)).toEqual([]);

    const opened = await terminalTool.execute({ action: 'open' }, ctx);
    const id = (opened.display as TerminalDisplay).terminalId;
    const blockedSend = await terminalTool.execute({ action: 'send', terminal_id: id, input: 'Get-Process | Stop-Process -Name node' }, ctx);
    expect(blockedSend.isError).toBe(true);
    expect(blockedSend.content).toContain('Blocked');

    const partial = await terminalTool.execute(
      { action: 'send', terminal_id: id, input: 'Stop-Process -Na', press_enter: false, wait_ms: 500 },
      ctx,
    );
    expect(partial.isError).toBeFalsy();
    const rest = await terminalTool.execute({ action: 'send', terminal_id: id, input: 'me node -Force' }, ctx);
    expect(rest.isError).toBe(true);
    expect(rest.content).toContain('Blocked');
    expect(
      terminalTool.permissionTarget!({ action: 'send', terminal_id: id, input: 'me node' }, { sessionId: ctx.sessionId, workspace: ws }).cls,
    ).toBe('read');

    // Ctrl+C discards the partial line, after which normal input works again
    await terminalTool.execute({ action: 'send', terminal_id: id, key: 'ctrl+c', wait_ms: 1500 }, ctx);
    const ok = await terminalTool.execute({ action: 'send', terminal_id: id, input: 'Write-Output fine', wait_for: '/^fine$/m', wait_ms: 20000 }, ctx);
    expect(ok.isError).toBeFalsy();
    expect(ok.content).toMatch(/^fine$/m);
    await terminalTool.execute({ action: 'close', terminal_id: id }, ctx);
  }, 90000);

  it('reports a shell that exits and refuses input afterwards', async () => {
    const ctx = makeCtx();
    const opened = await terminalTool.execute({ action: 'open', command: 'exit 4', wait_ms: 20000 }, ctx);
    expect(opened.isError).toBe(true);
    expect(opened.content).toContain("the terminal's shell exited with code 4");
    const id = (opened.display as TerminalDisplay).terminalId;
    const send = await terminalTool.execute({ action: 'send', terminal_id: id, input: 'hello' }, ctx);
    expect(send.isError).toBe(true);
    expect(send.content).toContain('has exited with code 4');
    const listed = await terminalTool.execute({ action: 'list' }, ctx);
    expect(listed.content).toContain('exited with code 4');
    await terminalTool.execute({ action: 'close', terminal_id: id }, ctx);
    expect(terminalManager.list(ctx.sessionId)).toEqual([]);
  }, 60000);

  it('does not close terminals the user opened', async () => {
    const ctx = makeCtx();
    const info = terminalManager.create({ sessionId: ctx.sessionId, cwd: ws, shell: 'powershell', createdBy: 'user' });
    const listed = await terminalTool.execute({ action: 'list' }, ctx);
    expect(listed.content).toContain('opened by the user');
    const closed = await terminalTool.execute({ action: 'close', terminal_id: info.id }, ctx);
    expect(closed.isError).toBe(true);
    expect(closed.content).toContain('opened by the user');
    expect(terminalManager.get(info.id)).toBeDefined();
    await terminalManager.kill(info.id);
  }, 60000);

  it('interrupts the command and rethrows when the run is aborted', async () => {
    const controller = new AbortController();
    const ctx = makeCtx({ signal: controller.signal });
    const promise = terminalTool.execute(
      { action: 'open', command: `node -e "setTimeout(() => console.log('never'), 60000)"`, wait_for: 'never-printed', wait_ms: 60000 },
      ctx,
    );
    // abort once the command was typed and node runs (an abort while the shell is still starting closes the terminal)
    expect(
      await waitUntil(() => {
        const [t] = terminalManager.list(ctx.sessionId);
        return !!t && terminalManager.readScreen(t.id).includes("console.log('never')");
      }, 30000),
    ).toBe(true);
    await new Promise((r) => setTimeout(r, 1500));
    controller.abort();
    await expect(promise).rejects.toMatchObject({ name: 'AbortError' });
    const [info] = terminalManager.list(ctx.sessionId);
    expect(info.status).toBe('running');
    // Ctrl+C was sent: the prompt comes back
    expect(await waitUntil(() => /^PS .*>$/.test(terminalManager.readScreen(info.id, 1)), 15000)).toBe(true);
    await terminalManager.kill(info.id);
  }, 60000);
});
