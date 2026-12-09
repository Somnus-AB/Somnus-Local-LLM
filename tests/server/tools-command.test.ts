import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type { GlobalSettings, TodoItem, ToolDisplay } from '../../src/shared/protocol';
import type { ToolContext } from '../../src/server/tools/types';
import { execShellCommand, requestedShell, runCommandTool } from '../../src/server/tools/command';
import { findGitBash } from '../../src/server/tools/shell';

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

type TestCtx = ToolContext & { outputs: string[]; todos: TodoItem[] | null };

function makeCtx(workspace: string, overrides: Partial<ToolContext> = {}): TestCtx {
  const ctx: TestCtx = {
    sessionId: 'sess-command',
    workspace,
    signal: new AbortController().signal,
    settings: SETTINGS,
    outputs: [],
    todos: null,
    onOutput(chunk: string) {
      ctx.outputs.push(chunk);
    },
    askUser: async () => 'yes',
    setTodos(todos: TodoItem[]) {
      ctx.todos = todos;
    },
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

const HANG_COMMAND = `node -e "console.log('PID=' + process.pid); setInterval(() => {}, 1000)"`;

let ws: string;
beforeAll(() => {
  ws = fs.realpathSync.native(fs.mkdtempSync(path.join(os.tmpdir(), 'lc-cmd-')));
  fs.mkdirSync(path.join(ws, 'sub dir'));
});
afterAll(() => fs.rmSync(ws, { recursive: true, force: true }));

describe('run_command', () => {
  it('runs echo and reports exit code 0', async () => {
    const ctx = makeCtx(ws);
    const r = await runCommandTool.execute({ command: 'echo hello' }, ctx);
    expect(r.isError).toBe(false);
    expect(r.content).toMatch(/^Exit code: 0\n\nhello/);
    const display = r.display as Extract<ToolDisplay, { kind: 'command' }>;
    expect(display.kind).toBe('command');
    expect(display.exitCode).toBe(0);
    expect(display.cwd).toBe('.');
    expect(display.output).toContain('hello');
    expect(ctx.outputs.join('')).toContain('hello');
  });

  it('accepts a per-call shell on Windows (bash syntax works when Git Bash is installed)', async () => {
    expect(requestedShell('bash')).toBe('bash');
    expect(requestedShell('powershell')).toBe('powershell');
    expect(requestedShell('zsh')).toBeNull();
    if (process.platform !== 'win32') return;
    const schema = runCommandTool.parameters as { properties: Record<string, { enum?: string[] }> };
    expect(schema.properties.shell.enum).toEqual(['powershell', 'bash', 'cmd']);
    const r = await runCommandTool.execute({ command: 'echo one && echo two', shell: 'bash' }, makeCtx(ws));
    if (findGitBash()) {
      expect(r.isError).toBe(false);
      expect(r.content).toMatch(/one\r?\ntwo/);
    }
    const ps = await runCommandTool.execute({ command: 'Write-Output "ps-ok"', shell: 'powershell' }, makeCtx(ws));
    expect(ps.content).toContain('ps-ok');
  });

  it('propagates an explicit exit code', async () => {
    const r = await runCommandTool.execute({ command: 'exit 3' }, makeCtx(ws));
    expect(r.isError).toBe(true);
    expect(r.content).toMatch(/^Exit code: 3/);
  });

  it("propagates a native command's non-zero exit code and keeps its output", async () => {
    const r = await runCommandTool.execute(
      { command: `node -e "console.log('before failing'); process.exit(4)"` },
      makeCtx(ws),
    );
    expect(r.isError).toBe(true);
    expect(r.content).toMatch(/^Exit code: 4/);
    expect(r.content).toContain('before failing');
  });

  it('chains commands with ; and uses the exit code of the chain', async () => {
    const r = await runCommandTool.execute({ command: 'echo one; echo two' }, makeCtx(ws));
    expect(r.isError).toBe(false);
    expect(r.content).toMatch(/one\r?\n?two|one\ntwo/);
    const failingLast = await runCommandTool.execute({ command: `echo first; node -e "process.exit(5)"` }, makeCtx(ws));
    expect(failingLast.content).toMatch(/^Exit code: 5/);
    expect(failingLast.content).toContain('first');
  });

  it('decodes UTF-8 output', async () => {
    const r = await runCommandTool.execute({ command: `node -e "console.log('héllo ✓ 日本')"` }, makeCtx(ws));
    expect(r.content).toContain('héllo ✓ 日本');
  });

  it.runIf(IS_WIN)('makes PowerShell cmdlet errors fail with exit code 1', async () => {
    const r = await runCommandTool.execute({ command: 'Get-Item C:\\definitely-not-here-lc-4821' }, makeCtx(ws));
    expect(r.isError).toBe(true);
    expect(r.content).toMatch(/^Exit code: 1/);
    expect(r.content).toContain('Cannot find path');
  });

  it.runIf(IS_WIN)('does not treat stderr output under 2>&1 as a failure', async () => {
    const r = await runCommandTool.execute({ command: `node -e "console.error('warning on stderr')" 2>&1` }, makeCtx(ws));
    expect(r.content).toMatch(/^Exit code: 0/);
    expect(r.content).toContain('warning on stderr');
  });

  it.runIf(IS_WIN)('explains that && is not supported by PowerShell 5.1', async () => {
    const r = await runCommandTool.execute({ command: 'echo one && echo two' }, makeCtx(ws));
    expect(r.isError).toBe(true);
    expect(r.content).toContain('does not support `&&`');
  });

  it('kills the whole process tree on timeout and suggests start_process for servers', async () => {
    const ctx = makeCtx(ws);
    const started = Date.now();
    const r = await runCommandTool.execute({ command: `${HANG_COMMAND} # dev server`, timeout_ms: 4000 }, ctx);
    expect(Date.now() - started).toBeLessThan(15000);
    expect(r.isError).toBe(true);
    expect(r.content).toMatch(/^Exit code: none \(timed out after 4s — the process was killed\)/);
    expect(r.content).toContain('start_process');
    const match = /PID=(\d+)/.exec(r.content);
    expect(match).not.toBeNull();
    const pid = Number(match![1]);
    expect(await waitUntil(() => !isAlive(pid), 5000)).toBe(true);
    const display = r.display as Extract<ToolDisplay, { kind: 'command' }>;
    expect(display.timedOut).toBe(true);
    expect(display.exitCode).toBeNull();
  });

  it('streams output chunks while the command runs', async () => {
    const times: number[] = [];
    const ctx = makeCtx(ws);
    ctx.onOutput = (chunk) => {
      ctx.outputs.push(chunk);
      times.push(Date.now());
    };
    const r = await runCommandTool.execute(
      {
        command: `node -e "let i = 0; const t = setInterval(() => { console.log('tick' + i); if (++i === 4) clearInterval(t); }, 400)"`,
      },
      ctx,
    );
    const finished = Date.now();
    expect(r.content).toMatch(/tick0[\s\S]*tick3/);
    expect(ctx.outputs.length).toBeGreaterThanOrEqual(2);
    expect(ctx.outputs.join('')).toMatch(/tick0[\s\S]*tick1[\s\S]*tick2[\s\S]*tick3/);
    expect(finished - times[0]).toBeGreaterThan(600);
  });

  it('aborts via the signal, killing the process tree', async () => {
    const controller = new AbortController();
    const ctx = makeCtx(ws, { signal: controller.signal });
    const promise = runCommandTool.execute({ command: HANG_COMMAND }, ctx);
    expect(await waitUntil(() => /PID=\d+/.test(ctx.outputs.join('')), 15000)).toBe(true);
    const pid = Number(/PID=(\d+)/.exec(ctx.outputs.join(''))![1]);
    controller.abort();
    await expect(promise).rejects.toMatchObject({ name: 'AbortError' });
    expect(await waitUntil(() => !isAlive(pid), 5000)).toBe(true);
  });

  it('runs in a relative cwd and rejects a missing one', async () => {
    const r = await runCommandTool.execute({ command: `node -e "console.log(process.cwd())"`, cwd: 'sub dir' }, makeCtx(ws));
    expect(r.content).toContain(path.join(ws, 'sub dir'));
    expect((r.display as Extract<ToolDisplay, { kind: 'command' }>).cwd).toBe('sub dir');
    const missing = await runCommandTool.execute({ command: 'echo x', cwd: 'nope' }, makeCtx(ws));
    expect(missing.isError).toBe(true);
    expect(missing.content).toContain('working directory not found');
  });

  it('requires a command', async () => {
    const r = await runCommandTool.execute({ command: '  ' }, makeCtx(ws));
    expect(r.isError).toBe(true);
    expect(r.content).toContain('"command" is required');
  });

  it('says "(no output)" for silent commands', async () => {
    // (PowerShell 5.1 drops empty-string arguments to native commands, so `node -e ""` would not be silent.)
    const r = await runCommandTool.execute({ command: `node -e "0"` }, makeCtx(ws));
    expect(r.content).toBe('Exit code: 0\n\n(no output)');
  });

  it('truncates huge output to maxOutputChars keeping head and tail', async () => {
    const ctx = makeCtx(ws, { maxOutputChars: 4000 });
    const r = await runCommandTool.execute(
      { command: `node -e "for (let i = 0; i < 5000; i++) console.log('line ' + i)"` },
      ctx,
    );
    expect(r.content.length).toBeLessThanOrEqual(4000);
    expect(r.content).toContain('line 0');
    expect(r.content).toContain('line 4999');
    expect(r.content).toContain('characters omitted');
  });

  it.runIf(IS_WIN)('supports cmd.exe', async () => {
    const ctx = makeCtx(ws, { settings: { ...SETTINGS, shell: 'cmd' } });
    const r = await runCommandTool.execute({ command: 'echo from cmd & exit /b 5' }, ctx);
    expect(r.content).toMatch(/^Exit code: 5/);
    expect(r.content).toContain('from cmd');
  });

  it.runIf(IS_WIN && findGitBash() !== null)('supports Git Bash', async () => {
    const ctx = makeCtx(ws, { settings: { ...SETTINGS, shell: 'bash' } });
    const r = await runCommandTool.execute({ command: 'echo "from bash $((1+2))"; exit 6' }, ctx);
    expect(r.content).toMatch(/^Exit code: 6/);
    expect(r.content).toContain('from bash 3');
  });
});

describe('execShellCommand', () => {
  it('reports a spawn failure for a missing cwd instead of throwing', async () => {
    const r = await execShellCommand({
      command: 'echo hi',
      cwd: path.join(ws, 'does-not-exist'),
      shell: 'powershell',
      timeoutMs: 10000,
    });
    expect(r.exitCode).toBeNull();
    expect(r.spawnError).toBeTruthy();
  });
});
