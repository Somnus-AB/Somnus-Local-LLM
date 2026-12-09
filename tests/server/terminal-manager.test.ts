import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type { TerminalInfo } from '../../src/shared/protocol';
import { terminalManager, type WaitForOutputOptions } from '../../src/server/terminals/manager';
import { findGitBash } from '../../src/server/tools/shell';

const IS_WIN = process.platform === 'win32';

const ASK_JS = `
const readline = require('readline');
const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
rl.question('What is your name? ', (name) => {
  console.log('Hello, ' + name + '!');
  rl.close();
});
`;

let ws: string;
let sessionCounter = 0;
const nextSession = () => `sess-term-${++sessionCounter}`;

beforeAll(() => {
  ws = fs.realpathSync.native(fs.mkdtempSync(path.join(os.tmpdir(), 'lc-term-')));
  fs.writeFileSync(path.join(ws, 'ask.js'), ASK_JS);
});

afterAll(async () => {
  await terminalManager.killAll();
  fs.rmSync(ws, { recursive: true, force: true });
});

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

/** Direct child processes of `pid` as "pid name" (Windows), excluding the query's own PowerShell. */
function childProcesses(pid: number): string[] {
  const out = execFileSync(
    'powershell.exe',
    [
      '-NoProfile',
      '-NonInteractive',
      '-Command',
      `Get-CimInstance Win32_Process -Filter "ParentProcessId=${pid}" | Where-Object { $_.ProcessId -ne $PID } | ForEach-Object { "$($_.ProcessId) $($_.Name)" }`,
    ],
    { encoding: 'utf8', windowsHide: true },
  );
  return out
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
}

async function openReady(opts: Partial<Parameters<typeof terminalManager.create>[0]> = {}): Promise<TerminalInfo> {
  const info = terminalManager.create({
    sessionId: opts.sessionId ?? nextSession(),
    cwd: opts.cwd ?? ws,
    shell: opts.shell ?? 'powershell',
    createdBy: opts.createdBy ?? 'agent',
    name: opts.name,
    cols: opts.cols,
    rows: opts.rows,
  });
  const outcome = await terminalManager.waitForOutput(info.id, { idleMs: 400, maxMs: 20000, requireOutput: true, ignoreEcho: '' });
  expect(outcome).toBe('idle');
  await terminalManager.drain(info.id);
  return info;
}

/** Write input and wait with the given options (the wait's start state is captured before writing). */
async function type(id: string, data: string, opts: WaitForOutputOptions) {
  const pending = terminalManager.waitForOutput(id, opts);
  terminalManager.write(id, data);
  const outcome = await pending;
  await terminalManager.drain(id);
  return outcome;
}

describe.runIf(IS_WIN)('terminalManager (ConPTY)', () => {
  it('runs Write-Output in PowerShell and reads clean text with readNew/readScreen', async () => {
    const info = await openReady();
    expect(info.id).toMatch(/^t\d+$/);
    expect(info.pid).toBeGreaterThan(0);
    expect(info.status).toBe('running');
    expect(info.shell).toBe('powershell');
    expect(info.createdBy).toBe('agent');
    expect(info).toMatchObject({ cols: 120, rows: 32, cwd: ws, name: 'Terminal 1' });

    const first = terminalManager.readNew(info.id);
    expect(first).toMatch(/^PS .*>$/m);
    expect(terminalManager.readNew(info.id)).toBe('');

    const outcome = await type(info.id, 'Write-Output hello\r', {
      idleMs: 800,
      maxMs: 20000,
      requireOutput: true,
      ignoreEcho: 'Write-Output hello',
    });
    expect(outcome).toBe('idle');
    const fresh = terminalManager.readNew(info.id);
    const lines = fresh.split('\n');
    expect(lines).toContain('hello');
    expect(lines.some((l) => /^PS .*> Write-Output hello$/.test(l))).toBe(true);
    expect(lines[lines.length - 1]).toMatch(/^PS .*>$/);
    expect(fresh).not.toMatch(/[\x1b\r]/);
    expect(terminalManager.readNew(info.id)).toBe('');

    const screen = terminalManager.readScreen(info.id);
    expect(screen.split('\n')).toContain('hello');
    expect(terminalManager.readScreen(info.id, 1)).toMatch(/^PS .*>$/);
    expect(terminalManager.getRawBuffer(info.id)).toContain('hello');

    await terminalManager.kill(info.id);
    expect(terminalManager.get(info.id)).toBeUndefined();
  });

  it('answers an interactive readline prompt and does not mistake the echo for finished output', async () => {
    const info = await openReady();
    expect(
      await type(info.id, 'node ask.js\r', { idleMs: 800, maxMs: 30000, requireOutput: true, ignoreEcho: 'node ask.js' }),
    ).toBe('idle');
    expect(terminalManager.readScreen(info.id, 1)).toBe('What is your name?');

    expect(await type(info.id, 'Ada\r', { maxMs: 20000, match: 'Hello, Ada!' })).toBe('matched');
    await waitUntil(() => /^PS .*>$/.test(terminalManager.readScreen(info.id, 1)), 10000);
    const out = terminalManager.readNew(info.id).split('\n');
    expect(out).toContain('What is your name? Ada');
    expect(out).toContain('Hello, Ada!');

    // a program that stays silent for a while after the echo
    const started = Date.now();
    const slow = await type(info.id, `node -e "setTimeout(() => console.log('late-output'), 2500)"\r`, {
      idleMs: 800,
      maxMs: 30000,
      requireOutput: true,
      ignoreEcho: `node -e "setTimeout(() => console.log('late-output'), 2500)"`,
    });
    expect(slow).toBe('idle');
    expect(Date.now() - started).toBeGreaterThanOrEqual(2500);
    expect(terminalManager.readNew(info.id).split('\n')).toContain('late-output');
    await terminalManager.kill(info.id);
  }, 90000);

  it('interrupts Start-Sleep 30 with Ctrl+C', async () => {
    const info = await openReady();
    await type(info.id, 'Start-Sleep 30\r', { idleMs: 1000, maxMs: 4000, requireOutput: true });
    const started = Date.now();
    // the prompt must come back long before the 30 s sleep would end (input typed ahead of it is discarded by the shell)
    expect(await type(info.id, '\x03', { maxMs: 20000, match: /^PS .*>$/m })).toBe('matched');
    expect(Date.now() - started).toBeLessThan(15000);
    const outcome = await type(info.id, 'Write-Output after-interrupt\r', { maxMs: 20000, match: /^after-interrupt$/m });
    expect(outcome).toBe('matched');
    await terminalManager.kill(info.id);
  }, 60000);

  it('kill stops the shell and the programs running in it and releases the console host', async () => {
    const before = new Set(childProcesses(process.pid));
    const info = await openReady();
    const shellPid = info.pid!;
    expect(
      await type(info.id, `node -e "console.log('CHILD=' + process.pid); setInterval(() => {}, 1000)"\r`, {
        maxMs: 30000,
        match: /CHILD=\d+/,
      }),
    ).toBe('matched');
    const childPid = Number(/CHILD=(\d+)/.exec(terminalManager.readScreen(info.id))![1]);
    expect(isAlive(childPid)).toBe(true);
    expect(isAlive(shellPid)).toBe(true);

    await terminalManager.kill(info.id);
    expect(await waitUntil(() => !isAlive(shellPid) && !isAlive(childPid), 10000)).toBe(true);
    expect(terminalManager.get(info.id)).toBeUndefined();
    expect(terminalManager.list().some((t) => t.id === info.id)).toBe(false);
    expect(terminalManager.readScreen(info.id)).toBe('');

    let leaked: string[] = [];
    const released = await waitUntil(() => {
      leaked = childProcesses(process.pid).filter((c) => !before.has(c));
      return leaked.length === 0;
    }, 15000);
    expect(leaked).toEqual([]);
    expect(released).toBe(true);
  }, 90000);

  it('emits onOutput/onChange and keeps an exited terminal listed with its exit code', async () => {
    const sessionId = nextSession();
    const changes: TerminalInfo[][] = [];
    const outputs: Array<{ id: string; data: string }> = [];
    const offChange = terminalManager.onChange((list) => changes.push(list));
    const offOutput = terminalManager.onOutput((id, data) => outputs.push({ id, data }));
    try {
      const info = await openReady({ sessionId, createdBy: 'user' });
      expect(changes.some((l) => l.some((t) => t.id === info.id && t.status === 'running' && t.createdBy === 'user'))).toBe(true);

      expect(await type(info.id, 'exit 3\r', { idleMs: 60000, maxMs: 20000 })).toBe('exited');
      expect(terminalManager.get(info.id)).toMatchObject({ status: 'exited', exitCode: 3 });
      expect(changes.some((l) => l.some((t) => t.id === info.id && t.status === 'exited' && t.exitCode === 3))).toBe(true);
      const raw = outputs
        .filter((o) => o.id === info.id)
        .map((o) => o.data)
        .join('');
      expect(raw).toContain('PS ');
      // PSReadLine redraws the input line with colors per keystroke, so the raw stream has "exit" and "3" apart
      expect(raw).toContain('exit');
      expect(raw).toMatch(/\x1b\[/);

      // exited terminals stay listed (and readable) until closed
      expect(terminalManager.list(sessionId).map((t) => t.id)).toEqual([info.id]);
      expect(terminalManager.readScreen(info.id)).toContain('exit 3');
      expect(await terminalManager.waitForOutput(info.id, { maxMs: 5000 })).toBe('exited');
      terminalManager.write(info.id, 'ignored\r');
      terminalManager.resize(info.id, 90, 20);
      expect(terminalManager.get(info.id)).toMatchObject({ cols: 90, rows: 20 });

      await terminalManager.kill(info.id);
      expect(terminalManager.list(sessionId)).toEqual([]);
      expect(changes[changes.length - 1].some((t) => t.id === info.id)).toBe(false);
    } finally {
      offChange();
      offOutput();
    }
  }, 60000);

  it.runIf(IS_WIN && findGitBash() !== null)('runs Git Bash by absolute path in the requested directory', async () => {
    const info = await openReady({ shell: 'bash' });
    expect(info.shell).toBe('bash');
    expect(
      await type(info.id, 'echo hello-$((1+2)); pwd -W\r', { maxMs: 20000, match: /^hello-3$/m }),
    ).toBe('matched');
    await terminalManager.drain(info.id);
    // `pwd -W` prints the Windows path (plain `pwd` may show Git Bash's /tmp mount of the user Temp folder)
    const winPath = ws.replace(/\\/g, '/').toLowerCase();
    await waitUntil(() => terminalManager.readScreen(info.id).toLowerCase().includes(winPath), 5000);
    const lines = terminalManager.readScreen(info.id).split('\n');
    expect(lines).toContain('hello-3');
    expect(lines.map((l) => l.toLowerCase())).toContain(winPath);
    const pid = info.pid!;
    await terminalManager.kill(info.id);
    expect(await waitUntil(() => !isAlive(pid), 10000)).toBe(true);
  }, 60000);

  it('runs cmd.exe', async () => {
    const info = await openReady({ shell: 'cmd' });
    expect(info.shell).toBe('cmd');
    expect(await type(info.id, 'echo hi from cmd\r', { maxMs: 20000, match: /^hi from cmd$/m })).toBe('matched');
    await terminalManager.kill(info.id);
  }, 60000);

  it('names, resizes, times out, aborts and kills all terminals of a session', async () => {
    const sessionId = nextSession();
    const a = await openReady({ sessionId });
    const b = terminalManager.create({ sessionId, cwd: ws, shell: 'powershell', createdBy: 'agent', name: '  build   repl ' });
    const c = terminalManager.create({ sessionId, cwd: ws, shell: 'powershell', createdBy: 'user' });
    expect(a.name).toBe('Terminal 1');
    expect(b.name).toBe('build repl');
    expect(c.name).toBe('Terminal 2');
    expect(terminalManager.list(sessionId).map((t) => t.id)).toEqual([a.id, b.id, c.id]);

    const changes: TerminalInfo[][] = [];
    const off = terminalManager.onChange((l) => changes.push(l));
    terminalManager.resize(a.id, 100, 20);
    expect(terminalManager.get(a.id)).toMatchObject({ cols: 100, rows: 20 });
    expect(changes.length).toBe(1);
    terminalManager.resize(a.id, 100, 20);
    expect(changes.length).toBe(1);
    terminalManager.resize(a.id, 5, 99999);
    expect(terminalManager.get(a.id)).toMatchObject({ cols: 20, rows: 300 });
    off();

    expect(await terminalManager.waitForOutput(a.id, { maxMs: 300, requireOutput: true })).toBe('timeout');
    const controller = new AbortController();
    const pending = terminalManager.waitForOutput(a.id, { maxMs: 30000, match: 'never-appears', signal: controller.signal });
    controller.abort();
    expect(await pending).toBe('aborted');

    const pids = [a, b, c].map((t) => terminalManager.get(t.id)!.pid!).filter(Boolean);
    await terminalManager.killAllForSession(sessionId);
    expect(terminalManager.list(sessionId)).toEqual([]);
    expect(await waitUntil(() => pids.every((pid) => !isAlive(pid)), 10000)).toBe(true);
    expect(await terminalManager.waitForOutput(a.id, { maxMs: 1000 })).toBe('exited');
  }, 60000);

  it('rejects a missing working directory', () => {
    expect(() =>
      terminalManager.create({ sessionId: nextSession(), cwd: path.join(ws, 'does-not-exist'), shell: 'powershell', createdBy: 'agent' }),
    ).toThrow(/Working directory not found/);
  });
});
