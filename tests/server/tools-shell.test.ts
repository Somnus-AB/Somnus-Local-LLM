import fs from 'node:fs';
import { describe, expect, it } from 'vitest';
import {
  HeadTailBuffer,
  OutputSanitizer,
  buildShellInvocation,
  collapseCarriageReturns,
  findGitBash,
  killProcessTree,
  spawnShell,
  stripAnsi,
  truncateMiddle,
} from '../../src/server/tools/shell';

const IS_WIN = process.platform === 'win32';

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

describe('buildShellInvocation', () => {
  it('wraps PowerShell 5.1 commands with UTF-8 output and exit code propagation', () => {
    const inv = buildShellInvocation('npm test; echo done', 'powershell', 'win32');
    expect(inv.file).toMatch(/powershell\.exe$/i);
    expect(inv.args.slice(0, 6)).toEqual(['-NoLogo', '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-Command']);
    const script = inv.args[6];
    expect(inv.args).toHaveLength(7);
    expect(script).toContain("$ProgressPreference='SilentlyContinue'");
    expect(script).toContain('[Console]::OutputEncoding=[System.Text.Encoding]::UTF8');
    expect(script).toContain('\nnpm test; echo done\n');
    expect(script).toContain('if ($lcCode -ne $null -and $lcCode -ne 0) { exit $lcCode }');
    expect(inv.windowsVerbatimArguments).toBe(false);
  });

  it('uses cmd.exe /d /s /c with verbatim arguments', () => {
    const inv = buildShellInvocation('echo hi & exit /b 2', 'cmd', 'win32');
    expect(inv.file).toMatch(/cmd\.exe$/i);
    expect(inv.args).toEqual(['/d', '/s', '/c', '"echo hi & exit /b 2"']);
    expect(inv.windowsVerbatimArguments).toBe(true);
  });

  it.runIf(IS_WIN)('uses Git Bash (never the WSL bash) on Windows', () => {
    const bash = findGitBash();
    const inv = buildShellInvocation('echo hi', 'bash', 'win32');
    if (bash) {
      expect(inv.file).toBe(bash);
      expect(inv.file).not.toMatch(/system32/i);
      expect(inv.args).toEqual(['-lc', 'echo hi']);
    } else {
      expect(inv.file).toMatch(/powershell\.exe$/i);
    }
    if (fs.existsSync('C:\\Program Files\\Git\\bin\\bash.exe')) expect(bash).not.toBeNull();
  });

  it('uses bash -lc (or sh -c) on other platforms', () => {
    const inv = buildShellInvocation('ls', 'powershell', 'linux');
    expect(['/bin/bash', '/bin/sh']).toContain(inv.file);
    expect(inv.args[inv.args.length - 1]).toBe('ls');
  });
});

describe('text helpers', () => {
  it('strips ANSI colors, cursor movement, OSC hyperlinks and control characters', () => {
    expect(stripAnsi('\u001b[31mred\u001b[0m plain')).toBe('red plain');
    expect(stripAnsi('\u001b[2K\u001b[1Gprogress')).toBe('progress');
    expect(stripAnsi('\u001b]8;;https://example.com\u0007link\u001b]8;;\u0007')).toBe('link');
    expect(stripAnsi('a\u0007b\u0008c')).toBe('abc');
    expect(stripAnsi('tab\tnew\nline\r\n')).toBe('tab\tnew\nline\r\n');
    expect(stripAnsi('\u001b(Bcharset \u001b=keypad')).toBe('charset keypad');
  });

  it('sanitizes escape sequences and CRLF split across chunks', () => {
    const s = new OutputSanitizer();
    let out = '';
    out += s.push('hello \u001b[3');
    out += s.push('2mgreen\u001b[0m line\r');
    out += s.push('\nnext');
    out += s.flush();
    expect(out).toBe('hello green line\nnext');
  });

  it('collapses carriage-return progress output', () => {
    expect(collapseCarriageReturns('10%\r50%\r100%\ndone\r\n')).toBe('100%\ndone\n');
    expect(collapseCarriageReturns('no cr')).toBe('no cr');
  });

  it('truncates in the middle keeping head and tail', () => {
    const text = 'H'.repeat(500) + 'M'.repeat(5000) + 'T'.repeat(500);
    const out = truncateMiddle(text, 1000);
    expect(out.length).toBeLessThanOrEqual(1000);
    expect(out.startsWith('H')).toBe(true);
    expect(out.endsWith('T'.repeat(500))).toBe(true);
    expect(out).toMatch(/\[… \d+ characters omitted …\]/);
    const headHeavy = truncateMiddle(text, 1000, 0.9);
    expect(headHeavy.startsWith('H'.repeat(500))).toBe(true);
    expect(truncateMiddle('short', 100)).toBe('short');
    expect(truncateMiddle('abcdef', 3)).toBe('abc');
  });

  it('keeps the head and tail of large output in HeadTailBuffer', () => {
    const buf = new HeadTailBuffer(10, 10);
    buf.push('0123456789');
    for (let i = 0; i < 100; i++) buf.push('xxxxxxxxxx');
    buf.push('ABCDEFGHIJ');
    const text = buf.toString();
    expect(text.startsWith('0123456789')).toBe(true);
    expect(text.endsWith('ABCDEFGHIJ')).toBe(true);
    expect(text).toContain('characters omitted');
  });
});

describe('killProcessTree', () => {
  it('kills a shell and the grandchild process it started', async () => {
    const child = spawnShell('node -e "console.log(\'PID=\' + process.pid); setInterval(() => {}, 1000)"', {
      cwd: process.cwd(),
      shell: 'powershell',
    });
    let out = '';
    child.stdout?.on('data', (b: Buffer) => (out += b.toString('utf8')));
    child.stderr?.on('data', (b: Buffer) => (out += b.toString('utf8')));
    const closed = new Promise<void>((resolve) => child.on('close', () => resolve()));
    expect(await waitUntil(() => /PID=\d+/.test(out), 15000)).toBe(true);
    const grandchild = Number(/PID=(\d+)/.exec(out)![1]);
    expect(isAlive(grandchild)).toBe(true);
    await killProcessTree(child.pid!);
    await closed;
    expect(await waitUntil(() => !isAlive(grandchild), 5000)).toBe(true);
  });

  it('resolves for invalid or already-dead pids', async () => {
    await expect(killProcessTree(0)).resolves.toBeUndefined();
    await expect(killProcessTree(999_999_999)).resolves.toBeUndefined();
  });
});
