import * as xtermHeadless from '@xterm/headless';
import { describe, expect, it } from 'vitest';
import {
  compactWhitespace,
  cursorRow,
  lastContentRow,
  logicalLineStart,
  renderAll,
  renderFrom,
  renderRows,
  renderTail,
  tailLines,
  trimTrailingBlankLines,
} from '../../src/server/terminals/render';
import { buildTerminalEnv, looksLikeShellPrompt, resolveTerminalShell, shellLabel } from '../../src/server/terminals/shells';
import { findGitBash } from '../../src/server/tools/shell';

type TerminalCtor = typeof import('@xterm/headless').Terminal;
const mod = xtermHeadless as unknown as { Terminal?: TerminalCtor; default?: { Terminal?: TerminalCtor } };
const Terminal = (mod.Terminal ?? mod.default?.Terminal) as TerminalCtor;

function makeTerm(cols = 20, rows = 6) {
  return new Terminal({ cols, rows, scrollback: 100, allowProposedApi: true, logLevel: 'off' });
}

function write(term: InstanceType<TerminalCtor>, data: string): Promise<void> {
  return new Promise((resolve) => term.write(data, resolve));
}

describe('terminal render helpers', () => {
  it('resolves colors and cursor movement into clean text', async () => {
    const term = makeTerm(40, 5);
    await write(term, '\x1b[31mred\x1b[0m text\r\nabc\x1b[2Dx\r\n');
    const buf = term.buffer.active;
    expect(renderTail(buf, 10)).toEqual(['red text', 'axc']);
    expect(renderAll(buf)).toBe('red text\naxc');
    term.dispose();
  });

  it('joins soft-wrapped rows into one logical line', async () => {
    const term = makeTerm(20, 6);
    const long = 'a'.repeat(45);
    await write(term, `${long}\r\nnext line\r\n`);
    const buf = term.buffer.active;
    expect(buf.getLine(1)?.isWrapped).toBe(true);
    expect(logicalLineStart(buf, 2)).toBe(0);
    expect(renderTail(buf, 10)).toEqual([long, 'next line']);
    expect(renderTail(buf, 1)).toEqual(['next line']);
    // starting inside a wrapped line snaps back to its first row
    expect(renderRows(buf, 2, 3)).toEqual([long, 'next line']);
    term.dispose();
  });

  it('keeps inner spaces at a wrap boundary and trims trailing blank lines', async () => {
    const term = makeTerm(10, 6);
    await write(term, '0123456789 hello\r\n\r\n\r\n');
    const buf = term.buffer.active;
    expect(renderTail(buf, 5)).toEqual(['0123456789 hello']);
    expect(lastContentRow(buf)).toBe(1);
    expect(cursorRow(buf)).toBe(4);
    expect(renderFrom(buf, 0)).toBe('0123456789 hello');
    term.dispose();
  });

  it('reads scrollback beyond the visible screen', async () => {
    const term = makeTerm(20, 4);
    for (let i = 0; i < 30; i++) await write(term, `line ${i}\r\n`);
    const buf = term.buffer.active;
    expect(buf.baseY).toBeGreaterThan(0);
    const tail = renderTail(buf, 50);
    expect(tail[0]).toBe('line 0');
    expect(tail[tail.length - 1]).toBe('line 29');
    expect(renderTail(buf, 3)).toEqual(['line 27', 'line 28', 'line 29']);
    term.dispose();
  });

  it('renders the alternate screen of full-screen programs', async () => {
    const term = makeTerm(30, 5);
    await write(term, 'normal output\r\n');
    await write(term, '\x1b[?1049h\x1b[H\x1b[2JTUI title\r\n  menu item');
    const buf = term.buffer.active;
    expect(buf.type).toBe('alternate');
    expect(renderAll(buf)).toBe('TUI title\n  menu item');
    await write(term, '\x1b[?1049l');
    expect(term.buffer.active.type).toBe('normal');
    expect(renderAll(term.buffer.active)).toContain('normal output');
    term.dispose();
  });

  it('has small text utilities', () => {
    expect(trimTrailingBlankLines(['a', '', '  '])).toEqual(['a']);
    expect(trimTrailingBlankLines(['a', 'b'])).toEqual(['a', 'b']);
    expect(compactWhitespace(' PS C:\\> Write-Output  hi \n')).toBe('PSC:\\>Write-Outputhi');
    expect(tailLines('1\n2\n3\n4', 2)).toBe('3\n4');
    expect(tailLines('1\n2', 5)).toBe('1\n2');
  });
});

describe('terminal shells', () => {
  it('builds PowerShell, cmd and Git Bash invocations on Windows', () => {
    const ps = resolveTerminalShell('powershell', 'win32');
    expect(ps.shell).toBe('powershell');
    expect(ps.file.toLowerCase()).toMatch(/powershell\.exe$/);
    expect(ps.args).toEqual([
      '-NoLogo',
      '-NoProfile',
      '-NoExit',
      '-ExecutionPolicy',
      'Bypass',
      '-Command',
      '[Console]::OutputEncoding=[System.Text.Encoding]::UTF8',
    ]);

    const cmd = resolveTerminalShell('cmd', 'win32');
    expect(cmd.shell).toBe('cmd');
    expect(cmd.file.toLowerCase()).toMatch(/cmd\.exe$/);
    expect(cmd.args).toEqual(['/K', 'chcp 65001>nul']);

    const bash = resolveTerminalShell('bash', 'win32');
    const gitBash = process.platform === 'win32' ? findGitBash() : null;
    if (gitBash) {
      expect(bash.shell).toBe('bash');
      expect(bash.file).toBe(gitBash);
      expect(bash.file).toMatch(/^[A-Za-z]:\\/);
      expect(bash.file.toLowerCase()).not.toContain('\\system32\\');
      expect(bash.args).toEqual(['--login', '-i']);
      expect(bash.env.CHERE_INVOKING).toBe('1');
    } else {
      // no Git for Windows: never WSL, fall back to PowerShell
      expect(bash.shell).toBe('powershell');
    }
  });

  it('uses a login shell on other platforms', () => {
    const spec = resolveTerminalShell('powershell', 'linux');
    expect(spec.shell).toBe('bash');
    expect(spec.args).toEqual(['-l']);
  });

  it('sets a capable TERM without CI', () => {
    const env = buildTerminalEnv({ EXTRA: 'x' });
    expect(env.TERM).toBe('xterm-256color');
    expect(env.COLORTERM).toBe('truecolor');
    expect(env.EXTRA).toBe('x');
    expect(Object.values(env).every((v) => typeof v === 'string')).toBe(true);
  });

  it('recognizes idle shell prompts', () => {
    expect(looksLikeShellPrompt('PS C:\\Users\\me\\app>', 'powershell')).toBe(true);
    expect(looksLikeShellPrompt('PS C:\\Users\\me\\app> ', 'powershell')).toBe(true);
    expect(looksLikeShellPrompt('What is your name?', 'powershell')).toBe(false);
    expect(looksLikeShellPrompt('C:\\Users\\me>', 'cmd')).toBe(true);
    expect(looksLikeShellPrompt('Continue? [y/N]', 'cmd')).toBe(false);
    expect(looksLikeShellPrompt('$', 'bash')).toBe(true);
    expect(looksLikeShellPrompt('me@box:~/app$', 'bash')).toBe(true);
    expect(looksLikeShellPrompt('>>> ', 'bash')).toBe(false);
    expect(shellLabel('powershell')).toBe('PowerShell');
    expect(shellLabel('cmd')).toBe('Command Prompt');
    expect(shellLabel('bash', 'win32')).toBe('Git Bash');
  });
});
