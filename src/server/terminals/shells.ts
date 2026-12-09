import fs from 'node:fs';
import path from 'node:path';
import type { GlobalSettings } from '../../shared/protocol';
import { mergeSessionEnv } from '../tools/sessionEnv';
import { findGitBash } from '../tools/shell';

/** Shell selection for interactive terminals (SPEC-PHASE2 §P3). Never WSL's bash on Windows. */

export type TerminalShell = GlobalSettings['shell'];

export interface TerminalShellSpec {
  /** The shell actually used (Git Bash falls back to PowerShell when it isn't installed) */
  shell: TerminalShell;
  /** Absolute executable path where it can be resolved */
  file: string;
  args: string[];
  /** Human label, e.g. "PowerShell", "Git Bash" */
  label: string;
  /** Extra environment variables for this shell */
  env: Record<string, string>;
}

function windowsSystemBinary(relative: string, fallback: string): string {
  const root = process.env.SystemRoot ?? process.env.windir;
  if (root) {
    const candidate = path.win32.join(root, 'System32', relative);
    try {
      if (fs.existsSync(candidate)) return candidate;
    } catch {
      /* ignore */
    }
  }
  return fallback;
}

export function resolveTerminalShell(requested: TerminalShell, platform: NodeJS.Platform = process.platform): TerminalShellSpec {
  if (platform === 'win32') {
    if (requested === 'cmd') {
      return {
        shell: 'cmd',
        file: process.env.ComSpec || windowsSystemBinary('cmd.exe', 'cmd.exe'),
        // UTF-8 code page so tools that write UTF-8 bytes (git, python -X utf8, …) render correctly
        args: ['/K', 'chcp 65001>nul'],
        label: 'Command Prompt',
        env: {},
      };
    }
    if (requested === 'bash') {
      const bash = findGitBash();
      if (bash) {
        // CHERE_INVOKING keeps the working directory in a login shell
        return { shell: 'bash', file: bash, args: ['--login', '-i'], label: 'Git Bash', env: { CHERE_INVOKING: '1' } };
      }
    }
    return {
      shell: 'powershell',
      file: windowsSystemBinary('WindowsPowerShell\\v1.0\\powershell.exe', 'powershell.exe'),
      args: [
        '-NoLogo',
        '-NoProfile',
        '-NoExit',
        '-ExecutionPolicy',
        'Bypass',
        '-Command',
        '[Console]::OutputEncoding=[System.Text.Encoding]::UTF8',
      ],
      label: 'PowerShell',
      env: {},
    };
  }
  let file = '/bin/sh';
  const candidates = [process.env.SHELL, '/bin/bash'];
  for (const c of candidates) {
    if (!c || !path.isAbsolute(c)) continue;
    try {
      if (fs.statSync(c).isFile()) {
        file = c;
        break;
      }
    } catch {
      /* not there */
    }
  }
  return { shell: 'bash', file, args: ['-l'], label: path.basename(file), env: {} };
}

/** Environment for interactive terminals: the server's env plus a capable TERM (no CI=1 — terminals are interactive). */
/**
 * process.env → the session's registered environment (tools/sessionEnv.ts; PYTHONPATH / NODE_OPTIONS joined, not
 * replaced) → TERM / COLORTERM → `extra` (the shell's own variables).
 */
export function buildTerminalEnv(extra: Record<string, string> = {}, sessionEnv: Record<string, string> | null = null): Record<string, string> {
  const env: Record<string, string> = {};
  for (const [key, value] of Object.entries(process.env)) {
    if (typeof value === 'string') env[key] = value;
  }
  mergeSessionEnv(env, sessionEnv);
  env.TERM = 'xterm-256color';
  env.COLORTERM = 'truecolor';
  Object.assign(env, extra);
  return env;
}

export function shellLabel(shell: TerminalShell, platform: NodeJS.Platform = process.platform): string {
  if (shell === 'powershell') return 'PowerShell';
  if (shell === 'cmd') return 'Command Prompt';
  return platform === 'win32' ? 'Git Bash' : 'shell';
}

/** Heuristic: is this rendered line an idle shell prompt of the given shell? */
export function looksLikeShellPrompt(line: string, shell: TerminalShell): boolean {
  const s = line.replace(/\s+$/, '');
  if (!s || s.length > 400) return false;
  if (shell === 'powershell') return /^PS [^\n]*>$/.test(s);
  if (shell === 'cmd') return /^[A-Za-z]:\\[^\n]*>$/.test(s);
  return (
    s === '$' ||
    s === '#' ||
    /^[\w.-]+@[\w.-]+[: ][^\n]*[$#]$/.test(s) ||
    /^\[[^\]\n]*\][$#]$/.test(s) ||
    /^(?:bash|sh|zsh)-[\d.]+[$#]$/.test(s)
  );
}
