import { spawn, type ChildProcess } from 'node:child_process';
import { killProcessTree } from '../../tools/shell';
import { abortError } from '../llm';
import type { AuditExec } from './index';

const MAX_OUTPUT = 1024 * 1024;

/**
 * Default {@link AuditExec}: spawns without a shell, collects stdout / stderr (≤ 1 MB each), kills the process tree (by
 * its pid) on timeout or abort. Rejects only on abort; a process that cannot start resolves with code null.
 */
export const defaultAuditExec: AuditExec = (file, args, opts) =>
  new Promise((resolve, reject) => {
    if (opts.signal?.aborted) {
      reject(abortError());
      return;
    }
    const env: NodeJS.ProcessEnv = {
      ...process.env,
      PYTHONDONTWRITEBYTECODE: '1',
      PYTHONIOENCODING: 'utf-8',
      NO_COLOR: '1',
      FORCE_COLOR: '0',
    };
    if (file === process.execPath && process.versions.electron) env.ELECTRON_RUN_AS_NODE = '1';
    let child: ChildProcess;
    try {
      child = spawn(file, [...args], { cwd: opts.cwd, env, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
    } catch (err) {
      resolve({ code: null, stdout: '', stderr: err instanceof Error ? err.message : String(err), timedOut: false });
      return;
    }
    let stdout = '';
    let stderr = '';
    let timedOut = false;
    let aborted = false;
    let settled = false;
    child.stdout?.setEncoding('utf8');
    child.stderr?.setEncoding('utf8');
    child.stdout?.on('data', (d: string) => {
      if (stdout.length < MAX_OUTPUT) stdout += d;
    });
    child.stderr?.on('data', (d: string) => {
      if (stderr.length < MAX_OUTPUT) stderr += d;
    });
    const kill = () => {
      if (child.pid && child.exitCode === null) void killProcessTree(child.pid);
    };
    const timer = setTimeout(() => {
      timedOut = true;
      kill();
    }, Math.max(1, opts.timeoutMs));
    timer.unref?.();
    const onAbort = () => {
      aborted = true;
      kill();
      finish(null);
    };
    opts.signal?.addEventListener('abort', onAbort, { once: true });
    function finish(code: number | null, spawnError?: string) {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      opts.signal?.removeEventListener('abort', onAbort);
      if (aborted) {
        reject(abortError());
        return;
      }
      resolve({ code, stdout, stderr: spawnError ? `${stderr}${spawnError}` : stderr, timedOut });
    }
    child.on('error', (err) => finish(null, err.message));
    child.on('close', (code) => finish(timedOut ? null : code));
  });
