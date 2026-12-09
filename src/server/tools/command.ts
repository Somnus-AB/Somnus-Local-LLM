import type { ChildProcess } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import type { PermissionTarget, ToolContext, ToolDefinition, ToolResult } from './types';
import { checkCommandSafety, cachedProtectedPids, getProtectedPids } from './commandGuard';
import { resolveInWorkspace, toDisplayPath } from './paths';
import { getSessionEnv } from './sessionEnv';
import {
  HeadTailBuffer,
  OutputSanitizer,
  abortError,
  argInt,
  argString,
  collapseCarriageReturns,
  errorMessage,
  formatSeconds,
  killProcessTree,
  oneLine,
  spawnShell,
  truncateMiddle,
  type ShellKind,
} from './shell';

export const DEFAULT_COMMAND_TIMEOUT_MS = 120_000;
export const MAX_COMMAND_TIMEOUT_MS = 600_000;
const LIVE_STREAM_CAP = 2_000_000;
const DISPLAY_OUTPUT_CHARS = 100_000;

export interface ExecShellOptions {
  command: string;
  cwd: string;
  shell: ShellKind;
  timeoutMs: number;
  signal?: AbortSignal;
  /** Receives batched, ANSI-stripped output chunks while the command runs */
  onOutput?: (chunk: string) => void;
  /** Extra environment (the calling session's registered environment, tools/sessionEnv.ts); merged by spawnShell */
  env?: Record<string, string> | null;
}

export interface ExecShellResult {
  /** null when killed (timeout/abort) or terminated by a signal */
  exitCode: number | null;
  signal: string | null;
  timedOut: boolean;
  aborted: boolean;
  /** Combined stdout/stderr, ANSI stripped, carriage-return progress collapsed, bounded in memory */
  output: string;
  durationMs: number;
  spawnError: string | null;
}

/** Run a command through the configured shell, streaming output; kills the whole process tree on timeout/abort. */
export function execShellCommand(opts: ExecShellOptions): Promise<ExecShellResult> {
  const started = Date.now();
  return new Promise<ExecShellResult>((resolve) => {
    const buffer = new HeadTailBuffer();
    const outSanitizer = new OutputSanitizer();
    const errSanitizer = new OutputSanitizer();
    const outDecoder = new TextDecoder('utf-8');
    const errDecoder = new TextDecoder('utf-8');

    let pendingLive = '';
    let liveTimer: NodeJS.Timeout | null = null;
    let streamed = 0;
    let streamCapNoted = false;

    let child: ChildProcess | null = null;
    let timedOut = false;
    let aborted = false;
    let exitCode: number | null = null;
    let exitSignal: string | null = null;
    let spawnError: string | null = null;
    let settled = false;
    let killing = false;
    let timeoutTimer: NodeJS.Timeout | null = null;
    let graceTimer: NodeJS.Timeout | null = null;
    let hardTimer: NodeJS.Timeout | null = null;

    const flushLive = () => {
      if (liveTimer) {
        clearTimeout(liveTimer);
        liveTimer = null;
      }
      if (!pendingLive) return;
      const chunk = pendingLive;
      pendingLive = '';
      try {
        opts.onOutput?.(chunk);
      } catch {
        /* listener errors must not break the command */
      }
    };

    const emit = (text: string) => {
      if (!text) return;
      buffer.push(text);
      if (!opts.onOutput) return;
      if (streamed >= LIVE_STREAM_CAP) {
        if (!streamCapNoted) {
          streamCapNoted = true;
          pendingLive += '\n[… live output truncated; the result shows the beginning and end of the output …]\n';
          flushLive();
        }
        return;
      }
      streamed += text.length;
      pendingLive += text;
      if (pendingLive.length >= 16_000) flushLive();
      else if (!liveTimer) liveTimer = setTimeout(flushLive, 50);
    };

    const onAbort = () => {
      aborted = true;
      kill();
    };

    const finish = () => {
      if (settled) return;
      settled = true;
      if (timeoutTimer) clearTimeout(timeoutTimer);
      if (graceTimer) clearTimeout(graceTimer);
      if (hardTimer) clearTimeout(hardTimer);
      opts.signal?.removeEventListener('abort', onAbort);
      emit(outSanitizer.push(outDecoder.decode()) + outSanitizer.flush());
      emit(errSanitizer.push(errDecoder.decode()) + errSanitizer.flush());
      flushLive();
      let output = collapseCarriageReturns(buffer.toString());
      if (output.charCodeAt(0) === 0xfeff) output = output.slice(1);
      resolve({
        exitCode: timedOut || aborted ? null : exitCode,
        signal: exitSignal,
        timedOut,
        aborted,
        output,
        durationMs: Date.now() - started,
        spawnError,
      });
    };

    const kill = () => {
      if (killing || settled) return;
      killing = true;
      const pid = child?.pid;
      if (pid) void killProcessTree(pid);
      else {
        try {
          child?.kill();
        } catch {
          /* ignore */
        }
      }
      // If the process never reports exit (should not happen), give up waiting eventually.
      hardTimer = setTimeout(() => {
        child?.stdout?.destroy();
        child?.stderr?.destroy();
        finish();
      }, 10_000);
    };

    try {
      child = spawnShell(opts.command, { cwd: opts.cwd, shell: opts.shell, env: opts.env ?? null });
    } catch (err) {
      spawnError = errorMessage(err);
      finish();
      return;
    }

    child.stdout?.on('data', (chunk: Buffer) => emit(outSanitizer.push(outDecoder.decode(chunk, { stream: true }))));
    child.stderr?.on('data', (chunk: Buffer) => emit(errSanitizer.push(errDecoder.decode(chunk, { stream: true }))));
    child.on('error', (err) => {
      spawnError = err.message;
      if (child?.pid === undefined) finish();
    });
    child.on('exit', (code, signal) => {
      exitCode = code;
      exitSignal = signal;
      // 'close' waits for stdio to end; a detached grandchild can hold the pipes open forever.
      graceTimer = setTimeout(
        () => {
          child?.stdout?.destroy();
          child?.stderr?.destroy();
          finish();
        },
        killing ? 1000 : 3000,
      );
    });
    child.on('close', () => finish());

    timeoutTimer = setTimeout(
      () => {
        timedOut = true;
        kill();
      },
      Math.max(1, opts.timeoutMs),
    );
    if (opts.signal) {
      if (opts.signal.aborted) onAbort();
      else opts.signal.addEventListener('abort', onAbort, { once: true });
    }
  });
}

/** Resolve the optional `cwd` tool argument to an existing directory. */
export function resolveWorkingDirectory(ctx: ToolContext, cwdArg: unknown): { cwd: string } | { error: string } {
  if (cwdArg === undefined || cwdArg === null || (typeof cwdArg === 'string' && cwdArg.trim() === '')) {
    return { cwd: path.resolve(ctx.workspace) };
  }
  if (typeof cwdArg !== 'string') return { error: 'Error: "cwd" must be a directory path string.' };
  const abs = resolveInWorkspace(ctx.workspace, cwdArg);
  try {
    if (!fs.statSync(abs).isDirectory()) {
      return { error: `Error: cwd "${cwdArg}" is a file, not a directory.` };
    }
  } catch {
    return {
      error: `Error: working directory not found: ${toDisplayPath(ctx.workspace, abs)}. Use a directory relative to the project root, or omit cwd.`,
    };
  }
  return { cwd: abs };
}

const SERVER_LIKE =
  /\b(?:dev|serve|server|start|watch|vite|http\.server|nodemon|flask\s+run|uvicorn|runserver|webpack-dev-server|live-server|next\s+dev|ng\s+serve)\b|--watch\b/i;

const IS_WIN = process.platform === 'win32';

const RUN_COMMAND_DESCRIPTION = IS_WIN
  ? 'Run a shell command in the project and wait for it to finish (default timeout 2 minutes). Returns the exit code and combined stdout/stderr. ' +
    'The shell is PowerShell 5.1 (unless the user chose cmd or Git Bash): chain commands with `;` — `&&` is NOT supported; set env vars with `$env:NAME = "value"`. ' +
    'Use it for builds, tests, git, installs and one-off scripts. Commands must not wait for input (add flags like --yes). ' +
    'Never use it for dev servers, watchers or anything that keeps running — use start_process for those.'
  : 'Run a shell command (bash) in the project and wait for it to finish (default timeout 2 minutes). Returns the exit code and combined stdout/stderr. ' +
    'Use it for builds, tests, git, installs and one-off scripts. Commands must not wait for input (add flags like --yes). ' +
    'Never use it for dev servers, watchers or anything that keeps running — use start_process for those.';

/** The `shell` argument of run_command when it names a supported shell (Windows only). */
export function requestedShell(value: unknown): ShellKind | null {
  return value === 'powershell' || value === 'bash' || value === 'cmd' ? value : null;
}

export const runCommandTool: ToolDefinition<Record<string, unknown>> = {
  name: 'run_command',
  description: RUN_COMMAND_DESCRIPTION,
  parameters: {
    type: 'object',
    properties: {
      command: {
        type: 'string',
        description: IS_WIN
          ? 'The command line, e.g. "npm test" or "git status; git diff --stat".'
          : 'The command line, e.g. "npm test" or "git status && git diff --stat".',
      },
      cwd: {
        type: 'string',
        description: 'Working directory relative to the project root (default: the project root).',
      },
      timeout_ms: {
        type: 'integer',
        description: 'Timeout in milliseconds (default 120000, max 600000). The whole process tree is killed on timeout.',
      },
      ...(IS_WIN
        ? {
            shell: {
              type: 'string',
              enum: ['powershell', 'bash', 'cmd'],
              description:
                'Shell for this command (default: the one chosen in Settings). "bash" runs Git Bash, so POSIX syntax like `&&`, `grep` and `ls -la` works.',
            },
          }
        : {}),
    },
    required: ['command'],
  },
  permission: 'execute',
  allowedInPlanMode: false,
  describe: (args) => `Run ${oneLine(args?.command)}`,
  permissionTarget: (args): PermissionTarget => {
    const command = (argString(args?.command) ?? '').trim();
    void getProtectedPids(); // refresh the cached protected-pid list for the next call
    if (command) {
      const shell: ShellKind = process.platform === 'win32' ? (requestedShell(args?.shell) ?? 'powershell') : 'bash';
      const guard = checkCommandSafety(command, { shell, protectedPids: cachedProtectedPids() });
      // A blocked command is refused by execute() with the guard's reason — don't ask the user about it.
      if (!guard.ok) return { cls: 'read', description: `Blocked command: ${oneLine(command, 200)}` };
    }
    return { cls: 'execute', command, description: command };
  },
  async execute(args, ctx): Promise<ToolResult> {
    const command = (argString(args.command) ?? '').trim();
    if (!command) {
      return { content: 'Error: "command" is required, e.g. {"command": "npm test"}.', isError: true };
    }
    const shell = (IS_WIN ? requestedShell(args.shell) : null) ?? ctx.settings?.shell ?? 'powershell';
    const guard = checkCommandSafety(command, { shell, protectedPids: await getProtectedPids() });
    if (!guard.ok) return { content: guard.reason, isError: true };
    const cwdResult = resolveWorkingDirectory(ctx, args.cwd);
    if ('error' in cwdResult) return { content: cwdResult.error, isError: true };
    const cwd = cwdResult.cwd;
    const defaultTimeout = ctx.settings?.commandTimeoutMs > 0 ? ctx.settings.commandTimeoutMs : DEFAULT_COMMAND_TIMEOUT_MS;
    const timeoutMs = argInt(args.timeout_ms, Math.min(defaultTimeout, MAX_COMMAND_TIMEOUT_MS), 1000, MAX_COMMAND_TIMEOUT_MS);

    const result = await execShellCommand({
      command,
      cwd,
      shell,
      timeoutMs,
      signal: ctx.signal,
      onOutput: (chunk) => ctx.onOutput(chunk),
      // §21.7: a builder session's registered environment (order guard) reaches every command it runs
      env: getSessionEnv(ctx.sessionId),
    });
    if (result.aborted) throw abortError();

    const displayCwd = toDisplayPath(ctx.workspace, cwd);
    if (result.spawnError && result.exitCode === null && !result.timedOut && result.output.trim() === '') {
      return {
        content: `Error: failed to start the shell (${shell}): ${result.spawnError}`,
        isError: true,
        display: {
          kind: 'command',
          command,
          cwd: displayCwd,
          exitCode: null,
          timedOut: false,
          durationMs: result.durationMs,
          output: result.spawnError,
        },
      };
    }

    let header: string;
    if (result.timedOut) {
      header = `Exit code: none (timed out after ${formatSeconds(timeoutMs)} — the process was killed)`;
    } else if (result.exitCode === null) {
      header = `Exit code: none${result.signal ? ` (terminated by ${result.signal})` : ''}`;
    } else {
      header = `Exit code: ${result.exitCode}`;
    }

    const hints: string[] = [];
    if (result.timedOut) {
      if (SERVER_LIKE.test(command)) {
        hints.push(
          'Hint: this looks like a server or watcher that keeps running. Use start_process to run it in the background, then check it with http_request or read_process_output.',
        );
      } else {
        hints.push(
          'Hint: if the command was waiting for input, make it non-interactive (e.g. add --yes / -y); if it is just slow, raise timeout_ms.',
        );
      }
    }
    if (
      IS_WIN &&
      shell === 'powershell' &&
      result.exitCode !== 0 &&
      /&&|\|\|/.test(command) &&
      /not a valid statement separator/i.test(result.output)
    ) {
      hints.push(
        'Hint: PowerShell 5.1 does not support `&&` or `||`. Chain commands with `;` (e.g. `cd app; npm test`) or use `if ($?) { ... }`.',
      );
    }
    const hintText = hints.length ? `\n\n${hints.join('\n')}` : '';
    const trimmedOutput = result.output.replace(/\s+$/, '');
    const budget = Math.max(1000, (ctx.maxOutputChars || 40_000) - header.length - hintText.length - 4);
    const body = trimmedOutput.trim() === '' ? '(no output)' : truncateMiddle(trimmedOutput, budget, 0.3);

    return {
      content: `${header}\n\n${body}${hintText}`,
      isError: result.timedOut || result.exitCode !== 0,
      display: {
        kind: 'command',
        command,
        cwd: displayCwd,
        exitCode: result.exitCode,
        timedOut: result.timedOut,
        durationMs: result.durationMs,
        output: truncateMiddle(trimmedOutput, DISPLAY_OUTPUT_CHARS, 0.3),
      },
    };
  },
};
