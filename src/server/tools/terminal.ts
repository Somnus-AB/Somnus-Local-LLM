import type { TerminalInfo, ToolDisplay } from '../../shared/protocol';
import { terminalManager, type TerminalWaitOutcome } from '../terminals/manager';
import { tailLines } from '../terminals/render';
import { looksLikeShellPrompt, shellLabel } from '../terminals/shells';
import { resolveWorkingDirectory } from './command';
import { checkCommandSafety, getProtectedPids } from './commandGuard';
import { toDisplayPath } from './paths';
import { getSessionEnv } from './sessionEnv';
import type { PermissionTarget, ToolContext, ToolDefinition, ToolResult } from './types';
import { abortError, argBool, argInt, argString, errorMessage, formatSeconds, oneLine, truncateMiddle } from './shell';

/** Tool `terminal` (SPEC-PHASE2 §P3): one tool with an `action`, to keep the tool list short for local models. */

type Args = Record<string, unknown>;
type Action = 'open' | 'send' | 'read' | 'close' | 'list';

export const TERMINAL_DEFAULT_WAIT_MS = 3000;
export const TERMINAL_MAX_WAIT_MS = 120_000;
/** Output must be quiet this long before open/send return */
const IDLE_MS = 800;
const SHELL_READY_IDLE_MS = 400;
const SHELL_READY_MAX_MS = 20_000;
const MAX_AGENT_TERMINALS_PER_SESSION = 8;
const DEFAULT_READ_LINES = 60;
const DISPLAY_LINES = 40;
const DISPLAY_CHARS = 6000;

const ACTIONS: readonly Action[] = ['open', 'send', 'read', 'close', 'list'];
const ACTION_ALIASES: Record<string, Action> = {
  open: 'open',
  start: 'open',
  new: 'open',
  create: 'open',
  run: 'open',
  send: 'send',
  type: 'send',
  write: 'send',
  input: 'send',
  press: 'send',
  key: 'send',
  read: 'read',
  screen: 'read',
  view: 'read',
  show: 'read',
  close: 'close',
  kill: 'close',
  stop: 'close',
  exit: 'close',
  list: 'list',
  ls: 'list',
};

interface KeySpec {
  seq: string;
  /** sequence when the program enabled application cursor keys */
  appSeq?: string;
  label: string;
}

const KEYS: Record<string, KeySpec> = {
  enter: { seq: '\r', label: 'Enter' },
  'ctrl+c': { seq: '\x03', label: 'Ctrl+C' },
  'ctrl+d': { seq: '\x04', label: 'Ctrl+D' },
  'ctrl+z': { seq: '\x1a', label: 'Ctrl+Z' },
  tab: { seq: '\t', label: 'Tab' },
  escape: { seq: '\x1b', label: 'Escape' },
  up: { seq: '\x1b[A', appSeq: '\x1bOA', label: 'Up' },
  down: { seq: '\x1b[B', appSeq: '\x1bOB', label: 'Down' },
  right: { seq: '\x1b[C', appSeq: '\x1bOC', label: 'Right' },
  left: { seq: '\x1b[D', appSeq: '\x1bOD', label: 'Left' },
  backspace: { seq: '\x7f', label: 'Backspace' },
  space: { seq: ' ', label: 'Space' },
  y: { seq: 'y', label: 'y' },
  n: { seq: 'n', label: 'n' },
};

/** Keys advertised to the model (others like ctrl+l or "space" are accepted too). */
export const TERMINAL_KEY_NAMES = ['enter', 'ctrl+c', 'ctrl+d', 'ctrl+z', 'tab', 'escape', 'up', 'down', 'left', 'right', 'backspace', 'y', 'n'];

const KEY_ALIASES: Record<string, string> = {
  return: 'enter',
  newline: 'enter',
  esc: 'escape',
  arrowup: 'up',
  uparrow: 'up',
  arrowdown: 'down',
  downarrow: 'down',
  arrowleft: 'left',
  leftarrow: 'left',
  arrowright: 'right',
  rightarrow: 'right',
  bs: 'backspace',
  yes: 'y',
  no: 'n',
  interrupt: 'ctrl+c',
  eof: 'ctrl+d',
};

export function resolveTerminalKey(raw: string): KeySpec | null {
  let k = raw.trim().toLowerCase().replace(/\s+/g, '');
  if (!k) return null;
  const caret = /^\^([a-z])$/.exec(k);
  if (caret) k = `ctrl+${caret[1]}`;
  k = k.replace(/^(?:control|ctl)[+\-_]?/, 'ctrl+').replace(/^ctrl[-_]/, 'ctrl+');
  k = k.replace(/[-_]/g, '');
  k = KEY_ALIASES[k] ?? k;
  if (KEYS[k]) return KEYS[k];
  const ctrl = /^ctrl\+([a-z])$/.exec(k);
  if (ctrl) return { seq: String.fromCharCode(ctrl[1].charCodeAt(0) - 96), label: `Ctrl+${ctrl[1].toUpperCase()}` };
  return null;
}

function normalizeAction(raw: unknown): Action | null {
  const s = (argString(raw) ?? '').trim().toLowerCase();
  return ACTION_ALIASES[s] ?? null;
}

// ───────────────────────────── command guard ─────────────────────────────

/** Protected pids from the last getProtectedPids() call, for the synchronous permissionTarget check. */
let lastProtectedPids: number[] = [process.pid];

async function protectedPids(): Promise<number[]> {
  try {
    const pids = await getProtectedPids();
    if (Array.isArray(pids)) lastProtectedPids = pids;
    return lastProtectedPids;
  } catch {
    return lastProtectedPids;
  }
}

/** Text typed without Enter so far, per terminal: a command split over several sends is still checked as a whole. */
const pendingLines = new Map<string, string>();

function guardLines(lines: string[], shell: TerminalInfo['shell'], pids: number[]): string | null {
  for (const line of lines) {
    const command = line.trim();
    if (!command) continue;
    const verdict = checkCommandSafety(command, { shell, protectedPids: pids });
    if (!verdict.ok) return verdict.reason;
  }
  return null;
}

/** Complete and partial lines that `typed` produces in a terminal whose current unsent line is `pending`. */
function linesAfterTyping(pending: string, typed: string): { lines: string[]; rest: string } {
  const parts = (pending + typed).split('\r');
  return { lines: parts, rest: parts[parts.length - 1] };
}

// ───────────────────────────── helpers ─────────────────────────────

function statusText(info: TerminalInfo): string {
  if (info.status === 'running') return `running (pid ${info.pid ?? 'unknown'})`;
  return `exited${info.exitCode !== null ? ` with code ${info.exitCode}` : ''}`;
}

function ownerText(info: TerminalInfo): string {
  return info.createdBy === 'agent' ? 'opened by you' : 'opened by the user';
}

function knownTerminalsText(sessionId: string): string {
  const mine = terminalManager.list(sessionId);
  if (!mine.length) return 'There are no terminals in this session; open one with {"action": "open"}.';
  return `Terminals in this session: ${mine.map((t) => `${t.id} "${t.name}" (${t.status})`).join(', ')}.`;
}

function findTerminal(ctx: ToolContext, raw: unknown): { info: TerminalInfo } | { error: string } {
  const given = (argString(raw) ?? '').trim();
  if (!given) {
    return {
      error: `Error: "terminal_id" is required, e.g. {"action": "read", "terminal_id": "t1"}. ${knownTerminalsText(ctx.sessionId)}`,
    };
  }
  const mine = terminalManager.list(ctx.sessionId);
  const lower = given.toLowerCase();
  const id = /^\d+$/.test(lower) ? `t${lower}` : lower;
  const info = mine.find((t) => t.id === id) ?? mine.find((t) => t.name.toLowerCase() === lower);
  if (!info) return { error: `Error: no terminal "${given}" in this session. ${knownTerminalsText(ctx.sessionId)}` };
  return { info };
}

function parseWaitFor(raw: unknown): { matcher: string | RegExp | null } | { error: string } {
  if (raw === undefined || raw === null) return { matcher: null };
  const s = argString(raw);
  if (s === undefined) return { error: 'Error: "wait_for" must be a string (text to wait for, or /regex/).' };
  const trimmed = s.trim();
  if (!trimmed) return { matcher: null };
  const re = /^\/([\s\S]+)\/([a-z]*)$/.exec(trimmed);
  if (re) {
    try {
      return { matcher: new RegExp(re[1], re[2].replace(/[gy]/g, '')) };
    } catch (err) {
      return { error: `Error: invalid wait_for regular expression ${trimmed}: ${errorMessage(err)}` };
    }
  }
  return { matcher: s };
}

function clipScreen(text: string): string {
  return truncateMiddle(tailLines(text, DISPLAY_LINES), DISPLAY_CHARS, 0.1);
}

function terminalDisplay(info: TerminalInfo, action: string, input: string | null, screen: string): ToolDisplay {
  return { kind: 'terminal', terminalId: info.id, name: info.name, action, input, screen: clipScreen(screen) };
}

function lastLine(text: string): string {
  const lines = text.replace(/\s+$/, '').split('\n');
  return lines[lines.length - 1] ?? '';
}

interface TypedOutcome {
  outcome: TerminalWaitOutcome | 'not_waited';
  waited: number;
}

/** Writes `data`, then waits (idle after real output, wait_for, exit or wait_ms). Interrupts agent terminals on abort. */
async function typeAndWait(
  info: TerminalInfo,
  data: string,
  opts: { echo: string; matcher: string | RegExp | null; waitMs: number; signal: AbortSignal },
): Promise<TypedOutcome> {
  await terminalManager.drain(info.id);
  if (opts.waitMs <= 0) {
    terminalManager.write(info.id, data);
    return { outcome: 'not_waited', waited: 0 };
  }
  const started = Date.now();
  const pending = terminalManager.waitForOutput(
    info.id,
    opts.matcher !== null
      ? { idleMs: opts.waitMs + 1, maxMs: opts.waitMs, match: opts.matcher, signal: opts.signal, requireOutput: true }
      : { idleMs: IDLE_MS, maxMs: opts.waitMs, signal: opts.signal, requireOutput: true, ignoreEcho: opts.echo },
  );
  terminalManager.write(info.id, data);
  const outcome = await pending;
  if (outcome === 'aborted') {
    // the run was stopped: interrupt what the agent started in its own terminal
    if (info.createdBy === 'agent') terminalManager.write(info.id, '\x03');
    pendingLines.delete(info.id);
    throw abortError();
  }
  await terminalManager.drain(info.id);
  return { outcome, waited: Date.now() - started };
}

function outcomeText(
  result: TypedOutcome,
  info: TerminalInfo,
  screen: string,
  waitFor: string | null,
  waitMs: number,
): string {
  switch (result.outcome) {
    case 'not_waited':
      return 'sent (not waiting for output because wait_ms is 0). Use {"action": "read"} to see the result.';
    case 'matched':
      return `wait_for ${JSON.stringify(waitFor)} appeared after ${formatSeconds(result.waited)}.`;
    case 'exited':
      return `the terminal's shell exited${info.exitCode !== null ? ` with code ${info.exitCode}` : ''}. Open a new terminal to continue.`;
    case 'timeout':
      if (waitFor !== null) {
        return `wait_for ${JSON.stringify(waitFor)} did not appear within ${formatSeconds(waitMs)}. The program is still running: read again later or send input/keys.`;
      }
      return `still running after ${formatSeconds(result.waited)}. Read again later with {"action": "read"}, or wait longer with wait_ms / wait_for.`;
    case 'idle':
    default:
      if (looksLikeShellPrompt(lastLine(screen), info.shell)) return 'the shell prompt is back — the command finished.';
      return `output settled after ${formatSeconds(result.waited)}; the program is still running and may be waiting for input (answer with send).`;
  }
}

function finalize(ctx: ToolContext, content: string, extra: Omit<ToolResult, 'content'> = {}): ToolResult {
  return { content: truncateMiddle(content, ctx.maxOutputChars || 40_000, 0.2), ...extra };
}

function errorResult(content: string, display: ToolDisplay | null = null): ToolResult {
  return { content, isError: true, display };
}

// ───────────────────────────── actions ─────────────────────────────

async function openAction(args: Args, ctx: ToolContext): Promise<ToolResult> {
  const command = (argString(args.command) ?? '').trim();
  const cwdResult = resolveWorkingDirectory(ctx, args.cwd);
  if ('error' in cwdResult) return errorResult(cwdResult.error);
  const wait = parseWaitFor(args.wait_for);
  if ('error' in wait) return errorResult(wait.error);
  const waitMs = argInt(args.wait_ms, TERMINAL_DEFAULT_WAIT_MS, 0, TERMINAL_MAX_WAIT_MS);
  const shell = ctx.settings?.shell ?? 'powershell';

  const open = terminalManager.list(ctx.sessionId).filter((t) => t.status === 'running' && t.createdBy === 'agent');
  if (open.length >= MAX_AGENT_TERMINALS_PER_SESSION) {
    return errorResult(
      `Error: ${open.length} terminals are already open (${open.map((t) => t.id).join(', ')}). Reuse one with {"action": "send"} or close the ones you no longer need with {"action": "close", "terminal_id": "…"}.`,
    );
  }
  if (command) {
    const blocked = guardLines([command], shell, await protectedPids());
    if (blocked) return errorResult(blocked);
  }

  let info: TerminalInfo;
  try {
    info = terminalManager.create({
      sessionId: ctx.sessionId,
      cwd: cwdResult.cwd,
      shell,
      name: oneLine(argString(args.name) ?? '', 60) || undefined,
      createdBy: 'agent',
      // §21.7: a builder session's registered environment (order guard) reaches every shell it opens
      env: getSessionEnv(ctx.sessionId),
    });
  } catch (err) {
    return errorResult(`Error: could not open a terminal: ${errorMessage(err)}`);
  }

  // wait for the first prompt so typed input isn't raced against the shell's startup
  const ready = await terminalManager.waitForOutput(info.id, {
    idleMs: SHELL_READY_IDLE_MS,
    maxMs: SHELL_READY_MAX_MS,
    requireOutput: true,
    ignoreEcho: '',
    signal: ctx.signal,
  });
  if (ready === 'aborted') {
    await terminalManager.kill(info.id);
    throw abortError();
  }
  await terminalManager.drain(info.id);

  let result: TypedOutcome | null = null;
  if (command && ready !== 'exited') {
    terminalManager.readNew(info.id); // the next read starts at the prompt line the command is typed on
    result = await typeAndWait(info, `${command}\r`, { echo: command, matcher: wait.matcher, waitMs, signal: ctx.signal });
  }
  const current = terminalManager.get(info.id) ?? { ...info, status: 'exited' as const };
  const screen = terminalManager.readNew(info.id);

  const lines: string[] = [];
  lines.push(
    `Opened terminal ${info.id} "${info.name}" (${shellLabel(info.shell)}, cwd: ${toDisplayPath(ctx.workspace, info.cwd)}).`,
  );
  if (command) lines.push(`Typed: ${command}`);
  if (result) {
    lines.push(`Status: ${outcomeText(result, current, screen, argString(args.wait_for)?.trim() || null, waitMs)}`);
  } else if (current.status === 'exited' || ready === 'exited') {
    lines.push(`Status: the shell exited${current.exitCode !== null ? ` with code ${current.exitCode}` : ''} right after starting.`);
  } else if (ready === 'timeout') {
    lines.push('Status: the shell has not shown a prompt yet. Read the screen with {"action": "read"} in a moment.');
  } else {
    lines.push('Status: ready for input.');
  }
  lines.push('', command ? 'Output:' : 'Screen:', screen.trim() ? screen : '(nothing on the screen yet)');
  if (current.status === 'running') {
    lines.push(
      '',
      `Next: type with {"action": "send", "terminal_id": "${info.id}", "input": "…"}, press keys with "key" (e.g. "ctrl+c"), and close it with {"action": "close", "terminal_id": "${info.id}"} when you are done.`,
    );
  }
  return finalize(ctx, lines.join('\n'), {
    isError: current.status === 'exited' && current.exitCode !== null && current.exitCode !== 0,
    display: terminalDisplay(current, 'open', command || null, screen),
  });
}

async function sendAction(args: Args, ctx: ToolContext): Promise<ToolResult> {
  const found = findTerminal(ctx, args.terminal_id);
  if ('error' in found) return errorResult(found.error);
  const { info } = found;
  if (info.status !== 'running') {
    const screen = terminalManager.readScreen(info.id, 20);
    return errorResult(
      `Error: terminal ${info.id} "${info.name}" has ${statusText(info)}; it can't receive input. Open a new terminal with {"action": "open"}.\n\nLast screen:\n${screen || '(empty)'}`,
      terminalDisplay(info, 'send', null, screen),
    );
  }

  const rawInput = argString(args.input);
  const rawKey = (argString(args.key) ?? '').trim();
  const typed = rawInput !== undefined;
  if (!typed && !rawKey) {
    return errorResult(
      `Error: send needs "input" (text to type) or "key" (a key to press). Examples: {"action": "send", "terminal_id": "${info.id}", "input": "yes"} or {"action": "send", "terminal_id": "${info.id}", "key": "ctrl+c"}.`,
    );
  }
  let key: KeySpec | null = null;
  if (rawKey) {
    key = resolveTerminalKey(rawKey);
    if (!key) {
      return errorResult(`Error: unknown key "${rawKey}". Use one of: ${TERMINAL_KEY_NAMES.join(', ')} (or ctrl+<letter>).`);
    }
  }
  const wait = parseWaitFor(args.wait_for);
  if ('error' in wait) return errorResult(wait.error);
  const waitMs = argInt(args.wait_ms, TERMINAL_DEFAULT_WAIT_MS, 0, TERMINAL_MAX_WAIT_MS);

  const text = typed ? (rawInput ?? '').replace(/\r\n|\n/g, '\r') : '';
  const pressEnter = typed && argBool(args.press_enter, !key);
  const keySeq = key ? (key.appSeq && terminalManager.applicationCursorKeys(info.id) ? key.appSeq : key.seq) : '';
  const data = text + (pressEnter ? '\r' : '') + keySeq;

  // command guard: everything that would reach the shell's line editor, including an earlier unsent partial line
  const pending = pendingLines.get(info.id) ?? '';
  const afterText = linesAfterTyping(pending, text + (pressEnter ? '\r' : ''));
  let rest = afterText.rest;
  const toCheck = [...afterText.lines];
  if (keySeq === '\r') {
    rest = '';
  } else if (keySeq === '\x03' || keySeq === '\x04') {
    rest = '';
  }
  const blocked = guardLines(toCheck, info.shell, await protectedPids());
  if (blocked) return errorResult(blocked, terminalDisplay(info, 'send', typed ? oneLine(text, 200) : key?.label ?? null, ''));

  const result = await typeAndWait(info, data, {
    echo: text,
    matcher: wait.matcher,
    waitMs,
    signal: ctx.signal,
  });
  if (rest) pendingLines.set(info.id, rest);
  else pendingLines.delete(info.id);

  const current = terminalManager.get(info.id) ?? { ...info, status: 'exited' as const };
  const output = terminalManager.readNew(info.id);
  const shown = output.trim() ? output : terminalManager.readScreen(info.id, 20);

  const inputLabel = typed ? JSON.stringify(oneLine(text.replace(/\r/g, '\n'), 200)) : '';
  let header: string;
  if (!typed && key) header = `Pressed ${key.label} in ${info.id} "${info.name}".`;
  else header = `Typed ${inputLabel}${pressEnter ? ' + Enter' : ''}${key ? `, then pressed ${key.label}` : ''} in ${info.id} "${info.name}".`;

  const lines = [
    header,
    `Status: ${outcomeText(result, current, shown, argString(args.wait_for)?.trim() || null, waitMs)}`,
    '',
    output.trim() ? `New output:\n${output}` : `(no new output) Current screen:\n${shown || '(empty)'}`,
  ];
  const displayInput = typed ? `${oneLine(text.replace(/\r/g, '\n'), 200)}${key ? ` + ${key.label}` : ''}` : key?.label ?? null;
  return finalize(ctx, lines.join('\n'), {
    display: terminalDisplay(current, !typed && key ? 'key' : 'send', displayInput, shown),
  });
}

async function readAction(args: Args, ctx: ToolContext): Promise<ToolResult> {
  const found = findTerminal(ctx, args.terminal_id);
  if ('error' in found) return errorResult(found.error);
  const { info } = found;
  const count = argInt(args.lines, DEFAULT_READ_LINES, 1, 2000);
  await terminalManager.drain(info.id);
  const screen = terminalManager.readScreen(info.id, count);
  terminalManager.readNew(info.id); // later sends report only output after this read
  const current = terminalManager.get(info.id) ?? info;
  const content =
    `Terminal ${current.id} "${current.name}" — ${statusText(current)}, ${ownerText(current)}, cwd: ${toDisplayPath(ctx.workspace, current.cwd)}\n\n` +
    `Screen (last ${count} lines):\n${screen.trim() ? screen : '(empty)'}`;
  return finalize(ctx, content, { display: terminalDisplay(current, 'read', null, screen) });
}

async function closeAction(args: Args, ctx: ToolContext): Promise<ToolResult> {
  const found = findTerminal(ctx, args.terminal_id);
  if ('error' in found) return errorResult(found.error);
  const { info } = found;
  if (info.createdBy === 'user') {
    return errorResult(
      `Error: terminal ${info.id} "${info.name}" was opened by the user; only close terminals you opened. Ask the user if it should be closed.`,
    );
  }
  await terminalManager.drain(info.id);
  const screen = terminalManager.readScreen(info.id, 20);
  const wasRunning = info.status === 'running';
  await terminalManager.kill(info.id);
  pendingLines.delete(info.id);
  const headline = wasRunning
    ? `Closed terminal ${info.id} "${info.name}"; its shell and every program running in it were stopped.`
    : `Closed terminal ${info.id} "${info.name}" (its shell had already ${statusText(info)}).`;
  return finalize(ctx, `${headline}\n\nFinal screen:\n${screen.trim() ? screen : '(empty)'}`, {
    display: terminalDisplay({ ...info, status: 'exited' }, 'close', null, screen),
  });
}

async function listAction(_args: Args, ctx: ToolContext): Promise<ToolResult> {
  const mine = terminalManager.list(ctx.sessionId);
  if (!mine.length) {
    const text = 'No terminals in this session. Open one with {"action": "open"}.';
    return { content: text, display: { kind: 'text', text } };
  }
  const text = mine
    .map(
      (t) =>
        `${t.id}  "${t.name}"  ${statusText(t)}  ${ownerText(t)}  ${shellLabel(t.shell)}  cwd: ${toDisplayPath(ctx.workspace, t.cwd)}`,
    )
    .join('\n');
  return { content: `Terminals in this session:\n${text}`, display: { kind: 'text', text } };
}

// ───────────────────────────── definition ─────────────────────────────

const IS_WIN = process.platform === 'win32';

const DESCRIPTION =
  'A real interactive terminal (a shell you type into; the user sees it live). Use it for programs that wait for keyboard input: ' +
  'prompts and questions, REPLs (node, python), interactive CLIs and installers, TUIs. ' +
  'For normal one-shot commands use run_command (it returns the exit code); for dev servers and watchers use start_process. ' +
  'Actions: "open" starts a terminal (optionally runs `command`) and returns its terminal_id; "send" types `input` + Enter, or presses a `key` such as "ctrl+c"; ' +
  '"read" shows the screen; "close" stops the terminal; "list" shows all terminals. ' +
  (IS_WIN ? 'The shell is PowerShell unless the user chose cmd or Git Bash. ' : '') +
  'Example: {"action": "open", "command": "node ask.js"}, then {"action": "send", "terminal_id": "t1", "input": "Ada"}.';

function describeSend(args: Args, name: string): string {
  const key = argString(args.key)?.trim();
  const input = argString(args.input);
  if (input !== undefined) return `Type ${JSON.stringify(oneLine(input, 100))}${key ? ` and press ${key}` : ''} in ${name}`;
  if (key) return `Press ${resolveTerminalKey(key)?.label ?? key} in ${name}`;
  return `Send input to ${name}`;
}

function terminalNameFor(args: Args, ctx: { sessionId: string }): string {
  const raw = (argString(args.terminal_id) ?? '').trim();
  if (!raw) return 'the terminal';
  const lower = raw.toLowerCase();
  const id = /^\d+$/.test(lower) ? `t${lower}` : lower;
  const info = terminalManager.list(ctx.sessionId).find((t) => t.id === id || t.name.toLowerCase() === lower);
  return info ? `${info.id} "${info.name}"` : raw;
}

function blockedWithoutPrompt(lines: string[], shell: TerminalInfo['shell']): boolean {
  try {
    return guardLines(lines, shell, lastProtectedPids) !== null;
  } catch {
    return false;
  }
}

export const terminalTool: ToolDefinition<Args> = {
  name: 'terminal',
  description: DESCRIPTION,
  parameters: {
    type: 'object',
    properties: {
      action: { type: 'string', enum: [...ACTIONS], description: 'What to do: open, send, read, close or list.' },
      terminal_id: { type: 'string', description: 'Terminal id returned by open, e.g. "t1" (for send, read, close).' },
      command: { type: 'string', description: 'open: command to run right away, e.g. "npm init" or "python".' },
      name: { type: 'string', description: 'open: short label for the terminal, e.g. "python repl".' },
      cwd: { type: 'string', description: 'open: working directory relative to the project root (default: the project root).' },
      input: { type: 'string', description: 'send: text to type. Enter is pressed after it unless press_enter is false.' },
      key: {
        type: 'string',
        enum: TERMINAL_KEY_NAMES,
        description: 'send: a key to press instead of text, e.g. "ctrl+c" to interrupt, "enter", "up", "y".',
      },
      press_enter: { type: 'boolean', description: 'send: press Enter after input (default true).' },
      wait_for: {
        type: 'string',
        description: 'open/send: wait until this text (case-insensitive) or /regex/ appears, e.g. "What is your name?".',
      },
      wait_ms: { type: 'integer', description: 'open/send: maximum time to wait for output in ms (default 3000, max 120000).' },
      lines: { type: 'integer', description: 'read: how many of the latest screen lines to return (default 60).' },
    },
    required: ['action'],
  },
  // Static class for callers that don't use permissionTarget; the per-call class comes from permissionTarget.
  permission: 'execute',
  allowedInPlanMode: true,
  describe(args) {
    const a = args ?? {};
    switch (normalizeAction(a.action)) {
      case 'open': {
        const command = oneLine(a.command, 100);
        return command ? `Run ${command} in a terminal` : 'Open a terminal';
      }
      case 'send':
        return describeSend(a, terminalNameFor(a, { sessionId: '' }).replace(/^the terminal$/, 'the terminal'));
      case 'read':
        return `Read terminal ${oneLine(a.terminal_id, 40) || ''}`.trim();
      case 'close':
        return `Close terminal ${oneLine(a.terminal_id, 40) || ''}`.trim();
      case 'list':
        return 'List terminals';
      default:
        return 'Use the terminal';
    }
  },
  permissionTarget(args, ctx): PermissionTarget {
    const a = args ?? {};
    void protectedPids(); // refresh the cached list for later checks
    const action = normalizeAction(a.action);
    if (action === 'open') {
      const command = (argString(a.command) ?? '').trim();
      if (command) {
        // blocked commands never reach the user as a prompt: execute() returns the guard's error
        if (blockedWithoutPrompt([command], IS_WIN ? 'powershell' : 'bash')) {
          return { cls: 'read', description: `Blocked command: ${oneLine(command, 200)}` };
        }
        return { cls: 'execute', command, description: command };
      }
      return {
        cls: 'execute',
        rule: 'execute:terminal',
        label: 'Always allow terminal input in this session',
        description: 'Open an interactive terminal',
      };
    }
    if (action === 'send') {
      const raw = (argString(a.terminal_id) ?? '').trim().toLowerCase();
      const id = /^\d+$/.test(raw) ? `t${raw}` : raw;
      const info = terminalManager.list(ctx.sessionId).find((t) => t.id === id || t.name.toLowerCase() === raw);
      const input = argString(a.input);
      if (info && input !== undefined) {
        const pending = pendingLines.get(info.id) ?? '';
        const { lines } = linesAfterTyping(pending, input.replace(/\r\n|\n/g, '\r'));
        if (blockedWithoutPrompt(lines, info.shell)) {
          return { cls: 'read', description: `Blocked input: ${oneLine(input, 200)}` };
        }
      }
      return {
        cls: 'execute',
        rule: 'execute:terminal',
        label: 'Always allow terminal input in this session',
        description: describeSend(a, info ? `${info.id} "${info.name}"` : raw || 'the terminal'),
      };
    }
    return { cls: 'read' };
  },
  async execute(args, ctx): Promise<ToolResult> {
    const a = args ?? {};
    const action = normalizeAction(a.action);
    switch (action) {
      case 'open':
        return openAction(a, ctx);
      case 'send':
        return sendAction(a, ctx);
      case 'read':
        return readAction(a, ctx);
      case 'close':
        return closeAction(a, ctx);
      case 'list':
        return listAction(a, ctx);
      default:
        return errorResult(
          `Error: "action" must be one of ${ACTIONS.join(', ')}${a.action !== undefined ? ` (got ${JSON.stringify(a.action)})` : ''}. Example: {"action": "open", "command": "node ask.js"}.`,
        );
    }
  },
};
