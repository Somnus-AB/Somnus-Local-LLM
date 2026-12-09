import fs from 'node:fs';
import path from 'node:path';
import type { PermissionCheckInput, PermissionTarget, PermissionVerdict, ToolDefinition } from './types';
import { GLOB_CHARS, isInside, resolveInWorkspace, splitAbsoluteGlob, toDisplayPath } from './paths';
import { isLocalHostname, normalizeRequestUrl } from './web';

const ALLOW: PermissionVerdict = { action: 'allow' };

export const PLAN_MODE_EDIT_REASON =
  'Plan mode is on: file changes are not allowed. Finish investigating and present your plan; the user will switch modes to execute it.';
export const PLAN_MODE_EXECUTE_REASON =
  'Plan mode is on: running commands is not allowed. Finish investigating with the read-only tools and present your plan; the user will switch modes to execute it.';
export const PLAN_MODE_NETWORK_REASON =
  'Plan mode is on: only GET requests to local servers are allowed. Finish investigating and present your plan; the user will switch modes to execute it.';
export const PLAN_MODE_TERMINAL_CLOSE_REASON =
  'Plan mode is on: closing terminals is not allowed. You may read and list terminals; the user will switch modes to execute your plan.';
export const PLAN_MODE_UNCHECKED_REASON =
  'Plan mode is on and this tool call could not be checked, so it was not run. Investigate with the read-only tools and present your plan.';

/** "Always allow" rule and prompt texts for screen captures (take_screenshot target "screen"). */
export const SCREEN_RULE = 'screen';
export const SCREEN_PROMPT_TITLE = 'Capture your screen';
export const SCREEN_ALWAYS_ALLOW_LABEL = 'Always allow screen captures in this session';

/** Terminal tool actions that close a terminal (the tool's own aliases). */
const TERMINAL_CLOSE_ACTIONS = new Set(['close', 'kill', 'stop', 'exit']);

/** Commands whose rule prefix includes the second token (e.g. `npm test`, `git status`, `python -m`). */
const TWO_TOKEN_COMMANDS = new Set([
  'npm',
  'pnpm',
  'yarn',
  'npx',
  'bun',
  'bunx',
  'pip',
  'pip3',
  'python',
  'python3',
  'py',
  'node',
  'git',
  'cargo',
  'go',
  'dotnet',
  'uv',
  'poetry',
  'deno',
  'composer',
]);

/** Redirections that only merge/discard streams (they can't write files). */
const HARMLESS_REDIRECTS = /(?:^|\s)(?:[0-9*])?>&[0-9](?=\s|$)|(?:^|\s)(?:[0-9*])?>\s*(?:\$null|nul|\/dev\/null)(?=\s|$)/gi;

function tokenize(command: string): string[] {
  const tokens: string[] = [];
  const re = /"([^"]*)"|'([^']*)'|(\S+)/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(command))) tokens.push(m[1] ?? m[2] ?? m[3] ?? '');
  return tokens;
}

function normalizeExecutable(token: string): string {
  if (/[\\/]/.test(token)) return token; // explicit paths stay as typed
  const base = token.replace(/\.(?:exe|cmd|bat|com|ps1)$/i, '');
  return process.platform === 'win32' ? base.toLowerCase() : base;
}

/**
 * Rule prefix for "always allow" of a command: the first token, plus the second token for package managers /
 * interpreters / git (`npm test`, `git status`, `python -m`). Chained or composite commands (`&&`, `||`, `;`, `|`,
 * `&`, backticks, `$(`, newlines, file redirections) return `*` — they can only be auto-allowed by `execute:*`.
 */
export function commandRulePrefix(command: string): string {
  let cmd = String(command ?? '').trim();
  if (!cmd) return '*';
  // PowerShell call operator: & "C:\tools\x.exe" args
  if (/^&\s/.test(cmd)) cmd = cmd.slice(1).trim();
  const withoutHarmless = cmd.replace(HARMLESS_REDIRECTS, ' ');
  if (/[;|&`\r\n<>]|\$\(/.test(withoutHarmless)) return '*';
  const tokens = tokenize(withoutHarmless);
  if (!tokens.length || !tokens[0]) return '*';
  const first = normalizeExecutable(tokens[0]);
  if (TWO_TOKEN_COMMANDS.has(first) && tokens[1]) return `${first} ${tokens[1]}`;
  return first;
}

function staticGlobBase(pattern: string, base: string): string {
  const abs = splitAbsoluteGlob(pattern);
  if (abs) return path.resolve(abs.base);
  const normalized = process.platform === 'win32' ? pattern.replace(/\\/g, '/') : pattern;
  const segments = normalized.split('/');
  const idx = segments.findIndex((s) => GLOB_CHARS.test(s));
  const staticSegments = idx === -1 ? segments.slice(0, -1) : segments.slice(0, idx);
  return path.resolve(base, ...staticSegments.filter((s) => s !== ''));
}

function readTargets(tool: ToolDefinition, args: Record<string, unknown>, workspace: string): string[] {
  const targets: string[] = [];
  const given = typeof args.path === 'string' && args.path.trim() ? args.path : null;
  const base = given ? resolveInWorkspace(workspace, given) : path.resolve(workspace);
  if (given) targets.push(base);
  if (tool.name === 'glob' && typeof args.pattern === 'string' && args.pattern.trim()) {
    targets.push(staticGlobBase(args.pattern.trim(), base));
  }
  if (tool.name === 'grep' && typeof args.glob === 'string' && args.glob.trim()) {
    targets.push(staticGlobBase(args.glob.trim(), base));
  }
  return targets;
}

function existsSafe(p: string): boolean {
  try {
    return fs.existsSync(p);
  } catch {
    return false;
  }
}

function describeSafe(tool: ToolDefinition, args: Record<string, unknown>): string {
  try {
    const text = tool.describe(args);
    return typeof text === 'string' && text ? text : tool.name;
  } catch {
    return tool.name;
  }
}

/** Reads outside the workspace ask (unless bypass / `read-outside`). `targets` null = derive from args (static tools). */
function checkRead(input: PermissionCheckInput, targets: string[] | null): PermissionVerdict {
  const { tool, args, mode, workspace, allowRules } = input;
  const outside = (targets ?? readTargets(tool, args, workspace)).find((t) => !isInside(workspace, t));
  if (!outside) return ALLOW;
  if (mode === 'bypass' || allowRules.includes('read-outside')) return ALLOW;
  return {
    action: 'ask',
    title: 'Read outside the project',
    description: outside,
    alwaysAllowRule: 'read-outside',
    alwaysAllowLabel: 'Always allow reading outside the project in this session',
  };
}

function checkEdit(input: PermissionCheckInput, targetPath?: string): PermissionVerdict {
  const { args, mode, workspace, allowRules } = input;
  if (mode === 'bypass') return ALLOW;
  if (mode === 'plan') return { action: 'deny', reason: PLAN_MODE_EDIT_REASON };
  const given = targetPath ?? (typeof args.path === 'string' ? args.path.trim() : '');
  const target = given ? resolveInWorkspace(workspace, given) : path.resolve(workspace);
  const creating = !existsSafe(target);
  if (!isInside(workspace, target)) {
    if (allowRules.includes('edit-outside')) return ALLOW;
    return {
      action: 'ask',
      title: creating ? 'Create file outside the project' : 'Edit file outside the project',
      description: target,
      alwaysAllowRule: 'edit-outside',
      alwaysAllowLabel: 'Always allow file edits outside the project in this session',
    };
  }
  if (mode === 'acceptEdits' || allowRules.includes('edit')) return ALLOW;
  return {
    action: 'ask',
    title: creating ? 'Create file' : 'Edit file',
    description: toDisplayPath(workspace, target),
    alwaysAllowRule: 'edit',
    alwaysAllowLabel: 'Always allow file edits in this session',
  };
}

function executeTitle(tool: ToolDefinition): string {
  if (tool.name === 'start_process') return 'Start background process';
  if (tool.name === 'terminal') return 'Run in terminal';
  return 'Run command';
}

function checkExecute(input: PermissionCheckInput, target?: PermissionTarget): PermissionVerdict {
  const { tool, args, mode, allowRules } = input;
  if (mode === 'bypass') return ALLOW;
  if (mode === 'plan') return { action: 'deny', reason: PLAN_MODE_EXECUTE_REASON };

  // A dedicated rule (e.g. "execute:terminal", "browser-eval") instead of a command prefix.
  if (target?.rule) {
    const rule = target.rule;
    if (allowRules.includes(rule)) return ALLOW;
    if (rule.startsWith('execute:') && allowRules.includes('execute:*')) return ALLOW;
    return {
      action: 'ask',
      title: tool.name === 'terminal' ? 'Use terminal' : tool.name === 'browser' ? 'Run JavaScript in the page' : `Use ${tool.name}`,
      description: target.description ?? describeSafe(tool, args),
      alwaysAllowRule: rule,
      alwaysAllowLabel: target.label ?? `Always allow ${tool.name} in this session`,
    };
  }

  const command = (target?.command ?? (typeof args.command === 'string' ? args.command : '')).trim();
  const prefix = commandRulePrefix(command);
  if (allowRules.includes('execute:*')) return ALLOW;
  if (prefix !== '*' && allowRules.includes(`execute:${prefix}`)) return ALLOW;
  return {
    action: 'ask',
    title: executeTitle(tool),
    description: target?.description ?? command,
    alwaysAllowRule: `execute:${prefix}`,
    alwaysAllowLabel: prefix === '*' ? 'Always allow all commands in this session' : `Always allow \`${prefix}\` commands in this session`,
  };
}

function checkNetwork(input: PermissionCheckInput, target?: PermissionTarget): PermissionVerdict {
  const { tool, args, mode, allowRules } = input;
  const rawUrl = target?.url ?? (typeof args.url === 'string' ? args.url : '');
  const url = normalizeRequestUrl(rawUrl);
  const method = target
    ? 'GET'
    : (typeof args.method === 'string' && args.method.trim() ? args.method.trim() : 'GET').toUpperCase();
  // An unparseable URL can't reach anything; let the tool report the problem.
  if (!url) return ALLOW;
  const host = url.hostname.toLowerCase();
  if (isLocalHostname(host)) {
    if (mode === 'plan' && method !== 'GET' && method !== 'HEAD') return { action: 'deny', reason: PLAN_MODE_NETWORK_REASON };
    return ALLOW;
  }
  if (mode === 'bypass') return ALLOW;
  const rule = target?.rule ?? `network:${host}`;
  const ask: PermissionVerdict = {
    action: 'ask',
    title: tool.name === 'browser' ? 'Open web page' : 'HTTP request',
    description: target?.description ?? `${method} ${url.href}`,
    alwaysAllowRule: rule,
    alwaysAllowLabel: target?.label ?? `Always allow requests to ${host} in this session`,
  };
  if (mode === 'plan') return ask;
  if (allowRules.includes(rule)) return ALLOW;
  return ask;
}

/** Screen captures: bypass → allow; otherwise (plan mode too) ask unless the "screen" rule was granted. */
function checkScreen(input: PermissionCheckInput, target?: PermissionTarget): PermissionVerdict {
  const { tool, args, mode, allowRules } = input;
  if (mode === 'bypass') return ALLOW;
  const rule = target?.rule ?? SCREEN_RULE;
  if (allowRules.includes(rule)) return ALLOW;
  const described = describeSafe(tool, args);
  const description = target?.description && target.description !== SCREEN_PROMPT_TITLE ? target.description : described;
  return {
    action: 'ask',
    title: SCREEN_PROMPT_TITLE,
    description,
    alwaysAllowRule: rule,
    alwaysAllowLabel: target?.label ?? SCREEN_ALWAYS_ALLOW_LABEL,
  };
}

function genericAsk(tool: ToolDefinition, args: Record<string, unknown>): PermissionVerdict {
  return {
    action: 'ask',
    title: `Use ${tool.name}`,
    description: describeSafe(tool, args),
    alwaysAllowRule: `tool:${tool.name}`,
    alwaysAllowLabel: `Always allow ${tool.name} in this session`,
  };
}

/** Plan-mode refusals that the per-call class alone doesn't express. */
function planModeRefusal(input: PermissionCheckInput, target: PermissionTarget | null): string | null {
  if (input.mode !== 'plan') return null;
  if (target?.planModeDenyReason) return target.planModeDenyReason;
  if (input.tool.name === 'terminal') {
    const action = typeof input.args.action === 'string' ? input.args.action.trim().toLowerCase() : '';
    if (TERMINAL_CLOSE_ACTIONS.has(action)) return PLAN_MODE_TERMINAL_CLOSE_REASON;
  }
  return null;
}

function resolveTarget(input: PermissionCheckInput): { target: PermissionTarget | null; failed: boolean } {
  const { tool } = input;
  if (typeof tool.permissionTarget !== 'function') return { target: null, failed: false };
  try {
    const target = tool.permissionTarget(input.args, { sessionId: input.sessionId ?? '', workspace: input.workspace });
    if (!target || typeof target !== 'object' || typeof target.cls !== 'string') return { target: null, failed: true };
    return { target, failed: false };
  } catch {
    return { target: null, failed: true };
  }
}

/**
 * Decide whether a tool call may run. SPEC §8, SPEC-PHASE2 §P3. Tools with `permissionTarget` get a per-call class
 * (e.g. the browser tool: 'network' for opening an external page, 'read' for a snapshot); `planModeDenyReason` and
 * terminal close refuse the call in plan mode even though the tool itself is offered there.
 */
export function checkPermission(input: PermissionCheckInput): PermissionVerdict {
  const normalized: PermissionCheckInput = {
    ...input,
    args: input.args && typeof input.args === 'object' ? input.args : {},
    allowRules: Array.isArray(input.allowRules) ? input.allowRules : [],
  };
  const { tool, mode } = normalized;
  const { target, failed } = resolveTarget(normalized);
  if (failed) {
    if (mode === 'bypass') return ALLOW;
    if (mode === 'plan') return { action: 'deny', reason: PLAN_MODE_UNCHECKED_REASON };
    return genericAsk(tool, normalized.args);
  }

  const refusal = planModeRefusal(normalized, target);
  if (refusal) return { action: 'deny', reason: refusal };

  const cls = target ? target.cls : tool.permission;
  switch (cls) {
    case 'interactive':
      return ALLOW;
    case 'read':
      // Dynamic targets name their path explicitly; no path means the call reads nothing on disk (terminal screen,
      // page snapshot, …).
      return checkRead(normalized, target ? (target.path ? [target.path] : []) : null);
    case 'edit':
      return checkEdit(normalized, target?.path);
    case 'execute':
      return checkExecute(normalized, target ?? undefined);
    case 'network':
      return checkNetwork(normalized, target ?? undefined);
    case 'screen':
      return checkScreen(normalized, target ?? undefined);
    default:
      return genericAsk(tool, normalized.args);
  }
}
