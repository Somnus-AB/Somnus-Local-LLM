import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';
import type { PermissionMode } from '../../src/shared/protocol';
import { defaultSettings } from '../../src/server/config';
import { PLAN_MODE_BROWSER_REASON, createBrowserTool, type BrowserToolManager } from '../../src/server/tools/browser';
import { getTool, getToolsForMode } from '../../src/server/tools/index';
import {
  PLAN_MODE_EXECUTE_REASON,
  PLAN_MODE_TERMINAL_CLOSE_REASON,
  PLAN_MODE_UNCHECKED_REASON,
  checkPermission,
  commandRulePrefix,
} from '../../src/server/tools/permissions';
import type { PermissionVerdict, ToolDefinition } from '../../src/server/tools/types';

// The guard's protected-pid lookup spawns a process query; the name-based rules used here don't need it.
vi.mock('../../src/server/tools/commandGuard', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../src/server/tools/commandGuard')>();
  return { ...actual, getProtectedPids: async () => [process.pid], cachedProtectedPids: () => [process.pid] };
});

const MODES: PermissionMode[] = ['default', 'acceptEdits', 'plan', 'bypass'];

let ws: string;
let outside: string;

beforeAll(() => {
  const root = fs.realpathSync.native(fs.mkdtempSync(path.join(os.tmpdir(), 'lc-perm-')));
  ws = path.join(root, 'project');
  outside = path.join(root, 'project-other');
  fs.mkdirSync(path.join(ws, 'src'), { recursive: true });
  fs.writeFileSync(path.join(ws, 'src', 'existing.ts'), 'x');
  fs.mkdirSync(outside, { recursive: true });
});
afterAll(() => fs.rmSync(path.dirname(ws), { recursive: true, force: true }));

function tool(name: string): ToolDefinition {
  const t = getTool(name);
  if (!t) throw new Error(`missing tool ${name}`);
  return t;
}

function check(name: string, args: Record<string, unknown>, mode: PermissionMode, allowRules: string[] = []): PermissionVerdict {
  return checkPermission({ tool: tool(name), args, mode, workspace: ws, allowRules });
}

describe('read permissions', () => {
  it('allows reads inside the workspace in every mode', () => {
    for (const mode of MODES) {
      expect(check('read_file', { path: 'src/existing.ts' }, mode)).toEqual({ action: 'allow' });
      expect(check('list_directory', {}, mode)).toEqual({ action: 'allow' });
      expect(check('grep', { pattern: 'x', path: 'src' }, mode)).toEqual({ action: 'allow' });
      expect(check('list_processes', {}, mode)).toEqual({ action: 'allow' });
      expect(check('todo_write', { todos: [] }, mode)).toEqual({ action: 'allow' });
    }
  });

  it('asks for reads outside the workspace unless bypass or read-outside rule', () => {
    const target = path.join(outside, 'secret.txt');
    for (const mode of ['default', 'acceptEdits', 'plan'] as const) {
      expect(check('read_file', { path: target }, mode)).toMatchObject({
        action: 'ask',
        alwaysAllowRule: 'read-outside',
        description: target,
      });
    }
    expect(check('read_file', { path: target }, 'bypass')).toEqual({ action: 'allow' });
    expect(check('read_file', { path: target }, 'default', ['read-outside'])).toEqual({ action: 'allow' });
    expect(check('read_file', { path: '../project-other/x' }, 'default')).toMatchObject({ action: 'ask' });
  });

  it('checks glob patterns and grep globs that escape the workspace', () => {
    expect(check('glob', { pattern: '**/*.ts' }, 'default')).toEqual({ action: 'allow' });
    expect(check('glob', { pattern: '../project-other/**/*.ts' }, 'default')).toMatchObject({ action: 'ask' });
    expect(check('glob', { pattern: `${outside.replace(/\\/g, '/')}/**/*` }, 'default')).toMatchObject({ action: 'ask' });
    expect(check('grep', { pattern: 'x', glob: '../../**/*' }, 'default')).toMatchObject({ action: 'ask' });
  });
});

describe('interactive permissions', () => {
  it('always allows ask_user', () => {
    for (const mode of MODES) expect(check('ask_user', { question: 'q?' }, mode)).toEqual({ action: 'allow' });
  });
});

describe('edit permissions', () => {
  it('follows the mode matrix inside the workspace', () => {
    expect(check('edit_file', { path: 'src/existing.ts' }, 'bypass')).toEqual({ action: 'allow' });
    expect(check('edit_file', { path: 'src/existing.ts' }, 'acceptEdits')).toEqual({ action: 'allow' });
    const plan = check('write_file', { path: 'src/existing.ts' }, 'plan');
    expect(plan.action).toBe('deny');
    expect(plan.action === 'deny' && plan.reason).toContain('Plan mode is on: file changes are not allowed');
    expect(check('edit_file', { path: 'src/existing.ts' }, 'default')).toEqual({
      action: 'ask',
      title: 'Edit file',
      description: 'src/existing.ts',
      alwaysAllowRule: 'edit',
      alwaysAllowLabel: 'Always allow file edits in this session',
    });
    expect(check('write_file', { path: 'src/new-file.ts' }, 'default')).toMatchObject({ action: 'ask', title: 'Create file' });
    expect(check('edit_file', { path: 'src/existing.ts' }, 'default', ['edit'])).toEqual({ action: 'allow' });
  });

  it('asks for edits outside the workspace even in acceptEdits (edit-outside rule)', () => {
    const target = path.join(outside, 'x.ts');
    for (const mode of ['default', 'acceptEdits'] as const) {
      expect(check('write_file', { path: target }, mode)).toMatchObject({
        action: 'ask',
        title: 'Create file outside the project',
        alwaysAllowRule: 'edit-outside',
      });
      expect(check('write_file', { path: target }, mode, ['edit'])).toMatchObject({ action: 'ask' });
      expect(check('write_file', { path: target }, mode, ['edit-outside'])).toEqual({ action: 'allow' });
    }
    expect(check('write_file', { path: target }, 'bypass')).toEqual({ action: 'allow' });
    expect(check('write_file', { path: target }, 'plan').action).toBe('deny');
    // prefix trick: C:\...\project-other is NOT inside C:\...\project
    expect(check('edit_file', { path: path.join(outside, 'y.ts') }, 'acceptEdits').action).toBe('ask');
  });
});

describe('execute permissions', () => {
  it('follows the mode matrix and prefix rules', () => {
    expect(check('run_command', { command: 'npm test' }, 'bypass')).toEqual({ action: 'allow' });
    const plan = check('run_command', { command: 'npm test' }, 'plan');
    expect(plan.action).toBe('deny');
    for (const mode of ['default', 'acceptEdits'] as const) {
      expect(check('run_command', { command: 'npm test' }, mode)).toEqual({
        action: 'ask',
        title: 'Run command',
        description: 'npm test',
        alwaysAllowRule: 'execute:npm test',
        alwaysAllowLabel: 'Always allow `npm test` commands in this session',
      });
    }
    expect(check('run_command', { command: 'npm test -- --watch=false' }, 'default', ['execute:npm test'])).toEqual({
      action: 'allow',
    });
    expect(check('run_command', { command: 'npm run build' }, 'default', ['execute:npm test'])).toMatchObject({
      action: 'ask',
      alwaysAllowRule: 'execute:npm run',
    });
    expect(check('start_process', { command: 'npm run dev' }, 'default')).toMatchObject({
      action: 'ask',
      title: 'Start background process',
    });
    expect(check('start_process', { command: 'npm run dev' }, 'plan').action).toBe('deny');
  });

  it('never auto-allows chained commands by prefix', () => {
    // (a chained command the command guard blocks, like `… && rm -rf /`, never prompts — see "permission targets")
    expect(check('run_command', { command: 'npm test && git push --force' }, 'default', ['execute:npm test'])).toEqual({
      action: 'ask',
      title: 'Run command',
      description: 'npm test && git push --force',
      alwaysAllowRule: 'execute:*',
      alwaysAllowLabel: 'Always allow all commands in this session',
    });
    expect(check('run_command', { command: 'npm test; Remove-Item x' }, 'default', ['execute:npm test']).action).toBe('ask');
    expect(check('run_command', { command: 'npm test && rm -rf /' }, 'default', ['execute:*'])).toEqual({ action: 'allow' });
  });
});

describe('network permissions', () => {
  it('allows local requests (GET only in plan mode)', () => {
    for (const mode of MODES) {
      expect(check('http_request', { url: 'http://localhost:3000/api' }, mode)).toEqual({ action: 'allow' });
      expect(check('http_request', { url: 'http://127.0.0.1:5173' }, mode)).toEqual({ action: 'allow' });
      expect(check('http_request', { url: 'http://[::1]:8080/' }, mode)).toEqual({ action: 'allow' });
      expect(check('http_request', { url: 'http://0.0.0.0:8000/' }, mode)).toEqual({ action: 'allow' });
    }
    expect(check('http_request', { url: 'http://localhost:3000/api', method: 'POST' }, 'default')).toEqual({ action: 'allow' });
    const planPost = check('http_request', { url: 'http://localhost:3000/api', method: 'POST' }, 'plan');
    expect(planPost.action).toBe('deny');
  });

  it('asks for external hosts with a per-host rule', () => {
    expect(check('http_request', { url: 'https://example.com/data' }, 'default')).toEqual({
      action: 'ask',
      title: 'HTTP request',
      description: 'GET https://example.com/data',
      alwaysAllowRule: 'network:example.com',
      alwaysAllowLabel: 'Always allow requests to example.com in this session',
    });
    expect(check('http_request', { url: 'https://example.com/data' }, 'default', ['network:example.com'])).toEqual({
      action: 'allow',
    });
    expect(check('http_request', { url: 'https://other.com/' }, 'acceptEdits', ['network:example.com'])).toMatchObject({
      action: 'ask',
      alwaysAllowRule: 'network:other.com',
    });
    expect(check('http_request', { url: 'https://example.com/' }, 'bypass')).toEqual({ action: 'allow' });
    expect(check('http_request', { url: 'https://example.com/' }, 'plan', ['network:example.com'])).toMatchObject({
      action: 'ask',
    });
    expect(check('http_request', { url: 'https://localhost.evil.com/' }, 'default').action).toBe('ask');
  });
});

describe('commandRulePrefix', () => {
  it('uses the first token, plus the second for package managers, interpreters and git', () => {
    expect(commandRulePrefix('npm test')).toBe('npm test');
    expect(commandRulePrefix('  npm run build --if-present ')).toBe('npm run');
    expect(commandRulePrefix('git status --short')).toBe('git status');
    expect(commandRulePrefix('python -m pytest -q')).toBe('python -m');
    expect(commandRulePrefix('cargo build --release')).toBe('cargo build');
    expect(commandRulePrefix('node')).toBe('node');
    expect(commandRulePrefix('node script.js --flag')).toBe('node script.js');
    expect(commandRulePrefix('ls -la')).toBe('ls');
    expect(commandRulePrefix('tsc --noEmit')).toBe('tsc');
    expect(commandRulePrefix('git "status"')).toBe('git status');
  });

  it('normalizes Windows executable names', () => {
    if (process.platform === 'win32') {
      expect(commandRulePrefix('npm.cmd install')).toBe('npm install');
      expect(commandRulePrefix('NPM Test')).toBe('npm Test');
      expect(commandRulePrefix('Get-ChildItem -Recurse')).toBe('get-childitem');
    } else {
      expect(commandRulePrefix('npm.cmd install')).toBe('npm install');
    }
    expect(commandRulePrefix('& "C:\\Program Files\\nodejs\\node.exe" script.js')).toBe('C:\\Program Files\\nodejs\\node.exe');
  });

  it('returns * for chained or composite commands', () => {
    for (const cmd of [
      'npm test && npm run build',
      'npm test || echo failed',
      'cd src; npm test',
      'cat package.json | grep version',
      'echo `whoami`',
      'echo $(whoami)',
      'echo hi > out.txt',
      'sort < input.txt',
      'npm test\nnpm run build',
      'dir & calc',
      '',
      '   ',
    ]) {
      expect(commandRulePrefix(cmd), cmd).toBe('*');
    }
  });

  it('ignores stream merging and discarding redirects', () => {
    expect(commandRulePrefix('npm test 2>&1')).toBe('npm test');
    expect(commandRulePrefix('git status 2>$null')).toBe('git status');
    expect(commandRulePrefix('git fetch 2>/dev/null')).toBe('git fetch');
    expect(commandRulePrefix('npm ci *>&1')).toBe('npm ci');
  });
});

// ───────────────────────────── per-call permission targets (SPEC-PHASE2 §P3) ─────────────────────────────

const SID = 's_permtarget';
const ALLOWED = { action: 'allow' } as const;
const BLOCKED_COMMAND = process.platform === 'win32' ? 'Stop-Process -Name node -Force' : 'pkill node';

function checkTool(t: ToolDefinition, args: Record<string, unknown>, mode: PermissionMode, allowRules: string[] = []): PermissionVerdict {
  return checkPermission({ sessionId: SID, tool: t, args, mode, workspace: ws, allowRules });
}

describe('permission targets', () => {
  it('passes the session id and workspace to permissionTarget', () => {
    const seen: unknown[] = [];
    const probe: ToolDefinition = {
      ...tool('read_file'),
      name: 'probe',
      permissionTarget: (_args, ctx) => {
        seen.push(ctx);
        return { cls: 'read' };
      },
    };
    expect(checkTool(probe, {}, 'default')).toEqual(ALLOWED);
    expect(seen).toEqual([{ sessionId: SID, workspace: ws }]);
  });

  it('fails safe when permissionTarget throws', () => {
    const broken: ToolDefinition = {
      ...tool('read_file'),
      name: 'broken',
      permissionTarget: () => {
        throw new Error('boom');
      },
    };
    expect(checkTool(broken, {}, 'default')).toMatchObject({ action: 'ask', alwaysAllowRule: 'tool:broken' });
    expect(checkTool(broken, {}, 'plan')).toEqual({ action: 'deny', reason: PLAN_MODE_UNCHECKED_REASON });
    expect(checkTool(broken, {}, 'bypass')).toEqual(ALLOWED);
  });

  it('never prompts for commands the command guard blocks (execute refuses them in every mode)', () => {
    for (const mode of MODES) {
      expect(check('run_command', { command: BLOCKED_COMMAND }, mode)).toEqual(ALLOWED);
      expect(check('start_process', { command: BLOCKED_COMMAND }, mode)).toEqual(ALLOWED);
      expect(check('terminal', { action: 'open', command: BLOCKED_COMMAND }, mode)).toEqual(ALLOWED);
    }
  });
});

describe('terminal permissions', () => {
  it('asks once per session for interactive terminal input (execute:terminal)', () => {
    const expected = {
      action: 'ask',
      title: 'Use terminal',
      description: 'Open an interactive terminal',
      alwaysAllowRule: 'execute:terminal',
      alwaysAllowLabel: 'Always allow terminal input in this session',
    };
    expect(checkTool(tool('terminal'), { action: 'open' }, 'default')).toEqual(expected);
    expect(checkTool(tool('terminal'), { action: 'open' }, 'acceptEdits')).toEqual(expected);
    expect(checkTool(tool('terminal'), { action: 'open' }, 'default', ['execute:terminal'])).toEqual(ALLOWED);
    expect(checkTool(tool('terminal'), { action: 'open' }, 'default', ['execute:*'])).toEqual(ALLOWED);
    expect(checkTool(tool('terminal'), { action: 'open' }, 'bypass')).toEqual(ALLOWED);
    expect(checkTool(tool('terminal'), { action: 'open' }, 'plan')).toEqual({ action: 'deny', reason: PLAN_MODE_EXECUTE_REASON });

    const send = checkTool(tool('terminal'), { action: 'send', terminal_id: 't1', input: 'npm run dev\n' }, 'default');
    expect(send).toMatchObject({ action: 'ask', title: 'Use terminal', alwaysAllowRule: 'execute:terminal' });
    expect(checkTool(tool('terminal'), { action: 'send', terminal_id: 't1', input: 'y' }, 'plan').action).toBe('deny');
  });

  it('uses command prefix rules for a terminal opened with a command', () => {
    expect(checkTool(tool('terminal'), { action: 'open', command: 'npm test' }, 'default')).toEqual({
      action: 'ask',
      title: 'Run in terminal',
      description: 'npm test',
      alwaysAllowRule: 'execute:npm test',
      alwaysAllowLabel: 'Always allow `npm test` commands in this session',
    });
    expect(checkTool(tool('terminal'), { action: 'open', command: 'npm test' }, 'default', ['execute:npm test'])).toEqual(ALLOWED);
  });

  it('lets plan mode read and list terminals but not close them', () => {
    for (const mode of MODES) {
      expect(checkTool(tool('terminal'), { action: 'read', terminal_id: 't1' }, mode)).toEqual(ALLOWED);
      expect(checkTool(tool('terminal'), { action: 'list' }, mode)).toEqual(ALLOWED);
    }
    for (const action of ['close', 'kill', 'EXIT']) {
      expect(checkTool(tool('terminal'), { action, terminal_id: 't1' }, 'plan')).toEqual({
        action: 'deny',
        reason: PLAN_MODE_TERMINAL_CLOSE_REASON,
      });
    }
    expect(checkTool(tool('terminal'), { action: 'close', terminal_id: 't1' }, 'default')).toEqual(ALLOWED);
    expect(checkTool(tool('terminal'), { action: 'close', terminal_id: 't1' }, 'bypass')).toEqual(ALLOWED);
  });
});

describe('browser permissions', () => {
  const pages = new Map<string, string>();
  const browser = createBrowserTool({
    getState: (sessionId: string) => ({ sessionId, open: pages.has(sessionId), url: pages.get(sessionId) ?? null }),
  } as unknown as BrowserToolManager);

  it('asks before opening pages on external hosts, with a per-host rule', () => {
    const expected = {
      action: 'ask',
      title: 'Open web page',
      description: 'Open https://example.com/docs in the browser',
      alwaysAllowRule: 'network:example.com',
      alwaysAllowLabel: 'Always allow opening pages on example.com in this session',
    };
    expect(checkTool(browser, { action: 'open', url: 'https://example.com/docs' }, 'default')).toEqual(expected);
    expect(checkTool(browser, { action: 'open', url: 'https://example.com/docs' }, 'plan')).toEqual(expected);
    expect(checkTool(browser, { action: 'open', url: 'https://example.com/other' }, 'default', ['network:example.com'])).toEqual(ALLOWED);
    expect(checkTool(browser, { action: 'open', url: 'https://example.com/docs' }, 'bypass')).toEqual(ALLOWED);
    for (const mode of MODES) {
      expect(checkTool(browser, { action: 'open', url: 'http://localhost:5173/' }, mode)).toEqual(ALLOWED);
      expect(checkTool(browser, { action: 'snapshot' }, mode)).toEqual(ALLOWED);
      expect(checkTool(browser, { action: 'screenshot' }, mode)).toEqual(ALLOWED);
    }
  });

  it('refuses click, type and press in plan mode only', () => {
    for (const action of ['click', 'type', 'press']) {
      expect(checkTool(browser, { action, ref: 'e5', text: 'x', key: 'Enter' }, 'plan')).toEqual({
        action: 'deny',
        reason: PLAN_MODE_BROWSER_REASON,
      });
      for (const mode of ['default', 'acceptEdits', 'bypass'] as const) {
        expect(checkTool(browser, { action, ref: 'e5', text: 'x', key: 'Enter' }, mode)).toEqual(ALLOWED);
      }
    }
  });

  it('asks before running JavaScript on external pages (browser-eval rule, not execute:*)', () => {
    pages.set(SID, 'https://example.com/app');
    const verdict = checkTool(browser, { action: 'eval', script: 'document.title' }, 'default');
    expect(verdict).toMatchObject({ action: 'ask', title: 'Run JavaScript in the page', alwaysAllowRule: 'browser-eval' });
    expect(checkTool(browser, { action: 'eval', script: 'document.title' }, 'default', ['execute:*']).action).toBe('ask');
    expect(checkTool(browser, { action: 'eval', script: 'document.title' }, 'default', ['browser-eval'])).toEqual(ALLOWED);
    expect(checkTool(browser, { action: 'eval', script: 'document.title' }, 'bypass')).toEqual(ALLOWED);
    expect(checkTool(browser, { action: 'eval', script: 'document.title' }, 'plan')).toEqual({ action: 'deny', reason: PLAN_MODE_BROWSER_REASON });

    pages.set(SID, 'http://localhost:3000/');
    expect(checkTool(browser, { action: 'eval', script: 'document.title' }, 'default')).toEqual(ALLOWED);
    expect(checkTool(browser, { action: 'eval', script: 'document.title' }, 'plan')).toEqual({ action: 'deny', reason: PLAN_MODE_BROWSER_REASON });
    pages.delete(SID);
  });
});

describe('vision tool permissions', () => {
  it('asks for screen captures in every mode but bypass, honouring the screen rule (plan mode too)', () => {
    const expected = {
      action: 'ask',
      title: 'Capture your screen',
      description: 'Screenshot of the screen',
      alwaysAllowRule: 'screen',
      alwaysAllowLabel: 'Always allow screen captures in this session',
    };
    for (const mode of ['default', 'acceptEdits', 'plan'] as const) {
      expect(check('take_screenshot', { target: 'screen' }, mode)).toEqual(expected);
      expect(check('take_screenshot', { target: 'screen' }, mode, ['screen'])).toEqual(ALLOWED);
      expect(check('take_screenshot', { target: 'screen' }, mode, ['execute:*', 'edit'])).toEqual(expected);
    }
    expect(check('take_screenshot', { target: 'screen' }, 'bypass')).toEqual(ALLOWED);
    for (const mode of MODES) expect(check('take_screenshot', { target: 'browser' }, mode)).toEqual(ALLOWED);
  });

  it('treats view_image as a read of its path', () => {
    for (const mode of MODES) expect(check('view_image', { path: 'src/existing.ts' }, mode)).toEqual(ALLOWED);
    const target = path.join(outside, 'shot.png');
    expect(check('view_image', { path: target }, 'default')).toMatchObject({ action: 'ask', alwaysAllowRule: 'read-outside', description: target });
    expect(check('view_image', { path: target }, 'plan')).toMatchObject({ action: 'ask', alwaysAllowRule: 'read-outside' });
    expect(check('view_image', { path: target }, 'default', ['read-outside'])).toEqual(ALLOWED);
    expect(check('view_image', { path: target }, 'bypass')).toEqual(ALLOWED);
  });
});

describe('tool registry gating by settings', () => {
  const GATED = ['terminal', 'browser', 'view_image', 'take_screenshot'];
  const names = (tools: ToolDefinition[]) => tools.map((t) => t.name);

  it('offers the terminal, browser and vision tools only when enabled in Settings', () => {
    const on = defaultSettings();
    expect(names(getToolsForMode('default', on))).toEqual(expect.arrayContaining(GATED));
    expect(names(getToolsForMode('default'))).toEqual(expect.arrayContaining(GATED));

    const off = { ...on, enableTerminalTools: false, enableBrowserTools: false, enableVisionTools: false };
    const offNames = names(getToolsForMode('default', off));
    for (const name of GATED) expect(offNames).not.toContain(name);
    expect(offNames).toEqual(expect.arrayContaining(['read_file', 'run_command', 'http_request', 'ask_user']));

    const noBrowser = names(getToolsForMode('acceptEdits', { ...on, enableBrowserTools: false }));
    expect(noBrowser).not.toContain('browser');
    expect(noBrowser).toEqual(expect.arrayContaining(['terminal', 'view_image', 'take_screenshot']));

    const noVision = names(getToolsForMode('bypass', { ...on, enableVisionTools: false }));
    expect(noVision).not.toContain('view_image');
    expect(noVision).not.toContain('take_screenshot');
    expect(noVision).toEqual(expect.arrayContaining(['terminal', 'browser']));
  });

  it('keeps the gated tools in plan mode (their risky actions are refused per call)', () => {
    const plan = names(getToolsForMode('plan', defaultSettings()));
    expect(plan).toEqual(expect.arrayContaining(GATED));
    expect(plan).not.toContain('run_command');
    expect(names(getToolsForMode('plan', { ...defaultSettings(), enableTerminalTools: false }))).not.toContain('terminal');
  });

  it('still resolves disabled tools by name (the loop reports them as unavailable)', () => {
    expect(getTool('browser')?.name).toBe('browser');
    expect(getTool('Take-Screenshot')?.name).toBe('take_screenshot');
  });
});
