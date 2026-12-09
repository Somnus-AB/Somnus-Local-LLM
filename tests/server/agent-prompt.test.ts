import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type { GlobalSettings, Session } from '../../src/shared/protocol';
import type { ModelInfo } from '../../src/shared/protocol';
import type { ToolDefinition } from '../../src/server/tools/types';
import {
  buildChatSystemPrompt,
  buildCodeSystemPrompt,
  learningsBlock,
  MAX_LEARNINGS_BYTES,
} from '../../src/server/agent/systemPrompt';

let ws: string;
let dataDir: string;

const settings: GlobalSettings = {
  ollamaUrl: 'http://127.0.0.1:11434',
  defaultChatModel: null,
  defaultCodeModel: null,
  defaultEffort: 'medium',
  defaultContextWindow: 8192,
  defaultPermissionMode: 'default',
  keepAlive: '5m',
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

const tools: ToolDefinition[] = [
  {
    name: 'read_file',
    description: 'Read a file with line numbers.',
    parameters: { type: 'object', properties: { path: { type: 'string' } }, required: ['path'] },
    permission: 'read',
    allowedInPlanMode: true,
    describe: () => 'read',
    execute: async () => ({ content: '' }),
  },
  {
    name: 'todo_write',
    description: 'Replace the todo list.',
    parameters: { type: 'object', properties: { todos: { type: 'array' } }, required: ['todos'] },
    permission: 'read',
    allowedInPlanMode: true,
    describe: () => 'todos',
    execute: async () => ({ content: '' }),
  },
];

function session(extra: Partial<Session['settings']> = {}, s: Partial<Session> = {}): Session {
  return {
    id: 's',
    mode: 'code',
    title: 't',
    createdAt: 0,
    updatedAt: 0,
    workspace: ws,
    settings: { model: 'qwen3.6:latest', effort: 'medium', contextWindow: 32768, temperature: null, permissionMode: 'default', ...extra },
    messages: [],
    todos: [],
    allowRules: [],
    lastUsage: null,
    ...s,
  };
}

beforeAll(() => {
  ws = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-prompt-'));
  dataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-data-'));
  fs.mkdirSync(path.join(ws, '.git'));
  fs.mkdirSync(path.join(ws, 'src'));
  fs.writeFileSync(path.join(ws, 'package.json'), '{}');
  fs.writeFileSync(path.join(ws, 'AGENTS.md'), 'Run tests with `npm test`.');
  fs.writeFileSync(path.join(dataDir, 'LOCALCLAUDE.md'), 'Always answer in English.');
});

afterAll(() => {
  fs.rmSync(ws, { recursive: true, force: true });
  fs.rmSync(dataDir, { recursive: true, force: true });
});

const now = new Date(2026, 8, 13, 12, 0, 0);

describe('buildCodeSystemPrompt', () => {
  it('contains identity, environment, workflow and project instructions', () => {
    const prompt = buildCodeSystemPrompt({
      model: null,
      session: session(),
      settings: { ...settings, codeSystemPrompt: 'Prefer small commits.' },
      tools,
      protocol: 'native',
      summary: 'We fixed the parser.',
      dataDir,
      now,
      platform: 'win32',
    });
    expect(prompt).toContain(
      'You are Somnus, the autonomous developer agent of Somnus AI DevTool, running locally via Ollama (model: qwen3.6:latest).',
    );
    expect(prompt).not.toContain('LocalClaude');
    expect(prompt).toContain(`Workspace (project root): ${ws}`);
    expect(prompt).toMatch(/Operating system: Windows/);
    expect(prompt).toContain('Windows PowerShell 5.1');
    expect(prompt).toContain('`&&` and `||` are NOT supported');
    expect(prompt).toContain('$env:NAME');
    expect(prompt).toContain("Today's date: 2026-09-13");
    expect(prompt).toContain('Git repository: yes');
    expect(prompt).toContain('Top-level entries: .git/, src/, AGENTS.md, package.json');
    expect(prompt).toContain('todo_write');
    expect(prompt).toContain('start_process');
    expect(prompt).toContain('Verify every change');
    expect(prompt).toContain('# Project instructions');
    expect(prompt).toContain('Run tests with `npm test`.');
    expect(prompt).toContain('Always answer in English.');
    expect(prompt).toContain('# User instructions\nPrefer small commits.');
    expect(prompt).toContain('We fixed the parser.');
    expect(prompt).not.toContain('<tool_call>');
  });

  it('stays focused (roughly 900–1500 words without extras)', () => {
    const prompt = buildCodeSystemPrompt({ model: null, session: session(), settings, tools, protocol: 'native', summary: null, dataDir: null, now, platform: 'win32' });
    const words = prompt.split(/\s+/).filter(Boolean).length;
    expect(words).toBeGreaterThan(700);
    expect(words).toBeLessThan(1600);
  });

  it('describes tools and the calling format for the text protocol', () => {
    const prompt = buildCodeSystemPrompt({ model: null, session: session(), settings, tools, protocol: 'text', summary: null, dataDir: null, now, platform: 'linux' });
    expect(prompt).toContain('<tool_call>\n{"name":"read_file","arguments":{"path":"src/index.ts"}}\n</tool_call>');
    expect(prompt).toContain('After a tool call, stop and wait for the <tool_result>.');
    expect(prompt).toContain('## read_file\nRead a file with line numbers.');
    expect(prompt).toContain('"required":["path"]');
    expect(prompt).toContain('Operating system: Linux');
    expect(prompt).toContain('Shell used by run_command and start_process: bash');
  });

  it('adds mode blocks and effort hints', () => {
    const plan = buildCodeSystemPrompt({ model: null, session: session({ permissionMode: 'plan', effort: 'high' }), settings, tools, protocol: 'native', summary: null, dataDir: null, now });
    expect(plan).toContain('PLAN MODE');
    expect(plan).toContain('numbered implementation plan');
    expect(plan).toContain('Think carefully and check your work thoroughly.');
    const bypass = buildCodeSystemPrompt({ model: null, session: session({ permissionMode: 'bypass', effort: 'low' }), settings, tools, protocol: 'native', summary: null, dataDir: null, now });
    expect(bypass).toContain('approved automatically');
    expect(bypass).toContain('Be quick and direct.');
    const accept = buildCodeSystemPrompt({ model: null, session: session({ permissionMode: 'acceptEdits' }), settings, tools, protocol: 'native', summary: null, dataDir: null, now });
    expect(accept).toContain('File edits inside the workspace are applied automatically');
  });

  it('uses cmd syntax notes when configured', () => {
    const prompt = buildCodeSystemPrompt({ model: null, session: session(), settings: { ...settings, shell: 'cmd' }, tools, protocol: 'native', summary: null, dataDir: null, now, platform: 'win32' });
    expect(prompt).toContain('cmd.exe');
    expect(prompt).toContain('findstr');
  });
});

describe('buildChatSystemPrompt', () => {
  it('contains identity, date, instructions, effort hint and summary', () => {
    const prompt = buildChatSystemPrompt({
      modelName: 'gemma4:latest',
      model: null,
      settings: { ...settings, chatSystemPrompt: 'Talk like a pirate.' },
      effort: 'off',
      summary: 'Earlier we discussed boats.',
      now,
    });
    expect(prompt).toContain(
      "You are Somnus, a helpful assistant in Somnus AI DevTool, running locally on the user's computer via Ollama (model: gemma4:latest)",
    );
    expect(prompt).toContain("Today's date is 2026-09-13");
    expect(prompt).toContain('Markdown');
    expect(prompt).toContain("don't know");
    expect(prompt).toContain('Be quick and direct.');
    expect(prompt).toContain('Talk like a pirate.');
    expect(prompt).toContain('Earlier we discussed boats.');
  });

  it('explains vision-model descriptions only for non-vision models with routing on', () => {
    const base = { modelName: 'm', settings, effort: 'medium' as const, summary: null, now };
    const line = 'given to you as a detailed description written by a vision model';
    expect(buildChatSystemPrompt({ ...base, model: model({ vision: false }) })).toContain(line);
    expect(buildChatSystemPrompt({ ...base, model: model({ vision: true }) })).not.toContain(line);
    expect(buildChatSystemPrompt({ ...base, model: model({ vision: false }), settings: { ...settings, autoVisionRouting: false } })).not.toContain(line);
  });
});

function model(caps: Partial<ModelInfo['capabilities']>): ModelInfo {
  return {
    name: 'm:latest',
    family: 'm',
    parameterSize: '8B',
    quantization: 'Q4_K_M',
    sizeBytes: 1,
    contextLength: 32768,
    capabilities: { completion: true, tools: true, thinking: false, vision: false, ...caps },
    isCloud: false,
    modifiedAt: '',
    supportedEfforts: [],
  };
}

const namedTool = (name: string): ToolDefinition => ({
  name,
  description: `${name} tool`,
  parameters: { type: 'object', properties: {} },
  permission: 'read',
  allowedInPlanMode: true,
  describe: () => name,
  execute: async () => ({ content: '' }),
});

describe('buildCodeSystemPrompt — Phase 2/3 sections', () => {
  const code = (o: { tools?: ToolDefinition[]; model?: ModelInfo | null; ws?: string; dataDir?: string | null; shell?: GlobalSettings['shell']; platform?: NodeJS.Platform; mode?: Session['settings']['permissionMode'] }) =>
    buildCodeSystemPrompt({
      model: o.model ?? null,
      session: session({ permissionMode: o.mode ?? 'default' }, { workspace: o.ws ?? ws }),
      settings: { ...settings, shell: o.shell ?? 'powershell' },
      tools: o.tools ?? tools,
      protocol: 'native',
      summary: null,
      dataDir: o.dataDir ?? null,
      now,
      platform: o.platform ?? 'win32',
    });

  it('reads SOMNUS.md first, then the other instruction files, plus global SOMNUS.md / LOCALCLAUDE.md (identical content once)', () => {
    const w = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-prompt-somnus-'));
    const d = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-data-somnus-'));
    try {
      fs.writeFileSync(path.join(w, 'SOMNUS.md'), 'Use pnpm, never npm.');
      fs.writeFileSync(path.join(w, 'CLAUDE.md'), 'Keep functions small.');
      fs.writeFileSync(path.join(w, 'AGENTS.md'), 'Use pnpm, never npm.');
      fs.writeFileSync(path.join(d, 'SOMNUS.md'), 'Write commit messages in English.');
      fs.writeFileSync(path.join(d, 'LOCALCLAUDE.md'), 'Prefer TypeScript.');
      const prompt = code({ ws: w, dataDir: d });
      expect(prompt).toContain('## SOMNUS.md\nUse pnpm, never npm.');
      expect(prompt).toContain('## CLAUDE.md\nKeep functions small.');
      expect(prompt).not.toContain('## AGENTS.md');
      expect(prompt.indexOf('## SOMNUS.md')).toBeLessThan(prompt.indexOf('## CLAUDE.md'));
      expect(prompt).toContain(`## Global instructions (${path.join(d, 'SOMNUS.md')})\nWrite commit messages in English.`);
      expect(prompt).toContain(`## Global instructions (${path.join(d, 'LOCALCLAUDE.md')})\nPrefer TypeScript.`);
      expect(prompt.split('Use pnpm, never npm.')).toHaveLength(2);
    } finally {
      fs.rmSync(w, { recursive: true, force: true });
      fs.rmSync(d, { recursive: true, force: true });
    }
  });

  it('always contains the never-kill-by-name rule with a shell-specific way to free a port', () => {
    const ps = code({});
    expect(ps).toContain('**Never kill processes by name** (e.g. all node.exe) — that would kill Somnus AI DevTool itself');
    expect(ps).toContain('Stop what you started with stop_process; to free a port, stop only the PID listening on it');
    expect(ps).toContain('Get-NetTCPConnection -LocalPort 3000 -State Listen | Select-Object -ExpandProperty OwningProcess');
    expect(code({ shell: 'cmd' })).toContain('taskkill /PID <pid> /F');
    expect(code({ platform: 'linux' })).toContain('lsof -ti tcp:3000');
    expect(code({ mode: 'bypass' })).toContain('Never kill processes by name');
  });

  it('"# Seeing your work" lists only the enabled tool groups', () => {
    const all = code({ tools: [...tools, ...['start_process', 'terminal', 'browser', 'view_image', 'take_screenshot'].map(namedTool)] });
    expect(all).toContain('# Seeing your work');
    expect(all).toContain('You can SEE: screenshots and images are shown to you');
    expect(all).toContain('start the dev server with start_process');
    expect(all).toContain('take_screenshot (target "browser")');
    expect(all).toContain('Never declare a UI task done without looking at it.');
    expect(all).toContain('terminal: action "open"');
    expect(all).toContain('view_image');
    expect(all).toContain('take_screenshot (target "screen"); the user is asked first');
    expect(all).toContain('may arrive as a description written by a vision model');

    const terminalOnly = code({ tools: [...tools, namedTool('terminal')] });
    expect(terminalOnly).toContain('terminal: action "open"');
    expect(terminalOnly).not.toContain('You can SEE');
    expect(terminalOnly).not.toContain('browser action "open"');
    expect(terminalOnly).not.toContain('take_screenshot');

    const browserNoScreenshot = code({ tools: [...tools, namedTool('browser')] });
    expect(browserNoScreenshot).toContain('browser action "screenshot"');
    expect(browserNoScreenshot).not.toContain('start_process (wait_for');

    expect(code({ tools, model: model({ vision: true }) })).not.toContain('# Seeing your work');
    const trustOnly = code({ tools, model: model({ vision: false }) });
    expect(trustOnly).toContain('# Seeing your work');
    expect(trustOnly).toContain('may arrive as a description written by a vision model');
  });

  it('includes project and global lessons learned in every code prompt (≤ 6 KB, newest kept)', () => {
    const w = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-prompt-lessons-'));
    const d = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-data-lessons-'));
    try {
      fs.mkdirSync(path.join(w, '.localclaude'));
      fs.mkdirSync(path.join(d, 'learnings'));
      fs.writeFileSync(
        path.join(w, '.localclaude', 'LEARNINGS.md'),
        '# Lessons learned\n\n<!-- Maintained by Reinforce runs. -->\n\n- Run `npm test` after every change.\n- The dev server prints "ready in" when it is up.\n',
      );
      fs.writeFileSync(path.join(d, 'learnings', 'GLOBAL.md'), '# Lessons learned (general)\n\n- Stop the processes you started.\n');
      for (const mode of ['default', 'plan', 'bypass'] as const) {
        const prompt = code({ ws: w, dataDir: d, mode });
        expect(prompt).toContain('# Lessons learned (from previous runs)');
        expect(prompt).toContain('## This project\n- Run `npm test` after every change.\n- The dev server prints "ready in" when it is up.');
        expect(prompt).toContain('## General\n- Stop the processes you started.');
        expect(prompt).not.toContain('<!--');
        expect(prompt).not.toContain('# Lessons learned\n');
      }
      expect(code({ ws: w, dataDir: null })).not.toContain('## General');
      expect(code({ ws, dataDir: null })).not.toContain('# Lessons learned');

      const many = Array.from({ length: 200 }, (_, i) => `- Lesson number ${i}: ${'detail '.repeat(12).trim()}`).join('\n');
      fs.writeFileSync(path.join(w, '.localclaude', 'LEARNINGS.md'), `# Lessons learned\n\n${many}\n`);
      fs.writeFileSync(path.join(d, 'learnings', 'GLOBAL.md'), `# Lessons learned (general)\n\n${many.replace(/Lesson/g, 'General lesson')}\n`);
      const block = learningsBlock(w, d)!;
      expect(Buffer.byteLength(block, 'utf8')).toBeLessThanOrEqual(MAX_LEARNINGS_BYTES);
      expect(block).toContain('(older lessons omitted)');
      expect(block).toContain('- Lesson number 199:');
      expect(block).toContain('- General lesson number 199:');
      expect(block).not.toContain('- Lesson number 0:');
    } finally {
      fs.rmSync(w, { recursive: true, force: true });
      fs.rmSync(d, { recursive: true, force: true });
    }
  });
});
