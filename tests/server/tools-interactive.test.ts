import { describe, expect, it } from 'vitest';
import type { GlobalSettings, TodoItem } from '../../src/shared/protocol';
import type { ToolContext } from '../../src/server/tools/types';
import { getAllTools, getTool, getToolsForMode, toOllamaTools } from '../../src/server/tools/index';
import { askUserTool, todoWriteTool } from '../../src/server/tools/interactive';

const SETTINGS: GlobalSettings = {
  ollamaUrl: 'http://127.0.0.1:11434',
  defaultChatModel: null,
  defaultCodeModel: null,
  defaultEffort: 'medium',
  defaultContextWindow: 32768,
  defaultPermissionMode: 'default',
  keepAlive: '30m',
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

type TestCtx = ToolContext & { todos: TodoItem[] | null; questions: { question: string; options: string[] }[] };

function makeCtx(answer: string | Error = 'Use SQLite'): TestCtx {
  const ctx: TestCtx = {
    sessionId: 'sess-int',
    workspace: process.cwd(),
    signal: new AbortController().signal,
    settings: SETTINGS,
    todos: null,
    questions: [],
    onOutput() {},
    async askUser(question: string, options: string[]) {
      ctx.questions.push({ question, options });
      if (answer instanceof Error) throw answer;
      return answer;
    },
    setTodos(todos: TodoItem[]) {
      ctx.todos = todos;
    },
    maxOutputChars: 20000,
  };
  return ctx;
}

describe('todo_write', () => {
  it('replaces the list and renders a checklist with a reminder', async () => {
    const ctx = makeCtx();
    const r = await todoWriteTool.execute(
      {
        todos: [
          { content: 'Add route', status: 'completed' },
          { content: 'Write tests', status: 'in_progress' },
          { content: 'Run tests', status: 'pending' },
        ],
      },
      ctx,
    );
    expect(r.isError).toBeFalsy();
    expect(ctx.todos).toEqual([
      { id: 't1', content: 'Add route', status: 'completed' },
      { id: 't2', content: 'Write tests', status: 'in_progress' },
      { id: 't3', content: 'Run tests', status: 'pending' },
    ]);
    expect(r.content).toContain('Todo list updated (1/3 completed):\n[x] Add route\n[~] Write tests\n[ ] Run tests');
    expect(r.content).toContain('Keep exactly one task in_progress');
    expect(r.display).toEqual({ kind: 'todos', todos: ctx.todos });
  });

  it('tolerates status aliases and JSON strings, and reminds about in_progress', async () => {
    const ctx = makeCtx();
    const r = await todoWriteTool.execute(
      { todos: JSON.stringify([{ content: 'A', status: 'done' }, { content: 'B', status: 'In Progress' }, { content: 'C', status: 'in-progress' }]) },
      ctx,
    );
    expect(ctx.todos?.map((t) => t.status)).toEqual(['completed', 'in_progress', 'in_progress']);
    expect(r.content).toContain('2 tasks are in_progress');
    const none = await todoWriteTool.execute({ todos: [{ content: 'X', status: 'pending' }] }, ctx);
    expect(none.content).toContain('mark the task you are working on now as in_progress');
  });

  it('rejects invalid input without touching the list', async () => {
    const ctx = makeCtx();
    const r = await todoWriteTool.execute({ todos: [{ content: '', status: 'pending' }, { content: 'Y', status: 'blocked' }] }, ctx);
    expect(r.isError).toBe(true);
    expect(r.content).toContain('item 1 has no content');
    expect(r.content).toContain('invalid status "blocked"');
    expect(ctx.todos).toBeNull();
    expect((await todoWriteTool.execute({ todos: 'nope' }, ctx)).isError).toBe(true);
  });
});

describe('ask_user', () => {
  it('asks via the context and returns the answer', async () => {
    const ctx = makeCtx('Use SQLite');
    const r = await askUserTool.execute({ question: 'Which database?', options: ['Use PostgreSQL', 'Use SQLite', ''] }, ctx);
    expect(ctx.questions).toEqual([{ question: 'Which database?', options: ['Use PostgreSQL', 'Use SQLite'] }]);
    expect(r.content).toBe('User answered: Use SQLite');
    expect(r.display).toEqual({ kind: 'question', question: 'Which database?', answer: 'Use SQLite' });
  });

  it('propagates aborts and validates the question', async () => {
    const ctx = makeCtx(new DOMException('Aborted', 'AbortError'));
    await expect(askUserTool.execute({ question: 'Continue?' }, ctx)).rejects.toMatchObject({ name: 'AbortError' });
    expect((await askUserTool.execute({ question: ' ' }, makeCtx())).isError).toBe(true);
  });
});

describe('tool registry', () => {
  it('exposes every tool with valid schemas', () => {
    const names = getAllTools().map((t) => t.name);
    expect(names).toEqual([
      'read_file',
      'edit_file',
      'write_file',
      'list_directory',
      'glob',
      'grep',
      'run_command',
      'start_process',
      'read_process_output',
      'stop_process',
      'list_processes',
      'terminal',
      'http_request',
      'browser',
      'view_image',
      'take_screenshot',
      'todo_write',
      'ask_user',
      'use_skill',
      'search_knowledge',
      'remember',
      'search_library',
    ]);
    for (const t of getAllTools()) {
      expect(t.description.length).toBeGreaterThan(20);
      expect(t.parameters.type).toBe('object');
      for (const req of t.parameters.required ?? []) expect(Object.keys(t.parameters.properties)).toContain(req);
      expect(typeof t.describe({})).toBe('string');
    }
  });

  it('restricts plan mode to read-only and interactive tools', () => {
    const plan = getToolsForMode('plan').map((t) => t.name);
    expect(plan).not.toContain('write_file');
    expect(plan).not.toContain('edit_file');
    expect(plan).not.toContain('run_command');
    expect(plan).not.toContain('start_process');
    expect(plan).toEqual(
      expect.arrayContaining(['read_file', 'grep', 'glob', 'list_directory', 'http_request', 'todo_write', 'ask_user', 'stop_process']),
    );
    expect(getToolsForMode('default')).toHaveLength(getAllTools().length);
    expect(getToolsForMode('bypass')).toHaveLength(getAllTools().length);
  });

  it('looks tools up tolerantly and converts them to Ollama specs', () => {
    expect(getTool('read_file')?.name).toBe('read_file');
    expect(getTool('Read_File')?.name).toBe('read_file');
    expect(getTool('read-file')?.name).toBe('read_file');
    expect(getTool('nope')).toBeUndefined();
    const specs = toOllamaTools(getToolsForMode('plan'));
    expect(specs[0]).toEqual({
      type: 'function',
      function: { name: 'read_file', description: getTool('read_file')!.description, parameters: getTool('read_file')!.parameters },
    });
  });
});
