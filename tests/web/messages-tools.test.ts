import { describe, expect, it } from 'vitest';
import type { ToolCall, ToolDisplay, ToolResultMessage } from '../../src/shared/protocol';
import { displayPath, summarizeTool } from '../../src/web/components/messages/toolSummary';

const call = (name: string, args: Record<string, unknown> = {}): ToolCall => ({ id: 'c1', name, arguments: args });

const result = (
  name: string,
  display: ToolDisplay | null,
  status: ToolResultMessage['status'] = 'ok',
  content = '',
): ToolResultMessage => ({
  id: 't1',
  createdAt: 0,
  role: 'tool',
  toolCallId: 'c1',
  toolName: name,
  content,
  status,
  display,
  durationMs: 42,
});

const WS = 'C:\\Users\\me\\proj';

describe('displayPath', () => {
  it('makes workspace paths relative with forward slashes', () => {
    expect(displayPath(WS, 'c:/users/ME/proj/src/a.ts')).toBe('src/a.ts');
    expect(displayPath(WS, 'C:\\Users\\me\\proj')).toBe('.');
    expect(displayPath(WS, 'D:\\other\\file.ts')).toBe('D:/other/file.ts');
    expect(displayPath('/home/u/p', '/home/u/p/src/a.ts')).toBe('src/a.ts');
    expect(displayPath('/home/u/p', '/Home/u/p/x')).toBe('/Home/u/p/x');
    expect(displayPath(null, './src\\a.ts')).toBe('src/a.ts');
  });
});

describe('summarizeTool', () => {
  it('read_file', () => {
    const c = call('read_file', { path: 'src/app.ts' });
    const full = summarizeTool(c, result('read_file', { kind: 'read', path: 'src/app.ts', startLine: 1, endLine: 120, totalLines: 120 }), 'done', WS);
    expect(full).toMatchObject({ icon: 'read', verb: 'Read', target: 'src/app.ts', meta: '120 lines', badge: null, durationMs: 42 });
    const partial = summarizeTool(c, result('read_file', { kind: 'read', path: 'src/app.ts', startLine: 1, endLine: 50, totalLines: 300 }), 'done', WS);
    expect(partial.meta).toBe('lines 1–50 of 300');
    const running = summarizeTool(call('read_file', { path: 'C:\\Users\\me\\proj\\src\\x.ts' }), null, 'running', WS);
    expect(running).toMatchObject({ verb: 'Reading', target: 'src/x.ts', badge: null });
  });

  it('edit_file / write_file', () => {
    const diff = { kind: 'diff' as const, path: 'src/app.ts', diff: '', added: 3, removed: 1, created: false };
    expect(summarizeTool(call('edit_file'), result('edit_file', diff), 'done', WS)).toMatchObject({
      verb: 'Edited',
      target: 'src/app.ts',
      diffStat: { added: 3, removed: 1 },
    });
    expect(summarizeTool(call('write_file'), result('write_file', { ...diff, path: 'hello.js', added: 5, removed: 0, created: true }), 'done', WS)).toMatchObject({
      verb: 'Created',
      icon: 'create',
      target: 'hello.js',
      meta: '5 lines',
      diffStat: null,
    });
    expect(summarizeTool(call('write_file'), result('write_file', diff), 'done', WS)).toMatchObject({
      verb: 'Updated',
      diffStat: { added: 3, removed: 1 },
    });
  });

  it('run_command', () => {
    const d = (exitCode: number | null, timedOut = false): ToolDisplay => ({
      kind: 'command',
      command: 'npm test',
      cwd: WS,
      exitCode,
      timedOut,
      durationMs: 1234,
      output: '',
    });
    expect(summarizeTool(call('run_command', { command: 'npm test' }), result('run_command', d(0)), 'done', WS)).toMatchObject({
      verb: 'Ran',
      target: 'npm test',
      badge: { text: 'exit 0', tone: 'success' },
      durationMs: 1234,
    });
    expect(summarizeTool(call('run_command'), result('run_command', d(1), 'error'), 'done', WS)).toMatchObject({
      verb: 'Ran',
      badge: { text: 'exit 1', tone: 'danger' },
    });
    expect(summarizeTool(call('run_command'), result('run_command', d(null, true), 'error'), 'done', WS).badge).toEqual({
      text: 'timed out',
      tone: 'warning',
    });
    expect(summarizeTool(call('run_command', { command: 'echo a\necho b' }), null, 'running', WS)).toMatchObject({
      verb: 'Running',
      target: 'echo a …',
    });
  });

  it('start_process / processes', () => {
    const d: ToolDisplay = { kind: 'process', processId: 'p1', name: 'dev', command: 'npm run dev', status: 'running', exitCode: null, output: '' };
    expect(summarizeTool(call('start_process', { command: 'npm run dev' }), result('start_process', d), 'done', WS)).toMatchObject({
      verb: 'Started',
      target: 'npm run dev',
      meta: 'p1',
      badge: { text: 'running', tone: 'success' },
    });
    expect(summarizeTool(call('stop_process', { process_id: 'p1' }), result('stop_process', { ...d, status: 'killed' }), 'done', WS)).toMatchObject({
      verb: 'Stopped',
      target: 'p1',
      badge: { text: 'stopped', tone: 'muted' },
    });
    expect(summarizeTool(call('list_processes'), result('list_processes', null, 'ok', 'p1  running  npm run dev\np2  exited'), 'done', WS)).toMatchObject({
      verb: 'Listed processes',
      target: null,
      meta: '2 processes',
    });
  });

  it('search tools', () => {
    expect(summarizeTool(call('grep', { pattern: 'TODO' }), result('grep', { kind: 'search', pattern: 'TODO', path: '.', matches: 12, files: 3, truncated: false }), 'done', WS)).toMatchObject({
      verb: 'Searched',
      target: 'TODO',
      meta: '12 matches in 3 files',
    });
    expect(summarizeTool(call('glob', { pattern: '**/*.ts' }), result('glob', { kind: 'list', path: '.', count: 34, truncated: false }), 'done', WS)).toMatchObject({
      verb: 'Found',
      target: '**/*.ts',
      meta: '34 files',
    });
    expect(summarizeTool(call('list_directory', { path: 'src' }), result('list_directory', { kind: 'list', path: 'src', count: 7, truncated: false }), 'done', WS)).toMatchObject({
      verb: 'Listed',
      target: 'src/',
      meta: '7 entries',
    });
    expect(summarizeTool(call('list_directory'), null, 'running', WS).target).toBe('./');
  });

  it('http_request / todo_write / ask_user', () => {
    const http = (status: number | null): ToolDisplay => ({ kind: 'http', method: 'GET', url: 'http://localhost:5173', status, durationMs: 20, contentType: 'text/html; charset=utf-8' });
    expect(summarizeTool(call('http_request', { url: 'http://localhost:5173' }), result('http_request', http(200)), 'done', WS)).toMatchObject({
      verb: 'GET',
      target: 'http://localhost:5173',
      meta: 'text/html',
      badge: { text: '200', tone: 'success' },
    });
    expect(summarizeTool(call('http_request'), result('http_request', http(404), 'error'), 'done', WS).badge).toEqual({ text: '404', tone: 'danger' });
    expect(summarizeTool(call('http_request', { url: 'http://x', method: 'post' }), null, 'running', WS).verb).toBe('POST');

    const todos = [
      { id: '1', content: 'a', status: 'completed' as const },
      { id: '2', content: 'b', status: 'in_progress' as const },
      { id: '3', content: 'c', status: 'pending' as const },
    ];
    expect(summarizeTool(call('todo_write', { todos }), result('todo_write', { kind: 'todos', todos }), 'done', WS)).toMatchObject({
      verb: 'Updated todos',
      target: null,
      meta: '1/3 done',
    });

    expect(summarizeTool(call('ask_user', { question: 'Use tabs?' }), result('ask_user', { kind: 'question', question: 'Use tabs?', answer: 'yes' }), 'done', WS)).toMatchObject({
      verb: 'Asked',
      target: 'Use tabs?',
      targetStyle: 'text',
      meta: '“yes”',
    });
  });

  it('phases and non-ok statuses', () => {
    const c = call('edit_file', { path: 'a.ts' });
    expect(summarizeTool(c, null, 'awaiting_approval', WS)).toMatchObject({ verb: 'Edit', badge: { text: 'Awaiting approval', tone: 'warning' } });
    expect(summarizeTool(c, null, 'queued', WS).badge).toEqual({ text: 'Queued', tone: 'muted' });
    expect(summarizeTool(c, null, 'interrupted', WS).badge).toEqual({ text: 'Interrupted', tone: 'muted' });
    expect(summarizeTool(c, result('edit_file', null, 'denied', 'The user denied this action.'), 'done', WS)).toMatchObject({
      verb: 'Edit',
      badge: { text: 'Denied', tone: 'muted' },
    });
    expect(summarizeTool(c, result('edit_file', null, 'aborted'), 'done', WS).badge).toEqual({ text: 'Interrupted', tone: 'muted' });
    expect(summarizeTool(call('read_file', { path: 'nope.ts' }), result('read_file', null, 'error', 'File not found: nope.ts\nSimilar: nope.js'), 'done', WS)).toMatchObject({
      verb: 'Read',
      target: 'nope.ts',
      meta: 'File not found: nope.ts …',
      badge: { text: 'Failed', tone: 'danger' },
    });
  });

  it('falls back to name + JSON args for unknown tools', () => {
    expect(summarizeTool(call('mystery', { a: 1 }), result('mystery', null), 'done', WS)).toMatchObject({
      icon: 'unknown',
      verb: 'mystery',
      target: '{"a":1}',
    });
  });
});
