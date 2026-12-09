import fs from 'node:fs';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  cleanToolResult,
  episodeToExamples,
  exampleSystem,
  humanPrompt,
  importClaudeChats,
  mapToolCall,
  pyJson,
  readEpisodes,
  redactSecrets,
  scanClaudeProjects,
  trimMiddle,
  type Episode,
} from '../../src/server/training/claudeImport';
import { describeSource, validateChatExample, validateSource } from '../../src/server/training/datasets';
import { makeTempDir, removeDir } from './training-fakes';

const dirs: string[] = [];
function tmp(): string {
  const d = makeTempDir();
  dirs.push(d);
  return d;
}
afterEach(() => {
  for (const d of dirs.splice(0)) removeDir(d);
});

// ───────── a tiny Claude Code transcript ─────────

const CWD = 'C:\\Users\\me\\proj';
let n = 0;
const uuid = () => `u${++n}`;

function user(content: unknown, extra: Record<string, unknown> = {}) {
  return { type: 'user', uuid: uuid(), cwd: CWD, sessionId: 's1', message: { role: 'user', content }, ...extra };
}
function assistant(id: string, block: Record<string, unknown>, extra: Record<string, unknown> = {}) {
  return { type: 'assistant', uuid: uuid(), cwd: CWD, message: { id, role: 'assistant', content: [block] }, ...extra };
}
function toolResult(id: string, content: string, isError = false) {
  return user([{ type: 'tool_result', tool_use_id: id, content, is_error: isError }]);
}

const TRANSCRIPT = [
  { type: 'queue-operation', operation: 'enqueue', sessionId: 's1' },
  user('<local-command-caveat>ignore</local-command-caveat>', { isMeta: true }),
  user('<command-name>/clear</command-name>'),
  user('Fix the failing build please'),
  assistant('m1', { type: 'thinking', thinking: 'The build fails; look at the error first.' }),
  assistant('m1', { type: 'text', text: 'Let me run the build.' }),
  assistant('m1', { type: 'tool_use', id: 't1', name: 'Bash', input: { command: 'npm run build' } }),
  toolResult('t1', 'error TS2304: Cannot find name foo\nAPI_KEY=sk-ant-abcdefghijklmnopqrstuvwxyz0123456789', true),
  assistant('m2', { type: 'tool_use', id: 't2', name: 'Edit', input: { file_path: 'a.ts', old_string: 'foo', new_string: 'bar' } }),
  toolResult('t2', 'ok'),
  assistant('m3', { type: 'tool_use', id: 't3', name: 'Bash', input: { command: 'npm run build' } }),
  toolResult('t3', 'built in 2s'),
  assistant('m3', { type: 'text', text: 'Fixed: foo was undefined; renamed it to bar and the build passes.' }),
  { type: 'system', subtype: 'stop_hook_summary' },
  user([{ type: 'image', source: { type: 'base64', data: 'AAAA' } }, { type: 'text', text: 'what is this?' }]),
  assistant('m4', { type: 'text', text: 'A screenshot of the app.' }),
  user([{ type: 'text', text: '[Request interrupted by user]' }]),
  user('Second task: list files'),
  assistant('m5', { type: 'tool_use', id: 't5', name: 'Bash', input: { command: 'ls' } }),
  // no result for t5: the run was cut off
  user('Third: hello'),
  assistant('mX', { type: 'text', text: "You've hit your session limit" }, { isApiErrorMessage: true, error: 'rate_limit' }),
  assistant('m6', { type: 'text', text: 'Hello!' }),
  assistant('m6b', { type: 'text', text: 'What shall we build?' }),
  user('side task', { isSidechain: true }),
  assistant('m7', { type: 'text', text: 'side answer' }, { isSidechain: true }),
];

function writeTranscript(root: string, project: string, name: string, lines: unknown[] = TRANSCRIPT): string {
  const dir = path.join(root, project);
  fs.mkdirSync(dir, { recursive: true });
  const file = path.join(dir, `${name}.jsonl`);
  fs.writeFileSync(file, lines.map((l) => JSON.stringify(l)).join('\n') + '\n', 'utf8');
  return file;
}

describe('claude transcript parsing', () => {
  it('turns prompts into episodes with steps, results and interruptions', async () => {
    const root = tmp();
    const file = writeTranscript(root, 'C--Users-me-proj', 'one');
    const { episodes, prompts, commands } = await readEpisodes(file);
    expect(commands).toBe(1);
    expect(prompts).toBe(4);
    expect(episodes.map((e) => e.prompt)).toEqual(['Fix the failing build please', '[image]\nwhat is this?', 'Second task: list files', 'Third: hello']);
    const first = episodes[0];
    expect(first.steps.map((s) => s.msgId)).toEqual(['m1', 'm2', 'm3']);
    expect(episodes[3].steps.map((s) => s.msgId)).toEqual(['m6', 'm6b']);
    expect(first.steps[0].thinking).toContain('look at the error');
    expect(first.steps[0].calls[0]).toMatchObject({ id: 't1', name: 'Bash' });
    expect(first.steps[0].results.get('t1')).toMatchObject({ error: true });
    expect(first.interrupted).toBe(false);
    expect(episodes[1].interrupted).toBe(true);
    expect(episodes[2].steps[0].results.size).toBe(0);
  });

  it('includes sidechains only when asked', async () => {
    const root = tmp();
    const file = writeTranscript(root, 'p', 'one');
    expect((await readEpisodes(file)).episodes.some((e) => e.prompt === 'side task')).toBe(false);
    expect((await readEpisodes(file, { includeSidechains: true })).episodes.some((e) => e.prompt === 'side task')).toBe(true);
  });

  it('humanPrompt drops meta, tool results, harness tags and empty prompts', () => {
    expect(humanPrompt({ type: 'user', isMeta: true, message: { content: 'x' } })).toBeNull();
    expect(humanPrompt({ type: 'user', message: { content: [{ type: 'tool_result', tool_use_id: 'a', content: 'r' }] } })).toBeNull();
    expect(humanPrompt({ type: 'user', message: { content: '<system-reminder>noise</system-reminder>  real question' } })).toBe('real question');
    expect(humanPrompt({ type: 'user', message: { content: '<command-name>/x</command-name>' } })).toBeNull();
    expect(humanPrompt({ type: 'user', isCompactSummary: true, message: { content: 'summary' } })).toBeNull();
    expect(humanPrompt({ type: 'user', message: { content: [{ type: 'image', source: {} }] } })).toBeNull();
  });
});

describe('episodes → examples', () => {
  const base = { projects: [], includeThinking: true, sinceDays: null, maxExamples: 100 };

  it('renders Somnus tool calls and results in the native Qwen layout, redacts secrets and ends on assistant text', async () => {
    const root = tmp();
    const file = writeTranscript(root, 'p', 'one');
    const { episodes } = await readEpisodes(file);
    expect(episodes[0].cwd).toBe(CWD);
    const r = episodeToExamples(episodes[0], base);
    expect(r.examples).toHaveLength(1);
    expect(r.toolCalls).toBe(3);
    expect(r.cutAtTool).toBeNull();
    expect(r.redactions).toBeGreaterThanOrEqual(1);
    const m = r.examples[0].messages;
    expect(typeof validateChatExample(r.examples[0])).toBe('object');
    expect(m[0]).toEqual({ role: 'system', content: exampleSystem(CWD) });
    expect(m[0].content).toContain(`Project folder: ${CWD}`);
    expect(m[1]).toEqual({ role: 'user', content: 'Fix the failing build please' });
    expect(m[2].role).toBe('assistant');
    expect(m[2].content).toBe(
      '<think>\nThe build fails; look at the error first.\n</think>\n\nLet me run the build.\n' +
        '<tool_call>\n{"name": "run_command", "arguments": {"command": "npm run build", "shell": "bash"}}\n</tool_call>',
    );
    expect(m[3].role).toBe('user');
    expect(m[3].content.startsWith('<tool_response>\nError: error TS2304')).toBe(true);
    expect(m[3].content.endsWith('</tool_response>')).toBe(true);
    expect(m[3].content).not.toContain('sk-ant-');
    expect(m[3].content).toContain('[redacted]');
    expect(m[4].content).toContain('{"name": "edit_file", "arguments": {"path": "a.ts", "old_string": "foo", "new_string": "bar"}}');
    expect(m[m.length - 1].role).toBe('assistant');
    expect(m[m.length - 1].content).toContain('build passes');
    // the last step's tool result is not appended after the final reply
    expect(m[m.length - 1].content).toContain('<tool_call>');
    expect(m.filter((x) => x.role === 'user')).toHaveLength(3);
    expect(JSON.stringify(m)).not.toMatch(/"name": "(Bash|Edit|Read)"/);
  });

  it('skips thinking when asked and drops episodes without a final reply', async () => {
    const root = tmp();
    const file = writeTranscript(root, 'p', 'one');
    const { episodes } = await readEpisodes(file);
    const r = episodeToExamples(episodes[0], { ...base, includeThinking: false });
    expect(r.examples[0].messages[2].content).not.toContain('<think>');
    expect(episodeToExamples(episodes[2], base).examples).toHaveLength(0);
    // API error lines are dropped; two text-only steps in a row become one assistant message
    expect(episodeToExamples(episodes[3], base).examples).toEqual([
      {
        messages: [
          { role: 'system', content: exampleSystem(CWD) },
          { role: 'user', content: 'Third: hello' },
          { role: 'assistant', content: 'Hello!\n\nWhat shall we build?' },
        ],
      },
    ]);
  });

  it('cuts an episode before a tool Somnus does not have', () => {
    const step = (i: number, name: string, args: Record<string, unknown>) => ({
      msgId: `m${i}`,
      thinking: '',
      text: `step ${i}`,
      calls: [{ id: `c${i}`, name, arguments: args }],
      results: new Map([[`c${i}`, { content: `out ${i}`, error: false }]]),
    });
    const r = episodeToExamples(
      {
        prompt: 'check the page',
        steps: [step(0, 'Read', { file_path: 'C:\\p\\a.ts' }), step(1, 'mcp__Claude_Browser__navigate', { url: 'http://x' }), step(2, 'Bash', { command: 'ls' })],
        interrupted: false,
        cwd: 'C:\\p',
      },
      base,
    );
    expect(r.cutAtTool).toBe('mcp__Claude_Browser__navigate');
    expect(r.toolCalls).toBe(1);
    const all = JSON.stringify(r.examples);
    expect(all).toContain('read_file');
    expect(all).not.toContain('Browser');
    expect(all).not.toContain('step 2');
  });

  it('maps Claude Code tools to Somnus tools and arguments', () => {
    expect(mapToolCall('Bash', { command: 'ls', description: 'list', timeout: 5000 })).toEqual({
      name: 'run_command',
      arguments: { command: 'ls', shell: 'bash', timeout_ms: 5000 },
    });
    expect(mapToolCall('PowerShell', { command: 'Get-ChildItem' })).toEqual({ name: 'run_command', arguments: { command: 'Get-ChildItem', shell: 'powershell' } });
    expect(mapToolCall('Bash', { command: 'npm run dev', run_in_background: true })).toBeNull();
    expect(mapToolCall('Read', { file_path: 'a.ts', offset: 10, limit: 5 })).toEqual({ name: 'read_file', arguments: { path: 'a.ts', offset: 10, limit: 5 } });
    expect(mapToolCall('Write', { file_path: 'a.ts', content: 'x' })).toEqual({ name: 'write_file', arguments: { path: 'a.ts', content: 'x' } });
    expect(mapToolCall('Edit', { file_path: 'a.ts', old_string: 'a', new_string: 'b', replace_all: true })).toEqual({
      name: 'edit_file',
      arguments: { path: 'a.ts', old_string: 'a', new_string: 'b', replace_all: true },
    });
    expect(mapToolCall('Grep', { pattern: 'foo', type: 'ts', '-i': true, output_mode: 'content', '-C': 9, head_limit: 20, '-n': true })).toEqual({
      name: 'grep',
      arguments: { pattern: 'foo', glob: '**/*.ts', case_insensitive: true, output_mode: 'content', context: 5, max_results: 20 },
    });
    expect(mapToolCall('Glob', { pattern: '**/*.md' })).toEqual({ name: 'glob', arguments: { pattern: '**/*.md' } });
    expect(mapToolCall('TodoWrite', { todos: [{ content: 'a', status: 'in_progress', activeForm: 'Doing a' }, { content: '' }] })).toEqual({
      name: 'todo_write',
      arguments: { todos: [{ content: 'a', status: 'in_progress' }] },
    });
    for (const name of ['Agent', 'Monitor', 'WebFetch', 'mcp__x__y', 'TaskStop']) expect(mapToolCall(name, {})).toBeNull();
    expect(pyJson({ a: 'x', b: [1, { c: null }], d: undefined })).toBe('{"a": "x", "b": [1, {"c": null}]}');
    expect(cleanToolResult('done\nShell cwd was reset to C:\\x\n<system-reminder>noise</system-reminder>')).toBe('done');
    expect(cleanToolResult('The file a.ts has been updated successfully. (file state is current in your context — no need to Read it back)')).toBe(
      'The file a.ts has been updated successfully.',
    );
  });

  it('windows long episodes with a progress digest', () => {
    const steps: Episode['steps'] = [];
    for (let i = 0; i < 12; i++) {
      steps.push({
        msgId: `m${i}`,
        thinking: '',
        text: `Step ${i} done. ${'x'.repeat(400)}`,
        calls: [{ id: `c${i}`, name: 'Bash', arguments: { command: `echo ${i}` } }],
        results: new Map([[`c${i}`, { content: `out ${i} ${'y'.repeat(400)}`, error: false }]]),
      });
    }
    const r = episodeToExamples({ prompt: 'big task', steps, interrupted: false }, { ...base, windowChars: 3000, maxWindowsPerEpisode: 3 });
    expect(r.examples.length).toBe(3);
    for (const ex of r.examples) {
      expect(typeof validateChatExample(ex)).toBe('object');
      expect(ex.messages.reduce((c, m) => c + m.content.length, 0)).toBeLessThan(3000 + 2600);
      expect(ex.messages[0].role).toBe('system');
    }
    expect(r.examples[0].messages[1].content).toBe('big task');
    expect(r.examples[1].messages[1].content).toContain('[Progress so far');
    expect(r.examples[1].messages[1].content).toContain('- run_command {"command":"echo 0","shell":"bash"} → out 0');
    expect(r.examples[1].messages[1].content).toContain('- said: Step 0 done.');
    expect(r.examples[1].messages[2].content).not.toContain('Step 0 done');
  });

  it('caps long tool arguments and assistant text', () => {
    const big = 'z'.repeat(20_000);
    const r = episodeToExamples(
      {
        prompt: 'write it',
        steps: [
          {
            msgId: 'm',
            thinking: '',
            text: 'Written. ' + big,
            calls: [{ id: 'c', name: 'Write', arguments: { file_path: 'a.txt', content: big, nested: { list: [big] } } }],
            results: new Map([['c', { content: 'ok', error: false }]]),
          },
        ],
        interrupted: false,
      },
      base,
    );
    const a = r.examples[0].messages[2].content;
    expect(a.length).toBeLessThan(15_000);
    expect(a).toContain('characters cut');
    expect(a).toContain('"path": "a.txt"');
  });

  it('redactSecrets covers common key shapes and trimMiddle keeps head and tail', () => {
    const r = redactSecrets('key sk-ant-abcdefghijklmnopqrstuvwxyz01234 ghp_abcdefghijklmnopqrstuv12345 token=abcdefgh12345678 fine=short Bearer abcdefghijklmnopqrstuvwxyz');
    expect(r.text).not.toMatch(/sk-ant-|ghp_|abcdefgh12345678|Bearer abc/);
    expect(r.text).toContain('fine=short');
    expect(r.count).toBe(4);
    expect(redactSecrets('-----BEGIN RSA PRIVATE KEY-----\nabc\n-----END RSA PRIVATE KEY-----').text).toBe('[redacted]');
    const t = trimMiddle('a'.repeat(100) + 'b'.repeat(100), 50);
    expect(t.startsWith('a'.repeat(30))).toBe(true);
    expect(t.endsWith('b'.repeat(20))).toBe(true);
    expect(t).toContain('characters cut');
  });
});

describe('projects and import', () => {
  it('scans projects and imports the selected ones with stats', async () => {
    const root = tmp();
    writeTranscript(root, 'C--Users-me-proj', 'a');
    writeTranscript(root, 'C--Users-me-other', 'b', [user('q'), assistant('m1', { type: 'text', text: 'a' })]);
    fs.mkdirSync(path.join(root, 'empty'));
    const projects = await scanClaudeProjects(root);
    expect(projects.map((p) => p.id).sort()).toEqual(['C--Users-me-other', 'C--Users-me-proj']);
    expect(projects.find((p) => p.id === 'C--Users-me-proj')).toMatchObject({ cwd: CWD, sessions: 1 });

    const batches: number[] = [];
    const stats = await importClaudeChats(
      { projects: ['C--Users-me-proj'], includeThinking: true, sinceDays: null, maxExamples: 10 },
      async (ex) => batches.push(ex.length),
      { root },
    );
    expect(stats).toMatchObject({ files: 1, prompts: 4, episodes: 2, skippedInterrupted: 1, skippedEmpty: 1, skippedCommands: 1, examples: 2, toolCalls: 3 });
    expect(batches).toEqual([2]);

    const all = await importClaudeChats({ projects: [], includeThinking: true, sinceDays: null, maxExamples: 1 }, async () => {}, { root });
    expect(all.examples).toBe(1);
    expect(all.files).toBe(1);
  });

  it('is a chat-only dataset source with validated options', () => {
    expect(() => validateSource({ kind: 'claude' }, 'preference')).toThrow(/chat datasets/);
    expect(validateSource({ kind: 'claude' }, 'chat')).toEqual({ kind: 'claude', projects: [], includeThinking: true, sinceDays: null, maxExamples: 2000 });
    expect(validateSource({ kind: 'claude', projects: ['a', 'a', '../x', 'b'], includeThinking: false, sinceDays: 30, maxExamples: 1e9 }, 'chat')).toEqual({
      kind: 'claude',
      projects: ['a', 'b'],
      includeThinking: false,
      sinceDays: 30,
      maxExamples: 50_000,
    });
    expect(describeSource({ kind: 'claude', projects: [], includeThinking: true, sinceDays: null, maxExamples: 10 })).toBe('Claude Code chats (all projects)');
    expect(describeSource({ kind: 'claude', projects: ['a'], includeThinking: true, sinceDays: null, maxExamples: 10 })).toBe('Claude Code chats (1 project)');
  });
});
