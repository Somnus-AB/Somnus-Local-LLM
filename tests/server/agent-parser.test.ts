import { describe, expect, it } from 'vitest';
import {
  extractThinkFromContent,
  normalizeArguments,
  parseJsonLenient,
  parseToolCalls,
  repairJson,
  stripThinkTags,
  ThinkTagStreamSplitter,
} from '../../src/server/agent/toolcallParser';

const TOOLS = ['read_file', 'write_file', 'edit_file', 'run_command', 'list_processes', 'todo_write'];

describe('parseToolCalls — <tool_call> blocks', () => {
  it('parses a single call with arguments', () => {
    const r = parseToolCalls('<tool_call>{"name": "read_file", "arguments": {"path": "src/a.ts"}}</tool_call>', TOOLS);
    expect(r.calls).toEqual([{ name: 'read_file', arguments: { path: 'src/a.ts' } }]);
    expect(r.cleaned).toBe('');
  });

  it('keeps surrounding prose in cleaned and accepts "parameters"', () => {
    const r = parseToolCalls(
      'Let me look at the file.\n\n<tool_call>\n{"name": "read_file", "parameters": {"path": "a.ts"}}\n</tool_call>',
      TOOLS,
    );
    expect(r.calls).toEqual([{ name: 'read_file', arguments: { path: 'a.ts' } }]);
    expect(r.cleaned).toBe('Let me look at the file.');
  });

  it('parses multiple blocks in order', () => {
    const r = parseToolCalls(
      '<tool_call>{"name":"read_file","arguments":{"path":"a"}}</tool_call>\n<tool_call>{"name":"read_file","arguments":{"path":"b"}}</tool_call>',
      TOOLS,
    );
    expect(r.calls.map((c) => c.arguments.path)).toEqual(['a', 'b']);
  });

  it('accepts an unterminated block at the end of the message', () => {
    const r = parseToolCalls('Running it.\n<tool_call>\n{"name": "run_command", "arguments": {"command": "npm test"}}', TOOLS);
    expect(r.calls).toEqual([{ name: 'run_command', arguments: { command: 'npm test' } }]);
    expect(r.cleaned).toBe('Running it.');
  });

  it('tolerates a single trailing garbage character', () => {
    const r = parseToolCalls('<tool_call>{"name":"read_file","arguments":{"path":"a"}}}</tool_call>', TOOLS);
    expect(r.calls).toEqual([{ name: 'read_file', arguments: { path: 'a' } }]);
  });

  it('closes a JSON object missing its final brace', () => {
    const r = parseToolCalls('<tool_call>{"name":"read_file","arguments":{"path":"a"}</tool_call>', TOOLS);
    expect(r.calls).toEqual([{ name: 'read_file', arguments: { path: 'a' } }]);
  });

  it('tolerates trailing commas', () => {
    const r = parseToolCalls('<tool_call>{"name":"read_file","arguments":{"path":"a",},}</tool_call>', TOOLS);
    expect(r.calls).toEqual([{ name: 'read_file', arguments: { path: 'a' } }]);
  });

  it('repairs raw newlines inside strings', () => {
    const r = parseToolCalls(
      '<tool_call>{"name":"write_file","arguments":{"path":"x.py","content":"def f():\n    return 1\n"}}</tool_call>',
      TOOLS,
    );
    expect(r.calls[0].arguments.content).toBe('def f():\n    return 1\n');
    expect(r.calls[0].error).toBeUndefined();
  });

  it('keeps invalid backslash escapes (Windows paths) literally', () => {
    const r = parseToolCalls('<tool_call>{"name":"read_file","arguments":{"path":"C:\\Users\\me\\x.ts"}}</tool_call>', TOOLS);
    expect(r.calls[0].arguments.path).toBe('C:\\Users\\me\\x.ts');
  });

  it('parses arguments given as a JSON string', () => {
    const r = parseToolCalls('<tool_call>{"name":"read_file","arguments":"{\\"path\\": \\"a.ts\\"}"}</tool_call>', TOOLS);
    expect(r.calls).toEqual([{ name: 'read_file', arguments: { path: 'a.ts' } }]);
  });

  it('reports an error call (with the name) for unparseable JSON', () => {
    const r = parseToolCalls('<tool_call>{"name": "read_file", "arguments": {path: a.ts}}</tool_call>', TOOLS);
    expect(r.calls).toHaveLength(1);
    expect(r.calls[0].name).toBe('read_file');
    expect(r.calls[0].error).toMatch(/not valid JSON/);
    expect(r.cleaned).toBe('');
  });

  it('parses an array of calls and OpenAI-style function objects', () => {
    const r = parseToolCalls(
      '<tool_call>[{"name":"read_file","arguments":{"path":"a"}},{"type":"function","function":{"name":"run_command","arguments":"{\\"command\\":\\"ls\\"}"}}]</tool_call>',
      TOOLS,
    );
    expect(r.calls).toEqual([
      { name: 'read_file', arguments: { path: 'a' } },
      { name: 'run_command', arguments: { command: 'ls' } },
    ]);
  });

  it('parses consecutive JSON objects inside one block', () => {
    const r = parseToolCalls(
      '<tool_call>\n{"name":"read_file","arguments":{"path":"a"}}\n{"name":"read_file","arguments":{"path":"b"}}\n</tool_call>',
      TOOLS,
    );
    expect(r.calls.map((c) => c.arguments.path)).toEqual(['a', 'b']);
  });

  it('converts Python literals', () => {
    const r = parseToolCalls('<tool_call>{"name":"edit_file","arguments":{"path":"a","old_string":"x","new_string":"y","replace_all":True}}</tool_call>', TOOLS);
    expect(r.calls[0].arguments.replace_all).toBe(true);
  });

  it('parses qwen3-coder XML parameter style inside <tool_call>', () => {
    const r = parseToolCalls(
      '<tool_call>\n<function=write_file>\n<parameter=path>\nhello.txt\n</parameter>\n<parameter=content>\nline 1\nline 2\n</parameter>\n</function>\n</tool_call>',
      TOOLS,
    );
    expect(r.calls).toEqual([{ name: 'write_file', arguments: { path: 'hello.txt', content: 'line 1\nline 2' } }]);
    expect(r.cleaned).toBe('');
  });

  it('removes an empty code fence that wrapped the tool call', () => {
    const r = parseToolCalls('```xml\n<tool_call>{"name":"list_processes","arguments":{}}</tool_call>\n```', TOOLS);
    expect(r.calls).toEqual([{ name: 'list_processes', arguments: {} }]);
    expect(r.cleaned).toBe('');
  });

  it('ignores prose that merely mentions the tag', () => {
    const content = 'To call a tool, the model writes a `<tool_call>` block. That is all.';
    const r = parseToolCalls(content, TOOLS);
    expect(r.calls).toEqual([]);
    expect(r.cleaned).toBe(content);
  });

  it('parses <tool_call> even when no tools are known (still an explicit call)', () => {
    const r = parseToolCalls('<tool_call>{"name":"mystery","arguments":{}}</tool_call>', []);
    expect(r.calls).toEqual([{ name: 'mystery', arguments: {} }]);
  });
});

describe('parseToolCalls — other formats', () => {
  it('parses <function=name>{json}</function>', () => {
    const r = parseToolCalls('Reading.\n<function=read_file>{"path": "b.ts"}</function>', TOOLS);
    expect(r.calls).toEqual([{ name: 'read_file', arguments: { path: 'b.ts' } }]);
    expect(r.cleaned).toBe('Reading.');
  });

  it('parses <function=name> with empty body', () => {
    const r = parseToolCalls('<function=list_processes></function>', TOOLS);
    expect(r.calls).toEqual([{ name: 'list_processes', arguments: {} }]);
  });

  it('parses [TOOL_CALLS] arrays', () => {
    const r = parseToolCalls('[TOOL_CALLS] [{"name": "read_file", "arguments": {"path": "c.ts"}}]', TOOLS);
    expect(r.calls).toEqual([{ name: 'read_file', arguments: { path: 'c.ts' } }]);
    expect(r.cleaned).toBe('');
  });

  it('parses a trailing ```tool_call fence', () => {
    const r = parseToolCalls('I will run the tests.\n\n```tool_call\n{"name": "run_command", "arguments": {"command": "npm test"}}\n```\n', TOOLS);
    expect(r.calls).toEqual([{ name: 'run_command', arguments: { command: 'npm test' } }]);
    expect(r.cleaned).toBe('I will run the tests.');
  });

  it('parses a trailing ```json fence naming a known tool', () => {
    const r = parseToolCalls('Next:\n```json\n{"name": "read_file", "arguments": {"path": "d.ts"}}\n```', TOOLS);
    expect(r.calls).toEqual([{ name: 'read_file', arguments: { path: 'd.ts' } }]);
    expect(r.cleaned).toBe('Next:');
  });

  it('parses several trailing fenced calls', () => {
    const r = parseToolCalls(
      'Two reads:\n```json\n{"name": "read_file", "arguments": {"path": "a"}}\n```\n\n```json\n{"name": "read_file", "arguments": {"path": "b"}}\n```',
      TOOLS,
    );
    expect(r.calls.map((c) => c.arguments.path)).toEqual(['a', 'b']);
    expect(r.cleaned).toBe('Two reads:');
  });

  it('does not treat example JSON in the middle of prose as a call', () => {
    const content =
      'The API expects:\n```json\n{"name": "read_file", "arguments": {"path": "a"}}\n```\nThat is how you call it.';
    const r = parseToolCalls(content, TOOLS);
    expect(r.calls).toEqual([]);
    expect(r.cleaned).toBe(content);
  });

  it('does not treat a trailing JSON fence with an unknown name as a call', () => {
    const content = 'Config:\n```json\n{"name": "my-package", "arguments": {"x": 1}}\n```';
    const r = parseToolCalls(content, TOOLS);
    expect(r.calls).toEqual([]);
    expect(r.cleaned).toBe(content);
  });

  it('does not treat a trailing JSON fence without an arguments object as a call', () => {
    const content = 'package.json:\n```json\n{"name": "read_file", "version": "1.0.0"}\n```';
    expect(parseToolCalls(content, TOOLS).calls).toEqual([]);
  });

  it('parses a message that is only a bare JSON call', () => {
    const r = parseToolCalls('  {"name": "read_file", "parameters": {"path": "e.ts"}}  ', TOOLS);
    expect(r.calls).toEqual([{ name: 'read_file', arguments: { path: 'e.ts' } }]);
    expect(r.cleaned).toBe('');
  });

  it('parses <|python_tag|> bare JSON', () => {
    const r = parseToolCalls('<|python_tag|>{"name": "read_file", "parameters": {"path": "f.ts"}}', TOOLS);
    expect(r.calls).toEqual([{ name: 'read_file', arguments: { path: 'f.ts' } }]);
  });

  it('does not treat inline JSON inside prose as a call', () => {
    const content = 'Use {"name": "read_file", "arguments": {"path": "a"}} to read files.';
    expect(parseToolCalls(content, TOOLS).calls).toEqual([]);
  });

  it('does not treat bare JSON with an unknown tool as a call', () => {
    const content = '{"name": "unknown_tool", "arguments": {}}';
    expect(parseToolCalls(content, TOOLS).calls).toEqual([]);
  });

  it('returns content untouched when there are no calls', () => {
    const content = 'All done!\n\n- changed `a.ts`\n';
    expect(parseToolCalls(content, TOOLS)).toEqual({ calls: [], cleaned: content });
  });
});

describe('think tags', () => {
  it('stripThinkTags removes literal tags', () => {
    expect(stripThinkTags('<think>\nHmm</think>')).toBe('\nHmm');
    expect(stripThinkTags('no tags')).toBe('no tags');
  });

  it('extractThinkFromContent moves think sections to thinking', () => {
    expect(extractThinkFromContent('<think>reason</think>Answer')).toEqual({ thinking: 'reason', content: 'Answer' });
    expect(extractThinkFromContent('A<think>x</think>B<think>y</think>C')).toEqual({ thinking: 'x\n\ny', content: 'ABC' });
  });

  it('extractThinkFromContent handles unterminated and orphan tags', () => {
    expect(extractThinkFromContent('<think>still thinking')).toEqual({ thinking: 'still thinking', content: '' });
    expect(extractThinkFromContent('reasoning here</think>\n\nAnswer')).toEqual({ thinking: 'reasoning here', content: '\n\nAnswer' });
    expect(extractThinkFromContent('plain')).toEqual({ thinking: '', content: 'plain' });
  });

  it('ThinkTagStreamSplitter routes content deltas across split tags', () => {
    const s = new ThinkTagStreamSplitter();
    let thinking = '';
    let content = '';
    for (const d of ['<thi', 'nk>hello', ' world</th', 'ink>Answer', ' done']) {
      const r = s.pushContent(d);
      thinking += r.thinking;
      content += r.content;
    }
    const f = s.flush();
    thinking += f.thinking;
    content += f.content;
    expect(thinking).toBe('hello world');
    expect(content).toBe('Answer done');
  });

  it('ThinkTagStreamSplitter does not swallow ordinary "<" characters', () => {
    const s = new ThinkTagStreamSplitter();
    const a = s.pushContent('if a <');
    const b = s.pushContent(' b then');
    const f = s.flush();
    expect(a.content + b.content + f.content).toBe('if a < b then');
  });

  it('ThinkTagStreamSplitter strips tags from the thinking stream', () => {
    const s = new ThinkTagStreamSplitter();
    const out = s.pushThinking('<think') + s.pushThinking('>\nHmm') + s.pushThinking(' ok</think>') + s.flush().thinking;
    expect(out).toBe('\nHmm ok');
  });

  it('ThinkTagStreamSplitter flushes held partial tag text', () => {
    const s = new ThinkTagStreamSplitter();
    expect(s.pushContent('value <th').content).toBe('value ');
    expect(s.flush()).toEqual({ thinking: '', content: '<th' });
  });
});

describe('lenient JSON helpers', () => {
  it('repairJson leaves valid JSON unchanged', () => {
    const valid = '{"a": [1, 2, {"b": "x\\ny"}], "c": true, "d": null}';
    expect(repairJson(valid)).toBe(valid);
  });

  it('parseJsonLenient handles fences and garbage', () => {
    expect(parseJsonLenient('```json\n{"a": 1}\n```')).toEqual({ ok: true, value: { a: 1 } });
    expect(parseJsonLenient('{"a": 1} trailing words')).toEqual({ ok: true, value: { a: 1 } });
    expect(parseJsonLenient('not json').ok).toBe(false);
    expect(parseJsonLenient('').ok).toBe(false);
  });

  it('normalizeArguments accepts objects, JSON strings and empty values', () => {
    expect(normalizeArguments({ a: 1 })).toEqual({ args: { a: 1 } });
    expect(normalizeArguments('{"a": 1}')).toEqual({ args: { a: 1 } });
    expect(normalizeArguments(undefined)).toEqual({ args: {} });
    expect(normalizeArguments('')).toEqual({ args: {} });
    expect(normalizeArguments('{bad').error).toMatch(/not valid JSON/);
    expect(normalizeArguments('[1,2]').error).toMatch(/JSON object/);
  });
});
