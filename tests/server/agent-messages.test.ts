import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type {
  AssistantMessage,
  ChatMessage,
  ImageRef,
  ModelInfo,
  Session,
  ToolResultMessage,
  UserMessage,
} from '../../src/shared/protocol';
import {
  buildOllamaMessages,
  expandMentions,
  findMentions,
  getLatestSummary,
  IMAGE_NOT_LOADED_NOTE,
  IMAGE_OMITTED_CONTEXT_NOTE,
  IMAGE_OMITTED_NOTE,
  IMAGE_ROUTING_OFF_NOTE,
  IMAGE_UNAVAILABLE_NOTE,
  imageBearingMessages,
  INTERRUPTED_RESULT,
  messageImages,
  recentImageMessages,
} from '../../src/server/agent/messages';

let ws: string;

beforeAll(() => {
  ws = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-msg-'));
  fs.mkdirSync(path.join(ws, 'src', 'lib'), { recursive: true });
  fs.writeFileSync(path.join(ws, 'src', 'a.ts'), 'const a = 1;\r\nexport default a;\n');
  fs.writeFileSync(path.join(ws, 'src', 'b.ts'), '');
  fs.writeFileSync(path.join(ws, 'my file.txt'), 'spaced');
  fs.writeFileSync(path.join(ws, 'big.txt'), 'x'.repeat(210 * 1024));
  fs.writeFileSync(path.join(ws, 'bin.dat'), Buffer.from([1, 2, 0, 3]));
  fs.writeFileSync(path.join(path.dirname(ws), 'lc-outside-secret.txt'), 'secret');
});

afterAll(() => {
  fs.rmSync(ws, { recursive: true, force: true });
  fs.rmSync(path.join(path.dirname(ws), 'lc-outside-secret.txt'), { force: true });
});

const vision: ModelInfo = {
  name: 'qwen3-vl:latest',
  family: 'qwen3vl',
  parameterSize: '8.8B',
  quantization: 'Q4_K_M',
  sizeBytes: 1,
  contextLength: 262144,
  capabilities: { completion: true, tools: true, thinking: true, vision: true },
  isCloud: false,
  modifiedAt: '',
  supportedEfforts: ['off', 'low', 'medium', 'high'],
};
const noVision: ModelInfo = { ...vision, name: 'llama3.1:latest', capabilities: { ...vision.capabilities, vision: false } };

let n = 0;
const user = (content: string, extra: Partial<UserMessage> = {}): UserMessage => ({
  id: `u${++n}`,
  createdAt: n,
  role: 'user',
  content,
  ...extra,
});
const assistant = (content: string, extra: Partial<AssistantMessage> = {}): AssistantMessage => ({
  id: `a${++n}`,
  createdAt: n,
  role: 'assistant',
  content,
  thinking: '',
  toolCalls: [],
  model: 'm',
  complete: true,
  thinkingMs: null,
  durationMs: 1,
  usage: null,
  error: null,
  aborted: false,
  ...extra,
});
const tool = (toolCallId: string, content: string, toolName = 'read_file'): ToolResultMessage => ({
  id: `t${++n}`,
  createdAt: n,
  role: 'tool',
  toolCallId,
  toolName,
  content,
  status: 'ok',
  display: null,
  durationMs: 1,
});

function session(messages: ChatMessage[], extra: Partial<Session> = {}): Session {
  return {
    id: 's',
    mode: 'code',
    title: 't',
    createdAt: 0,
    updatedAt: 0,
    workspace: ws,
    settings: { model: 'm', effort: 'medium', contextWindow: 8192, temperature: null, permissionMode: 'default' },
    messages,
    todos: [],
    allowRules: [],
    lastUsage: null,
    ...extra,
  };
}

describe('buildOllamaMessages — native', () => {
  it('converts a tool-using conversation', () => {
    const msgs = buildOllamaMessages({
      session: session([
        user('read a'),
        assistant('Reading', { thinking: 'plan', toolCalls: [{ id: 'c1', name: 'read_file', arguments: { path: 'a' } }] }),
        tool('c1', 'contents'),
        assistant('Done'),
      ]),
      model: vision,
      protocol: 'native',
      systemPrompt: 'SYS',
    });
    expect(msgs).toEqual([
      { role: 'system', content: 'SYS' },
      { role: 'user', content: 'read a' },
      {
        role: 'assistant',
        content: 'Reading',
        thinking: 'plan',
        tool_calls: [{ id: 'c1', function: { name: 'read_file', arguments: { path: 'a' } } }],
      },
      { role: 'tool', tool_name: 'read_file', tool_call_id: 'c1', content: 'contents' },
      { role: 'assistant', content: 'Done' },
    ]);
  });

  it('only includes thinking after the latest user message', () => {
    const msgs = buildOllamaMessages({
      session: session([user('q1'), assistant('A1', { thinking: 'old' }), user('q2'), assistant('A2', { thinking: 'new', toolCalls: [{ id: 'c', name: 'x', arguments: {} }] }), tool('c', 'r', 'x')]),
      model: vision,
      protocol: 'native',
      systemPrompt: 'S',
    });
    expect(msgs[2]).toEqual({ role: 'assistant', content: 'A1' });
    expect(msgs[4].thinking).toBe('new');
  });

  it('skips summaries (and everything before them) and notices', () => {
    const summary = { id: 'sum', createdAt: 1, role: 'summary' as const, content: 'S', replacedCount: 4 };
    const messages: ChatMessage[] = [
      user('ancient'),
      summary,
      { id: 'n', createdAt: 2, role: 'notice', content: 'Context compacted', level: 'info' },
      user('now'),
    ];
    const msgs = buildOllamaMessages({ session: session(messages), model: vision, protocol: 'native', systemPrompt: 'S' });
    expect(msgs).toEqual([
      { role: 'system', content: 'S' },
      { role: 'user', content: 'now' },
    ]);
    expect(getLatestSummary(messages)?.content).toBe('S');
  });

  it('adds synthetic aborted results for orphan tool calls', () => {
    const msgs = buildOllamaMessages({
      session: session([
        user('go'),
        assistant('', { toolCalls: [{ id: 'c1', name: 'read_file', arguments: {} }, { id: 'c2', name: 'run_command', arguments: {} }] }),
        tool('c1', 'r1'),
        { id: 'n', createdAt: 1, role: 'notice', content: 'x', level: 'error' },
        user('again'),
      ]),
      model: vision,
      protocol: 'native',
      systemPrompt: 'S',
    });
    expect(msgs.slice(2)).toEqual([
      { role: 'assistant', content: '', tool_calls: [{ id: 'c1', function: { name: 'read_file', arguments: {} } }, { id: 'c2', function: { name: 'run_command', arguments: {} } }] },
      { role: 'tool', tool_name: 'read_file', tool_call_id: 'c1', content: 'r1' },
      { role: 'tool', tool_name: 'run_command', tool_call_id: 'c2', content: INTERRUPTED_RESULT },
      { role: 'user', content: 'again' },
    ]);
  });

  it('closes orphans at the end of the history too', () => {
    const msgs = buildOllamaMessages({
      session: session([user('go'), assistant('x', { toolCalls: [{ id: 'c9', name: 'glob', arguments: {} }] })]),
      model: vision,
      protocol: 'native',
      systemPrompt: 'S',
    });
    expect(msgs[msgs.length - 1]).toEqual({ role: 'tool', tool_name: 'glob', tool_call_id: 'c9', content: INTERRUPTED_RESULT });
  });

  it('turns tool results without a matching call into user text', () => {
    const msgs = buildOllamaMessages({ session: session([user('hi'), tool('zzz', 'stray')]), model: vision, protocol: 'native', systemPrompt: 'S' });
    expect(msgs).toHaveLength(2);
    expect(msgs[1].role).toBe('user');
    expect(msgs[1].content).toContain('<tool_result name="read_file" id="zzz">\nstray\n</tool_result>');
  });

  it('skips empty assistant messages and merges consecutive user messages', () => {
    const msgs = buildOllamaMessages({
      session: session([user('one'), assistant('', { error: 'boom' }), user('two')]),
      model: vision,
      protocol: 'native',
      systemPrompt: 'S',
      nudge: 'Continue.',
    });
    expect(msgs).toEqual([
      { role: 'system', content: 'S' },
      { role: 'user', content: 'one\n\ntwo\n\nContinue.' },
    ]);
  });

  it('sends images only to vision models', () => {
    const img = { name: 'a.png', mimeType: 'image/png', dataBase64: 'AAAA' };
    const withVision = buildOllamaMessages({ session: session([user('look', { images: [img] })]), model: vision, protocol: 'native', systemPrompt: 'S' });
    expect(withVision[1]).toEqual({ role: 'user', content: 'look', images: ['AAAA'] });
    const without = buildOllamaMessages({ session: session([user('look', { images: [img, img] })]), model: noVision, protocol: 'native', systemPrompt: 'S' });
    expect(without[1]).toEqual({ role: 'user', content: `look\n\n${IMAGE_OMITTED_NOTE}\n\n${IMAGE_OMITTED_NOTE}` });
  });
});

describe('buildOllamaMessages — image routing', () => {
  const ref = (id: string, source: ImageRef['source'] = 'browser'): ImageRef => ({
    id,
    url: `/api/images/${id}.png`,
    mimeType: 'image/png',
    width: 10,
    height: 10,
    source,
    origin: null,
  });
  const ids = ['img_0000000000000001', 'img_0000000000000002', 'img_0000000000000003', 'img_0000000000000004', 'img_0000000000000005'];
  const call = (id: string) => assistant('', { toolCalls: [{ id, name: 'take_screenshot', arguments: {} }] });
  const shot = (callId: string, refs: ImageRef[], extra: Partial<ToolResultMessage> = {}): ToolResultMessage => ({
    ...tool(callId, `shot ${callId}`, 'take_screenshot'),
    images: refs,
    ...extra,
  });
  const desc = (imageId: string, text: string) => ({ imageId, model: 'qwen3-vl:latest', text });

  it('finds image-bearing messages after the latest summary; only the last 3 are "recent"', () => {
    const summary = { id: 'sum', createdAt: 1, role: 'summary' as const, content: 'S', replacedCount: 2 };
    const messages: ChatMessage[] = [
      user('old', { imageRefs: [ref(ids[0], 'user')] }),
      summary,
      user('a', { images: [{ name: 'x.png', mimeType: 'image/png', dataBase64: 'INLINE' }, { name: 'y.png', mimeType: 'image/png', dataBase64: '' }] }),
      call('c1'),
      shot('c1', [ref(ids[1])]),
      call('c2'),
      shot('c2', []),
      user('b', { imageRefs: [ref(ids[2], 'user')] }),
      call('c3'),
      shot('c3', [ref(ids[3])]),
    ];
    expect(imageBearingMessages(messages).map((m) => m.id)).toEqual([messages[2].id, messages[4].id, messages[7].id, messages[9].id]);
    expect(recentImageMessages(messages).map((m) => m.id)).toEqual([messages[4].id, messages[7].id, messages[9].id]);
    expect(messageImages(messages[2])).toEqual([{ id: `${messages[2].id}#0`, ref: null, inlineData: 'INLINE' }]);
    expect(messageImages(messages[4])).toEqual([{ id: ids[1], ref: ref(ids[1]), inlineData: null }]);
  });

  it('attach: pixels only for the last 3 image-bearing messages; older ones use descriptions or a note', () => {
    const messages: ChatMessage[] = [
      user('go'),
      call('c1'),
      shot('c1', [ref(ids[0])], { imageDescriptions: [desc(ids[0], 'first page')] }),
      call('c2'),
      shot('c2', [ref(ids[1])]),
      call('c3'),
      shot('c3', [ref(ids[2])]),
      call('c4'),
      shot('c4', [ref(ids[3])], { imageDescriptions: [desc(ids[3], 'ignored while attached')] }),
      user('and this', { imageRefs: [ref(ids[4], 'user')] }),
    ];
    const data = new Map(ids.map((id, i) => [id, `B64_${i}`]));
    const msgs = buildOllamaMessages({ session: session(messages), model: vision, protocol: 'native', systemPrompt: 'S', images: { mode: 'attach', data } });
    const tools = msgs.filter((m) => m.role === 'tool');
    expect(tools[0]).toEqual({
      role: 'tool',
      tool_name: 'take_screenshot',
      tool_call_id: 'c1',
      content: 'shot c1\n\n[Image 1 — described by qwen3-vl:latest]\nfirst page',
    });
    expect(tools[1]).toEqual({ role: 'tool', tool_name: 'take_screenshot', tool_call_id: 'c2', content: `shot c2\n\n${IMAGE_OMITTED_CONTEXT_NOTE}` });
    expect(tools[2]).toEqual({ role: 'tool', tool_name: 'take_screenshot', tool_call_id: 'c3', content: 'shot c3', images: ['B64_2'] });
    expect(tools[3]).toEqual({ role: 'tool', tool_name: 'take_screenshot', tool_call_id: 'c4', content: 'shot c4', images: ['B64_3'] });
    expect(msgs[msgs.length - 1]).toEqual({ role: 'user', content: 'and this', images: ['B64_4'] });
  });

  it('attach: an unloadable recent image gets its description, the load error or a note', () => {
    const messages: ChatMessage[] = [
      user('look', { imageRefs: [ref(ids[0], 'user'), ref(ids[1], 'user'), ref(ids[2], 'user')], imageDescriptions: [desc(ids[1], 'a cat')] }),
    ];
    const msgs = buildOllamaMessages({
      session: session(messages),
      model: vision,
      protocol: 'native',
      systemPrompt: 'S',
      images: { mode: 'attach', data: new Map(), errors: new Map([[ids[0], 'the image file could not be loaded (gone)']]) },
    });
    expect(msgs[1]).toEqual({
      role: 'user',
      content: `look\n\n[Image 1 could not be viewed: the image file could not be loaded (gone)]\n\n[Image 2 — described by qwen3-vl:latest]\na cat\n\n${IMAGE_NOT_LOADED_NOTE}`,
    });
  });

  it('describe: numbered descriptions per message and explained failures, no pixels', () => {
    const messages: ChatMessage[] = [
      user('what is this', {
        imageRefs: [ref(ids[0], 'user'), ref(ids[1], 'user')],
        imageDescriptions: [desc(ids[1], 'second image text')],
      }),
      call('c1'),
      shot('c1', [ref(ids[2])], { imageDescriptions: [desc(ids[2], 'A form with an Add button')] }),
    ];
    const msgs = buildOllamaMessages({
      session: session(messages),
      model: noVision,
      protocol: 'native',
      systemPrompt: 'S',
      images: { mode: 'describe', errors: new Map([[ids[0], 'qwen3-vl:latest could not describe it (boom)']]) },
    });
    expect(msgs[1]).toEqual({
      role: 'user',
      content: 'what is this\n\n[Image 1 could not be viewed: qwen3-vl:latest could not describe it (boom)]\n\n[Image 2 — described by qwen3-vl:latest]\nsecond image text',
    });
    expect(msgs[3]).toEqual({
      role: 'tool',
      tool_name: 'take_screenshot',
      tool_call_id: 'c1',
      content: 'shot c1\n\n[Image 1 — described by qwen3-vl:latest]\nA form with an Add button',
    });
    expect(msgs.some((m) => m.images)).toBe(false);
  });

  it('none: the missing note unless a description is cached', () => {
    const messages: ChatMessage[] = [
      user('a', { imageRefs: [ref(ids[0], 'user')] }),
      user('b', { imageRefs: [ref(ids[1], 'user')], imageDescriptions: [desc(ids[1], 'cached')] }),
    ];
    const msgs = buildOllamaMessages({
      session: session(messages),
      model: noVision,
      protocol: 'native',
      systemPrompt: 'S',
      images: { mode: 'none', missingNote: IMAGE_UNAVAILABLE_NOTE },
    });
    expect(msgs[1].content).toBe(`a\n\n${IMAGE_UNAVAILABLE_NOTE}\n\nb\n\n[Image 1 — described by qwen3-vl:latest]\ncached`);
    const off = buildOllamaMessages({
      session: session([messages[0]]),
      model: noVision,
      protocol: 'native',
      systemPrompt: 'S',
      images: { mode: 'none', missingNote: IMAGE_ROUTING_OFF_NOTE },
    });
    expect(off[1].content).toBe(`a\n\n${IMAGE_ROUTING_OFF_NOTE}`);
  });

  it('text protocol and orphan results carry tool images on the user message', () => {
    const messages: ChatMessage[] = [user('go'), call('c1'), shot('c1', [ref(ids[0])]), shot('orphan', [ref(ids[1])])];
    const data = new Map([
      [ids[0], 'PIX0'],
      [ids[1], 'PIX1'],
    ]);
    const text = buildOllamaMessages({ session: session(messages), model: vision, protocol: 'text', systemPrompt: 'S', images: { mode: 'attach', data } });
    expect(text[3]).toEqual({
      role: 'user',
      content: '<tool_result name="take_screenshot" id="c1">\nshot c1\n</tool_result>\n\n<tool_result name="take_screenshot" id="orphan">\nshot orphan\n</tool_result>',
      images: ['PIX0', 'PIX1'],
    });
    const native = buildOllamaMessages({ session: session(messages), model: vision, protocol: 'native', systemPrompt: 'S', images: { mode: 'attach', data } });
    expect(native[3]).toEqual({ role: 'tool', tool_name: 'take_screenshot', tool_call_id: 'c1', content: 'shot c1', images: ['PIX0'] });
    expect(native[4]).toEqual({ role: 'user', content: '<tool_result name="take_screenshot" id="orphan">\nshot orphan\n</tool_result>', images: ['PIX1'] });
  });

  it('legacy inline images are attached directly and can be described by their synthetic id', () => {
    const u = user('legacy', { images: [{ name: 'a.png', mimeType: 'image/png', dataBase64: 'LEGACY' }] });
    const attached = buildOllamaMessages({ session: session([u]), model: vision, protocol: 'native', systemPrompt: 'S', images: { mode: 'attach', data: new Map() } });
    expect(attached[1]).toEqual({ role: 'user', content: 'legacy', images: ['LEGACY'] });
    u.imageDescriptions = [desc(`${u.id}#0`, 'an old screenshot')];
    const described = buildOllamaMessages({ session: session([u]), model: noVision, protocol: 'native', systemPrompt: 'S', images: { mode: 'describe' } });
    expect(described[1]).toEqual({ role: 'user', content: 'legacy\n\n[Image 1 — described by qwen3-vl:latest]\nan old screenshot' });
  });
});

describe('buildOllamaMessages — text protocol', () => {
  it('serializes tool calls into content and merges tool results into user messages', () => {
    const msgs = buildOllamaMessages({
      session: session([
        user('do it'),
        assistant('Checking.', {
          toolCalls: [
            { id: 'c1', name: 'read_file', arguments: { path: 'a' } },
            { id: 'c2', name: 'glob', arguments: { pattern: '*.ts' } },
          ],
        }),
        tool('c1', 'A'),
        tool('c2', 'B', 'glob'),
        assistant('Done.'),
      ]),
      model: noVision,
      protocol: 'text',
      systemPrompt: 'S',
    });
    expect(msgs).toEqual([
      { role: 'system', content: 'S' },
      { role: 'user', content: 'do it' },
      {
        role: 'assistant',
        content:
          'Checking.\n\n<tool_call>\n{"name":"read_file","arguments":{"path":"a"}}\n</tool_call>\n\n<tool_call>\n{"name":"glob","arguments":{"pattern":"*.ts"}}\n</tool_call>',
      },
      {
        role: 'user',
        content: '<tool_result name="read_file" id="c1">\nA\n</tool_result>\n\n<tool_result name="glob" id="c2">\nB\n</tool_result>',
      },
      { role: 'assistant', content: 'Done.' },
    ]);
  });

  it('adds synthetic results for orphans as text', () => {
    const msgs = buildOllamaMessages({
      session: session([user('go'), assistant('', { toolCalls: [{ id: 'c1', name: 'read_file', arguments: {} }] }), user('next')]),
      model: noVision,
      protocol: 'text',
      systemPrompt: 'S',
    });
    expect(msgs[3]).toEqual({
      role: 'user',
      content: `<tool_result name="read_file" id="c1">\n${INTERRUPTED_RESULT}\n</tool_result>\n\nnext`,
    });
  });
});

describe('@mentions', () => {
  it('finds plain and quoted mentions but not emails', () => {
    expect(findMentions('see @src/a.ts and @"my file.txt", mail me@example.com')).toEqual(['src/a.ts', 'my file.txt']);
    expect(findMentions('@first at start')).toEqual(['first']);
  });

  it('attaches numbered file contents, directory listings and quoted paths', () => {
    const out = expandMentions('Look at @src/a.ts, @src and @"my file.txt"', ws);
    expect(out.startsWith('Look at @src/a.ts, @src and @"my file.txt"\n\n')).toBe(true);
    expect(out).toContain('<file path="src/a.ts">\n     1\tconst a = 1;\n     2\texport default a;\n</file>');
    expect(out).toContain('<directory path="src/">\nlib/\na.ts\nb.ts\n</directory>');
    expect(out).toContain('<file path="my file.txt">\n     1\tspaced\n</file>');
  });

  it('ignores missing paths, paths outside the workspace and duplicates', () => {
    expect(expandMentions('install @types/node', ws)).toBe('install @types/node');
    expect(expandMentions('read @../lc-outside-secret.txt', ws)).toBe('read @../lc-outside-secret.txt');
    const dup = expandMentions('@src/b.ts @src/b.ts', ws);
    expect(dup.match(/<file path="src\/b.ts">/g)).toHaveLength(1);
    expect(dup).toContain('(file is empty)');
  });

  it('describes large and binary files instead of inlining them', () => {
    expect(expandMentions('@big.txt', ws)).toContain('too large to attach');
    expect(expandMentions('@bin.dat', ws)).toContain('binary file');
  });

  it('expands mentions only for the model in code mode; the stored message is unchanged', () => {
    const u = user('explain @src/a.ts');
    const s = session([u]);
    const msgs = buildOllamaMessages({ session: s, model: vision, protocol: 'native', systemPrompt: 'S' });
    expect(msgs[1].content).toContain('<file path="src/a.ts">');
    expect(u.content).toBe('explain @src/a.ts');
    const chat = buildOllamaMessages({ session: session([user('explain @src/a.ts')], { mode: 'chat' }), model: vision, protocol: 'none', systemPrompt: 'S' });
    expect(chat[1].content).toBe('explain @src/a.ts');
  });
});
