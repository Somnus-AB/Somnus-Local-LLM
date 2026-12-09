import { describe, expect, it } from 'vitest';
import type {
  AssistantMessage,
  ChatMessage,
  NoticeMessage,
  SummaryMessage,
  ToolResultMessage,
  UserMessage,
} from '../../src/shared/protocol';
import {
  buildRenderItems,
  liveTurnIndex,
  sameEntries,
  turnDurationMs,
  turnText,
} from '../../src/web/components/messages/grouping';

const user = (id: string, content = 'hi'): UserMessage => ({ id, createdAt: 0, role: 'user', content });

const assistant = (id: string, callIds: string[] = [], extra: Partial<AssistantMessage> = {}): AssistantMessage => ({
  id,
  createdAt: 0,
  role: 'assistant',
  content: '',
  thinking: '',
  toolCalls: callIds.map((c) => ({ id: c, name: 'read_file', arguments: { path: 'a.ts' } })),
  model: 'qwen3.6:latest',
  complete: true,
  thinkingMs: null,
  durationMs: 100,
  usage: null,
  error: null,
  aborted: false,
  ...extra,
});

const tool = (id: string, callId: string, status: ToolResultMessage['status'] = 'ok'): ToolResultMessage => ({
  id,
  createdAt: 0,
  role: 'tool',
  toolCallId: callId,
  toolName: 'read_file',
  content: 'x',
  status,
  display: null,
  durationMs: 5,
});

const notice = (id: string): NoticeMessage => ({ id, createdAt: 0, role: 'notice', content: 'n', level: 'info' });
const summary = (id: string): SummaryMessage => ({ id, createdAt: 0, role: 'summary', content: 's', replacedCount: 4 });

describe('buildRenderItems', () => {
  it('pairs tool results with their calls inside one assistant turn', () => {
    const a1 = assistant('a1', ['c1', 'c2']);
    const t1 = tool('t1', 'c1');
    const t2 = tool('t2', 'c2');
    const a2 = assistant('a2', [], { content: 'done' });
    const items = buildRenderItems([user('u1'), a1, t1, t2, a2, user('u2')]);
    expect(items.map((i) => i.kind)).toEqual(['user', 'turn', 'user']);
    const turn = items[1];
    if (turn.kind !== 'turn') throw new Error('expected turn');
    expect(turn.key).toBe('a1');
    expect(turn.entries).toEqual([
      { kind: 'assistant', message: a1, results: [t1, t2] },
      { kind: 'assistant', message: a2, results: [] },
    ]);
  });

  it('leaves unresolved calls as null results', () => {
    const items = buildRenderItems([user('u'), assistant('a', ['c1', 'c2']), tool('t1', 'c1')]);
    const turn = items[1];
    if (turn.kind !== 'turn') throw new Error('expected turn');
    const entry = turn.entries[0];
    expect(entry.kind === 'assistant' && entry.results.map((r) => r?.id ?? null)).toEqual(['t1', null]);
  });

  it('shows results without a matching call as orphans', () => {
    const orphan = tool('t9', 'missing');
    const items = buildRenderItems([orphan, user('u'), assistant('a', ['c1']), tool('t1', 'c1'), tool('t1b', 'c1')]);
    expect(items.map((i) => i.kind)).toEqual(['turn', 'user', 'turn']);
    const first = items[0];
    if (first.kind !== 'turn') throw new Error('expected turn');
    expect(first.key).toBe('t9');
    expect(first.entries).toEqual([{ kind: 'orphan', result: orphan }]);
    const last = items[2];
    if (last.kind !== 'turn') throw new Error('expected turn');
    // duplicate result for c1 is kept visible as an orphan
    expect(last.entries.map((e) => (e.kind === 'orphan' ? e.result.id : e.message.id))).toEqual(['a', 't1b']);
  });

  it('notices and summaries are standalone rows that close the turn', () => {
    const items = buildRenderItems([summary('s'), user('u'), assistant('a1'), notice('n'), assistant('a2')]);
    expect(items.map((i) => `${i.kind}:${i.key}`)).toEqual(['summary:s', 'user:u', 'turn:a1', 'notice:n', 'turn:a2']);
  });

  it('hides an error notice that repeats the assistant error, keeps different ones', () => {
    const failed = assistant('a', [], { error: "Can't reach Ollama. Is it running?" });
    const dup: NoticeMessage = { id: 'n1', createdAt: 0, role: 'notice', content: "Can't reach Ollama. Is it running?", level: 'error' };
    const other: NoticeMessage = { ...dup, id: 'n2', content: 'Model ran out of memory. Try a smaller context.' };
    expect(buildRenderItems([user('u'), failed, dup]).map((i) => i.kind)).toEqual(['user', 'turn']);
    expect(buildRenderItems([user('u'), failed, other]).map((i) => i.kind)).toEqual(['user', 'turn', 'notice']);
    expect(buildRenderItems([user('u'), failed, { ...dup, level: 'warning' }]).map((i) => i.kind)).toEqual(['user', 'turn', 'notice']);
  });

  it('pairs a result even when it precedes its call (corrupt order)', () => {
    const t = tool('t1', 'c1');
    const items = buildRenderItems([user('u'), t, assistant('a', ['c1'])]);
    expect(items.map((i) => i.kind)).toEqual(['user', 'turn']);
    const turn = items[1];
    if (turn.kind !== 'turn') throw new Error('expected turn');
    expect(turn.entries).toHaveLength(1);
    expect(turn.entries[0].kind === 'assistant' && turn.entries[0].results[0]).toBe(t);
  });
});

describe('turn helpers', () => {
  const messages: ChatMessage[] = [
    user('u'),
    assistant('a1', ['c1'], { content: 'Looking.' }),
    tool('t1', 'c1'),
    assistant('a2', [], { content: 'All good.' }),
  ];

  it('liveTurnIndex only points at a turn after the last user message', () => {
    const items = buildRenderItems(messages);
    expect(liveTurnIndex(items, true)).toBe(1);
    expect(liveTurnIndex(items, false)).toBe(-1);
    expect(liveTurnIndex(buildRenderItems([...messages, user('u2')]), true)).toBe(-1);
  });

  it('sameEntries compares by message identity', () => {
    const a = buildRenderItems(messages)[1];
    const b = buildRenderItems([...messages])[1];
    if (a.kind !== 'turn' || b.kind !== 'turn') throw new Error('expected turns');
    expect(a.entries).not.toBe(b.entries);
    expect(sameEntries(a.entries, b.entries)).toBe(true);
    const changed = buildRenderItems([...messages.slice(0, 3), assistant('a2', [], { content: 'All good!' })])[1];
    if (changed.kind !== 'turn') throw new Error('expected turn');
    expect(sameEntries(a.entries, changed.entries)).toBe(false);
  });

  it('computes turn text and duration', () => {
    const turn = buildRenderItems(messages)[1];
    if (turn.kind !== 'turn') throw new Error('expected turn');
    expect(turnText(turn.entries)).toBe('Looking.\n\nAll good.');
    expect(turnDurationMs(turn.entries)).toBe(205);
  });
});
