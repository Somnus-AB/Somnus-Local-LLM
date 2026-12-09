import { describe, expect, it } from 'vitest';
import type { AssistantMessage, ChatMessage, Session, ToolResultMessage, UserMessage } from '../../src/shared/protocol';
import type { RunThreadEntry } from '../../src/shared/reinforceThread';
import {
  TRUNCATED_MARK,
  activeOperatorTurn,
  applyOperatorEvent,
  capOperatorSession,
  groupOperatorTurns,
  operatorTurnOutcome,
  sliceOperatorTurn,
  type OperatorTurnEntry,
} from '../../src/web/components/reinforce/chat/operatorLogic';
import { buildChatItems } from '../../src/web/components/reinforce/chat/threadLogic';
import { goalRun } from './reinforce-fixtures';

export function user(id: string, content = 'hi'): UserMessage {
  return { id, createdAt: 1, role: 'user', content };
}

export function assistant(id: string, content = '', patch: Partial<AssistantMessage> = {}): AssistantMessage {
  return {
    id,
    createdAt: 1,
    role: 'assistant',
    content,
    thinking: '',
    toolCalls: [],
    model: 'qwen3.6:latest',
    complete: true,
    thinkingMs: null,
    durationMs: null,
    usage: null,
    error: null,
    aborted: false,
    ...patch,
  };
}

function tool(id: string, toolCallId: string, content = 'ok'): ToolResultMessage {
  return { id, createdAt: 1, role: 'tool', toolCallId, toolName: 'run_command', content, status: 'ok', display: null, durationMs: 5 };
}

export function session(messages: ChatMessage[] = [], id = 'sess_op'): Session {
  return {
    id,
    mode: 'code',
    title: 'Operator',
    createdAt: 1,
    updatedAt: 1,
    workspace: 'C:\\work\\todo',
    settings: {} as Session['settings'],
    messages,
    todos: [],
    allowRules: [],
    lastUsage: null,
    origin: { kind: 'reinforce_operator', runId: 'run_goal' },
  };
}

function turn(id: string, userMessageId: string, status: OperatorTurnEntry['status'] = 'done', at = 100): OperatorTurnEntry {
  return { id, at, kind: 'operator_turn', sessionId: 'sess_op', userMessageId, status };
}

const transcript: ChatMessage[] = [
  user('u1', 'start the desk\n\n# Run brief …'),
  assistant('a1', '', { toolCalls: [{ id: 'c1', name: 'run_environment', arguments: { action: 'start' } }] }),
  tool('t1', 'c1'),
  assistant('a2', 'Started the desk.'),
  user('u2', 'restart it'),
  assistant('a3', 'Restarting…', { complete: false }),
];

describe('operator turn slicing', () => {
  it('takes the messages after the turn user message up to the next user message, never the user message', () => {
    const first = sliceOperatorTurn(transcript, 'u1');
    expect(first.found).toBe(true);
    expect(first.messages.map((m) => m.id)).toEqual(['a1', 't1', 'a2']);
    const second = sliceOperatorTurn(transcript, 'u2');
    expect(second.messages.map((m) => m.id)).toEqual(['a3']);
  });

  it('reports turns whose user message is not (or no longer) loaded', () => {
    expect(sliceOperatorTurn(transcript, 'missing')).toEqual({ found: false, messages: [] });
    expect(sliceOperatorTurn([user('u9')], 'u9')).toEqual({ found: true, messages: [] });
  });

  it('groups every operator_turn entry', () => {
    const groups = groupOperatorTurns(transcript, [turn('e1', 'u1'), turn('e2', 'u2', 'running'), turn('e3', 'gone')]);
    expect(groups.get('e1')?.messages).toHaveLength(3);
    expect(groups.get('e2')?.messages.map((m) => m.id)).toEqual(['a3']);
    expect(groups.get('e3')?.found).toBe(false);
  });

  it('finds the running turn only when it is the newest operator turn', () => {
    const running: RunThreadEntry[] = [turn('e1', 'u1'), turn('e2', 'u2', 'running')];
    expect(activeOperatorTurn(goalRun({ thread: running }))?.id).toBe('e2');
    expect(activeOperatorTurn(goalRun({ thread: [turn('e2', 'u2', 'running'), turn('e3', 'u3', 'aborted')] }))).toBeNull();
    expect(activeOperatorTurn(goalRun({ thread: undefined }))).toBeNull();
  });

  it('turn outcome chips', () => {
    expect(operatorTurnOutcome('done')).toBeNull();
    expect(operatorTurnOutcome('running')).toBeNull();
    expect(operatorTurnOutcome('error')).toEqual({ label: 'Error', tone: 'danger' });
    expect(operatorTurnOutcome('aborted')).toEqual({ label: 'Stopped', tone: 'warning' });
  });

  it('the run chat renders operator_turn entries between user bubbles and events', () => {
    const thread: RunThreadEntry[] = [
      { id: 'ev1', at: 1, kind: 'event', event: 'created', text: 'Run created' },
      { id: 'm1', at: 2, kind: 'user', text: 'start the desk', appliedAt: null, appliedIn: null },
      turn('op1', 'u1', 'running', 3),
      { id: 'ev2', at: 4, kind: 'event', event: 'started', text: 'Started' },
    ];
    const items = buildChatItems(goalRun({ thread, iterations: [] }));
    expect(items.map((i) => i.kind)).toEqual(['event', 'user', 'operator', 'event']);
    const op = items[2];
    expect(op.kind === 'operator' && op.entry.userMessageId).toBe('u1');
  });
});

describe('operator session reducer', () => {
  const caps = { messages: 4, text: 10 };

  it('appends deltas immutably', () => {
    const s = session([user('u1'), assistant('a1', 'He', { complete: false })]);
    const next = applyOperatorEvent(s, { type: 'message_delta', sessionId: 'sess_op', messageId: 'a1', content: 'llo', thinking: 'hm' }, caps);
    expect(next).not.toBe(s);
    expect(next.messages[0]).toBe(s.messages[0]);
    const a1 = next.messages[1] as AssistantMessage;
    expect(a1.content).toBe('Hello');
    expect(a1.thinking).toBe('hm');
    expect((s.messages[1] as AssistantMessage).content).toBe('He');
  });

  it('ignores events of other sessions and unrelated events', () => {
    const s = session([assistant('a1', 'x')]);
    expect(applyOperatorEvent(s, { type: 'message_delta', sessionId: 'other', messageId: 'a1', content: 'y' }, caps)).toBe(s);
    expect(applyOperatorEvent(s, { type: 'message_added', sessionId: 'other', message: user('u5') }, caps)).toBe(s);
    expect(applyOperatorEvent(s, { type: 'pong' }, caps)).toBe(s);
    expect(applyOperatorEvent(s, { type: 'message_delta', sessionId: 'sess_op', messageId: 'nope', content: 'y' }, caps)).toBe(s);
  });

  it('caps the text of streaming messages and stops growing past the cap', () => {
    const s = session([assistant('a1', 'abcdefgh', { complete: false })]);
    const grown = applyOperatorEvent(s, { type: 'message_delta', sessionId: 'sess_op', messageId: 'a1', content: 'xyz' }, caps);
    expect((grown.messages[0] as AssistantMessage).content).toBe(`abcdefghxy${TRUNCATED_MARK}`);
    const again = applyOperatorEvent(grown, { type: 'message_delta', sessionId: 'sess_op', messageId: 'a1', content: 'more' }, caps);
    expect(again).toBe(grown);
    const updated = applyOperatorEvent(
      grown,
      { type: 'message_updated', sessionId: 'sess_op', message: assistant('a1', '0123456789ABC') },
      caps,
    );
    expect((updated.messages[0] as AssistantMessage).content).toBe(`0123456789${TRUNCATED_MARK}`);
  });

  it('keeps only the newest messages', () => {
    let s = session([]);
    for (let i = 1; i <= 6; i++) {
      s = applyOperatorEvent(s, { type: 'message_added', sessionId: 'sess_op', message: assistant(`a${i}`, 'ok') }, caps);
    }
    expect(s.messages.map((m) => m.id)).toEqual(['a3', 'a4', 'a5', 'a6']);
    const replaced = applyOperatorEvent(
      s,
      { type: 'messages_replaced', sessionId: 'sess_op', messages: [tool('t1', 'c1', 'x'.repeat(50)), user('u1'), user('u2'), user('u3'), user('u4')] },
      caps,
    );
    expect(replaced.messages.map((m) => m.id)).toEqual(['u1', 'u2', 'u3', 'u4']);
  });

  it('caps a freshly loaded session and keeps it when nothing needs capping', () => {
    const small = session([user('u1'), assistant('a1', 'ok')]);
    expect(capOperatorSession(small, caps)).toBe(small);
    const big = session([user('u1'), assistant('a1', 'x'.repeat(20)), user('u2'), user('u3'), user('u4')]);
    const capped = capOperatorSession(big, caps);
    expect(capped.messages.map((m) => m.id)).toEqual(['a1', 'u2', 'u3', 'u4']);
    expect((capped.messages[0] as AssistantMessage).content.startsWith('xxxxxxxxxx\n')).toBe(true);
  });
});
