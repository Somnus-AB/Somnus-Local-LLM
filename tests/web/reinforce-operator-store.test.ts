import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { AssistantMessage, ChatMessage, ServerEvent, Session, UserMessage } from '../../src/shared/protocol';
import type { RunThreadEntry } from '../../src/shared/reinforceThread';
import { goalRun } from './reinforce-fixtures';

const reinforceApiMock = vi.hoisted(() => ({
  list: vi.fn(),
  create: vi.fn(),
  get: vi.fn(),
  update: vi.fn(),
  action: vi.fn(),
  restore: vi.fn(),
  remove: vi.fn(),
  suggest: vi.fn(),
  getSession: vi.fn(),
  draft: vi.fn(),
  sendMessage: vi.fn(),
  applyPatch: vi.fn(),
  dismissPatch: vi.fn(),
  stopOperator: vi.fn(),
  environmentAction: vi.fn(),
  environmentLogs: vi.fn(),
}));

const socketMock = vi.hoisted(() => ({
  connect: vi.fn(),
  send: vi.fn(),
  onEvent: vi.fn(() => () => {}),
  onStatus: vi.fn(() => () => {}),
  isConnected: vi.fn(() => true),
}));

vi.mock('../../src/web/api/rest', () => {
  class ApiError extends Error {
    status: number;
    constructor(message: string, status: number) {
      super(message);
      this.status = status;
    }
  }
  return { api: { browse: vi.fn() }, request: vi.fn(), ApiError };
});
vi.mock('../../src/web/api/ws', () => ({ socket: socketMock }));
vi.mock('../../src/web/api/reinforceApi', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../src/web/api/reinforceApi')>();
  return { ...actual, reinforceApi: reinforceApiMock };
});

type OperatorModule = typeof import('../../src/web/components/reinforce/chat/operatorSession');
type ReinforceModule = typeof import('../../src/web/state/reinforceStore');
type AppModule = typeof import('../../src/web/state/store');

let op: OperatorModule;
let rf: ReinforceModule;
let app: AppModule;

function flush(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

function user(id: string): UserMessage {
  return { id, createdAt: 1, role: 'user', content: 'hi' };
}

function assistant(id: string, content = ''): AssistantMessage {
  return {
    id,
    createdAt: 1,
    role: 'assistant',
    content,
    thinking: '',
    toolCalls: [],
    model: 'm',
    complete: false,
    thinkingMs: null,
    durationMs: null,
    usage: null,
    error: null,
    aborted: false,
  };
}

function session(messages: ChatMessage[], id = 'sess_op'): Session {
  return {
    id,
    mode: 'code',
    title: 'Operator',
    createdAt: 1,
    updatedAt: 1,
    workspace: null,
    settings: {} as Session['settings'],
    messages,
    todos: [],
    allowRules: [],
    lastUsage: null,
    origin: { kind: 'reinforce_operator', runId: 'run_goal' },
  };
}

function content(id = 'sess_op', index = 1): string {
  const m = op.useOperatorSession.getState().sessions[id]?.messages[index];
  return m && m.role === 'assistant' ? m.content : '';
}

beforeEach(async () => {
  vi.resetModules();
  for (const fn of Object.values(reinforceApiMock)) fn.mockReset();
  socketMock.send.mockClear();
  socketMock.onEvent.mockClear();
  app = await import('../../src/web/state/store');
  rf = await import('../../src/web/state/reinforceStore');
  op = await import('../../src/web/components/reinforce/chat/operatorSession');
  op.resetOperatorSessionsForTests();
  rf.resetReinforceStoreForTests();
  app.useApp.setState({ initialized: true, section: 'chat', mode: 'chat' });
});

describe('operator session store', () => {
  it('loads a retained session, subscribes and follows its events', async () => {
    reinforceApiMock.getSession.mockResolvedValue(session([user('u1'), assistant('a1', 'He')]));
    const release = op.useOperatorSession.getState().retain('sess_op');
    expect(socketMock.send).toHaveBeenCalledWith({ type: 'subscribe', sessionId: 'sess_op' });
    expect(socketMock.onEvent).toHaveBeenCalledTimes(1);
    await flush();
    expect(content()).toBe('He');

    const before = op.useOperatorSession.getState().sessions.sess_op;
    op.handleOperatorEvent({ type: 'message_delta', sessionId: 'sess_op', messageId: 'a1', content: 'llo' });
    const after = op.useOperatorSession.getState().sessions.sess_op;
    expect(after).not.toBe(before);
    expect(after.messages[0]).toBe(before.messages[0]);
    expect(content()).toBe('Hello');

    op.handleOperatorEvent({ type: 'message_added', sessionId: 'sess_op', message: assistant('a2', 'next') });
    expect(op.useOperatorSession.getState().sessions.sess_op.messages).toHaveLength(3);

    release();
    expect(op.useOperatorSession.getState().sessions.sess_op).toBeUndefined();
  });

  it('ignores events of sessions it does not retain', async () => {
    reinforceApiMock.getSession.mockResolvedValue(session([user('u1'), assistant('a1', 'x')]));
    op.useOperatorSession.getState().retain('sess_op');
    await flush();
    const before = op.useOperatorSession.getState();
    const events: ServerEvent[] = [
      { type: 'message_delta', sessionId: 'sess_builder', messageId: 'a1', content: 'y' },
      { type: 'message_added', sessionId: 'sess_builder', message: user('u2') },
      { type: 'reinforce_deleted', runId: 'run_goal' },
    ];
    for (const e of events) op.handleOperatorEvent(e);
    expect(op.useOperatorSession.getState()).toBe(before);
  });

  it('buffers events while loading (deltas dropped) and caps what it keeps', async () => {
    let resolve!: (s: Session) => void;
    reinforceApiMock.getSession.mockReturnValue(new Promise<Session>((r) => (resolve = r)));
    op.useOperatorSession.getState().retain('sess_op');
    op.handleOperatorEvent({ type: 'message_delta', sessionId: 'sess_op', messageId: 'a1', content: 'lost' });
    op.handleOperatorEvent({ type: 'message_added', sessionId: 'sess_op', message: assistant('a2', 'kept') });
    resolve(session([user('u1'), assistant('a1', 'x')]));
    await flush();
    const loaded = op.useOperatorSession.getState().sessions.sess_op;
    expect(loaded.messages.map((m) => m.id)).toEqual(['u1', 'a1', 'a2']);
    expect(content('sess_op', 1)).toBe('x');

    const { OPERATOR_MESSAGE_CAP } = await import('../../src/web/components/reinforce/chat/operatorLogic');
    for (let i = 0; i < OPERATOR_MESSAGE_CAP + 5; i++) {
      op.handleOperatorEvent({ type: 'message_added', sessionId: 'sess_op', message: assistant(`n${i}`, '') });
    }
    const capped = op.useOperatorSession.getState().sessions.sess_op.messages;
    expect(capped).toHaveLength(OPERATOR_MESSAGE_CAP);
    expect(capped[capped.length - 1].id).toBe(`n${OPERATOR_MESSAGE_CAP + 4}`);
  });

  it('records load errors and a deleted session', async () => {
    reinforceApiMock.getSession.mockRejectedValue(Object.assign(new Error('nope'), { status: 404 }));
    op.useOperatorSession.getState().retain('sess_op');
    await flush();
    expect(op.useOperatorSession.getState().errors.sess_op).toBe('The operator session no longer exists.');

    reinforceApiMock.getSession.mockResolvedValue(session([]));
    await op.useOperatorSession.getState().reload('sess_op');
    expect(op.useOperatorSession.getState().sessions.sess_op).toBeDefined();
    op.handleOperatorEvent({ type: 'session_deleted', sessionId: 'sess_op' });
    expect(op.useOperatorSession.getState().sessions.sess_op).toBeUndefined();
    expect(op.useOperatorSession.getState().errors.sess_op).toMatch(/deleted/);
  });
});

describe('reinforce store: operator stop and environment actions', () => {
  const running: RunThreadEntry[] = [
    { id: 'm1', at: 1, kind: 'user', text: 'start the desk', appliedAt: null, appliedIn: null },
    { id: 'op1', at: 2, kind: 'operator_turn', sessionId: 'sess_op', userMessageId: 'u1', status: 'running' },
  ];

  it('STOP marks the operator as stopping until the turn is no longer running', async () => {
    rf.handleReinforceEvent({ type: 'reinforce_updated', run: goalRun({ thread: running, operatorSessionId: 'sess_op' }) });
    reinforceApiMock.stopOperator.mockResolvedValue(goalRun({ updatedAt: 11, thread: running, operatorSessionId: 'sess_op' }));
    expect(await rf.useReinforce.getState().stopOperator('run_goal')).toBe(true);
    expect(reinforceApiMock.stopOperator).toHaveBeenCalledWith('run_goal');
    expect(rf.useReinforce.getState().operatorStopping.run_goal).toBe(true);

    const aborted: RunThreadEntry[] = [running[0], { ...(running[1] as Extract<RunThreadEntry, { kind: 'operator_turn' }>), status: 'aborted' }];
    rf.handleReinforceEvent({ type: 'reinforce_updated', run: goalRun({ updatedAt: 12, thread: aborted, operatorSessionId: 'sess_op' }) });
    expect(rf.useReinforce.getState().operatorStopping.run_goal).toBeUndefined();
  });

  it('a failed STOP clears the flag and tells the user', async () => {
    rf.handleReinforceEvent({ type: 'reinforce_updated', run: goalRun({ thread: running }) });
    reinforceApiMock.stopOperator.mockRejectedValue(new Error('boom'));
    expect(await rf.useReinforce.getState().stopOperator('run_goal')).toBe(false);
    expect(rf.useReinforce.getState().operatorStopping.run_goal).toBeUndefined();
    expect(app.useApp.getState().toasts.some((t) => t.message.includes('boom'))).toBe(true);
  });

  it('environment actions track busy state per process and apply the returned run', async () => {
    rf.handleReinforceEvent({ type: 'reinforce_updated', run: goalRun() });
    let resolve!: (run: ReturnType<typeof goalRun>) => void;
    reinforceApiMock.environmentAction.mockReturnValue(new Promise((r) => (resolve = r)));
    const pending = rf.useReinforce.getState().environmentAction('run_goal', 'restart', 'env_desk');
    expect(reinforceApiMock.environmentAction).toHaveBeenCalledWith('run_goal', 'restart', 'env_desk');
    expect(rf.useReinforce.getState().envBusy[rf.envBusyKey('run_goal', 'env_desk')]).toBe('restart');
    expect(await rf.useReinforce.getState().environmentAction('run_goal', 'stop', 'env_desk')).toBe(false);

    resolve(
      goalRun({
        updatedAt: 20,
        environment: [
          { id: 'env_desk', processId: 'p1', pid: 7, status: 'restarting', restarts: 1, lastStartedAt: 1, lastExitCode: null, error: null, external: false },
        ],
      }),
    );
    expect(await pending).toBe(true);
    expect(rf.useReinforce.getState().envBusy).toEqual({});
    expect(rf.useReinforce.getState().runs.run_goal.environment?.[0].status).toBe('restarting');
  });

  it('the CONSOLES panel tab can be opened like the others', () => {
    rf.useReinforce.getState().openPanel('consoles');
    expect(rf.useReinforce.getState().panel).toEqual({ open: true, tab: 'consoles' });
    rf.useReinforce.getState().setPanel({ tab: 'learnings' });
    expect(rf.useReinforce.getState().panel.tab).toBe('learnings');
  });
});
