import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type {
  AssistantMessage,
  GlobalSettings,
  ModelInfo,
  Session,
  SessionRuntimeState,
  UserMessage,
} from '../../src/shared/protocol';

const apiMock = vi.hoisted(() => ({
  status: vi.fn(),
  models: vi.fn(),
  getSettings: vi.fn(),
  putSettings: vi.fn(),
  listSessions: vi.fn(),
  createSession: vi.fn(),
  getSession: vi.fn(),
  updateSession: vi.fn(),
  deleteSession: vi.fn(),
  clearSession: vi.fn(),
  compactSession: vi.fn(),
  getSessionState: vi.fn(),
  browse: vi.fn(),
  suggestFiles: vi.fn(),
  processes: vi.fn(),
  processOutput: vi.fn(),
  stopProcess: vi.fn(),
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
  return { api: apiMock, ApiError };
});
vi.mock('../../src/web/api/ws', () => ({ socket: socketMock }));

type StoreModule = typeof import('../../src/web/state/store');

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
  recentWorkspaces: ['C:\\work\\alpha'],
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

function model(name: string, patch: Partial<ModelInfo> = {}): ModelInfo {
  return {
    name,
    family: 'qwen',
    parameterSize: '8B',
    quantization: 'Q4_K_M',
    sizeBytes: 5e9,
    contextLength: 262144,
    capabilities: { completion: true, tools: true, thinking: true, vision: false },
    isCloud: false,
    modifiedAt: '2026-01-01T00:00:00Z',
    supportedEfforts: ['off', 'low', 'medium', 'high'],
    ...patch,
  };
}

const MODELS: ModelInfo[] = [
  model('deepseek-r1:8b', {
    capabilities: { completion: true, tools: false, thinking: true, vision: false },
  }),
  model('gpt-oss:latest', { family: 'gptoss', contextLength: 131072, supportedEfforts: ['low', 'medium', 'high'] }),
  model('llama3.1:latest', {
    contextLength: 8192,
    capabilities: { completion: true, tools: true, thinking: false, vision: false },
    supportedEfforts: [],
  }),
  model('qwen3.6:latest'),
];

function session(id: string, patch: Partial<Session> = {}): Session {
  return {
    id,
    mode: 'code',
    title: 'New session',
    createdAt: 1000,
    updatedAt: 1000,
    workspace: 'C:\\work\\alpha',
    settings: { model: 'qwen3.6:latest', effort: 'medium', contextWindow: 32768, temperature: null, permissionMode: 'default' },
    messages: [],
    todos: [],
    allowRules: [],
    lastUsage: null,
    ...patch,
  };
}

function assistant(id: string, patch: Partial<AssistantMessage> = {}): AssistantMessage {
  return {
    id,
    role: 'assistant',
    createdAt: 2000,
    content: '',
    thinking: '',
    toolCalls: [],
    model: 'qwen3.6:latest',
    complete: false,
    thinkingMs: null,
    durationMs: null,
    usage: null,
    error: null,
    aborted: false,
    ...patch,
  };
}

function user(id: string, content: string): UserMessage {
  return { id, role: 'user', createdAt: 1500, content };
}

function running(sessionId: string, patch: Partial<SessionRuntimeState> = {}): SessionRuntimeState {
  return {
    sessionId,
    running: true,
    status: 'generating',
    statusDetail: null,
    pendingPermission: null,
    pendingQuestion: null,
    startedAt: 1000,
    ...patch,
  };
}

let store: StoreModule;

async function loadStore(): Promise<StoreModule> {
  vi.resetModules();
  const mod = await import('../../src/web/state/store');
  mod.useApp.setState({
    initialized: true,
    settings: SETTINGS,
    models: MODELS,
    drafts: {
      chat: mod.buildDraft('chat', SETTINGS, MODELS),
      code: mod.buildDraft('code', SETTINGS, MODELS),
    },
  });
  return mod;
}

function flush(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

beforeEach(async () => {
  for (const fn of Object.values(apiMock)) fn.mockReset();
  socketMock.send.mockReset();
  store = await loadStore();
});

describe('pure helpers', () => {
  it('picks qwen3.6 by default and honors configured defaults', () => {
    expect(store.pickDefaultModel('code', SETTINGS, MODELS)).toBe('qwen3.6:latest');
    expect(store.pickDefaultModel('chat', SETTINGS, MODELS)).toBe('qwen3.6:latest');
    expect(store.pickDefaultModel('code', { ...SETTINGS, defaultCodeModel: 'gpt-oss:latest' }, MODELS)).toBe(
      'gpt-oss:latest',
    );
    const noQwen = MODELS.filter((m) => m.name !== 'qwen3.6:latest');
    // tools-capable, non-cloud, larger context preferred
    expect(store.pickDefaultModel('code', SETTINGS, noQwen)).toBe('gpt-oss:latest');
    expect(store.pickDefaultModel('code', { ...SETTINGS, defaultCodeModel: 'gone:latest' }, noQwen)).toBe(
      'gpt-oss:latest',
    );
    expect(store.pickDefaultModel('code', SETTINGS, [])).toBe('');
  });

  it('never picks a paid API-key model unless it is the configured default', () => {
    const paid = { ...MODELS[0], name: '@anthropic/claude-x', isCloud: true };
    expect(store.pickDefaultModel('code', SETTINGS, [paid])).toBe('');
    expect(store.pickDefaultModel('chat', SETTINGS, [paid, ...MODELS])).toBe('qwen3.6:latest');
    expect(store.pickDefaultModel('chat', { ...SETTINGS, defaultChatModel: '@anthropic/claude-x' }, [paid, ...MODELS])).toBe('@anthropic/claude-x');
  });

  it('without a configured default the pick must fit the GPU at the context window (weights + KV cache + overhead)', () => {
    const GB = 1024 ** 3;
    // the user's machine: 20 GB VRAM; qwen3.6 (36B, 22.3 GB) and qwen3.8 (27B, 16.5 GB) spill over at 32K–64K
    const installed: ModelInfo[] = [
      model('qwen3.8:latest', { parameterSize: '27B', sizeBytes: 16.5 * GB }),
      model('gpt-oss:latest', { family: 'gptoss', parameterSize: '20.9B', sizeBytes: 12.8 * GB, contextLength: 131072, architecture: { layers: 24, kvHeads: 8, headDim: 64 } }),
      model('qwen3.6:latest', { parameterSize: '36B', sizeBytes: 22.3 * GB }),
      model('qwen3-vl:latest', { parameterSize: '8.8B', sizeBytes: 5.7 * GB }),
      model('glm-5.2:cloud', { parameterSize: '744B', sizeBytes: 0, isCloud: true }),
    ];
    expect(store.pickDefaultModel('code', SETTINGS, installed, 20)).toBe('gpt-oss:latest');
    expect(store.pickDefaultModel('code', SETTINGS, installed, 20, 65536)).toBe('gpt-oss:latest');
    expect(store.pickDefaultModel('code', SETTINGS, installed, null)).toBe('gpt-oss:latest'); // 20 GB assumed
    expect(store.pickDefaultModel('chat', SETTINGS, installed, 20)).toBe('gpt-oss:latest');
    // the preferred model wins when it fits (a 48 GB card); a configured default always wins
    expect(store.pickDefaultModel('code', SETTINGS, installed, 48)).toBe('qwen3.6:latest');
    expect(store.pickDefaultModel('code', { ...SETTINGS, defaultCodeModel: 'qwen3.8:latest' }, installed, 20)).toBe('qwen3.8:latest');
    // nothing fits a tiny GPU → the smallest tool-capable local model, never the cloud one
    expect(store.pickDefaultModel('code', SETTINGS, installed, 4)).toBe('qwen3-vl:latest');
    expect(store.isAutoPickedModel('code', SETTINGS, installed)).toBe(true);
    expect(store.isAutoPickedModel('code', { ...SETTINGS, defaultCodeModel: 'gone:latest' }, installed)).toBe(true);
    expect(store.isAutoPickedModel('code', { ...SETTINGS, defaultCodeModel: 'gpt-oss:latest' }, installed)).toBe(false);
    // the draft of the Code section uses the measured VRAM the same way
    expect(store.buildDraft('code', SETTINGS, installed, 20).settings.model).toBe('gpt-oss:latest');
  });

  it('keeps the measured VRAM from training_env events', () => {
    expect(store.useApp.getState().gpuMemoryGb).toBeNull();
    store.handleServerEvent({ type: 'training_env', status: { gpuMemoryGb: 20 } } as never);
    expect(store.useApp.getState().gpuMemoryGb).toBe(20);
    store.handleServerEvent({ type: 'training_env', status: { gpuMemoryGb: null } } as never);
    expect(store.useApp.getState().gpuMemoryGb).toBe(20);
  });

  it('clamps effort and context window to the model', () => {
    const gptoss = MODELS[1];
    const llama = MODELS[2];
    expect(store.clampEffort('off', gptoss)).toBe('low');
    expect(store.clampEffort('high', gptoss)).toBe('high');
    expect(store.clampEffort('medium', llama)).toBe('off');
    expect(store.clampEffort('high', null)).toBe('high');
    expect(store.clampContextWindow(32768, llama)).toBe(8192);
    expect(store.clampContextWindow(32768, null)).toBe(32768);
  });

  it('re-clamps settings when the model changes', () => {
    const current = { model: 'qwen3.6:latest', effort: 'off' as const, contextWindow: 32768, temperature: null, permissionMode: 'default' as const };
    const toGpt = store.computeNextSettings(current, { model: 'gpt-oss:latest' }, MODELS, SETTINGS);
    expect(toGpt.effort).toBe('low');
    const toLlama = store.computeNextSettings(current, { model: 'llama3.1:latest' }, MODELS, SETTINGS);
    expect(toLlama).toMatchObject({ effort: 'off', contextWindow: 8192 });
    // back to a thinking model with a big window: restores defaults that were forced by llama
    const back = store.computeNextSettings(toLlama, { model: 'qwen3.6:latest' }, MODELS, SETTINGS);
    expect(back).toMatchObject({ effort: 'medium', contextWindow: 32768 });
  });

  it('parses and builds hashes', () => {
    expect(store.parseHash('#/code')).toEqual({ mode: 'code', sessionId: null });
    expect(store.parseHash('#/chat/s_123')).toEqual({ mode: 'chat', sessionId: 's_123' });
    expect(store.parseHash('#/nope')).toEqual({ mode: null, sessionId: null });
    expect(store.parseHash('')).toEqual({ mode: null, sessionId: null });
    expect(store.hashFor('code', 'a b')).toBe('#/code/a%20b');
    expect(store.parseHash(store.hashFor('code', 'a b'))).toEqual({ mode: 'code', sessionId: 'a b' });
  });
});

describe('selectors', () => {
  it('return existing references', () => {
    const s = store.useApp.getState();
    expect(store.selectCurrentSettings(s)).toBe(s.drafts[s.mode].settings);
    expect(store.selectActiveSession(s)).toBeNull();
    expect(store.selectActiveQueued(s)).toBe(store.selectActiveQueued(s));

    const sess = session('s1');
    store.useApp.setState({ sessionsById: { s1: sess }, activeSessionId: 's1', runtime: { s1: running('s1') } });
    const s2 = store.useApp.getState();
    expect(store.selectActiveSession(s2)).toBe(sess);
    expect(store.selectCurrentSettings(s2)).toBe(sess.settings);
    expect(store.selectCurrentWorkspace(s2)).toBe('C:\\work\\alpha');
    expect(store.selectActiveRuntime(s2)).toBe(s2.runtime.s1);
    expect(store.selectIsRunning(s2)).toBe(true);
    expect(store.selectModel(s2, 'gpt-oss:latest')).toBe(MODELS[1]);
  });

  it('builds drafts from settings', () => {
    const { drafts } = store.useApp.getState();
    expect(drafts.code.workspace).toBe('C:\\work\\alpha');
    expect(drafts.chat.workspace).toBeNull();
    expect(drafts.code.settings).toMatchObject({ model: 'qwen3.6:latest', effort: 'medium', contextWindow: 32768 });
  });
});

describe('server events', () => {
  beforeEach(() => {
    store.useApp.setState({
      sessionsById: {
        s1: session('s1', { messages: [user('u1', 'hi'), assistant('a1')] }),
        s2: session('s2'),
      },
      activeSessionId: 's1',
    });
  });

  it('dedupes message_added and appends new messages', () => {
    store.handleServerEvent({ type: 'message_added', sessionId: 's1', message: assistant('a1', { content: 'dup' }) });
    expect(store.useApp.getState().sessionsById.s1.messages).toHaveLength(2);
    expect((store.useApp.getState().sessionsById.s1.messages[1] as AssistantMessage).content).toBe('');

    store.handleServerEvent({ type: 'message_added', sessionId: 's1', message: assistant('a2') });
    expect(store.useApp.getState().sessionsById.s1.messages.map((m) => m.id)).toEqual(['u1', 'a1', 'a2']);
  });

  it('appends deltas immutably and keeps unrelated references stable', () => {
    const before = store.useApp.getState();
    const userMsg = before.sessionsById.s1.messages[0];
    const other = before.sessionsById.s2;
    store.handleServerEvent({ type: 'message_delta', sessionId: 's1', messageId: 'a1', thinking: 'hmm ' });
    store.handleServerEvent({ type: 'message_delta', sessionId: 's1', messageId: 'a1', content: 'Hel' });
    store.handleServerEvent({ type: 'message_delta', sessionId: 's1', messageId: 'a1', content: 'lo' });
    const after = store.useApp.getState();
    const msg = after.sessionsById.s1.messages[1] as AssistantMessage;
    expect(msg.content).toBe('Hello');
    expect(msg.thinking).toBe('hmm ');
    expect(after.sessionsById.s1.messages[0]).toBe(userMsg);
    expect(after.sessionsById.s2).toBe(other);
    expect(after.sessions).toBe(before.sessions);
    expect(after.runtime).toBe(before.runtime);
    expect(before.sessionsById.s1.messages[1]).not.toBe(msg);

    // unknown session / message is a no-op that keeps the whole state object
    const snapshot = store.useApp.getState();
    store.handleServerEvent({ type: 'message_delta', sessionId: 'nope', messageId: 'a1', content: 'x' });
    store.handleServerEvent({ type: 'message_delta', sessionId: 's1', messageId: 'missing', content: 'x' });
    expect(store.useApp.getState()).toBe(snapshot);
  });

  it('replaces messages on message_updated and messages_replaced', () => {
    store.handleServerEvent({
      type: 'message_updated',
      sessionId: 's1',
      message: assistant('a1', { content: 'final', complete: true }),
    });
    expect((store.useApp.getState().sessionsById.s1.messages[1] as AssistantMessage).content).toBe('final');
    store.handleServerEvent({ type: 'messages_replaced', sessionId: 's1', messages: [] });
    expect(store.useApp.getState().sessionsById.s1.messages).toEqual([]);
  });

  it('caps live tool output and clears it when the run finishes', () => {
    const big = 'x'.repeat(store.LIVE_OUTPUT_CAP);
    store.handleServerEvent({ type: 'tool_output', sessionId: 's1', toolCallId: 'c1', chunk: big });
    store.handleServerEvent({ type: 'tool_output', sessionId: 's1', toolCallId: 'c1', chunk: 'tail-end' });
    const live = store.useApp.getState().liveToolOutput.c1;
    expect(live.length).toBeLessThanOrEqual(store.LIVE_OUTPUT_CAP);
    expect(live.endsWith('tail-end')).toBe(true);

    store.useApp.setState({ runtime: { s1: running('s1') } });
    store.handleServerEvent({ type: 'run_finished', sessionId: 's1', reason: 'error', error: 'Model exploded' });
    const s = store.useApp.getState();
    expect(s.liveToolOutput.c1).toBeUndefined();
    expect(s.runtime.s1.running).toBe(false);
    expect(s.toasts.at(-1)).toMatchObject({ level: 'error', message: 'Model exploded' });
  });

  it('sends the next queued message when a run completes', () => {
    store.useApp.setState({
      queued: { s1: [{ text: 'first', images: [] }, { text: 'second', images: [] }] },
      runtime: { s1: running('s1') },
    });
    store.handleServerEvent({ type: 'run_finished', sessionId: 's1', reason: 'completed' });
    expect(socketMock.send).toHaveBeenCalledWith({ type: 'send', sessionId: 's1', text: 'first' });
    expect(store.useApp.getState().queued.s1).toEqual([{ text: 'second', images: [] }]);

    socketMock.send.mockClear();
    store.handleServerEvent({ type: 'run_finished', sessionId: 's1', reason: 'aborted' });
    expect(socketMock.send).not.toHaveBeenCalled();
  });

  it('upserts summaries in updatedAt order and patches loaded sessions', () => {
    store.handleServerEvent({
      type: 'session_updated',
      summary: { id: 's2', mode: 'code', title: 'Older', createdAt: 1, updatedAt: 10, workspace: null, model: 'm', messageCount: 0 },
    });
    store.handleServerEvent({
      type: 'session_updated',
      summary: { id: 's1', mode: 'code', title: 'Fix the bug', createdAt: 1, updatedAt: 20, workspace: 'C:\\work\\alpha', model: 'gpt-oss:latest', messageCount: 2 },
    });
    const s = store.useApp.getState();
    expect(s.sessions.map((x) => x.id)).toEqual(['s1', 's2']);
    expect(s.sessionsById.s1.title).toBe('Fix the bug');
    expect(s.sessionsById.s1.settings.model).toBe('gpt-oss:latest');

    const before = store.useApp.getState();
    store.handleServerEvent({ type: 'session_updated', summary: { ...before.sessions[0] } });
    expect(store.useApp.getState()).toBe(before);
  });

  it('removes deleted sessions and leaves the active view', () => {
    store.useApp.setState({ sessions: [{ id: 's1', mode: 'code', title: 't', createdAt: 1, updatedAt: 1, workspace: null, model: '', messageCount: 0 }] });
    store.handleServerEvent({ type: 'session_deleted', sessionId: 's1' });
    const s = store.useApp.getState();
    expect(s.activeSessionId).toBeNull();
    expect(s.sessionsById.s1).toBeUndefined();
    expect(s.sessions).toEqual([]);
    // late updates for a deleted session are ignored
    store.handleServerEvent({
      type: 'session_updated',
      summary: { id: 's1', mode: 'code', title: 't', createdAt: 1, updatedAt: 2, workspace: null, model: '', messageCount: 0 },
    });
    expect(store.useApp.getState().sessions).toEqual([]);
  });

  it('tracks runtime, todos, usage, processes and error toasts', () => {
    store.handleServerEvent({ type: 'session_state', state: running('s1', { status: 'thinking' }) });
    expect(store.useApp.getState().runtime.s1.status).toBe('thinking');
    store.handleServerEvent({ type: 'todos_updated', sessionId: 's1', todos: [{ id: 't1', content: 'Do it', status: 'pending' }] });
    expect(store.useApp.getState().sessionsById.s1.todos).toHaveLength(1);
    store.handleServerEvent({ type: 'usage', sessionId: 's1', usage: { promptTokens: 100, completionTokens: 5, contextWindow: 32768, tokensPerSecond: 40 } });
    expect(store.useApp.getState().sessionsById.s1.lastUsage?.promptTokens).toBe(100);
    store.handleServerEvent({ type: 'processes_updated', processes: [] });
    expect(store.useApp.getState().processes).toEqual([]);
    store.handleServerEvent({ type: 'error', message: 'Choose a model first' });
    store.handleServerEvent({ type: 'error', message: 'Choose a model first' });
    expect(store.useApp.getState().toasts.filter((t) => t.message === 'Choose a model first')).toHaveLength(1);
  });
});

describe('actions', () => {
  it('opens the workspace picker when sending in code mode without a folder', async () => {
    store.useApp.setState({
      mode: 'code',
      activeSessionId: null,
      drafts: { ...store.useApp.getState().drafts, code: { workspace: null, settings: store.useApp.getState().drafts.code.settings } },
    });
    await store.useApp.getState().sendMessage('hello');
    const s = store.useApp.getState();
    expect(s.ui.workspacePickerOpen).toBe(true);
    expect(apiMock.createSession).not.toHaveBeenCalled();
    expect(s.toasts.at(-1)?.message).toMatch(/project folder/);
  });

  it('creates a session from the draft, subscribes, sends, and queues follow-ups', async () => {
    store.useApp.setState({ mode: 'code', activeSessionId: null });
    const created = session('new1');
    apiMock.createSession.mockResolvedValue(created);

    await store.useApp.getState().sendMessage('Build it');
    expect(apiMock.createSession).toHaveBeenCalledWith({
      mode: 'code',
      workspace: 'C:\\work\\alpha',
      settings: store.useApp.getState().drafts.code.settings,
    });
    const s = store.useApp.getState();
    expect(s.activeSessionId).toBe('new1');
    expect(s.sessionsById.new1).toBe(created);
    expect(s.sessions.map((x) => x.id)).toContain('new1');
    expect(socketMock.send).toHaveBeenNthCalledWith(1, { type: 'subscribe', sessionId: 'new1' });
    expect(socketMock.send).toHaveBeenNthCalledWith(2, { type: 'send', sessionId: 'new1', text: 'Build it' });

    // before any session_state arrives, a second message is queued rather than sent
    await store.useApp.getState().sendMessage('and test it');
    expect(store.useApp.getState().queued.new1).toEqual([{ text: 'and test it', images: [] }]);
    expect(socketMock.send).toHaveBeenCalledTimes(2);

    store.useApp.getState().removeQueued('new1', 0);
    expect(store.useApp.getState().queued.new1).toBeUndefined();
  });

  it('updates draft settings locally and session settings via PATCH', async () => {
    store.useApp.setState({ mode: 'code', activeSessionId: null });
    await store.useApp.getState().updateSessionSettings({ model: 'llama3.1:latest' });
    expect(store.useApp.getState().drafts.code.settings).toMatchObject({ model: 'llama3.1:latest', effort: 'off', contextWindow: 8192 });
    expect(apiMock.updateSession).not.toHaveBeenCalled();

    const sess = session('s1');
    store.useApp.setState({ sessionsById: { s1: sess }, activeSessionId: 's1' });
    apiMock.updateSession.mockImplementation(async (_id: string, req: { settings: Partial<Session['settings']> }) => ({
      ...sess,
      settings: { ...sess.settings, ...req.settings },
      updatedAt: 5000,
    }));
    await store.useApp.getState().updateSessionSettings({ model: 'gpt-oss:latest', effort: 'off' });
    expect(apiMock.updateSession).toHaveBeenCalledWith('s1', { settings: { model: 'gpt-oss:latest', effort: 'low' } });
    expect(store.useApp.getState().sessionsById.s1.settings).toMatchObject({ model: 'gpt-oss:latest', effort: 'low' });
  });

  it('reverts optimistic session settings when the PATCH fails', async () => {
    const sess = session('s1');
    store.useApp.setState({ sessionsById: { s1: sess }, activeSessionId: 's1' });
    apiMock.updateSession.mockRejectedValue(new Error('nope'));
    await store.useApp.getState().updateSessionSettings({ permissionMode: 'plan' });
    expect(store.useApp.getState().sessionsById.s1.settings.permissionMode).toBe('default');
    expect(store.useApp.getState().toasts.at(-1)?.level).toBe('error');
  });

  it('sets a draft workspace after validating it and records it in recents', async () => {
    store.useApp.setState({ mode: 'code', activeSessionId: null, ui: { ...store.useApp.getState().ui, workspacePickerOpen: true } });
    apiMock.browse.mockResolvedValue({ path: 'C:\\work\\beta', parent: 'C:\\work', entries: [], roots: ['C:\\'], home: 'C:\\Users\\me' });
    apiMock.putSettings.mockImplementation(async (patch: Partial<GlobalSettings>) => ({ ...SETTINGS, ...patch }));

    await store.useApp.getState().setWorkspace('c:\\work\\beta\\');
    const s = store.useApp.getState();
    expect(s.drafts.code.workspace).toBe('C:\\work\\beta');
    expect(s.ui.workspacePickerOpen).toBe(false);
    expect(apiMock.putSettings).toHaveBeenCalledWith({ recentWorkspaces: ['C:\\work\\beta', 'C:\\work\\alpha'] });

    apiMock.browse.mockRejectedValue(new Error('Directory not found'));
    await store.useApp.getState().setWorkspace('C:\\missing');
    expect(store.useApp.getState().drafts.code.workspace).toBe('C:\\work\\beta');
    expect(store.useApp.getState().toasts.at(-1)?.message).toMatch(/Directory not found/);
  });

  it('loads a session on select and replays events that arrived while loading', async () => {
    let resolve!: (s: Session) => void;
    apiMock.getSession.mockReturnValue(new Promise<Session>((r) => (resolve = r)));
    const pending = store.useApp.getState().selectSession('s9');
    expect(store.useApp.getState().activeSessionId).toBe('s9');
    expect(socketMock.send).toHaveBeenCalledWith({ type: 'subscribe', sessionId: 's9' });

    store.handleServerEvent({ type: 'message_added', sessionId: 's9', message: user('u2', 'late') });
    resolve(session('s9', { messages: [user('u1', 'early')] }));
    await pending;
    await flush();
    expect(store.useApp.getState().sessionsById.s9.messages.map((m) => m.id)).toEqual(['u1', 'u2']);
  });

  it('drops the active session when it no longer exists', async () => {
    const { ApiError } = await import('../../src/web/api/rest');
    apiMock.getSession.mockRejectedValue(new ApiError('Session not found', 404));
    await store.useApp.getState().selectSession('ghost');
    const s = store.useApp.getState();
    expect(s.activeSessionId).toBeNull();
    expect(s.toasts.at(-1)?.message).toMatch(/no longer exists/);
  });

  it('responds to permission prompts and clears the pending request optimistically', () => {
    store.useApp.setState({
      activeSessionId: 's1',
      runtime: {
        s1: running('s1', {
          status: 'waiting_permission',
          pendingPermission: {
            requestId: 'r1',
            sessionId: 's1',
            toolCallId: 'c1',
            toolName: 'run_command',
            args: { command: 'npm test' },
            title: 'Run command',
            description: 'npm test',
            preview: null,
            alwaysAllowLabel: 'Always allow `npm test` commands in this session',
          },
        }),
      },
    });
    store.useApp.getState().respondPermission('deny', '  use pnpm  ');
    expect(socketMock.send).toHaveBeenCalledWith({
      type: 'permission_response',
      sessionId: 's1',
      requestId: 'r1',
      decision: 'deny',
      feedback: 'use pnpm',
    });
    expect(store.useApp.getState().runtime.s1.pendingPermission).toBeNull();
  });

  it('keeps at most five toasts and dismisses by id', () => {
    const { addToast } = store.useApp.getState();
    for (let i = 0; i < 7; i++) addToast('info', `toast ${i}`);
    const toasts = store.useApp.getState().toasts;
    expect(toasts).toHaveLength(5);
    expect(toasts[0].message).toBe('toast 2');
    store.useApp.getState().dismissToast(toasts[0].id);
    expect(store.useApp.getState().toasts).toHaveLength(4);
  });
});

/** Flushes pending promise callbacks; works with fake timers (unlike setTimeout-based flush). */
async function settle(rounds = 20): Promise<void> {
  for (let i = 0; i < rounds; i++) await Promise.resolve();
}

function idle(sessionId: string): SessionRuntimeState {
  return { ...running(sessionId), running: false, status: 'idle', startedAt: null };
}

function mockReconnectApis(states: Record<string, SessionRuntimeState>): void {
  apiMock.status.mockResolvedValue({ ok: true, url: SETTINGS.ollamaUrl, version: '0.34.0', error: null });
  apiMock.models.mockResolvedValue(MODELS);
  apiMock.listSessions.mockResolvedValue([]);
  apiMock.getSession.mockImplementation(async (id: string) => session(id));
  apiMock.getSessionState.mockImplementation(async (id: string) => states[id] ?? idle(id));
}

describe('section routes (SPEC-PHASE3 §3)', () => {
  it('parses and builds every section hash', () => {
    const cases: [string, ReturnType<StoreModule['parseRoute']>][] = [
      ['#/chat', { section: 'chat', sessionId: null }],
      ['#/code/s_1', { section: 'code', sessionId: 's_1' }],
      ['#/reinforce', { section: 'reinforce', runId: null }],
      ['#/reinforce/run%201', { section: 'reinforce', runId: 'run 1' }],
      ['#/train', { section: 'train', view: 'overview', id: null }],
      ['#/train/jobs', { section: 'train', view: 'jobs', id: null }],
      ['#/train/jobs/j1', { section: 'train', view: 'jobs', id: 'j1' }],
      ['#/train/datasets/d1', { section: 'train', view: 'datasets', id: 'd1' }],
      ['#/train/compare', { section: 'train', view: 'compare', id: null }],
    ];
    for (const [hash, route] of cases) {
      expect(store.parseRoute(hash)).toEqual(route);
      expect(store.parseRoute(store.routeToHash(route!))).toEqual(route);
    }
    expect(store.routeToHash({ section: 'train', view: 'overview', id: null })).toBe('#/train');
    expect(store.parseRoute('#/train/overview')).toEqual({ section: 'train', view: 'overview', id: null });
    for (const bad of ['', '#/', '#/nope', '#/train/compare/x', '#/train/other', '#/reinforce/a/b', '#/chat//x', '#/code?x']) {
      expect(store.parseRoute(bad)).toBeNull();
    }
    // conversation-only helper keeps its Phase 1 shape
    expect(store.parseHash('#/reinforce/r1')).toEqual({ mode: null, sessionId: null });
    expect(store.parseHash('#/chat/')).toEqual({ mode: 'chat', sessionId: null });
  });

  it('switches sections; chat/code also switch the mode', () => {
    store.useApp.setState({ mode: 'code', section: 'code', activeSessionId: null });
    store.useApp.getState().setSection('reinforce');
    expect(store.useApp.getState()).toMatchObject({ section: 'reinforce', mode: 'code' });
    expect(store.currentRoute()).toEqual({ section: 'reinforce', runId: null });

    store.useApp.getState().setSection('chat');
    expect(store.useApp.getState()).toMatchObject({ section: 'chat', mode: 'chat' });

    store.useApp.getState().setSection('train');
    // setMode to the current mode brings its conversation section back
    store.useApp.getState().setMode('chat');
    expect(store.useApp.getState().section).toBe('chat');
  });

  it('opens reinforce runs and train views and follows session selection back to the mode', async () => {
    store.openReinforceRun('r42');
    expect(store.useApp.getState().section).toBe('reinforce');
    expect(store.useSectionRoute.getState().reinforceRunId).toBe('r42');
    expect(store.currentRoute()).toEqual({ section: 'reinforce', runId: 'r42' });

    store.openTrainView('datasets', 'd7');
    expect(store.currentRoute()).toEqual({ section: 'train', view: 'datasets', id: 'd7' });
    store.openTrainView('compare', 'ignored');
    expect(store.currentRoute()).toEqual({ section: 'train', view: 'compare', id: null });

    const selectedState = store.useSectionRoute.getState();
    store.openTrainView('compare');
    expect(store.useSectionRoute.getState()).toBe(selectedState); // unchanged route keeps the reference

    store.useApp.setState({ sessionsById: { s1: session('s1', { mode: 'chat' }) } });
    await store.useApp.getState().selectSession('s1');
    expect(store.useApp.getState()).toMatchObject({ section: 'chat', mode: 'chat', activeSessionId: 's1' });
  });
});

describe('child sessions', () => {
  it('carries origin in summaries and keeps child sessions out of the sidebar list', () => {
    const origin = { kind: 'reinforce' as const, runId: 'r1', iteration: 2 };
    expect(store.toSummary(session('c1', { origin }))).toMatchObject({ id: 'c1', origin });
    expect('origin' in store.toSummary(session('s1'))).toBe(false);

    const base = { mode: 'code' as const, title: 'Reinforce · x · #2', createdAt: 1, updatedAt: 5, workspace: null, model: 'm', messageCount: 1 };
    const before = store.useApp.getState().sessions;
    store.handleServerEvent({ type: 'session_updated', summary: { id: 'c1', ...base, origin } });
    expect(store.useApp.getState().sessions).toBe(before);

    store.handleServerEvent({ type: 'session_updated', summary: { id: 'u1', ...base } });
    expect(store.useApp.getState().sessions.map((x) => x.id)).toEqual(['u1']);
  });
});

describe('stop UX (SPEC-PHASE3 §1.4)', () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  beforeEach(() => {
    store.useApp.setState({
      sessionsById: { s1: session('s1') },
      activeSessionId: 's1',
      runtime: { s1: running('s1') },
      connected: true,
    });
  });

  it('abort requests a stop once; a second abort within 1 s escalates to force_stop', () => {
    vi.useFakeTimers();
    store.useApp.getState().abort();
    expect(socketMock.send).toHaveBeenLastCalledWith({ type: 'abort', sessionId: 's1' });
    const requestedAt = store.useApp.getState().stopRequestedAt.s1;
    expect(typeof requestedAt).toBe('number');

    vi.advanceTimersByTime(400);
    store.useApp.getState().abort();
    expect(socketMock.send).toHaveBeenLastCalledWith({ type: 'force_stop', sessionId: 's1' });
    // the original request time keeps driving the "Force stop" label
    expect(store.useApp.getState().stopRequestedAt.s1).toBe(requestedAt);

    store.handleServerEvent({ type: 'session_state', state: idle('s1') });
    expect(store.useApp.getState().stopRequestedAt.s1).toBeUndefined();
  });

  it('abort presses more than 1 s apart stay plain aborts; run_finished clears the stop request', () => {
    vi.useFakeTimers();
    store.useApp.getState().abort();
    vi.advanceTimersByTime(1500);
    store.useApp.getState().abort();
    expect(socketMock.send.mock.calls.map((c) => (c[0] as { type: string }).type)).toEqual(['abort', 'abort']);
    store.handleServerEvent({ type: 'run_finished', sessionId: 's1', reason: 'aborted' });
    const s = store.useApp.getState();
    expect(s.stopRequestedAt).toEqual({});
    expect(s.runtime.s1.running).toBe(false);
  });

  it('resets locally when the server cannot confirm a force stop', async () => {
    vi.useFakeTimers();
    apiMock.getSessionState.mockRejectedValue(new Error("Can't reach the LocalClaude server. Is it running?"));
    store.useApp.getState().forceStop();
    expect(socketMock.send).toHaveBeenLastCalledWith({ type: 'force_stop', sessionId: 's1' });
    expect(store.useApp.getState().runtime.s1.running).toBe(true);

    await vi.advanceTimersByTimeAsync(store.FORCE_STOP_CONFIRM_MS);
    await settle();
    const s = store.useApp.getState();
    expect(apiMock.getSessionState).toHaveBeenCalledWith('s1');
    expect(s.runtime.s1.running).toBe(false);
    expect(s.stopRequestedAt.s1).toBeUndefined();
    expect(s.toasts.at(-1)).toMatchObject({ level: 'warning' });
  });

  it('applies the server state when a force stop is confirmed by REST', async () => {
    vi.useFakeTimers();
    apiMock.getSessionState.mockResolvedValue(idle('s1'));
    store.useApp.getState().forceStop();
    await vi.advanceTimersByTimeAsync(store.FORCE_STOP_CONFIRM_MS);
    await settle();
    expect(store.useApp.getState().runtime.s1.running).toBe(false);
    expect(store.useApp.getState().toasts).toEqual([]);
  });

  it('skips the REST check when run_finished arrives in time', async () => {
    vi.useFakeTimers();
    store.useApp.getState().forceStop();
    store.handleServerEvent({ type: 'run_finished', sessionId: 's1', reason: 'aborted' });
    await vi.advanceTimersByTimeAsync(store.FORCE_STOP_CONFIRM_MS + 100);
    expect(apiMock.getSessionState).not.toHaveBeenCalled();
  });
});

describe('connection loss & reconnect (SPEC-PHASE3 §1.4)', () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  beforeEach(() => {
    store.useApp.setState({
      sessionsById: { s1: session('s1') },
      activeSessionId: 's1',
      runtime: { s1: running('s1') },
      connected: true,
    });
  });

  it('flags connectionLost only after 3 s of disconnection', async () => {
    vi.useFakeTimers();
    store.handleSocketStatus(false);
    expect(store.useApp.getState()).toMatchObject({ connected: false, connectionLost: false });
    await vi.advanceTimersByTimeAsync(store.CONNECTION_LOST_AFTER_MS - 100);
    expect(store.useApp.getState().connectionLost).toBe(false);
    await vi.advanceTimersByTimeAsync(200);
    expect(store.useApp.getState().connectionLost).toBe(true);
    // the run is kept (shown as interrupted), not silently ended
    expect(store.useApp.getState().runtime.s1.running).toBe(true);

    // a quick blip does not flag it
    mockReconnectApis({ s1: running('s1') });
    store.handleSocketStatus(true);
    expect(store.useApp.getState().connectionLost).toBe(false);
    store.handleSocketStatus(false);
    store.handleSocketStatus(true);
    await vi.advanceTimersByTimeAsync(store.CONNECTION_LOST_AFTER_MS + 100);
    expect(store.useApp.getState().connectionLost).toBe(false);
  });

  it('Stop resets the run locally while the connection is lost', async () => {
    vi.useFakeTimers();
    store.handleServerEvent({ type: 'tool_output', sessionId: 's1', toolCallId: 'c1', chunk: 'building…' });
    store.handleSocketStatus(false);
    await vi.advanceTimersByTimeAsync(store.CONNECTION_LOST_AFTER_MS + 10);

    store.useApp.getState().abort();
    const s = store.useApp.getState();
    expect(socketMock.send).toHaveBeenLastCalledWith({ type: 'abort', sessionId: 's1' });
    expect(s.runtime.s1.running).toBe(false);
    expect(s.liveToolOutput.c1).toBeUndefined();
    expect(s.stopRequestedAt).toEqual({});
  });

  it('queues messages while disconnected and sends them after reconnecting when the session is idle', async () => {
    vi.useFakeTimers();
    store.useApp.setState({ runtime: { s1: idle('s1') } });
    store.handleSocketStatus(false);
    await vi.advanceTimersByTimeAsync(store.CONNECTION_LOST_AFTER_MS + 10);

    await store.useApp.getState().sendMessage('are you there?');
    expect(store.useApp.getState().queued.s1).toEqual([{ text: 'are you there?', images: [] }]);
    expect(socketMock.send).not.toHaveBeenCalledWith(expect.objectContaining({ type: 'send' }));
    expect(store.useApp.getState().toasts.at(-1)?.message).toMatch(/Not connected/);

    mockReconnectApis({ s1: idle('s1') });
    store.handleSocketStatus(true);
    await settle();
    expect(store.useApp.getState().connectionLost).toBe(false);
    expect(apiMock.listSessions).toHaveBeenCalled();
    expect(apiMock.getSessionState).toHaveBeenCalledWith('s1');
    expect(socketMock.send).toHaveBeenCalledWith({ type: 'subscribe', sessionId: 's1' });
    expect(socketMock.send).toHaveBeenCalledWith({ type: 'send', sessionId: 's1', text: 'are you there?' });
    expect(store.useApp.getState().queued.s1).toBeUndefined();
  });

  it('dequeues after a missed run_finished once the reloaded runtime is idle', async () => {
    store.handleServerEvent({ type: 'tool_output', sessionId: 's1', toolCallId: 'c9', chunk: 'npm test' });
    store.useApp.setState({ queued: { s1: [{ text: 'next step', images: [] }] } });
    store.handleSocketStatus(false);

    mockReconnectApis({ s1: idle('s1') });
    store.handleSocketStatus(true);
    await settle();
    const s = store.useApp.getState();
    expect(s.runtime.s1.running).toBe(false);
    expect(s.liveToolOutput.c9).toBeUndefined();
    expect(socketMock.send).toHaveBeenCalledWith({ type: 'send', sessionId: 's1', text: 'next step' });
    expect(s.queued.s1).toBeUndefined();
  });

  it('keeps the queue while the reloaded run is still going, and does not auto-send after a local stop', async () => {
    vi.useFakeTimers();
    store.useApp.setState({ queued: { s1: [{ text: 'later', images: [] }] } });
    store.handleSocketStatus(false);
    mockReconnectApis({ s1: running('s1') });
    store.handleSocketStatus(true);
    await settle();
    expect(socketMock.send).not.toHaveBeenCalledWith(expect.objectContaining({ type: 'send' }));
    expect(store.useApp.getState().queued.s1).toHaveLength(1);

    // connection lost again; the user stops the run locally → the earlier queue is not sent on reconnect
    store.handleSocketStatus(false);
    await vi.advanceTimersByTimeAsync(store.CONNECTION_LOST_AFTER_MS + 10);
    store.useApp.getState().abort();
    mockReconnectApis({ s1: idle('s1') });
    store.handleSocketStatus(true);
    await settle();
    expect(socketMock.send).not.toHaveBeenCalledWith(expect.objectContaining({ type: 'send' }));
    expect(store.useApp.getState().queued.s1).toHaveLength(1);
  });
});
