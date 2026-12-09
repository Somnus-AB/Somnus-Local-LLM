import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type {
  AssistantMessage,
  GlobalSettings,
  ModelInfo,
  ServerEvent,
  Session,
  SessionRuntimeState,
  SummaryMessage,
  UserMessage,
} from '../../src/shared/protocol';
import type { RunContext, RunInput, RunOutcome } from '../../src/server/agent/types';
import type { OllamaClient } from '../../src/server/ollama/types';

const agent = vi.hoisted(() => ({
  runSession: null as null | ((ctx: RunContext, input: RunInput) => Promise<RunOutcome>),
  compactSession: null as null | ((ctx: RunContext, opts?: { instructions?: string }) => Promise<void>),
}));

vi.mock('../../src/server/agent/loop', () => ({
  runSession: (ctx: RunContext, input: RunInput) => {
    if (!agent.runSession) throw new Error('fake runSession not set');
    return agent.runSession(ctx, input);
  },
}));

vi.mock('../../src/server/agent/context', () => ({
  compactSession: (ctx: RunContext, opts?: { instructions?: string }) => {
    if (!agent.compactSession) throw new Error('fake compactSession not set');
    return agent.compactSession(ctx, opts);
  },
  estimateTokens: (text: string) => Math.ceil(text.length / 3.5),
}));

import { defaultSettings } from '../../src/server/config';
import { AUTOPILOT_AUTO_ANSWER, RunManager, idleState, isUnattendedSession, normalizeImages } from '../../src/server/runs';
import { HttpError } from '../../src/server/security';
import { SessionStore } from '../../src/server/sessions/store';

const MODEL: ModelInfo = {
  name: 'fake:latest',
  family: 'fake',
  parameterSize: '1B',
  quantization: 'Q4_K_M',
  sizeBytes: 1,
  contextLength: 8192,
  capabilities: { completion: true, tools: true, thinking: false, vision: false },
  isCloud: false,
  modifiedAt: '',
  supportedEfforts: [],
};

let tmp: string;
let store: SessionStore;
let events: ServerEvent[];
let manager: RunManager;
let settings: GlobalSettings;
let getModel: (name: string) => Promise<ModelInfo | null>;

beforeEach(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-runs-'));
  store = new SessionStore(tmp, { debounceMs: 10 });
  store.load();
  events = [];
  settings = defaultSettings();
  getModel = async (name) => (name === MODEL.name ? MODEL : null);
  const ollama = {
    baseUrl: 'http://fake',
    version: async () => '0.0.0',
    listModels: async () => [MODEL],
    getModel: (name: string) => getModel(name),
    chatStream: async function* () {},
    chat: async () => {
      throw new Error('not used');
    },
  } as unknown as OllamaClient;
  manager = new RunManager({
    store,
    events: { broadcast: (e) => events.push(e) },
    getSettings: () => settings,
    getOllama: () => ollama,
    modelLookupTimeoutMs: 150,
  });
  agent.runSession = null;
  agent.compactSession = null;
});

afterEach(async () => {
  await manager.abortAll(500);
  await store.close();
  fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 });
  vi.restoreAllMocks();
});

async function until<T>(fn: () => T | null | undefined | false, timeoutMs = 3000): Promise<T> {
  const start = Date.now();
  for (;;) {
    const value = fn();
    if (value) return value;
    if (Date.now() - start > timeoutMs) throw new Error('condition not met in time');
    await new Promise((r) => setTimeout(r, 5));
  }
}

function states(sessionId: string): SessionRuntimeState[] {
  return events.flatMap((e) => (e.type === 'session_state' && e.state.sessionId === sessionId ? [e.state] : []));
}

function chatSession(): Session {
  return store.create({ mode: 'chat', settings: { model: MODEL.name } }, settings);
}

function pushUser(ctx: RunContext, text: string): void {
  const user: UserMessage = { id: `m_u${ctx.session.messages.length}`, role: 'user', content: text, createdAt: Date.now() };
  ctx.session.messages.push(user);
  ctx.emit({ type: 'message_added', sessionId: ctx.session.id, message: user });
  ctx.persist();
}

const PERMISSION = {
  toolCallId: 'call_1',
  toolName: 'run_command',
  args: { command: 'npm test' },
  title: 'Run command',
  description: 'npm test',
  preview: null,
  alwaysAllowLabel: 'Always allow `npm test` commands in this session',
};

describe('RunManager', () => {
  it('runs the loop and resolves permission and question prompts by requestId', async () => {
    const session = chatSession();
    const seen: Record<string, unknown> = {};
    agent.runSession = async (ctx, input) => {
      seen.model = ctx.model;
      seen.settingsTurns = ctx.settings.maxAgentTurns;
      pushUser(ctx, input.text);
      ctx.setStatus('running_tool', 'Run npm test');
      const perm = await ctx.requestPermission(PERMISSION);
      seen.decision = perm.decision;
      seen.feedback = perm.feedback;
      seen.answer = await ctx.askQuestion({ toolCallId: 'call_2', question: 'Which DB?', options: ['sqlite', 'postgres'] });
      settings = { ...settings, maxAgentTurns: 5 };
      seen.liveTurns = ctx.settings.maxAgentTurns;
      return { reason: 'completed' };
    };

    const done = manager.start(session.id, { text: 'hello' });
    expect(events[0]).toEqual({
      type: 'session_state',
      state: expect.objectContaining({ sessionId: session.id, running: true, status: 'waiting_model' }),
    });
    expect(manager.isRunning(session.id)).toBe(true);

    const permState = await until(() => states(session.id).find((s) => s.pendingPermission));
    expect(permState.status).toBe('waiting_permission');
    expect(permState.statusDetail).toBe('Run npm test');
    expect(permState.pendingPermission).toMatchObject({ ...PERMISSION, sessionId: session.id });
    expect(manager.getState(session.id).pendingPermission?.requestId).toBe(permState.pendingPermission!.requestId);

    expect(manager.respondPermission(session.id, 'perm_wrong', 'allow_once')).toBe(false);
    expect(manager.respondPermission('other', permState.pendingPermission!.requestId, 'allow_once')).toBe(false);
    expect(() => manager.respondPermission(session.id, permState.pendingPermission!.requestId, 'maybe' as never)).toThrow();
    expect(manager.respondPermission(session.id, permState.pendingPermission!.requestId, 'deny', '  use yarn  ')).toBe(true);
    expect(manager.respondPermission(session.id, permState.pendingPermission!.requestId, 'deny')).toBe(false);

    const qState = await until(() => states(session.id).find((s) => s.pendingQuestion));
    expect(qState.status).toBe('waiting_answer');
    expect(qState.pendingQuestion).toMatchObject({ toolCallId: 'call_2', question: 'Which DB?', options: ['sqlite', 'postgres'] });
    expect(manager.respondQuestion(session.id, qState.pendingQuestion!.requestId, 'sqlite')).toBe(true);

    expect(await done).toEqual({ reason: 'completed' });
    expect(seen).toEqual({
      model: MODEL,
      settingsTurns: 60,
      decision: 'deny',
      feedback: 'use yarn',
      answer: 'sqlite',
      liveTurns: 5,
    });

    // After the permission response the status goes back to running_tool with the detail kept.
    const afterPermission = states(session.id)[states(session.id).indexOf(permState) + 1];
    expect(afterPermission).toMatchObject({ status: 'running_tool', statusDetail: 'Run npm test', pendingPermission: null });

    const tail = events.slice(-2);
    expect(tail).toEqual([
      { type: 'session_state', state: idleState(session.id) },
      { type: 'run_finished', sessionId: session.id, reason: 'completed' },
    ]);
    expect(manager.getState(session.id)).toEqual(idleState(session.id));
    expect(manager.isRunning(session.id)).toBe(false);

    const types = events.map((e) => e.type);
    expect(types.indexOf('message_added')).toBeLessThan(types.indexOf('session_updated'));
    await store.flushAll();
    const onDisk = JSON.parse(fs.readFileSync(path.join(tmp, 'sessions', `${session.id}.json`), 'utf8'));
    expect(onDisk.messages).toHaveLength(1);
    expect(onDisk.messages[0].content).toBe('hello');
  });

  it('answers ask_user by itself in unattended child sessions (bypass + reinforce / collector origin)', async () => {
    const session = store.create({ mode: 'chat', settings: { model: MODEL.name, permissionMode: 'bypass' } }, settings);
    session.origin = { kind: 'reinforce', runId: 'r'.repeat(16), iteration: 2 };
    store.save(session);
    expect(isUnattendedSession(session)).toBe(true);
    expect(isUnattendedSession({ origin: { kind: 'collector', collectorId: 'c', datasetId: 'd' }, settings: { ...session.settings, permissionMode: 'bypass' } })).toBe(true);
    expect(isUnattendedSession({ origin: { kind: 'reinforce_operator', runId: 'x' }, settings: { ...session.settings, permissionMode: 'default' } })).toBe(false);
    expect(isUnattendedSession({ origin: null, settings: { ...session.settings, permissionMode: 'bypass' } })).toBe(false);

    let answer = '';
    agent.runSession = async (ctx, input) => {
      pushUser(ctx, input.text);
      answer = await ctx.askQuestion({ toolCallId: 'call_2', question: 'Which DB?', options: ['sqlite', 'postgres'] });
      return { reason: 'completed' };
    };
    expect(await manager.start(session.id, { text: 'go' })).toEqual({ reason: 'completed' });
    expect(answer).toBe(AUTOPILOT_AUTO_ANSWER);
    expect(answer).toBe('Decide yourself and continue with the most sensible option — nobody is watching.');
    // no pending question ever existed
    expect(states(session.id).some((s) => s.pendingQuestion || s.status === 'waiting_answer')).toBe(false);
    // the session shows a notice (UI only) and keeps it
    const notices = events.flatMap((e) => (e.type === 'message_added' && e.sessionId === session.id && e.message.role === 'notice' ? [e.message] : []));
    expect(notices).toHaveLength(1);
    expect(notices[0].content).toMatch(/^ask_user was answered automatically \(nobody is watching this run\): "Which DB\?" → Decide yourself/);
    expect(store.get(session.id)!.messages.filter((m) => m.role === 'notice')).toHaveLength(1);

    // the same session in a mode that asks the user still waits for the answer
    session.settings.permissionMode = 'acceptEdits';
    store.save(session);
    agent.runSession = async (ctx, input) => {
      pushUser(ctx, input.text);
      answer = await ctx.askQuestion({ toolCallId: 'call_3', question: 'Sure?', options: [] });
      return { reason: 'completed' };
    };
    const done = manager.start(session.id, { text: 'again' });
    const qState = await until(() => states(session.id).find((s) => s.pendingQuestion?.question === 'Sure?'));
    expect(manager.respondQuestion(session.id, qState.pendingQuestion!.requestId, 'yes')).toBe(true);
    await done;
    expect(answer).toBe('yes');
  });

  it('rejects a pending permission with an AbortError on abort', async () => {
    const session = chatSession();
    let caught: unknown;
    let signalAborted = false;
    agent.runSession = async (ctx) => {
      try {
        await ctx.requestPermission(PERMISSION);
        return { reason: 'completed' };
      } catch (err) {
        caught = err;
        signalAborted = ctx.signal.aborted;
        return { reason: 'aborted' };
      }
    };
    const done = manager.start(session.id, { text: 'go' });
    const pending = await until(() => states(session.id).find((s) => s.pendingPermission));
    expect(manager.abort(session.id)).toBe(true);
    expect(await done).toEqual({ reason: 'aborted' });
    expect(caught).toBeInstanceOf(DOMException);
    expect((caught as DOMException).name).toBe('AbortError');
    expect(signalAborted).toBe(true);
    expect(manager.isRunning(session.id)).toBe(false);
    expect(manager.abort(session.id)).toBe(false);
    expect(manager.respondPermission(session.id, pending.pendingPermission!.requestId, 'allow_once')).toBe(false);
    expect(events.at(-1)).toEqual({ type: 'run_finished', sessionId: session.id, reason: 'aborted' });
  });

  it('treats a rethrown AbortError from a question as an abort and repairs unfinished messages', async () => {
    const session = chatSession();
    agent.runSession = async (ctx) => {
      const partial: AssistantMessage = {
        id: 'm_a',
        role: 'assistant',
        content: 'partial',
        thinking: '',
        toolCalls: [],
        model: MODEL.name,
        complete: false,
        thinkingMs: null,
        durationMs: null,
        usage: null,
        error: null,
        aborted: false,
        createdAt: Date.now(),
      };
      ctx.session.messages.push(partial);
      await ctx.askQuestion({ toolCallId: 'call_q', question: 'Continue?', options: [] });
      return { reason: 'completed' };
    };
    const done = manager.start(session.id, { text: 'go' });
    await until(() => states(session.id).find((s) => s.pendingQuestion));
    manager.abort(session.id);
    expect(await done).toEqual({ reason: 'aborted' });
    const message = session.messages[0] as AssistantMessage;
    expect(message).toMatchObject({ complete: true, aborted: true, content: 'partial' });
    expect(events).toContainEqual({ type: 'message_updated', sessionId: session.id, message });
    expect(manager.getState(session.id).running).toBe(false);
  });

  it('never leaves a session running when the loop crashes', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {});
    const session = chatSession();
    agent.runSession = async () => {
      throw new Error('boom');
    };
    expect(await manager.start(session.id, { text: 'go' })).toEqual({ reason: 'error', error: 'boom' });
    expect(events.at(-1)).toEqual({ type: 'run_finished', sessionId: session.id, reason: 'error', error: 'boom' });
    expect(manager.getState(session.id)).toEqual(idleState(session.id));

    agent.runSession = async () => ({ reason: 'error' }) as RunOutcome;
    expect(await manager.start(session.id, { text: 'again' })).toEqual({ reason: 'error', error: 'Something went wrong.' });
    agent.runSession = async () => ({ reason: 'max_turns' });
    expect(await manager.start(session.id, { text: 'again' })).toEqual({ reason: 'max_turns' });
  });

  it('refuses to start invalid runs without emitting events', async () => {
    const chat = chatSession();
    const noModel = store.create({ mode: 'chat' }, settings);
    const noWorkspace = store.create({ mode: 'code', settings: { model: MODEL.name } }, settings);
    const wsDir = fs.mkdtempSync(path.join(tmp, 'ws-'));
    const goneWorkspace = store.create({ mode: 'code', workspace: wsDir, settings: { model: MODEL.name } }, settings);
    fs.rmSync(wsDir, { recursive: true, force: true });

    const before = events.length;
    expect(() => manager.start('missing', { text: 'hi' })).toThrow(/not found/i);
    expect(() => manager.start(chat.id, { text: '   ' })).toThrow(/message/i);
    expect(() => manager.start(noModel.id, { text: 'hi' })).toThrow('Choose a model first');
    expect(() => manager.start(noWorkspace.id, { text: 'hi' })).toThrow('Choose a project folder first');
    expect(() => manager.start(goneWorkspace.id, { text: 'hi' })).toThrow(/no longer exists/);
    expect(() =>
      manager.start(chat.id, { text: '', images: [{ name: 'x', mimeType: 'text/plain', dataBase64: 'aGVsbG8=' }] }),
    ).toThrow(/not an image/);
    expect(events.length).toBe(before);

    let release: (() => void) | null = null;
    agent.runSession = () =>
      new Promise<RunOutcome>((resolve) => {
        release = () => resolve({ reason: 'completed' });
      });
    const done = manager.start(chat.id, { text: 'one' });
    expect(() => manager.start(chat.id, { text: 'two' })).toThrow(/already in progress/);
    await until(() => release);
    release!();
    await done;
    agent.runSession = async () => ({ reason: 'completed' });
    await expect(manager.start(chat.id, { text: 'three' })).resolves.toEqual({ reason: 'completed' });
  });

  it('passes normalized images to the loop', async () => {
    const session = chatSession();
    let received: RunInput | null = null;
    agent.runSession = async (_ctx, input) => {
      received = input;
      return { reason: 'completed' };
    };
    await manager.start(session.id, {
      text: '',
      images: [{ name: 'shot.png', mimeType: '', dataBase64: 'data:image/png;base64,iVBOR\nw0KGgo=' }],
    });
    expect(received).toEqual({ text: '', images: [{ name: 'shot.png', mimeType: 'image/png', dataBase64: 'iVBORw0KGgo=' }] });
    expect(normalizeImages(undefined)).toEqual([]);
    expect(() => normalizeImages([{ dataBase64: '!!!' }])).toThrow(/base64/);
  });

  it('starts without model info when the lookup hangs', async () => {
    const session = chatSession();
    getModel = () => new Promise(() => {});
    let model: ModelInfo | null | undefined;
    agent.runSession = async (ctx) => {
      model = ctx.model;
      return { reason: 'completed' };
    };
    await manager.start(session.id, { text: 'hi' });
    expect(model).toBeNull();
  });

  it('force-finishes runs that ignore abort on shutdown', async () => {
    const session = chatSession();
    agent.runSession = () => new Promise<RunOutcome>(() => {});
    void manager.start(session.id, { text: 'hang' });
    await until(() => manager.isRunning(session.id));
    await manager.abortAll(100);
    expect(manager.isRunning(session.id)).toBe(false);
    expect(events.at(-1)).toEqual({ type: 'run_finished', sessionId: session.id, reason: 'aborted' });
  });

  it('does not recreate the file of a session deleted during its run', async () => {
    const session = chatSession();
    await store.flush(session.id);
    const file = path.join(tmp, 'sessions', `${session.id}.json`);
    agent.runSession = async (ctx) => {
      await ctx.requestPermission(PERMISSION).catch(() => undefined);
      pushUser(ctx, 'late');
      return { reason: 'aborted' };
    };
    const done = manager.start(session.id, { text: 'go' });
    await until(() => states(session.id).find((s) => s.pendingPermission));
    await store.delete(session.id);
    manager.abort(session.id);
    await done;
    await new Promise((r) => setTimeout(r, 40));
    await store.flushAll();
    expect(fs.existsSync(file)).toBe(false);
  });

  describe('compact', () => {
    function longSession(): Session {
      const s = chatSession();
      for (let i = 0; i < 4; i++) {
        s.messages.push({ id: `m_${i}`, role: 'user', content: `message ${i}`, createdAt: i });
      }
      return s;
    }

    it('runs compaction with status compacting and emits run end events', async () => {
      const session = longSession();
      let during: SessionRuntimeState | null = null;
      let promptError: unknown;
      agent.compactSession = async (ctx) => {
        during = manager.getState(ctx.session.id);
        promptError = await ctx.requestPermission(PERMISSION).catch((e: unknown) => e);
        const summary: SummaryMessage = { id: 'm_sum', role: 'summary', content: 'summary', replacedCount: 4, createdAt: 9 };
        ctx.session.messages = [summary];
        ctx.emit({ type: 'messages_replaced', sessionId: ctx.session.id, messages: ctx.session.messages });
        ctx.persist();
      };
      const result = await manager.compact(session.id);
      expect(result).toBe(session);
      expect(result.messages).toHaveLength(1);
      expect(during).toMatchObject({ running: true, status: 'compacting' });
      expect(promptError).toBeInstanceOf(Error);
      expect(events.slice(-2)).toEqual([
        { type: 'session_state', state: idleState(session.id) },
        { type: 'run_finished', sessionId: session.id, reason: 'completed' },
      ]);
    });

    it('refuses short, model-less, missing and running sessions', async () => {
      await expect(manager.compact('missing')).rejects.toMatchObject({ status: 404 });
      await expect(manager.compact(chatSession().id)).rejects.toMatchObject({ status: 400 });
      const noModel = store.create({ mode: 'chat' }, settings);
      for (let i = 0; i < 4; i++) noModel.messages.push({ id: `m_${i}`, role: 'user', content: 'x', createdAt: i });
      await expect(manager.compact(noModel.id)).rejects.toMatchObject({ status: 400 });

      const running = longSession();
      agent.runSession = async (ctx) => {
        await ctx.requestPermission(PERMISSION).catch(() => undefined);
        return { reason: 'aborted' };
      };
      const done = manager.start(running.id, { text: 'go' });
      await until(() => states(running.id).find((s) => s.pendingPermission));
      await expect(manager.compact(running.id)).rejects.toMatchObject({ status: 409 });
      expect(() => manager.start(running.id, { text: 'x' })).toThrow(/already in progress/);
      manager.abort(running.id);
      await done;
    });

    it('maps failures to HTTP errors and returns to idle', async () => {
      vi.spyOn(console, 'error').mockImplementation(() => {});
      const session = longSession();
      agent.compactSession = async () => {
        throw new Error('model exploded');
      };
      const error = await manager.compact(session.id).catch((e: unknown) => e);
      expect(error).toBeInstanceOf(HttpError);
      expect(error).toMatchObject({ status: 500, message: expect.stringContaining('model exploded') });
      expect(manager.getState(session.id)).toEqual(idleState(session.id));

      agent.compactSession = async () => {
        const err = new Error("Can't reach Ollama") as Error & { code: string };
        err.name = 'OllamaError';
        err.code = 'unreachable';
        throw err;
      };
      await expect(manager.compact(session.id)).rejects.toMatchObject({ status: 503 });
    });
  });
});
