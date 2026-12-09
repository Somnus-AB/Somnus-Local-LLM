import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { AssistantMessage, GlobalSettings, ModelInfo, ServerEvent, Session } from '../../src/shared/protocol';
import type { RunContext, RunInput, RunOutcome } from '../../src/server/agent/types';
import type { OllamaClient } from '../../src/server/ollama/types';

const agent = vi.hoisted(() => ({
  runSession: null as null | ((ctx: RunContext, input: RunInput) => Promise<RunOutcome>),
}));

vi.mock('../../src/server/agent/loop', () => ({
  runSession: (ctx: RunContext, input: RunInput) => {
    if (!agent.runSession) throw new Error('fake runSession not set');
    return agent.runSession(ctx, input);
  },
}));

vi.mock('../../src/server/agent/context', () => ({
  compactSession: () => Promise.resolve(),
  estimateTokens: (text: string) => Math.ceil(text.length / 3.5),
}));

import { defaultSettings } from '../../src/server/config';
import { RunManager, idleState } from '../../src/server/runs';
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

beforeEach(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-stop-'));
  store = new SessionStore(tmp, { debounceMs: 10 });
  store.load();
  events = [];
  settings = defaultSettings();
  const ollama = {
    baseUrl: 'http://fake',
    version: async () => '0.0.0',
    listModels: async () => [MODEL],
    getModel: async (name: string) => (name === MODEL.name ? MODEL : null),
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
    forceStopDelayMs: 200,
  });
  agent.runSession = null;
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

function chatSession(): Session {
  return store.create({ mode: 'chat', settings: { model: MODEL.name } }, settings);
}

function lastRunFinished(sessionId: string): Extract<ServerEvent, { type: 'run_finished' }> | undefined {
  return [...events].reverse().find((e) => e.type === 'run_finished' && e.sessionId === sessionId) as
    | Extract<ServerEvent, { type: 'run_finished' }>
    | undefined;
}

describe('forceStop', () => {
  it('force-finishes a hung run immediately (abort ignored)', async () => {
    const session = chatSession();
    agent.runSession = () => new Promise<RunOutcome>(() => {}); // never resolves, ignores abort
    void manager.start(session.id, { text: 'hang' });
    await until(() => manager.isRunning(session.id));

    expect(manager.forceStop(session.id)).toBe(true);
    expect(manager.isRunning(session.id)).toBe(false);
    expect(manager.getState(session.id)).toEqual(idleState(session.id));
    expect(lastRunFinished(session.id)).toEqual({ type: 'run_finished', sessionId: session.id, reason: 'aborted' });
    // a second force stop is a no-op
    expect(manager.forceStop(session.id)).toBe(false);
  });

  it('marks the in-flight assistant aborted and adds aborted results for unanswered tool calls', async () => {
    const session = chatSession();
    let signalAborted = false;
    agent.runSession = (ctx) => {
      const assistant: AssistantMessage = {
        id: 'm_a',
        role: 'assistant',
        content: 'partial answer',
        thinking: '',
        toolCalls: [
          { id: 'call_1', name: 'run_command', arguments: { command: 'sleep 999' } },
          { id: 'call_2', name: 'read_file', arguments: { path: 'x' } },
        ],
        model: MODEL.name,
        complete: false,
        thinkingMs: null,
        durationMs: null,
        usage: null,
        error: null,
        aborted: false,
        createdAt: Date.now(),
      };
      ctx.session.messages.push(assistant);
      ctx.emit({ type: 'message_added', sessionId: ctx.session.id, message: assistant });
      ctx.signal.addEventListener('abort', () => {
        signalAborted = true;
      });
      return new Promise<RunOutcome>(() => {}); // hang
    };
    void manager.start(session.id, { text: 'go' });
    await until(() => session.messages.some((m) => m.role === 'assistant'));

    manager.forceStop(session.id);
    expect(signalAborted).toBe(true);

    const assistant = session.messages.find((m) => m.role === 'assistant') as AssistantMessage;
    expect(assistant).toMatchObject({ complete: true, aborted: true, content: 'partial answer' });
    const toolResults = session.messages.filter((m) => m.role === 'tool');
    expect(toolResults).toHaveLength(2);
    expect(toolResults.map((t) => (t as { toolCallId: string }).toolCallId).sort()).toEqual(['call_1', 'call_2']);
    for (const t of toolResults) expect((t as { status: string }).status).toBe('aborted');
  });

  it('ignores late events and persists from the detached loop after force stop (generation guard)', async () => {
    const session = chatSession();
    let ctxRef: RunContext | null = null;
    agent.runSession = (ctx) =>
      new Promise<RunOutcome>(() => {
        ctxRef = ctx;
      });
    void manager.start(session.id, { text: 'go' });
    await until(() => ctxRef);

    manager.forceStop(session.id);
    const afterForce = events.length;

    // the detached loop keeps trying to write — all of it must be dropped
    ctxRef!.emit({ type: 'message_added', sessionId: session.id, message: { id: 'late', role: 'notice', level: 'info', content: 'late', createdAt: Date.now() } });
    ctxRef!.setStatus('generating');
    ctxRef!.persist();
    expect(events.length).toBe(afterForce);
    expect(manager.getState(session.id)).toEqual(idleState(session.id));
  });

  it('lets a new run start on the same session after a force stop', async () => {
    const session = chatSession();
    agent.runSession = () => new Promise<RunOutcome>(() => {});
    void manager.start(session.id, { text: 'first' });
    await until(() => manager.isRunning(session.id));
    manager.forceStop(session.id);

    agent.runSession = async () => ({ reason: 'completed' });
    await expect(manager.start(session.id, { text: 'second' })).resolves.toEqual({ reason: 'completed' });
  });

  it('returns false when there is no active run', () => {
    const session = chatSession();
    expect(manager.forceStop(session.id)).toBe(false);
    expect(manager.forceStop('missing')).toBe(false);
  });
});

describe('abort watchdog', () => {
  it('force-stops a run that ignores abort after the watchdog delay', async () => {
    const session = chatSession();
    agent.runSession = () => new Promise<RunOutcome>(() => {}); // ignores abort forever
    void manager.start(session.id, { text: 'hang' });
    await until(() => manager.isRunning(session.id));

    expect(manager.abort(session.id)).toBe(true);
    // still running right after abort (loop hasn't yielded)
    expect(manager.isRunning(session.id)).toBe(true);
    // the watchdog (200 ms here) force-stops it
    await until(() => !manager.isRunning(session.id), 2000);
    expect(lastRunFinished(session.id)).toEqual({ type: 'run_finished', sessionId: session.id, reason: 'aborted' });
  });

  it('does not force-stop a run that finishes on its own before the watchdog', async () => {
    const session = chatSession();
    let forceCount = 0;
    const realForceStop = manager.forceStop.bind(manager);
    vi.spyOn(manager, 'forceStop').mockImplementation((id: string) => {
      forceCount++;
      return realForceStop(id);
    });
    agent.runSession = async (ctx) => {
      // react to abort by returning promptly
      await new Promise<void>((resolve) => {
        if (ctx.signal.aborted) return resolve();
        ctx.signal.addEventListener('abort', () => resolve(), { once: true });
      });
      return { reason: 'aborted' };
    };
    void manager.start(session.id, { text: 'go' });
    await until(() => manager.isRunning(session.id));
    manager.abort(session.id);
    await until(() => !manager.isRunning(session.id));
    // give the watchdog window a chance to (wrongly) fire
    await new Promise((r) => setTimeout(r, 400));
    expect(forceCount).toBe(0);
  });
});

describe('runAndWait', () => {
  it('applies a per-run maxAgentTurns override and resolves with the outcome', async () => {
    const session = store.create({ mode: 'chat', settings: { model: MODEL.name } }, settings);
    let seenTurns: number | undefined;
    agent.runSession = async (ctx) => {
      seenTurns = ctx.settings.maxAgentTurns;
      return { reason: 'completed' };
    };
    const outcome = await manager.runAndWait(session.id, { text: 'go' }, { maxAgentTurns: 7 });
    expect(outcome).toEqual({ reason: 'completed' });
    expect(seenTurns).toBe(7);
    // the global settings are untouched
    expect(settings.maxAgentTurns).not.toBe(7);
  });

  it('applies a per-run permissionMode override to the session', async () => {
    const wsDir = fs.mkdtempSync(path.join(tmp, 'ws-'));
    const session = store.create({ mode: 'code', workspace: wsDir, settings: { model: MODEL.name, permissionMode: 'default' } }, settings);
    let seenMode: string | undefined;
    agent.runSession = async (ctx) => {
      seenMode = ctx.session.settings.permissionMode;
      return { reason: 'completed' };
    };
    await manager.runAndWait(session.id, { text: 'go' }, { permissionMode: 'bypass' });
    expect(seenMode).toBe('bypass');
  });

  it('refuses a second concurrent run on the same session', async () => {
    const session = chatSession();
    agent.runSession = () => new Promise<RunOutcome>(() => {});
    void manager.runAndWait(session.id, { text: 'one' });
    await until(() => manager.isRunning(session.id));
    expect(() => manager.runAndWait(session.id, { text: 'two' })).toThrow(/already in progress/);
    manager.forceStop(session.id);
  });
});
