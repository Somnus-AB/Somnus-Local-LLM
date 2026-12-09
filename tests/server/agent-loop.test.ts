import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';
import type {
  AssistantMessage,
  ChatMessage,
  GlobalSettings,
  ModelInfo,
  PermissionDecision,
  PermissionRequest,
  ServerEvent,
  Session,
  ToolResultMessage,
  UserMessage,
} from '../../src/shared/protocol';
import type { RunContext } from '../../src/server/agent/types';
import { classifyOllamaError } from '../../src/server/ollama/client';
import { OllamaError, type OllamaChatChunk, type OllamaChatRequest, type OllamaClient } from '../../src/server/ollama/types';
import type { PermissionCheckInput, PermissionVerdict, ToolContext, ToolDefinition, ToolResult } from '../../src/server/tools/types';
import {
  AUTO_COMPACT_MAX_FAILURES,
  AUTO_COMPACT_RETRY_TURNS,
  createRunSession,
  EMPTY_REPLY_NUDGE,
  isNoUserQueryError,
  isVerificationTool,
  needsVerifyNudge,
  VERIFY_NUDGE,
  isToolCallParseError,
  recoverToolCallFromParseError,
  TOOL_CALL_JSON_HINT,
  titleFromText,
  toolOutputCap,
  truncationFooter,
  validateArguments,
  withImageRefs,
  type AgentDeps,
} from '../../src/server/agent/loop';
import { SYNTHETIC_USER_SUFFIX } from '../../src/server/agent/context';
import { IMAGE_UNAVAILABLE_NOTE, INTERRUPTED_RESULT } from '../../src/server/agent/messages';
import type { OllamaMessage } from '../../src/server/ollama/types';
import { getDataDirOverride, restoreDataDirOverride, setDataDir } from '../../src/server/config';
import { makePng } from './vision-fixtures';

// ───────────────────────────── fixtures ─────────────────────────────

let ws: string;
beforeAll(() => {
  ws = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-loop-'));
  fs.writeFileSync(path.join(ws, 'a.ts'), 'export const a = 1;\n');
});
afterAll(() => fs.rmSync(ws, { recursive: true, force: true }));

const baseSettings: GlobalSettings = {
  ollamaUrl: 'http://127.0.0.1:11434',
  defaultChatModel: null,
  defaultCodeModel: null,
  defaultEffort: 'medium',
  defaultContextWindow: 8192,
  defaultPermissionMode: 'default',
  keepAlive: '5m',
  maxAgentTurns: 20,
  autoCompact: false,
  compactThreshold: 0.8,
  commandTimeoutMs: 120000,
  theme: 'system',
  recentWorkspaces: [],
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

const qwen: ModelInfo = {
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
const deepseek: ModelInfo = {
  ...qwen,
  name: 'deepseek-r1:8b',
  family: 'qwen3',
  capabilities: { completion: true, tools: false, thinking: true, vision: false },
};

type Step = OllamaChatChunk[] | Error | ((req: OllamaChatRequest, signal?: AbortSignal) => AsyncGenerator<OllamaChatChunk>);

function fakeOllama(steps: Step[]) {
  const requests: OllamaChatRequest[] = [];
  const client: OllamaClient = {
    baseUrl: 'http://fake',
    version: async () => '0.0.0',
    listModels: async () => [],
    getModel: async () => null,
    async *chatStream(req, signal) {
      requests.push(structuredClone(req));
      const step = steps.shift();
      if (step === undefined) throw new Error('unexpected extra model call');
      if (step instanceof Error) throw step;
      if (typeof step === 'function') {
        yield* step(req, signal);
        return;
      }
      for (const c of step) yield c;
    },
    async chat(req, signal) {
      let content = '';
      for await (const c of client.chatStream(req, signal)) content += c.message?.content ?? '';
      return { content, thinking: '', toolCalls: [], doneReason: 'stop', promptEvalCount: 1, evalCount: 1, evalDurationNs: 1 };
    },
  };
  return { client, requests };
}

const contentChunk = (content: string): OllamaChatChunk => ({ model: 'm', done: false, message: { role: 'assistant', content } });
const doneChunk = (promptTokens = 100): OllamaChatChunk => ({
  model: 'm',
  done: true,
  done_reason: 'stop',
  prompt_eval_count: promptTokens,
  eval_count: 20,
  eval_duration: 1_000_000_000,
});

function reply(o: {
  content?: string;
  thinking?: string;
  calls?: { name: string; arguments: unknown; id?: string }[];
  promptTokens?: number;
}): OllamaChatChunk[] {
  const chunks: OllamaChatChunk[] = [];
  if (o.thinking) chunks.push({ model: 'm', done: false, message: { role: 'assistant', content: '', thinking: o.thinking } });
  if (o.content) chunks.push(contentChunk(o.content));
  if (o.calls) {
    chunks.push({
      model: 'm',
      done: false,
      message: {
        role: 'assistant',
        content: '',
        tool_calls: o.calls.map((c, i) => ({
          id: c.id,
          function: { index: i, name: c.name, arguments: c.arguments as Record<string, unknown> | string },
        })),
      },
    });
  }
  chunks.push(doneChunk(o.promptTokens));
  return chunks;
}

function makeTool(name: string, overrides: Partial<ToolDefinition> = {}): ToolDefinition {
  return {
    name,
    description: `${name} tool`,
    parameters: {
      type: 'object',
      properties: { path: { type: 'string' }, limit: { type: 'integer' } },
      required: ['path'],
    },
    permission: 'read',
    allowedInPlanMode: true,
    describe: (a: { path?: string }) => `${name} ${a.path ?? ''}`.trim(),
    execute: vi.fn(async (args: { path?: string }): Promise<ToolResult> => ({ content: `ok ${args.path}` })),
    ...overrides,
  };
}

function makeDeps(
  tools: ToolDefinition[],
  check?: (input: PermissionCheckInput) => PermissionVerdict,
  extraKnown: ToolDefinition[] = [],
): AgentDeps {
  return {
    getToolsForMode: () => tools,
    getTool: (n) => [...tools, ...extraKnown].find((t) => t.name === n),
    toOllamaTools: (ts) =>
      ts.map((t) => ({
        type: 'function' as const,
        function: { name: t.name, description: t.description, parameters: t.parameters as unknown as Record<string, unknown> },
      })),
    checkPermission: check ?? (() => ({ action: 'allow' })),
    truncateMiddle: (text, max) => (text.length <= max ? text : `${text.slice(0, max - 20)}[… truncated …]`),
    getDataDir: () => ws,
  };
}

const ask = (rule = 'edit'): PermissionVerdict => ({
  action: 'ask',
  title: 'Edit file',
  description: 'b.ts',
  alwaysAllowRule: rule,
  alwaysAllowLabel: 'Always allow file edits in this session',
});

interface Harness {
  ctx: RunContext;
  events: ServerEvent[];
  session: Session;
  controller: AbortController;
  permissionRequests: Omit<PermissionRequest, 'requestId' | 'sessionId'>[];
  questions: { toolCallId: string; question: string; options: string[] }[];
}

function harness(o: {
  client: OllamaClient;
  model?: ModelInfo | null;
  existing?: Session;
  session?: Partial<Session>;
  sessionSettings?: Partial<Session['settings']>;
  settings?: Partial<GlobalSettings>;
  permission?: (req: Omit<PermissionRequest, 'requestId' | 'sessionId'>, h: Harness) => Promise<{ decision: PermissionDecision; feedback?: string }>;
  question?: (req: { toolCallId: string; question: string; options: string[] }) => Promise<string>;
  onEvent?: (e: ServerEvent, h: Harness) => void;
}): Harness {
  const controller = new AbortController();
  const session: Session = o.existing ?? {
    id: 's1',
    mode: 'code',
    title: 'New session',
    createdAt: 0,
    updatedAt: 0,
    workspace: ws,
    settings: { model: 'qwen3-vl:latest', effort: 'medium', contextWindow: 8192, temperature: null, permissionMode: 'default', ...o.sessionSettings },
    messages: [],
    todos: [],
    allowRules: [],
    lastUsage: null,
    ...o.session,
  };
  const h = { events: [] as ServerEvent[], session, controller, permissionRequests: [], questions: [] } as unknown as Harness;
  const push = (e: ServerEvent) => {
    const copy = structuredClone(e);
    h.events.push(copy);
    o.onEvent?.(copy, h);
  };
  h.ctx = {
    session,
    settings: { ...baseSettings, ...o.settings },
    model: o.model === undefined ? qwen : o.model,
    ollama: o.client,
    signal: controller.signal,
    emit: push,
    setStatus: (status, detail) =>
      push({
        type: 'session_state',
        state: { sessionId: session.id, running: true, status, statusDetail: detail ?? null, pendingPermission: null, pendingQuestion: null, startedAt: 0 },
      }),
    requestPermission: async (req) => {
      h.permissionRequests.push(req);
      return o.permission ? o.permission(req, h) : { decision: 'allow_once' };
    },
    askQuestion: async (req) => {
      h.questions.push(req);
      return o.question ? o.question(req) : 'yes';
    },
    persist: vi.fn(),
  };
  return h;
}

function trace(events: ServerEvent[]): string[] {
  const out: string[] = [];
  for (const e of events) {
    let label: string;
    switch (e.type) {
      case 'session_state':
        label = `state:${e.state.status}`;
        break;
      case 'message_added':
        label = `added:${e.message.role}`;
        break;
      case 'message_updated':
        label = `updated:${e.message.role}`;
        break;
      case 'message_delta':
        label = 'delta';
        break;
      default:
        label = e.type;
    }
    if (label === 'delta' && out[out.length - 1] === 'delta') continue;
    out.push(label);
  }
  return out;
}

const toolResults = (s: Session) => s.messages.filter((m): m is ToolResultMessage => m.role === 'tool');
const assistants = (s: Session) => s.messages.filter((m): m is AssistantMessage => m.role === 'assistant');

// ───────────────────────────── tests ─────────────────────────────

describe('runSession — tool loop', () => {
  it('runs tool call → result → final answer with the exact event order', async () => {
    const readFile = makeTool('read_file');
    const { client, requests } = fakeOllama([
      reply({ thinking: 'Let me read it', calls: [{ id: 'call_abc', name: 'read_file', arguments: { path: 'a.ts' } }], promptTokens: 1200 }),
      reply({ content: 'The file says ok', promptTokens: 1300 }),
    ]);
    const h = harness({ client });
    const outcome = await createRunSession(makeDeps([readFile]))(h.ctx, { text: 'Read a.ts\nplease' });

    expect(outcome).toEqual({ reason: 'completed' });
    expect(trace(h.events)).toEqual([
      'state:waiting_model',
      'added:user',
      'added:assistant',
      'state:thinking',
      'delta',
      'updated:assistant',
      'usage',
      'state:running_tool',
      'added:tool',
      'added:assistant',
      'state:waiting_model',
      'state:generating',
      'delta',
      'updated:assistant',
      'usage',
    ]);
    const running = h.events.find((e) => e.type === 'session_state' && e.state.status === 'running_tool');
    expect(running?.type === 'session_state' && running.state.statusDetail).toBe('read_file a.ts');

    expect(h.session.title).toBe('Read a.ts');
    expect(h.session.messages.map((m) => m.role)).toEqual(['user', 'assistant', 'tool', 'assistant']);
    const [a1, a2] = assistants(h.session);
    expect(a1).toMatchObject({
      complete: true,
      thinking: 'Let me read it',
      content: '',
      toolCalls: [{ id: 'call_abc', name: 'read_file', arguments: { path: 'a.ts' } }],
      usage: { promptTokens: 1200, completionTokens: 20, contextWindow: 8192, tokensPerSecond: 20 },
    });
    expect(typeof a1.thinkingMs).toBe('number');
    expect(a2.content).toBe('The file says ok');
    expect(toolResults(h.session)[0]).toMatchObject({ toolCallId: 'call_abc', toolName: 'read_file', status: 'ok', content: 'ok a.ts' });
    expect(h.session.lastUsage?.promptTokens).toBe(1300);

    expect(readFile.execute).toHaveBeenCalledTimes(1);
    const [args, toolCtx] = vi.mocked(readFile.execute).mock.calls[0] as [unknown, ToolContext];
    expect(args).toEqual({ path: 'a.ts' });
    expect(toolCtx.workspace).toBe(ws);
    expect(toolCtx.maxOutputChars).toBe(4000);

    expect(requests).toHaveLength(2);
    expect(requests[0]).toMatchObject({ model: 'qwen3-vl:latest', stream: true, think: 'medium', keep_alive: '5m', options: { num_ctx: 8192 } });
    expect(requests[0].tools?.map((t) => t.function.name)).toEqual(['read_file']);
    expect(requests[0].messages[0].role).toBe('system');
    expect(requests[0].messages[0].content).toContain('You are Somnus, the autonomous developer agent of Somnus AI DevTool');
    expect(requests[0].messages[1]).toEqual({ role: 'user', content: 'Read a.ts\nplease' });
    expect(requests[1].messages.slice(2)).toEqual([
      {
        role: 'assistant',
        content: '',
        thinking: 'Let me read it',
        tool_calls: [{ id: 'call_abc', function: { name: 'read_file', arguments: { path: 'a.ts' } } }],
      },
      { role: 'tool', tool_name: 'read_file', tool_call_id: 'call_abc', content: 'ok a.ts' },
    ]);
    // the system prompt is stable across turns (keeps Ollama's prompt cache warm)
    expect(requests[1].messages[0].content).toBe(requests[0].messages[0].content);
    expect(h.ctx.persist).toHaveBeenCalled();
  });

  it('chat mode: one call, no tools, <think> tags routed to thinking, deps never loaded', async () => {
    const { client, requests } = fakeOllama([
      [contentChunk('<think>pon'), contentChunk('dering</think>'), contentChunk('Hello!'), doneChunk()],
    ]);
    const h = harness({ client, session: { mode: 'chat', title: 'New chat', workspace: null }, sessionSettings: { effort: 'off', temperature: 0.7 } });
    const outcome = await createRunSession(() => Promise.reject(new Error('deps must not load in chat mode')))(h.ctx, { text: 'Hi there' });
    expect(outcome).toEqual({ reason: 'completed' });
    expect(requests).toHaveLength(1);
    expect(requests[0].tools).toBeUndefined();
    expect(requests[0].think).toBe(false);
    expect(requests[0].options).toEqual({ num_ctx: 8192, temperature: 0.7 });
    expect(requests[0].messages[0].content).toContain('You are Somnus, a helpful assistant in Somnus AI DevTool');
    const [a] = assistants(h.session);
    expect(a.thinking).toBe('pondering');
    expect(a.content).toBe('Hello!');
    const deltas = h.events.filter((e): e is Extract<ServerEvent, { type: 'message_delta' }> => e.type === 'message_delta');
    expect(deltas.map((d) => d.content ?? '').join('')).toBe('Hello!');
    expect(deltas.map((d) => d.thinking ?? '').join('')).toBe('pondering');
    expect(h.session.title).toBe('Hi there');
  });

  it('parses native string arguments and keeps tool call ids unique across turns', async () => {
    const readFile = makeTool('read_file');
    const { client } = fakeOllama([
      reply({ calls: [{ id: 'call_1', name: 'read_file', arguments: '{"path": "a.ts"}' }] }),
      reply({ calls: [{ id: 'call_1', name: 'read_file', arguments: { path: 'b.ts' } }] }),
      reply({ content: 'done' }),
    ]);
    const h = harness({ client });
    await createRunSession(makeDeps([readFile]))(h.ctx, { text: 'go' });
    const [a1, a2] = assistants(h.session);
    expect(a1.toolCalls[0]).toEqual({ id: 'call_1', name: 'read_file', arguments: { path: 'a.ts' } });
    expect(a2.toolCalls[0].id).not.toBe('call_1');
    expect(a2.toolCalls[0].id).toMatch(/^call_/);
    expect(toolResults(h.session).map((t) => t.toolCallId)).toEqual([a1.toolCalls[0].id, a2.toolCalls[0].id]);
  });

  it('reports unknown tools, unavailable tools, invalid and unparseable arguments; coerces types', async () => {
    const readFile = makeTool('read_file');
    const writeFile = makeTool('write_file');
    const { client } = fakeOllama([
      reply({
        calls: [
          { name: 'nope', arguments: {} },
          { name: 'write_file', arguments: { path: 'x' } },
          { name: 'read_file', arguments: {} },
          { name: 'read_file', arguments: '{bad json' },
          { name: 'read_file', arguments: { path: 'a.ts', limit: '10' } },
        ],
      }),
      reply({ content: 'done' }),
    ]);
    const h = harness({ client, sessionSettings: { permissionMode: 'plan' } });
    const outcome = await createRunSession(makeDeps([readFile], undefined, [writeFile]))(h.ctx, { text: 'go' });
    expect(outcome.reason).toBe('completed');
    const results = toolResults(h.session);
    expect(results.map((r) => r.status)).toEqual(['error', 'error', 'error', 'error', 'ok']);
    expect(results[0].content).toBe('Error: unknown tool "nope". Available tools: read_file.');
    expect(results[1].content).toContain('not available in plan mode');
    expect(results[2].content).toContain('missing required parameter "path"');
    expect(results[2].content).toContain('Expected parameters: path (string, required), limit (integer)');
    expect(results[3].content).toContain('could not parse the tool call to read_file');
    expect(readFile.execute).toHaveBeenCalledTimes(1);
    expect(vi.mocked(readFile.execute).mock.calls[0][0]).toEqual({ path: 'a.ts', limit: 10 });
    expect(writeFile.execute).not.toHaveBeenCalled();
  });

  it('streams tool output, updates todos, asks questions, handles thrown errors and truncates output', async () => {
    let h!: Harness;
    const todo = makeTool('todo_write', {
      execute: vi.fn(async (_args: unknown, ctx: ToolContext): Promise<ToolResult> => {
        ctx.onOutput('line1\n');
        ctx.onOutput('line2\n');
        ctx.setTodos([{ id: 't1', content: 'Write tests', status: 'in_progress' }]);
        const answer = await ctx.askUser('Which one?', ['a', 'b']);
        return { content: `answer ${answer} ${'z'.repeat(10000)}`, display: { kind: 'text', text: 'shown' } };
      }),
    });
    const boom = makeTool('boom', {
      execute: vi.fn(async () => {
        throw new Error('kaboom');
      }),
    });
    const { client } = fakeOllama([
      reply({ calls: [{ name: 'todo_write', arguments: { path: 'p' } }, { name: 'boom', arguments: { path: 'q' } }] }),
      reply({ content: 'ok' }),
      // the todo stays in_progress, so the intent nudge (SPEC-PHASE3 §11.3) asks twice more before the run ends
      reply({ content: 'ok' }),
      reply({ content: 'ok' }),
    ]);
    h = harness({ client, sessionSettings: { contextWindow: 4096 }, question: async () => 'b' });
    const outcome = await createRunSession(makeDeps([todo, boom]))(h.ctx, { text: 'plan' });
    expect(outcome.reason).toBe('completed');

    const firstToolAdded = h.events.findIndex((e) => e.type === 'message_added' && e.message.role === 'tool');
    const outputs = h.events
      .map((e, i) => ({ e, i }))
      .filter((x): x is { e: Extract<ServerEvent, { type: 'tool_output' }>; i: number } => x.e.type === 'tool_output');
    expect(outputs.map((x) => x.e.chunk).join('')).toBe('line1\nline2\n');
    expect(outputs.every((x) => x.i < firstToolAdded)).toBe(true);
    expect(h.events.some((e) => e.type === 'todos_updated' && e.todos[0].content === 'Write tests')).toBe(true);
    expect(h.session.todos).toEqual([{ id: 't1', content: 'Write tests', status: 'in_progress' }]);
    const call = assistants(h.session)[0].toolCalls[0];
    expect(h.questions).toEqual([{ toolCallId: call.id, question: 'Which one?', options: ['a', 'b'] }]);

    const [r1, r2] = toolResults(h.session);
    expect(r1.status).toBe('ok');
    expect(r1.content.startsWith('answer b')).toBe(true);
    expect(r1.content.length).toBeLessThanOrEqual(4000);
    expect(r1.display).toEqual({ kind: 'text', text: 'shown' });
    expect(r2).toMatchObject({ status: 'error', content: 'Error: kaboom' });
  });

  it('records a permission-check denial and continues', async () => {
    const edit = makeTool('write_file', { permission: 'edit' });
    const { client, requests } = fakeOllama([
      reply({ calls: [{ name: 'write_file', arguments: { path: 'b.ts' } }] }),
      reply({ content: 'Here is my plan' }),
    ]);
    const h = harness({ client });
    const outcome = await createRunSession(makeDeps([edit], () => ({ action: 'deny', reason: 'Plan mode is on: file changes are not allowed.' })))(h.ctx, { text: 'x' });
    expect(outcome.reason).toBe('completed');
    expect(toolResults(h.session)[0]).toMatchObject({ status: 'denied', content: 'Plan mode is on: file changes are not allowed.' });
    expect(edit.execute).not.toHaveBeenCalled();
    expect(requests).toHaveLength(2);
  });

  it('runs text-protocol models (no native tools) with fenced/tagged calls', async () => {
    const readFile = makeTool('read_file');
    const { client, requests } = fakeOllama([
      [contentChunk('Reading.\n```json\n{"name": "read_file", "arguments": {"path": "a.ts"}}\n```'), doneChunk()],
      reply({ content: 'The file exports a.' }),
    ]);
    const h = harness({ client, model: deepseek, sessionSettings: { model: 'deepseek-r1:8b' } });
    const outcome = await createRunSession(makeDeps([readFile]))(h.ctx, { text: 'what does a.ts export?' });
    expect(outcome.reason).toBe('completed');
    expect(requests[0].tools).toBeUndefined();
    expect(requests[0].messages[0].content).toContain('After a tool call, stop and wait for the <tool_result>.');
    const [a1] = assistants(h.session);
    expect(a1.content).toBe('Reading.');
    expect(a1.toolCalls).toHaveLength(1);
    expect(readFile.execute).toHaveBeenCalledTimes(1);
    const last = requests[1].messages[requests[1].messages.length - 1];
    expect(last.role).toBe('user');
    expect(last.content).toContain(`<tool_result name="read_file" id="${a1.toolCalls[0].id}">\nok a.ts\n</tool_result>`);
    expect(requests[1].messages[2].content).toContain('<tool_call>');
  });
});

describe('runSession — permissions', () => {
  it('deny without feedback denies the whole batch and stops', async () => {
    const edit = makeTool('write_file', { permission: 'edit' });
    const { client, requests } = fakeOllama([
      reply({ calls: [{ name: 'write_file', arguments: { path: 'a' } }, { name: 'write_file', arguments: { path: 'b' } }] }),
    ]);
    const h = harness({ client, permission: async () => ({ decision: 'deny' }) });
    const outcome = await createRunSession(makeDeps([edit], () => ask()))(h.ctx, { text: 'x' });
    expect(outcome).toEqual({ reason: 'completed' });
    expect(toolResults(h.session).map((r) => [r.status, r.content])).toEqual([
      ['denied', 'The user denied this action.'],
      ['denied', 'The user denied this action.'],
    ]);
    expect(h.permissionRequests).toHaveLength(1);
    expect(edit.execute).not.toHaveBeenCalled();
    expect(requests).toHaveLength(1);
  });

  it('deny with feedback passes it to the model and continues', async () => {
    const edit = makeTool('write_file', { permission: 'edit' });
    const readFile = makeTool('read_file');
    const { client, requests } = fakeOllama([
      reply({ calls: [{ name: 'write_file', arguments: { path: 'a' } }, { name: 'read_file', arguments: { path: 'b' } }] }),
      reply({ content: 'OK, using yarn.' }),
    ]);
    const h = harness({ client, permission: async () => ({ decision: 'deny', feedback: '  use yarn instead ' }) });
    const outcome = await createRunSession(makeDeps([edit, readFile], (i) => (i.tool.name === 'write_file' ? ask() : { action: 'allow' })))(h.ctx, {
      text: 'x',
    });
    expect(outcome).toEqual({ reason: 'completed' });
    const results = toolResults(h.session);
    expect(results[0]).toMatchObject({ status: 'denied', content: 'The user denied this action and said: use yarn instead' });
    expect(results[1].status).toBe('denied');
    expect(requests).toHaveLength(2);
    expect(requests[1].messages.some((m) => m.role === 'tool' && m.content.includes('use yarn instead'))).toBe(true);
    expect(assistants(h.session)[1].content).toBe('OK, using yarn.');
  });

  it('allow_always adds the rule once (deduped) and later calls are auto-allowed', async () => {
    const cmd = makeTool('run_command', {
      permission: 'execute',
      preview: vi.fn(async () => ({ kind: 'text' as const, text: 'npm test' })),
    });
    const { client } = fakeOllama([
      reply({ calls: [{ name: 'run_command', arguments: { path: 'npm test' } }, { name: 'run_command', arguments: { path: 'npm test' } }] }),
      reply({ content: 'Tests pass.' }),
    ]);
    const h = harness({ client, permission: async () => ({ decision: 'allow_always' }) });
    const check = (i: PermissionCheckInput): PermissionVerdict =>
      i.allowRules.includes('execute:npm test')
        ? { action: 'allow' }
        : {
            action: 'ask',
            title: 'Run command',
            description: 'b.ts',
            alwaysAllowRule: 'execute:npm test',
            alwaysAllowLabel: 'Always allow file edits in this session',
          };
    const outcome = await createRunSession(makeDeps([cmd], check))(h.ctx, { text: 'run tests' });
    expect(outcome.reason).toBe('completed');
    expect(h.session.allowRules).toEqual(['execute:npm test']);
    expect(h.permissionRequests).toHaveLength(1);
    const call = assistants(h.session)[0].toolCalls[0];
    expect(h.permissionRequests[0]).toEqual({
      toolCallId: call.id,
      toolName: 'run_command',
      args: { path: 'npm test' },
      title: 'Run command',
      description: 'b.ts',
      preview: { kind: 'text', text: 'npm test' },
      alwaysAllowLabel: 'Always allow file edits in this session',
    });
    expect(cmd.execute).toHaveBeenCalledTimes(2);
  });

  it('a failing permission prompt (not an abort) ends with an error and a valid history', async () => {
    const edit = makeTool('write_file', { permission: 'edit' });
    const { client } = fakeOllama([reply({ calls: [{ name: 'write_file', arguments: { path: 'a' } }] })]);
    const h = harness({ client, permission: () => Promise.reject(new Error('socket closed')) });
    const outcome = await createRunSession(makeDeps([edit], () => ask()))(h.ctx, { text: 'x' });
    expect(outcome.reason).toBe('error');
    expect(outcome.error).toContain('socket closed');
    expect(toolResults(h.session)[0]).toMatchObject({ status: 'error', content: 'Not executed: socket closed' });
    expect(h.session.messages[h.session.messages.length - 1]).toMatchObject({ role: 'notice', level: 'error' });
  });
});

describe('runSession — aborts', () => {
  it('abort mid-stream keeps the partial text and the next run works', async () => {
    const { client, requests } = fakeOllama([
      async function* () {
        yield contentChunk('Hel');
        yield contentChunk('lo');
        await new Promise(() => {});
      },
      reply({ content: 'Recovered' }),
    ]);
    const run = createRunSession(makeDeps([makeTool('read_file')]));
    const h = harness({
      client,
      onEvent: (e, hh) => {
        if (e.type === 'message_delta') hh.controller.abort();
      },
    });
    const outcome = await run(h.ctx, { text: 'Say hello' });
    expect(outcome).toEqual({ reason: 'aborted' });
    const [a] = assistants(h.session);
    expect(a).toMatchObject({ aborted: true, complete: true, content: 'Hel' });
    const lastUpdate = [...h.events].reverse().find((e) => e.type === 'message_updated');
    expect(lastUpdate?.type === 'message_updated' && lastUpdate.message).toMatchObject({ id: a.id, aborted: true });

    const h2 = harness({ client, existing: h.session });
    const outcome2 = await run(h2.ctx, { text: 'Try again' });
    expect(outcome2).toEqual({ reason: 'completed' });
    expect(requests[1].messages.slice(1)).toEqual([
      { role: 'user', content: 'Say hello' },
      { role: 'assistant', content: 'Hel' },
      { role: 'user', content: 'Try again' },
    ]);
  });

  it('abort before the first token (model still loading) returns promptly', async () => {
    const { client } = fakeOllama([
      async function* () {
        await new Promise(() => {});
        yield contentChunk('never');
      },
    ]);
    const h = harness({ client });
    setTimeout(() => h.controller.abort(), 20);
    const outcome = await createRunSession(makeDeps([]))(h.ctx, { text: 'hi' });
    expect(outcome.reason).toBe('aborted');
    expect(assistants(h.session)[0]).toMatchObject({ aborted: true, complete: true, content: '' });
  });

  it('abort during a tool gives every unfinished call an aborted result', async () => {
    let h!: Harness;
    const cmd = makeTool('run_command', {
      permission: 'execute',
      execute: vi.fn((_args: unknown, ctx: ToolContext) => {
        ctx.onOutput('starting\n');
        setTimeout(() => h.controller.abort(), 10);
        return new Promise<ToolResult>(() => {});
      }),
    });
    const { client, requests } = fakeOllama([
      reply({ calls: [{ name: 'run_command', arguments: { path: 'npm run dev' } }, { name: 'run_command', arguments: { path: 'echo hi' } }] }),
    ]);
    h = harness({ client });
    const outcome = await createRunSession(makeDeps([cmd]))(h.ctx, { text: 'start it' });
    expect(outcome).toEqual({ reason: 'aborted' });
    expect(toolResults(h.session).map((r) => [r.status, r.content])).toEqual([
      ['aborted', INTERRUPTED_RESULT],
      ['aborted', INTERRUPTED_RESULT],
    ]);
    expect(cmd.execute).toHaveBeenCalledTimes(1);
    expect(h.events.some((e) => e.type === 'tool_output' && e.chunk === 'starting\n')).toBe(true);
    expect(requests).toHaveLength(1);
  });

  it('abort while waiting for permission', async () => {
    const edit = makeTool('write_file', { permission: 'edit' });
    const { client } = fakeOllama([reply({ calls: [{ name: 'write_file', arguments: { path: 'b.ts' } }] })]);
    const h = harness({
      client,
      permission: (_req, hh) =>
        new Promise((_resolve, reject) => {
          hh.controller.signal.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')));
          setTimeout(() => hh.controller.abort(), 5);
        }),
    });
    const outcome = await createRunSession(makeDeps([edit], () => ask()))(h.ctx, { text: 'x' });
    expect(outcome).toEqual({ reason: 'aborted' });
    expect(toolResults(h.session)).toHaveLength(1);
    expect(toolResults(h.session)[0]).toMatchObject({ status: 'aborted', content: INTERRUPTED_RESULT });
    expect(edit.execute).not.toHaveBeenCalled();
  });
});

describe('runSession — guards & recovery', () => {
  it('loop guard: error on the 3rd identical call, stop on the 5th', async () => {
    const readFile = makeTool('read_file');
    const same = () => reply({ calls: [{ name: 'read_file', arguments: { path: 'same.ts' } }] });
    const { client, requests } = fakeOllama([same(), same(), same(), same(), same()]);
    const h = harness({ client });
    const outcome = await createRunSession(makeDeps([readFile]))(h.ctx, { text: 'x' });
    expect(outcome).toEqual({ reason: 'completed' });
    expect(requests).toHaveLength(5);
    expect(readFile.execute).toHaveBeenCalledTimes(2);
    const results = toolResults(h.session);
    expect(results.map((r) => r.status)).toEqual(['ok', 'ok', 'error', 'error', 'error']);
    expect(results[2].content).toBe(
      'You already called read_file with the same arguments 3 times. Stop repeating it; try a different approach or answer.',
    );
    const notice = h.session.messages[h.session.messages.length - 1];
    expect(notice).toMatchObject({ role: 'notice', level: 'warning' });
    expect(notice.content).toContain('5 times');
  });

  it('stops after maxAgentTurns with a notice', async () => {
    const readFile = makeTool('read_file');
    const { client, requests } = fakeOllama([
      reply({ calls: [{ name: 'read_file', arguments: { path: 'a' } }] }),
      reply({ calls: [{ name: 'read_file', arguments: { path: 'b' } }] }),
    ]);
    const h = harness({ client, settings: { maxAgentTurns: 2 } });
    const outcome = await createRunSession(makeDeps([readFile]))(h.ctx, { text: 'x' });
    expect(outcome).toEqual({ reason: 'max_turns' });
    expect(requests).toHaveLength(2);
    expect(h.session.messages[h.session.messages.length - 1]).toMatchObject({
      role: 'notice',
      content: 'Stopped after 2 steps. Send a message to continue.',
    });
  });

  it('nudges once after an empty reply', async () => {
    const { client, requests } = fakeOllama([[doneChunk()], reply({ content: 'Final answer' })]);
    const h = harness({ client });
    const outcome = await createRunSession(makeDeps([makeTool('read_file')]))(h.ctx, { text: 'x' });
    expect(outcome).toEqual({ reason: 'completed' });
    expect(requests).toHaveLength(2);
    expect(requests[1].messages[requests[1].messages.length - 1]).toEqual({ role: 'user', content: `x\n\n${EMPTY_REPLY_NUDGE}` });
    expect(h.session.messages.map((m) => m.role)).toEqual(['user', 'assistant']);
    expect(assistants(h.session)[0].content).toBe('Final answer');
    expect(h.events.some((e) => e.type === 'messages_replaced')).toBe(true);
  });

  it('does not nudge twice', async () => {
    const { client, requests } = fakeOllama([[doneChunk()], [doneChunk()]]);
    const h = harness({ client });
    const outcome = await createRunSession(makeDeps([]))(h.ctx, { text: 'x' });
    expect(outcome).toEqual({ reason: 'completed' });
    expect(requests).toHaveLength(2);
  });

  it('retries without think when the model does not support thinking', async () => {
    const { client, requests } = fakeOllama([
      new OllamaError('"qwen3-vl:latest" does not support thinking', 400, 'think_unsupported'),
      reply({ content: 'hi' }),
    ]);
    const h = harness({ client });
    const outcome = await createRunSession(makeDeps([]))(h.ctx, { text: 'x' });
    expect(outcome).toEqual({ reason: 'completed' });
    expect(requests[0].think).toBe('medium');
    expect('think' in requests[1]).toBe(false);
    expect(assistants(h.session)).toHaveLength(1);
    expect(h.session.messages.some((m) => m.role === 'notice')).toBe(false);
  });

  it('switches to the text protocol when tools are unsupported', async () => {
    const readFile = makeTool('read_file');
    const { client, requests } = fakeOllama([
      new OllamaError('gemma3:4b does not support tools', 400, 'tools_unsupported'),
      [contentChunk('Reading.\n<tool_call>{"name": "read_file", "arguments": {"path": "a.ts"}}</tool_call>'), doneChunk()],
      reply({ content: 'Done' }),
    ]);
    const h = harness({ client });
    const outcome = await createRunSession(makeDeps([readFile]))(h.ctx, { text: 'x' });
    expect(outcome).toEqual({ reason: 'completed' });
    expect(requests[0].tools).toHaveLength(1);
    expect(requests[1].tools).toBeUndefined();
    expect(requests[1].messages[0].content).toContain('<tool_call>');
    expect(assistants(h.session)[0]).toMatchObject({ content: 'Reading.' });
    expect(readFile.execute).toHaveBeenCalledTimes(1);
    expect(requests[2].messages[requests[2].messages.length - 1].content).toContain('<tool_result name="read_file"');
  });

  const toolParseError = () => new OllamaError("invalid character '\\n' in string literal", 200, 'other');
  const textCall = (p: string) => [contentChunk(`<tool_call>{"name": "read_file", "arguments": {"path": "${p}"}}</tool_call>`), doneChunk()];

  it('retries a turn with the text protocol when Ollama cannot parse a native tool call', async () => {
    const readFile = makeTool('read_file');
    const { client, requests } = fakeOllama([
      async function* () {
        yield { model: 'm', done: false, message: { role: 'assistant', content: '', thinking: 'a long thought' } };
        throw toolParseError();
      },
      textCall('a.ts'),
      reply({ calls: [{ name: 'read_file', arguments: { path: 'b.ts' } }] }),
      reply({ content: 'Done' }),
    ]);
    const h = harness({ client });
    const outcome = await createRunSession(makeDeps([readFile]))(h.ctx, { text: 'x' });
    expect(outcome).toEqual({ reason: 'completed' });
    expect(requests).toHaveLength(4);
    expect(requests[0].tools).toHaveLength(1);
    expect(requests[1].tools).toBeUndefined();
    expect(requests[1].messages[0].content).toContain('<tool_call>');
    // the next turn goes back to native tool calling
    expect(requests[2].tools).toHaveLength(1);
    expect(requests[2].messages[0].content).not.toContain('<tool_call>');
    expect(requests[2].messages.some((m) => m.role === 'tool')).toBe(true);
    expect(readFile.execute).toHaveBeenCalledTimes(2);
    const [first] = assistants(h.session);
    expect(first).toMatchObject({ thinking: '', content: '', error: null, complete: true });
    expect(first.toolCalls.map((c) => c.arguments)).toEqual([{ path: 'a.ts' }]);
    expect(h.session.messages.some((m) => m.role === 'notice')).toBe(false);
  });

  it('keeps the text protocol after repeated tool-call parse errors, and retries only once per turn', async () => {
    const readFile = makeTool('read_file');
    const { client, requests } = fakeOllama([toolParseError(), textCall('a.ts'), toolParseError(), textCall('b.ts'), reply({ content: 'Done' })]);
    const h = harness({ client });
    expect(await createRunSession(makeDeps([readFile]))(h.ctx, { text: 'x' })).toEqual({ reason: 'completed' });
    expect(requests.map((r) => (r.tools ? 'native' : 'text'))).toEqual(['native', 'text', 'native', 'text', 'text']);

    // native → text protocol → one retry with a hint on writing valid JSON → the turn fails
    const { client: c2, requests: r2 } = fakeOllama([toolParseError(), toolParseError(), toolParseError()]);
    const h2 = harness({ client: c2 });
    const outcome = await createRunSession(makeDeps([readFile]))(h2.ctx, { text: 'x' });
    expect(r2).toHaveLength(3);
    expect(JSON.stringify(r2[2].messages)).toContain('could not be parsed');
    expect(outcome.reason).toBe('error');
    expect(outcome.error).toContain('invalid character');
  });

  // The exact shape Ollama streams back when gpt-oss writes a multi-line file with raw line breaks (run 117667ce).
  const ENV_CLIENT = "import json, os, urllib.request, urllib.error\n\nBASE_URL = os.environ.get('BASE_URL', 'http://127.0.0.1:3000')\n\ndef get(path):\n    with urllib.request.urlopen(BASE_URL + path) as r:\n        return json.loads(r.read())\n";
  const rawParseError = (raw: string, reason = "invalid character '\\n' in string literal") => {
    const message = `error parsing tool call: raw='${raw}', err=${reason}`;
    return new OllamaError(message, 200, classifyOllamaError(null, message));
  };
  const writeFileTool = () =>
    makeTool('write_file', {
      permission: 'edit',
      allowedInPlanMode: false,
      parameters: { type: 'object', properties: { path: { type: 'string' }, content: { type: 'string' } }, required: ['path', 'content'] },
    });
  const editFileTool = () =>
    makeTool('edit_file', {
      permission: 'edit',
      allowedInPlanMode: false,
      parameters: {
        type: 'object',
        properties: { path: { type: 'string' }, old_string: { type: 'string' }, new_string: { type: 'string' } },
        required: ['path', 'old_string', 'new_string'],
      },
    });

  it('recovers a native call that Ollama rejected for raw line breaks and runs it as intended', async () => {
    const writeFile = writeFileTool();
    const readFile = makeTool('read_file');
    const raw = `{"path": ".localclaude/live/env_client.py","content":"${ENV_CLIENT}"} `;
    // "memory", "not found" and "ECONNREFUSED" in the file must not change how the error is handled
    const noisy = raw.replace('BASE_URL = ', '# not found / out of memory / ECONNREFUSED\nBASE_URL = ');
    const { client, requests } = fakeOllama([
      async function* () {
        yield { model: 'm', done: false, message: { role: 'assistant', content: '', thinking: 'Write the client.' } };
        throw rawParseError(noisy);
      },
      reply({ content: 'Written.' }),
    ]);
    const h = harness({ client });
    const outcome = await createRunSession(makeDeps([readFile, writeFile, editFileTool()]))(h.ctx, { text: 'build the env client' });
    expect(outcome).toEqual({ reason: 'completed' });
    expect(requests).toHaveLength(2);
    expect(writeFile.execute).toHaveBeenCalledTimes(1);
    const args = (writeFile.execute as ReturnType<typeof vi.fn>).mock.calls[0][0] as { path: string; content: string };
    expect(args.path).toBe('.localclaude/live/env_client.py');
    expect(args.content).toContain('import json, os, urllib.request, urllib.error\n\n# not found');
    expect(args.content.split('\n').length).toBeGreaterThan(5);
    const [first] = assistants(h.session);
    expect(first).toMatchObject({ thinking: 'Write the client.', error: null, complete: true });
    expect(first.toolCalls.map((c) => c.name)).toEqual(['write_file']);
    expect(toolResults(h.session)[0].status).toBe('ok');
    const notices = h.session.messages.filter((m) => m.role === 'notice');
    expect(notices).toHaveLength(1);
    expect(notices[0]).toMatchObject({ level: 'info', content: expect.stringContaining('Recovered a write_file call') });
    // the recovered call is sent back to Ollama as a proper (valid JSON) tool call
    const assistantMsg = requests[1].messages.find((m) => m.role === 'assistant' && m.tool_calls?.length);
    expect(assistantMsg?.tool_calls?.[0].function.name).toBe('write_file');
  });

  it('fails a turn with a short message instead of the whole rejected file', async () => {
    const truncated = `{"path": "a.py","content":"${ENV_CLIENT}`; // cut off: never completed by guessing
    const cut = () => rawParseError(truncated, 'unexpected end of JSON input');
    const { client, requests } = fakeOllama([cut(), cut(), cut()]);
    const writeFile = writeFileTool();
    const h = harness({ client });
    const outcome = await createRunSession(makeDeps([writeFile]))(h.ctx, { text: 'x' });
    expect(requests).toHaveLength(3);
    expect(writeFile.execute).not.toHaveBeenCalled();
    expect(outcome.reason).toBe('error');
    expect(outcome.error).toContain("Ollama could not read the model's tool call (unexpected end of JSON input)");
    expect(outcome.error).toContain('Start of the call: {"path": "a.py","content":"import json');
    expect(outcome.error!.length).toBeLessThan(400);
  });

  it('matches bare arguments to the one tool whose schema they fit', () => {
    const tools = [makeTool('read_file'), writeFileTool(), editFileTool()];
    const bare = recoverToolCallFromParseError(rawParseError(`{"path": "a.py", "content": "x = 1\ny = 2\n"}`), tools);
    expect(bare).toEqual({ name: 'write_file', arguments: { path: 'a.py', content: 'x = 1\ny = 2\n' } });

    const wrapped = recoverToolCallFromParseError(
      rawParseError(`{"name": "edit_file", "arguments": {"path": "a.py", "old_string": "x = 1\n", "new_string": "x = 2\n",}}`),
      tools,
    );
    expect(wrapped).toEqual({ name: 'edit_file', arguments: { path: 'a.py', old_string: 'x = 1\n', new_string: 'x = 2\n' } });

    // only a path → read_file (the one tool that needs nothing else)
    expect(recoverToolCallFromParseError(rawParseError('{"path": "a.py"}'), tools)?.name).toBe('read_file');
    // unknown keys, unknown tool names, other error shapes and truncated calls are not recovered
    expect(recoverToolCallFromParseError(rawParseError('{"path": "a.py", "mode": "w"}'), tools)).toBeNull();
    expect(recoverToolCallFromParseError(rawParseError('{"name": "rm_rf", "arguments": {"path": "/"}}'), tools)).toBeNull();
    expect(recoverToolCallFromParseError(new OllamaError("invalid character '\\n' in string literal", 200, 'other'), tools)).toBeNull();
    expect(recoverToolCallFromParseError(rawParseError('{"path": "a.py", "content": "abc'), tools)).toBeNull();
    // a tie between a built-in and an MCP tool goes to the built-in; a tie between two MCP tools is ambiguous
    const mcpWrite = writeFileTool();
    mcpWrite.name = 'fs__write_file';
    expect(recoverToolCallFromParseError(rawParseError('{"path": "a", "content": "b\n"}'), [writeFileTool(), mcpWrite])?.name).toBe('write_file');
    const mcpWrite2 = writeFileTool();
    mcpWrite2.name = 'disk__write_file';
    expect(recoverToolCallFromParseError(rawParseError('{"path": "a", "content": "b\n"}'), [mcpWrite, mcpWrite2])).toBeNull();
  });

  it('classifies a rejected tool call by its shape, never by the quoted model text', () => {
    const e = rawParseError('{"content": "raise MemoryError(\'out of memory\') # model not found"}');
    expect(e.code).toBe('other');
    expect(isToolCallParseError(e)).toBe(true);
    // even when it arrives with a wrong class
    expect(isToolCallParseError(new OllamaError(e.message, 200, 'out_of_memory'))).toBe(true);
    expect(TOOL_CALL_JSON_HINT).toContain('\\n');
  });

  it('turns Ollama errors into an error notice', async () => {
    const { client } = fakeOllama([new OllamaError("model 'qwen3-vl:latest' not found", 404, 'model_not_found')]);
    const h = harness({ client });
    const outcome = await createRunSession(makeDeps([]))(h.ctx, { text: 'x' });
    expect(outcome.reason).toBe('error');
    expect(outcome.error).toContain('ollama pull qwen3-vl:latest');
    const [a] = assistants(h.session);
    expect(a).toMatchObject({ complete: true, error: outcome.error });
    expect(trace(h.events).slice(-2)).toEqual(['updated:assistant', 'added:notice']);
    expect(h.session.messages[2]).toMatchObject({ role: 'notice', level: 'error', content: outcome.error });
  });

  it('keeps partial output when Ollama fails mid-stream', async () => {
    const { client } = fakeOllama([
      async function* () {
        yield contentChunk('Partial');
        throw new OllamaError("Can't reach Ollama at http://127.0.0.1:11434. Is it running?", null, 'unreachable');
      },
    ]);
    const h = harness({ client });
    const outcome = await createRunSession(makeDeps([]))(h.ctx, { text: 'x' });
    expect(outcome.reason).toBe('error');
    expect(outcome.error).toContain("Can't reach Ollama");
    expect(assistants(h.session)[0]).toMatchObject({ content: 'Partial', complete: true, aborted: false });
  });

  it('auto-compacts before a model call when the context is nearly full', async () => {
    const usage = { promptTokens: 7000, completionTokens: 10, contextWindow: 8192, tokensPerSecond: 1 };
    const existing: ChatMessage[] = [
      { id: 'u1', createdAt: 1, role: 'user', content: 'first question ' + 'x'.repeat(2000) } as UserMessage,
      { id: 'a1', createdAt: 2, role: 'assistant', content: 'first answer', thinking: '', toolCalls: [], model: 'm', complete: true, thinkingMs: null, durationMs: 1, usage, error: null, aborted: false },
    ];
    const { client, requests } = fakeOllama([[contentChunk('SUMMARY: earlier stuff'), doneChunk()], reply({ content: 'answer' })]);
    const h = harness({ client, session: { messages: existing, lastUsage: usage }, settings: { autoCompact: true, compactThreshold: 0.5 } });
    const outcome = await createRunSession(makeDeps([makeTool('read_file')]))(h.ctx, { text: 'new question' });
    expect(outcome).toEqual({ reason: 'completed' });
    expect(h.events.some((e) => e.type === 'session_state' && e.state.status === 'compacting')).toBe(true);
    expect(h.events.some((e) => e.type === 'messages_replaced')).toBe(true);
    expect(requests).toHaveLength(2);
    expect(requests[0].tools).toBeUndefined();
    expect(requests[0].messages[1].content).toContain('<transcript>');
    expect(requests[1].messages[0].content).toContain('SUMMARY: earlier stuff');
    expect(requests[1].messages.slice(1)).toEqual([{ role: 'user', content: 'new question' }]);
    expect(h.session.messages.map((m) => m.role)).toEqual(['summary', 'user', 'notice', 'assistant']);
  });

  it('refuses code mode without a workspace and survives failing dependencies', async () => {
    const { client } = fakeOllama([]);
    const h = harness({ client, session: { workspace: null } });
    expect(await createRunSession(makeDeps([]))(h.ctx, { text: 'x' })).toEqual({ reason: 'error', error: 'Choose a project folder first' });
    expect(h.session.messages).toHaveLength(0);

    const h2 = harness({ client });
    const outcome = await createRunSession(() => Promise.reject(new Error('tools failed to load')))(h2.ctx, { text: 'x' });
    expect(outcome.reason).toBe('error');
    expect(outcome.error).toContain('tools failed to load');
    expect(h2.session.messages.map((m) => m.role)).toEqual(['user', 'notice']);
  });
});

// ───────────────────────────── context safety: "no user query found in messages" ─────────────────────────────

/** What dense JSON really costs in tokens (the loop's prose estimate is 3.5 chars/token). */
const DENSE = 2.5;
const ollamaMessageChars = (m: OllamaMessage) =>
  m.content.length + (m.thinking?.length ?? 0) + (m.tool_calls?.length ? JSON.stringify(m.tool_calls).length : 0);

/**
 * Fake Ollama that behaves like the real server on an over-long prompt: dense content tokenizes at ~2.5 chars/token,
 * messages are cut from the front until the prompt fits num_ctx (system messages and the last message always stay),
 * and the chat template then fails with "no user query found in messages" when no user turn survived. Model turns are
 * answered by `turn` (n = 1-based model call), summarization requests by `summarize`; prompt_eval_count is reported at
 * the dense ratio, like the real thing.
 */
function strictOllama(o: {
  numCtx: number;
  turn: (req: OllamaChatRequest, n: number) => OllamaChatChunk[];
  summarize?: (req: OllamaChatRequest, n: number) => string | Error;
}) {
  const requests: OllamaChatRequest[] = [];
  const summaryRequests: OllamaChatRequest[] = [];
  const stats = { turns: 0, rejected: 0, rejectedAt: [] as number[] };
  const isSummary = (req: OllamaChatRequest) => !!req.messages[0]?.content.startsWith('You write precise, faithful summaries');
  const client: OllamaClient = {
    baseUrl: 'http://fake',
    version: async () => '0.0.0',
    listModels: async () => [],
    getModel: async () => null,
    async *chatStream(req) {
      requests.push(structuredClone(req));
      if (isSummary(req)) {
        summaryRequests.push(req);
        const r = (o.summarize ?? (() => 'SUMMARY OF EARLIER STEPS'))(req, summaryRequests.length);
        if (r instanceof Error) throw r;
        yield contentChunk(r);
        yield doneChunk(50);
        return;
      }
      const total = req.messages.reduce((s, m) => s + ollamaMessageChars(m), 0);
      let used = req.messages.filter((m) => m.role === 'system').reduce((s, m) => s + ollamaMessageChars(m), 0) / DENSE;
      const kept: OllamaMessage[] = [];
      for (let i = req.messages.length - 1; i >= 0; i--) {
        const m = req.messages[i];
        if (m.role === 'system') continue;
        used += ollamaMessageChars(m) / DENSE;
        if (used > o.numCtx && kept.length > 0) break;
        kept.push(m);
      }
      if (!kept.some((m) => m.role === 'user')) {
        stats.rejected++;
        stats.rejectedAt.push(requests.length - 1);
        throw new OllamaError('no user query found in messages', 500, 'other');
      }
      for (const c of o.turn(req, ++stats.turns)) yield c.done ? { ...c, prompt_eval_count: Math.ceil(total / DENSE) } : c;
    },
    async chat(req, signal) {
      let content = '';
      for await (const c of client.chatStream(req, signal)) content += c.message?.content ?? '';
      return { content, thinking: '', toolCalls: [], doneReason: 'stop', promptEvalCount: 1, evalCount: 1, evalDurationNs: 1 };
    },
  };
  return { client, requests, summaryRequests, stats };
}

/** ~`chars` characters of the kind of JSON an http_request against a trading desk returns. */
function denseJson(chars: number): string {
  const rows: string[] = [];
  let len = 2;
  for (let i = 0; len < chars; i++) {
    const row = JSON.stringify({ t: 1_700_000_000_000 + i * 1000, p: (0.4 + (i % 97) / 1000).toFixed(4), q: i % 50, s: i % 2 ? 'buy' : 'sell' });
    rows.push(row);
    len += row.length + 1;
  }
  return `[${rows.join(',')}]`.slice(0, chars);
}

const everyRequestHasUser = (requests: OllamaChatRequest[]) => requests.every((r) => r.messages.some((m) => m.role === 'user'));
const warnings = (s: Session) => s.messages.filter((m) => m.role === 'notice' && m.level === 'warning').map((m) => m.content);
const errorNotices = (s: Session) => s.messages.filter((m) => m.role === 'notice' && m.level === 'error');
/** `n` tool-call turns (distinct paths, so the loop guard stays quiet), then a final answer. */
const toolCallsThenDone = (n: number) => (_req: OllamaChatRequest, k: number) =>
  k <= n ? reply({ calls: [{ name: 'http_request', arguments: { path: `/api/state?n=${k}` } }] }) : reply({ content: 'done' });

describe('runSession — context safety (never a request without a user query)', () => {
  it('isNoUserQueryError matches the template error only', () => {
    expect(isNoUserQueryError(new OllamaError('template: :1:2: no user query found in messages', 500, 'other'))).toBe(true);
    expect(isNoUserQueryError(new OllamaError('model not found', 404, 'model_not_found'))).toBe(false);
    expect(isNoUserQueryError(new Error('no user query found in messages'))).toBe(false);
  });

  it('32k window, one request + large dense-JSON results, a transient summarization failure: the run never dies', async () => {
    const numCtx = 32768;
    // each result just under the tool-output cap (11 468 chars at 32K), so the session stores them verbatim
    const desk = makeTool('http_request', { execute: vi.fn(async (): Promise<ToolResult> => ({ content: denseJson(11_000) })) });
    const { client, requests, summaryRequests, stats } = strictOllama({
      numCtx,
      turn: toolCallsThenDone(12),
      summarize: (_req, n) => (n === 1 ? new Error('Ollama is busy (transient)') : `SUMMARY ${n}`),
    });
    const h = harness({ client, sessionSettings: { contextWindow: numCtx }, settings: { autoCompact: true } });
    const outcome = await createRunSession(makeDeps([desk]))(h.ctx, { text: 'Trade on the paper desk at http://127.0.0.1:8787 and learn from the fills.' });

    expect(outcome).toEqual({ reason: 'completed' });
    expect(everyRequestHasUser(requests)).toBe(true);
    expect(errorNotices(h.session)).toHaveLength(0);
    expect(desk.execute).toHaveBeenCalledTimes(12);
    // The first compaction failed (transient): the loop kept going — Ollama's rejection of the next, over-long request
    // was recovered with a clipped retry — and the emergency re-compaction of the following turn succeeded (the
    // "retrying" notice itself lies in the part that summary replaced, so look at the emitted events).
    expect(summaryRequests.length).toBeGreaterThanOrEqual(2);
    expect(h.session.messages.filter((m) => m.role === 'summary')).toHaveLength(1);
    const noticed = h.events.flatMap((e) => (e.type === 'message_added' && e.message.role === 'notice' ? [e.message.content] : []));
    expect(noticed.filter((c) => c.includes(`Retrying in ${AUTO_COMPACT_RETRY_TURNS} steps`))).toHaveLength(1);
    expect(noticed.some((c) => c.includes('Turned off'))).toBe(false);
    expect(noticed.filter((c) => c.includes('shortened'))).toHaveLength(1);
    // Ollama rejected exactly one request in the whole run: after that the guard sizes prompts at the dense ratio
    expect(stats.rejected).toBe(1);
    expect(stats.rejected + stats.turns).toBe(requests.length - summaryRequests.length);
    const rejectedIdx = stats.rejectedAt[0];
    expect(rejectedIdx).toBeGreaterThan(0);
    const retried = requests[rejectedIdx + 1];
    expect(retried.messages.length).toBe(requests[rejectedIdx].messages.length);
    expect(retried.messages[1]).toEqual(requests[rejectedIdx].messages[1]); // the request itself, verbatim
    expect(retried.messages.filter((m) => m.role === 'tool' && m.content.includes('characters omitted')).length).toBeGreaterThan(0);
    // the session keeps the real tool results — only the outgoing requests were shortened
    expect(toolResults(h.session).every((r) => r.content.length === 11_000)).toBe(true);
  });

  it('8k window, automatic compaction on: the request survives every turn and summaries fold', async () => {
    const numCtx = 8192;
    const desk = makeTool('http_request', { execute: vi.fn(async (): Promise<ToolResult> => ({ content: denseJson(9000) })) });
    const { client, requests, summaryRequests, stats } = strictOllama({ numCtx, turn: toolCallsThenDone(6) });
    const h = harness({ client, sessionSettings: { contextWindow: numCtx }, settings: { autoCompact: true } });
    const outcome = await createRunSession(makeDeps([desk]))(h.ctx, { text: 'Poll the desk state every step and place orders.' });

    expect(outcome).toEqual({ reason: 'completed' });
    expect(everyRequestHasUser(requests)).toBe(true);
    expect(errorNotices(h.session)).toHaveLength(0);
    expect(desk.execute).toHaveBeenCalledTimes(6);
    expect(summaryRequests.length).toBeGreaterThanOrEqual(1);
    expect(stats.rejected).toBeLessThanOrEqual(1);
    const summaries = h.session.messages.filter((m) => m.role === 'summary');
    expect(summaries).toHaveLength(1);
    expect(h.session.messages[0].role).toBe('summary');
    // the last request sent carried the summary in the system prompt and the request as a user turn
    const last = requests[requests.length - 1];
    expect(last.messages[0].content).toContain('SUMMARY OF EARLIER STEPS');
    expect(last.messages[1].role).toBe('user');
  });

  it('the compaction summary lists the files already read, and the next request carries that list in its system prompt', async () => {
    const numCtx = 8192;
    const guide = makeTool('read_file', { execute: vi.fn(async (): Promise<ToolResult> => ({ content: denseJson(3900) })) });
    const summary = [
      '## User goals and requests',
      'Trade on the paper desk.',
      '## Files already read (path: what it contains, one line each — so they are not read again)',
      '- docs/PAPER_DESK_GUIDE.md: the desk REST API — endpoints for quotes, orders and fills, limits and error codes',
      '## Tools already run (one line: the searches, listings and lookups already done and what they found)',
      'list_directory of docs/ (only the guide), grep for "fills" (3 hits in the guide)',
      '## Next steps',
      'Write rl/policy.py.',
    ].join('\n');
    const { client, requests, summaryRequests } = strictOllama({
      numCtx,
      turn: (_req, k) => (k <= 7 ? reply({ calls: [{ name: 'read_file', arguments: { path: `docs/part${k}.md` } }] }) : reply({ content: 'done' })),
      summarize: () => summary,
    });
    const h = harness({ client, sessionSettings: { contextWindow: numCtx }, settings: { autoCompact: true } });
    const outcome = await createRunSession(makeDeps([guide]))(h.ctx, { text: 'Read the desk guide and write a policy.' });

    expect(outcome).toEqual({ reason: 'completed' });
    expect(summaryRequests.length).toBeGreaterThanOrEqual(1);
    // the summarization prompt asks for the two new sections
    const summaryPrompt = summaryRequests[0].messages[1].content;
    expect(summaryPrompt).toContain('## Files already read (path: what it contains, one line each');
    expect(summaryPrompt).toContain('## Tools already run (one line:');
    // the request after the compaction renders the summary — with the list — in the system prompt, plus the rule
    const last = requests[requests.length - 1];
    expect(last.messages[0].role).toBe('system');
    expect(last.messages[0].content).toContain('## Files already read');
    expect(last.messages[0].content).toContain('docs/PAPER_DESK_GUIDE.md: the desk REST API');
    expect(last.messages[0].content).toContain('list_directory of docs/');
    expect(last.messages[0].content).toContain('do not read them again in full; when you need a specific part, use read_file with offset and limit');
    expect(last.messages[0].content).toContain('Do not re-read a file whose contents are already summarized in the conversation summary');
    expect(last.messages[1].role).toBe('user');
  });

  it('caps one tool result at 35 % of the window (4000 floor, 40000 ceiling) and tells the model how to get the rest', async () => {
    expect(toolOutputCap(8192)).toBe(4000);
    expect(toolOutputCap(32768)).toBe(11468);
    expect(toolOutputCap(65536)).toBe(22937);
    expect(toolOutputCap(131072)).toBe(40000);
    expect(truncationFooter('read_file', 29_000, 11_000)).toContain('Use read_file with offset and limit to read a specific part of the file');
    expect(truncationFooter('run_command', 29_000, 11_000)).toContain('Narrow the request');

    for (const [contextWindow, cap] of [
      [32768, 11468],
      [65536, 22937],
    ] as const) {
      const readFile = makeTool('read_file', { execute: vi.fn(async (): Promise<ToolResult> => ({ content: 'x'.repeat(29_000) })) });
      const { client } = fakeOllama([reply({ calls: [{ name: 'read_file', arguments: { path: 'docs/PAPER_DESK_GUIDE.md' } }] }), reply({ content: 'ok' })]);
      const h = harness({ client, sessionSettings: { contextWindow } });
      await createRunSession(makeDeps([readFile]))(h.ctx, { text: 'read the guide' });
      const [, toolCtx] = vi.mocked(readFile.execute).mock.calls[0] as [unknown, ToolContext];
      expect(toolCtx.maxOutputChars).toBe(cap);
      const stored = toolResults(h.session)[0].content;
      expect(stored.length).toBeLessThanOrEqual(cap);
      expect(stored).toMatch(/\[output truncated: \d+ of 29000 characters shown\. Use read_file with offset and limit to read a specific part of the file instead of re-reading it whole\.\]$/);
    }
  });

  it('8k window, automatic compaction OFF: outgoing requests are clipped so Ollama never drops the request', async () => {
    const numCtx = 8192;
    const desk = makeTool('http_request', { execute: vi.fn(async (): Promise<ToolResult> => ({ content: denseJson(9000) })) });
    const { client, requests, summaryRequests, stats } = strictOllama({ numCtx, turn: toolCallsThenDone(5) });
    const h = harness({ client, sessionSettings: { contextWindow: numCtx }, settings: { autoCompact: false } });
    const outcome = await createRunSession(makeDeps([desk]))(h.ctx, { text: 'Poll the desk state every step and place orders.' });

    expect(outcome).toEqual({ reason: 'completed' });
    expect(everyRequestHasUser(requests)).toBe(true);
    expect(summaryRequests).toHaveLength(0);
    expect(errorNotices(h.session)).toHaveLength(0);
    expect(desk.execute).toHaveBeenCalledTimes(5);
    // Ollama proved the content dense once; from then on the guard fits requests at the dense ratio
    expect(stats.rejected).toBe(1);
    expect(stats.turns).toBe(6);
    const clipNotices = warnings(h.session).filter((w) => w.includes('were shortened') || w.includes('was shortened'));
    expect(clipNotices).toHaveLength(1);
    // clipped in the request only: the session still holds the results as the tool loop stored them (truncated by
    // the deps' truncateMiddle to maxOutputChars = 4000 at 8k, footer included — never by the request guard)
    expect(toolResults(h.session).every((r) => r.content.length > 3800 && r.content.length <= 4000)).toBe(true);
    expect(toolResults(h.session).every((r) => r.content.endsWith('to see the part you need.]'))).toBe(true);
    expect(toolResults(h.session).every((r) => !r.content.includes('characters omitted'))).toBe(true);
    const clipped = requests.filter((r) => r.messages.some((m) => m.role === 'tool' && m.content.includes('characters omitted')));
    expect(clipped.length).toBeGreaterThan(0);
    for (const r of clipped) expect(r.messages[1]).toMatchObject({ role: 'user', content: 'Poll the desk state every step and place orders.' });
  });

  describe('a summary with no user turn after it (history edited under the run)', () => {
    const request = 'Build the trading policy for the desk. ' + 'Constraints: '.repeat(80);
    const twoCallsThenDone = (_req: OllamaChatRequest, n: number) =>
      n === 1
        ? reply({ calls: [{ name: 'read_file', arguments: { path: 'a.ts' } }] })
        : n === 2
          ? reply({ calls: [{ name: 'read_file', arguments: { path: 'b.ts' } }] })
          : reply({ content: 'done' });
    /** A tool that edits the session's history while the run is active (as another component compacting it would). */
    const editingTool = (edit: (s: Session) => void, h: () => Harness) =>
      makeTool('read_file', {
        execute: vi.fn(async (): Promise<ToolResult> => {
          edit(h().session);
          return { content: 'export const a = 1;' };
        }),
      });
    const insertSummaryAfterUser = (s: Session) => {
      const userIdx = s.messages.findIndex((m) => m.role === 'user');
      s.messages.splice(userIdx + 1, 0, { id: 'sum', createdAt: 5, role: 'summary', content: 'Earlier: the policy skeleton was written.', replacedCount: 4 });
    };
    const syntheticHead = (m: OllamaMessage) => {
      expect(m.role).toBe('user');
      expect(m.content.endsWith(SYNTHETIC_USER_SUFFIX)).toBe(true);
      return m.content.slice(0, -SYNTHETIC_USER_SUFFIX.length);
    };

    for (const autoCompact of [true, false]) {
      it(`summary inserted after the request (autoCompact ${autoCompact}): a synthetic request (first 600 chars verbatim) is injected once`, async () => {
        let h!: Harness;
        const tool = editingTool(insertSummaryAfterUser, () => h);
        const { client, requests, summaryRequests, stats } = strictOllama({ numCtx: 8192, turn: twoCallsThenDone });
        h = harness({ client, settings: { autoCompact } });
        const outcome = await createRunSession(makeDeps([tool]))(h.ctx, { text: request });
        expect(outcome).toEqual({ reason: 'completed' });
        expect(stats.rejected).toBe(0);
        // everything after the request fits the window, so an emergency re-compaction has nothing to summarize
        expect(summaryRequests).toHaveLength(0);
        expect(requests).toHaveLength(3);
        expect(everyRequestHasUser(requests)).toBe(true);
        for (const r of requests.slice(1)) {
          expect(r.messages[0].role).toBe('system');
          // the system prompt picks the new summary up even though the loop did not create it
          expect(r.messages[0].content).toContain('Earlier: the policy skeleton was written.');
          const head = syntheticHead(r.messages[1]);
          expect(head.length).toBeLessThanOrEqual(600);
          expect(head.length).toBeGreaterThan(550);
          expect(request.startsWith(head)).toBe(true);
          expect(r.messages[2].role).toBe('assistant');
          expect(r.messages[3].role).toBe('tool');
        }
        expect(warnings(h.session).filter((w) => w.includes('reconstructed from the original request'))).toHaveLength(1);
        expect(errorNotices(h.session)).toHaveLength(0);
      });
    }

    it('no user message left anywhere: nothing to compact, the synthetic request comes from the title', async () => {
      let h!: Harness;
      const tool = editingTool((s) => {
        s.messages = s.messages.filter((m) => m.role !== 'user');
      }, () => h);
      const { client, requests, summaryRequests, stats } = strictOllama({ numCtx: 8192, turn: twoCallsThenDone });
      h = harness({ client, settings: { autoCompact: true } });
      const outcome = await createRunSession(makeDeps([tool]))(h.ctx, { text: request });
      expect(outcome).toEqual({ reason: 'completed' });
      expect(stats.rejected).toBe(0);
      expect(summaryRequests).toHaveLength(0);
      expect(requests).toHaveLength(3);
      expect(everyRequestHasUser(requests)).toBe(true);
      const head = syntheticHead(requests[1].messages[1]);
      expect(head).toBe(h.session.title);
      expect(head.startsWith('Build the trading policy for the desk.')).toBe(true);
      expect(requests[2].messages[1]).toEqual(requests[1].messages[1]);
      expect(warnings(h.session).filter((w) => w.includes('reconstructed from the original request'))).toHaveLength(1);
    });
  });

  it('retries the turn once when Ollama itself answers "no user query found in messages"', async () => {
    const { client, requests } = fakeOllama([
      new OllamaError('template: :1:2: no user query found in messages', 500, 'other'),
      reply({ content: 'Recovered' }),
    ]);
    const h = harness({ client });
    const outcome = await createRunSession(makeDeps([makeTool('read_file')]))(h.ctx, { text: 'x' });
    expect(outcome).toEqual({ reason: 'completed' });
    expect(requests).toHaveLength(2);
    expect(requests[1].messages.slice(1)).toEqual([{ role: 'user', content: 'x' }]);
    expect(assistants(h.session)).toHaveLength(1);
    expect(assistants(h.session)[0]).toMatchObject({ content: 'Recovered', error: null });
    // a second rejection in the same turn is a real error
    const { client: c2 } = fakeOllama([
      new OllamaError('no user query found in messages', 500, 'other'),
      new OllamaError('no user query found in messages', 500, 'other'),
    ]);
    const h2 = harness({ client: c2 });
    const outcome2 = await createRunSession(makeDeps([]))(h2.ctx, { text: 'x' });
    expect(outcome2.reason).toBe('error');
    expect(outcome2.error).toContain('no user query found');
  });

  it('automatic compaction: a failure is retried 2 turns later, a success resets, 3 failures in a row turn it off', async () => {
    const numCtx = 32768;
    const usage = { promptTokens: 30_000, completionTokens: 10, contextWindow: numCtx, tokensPerSecond: 1 };
    const existing: ChatMessage[] = [
      { id: 'u1', createdAt: 1, role: 'user', content: 'first question' } as UserMessage,
      { id: 'a1', createdAt: 2, role: 'assistant', content: 'first answer', thinking: '', toolCalls: [], model: 'm', complete: true, thinkingMs: null, durationMs: 1, usage, error: null, aborted: false },
    ];
    const big = makeTool('read_file', { execute: vi.fn(async (a: { path?: string }): Promise<ToolResult> => ({ content: `${a.path}: ${'d'.repeat(8000)}` })) });
    const busy = () => new Error('Ollama is busy');
    const call = (n: number) => reply({ calls: [{ name: 'read_file', arguments: { path: `f${n}` } }], promptTokens: 30_000 });
    // turn 1: compaction fails (#1) → turn 2 skipped → turn 3: succeeds (count reset) → turn 4 cooldown →
    // turns 5, 7, 9: fail #1, #2, #3 → off; turn 10: no attempt, final answer
    const { client, requests } = fakeOllama([
      busy(), call(1), call(2),
      [contentChunk('SUMMARY ONE'), doneChunk(50)], call(3), call(4),
      busy(), call(5), call(6),
      busy(), call(7), call(8),
      busy(), call(9),
      reply({ content: 'done', promptTokens: 30_000 }),
    ]);
    const h = harness({
      client,
      session: { messages: existing, lastUsage: usage },
      sessionSettings: { contextWindow: numCtx },
      settings: { autoCompact: true, compactThreshold: 0.8 },
    });
    const outcome = await createRunSession(makeDeps([big]))(h.ctx, { text: 'new question' });
    expect(outcome).toEqual({ reason: 'completed' });
    expect(requests).toHaveLength(15);
    const summaryAttempts = requests.filter((r) => r.messages[0].content.startsWith('You write precise, faithful summaries'));
    expect(summaryAttempts).toHaveLength(5);
    expect(h.session.messages.filter((m) => m.role === 'summary').map((m) => m.content)).toEqual(['SUMMARY ONE']);
    const w = warnings(h.session);
    expect(w.filter((x) => x.includes(`Retrying in ${AUTO_COMPACT_RETRY_TURNS} steps`))).toHaveLength(3);
    expect(w.filter((x) => x.includes(`failed ${AUTO_COMPACT_MAX_FAILURES} times in a row`) && x.includes('Turned off'))).toHaveLength(1);
    expect(errorNotices(h.session)).toHaveLength(0);
    expect(big.execute).toHaveBeenCalledTimes(9);
  });
});

describe('helpers', () => {
  it('validateArguments coerces and reports', () => {
    const tool = makeTool('t', {
      parameters: {
        type: 'object',
        properties: {
          path: { type: 'string' },
          n: { type: 'integer' },
          f: { type: 'number' },
          b: { type: 'boolean' },
          list: { type: 'array' },
          obj: { type: 'object' },
        },
        required: ['path'],
      },
    });
    expect(validateArguments(tool, { path: 5, n: '3', f: '1.5', b: 'TRUE', list: '["a"]', obj: '{"k": 1}' })).toEqual({
      ok: true,
      args: { path: '5', n: 3, f: 1.5, b: true, list: ['a'], obj: { k: 1 } },
    });
    expect(validateArguments(tool, { path: { a: 1 } })).toEqual({ ok: true, args: { path: '{\n  "a": 1\n}' } });
    expect(validateArguments(tool, { path: 'x', n: null, b: '' })).toEqual({ ok: true, args: { path: 'x' } });
    const bad = validateArguments(tool, { n: '1.5', b: 'yes' });
    expect(bad.ok).toBe(false);
    expect(!bad.ok && bad.error).toContain('"n" must be integer, got string');
    expect(!bad.ok && bad.error).toContain('"b" must be boolean, got string');
    expect(!bad.ok && bad.error).toContain('missing required parameter "path"');
  });

  it('titleFromText uses the first non-empty line, max 60 chars', () => {
    expect(titleFromText('\n  Fix the build  \nmore')).toBe('Fix the build');
    const long = titleFromText('a'.repeat(100));
    expect(long).toHaveLength(60);
    expect(long.endsWith('…')).toBe(true);
    expect(titleFromText('   ')).toBe('');
  });

  it('withImageRefs fills image and browser displays and creates an image display when there is none', () => {
    const ref = { id: 'img_0123456789abcdef', url: '/api/images/img_0123456789abcdef.png', mimeType: 'image/png', width: 4, height: 3, source: 'browser' as const, origin: 'http://localhost:5173/' };
    expect(withImageRefs(null, [ref])).toEqual({ kind: 'image', images: [ref], caption: null });
    expect(withImageRefs({ kind: 'image', images: [], caption: 'Home' }, [ref])).toEqual({ kind: 'image', images: [ref], caption: 'Home' });
    const browser = { kind: 'browser' as const, action: 'screenshot', url: 'http://localhost:5173/', title: 'Home', screenshot: null, consoleErrors: 0, summary: 'Took a screenshot' };
    expect(withImageRefs(browser, [ref])).toEqual({ ...browser, screenshot: ref });
    const text = { kind: 'text' as const, text: 'x' };
    expect(withImageRefs(text, [ref])).toBe(text);
    expect(withImageRefs(browser, [])).toBe(browser);
  });

  it('passes the global settings to getToolsForMode (tool group gating)', async () => {
    const readFile = makeTool('read_file');
    const getToolsForMode = vi.fn(() => [readFile]);
    const { client } = fakeOllama([reply({ content: 'done' })]);
    const h = harness({ client, sessionSettings: { permissionMode: 'acceptEdits' } });
    await createRunSession({ ...makeDeps([readFile]), getToolsForMode })(h.ctx, { text: 'x' });
    expect(getToolsForMode).toHaveBeenCalledWith('acceptEdits', h.ctx.settings);
  });
});

// ───────────────────────────── images (SPEC-PHASE2 §P5) ─────────────────────────────

describe('runSession — images', () => {
  let dataDir: string;
  let previousDataDir: string | null;
  beforeAll(() => {
    previousDataDir = getDataDirOverride();
    dataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-loop-img-'));
    setDataDir(dataDir);
  });
  afterAll(() => {
    restoreDataDirOverride(previousDataDir);
    fs.rmSync(dataDir, { recursive: true, force: true });
  });

  const gptOss: ModelInfo = {
    ...qwen,
    name: 'gpt-oss:latest',
    family: 'gptoss',
    capabilities: { completion: true, tools: true, thinking: true, vision: false },
    supportedEfforts: ['low', 'medium', 'high'],
  };
  const png = makePng(4, 3);
  const pngB64 = png.toString('base64');

  /** fakeOllama + a vision model (non-streaming `chat`) that answers with `descriptions` in order. */
  function routingOllama(steps: Step[], descriptions: string[], models: ModelInfo[] = [gptOss, qwen]) {
    const base = fakeOllama(steps);
    const visionRequests: OllamaChatRequest[] = [];
    base.client.listModels = async () => models;
    base.client.chat = async (req) => {
      visionRequests.push(structuredClone(req));
      const text = descriptions.shift();
      if (text === undefined) throw new Error('unexpected vision call');
      return { content: text, thinking: '', toolCalls: [], doneReason: 'stop', promptEvalCount: 1, evalCount: 1, evalDurationNs: 1 };
    };
    return { ...base, visionRequests };
  }

  function screenshotTool(): ToolDefinition {
    let n = 0;
    return makeTool('take_screenshot', {
      parameters: { type: 'object', properties: { target: { type: 'string' }, question: { type: 'string' } }, required: ['target'] },
      describe: () => 'Screenshot of the browser page',
      execute: vi.fn(async (): Promise<ToolResult> => {
        n++;
        return {
          content: `Screenshot ${n} of http://localhost:5173/ (4×3).`,
          display: { kind: 'image', images: [], caption: 'Home' },
          images: [{ data: png, mimeType: 'image/png', source: 'browser', origin: 'http://localhost:5173/' }],
        };
      }),
    });
  }

  const notices = (s: Session) => s.messages.filter((m) => m.role === 'notice');

  it('vision model: tool images are stored, fill the display refs and are attached to the next request', async () => {
    const shot = screenshotTool();
    const { client, requests } = fakeOllama([
      reply({ calls: [{ id: 'call_s', name: 'take_screenshot', arguments: { target: 'browser' } }] }),
      reply({ content: 'Looks right' }),
    ]);
    const h = harness({ client });
    expect(await createRunSession(makeDeps([shot]))(h.ctx, { text: 'check the page' })).toEqual({ reason: 'completed' });

    const [result] = toolResults(h.session);
    expect(result.images).toHaveLength(1);
    const ref = result.images![0];
    expect(ref).toMatchObject({ mimeType: 'image/png', width: 4, height: 3, source: 'browser', origin: 'http://localhost:5173/', url: `/api/images/${ref.id}.png` });
    expect(fs.readFileSync(path.join(dataDir, 'images', `${ref.id}.png`)).equals(png)).toBe(true);
    expect(result.display).toEqual({ kind: 'image', images: [ref], caption: 'Home' });
    const added = h.events.find((e) => e.type === 'message_added' && e.message.role === 'tool');
    expect(added?.type === 'message_added' && (added.message as ToolResultMessage).images).toEqual([ref]);

    expect(requests[1].messages[3]).toEqual({
      role: 'tool',
      tool_name: 'take_screenshot',
      tool_call_id: 'call_s',
      content: 'Screenshot 1 of http://localhost:5173/ (4×3).',
      images: [pngB64],
    });
    expect(notices(h.session)).toHaveLength(0);
    expect(h.events.some((e) => e.type === 'session_state' && e.state.status === 'analyzing_image')).toBe(false);
  });

  it('reports images that cannot be stored to the model instead of failing the tool', async () => {
    const bad = makeTool('view_image', {
      execute: vi.fn(async (): Promise<ToolResult> => ({
        content: 'Image x.png',
        display: { kind: 'image', images: [], caption: 'x.png' },
        images: [{ data: Buffer.from('not an image at all'), mimeType: 'image/png', source: 'file', origin: 'x.png' }],
      })),
    });
    const { client, requests } = fakeOllama([reply({ calls: [{ name: 'view_image', arguments: { path: 'x.png' } }] }), reply({ content: 'ok' })]);
    const h = harness({ client });
    await createRunSession(makeDeps([bad]))(h.ctx, { text: 'look' });
    const [result] = toolResults(h.session);
    expect(result.status).toBe('ok');
    expect(result.images).toBeUndefined();
    expect(result.content).toContain('An image returned by the tool could not be stored: Unsupported image format');
    expect(requests[1].messages[3].images).toBeUndefined();
  });

  it('user attachments are stored as imageRefs (inline data cleared) and sent to a vision model', async () => {
    const { client, requests } = fakeOllama([reply({ content: 'A red square' })]);
    const h = harness({ client });
    await createRunSession(makeDeps([]))(h.ctx, { text: 'what is this', images: [{ name: 'a.png', mimeType: 'image/png', dataBase64: pngB64 }] });
    const user = h.session.messages[0] as UserMessage;
    expect(user.images).toEqual([{ name: 'a.png', mimeType: 'image/png', dataBase64: '' }]);
    expect(user.imageRefs).toHaveLength(1);
    expect(user.imageRefs![0]).toMatchObject({ source: 'user', width: 4, height: 3, mimeType: 'image/png' });
    expect(fs.existsSync(path.join(dataDir, 'images', `${user.imageRefs![0].id}.png`))).toBe(true);
    const added = h.events.find((e) => e.type === 'message_added' && e.message.role === 'user');
    expect(added?.type === 'message_added' && JSON.stringify(added.message)).not.toContain(pngB64);
    expect(requests[0].messages[1]).toEqual({ role: 'user', content: 'what is this', images: [pngB64] });
  });

  it('non-vision model: images are described by the vision model once (cached), with status and one notice per run', async () => {
    const shot = screenshotTool();
    const { client, requests, visionRequests } = routingOllama(
      [
        reply({ calls: [{ name: 'take_screenshot', arguments: { target: 'browser', question: 'Is the list empty?' } }] }),
        reply({ calls: [{ name: 'take_screenshot', arguments: { target: 'browser', question: 'Was the item added?' } }] }),
        reply({ content: 'The item was added.' }),
        reply({ content: 'Still fine.' }),
      ],
      ['An empty todo list with an Add button.', 'A todo list with one item "Milk".'],
    );
    const h = harness({ client, model: gptOss, sessionSettings: { model: 'gpt-oss:latest' } });
    expect(await createRunSession(makeDeps([shot]))(h.ctx, { text: 'add an item and check it' })).toEqual({ reason: 'completed' });

    expect(visionRequests).toHaveLength(2);
    expect(visionRequests[0]).toMatchObject({ model: 'qwen3-vl:latest', stream: false, think: false, options: { num_ctx: 8192 } });
    expect(visionRequests[0].messages[0].images).toEqual([pngB64]);
    expect(visionRequests[0].messages[0].content).toContain('screenshot of the web page http://localhost:5173/');
    expect(visionRequests[0].messages[0].content).toContain('Is the list empty?');
    expect(visionRequests[1].messages[0].content).toContain('Was the item added?');

    const analyzing = h.events.filter((e) => e.type === 'session_state' && e.state.status === 'analyzing_image');
    expect(analyzing).toHaveLength(2);
    expect(analyzing[0].type === 'session_state' && analyzing[0].state.statusDetail).toBe('with qwen3-vl:latest');

    const [r1, r2] = toolResults(h.session);
    expect(r1.imageDescriptions).toEqual([{ imageId: r1.images![0].id, model: 'qwen3-vl:latest', text: 'An empty todo list with an Add button.' }]);
    expect(r2.imageDescriptions?.[0].text).toBe('A todo list with one item "Milk".');
    expect(h.events.some((e) => e.type === 'message_updated' && e.message.id === r1.id && (e.message as ToolResultMessage).imageDescriptions?.length)).toBe(true);

    expect(requests[1].messages[3]).toEqual({
      role: 'tool',
      tool_name: 'take_screenshot',
      tool_call_id: r1.toolCallId,
      content: 'Screenshot 1 of http://localhost:5173/ (4×3).\n\n[Image 1 — described by qwen3-vl:latest]\nAn empty todo list with an Add button.',
    });
    expect(requests[2].messages[5].content).toContain('[Image 1 — described by qwen3-vl:latest]\nA todo list with one item "Milk".');
    expect(requests.every((r) => r.messages.every((m) => !m.images))).toBe(true);

    expect(h.session.messages.map((m) => m.role)).toEqual(['user', 'assistant', 'tool', 'notice', 'assistant', 'tool', 'assistant']);
    expect(notices(h.session)).toEqual([expect.objectContaining({ level: 'info', content: 'Used qwen3-vl:latest to look at 2 images' })]);

    // next run: descriptions are cached on the messages → no new vision calls, no new notice
    const h2 = harness({ client, model: gptOss, existing: h.session });
    expect(await createRunSession(makeDeps([shot]))(h2.ctx, { text: 'anything else?' })).toEqual({ reason: 'completed' });
    expect(visionRequests).toHaveLength(2);
    expect(notices(h.session)).toHaveLength(1);
    expect(h2.events.some((e) => e.type === 'session_state' && e.state.status === 'analyzing_image')).toBe(false);
  });

  it('chat mode uses the same routing for attachments; without a vision model the model is told why', async () => {
    const { client, requests, visionRequests } = routingOllama([reply({ content: 'It says 7391.' })], ['The text "SECRET 7391" on white.']);
    const h = harness({ client, model: gptOss, session: { mode: 'chat', title: 'New chat', workspace: null } });
    const outcome = await createRunSession(() => Promise.reject(new Error('deps must not load in chat mode')))(h.ctx, {
      text: 'What number is shown?',
      images: [{ name: 'secret.png', mimeType: 'image/png', dataBase64: pngB64 }],
    });
    expect(outcome).toEqual({ reason: 'completed' });
    expect(visionRequests).toHaveLength(1);
    expect(visionRequests[0].messages[0].content).toContain('attached by the user to a chat message');
    expect(requests[0].messages[1]).toEqual({
      role: 'user',
      content: 'What number is shown?\n\n[Image 1 — described by qwen3-vl:latest]\nThe text "SECRET 7391" on white.',
    });
    expect(notices(h.session).map((m) => m.content)).toEqual(['Used qwen3-vl:latest to look at 1 image']);

    const { client: noVision, requests: r2, visionRequests: v2 } = routingOllama([reply({ content: 'I cannot see it.' })], [], [gptOss]);
    const h2 = harness({ client: noVision, model: gptOss, session: { mode: 'chat', title: 'New chat', workspace: null } });
    await createRunSession(() => Promise.reject(new Error('no deps')))(h2.ctx, {
      text: 'What is this?',
      images: [{ name: 'a.png', mimeType: 'image/png', dataBase64: pngB64 }],
    });
    expect(v2).toHaveLength(0);
    expect(r2[0].messages[1]).toEqual({ role: 'user', content: `What is this?\n\n${IMAGE_UNAVAILABLE_NOTE}` });
    expect(notices(h2.session)).toHaveLength(0);
  });

  it('describes the images and retries when Ollama refuses multimodal input for a model that claims vision', async () => {
    const { client, requests, visionRequests } = routingOllama(
      [new OllamaError('Multimodal data provided, but model does not support multimodal requests.', 400, 'other'), reply({ content: 'A red square.' })],
      ['A small red square.'],
      [qwen],
    );
    const h = harness({ client });
    const outcome = await createRunSession(makeDeps([]))(h.ctx, {
      text: 'what is this',
      images: [{ name: 'a.png', mimeType: 'image/png', dataBase64: pngB64 }],
    });
    expect(outcome).toEqual({ reason: 'completed' });
    expect(requests).toHaveLength(2);
    expect(requests[0].messages[1].images).toEqual([pngB64]);
    expect(requests[1].messages[1]).toEqual({ role: 'user', content: 'what is this\n\n[Image 1 — described by qwen3-vl:latest]\nA small red square.' });
    expect(visionRequests).toHaveLength(1);
    expect(assistants(h.session)).toHaveLength(1);
    expect(assistants(h.session)[0]).toMatchObject({ content: 'A red square.', error: null });
    expect(notices(h.session).map((m) => m.content)).toEqual(['Used qwen3-vl:latest to look at 1 image']);
  });
});

describe('runSession — builders run what they changed (SPEC-PHASE3.md §20)', () => {
  const builderOrigin = { kind: 'reinforce' as const, runId: 'r1', iteration: 1 };
  const writeTool = () => makeTool('write_file', { permission: 'edit', allowedInPlanMode: false });
  const runTool = () => makeTool('run_command', { permission: 'execute', allowedInPlanMode: false });
  const lastUserContents = (req: OllamaChatRequest) => req.messages.filter((m) => m.role === 'user').map((m) => String(m.content));

  it('reminds a Reinforce builder once to run its changes before it finishes', async () => {
    const write = writeTool();
    const run = runTool();
    const { client, requests } = fakeOllama([
      reply({ calls: [{ name: 'write_file', arguments: { path: 'app.py' } }] }),
      reply({ content: 'Done: I wrote app.py and it works.' }),
      reply({ calls: [{ name: 'run_command', arguments: { path: 'python app.py' } }] }),
      reply({ content: 'Ran `python app.py`: it printed 42.' }),
    ]);
    const h = harness({ client, session: { origin: builderOrigin } });
    const outcome = await createRunSession(makeDeps([write, run]))(h.ctx, { text: 'build it' });
    expect(outcome).toEqual({ reason: 'completed' });
    expect(requests).toHaveLength(4);
    expect(lastUserContents(requests[2]).some((c) => c.includes(VERIFY_NUDGE))).toBe(true);
    expect(run.execute).toHaveBeenCalledTimes(1);
  });

  it('does not remind when the builder already ran something after its last edit, nor outside builder sessions', async () => {
    const { client, requests } = fakeOllama([
      reply({ calls: [{ name: 'write_file', arguments: { path: 'a.py' } }] }),
      reply({ calls: [{ name: 'run_command', arguments: { path: 'python a.py' } }] }),
      reply({ content: 'Ran it: OK.' }),
    ]);
    const h = harness({ client, session: { origin: builderOrigin } });
    expect(await createRunSession(makeDeps([writeTool(), runTool()]))(h.ctx, { text: 'x' })).toEqual({ reason: 'completed' });
    expect(requests).toHaveLength(3);

    const plain = fakeOllama([reply({ calls: [{ name: 'write_file', arguments: { path: 'a.py' } }] }), reply({ content: 'Done.' })]);
    const h2 = harness({ client: plain.client });
    expect(await createRunSession(makeDeps([writeTool(), runTool()]))(h2.ctx, { text: 'x' })).toEqual({ reason: 'completed' });
    expect(plain.requests).toHaveLength(2);
  });

  it('reminds only once even when the builder still does not run anything', async () => {
    const { client, requests } = fakeOllama([
      reply({ calls: [{ name: 'write_file', arguments: { path: 'a.py' } }] }),
      reply({ content: 'Done.' }),
      reply({ content: 'Still done.' }),
    ]);
    const h = harness({ client, session: { origin: builderOrigin } });
    expect(await createRunSession(makeDeps([writeTool(), runTool()]))(h.ctx, { text: 'x' })).toEqual({ reason: 'completed' });
    expect(requests).toHaveLength(3);
  });

  it('counts commands, requests, screenshots and the browser as checking the work', () => {
    expect(isVerificationTool({ name: 'run_command', permission: 'execute' })).toBe(true);
    expect(isVerificationTool({ name: 'http_request', permission: 'network' })).toBe(true);
    expect(isVerificationTool({ name: 'browser', permission: 'read' })).toBe(true);
    expect(isVerificationTool({ name: 'read_file', permission: 'read' })).toBe(false);
    const session = { origin: builderOrigin, settings: { permissionMode: 'bypass' } } as unknown as Session;
    expect(needsVerifyNudge(session, 3, 2)).toBe(true);
    expect(needsVerifyNudge(session, 3, 3)).toBe(false);
    expect(needsVerifyNudge(session, 0, 0)).toBe(false);
    expect(needsVerifyNudge({ ...session, origin: null } as unknown as Session, 3, 0)).toBe(false);
  });
});
