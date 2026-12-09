import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';
import type { ModelInfo, ServerEvent, Session, TodoItem } from '../../src/shared/protocol';
import type { RunContext } from '../../src/server/agent/types';
import type { OllamaChatChunk, OllamaChatRequest, OllamaClient } from '../../src/server/ollama/types';
import type { ToolDefinition, ToolResult } from '../../src/server/tools/types';
import {
  INTENT_NUDGE,
  MAX_INTENT_NUDGES,
  announcesAction,
  createRunSession,
  needsIntentNudge,
  type AgentDeps,
} from '../../src/server/agent/loop';
import { defaultSettings } from '../../src/server/config';

/** Intent-without-action nudge of the agent loop (SPEC-PHASE3.md §11.3) with a scripted fake Ollama. */

let ws: string;
beforeAll(() => {
  ws = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-loop-intent-'));
});
afterAll(() => fs.rmSync(ws, { recursive: true, force: true }));

const model: ModelInfo = {
  name: 'qwen3.6:latest',
  family: 'qwen3',
  parameterSize: '35B',
  quantization: 'Q4_K_M',
  sizeBytes: 1,
  contextLength: 262144,
  capabilities: { completion: true, tools: true, thinking: false, vision: false },
  isCloud: false,
  modifiedAt: '',
  supportedEfforts: ['off'],
};

function fakeOllama(steps: OllamaChatChunk[][]) {
  const requests: OllamaChatRequest[] = [];
  const client: OllamaClient = {
    baseUrl: 'http://fake',
    version: async () => '0.0.0',
    listModels: async () => [],
    getModel: async () => null,
    async *chatStream(req) {
      requests.push(structuredClone(req));
      const step = steps.shift();
      if (!step) throw new Error('unexpected extra model call');
      for (const c of step) yield c;
    },
    async chat() {
      throw new Error('not used');
    },
  };
  return { client, requests };
}

function reply(o: { content?: string; calls?: { name: string; arguments: Record<string, unknown> }[] }): OllamaChatChunk[] {
  const chunks: OllamaChatChunk[] = [];
  if (o.content) chunks.push({ model: 'm', done: false, message: { role: 'assistant', content: o.content } });
  if (o.calls) {
    chunks.push({
      model: 'm',
      done: false,
      message: { role: 'assistant', content: '', tool_calls: o.calls.map((c, i) => ({ function: { index: i, name: c.name, arguments: c.arguments } })) },
    });
  }
  chunks.push({ model: 'm', done: true, done_reason: 'stop', prompt_eval_count: 10, eval_count: 5, eval_duration: 1_000_000 });
  return chunks;
}

function makeTool(name: string): ToolDefinition {
  return {
    name,
    description: `${name} tool`,
    parameters: { type: 'object', properties: { path: { type: 'string' } }, required: ['path'] },
    permission: 'read',
    allowedInPlanMode: true,
    describe: () => name,
    execute: vi.fn(async (args: { path?: string }): Promise<ToolResult> => ({ content: `wrote ${args.path}` })),
  };
}

function makeDeps(tools: ToolDefinition[], extra: Partial<AgentDeps> = {}): AgentDeps {
  return {
    getToolsForMode: () => tools,
    getTool: (n) => tools.find((t) => t.name === n),
    toOllamaTools: (ts) =>
      ts.map((t) => ({ type: 'function' as const, function: { name: t.name, description: t.description, parameters: t.parameters as unknown as Record<string, unknown> } })),
    checkPermission: () => ({ action: 'allow' }),
    truncateMiddle: (text) => text,
    getDataDir: () => ws,
    ...extra,
  };
}

function context(client: OllamaClient, todos: TodoItem[] = [], permissionMode: Session['settings']['permissionMode'] = 'bypass') {
  const events: ServerEvent[] = [];
  const session: Session = {
    id: 's-intent',
    mode: 'code',
    title: 'New session',
    createdAt: 0,
    updatedAt: 0,
    workspace: ws,
    settings: { model: model.name, effort: 'off', contextWindow: 8192, temperature: null, permissionMode },
    messages: [],
    todos,
    allowRules: [],
    lastUsage: null,
  };
  const ctx = {
    session,
    settings: { ...defaultSettings(), autoCompact: false, maxAgentTurns: 20 },
    model,
    ollama: client,
    signal: new AbortController().signal,
    emit: (e: ServerEvent) => events.push(e),
    setStatus: () => undefined,
    requestPermission: async () => ({ decision: 'allow_once' as const }),
    askQuestion: async () => 'yes',
    persist: () => undefined,
  } as unknown as RunContext;
  return { ctx, session, events };
}

describe('intent-without-action nudge', () => {
  it('detects announcements, not questions or finished answers', () => {
    expect(announcesAction("Now I'll write the RL training module and supporting files. Let me start with the core training logic:")).toBe(true);
    expect(announcesAction('I read the docs. Let me create rl/train.py')).toBe(true);
    expect(announcesAction("Next, I'll add the reward tests.")).toBe(true);
    expect(announcesAction('I will now run the tests')).toBe(true);
    expect(announcesAction("Here is the plan:")).toBe(true);
    expect(announcesAction('Should I write the module now?')).toBe(false);
    expect(announcesAction('All tests pass. Let me know if you need anything else.')).toBe(false);
    expect(announcesAction('Created rl/train.py and verified it with the replay.')).toBe(false);
    expect(announcesAction('Here is the function:\n```python\ndef f():\n    pass\n```')).toBe(false);
    expect(needsIntentNudge('Done.', [{ id: 't1', content: 'write rl/train.py', status: 'in_progress' }], 'bypass')).toBe(true);
    expect(needsIntentNudge('Done.', [{ id: 't1', content: 'write rl/train.py', status: 'completed' }], 'bypass')).toBe(false);
    expect(needsIntentNudge('Which port does the desk use?', [{ id: 't1', content: 'x', status: 'pending' }], 'bypass')).toBe(false);
    expect(needsIntentNudge('1. Read docs\n2. Write code', [{ id: 't1', content: 'x', status: 'pending' }], 'plan')).toBe(false);
  });

  it('nudges a reply that announces work without a tool call, hidden from the transcript, then the tools run', async () => {
    const writeFile = makeTool('write_file');
    const { client, requests } = fakeOllama([
      reply({ content: "Now I'll write the RL training module and supporting files. Let me start with the core training logic:" }),
      reply({ calls: [{ name: 'write_file', arguments: { path: 'rl/train.py' } }] }),
      reply({ content: 'Created rl/train.py.' }),
    ]);
    const { ctx, session } = context(client);
    const outcome = await createRunSession(makeDeps([writeFile]))(ctx, { text: 'Build the RL module' });

    expect(outcome).toEqual({ reason: 'completed' });
    expect(requests).toHaveLength(3);
    const nudged = requests[1].messages;
    expect(nudged[nudged.length - 1]).toEqual({ role: 'user', content: INTENT_NUDGE });
    expect(requests[2].messages.some((m) => m.content === INTENT_NUDGE)).toBe(false);
    expect(writeFile.execute).toHaveBeenCalledTimes(1);
    expect(session.messages.map((m) => m.role)).toEqual(['user', 'assistant', 'assistant', 'tool', 'assistant']);
    expect(session.messages.some((m) => 'content' in m && m.content === INTENT_NUDGE)).toBe(false);
  });

  it('does not nudge a question to the user', async () => {
    const { client, requests } = fakeOllama([reply({ content: 'The docs mention two desks. Should I use the paper desk on port 8787?' })]);
    const { ctx } = context(client, [{ id: 't1', content: 'pick a desk', status: 'pending' }]);
    const outcome = await createRunSession(makeDeps([makeTool('write_file')]))(ctx, { text: 'Start' });
    expect(outcome).toEqual({ reason: 'completed' });
    expect(requests).toHaveLength(1);
  });

  it(`nudges open todos at most ${MAX_INTENT_NUDGES} times per run`, async () => {
    const { client, requests } = fakeOllama([reply({ content: 'Working on it.' }), reply({ content: 'Still on it.' }), reply({ content: 'Done.' })]);
    const { ctx, session } = context(client, [{ id: 't1', content: 'write rl/train.py', status: 'in_progress' }]);
    const outcome = await createRunSession(makeDeps([makeTool('write_file')]))(ctx, { text: 'Go' });
    expect(outcome).toEqual({ reason: 'completed' });
    expect(requests).toHaveLength(1 + MAX_INTENT_NUDGES);
    expect(session.messages.map((m) => m.role)).toEqual(['user', 'assistant', 'assistant', 'assistant']);
  });

  it('gets its tools from getToolsForSession when available', async () => {
    const modeTool = makeTool('read_file');
    const sessionTool = makeTool('run_status');
    const getToolsForSession = vi.fn(() => [modeTool, sessionTool]);
    const { client, requests } = fakeOllama([reply({ content: 'All good.' })]);
    const { ctx, session } = context(client);
    await createRunSession(makeDeps([modeTool], { getToolsForSession }))(ctx, { text: 'Status?' });
    expect(getToolsForSession).toHaveBeenCalledWith(session, ctx.settings);
    expect(requests[0].tools?.map((t) => t.function.name)).toEqual(['read_file', 'run_status']);
  });
});
