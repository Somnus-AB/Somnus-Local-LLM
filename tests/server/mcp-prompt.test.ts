import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';
import type { GlobalSettings, ModelInfo, ServerEvent, Session } from '../../src/shared/protocol';
import type { RunContext } from '../../src/server/agent/types';
import type { OllamaChatChunk, OllamaChatRequest, OllamaClient } from '../../src/server/ollama/types';
import type { ToolDefinition, ToolResult } from '../../src/server/tools/types';
import { createRunSession, type AgentDeps } from '../../src/server/agent/loop';
import { buildCodeSystemPrompt, mcpBlock } from '../../src/server/agent/systemPrompt';
import { defaultSettings } from '../../src/server/config';

let ws: string;
beforeAll(() => {
  ws = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-mcp-prompt-'));
});
afterAll(() => fs.rmSync(ws, { recursive: true, force: true }));

const settings: GlobalSettings = { ...defaultSettings(), shell: 'powershell', enableMcpTools: true };

const model: ModelInfo = {
  name: 'qwen3:latest',
  family: 'qwen3',
  parameterSize: '8B',
  quantization: 'Q4_K_M',
  sizeBytes: 1,
  contextLength: 32768,
  capabilities: { completion: true, tools: true, thinking: true, vision: false },
  isCloud: false,
  modifiedAt: '',
  supportedEfforts: ['off', 'low', 'medium', 'high'],
};

function tool(name: string, overrides: Partial<ToolDefinition> = {}): ToolDefinition {
  return {
    name,
    description: `${name} tool`,
    parameters: { type: 'object', properties: {} },
    permission: 'read',
    allowedInPlanMode: true,
    describe: () => name,
    execute: vi.fn(async (): Promise<ToolResult> => ({ content: 'ok' })),
    ...overrides,
  };
}

function mcpTool(server: string, name: string, readOnly: boolean, extra: Partial<ToolDefinition['source']> = {}): ToolDefinition {
  return tool(`${server}__${name}`, {
    description: `${name} of ${server}`,
    permission: readOnly ? 'read' : 'execute',
    allowedInPlanMode: readOnly,
    source: { kind: 'mcp', server, tool: name, serverName: 'paper desk', instructions: 'Call get_market_state before trading.', ...extra },
  });
}

function session(): Session {
  return {
    id: 's1',
    mode: 'code',
    title: 't',
    createdAt: 0,
    updatedAt: 0,
    workspace: ws,
    settings: { model: model.name, effort: 'medium', contextWindow: 8192, temperature: null, permissionMode: 'default' },
    messages: [],
    todos: [],
    allowRules: [],
    lastUsage: null,
  } as Session;
}

describe('mcpBlock / system prompt', () => {
  it('is absent without MCP tools', () => {
    expect(mcpBlock([tool('read_file')])).toBeNull();
    const prompt = buildCodeSystemPrompt({ model, session: session(), settings, tools: [tool('read_file')], protocol: 'native', summary: null, dataDir: null });
    expect(prompt).not.toContain('# MCP tools');
  });

  it('lists each server with its tools, read-only tools and instructions', () => {
    const tools = [tool('read_file'), mcpTool('desk', 'get_market_state', true), mcpTool('desk', 'buy', false)];
    const block = mcpBlock(tools)!;
    expect(block).toContain('# MCP tools');
    expect(block).toContain('`desk` (paper desk): desk__get_market_state, desk__buy — read-only: desk__get_market_state');
    expect(block).toContain('Call get_market_state before trading.');
    const native = buildCodeSystemPrompt({ model, session: session(), settings, tools, protocol: 'native', summary: null, dataDir: null });
    expect(native).toContain('# MCP tools');
    expect(native).not.toContain('## desk__buy'); // native protocol: tool schemas travel as Ollama tools, not prompt text
    const text = buildCodeSystemPrompt({ model, session: session(), settings, tools, protocol: 'text', summary: null, dataDir: null });
    expect(text).toContain('# MCP tools');
    expect(text).toContain('## desk__buy');
  });
});

// ───────── the loop prepares session tools before the first model call ─────────

function fakeOllama(replies: string[]) {
  const requests: OllamaChatRequest[] = [];
  const client: OllamaClient = {
    baseUrl: 'http://fake',
    version: async () => '0.0.0',
    listModels: async () => [],
    getModel: async () => null,
    async *chatStream(req) {
      requests.push(structuredClone(req));
      const content = replies.shift();
      if (content === undefined) throw new Error('unexpected extra model call');
      const chunks: OllamaChatChunk[] = [
        { model: 'm', done: false, message: { role: 'assistant', content } },
        { model: 'm', done: true, done_reason: 'stop', prompt_eval_count: 10, eval_count: 5, eval_duration: 1_000_000 },
      ];
      for (const c of chunks) yield c;
    },
    async chat() {
      throw new Error('not used');
    },
  };
  return { client, requests };
}

describe('AgentDeps.prepareSession', () => {
  it('runs before the first model call so freshly started MCP tools are offered from turn one', async () => {
    const readFile = tool('read_file');
    const mcp = mcpTool('desk', 'get_market_state', true);
    let ready = false;
    const order: string[] = [];
    const deps: AgentDeps = {
      getToolsForMode: () => [readFile],
      getToolsForSession: () => {
        order.push('tools');
        return ready ? [readFile, mcp] : [readFile];
      },
      getTool: (n) => [readFile, mcp].find((t) => t.name === n),
      toOllamaTools: (ts) => ts.map((t) => ({ type: 'function' as const, function: { name: t.name, description: t.description, parameters: t.parameters as unknown as Record<string, unknown> } })),
      checkPermission: () => ({ action: 'allow' }),
      truncateMiddle: (text) => text,
      getDataDir: () => ws,
      prepareSession: vi.fn(async () => {
        order.push('prepare');
        await new Promise((r) => setTimeout(r, 10));
        ready = true;
      }),
    };
    const { client, requests } = fakeOllama(['Done.']);
    const s = session();
    const events: ServerEvent[] = [];
    const ctx: RunContext = {
      session: s,
      settings,
      model,
      ollama: client,
      signal: new AbortController().signal,
      emit: (e) => events.push(e),
      setStatus: () => undefined,
      requestPermission: async () => ({ decision: 'allow_once' }),
      askQuestion: async () => 'yes',
      persist: vi.fn(),
    };
    const outcome = await createRunSession(deps)(ctx, { text: 'What is the market state?' });
    expect(outcome).toEqual({ reason: 'completed' });
    expect(deps.prepareSession).toHaveBeenCalledWith(s, settings, expect.any(AbortSignal));
    expect(order[0]).toBe('prepare');
    expect(requests[0].tools?.map((t) => t.function.name)).toEqual(['read_file', 'desk__get_market_state']);
    expect(requests[0].messages[0].content).toContain('# MCP tools');
  });

  it('never fails the run when preparation throws', async () => {
    const readFile = tool('read_file');
    const deps: AgentDeps = {
      getToolsForMode: () => [readFile],
      getTool: (n) => (n === 'read_file' ? readFile : undefined),
      toOllamaTools: (ts) => ts.map((t) => ({ type: 'function' as const, function: { name: t.name, description: t.description, parameters: t.parameters as unknown as Record<string, unknown> } })),
      checkPermission: () => ({ action: 'allow' }),
      truncateMiddle: (text) => text,
      getDataDir: () => ws,
      prepareSession: async () => {
        throw new Error('mcp exploded');
      },
    };
    const { client, requests } = fakeOllama(['Fine.']);
    const ctx: RunContext = {
      session: session(),
      settings,
      model,
      ollama: client,
      signal: new AbortController().signal,
      emit: () => undefined,
      setStatus: () => undefined,
      requestPermission: async () => ({ decision: 'allow_once' }),
      askQuestion: async () => 'yes',
      persist: vi.fn(),
    };
    const spy = vi.spyOn(console, 'error').mockImplementation(() => undefined);
    try {
      expect(await createRunSession(deps)(ctx, { text: 'hi' })).toEqual({ reason: 'completed' });
    } finally {
      spy.mockRestore();
    }
    expect(requests).toHaveLength(1);
  });
});
