import { describe, expect, it, vi } from 'vitest';
import type {
  AssistantMessage,
  ChatMessage,
  GlobalSettings,
  ModelInfo,
  ServerEvent,
  Session,
  ToolResultMessage,
  UserMessage,
} from '../../src/shared/protocol';
import type { RunContext } from '../../src/server/agent/types';
import type { OllamaChatChunk, OllamaChatRequest, OllamaClient } from '../../src/server/ollama/types';
import {
  buildSyntheticUserMessage,
  compactSession,
  compactSessionWith,
  DENSE_CHARS_PER_TOKEN,
  EMERGENCY_TAIL_BUDGET_SCALE,
  ensureUserMessage,
  estimatePromptTokens,
  estimateRequestTokens,
  estimateSessionTokens,
  estimateTokens,
  fitRequestToWindow,
  messageChars,
  planCompaction,
  serializeTranscript,
  SYNTHETIC_USER_SUFFIX,
} from '../../src/server/agent/context';
import type { OllamaMessage } from '../../src/server/ollama/types';

const settings: GlobalSettings = {
  ollamaUrl: 'http://127.0.0.1:11434',
  defaultChatModel: null,
  defaultCodeModel: null,
  defaultEffort: 'medium',
  defaultContextWindow: 8192,
  defaultPermissionMode: 'default',
  keepAlive: '7m',
  maxAgentTurns: 50,
  autoCompact: true,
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

let n = 0;
const user = (content: string): UserMessage => ({ id: `u${++n}`, createdAt: n, role: 'user', content });
const asst = (content: string, extra: Partial<AssistantMessage> = {}): AssistantMessage => ({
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
const toolRes = (toolCallId: string, content: string): ToolResultMessage => ({
  id: `t${++n}`,
  createdAt: n,
  role: 'tool',
  toolCallId,
  toolName: 'read_file',
  content,
  status: 'ok',
  display: null,
  durationMs: 1,
});

function makeSession(messages: ChatMessage[], contextWindow = 8192): Session {
  return {
    id: 's1',
    mode: 'code',
    title: 't',
    createdAt: 0,
    updatedAt: 0,
    workspace: null,
    settings: { model: 'qwen3-vl:latest', effort: 'high', contextWindow, temperature: null, permissionMode: 'default' },
    messages,
    todos: [],
    allowRules: [],
    lastUsage: { promptTokens: 5000, completionTokens: 10, contextWindow, tokensPerSecond: 1 },
  };
}

function fakeClient(respond: (req: OllamaChatRequest) => string | Error | Promise<string>) {
  const requests: OllamaChatRequest[] = [];
  const client: OllamaClient = {
    baseUrl: 'http://fake',
    version: async () => '0',
    listModels: async () => [],
    getModel: async () => null,
    async *chatStream(req, signal) {
      requests.push(structuredClone(req));
      if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
      const r = await respond(req);
      if (r instanceof Error) throw r;
      yield { model: 'm', done: false, message: { role: 'assistant', content: r } } as OllamaChatChunk;
      yield { model: 'm', done: true, done_reason: 'stop', prompt_eval_count: 1, eval_count: 1, eval_duration: 1 } as OllamaChatChunk;
    },
    async chat(req, signal) {
      let content = '';
      for await (const c of client.chatStream(req, signal)) content += c.message?.content ?? '';
      return { content, thinking: '', toolCalls: [], doneReason: 'stop', promptEvalCount: 1, evalCount: 1, evalDurationNs: 1 };
    },
  };
  return { client, requests };
}

function makeCtx(session: Session, client: OllamaClient, controller = new AbortController()) {
  const events: ServerEvent[] = [];
  const setStatus = vi.fn();
  const persist = vi.fn();
  const ctx: RunContext = {
    session,
    settings,
    model: qwen,
    ollama: client,
    signal: controller.signal,
    emit: (e) => events.push(structuredClone(e)),
    setStatus,
    requestPermission: async () => ({ decision: 'deny' }),
    askQuestion: async () => '',
    persist,
  };
  return { ctx, events, setStatus, persist, controller };
}

describe('estimates', () => {
  it('estimateTokens = ceil(chars / 3.5)', () => {
    expect(estimateTokens('')).toBe(0);
    expect(estimateTokens('abcdefg')).toBe(2);
    expect(estimateTokens('abcdefgh')).toBe(3);
  });

  it('uses lastUsage plus what was added since that call', () => {
    const s = makeSession([
      user('x'.repeat(1000)),
      asst('y'.repeat(35), { usage: { promptTokens: 5000, completionTokens: 10, contextWindow: 8192, tokensPerSecond: 1 } }),
      toolRes('c', 'z'.repeat(70)),
    ]);
    expect(estimatePromptTokens(s, 999999)).toBe(5000 + Math.ceil(105 / 3.5));
    s.lastUsage = null;
    expect(estimatePromptTokens(s, 350)).toBe(Math.ceil((350 + 1105) / 3.5));
    expect(estimateSessionTokens(s)).toBe(Math.ceil(1105 / 3.5));
  });
});

describe('planCompaction', () => {
  const msgs: ChatMessage[] = [user('u1'), asst('a1'), user('u2'), asst('a2'), user('u3'), asst('a3')];

  it('manual keeps the last 2 user turns', () => {
    const plan = planCompaction(msgs, { inRun: false, contextWindow: 8192 })!;
    expect(plan.summarize.map((m) => m.id)).toEqual([msgs[0].id, msgs[1].id]);
    expect(plan.keep.map((m) => m.id)).toEqual(msgs.slice(2).map((m) => m.id));
    expect(plan.removedCount).toBe(2);
  });

  it('in a run keeps the last user message and everything after it', () => {
    const plan = planCompaction(msgs, { inRun: true, contextWindow: 8192 })!;
    expect(plan.keep.map((m) => m.id)).toEqual(msgs.slice(4).map((m) => m.id));
    expect(plan.removedCount).toBe(4);
  });

  it('summarizes older steps of one long request (tail mode)', () => {
    const big = 'r'.repeat(4000);
    const long: ChatMessage[] = [user('build it')];
    for (let i = 0; i < 6; i++) {
      long.push(asst('', { toolCalls: [{ id: `c${i}`, name: 'read_file', arguments: { path: `f${i}` } }] }), toolRes(`c${i}`, big));
    }
    const plan = planCompaction(long, { inRun: true, contextWindow: 8192 })!;
    expect(plan).not.toBeNull();
    expect(plan.keep[0]).toBe(long[0]);
    // the kept tail starts at an assistant message (never a dangling tool result)
    expect(plan.keep[1].role).toBe('assistant');
    expect(plan.keep.length).toBeLessThan(long.length);
    expect(plan.summarize[0]).toBe(long[0]);
    expect(plan.removedCount).toBe(long.length - plan.keep.length);
  });

  /** A long request followed by 3 small steps and one last step whose tool results total `lastStepChars`. */
  function longRequest(lastStepChars: [number, number, number]): { request: UserMessage; msgs: ChatMessage[] } {
    const request = user('q'.repeat(33_900));
    const msgs: ChatMessage[] = [request];
    for (let i = 0; i < 3; i++) {
      msgs.push(asst('', { toolCalls: [{ id: `e${i}`, name: 'read_file', arguments: { path: `e${i}` } }] }), toolRes(`e${i}`, 'e'.repeat(2000)));
    }
    msgs.push(
      asst('reading', {
        toolCalls: [
          { id: 'g1', name: 'grep', arguments: {} },
          { id: 'g2', name: 'read_file', arguments: {} },
          { id: 'g3', name: 'http_request', arguments: {} },
        ],
      }),
      toolRes('g1', 'x'.repeat(lastStepChars[0])),
      toolRes('g2', 'y'.repeat(lastStepChars[1])),
      toolRes('g3', 'z'.repeat(lastStepChars[2])),
    );
    return { request, msgs };
  }

  it('tail mode keeps only what fits next to the request, system prompt and tool specs (prompt stays under num_ctx)', () => {
    // Real case (LIVE builder, qwen3.8, 32k window): a 34k-char request + a last step with 31k chars of tool results
    // were kept, the prompt exceeded num_ctx, Ollama cut the request off the front → "no user query found in messages".
    // The tail budget is sized at the DENSE ratio (2.5 chars/token: JSON tool results tokenize far worse than prose)
    // with a further 0.85 safety factor, so the kept steps + request + summary reserve + 20% reply reserve must fit
    // 32768 × 2.5 = 81 920 chars — not the 114 688 the prose ratio would allow.
    const contextWindow = 32768;
    const windowChars = contextWindow * DENSE_CHARS_PER_TOKEN;
    const { request, msgs } = longRequest([2648, 8825, 19_819]);
    const reservedChars = 35_000;
    const plan = planCompaction(msgs, { inRun: true, contextWindow, reservedChars })!;
    expect(plan).not.toBeNull();
    // nothing but the request survives: with 35k chars of overhead not even one small step fits next to it
    expect(plan.keep).toEqual([request]);
    expect(plan.removedCount).toBe(msgs.length - 1);

    // Even without any overhead the 31k-char last step no longer fits next to the 34k-char request: 65 350 chars is
    // more than the 81 920 × 0.8 − 6 000 (summary reserve) = 59 536 chars the dense budget leaves → only the request
    // is kept verbatim and the last step is summarized (the prose ratio would have kept it and overflowed num_ctx).
    const roomy = planCompaction(msgs, { inRun: true, contextWindow })!;
    expect(roomy.keep).toEqual([request]);
    expect(messageChars(request) + 2648 + 8825 + 19_819).toBeGreaterThan(windowChars * 0.8 - 6000);

    // A moderate last step (15k chars) fits and is kept verbatim together with the two steps before it.
    const moderate = longRequest([2648, 4352, 8000]);
    const fits = planCompaction(moderate.msgs, { inRun: true, contextWindow })!;
    expect(fits).not.toBeNull();
    expect(fits.keep[0]).toBe(moderate.request);
    expect(fits.keep.filter((m) => m.role === 'tool').map((m) => m.role === 'tool' && m.toolCallId)).toEqual(['e1', 'e2', 'g1', 'g2', 'g3']);
    expect(fits.keep.length).toBe(9);
    expect(fits.removedCount).toBe(2);
    const keptChars = fits.keep.reduce((sum, m) => sum + messageChars(m), 0);
    expect(keptChars + 6000).toBeLessThan(windowChars * 0.8);
  });

  it('tailBudgetScale keeps far fewer recent steps (emergency re-compaction of the request guard)', () => {
    const contextWindow = 32768;
    const { request, msgs } = longRequest([2648, 4352, 8000]);
    expect(planCompaction(msgs, { inRun: true, contextWindow })!.keep.length).toBe(9);
    const emergency = planCompaction(msgs, { inRun: true, contextWindow, tailBudgetScale: EMERGENCY_TAIL_BUDGET_SCALE })!;
    expect(emergency).not.toBeNull();
    expect(emergency.keep).toEqual([request]);
    expect(emergency.removedCount).toBe(msgs.length - 1);
    // out-of-range scales fall back to the full budget
    expect(planCompaction(msgs, { inRun: true, contextWindow, tailBudgetScale: 0 })!.keep.length).toBe(9);
    expect(planCompaction(msgs, { inRun: true, contextWindow, tailBudgetScale: 7 })!.keep.length).toBe(9);
  });

  it('returns null when there is nothing to summarize', () => {
    expect(planCompaction([user('hi'), asst('hello')], { inRun: false, contextWindow: 8192 })).toBeNull();
    expect(planCompaction([], { inRun: true, contextWindow: 8192 })).toBeNull();
  });
});

describe('request guard helpers', () => {
  const sys = (content: string): OllamaMessage => ({ role: 'system', content });
  const usr = (content: string): OllamaMessage => ({ role: 'user', content });
  const tool = (id: string, content: string): OllamaMessage => ({ role: 'tool', tool_name: 'http_request', tool_call_id: id, content });
  const call = (ids: string[]): OllamaMessage => ({
    role: 'assistant',
    content: '',
    tool_calls: ids.map((id) => ({ id, function: { name: 'http_request', arguments: { url: 'http://127.0.0.1:8787/api/state' } } })),
  });

  it('estimateRequestTokens counts text, tool calls, images and the tool specs at the given ratio', () => {
    const messages: OllamaMessage[] = [sys('a'.repeat(350)), usr('b'.repeat(350)), { ...tool('c', 'c'.repeat(700)), images: ['AAAA'] }];
    expect(estimateRequestTokens(messages)).toBe(400 + 800);
    expect(estimateRequestTokens(messages, 350)).toBe(400 + 800 + 100);
    expect(estimateRequestTokens(messages, 350, DENSE_CHARS_PER_TOKEN)).toBe(Math.ceil((1400 + 350) / 2.5) + 800);
    expect(estimateRequestTokens([call(['x'])])).toBe(Math.ceil(JSON.stringify(call(['x']).tool_calls).length / 3.5));
    expect(estimateRequestTokens([])).toBe(0);
  });

  it('buildSyntheticUserMessage reproduces the first ~600 chars of the original request, else the title', () => {
    const long = 'Build a paper-trading policy. ' + 'detail '.repeat(200);
    const s = makeSession([user(long), asst('ok'), user('and then')]);
    const m = buildSyntheticUserMessage(s);
    expect(m.role).toBe('user');
    expect(m.content.endsWith(SYNTHETIC_USER_SUFFIX)).toBe(true);
    const head = m.content.slice(0, -SYNTHETIC_USER_SUFFIX.length);
    expect(head.length).toBeLessThanOrEqual(600);
    expect(head.length).toBeGreaterThan(550);
    expect(long.startsWith(head)).toBe(true);

    const short = makeSession([user('  fix it  ')]);
    expect(buildSyntheticUserMessage(short).content).toBe(`fix it${SYNTHETIC_USER_SUFFIX}`);

    const compacted = makeSession([{ id: 's', createdAt: 0, role: 'summary', content: 'earlier', replacedCount: 3 }, asst('x')]);
    compacted.title = 'Build the widget';
    expect(buildSyntheticUserMessage(compacted).content).toBe(`Build the widget${SYNTHETIC_USER_SUFFIX}`);
    compacted.title = '';
    expect(buildSyntheticUserMessage(compacted).content).toBe(`Continue the task${SYNTHETIC_USER_SUFFIX}`);
  });

  it('ensureUserMessage inserts the synthetic turn right after the system message only when no user turn exists', () => {
    const synthetic = usr('go on');
    const withUser = [sys('s'), usr('u'), call(['a']), tool('a', 'r')];
    expect(ensureUserMessage(withUser, synthetic)).toEqual({ messages: withUser, injected: false });
    const without = [sys('s'), call(['a']), tool('a', 'r')];
    const fixed = ensureUserMessage(without, synthetic);
    expect(fixed.injected).toBe(true);
    expect(fixed.messages.map((m) => m.role)).toEqual(['system', 'user', 'assistant', 'tool']);
    expect(fixed.messages[1]).toBe(synthetic);
    expect(without).toHaveLength(3);
    expect(ensureUserMessage([call(['a'])], synthetic).messages.map((m) => m.role)).toEqual(['user', 'assistant']);
  });

  describe('fitRequestToWindow', () => {
    const build = (a = 7000, b = 3500) => [sys('s'.repeat(700)), usr('r'.repeat(350)), call(['a', 'b']), tool('a', 'A'.repeat(a)), tool('b', 'B'.repeat(b))];

    it('returns the request unchanged while the estimate is below num_ctx', () => {
      const messages = build();
      const res = fitRequestToWindow(messages, { numCtx: 4000, toolSpecChars: 500 });
      expect(res.messages).toBe(messages);
      expect(res.clippedMessages).toBe(0);
      expect(res.estimatedTokens).toBe(estimateRequestTokens(messages, 500));
    });

    it('clips the largest tool results first, levelled, down to the reply reserve; never the system message or the session', () => {
      const messages = build();
      const before = structuredClone(messages);
      const res = fitRequestToWindow(messages, { numCtx: 1000 });
      expect(res.clippedMessages).toBe(2);
      expect(res.clippedChars).toBeGreaterThan(7000);
      expect(res.messages[0]).toEqual(messages[0]);
      expect(res.messages[1]).toEqual(messages[1]);
      expect(res.messages[2]).toEqual(messages[2]);
      for (const m of res.messages.slice(3)) {
        expect(m.role).toBe('tool');
        expect(m.content.length).toBeLessThanOrEqual(1500);
        expect(m.content).toContain('characters omitted');
        expect(m.content.startsWith(m.tool_call_id === 'a' ? 'AAAA' : 'BBBB')).toBe(true);
      }
      expect(res.estimatedTokens).toBeLessThan(estimateRequestTokens(messages));
      expect(messages).toEqual(before); // the input (and so the session) is never mutated
    });

    it('with force (Ollama rejected the prompt) removes only the excess, from the largest result', () => {
      const messages = build();
      const estimate = estimateRequestTokens(messages);
      const numCtx = Math.floor(estimate / 0.8) - 100; // "fits" by the estimate, but Ollama said otherwise
      expect(fitRequestToWindow(messages, { numCtx }).clippedMessages).toBe(0);
      const res = fitRequestToWindow(messages, { numCtx, force: true });
      expect(res.clippedMessages).toBe(1);
      expect(res.messages[3].content.length).toBeLessThan(7000);
      expect(res.messages[3].content.length).toBeGreaterThan(3500);
      expect(res.messages[4].content).toBe('B'.repeat(3500));
      expect(res.estimatedTokens).toBeLessThanOrEqual(Math.floor(numCtx * 0.8));
    });

    it('sizes at the dense ratio when asked', () => {
      const messages = build();
      const res = fitRequestToWindow(messages, { numCtx: 4000, charsPerToken: DENSE_CHARS_PER_TOKEN });
      expect(res.clippedMessages).toBe(2);
      expect(res.estimatedTokens).toBeLessThanOrEqual(3200);
      expect(estimateRequestTokens(res.messages, 0, DENSE_CHARS_PER_TOKEN)).toBeLessThanOrEqual(3200);
    });

    it('falls through to assistant text and older user messages before touching the latest user message', () => {
      const messages: OllamaMessage[] = [
        sys('s'.repeat(700)),
        usr('first request '.repeat(500)),
        { role: 'assistant', content: 'thoughts '.repeat(800) },
        usr('latest request '.repeat(400)),
      ];
      const res = fitRequestToWindow(messages, { numCtx: 1500 });
      expect(res.messages[0].content).toBe(messages[0].content);
      expect(res.messages[2].content.length).toBeLessThanOrEqual(3000);
      expect(res.messages[1].content.length).toBeLessThanOrEqual(3000);
      expect(res.messages[3].content.length).toBeLessThanOrEqual(3000);
      expect(res.messages[3].content.startsWith('latest request')).toBe(true);
      // with a little more room the latest request is not touched at all
      const roomy = fitRequestToWindow(messages, { numCtx: 5000 });
      expect(roomy.clippedMessages).toBeGreaterThan(0);
      expect(roomy.messages[3].content).toBe(messages[3].content);
    });

    it('text protocol: <tool_result> user messages count as tool results; the last user turn is protected', () => {
      const messages: OllamaMessage[] = [
        sys('s'.repeat(700)),
        usr('the request'),
        { role: 'assistant', content: '<tool_call>{"name":"http_request","arguments":{}}</tool_call>' },
        usr(`<tool_result name="http_request" id="a">\n${'A'.repeat(7000)}\n</tool_result>`),
        { role: 'assistant', content: '<tool_call>{"name":"http_request","arguments":{}}</tool_call>' },
        usr(`<tool_result name="http_request" id="b">\n${'B'.repeat(7000)}\n</tool_result>\n\nContinue.`),
      ];
      const res = fitRequestToWindow(messages, { numCtx: 4000 });
      expect(res.clippedMessages).toBe(1);
      expect(res.messages[1].content).toBe('the request');
      expect(res.messages[3].content.length).toBeLessThan(7000);
      expect(res.messages[3].content).toContain('characters omitted');
      expect(res.messages[5].content).toBe(messages[5].content);
      const tighter = fitRequestToWindow(messages, { numCtx: 1200 });
      expect(tighter.messages[5].content.length).toBeLessThanOrEqual(3000);
      expect(tighter.messages[5].content.startsWith('<tool_result name="http_request" id="b">')).toBe(true);
    });
  });
});

describe('serializeTranscript', () => {
  it('clips tool results to 1500 chars and messages to 6000', () => {
    const entries = serializeTranscript([
      user('u'.repeat(9000)),
      asst('ok', { toolCalls: [{ id: 'c', name: 'read_file', arguments: { path: 'a.ts' } }] }),
      toolRes('c', 't'.repeat(5000)),
    ]);
    expect(entries[0].length).toBeLessThanOrEqual(6100);
    expect(entries[0]).toContain('characters omitted');
    expect(entries[1]).toContain('[tool call] read_file {"path":"a.ts"}');
    expect(entries[2].startsWith('TOOL RESULT (read_file, ok):')).toBe(true);
    expect(entries[2].length).toBeLessThan(1600);
  });
});

describe('compactSession', () => {
  it('replaces older messages with a summary and a notice', async () => {
    const messages: ChatMessage[] = [
      user('Please fix the build'),
      asst('Reading', { toolCalls: [{ id: 'c1', name: 'read_file', arguments: { path: 'a.ts' } }] }),
      toolRes('c1', 'SECRET-TAIL'.padStart(5000, 'x')),
      user('u2'),
      asst('a2'),
      user('u3'),
      asst('a3'),
    ];
    const session = makeSession(messages);
    const { client, requests } = fakeClient(() => '<think>hmm</think>## User goals and requests\nFix the build');
    const { ctx, events, setStatus, persist } = makeCtx(session, client);

    await compactSession(ctx);

    expect(setStatus).toHaveBeenCalledWith('compacting');
    expect(requests).toHaveLength(1);
    const req = requests[0];
    expect(req.model).toBe('qwen3-vl:latest');
    expect(req.think).toBe(false);
    expect(req.keep_alive).toBe('7m');
    expect(req.options?.num_ctx).toBe(8192);
    expect(req.tools).toBeUndefined();
    const prompt = req.messages[1].content;
    expect(prompt).toContain('USER:\nPlease fix the build');
    expect(prompt).toContain('Files created or modified');
    expect(prompt).toContain('## Files already read (path: what it contains, one line each');
    expect(prompt).toContain('## Tools already run (one line:');
    expect(prompt).toContain('Next steps');
    expect(prompt).not.toContain('x'.repeat(2000));

    expect(session.messages.map((m) => m.role)).toEqual(['summary', 'user', 'assistant', 'user', 'assistant', 'notice']);
    const summary = session.messages[0];
    expect(summary.role === 'summary' && summary.content).toBe('## User goals and requests\nFix the build');
    expect(summary.role === 'summary' && summary.replacedCount).toBe(3);
    expect(session.messages[5].content).toBe('Context compacted: 3 messages summarized');
    expect(session.lastUsage).toBeNull();
    expect(persist).toHaveBeenCalled();
    const replaced = events.find((e) => e.type === 'messages_replaced');
    expect(replaced && replaced.type === 'messages_replaced' && replaced.messages).toHaveLength(6);
  });

  it('folds a previous summary into the new one and accumulates replacedCount', async () => {
    const session = makeSession([
      { id: 'old', createdAt: 0, role: 'summary', content: 'OLD SUMMARY TEXT', replacedCount: 10 },
      user('u1'),
      asst('a1'),
      user('u2'),
      asst('a2'),
      user('u3'),
    ]);
    const { client, requests } = fakeClient(() => 'NEW');
    const { ctx } = makeCtx(session, client);
    await compactSessionWith(ctx, { instructions: 'Focus on tests.' });
    expect(requests[0].messages[1].content).toContain('[SUMMARY OF EARLIER CONVERSATION]\nOLD SUMMARY TEXT');
    expect(requests[0].messages[1].content).toContain('Additional instructions for this summary: Focus on tests.');
    const s = session.messages[0];
    expect(s.role).toBe('summary');
    expect(s.role === 'summary' && s.replacedCount).toBe(12);
    expect(session.messages.filter((m) => m.role === 'summary')).toHaveLength(1);
  });

  it('summarizes in chunks and merges when the transcript is too large for the window', async () => {
    const messages: ChatMessage[] = [];
    for (let i = 0; i < 6; i++) messages.push(user(`question ${i} ` + 'q'.repeat(900)), asst(`answer ${i} ` + 'a'.repeat(900)));
    const session = makeSession(messages, 1024);
    const { client, requests } = fakeClient((req) => (req.messages[1].content.includes('<summaries>') ? 'MERGED SUMMARY' : 'partial summary'));
    const { ctx } = makeCtx(session, { ...client, chat: client.chat } as OllamaClient);
    await compactSessionWith(ctx, {});
    expect(requests.length).toBeGreaterThanOrEqual(3);
    expect(requests.slice(0, -1).every((r) => r.messages[1].content.includes('<transcript part='))).toBe(true);
    expect(requests[requests.length - 1].messages[1].content).toContain('<summaries>');
    for (const r of requests) expect(r.options?.num_ctx).toBe(1024);
    expect(session.messages[0].content).toBe('MERGED SUMMARY');
  });

  it('leaves the session untouched when the model returns an empty summary', async () => {
    const messages: ChatMessage[] = [user('u1'), asst('a1'), user('u2'), asst('a2'), user('u3')];
    const session = makeSession(messages);
    const before = structuredClone(session.messages);
    const { client } = fakeClient(() => '<think>only thoughts</think>   ');
    const { ctx, events } = makeCtx(session, client);
    await expect(compactSessionWith(ctx, {})).rejects.toThrow(/empty summary/);
    expect(session.messages).toEqual(before);
    expect(events).toHaveLength(0);
  });

  it('leaves the session untouched when aborted', async () => {
    const messages: ChatMessage[] = [user('u1'), asst('a1'), user('u2'), asst('a2'), user('u3')];
    const session = makeSession(messages);
    const before = structuredClone(session.messages);
    const controller = new AbortController();
    const { client } = fakeClient(async () => {
      controller.abort();
      return 'summary';
    });
    const { ctx } = makeCtx(session, client, controller);
    await expect(compactSessionWith(ctx, {})).rejects.toThrow();
    expect(session.messages).toEqual(before);
  });

  it('refuses when there is nothing to compact', async () => {
    const session = makeSession([user('hi'), asst('hello')]);
    const { client, requests } = fakeClient(() => 'x');
    const { ctx } = makeCtx(session, client);
    await expect(compactSessionWith(ctx, {})).rejects.toThrow(/Nothing to compact/);
    expect(requests).toHaveLength(0);
  });
});
