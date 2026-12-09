import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type {
  AssistantMessage,
  ChatMessage,
  GlobalSettings,
  ImageRef,
  ModelInfo,
  RunStatus,
  Session,
  ToolResultMessage,
  UserMessage,
} from '../../src/shared/protocol';
import { defaultSettings, getDataDirOverride, restoreDataDirOverride, setDataDir } from '../../src/server/config';
import { OllamaError, type OllamaChatChunk, type OllamaChatRequest, type OllamaClient } from '../../src/server/ollama/types';
import { IMAGE_ROUTING_OFF_NOTE, IMAGE_UNAVAILABLE_NOTE } from '../../src/server/agent/messages';
import { saveImage } from '../../src/server/vision/images';
import {
  buildVisionPrompt,
  createImageRoutingState,
  describeImageData,
  describeImages,
  imageContextFor,
  pickVisionModel,
  prepareImageRouting,
  resolveVisionModel,
  VISION_NUM_CTX,
  VisionUnavailableError,
  type VisionContext,
} from '../../src/server/vision/router';
import { makePng, modelInfo } from './vision-fixtures';

let dataDir: string;
let previous: string | null;
beforeAll(() => {
  previous = getDataDirOverride();
  dataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-router-'));
  setDataDir(dataDir);
});
afterAll(() => {
  restoreDataDirOverride(previous);
  fs.rmSync(dataDir, { recursive: true, force: true });
});

const settings = (patch: Partial<GlobalSettings> = {}): GlobalSettings => ({ ...defaultSettings(), keepAlive: '5m', ...patch });

const qwenVl = modelInfo('qwen3-vl:latest', { tools: true, thinking: true, vision: true }, { sizeBytes: 6_000_000_000 });
const qwen36 = modelInfo('qwen3.6:latest', { tools: true, thinking: true, vision: true }, { sizeBytes: 24_000_000_000 });
const llava = modelInfo('llava-phi3:latest', { vision: true }, { sizeBytes: 2_900_000_000 });
const qwen25vl = modelInfo('qwen2.5vl:3b', { vision: true }, { sizeBytes: 3_200_000_000 });
const cloudVision = modelInfo('bigvision:cloud', { vision: true }, { sizeBytes: 1 });
const gptOss = modelInfo('gpt-oss:latest', { tools: true, thinking: true });
const llama = modelInfo('llama3.1:latest', { tools: true });

type Reply = string | Error | { content: string; thinking?: string };

function fakeClient(o: { models?: ModelInfo[] | Error; replies?: Reply[] } = {}) {
  const requests: OllamaChatRequest[] = [];
  const replies = [...(o.replies ?? [])];
  let listCalls = 0;
  const client: OllamaClient = {
    baseUrl: 'http://fake',
    version: async () => '0.0.0',
    listModels: async () => {
      listCalls++;
      if (o.models instanceof Error) throw o.models;
      return o.models ?? [];
    },
    getModel: async () => null,
    async *chatStream(): AsyncGenerator<OllamaChatChunk, void, unknown> {
      throw new Error('chatStream is not used by the router');
    },
    chat: async (req, signal) => {
      requests.push(structuredClone(req));
      if (signal?.aborted) throw new OllamaError('Request aborted', null, 'aborted');
      const r = replies.shift();
      if (r === undefined) throw new Error('unexpected vision call');
      if (r instanceof Error) throw r;
      const v = typeof r === 'string' ? { content: r } : r;
      return { content: v.content, thinking: v.thinking ?? '', toolCalls: [], doneReason: 'stop', promptEvalCount: 1, evalCount: 1, evalDurationNs: 1 };
    },
  };
  return { client, requests, listCalls: () => listCalls };
}

function visionCtx(client: OllamaClient, patch: Partial<GlobalSettings> = {}, signal?: AbortSignal) {
  const statuses: [RunStatus, string | null | undefined][] = [];
  const ctx: VisionContext = { ollama: client, settings: settings(patch), signal, setStatus: (s, d) => statuses.push([s, d]) };
  return { ctx, statuses };
}

function session(messages: ChatMessage[], mode: Session['mode'] = 'code'): Session {
  return {
    id: 's',
    mode,
    title: 't',
    createdAt: 0,
    updatedAt: 0,
    workspace: dataDir,
    settings: { model: 'llama3.1:latest', effort: 'medium', contextWindow: 8192, temperature: null, permissionMode: 'default' },
    messages,
    todos: [],
    allowRules: [],
    lastUsage: null,
  };
}

const callMsg = (id: string, args: Record<string, unknown> = {}, content = ''): AssistantMessage => ({
  id: `a_${id}`,
  createdAt: 1,
  role: 'assistant',
  content,
  thinking: '',
  toolCalls: [{ id, name: 'take_screenshot', arguments: args }],
  model: 'm',
  complete: true,
  thinkingMs: null,
  durationMs: 1,
  usage: null,
  error: null,
  aborted: false,
});

const toolMsg = (callId: string, images: ImageRef[], content = 'Screenshot of http://localhost:5173/ (4×3).'): ToolResultMessage => ({
  id: `t_${callId}`,
  createdAt: 2,
  role: 'tool',
  toolCallId: callId,
  toolName: 'take_screenshot',
  content,
  status: 'ok',
  display: { kind: 'image', images, caption: null },
  durationMs: 1,
  images,
});

const savePng = (source: ImageRef['source'] = 'browser', origin: string | null = 'http://localhost:5173/') =>
  saveImage({ data: makePng(4, 3), mimeType: 'image/png', source, origin });

describe('pickVisionModel', () => {
  it('uses the configured vision model when it is installed and has vision', () => {
    expect(pickVisionModel([qwenVl, llava], settings({ visionModel: 'llava-phi3' }))?.name).toBe('llava-phi3:latest');
    expect(pickVisionModel([qwenVl, llava], settings({ visionModel: 'llava-phi3:latest' }))?.name).toBe('llava-phi3:latest');
  });

  it('falls back to qwen3-vl:latest when the configured model is missing or has no vision', () => {
    expect(pickVisionModel([llava, qwenVl], settings({ visionModel: 'missing:latest' }))?.name).toBe('qwen3-vl:latest');
    expect(pickVisionModel([llava, qwenVl, llama], settings({ visionModel: 'llama3.1:latest' }))?.name).toBe('qwen3-vl:latest');
    expect(pickVisionModel([qwen36, llava, qwenVl], settings())?.name).toBe('qwen3-vl:latest');
  });

  it('otherwise prefers local, dedicated and smaller vision models', () => {
    expect(pickVisionModel([cloudVision, qwen36, qwen25vl, llava], settings())?.name).toBe('llava-phi3:latest');
    expect(pickVisionModel([cloudVision, qwen36], settings())?.name).toBe('qwen3.6:latest');
    expect(pickVisionModel([cloudVision], settings())?.name).toBe('bigvision:cloud');
  });

  it('returns null without vision models', () => {
    expect(pickVisionModel([gptOss, llama], settings())).toBeNull();
    expect(pickVisionModel([], settings({ visionModel: 'qwen3-vl:latest' }))).toBeNull();
  });

  it('resolveVisionModel returns null when Ollama cannot list models', async () => {
    const { client } = fakeClient({ models: new OllamaError("Can't reach Ollama", null, 'unreachable') });
    expect(await resolveVisionModel(visionCtx(client).ctx)).toBeNull();
    const { client: c2 } = fakeClient({ models: [llama, qwenVl] });
    expect((await resolveVisionModel(visionCtx(c2).ctx))?.name).toBe('qwen3-vl:latest');
  });
});

describe('describeImageData / describeImages', () => {
  it('sends one non-streaming request with the image, thinking off and a small context', async () => {
    const { client, requests } = fakeClient({ replies: ['<think>let me look</think>A login form with an "Email" field.'] });
    const { ctx } = visionCtx(client);
    const text = await describeImageData(ctx, qwenVl, 'QUJD', { context: 'Screenshot of http://localhost:5173.', question: 'Is there a login form?' });
    expect(text).toBe('A login form with an "Email" field.');
    expect(requests).toHaveLength(1);
    const req = requests[0];
    expect(req).toMatchObject({ model: 'qwen3-vl:latest', stream: false, think: false, keep_alive: '5m', options: { num_ctx: VISION_NUM_CTX } });
    expect(req.messages).toHaveLength(1);
    expect(req.messages[0].role).toBe('user');
    expect(req.messages[0].images).toEqual(['QUJD']);
    expect(req.messages[0].content).toContain('Screenshot of http://localhost:5173.');
    expect(req.messages[0].content).toContain('Visible text');
    expect(req.messages[0].content).toContain('looks broken');
    expect(req.messages[0].content).toContain('Is there a login form?');
  });

  it('omits think for models without thinking and retries without think when it is refused', async () => {
    const { client, requests } = fakeClient({
      replies: ['plain description', new OllamaError('"qwen3-vl:latest" does not support thinking', 400, 'think_unsupported'), 'second try'],
    });
    const { ctx } = visionCtx(client, { keepAlive: '' });
    expect(await describeImageData(ctx, llava, 'QQ==', { context: 'c' })).toBe('plain description');
    expect('think' in requests[0]).toBe(false);
    expect('keep_alive' in requests[0]).toBe(false);
    expect(await describeImageData(ctx, qwenVl, 'QQ==', { context: 'c' })).toBe('second try');
    expect(requests[1].think).toBe(false);
    expect('think' in requests[2]).toBe(false);
  });

  it('uses the thinking text when the content is empty and fails on an empty reply', async () => {
    const { client } = fakeClient({ replies: [{ content: '', thinking: 'A blank white page.' }, { content: '  ' }] });
    const { ctx } = visionCtx(client);
    expect(await describeImageData(ctx, qwenVl, 'QQ==', { context: 'c' })).toBe('A blank white page.');
    await expect(describeImageData(ctx, qwenVl, 'QQ==', { context: 'c' })).rejects.toThrow(/empty description/);
  });

  it('describeImages loads stored images, reports the status and throws without a vision model', async () => {
    const ref = await savePng();
    const { client, requests } = fakeClient({ models: [llama, qwenVl], replies: ['red square'] });
    const { ctx, statuses } = visionCtx(client);
    const out = await describeImages(ctx, [ref], { context: 'ctx', question: null });
    expect(out).toEqual([{ imageId: ref.id, model: 'qwen3-vl:latest', text: 'red square' }]);
    expect(statuses).toEqual([['analyzing_image', 'with qwen3-vl:latest']]);
    expect(requests[0].messages[0].images).toEqual([makePng(4, 3).toString('base64')]);
    expect(await describeImages(ctx, [], { context: 'ctx' })).toEqual([]);

    const { client: none } = fakeClient({ models: [llama] });
    await expect(describeImages(visionCtx(none).ctx, [ref], { context: 'ctx' })).rejects.toBeInstanceOf(VisionUnavailableError);
  });

  it('buildVisionPrompt asks for a summary when there is no question', () => {
    expect(buildVisionPrompt({ context: 'Ctx.' })).toContain('4. Summary');
    expect(buildVisionPrompt({ context: 'Ctx.', question: 'x'.repeat(5000) }).length).toBeLessThan(3000);
  });
});

describe('imageContextFor', () => {
  it('describes browser screenshots with the URL, the tool note and the agent question', async () => {
    const ref = await savePng();
    const s = session([callMsg('c1', { target: 'browser', question: 'Is the list empty?' }, 'Let me check the page.'), toolMsg('c1', [ref])]);
    const { context, question } = imageContextFor(s, s.messages[1] as ToolResultMessage);
    expect(context).toContain('screenshot of the web page http://localhost:5173/');
    expect(context).toContain('Screenshot of http://localhost:5173/ (4×3).');
    expect(question).toBe('Is the list empty?');

    const s2 = session([callMsg('c2', {}, 'Checking the layout now.'), toolMsg('c2', [{ ...ref, source: 'screen', origin: null }])]);
    const c2 = imageContextFor(s2, s2.messages[1] as ToolResultMessage);
    expect(c2.context).toContain("screenshot of the computer's screen");
    expect(c2.question).toBe('Checking the layout now.');

    const file = imageContextFor(s2, toolMsg('zz', [{ ...ref, source: 'file', origin: 'C:\\proj\\mock.png' }]));
    expect(file.context).toContain('image file C:\\proj\\mock.png');
    expect(file.question).toBeNull();
  });

  it('uses the user text as the question for attachments', () => {
    const u: UserMessage = { id: 'u', createdAt: 1, role: 'user', content: 'What number is shown?' };
    expect(imageContextFor(session([u], 'chat'), u)).toEqual({
      context: 'This image was attached by the user to a chat message.',
      question: 'What number is shown?',
    });
    expect(imageContextFor(session([u]), u).context).toContain('coding agent');
  });
});

describe('prepareImageRouting', () => {
  it('attach: loads the recent images for vision models, records missing files and prunes the cache', async () => {
    const a = await savePng();
    const missing: ImageRef = { ...a, id: 'img_eeeeeeeeeeeeeeee', url: '/api/images/img_eeeeeeeeeeeeeeee.png' };
    const s = session([callMsg('c1'), toolMsg('c1', [a]), callMsg('c2'), toolMsg('c2', [missing])]);
    const { client, requests, listCalls } = fakeClient();
    const state = createImageRoutingState();
    state.data.set('img_stale000000000000', 'OLD');
    const prepared = await prepareImageRouting(visionCtx(client).ctx, { session: s, model: qwenVl, state });
    expect(prepared.described).toBeNull();
    expect(prepared.routing.mode).toBe('attach');
    expect(prepared.routing.data?.get(a.id)).toBe(makePng(4, 3).toString('base64'));
    expect(state.data.has('img_stale000000000000')).toBe(false);
    expect(state.failures.get(missing.id)).toMatch(/could not be loaded/);
    expect(requests).toHaveLength(0);
    expect(listCalls()).toBe(0);
  });

  it('none: routing turned off never calls Ollama', async () => {
    const a = await savePng();
    const s = session([callMsg('c1'), toolMsg('c1', [a])]);
    const { client, requests, listCalls } = fakeClient({ models: [qwenVl] });
    const prepared = await prepareImageRouting(visionCtx(client, { autoVisionRouting: false }).ctx, {
      session: s,
      model: llama,
      state: createImageRoutingState(),
    });
    expect(prepared.routing).toMatchObject({ mode: 'none', missingNote: IMAGE_ROUTING_OFF_NOTE });
    expect(requests).toHaveLength(0);
    expect(listCalls()).toBe(0);
  });

  it('none: no vision model installed', async () => {
    const a = await savePng();
    const s = session([callMsg('c1'), toolMsg('c1', [a])]);
    const { client, requests } = fakeClient({ models: [llama, gptOss] });
    const prepared = await prepareImageRouting(visionCtx(client).ctx, { session: s, model: llama, state: createImageRoutingState() });
    expect(prepared.routing).toMatchObject({ mode: 'none', missingNote: IMAGE_UNAVAILABLE_NOTE });
    expect(requests).toHaveLength(0);
    expect((s.messages[1] as ToolResultMessage).imageDescriptions).toBeUndefined();
  });

  it('describe: caches descriptions on the messages, reports status once and reuses the cache', async () => {
    const a = await savePng();
    const b = await savePng('user', null);
    const user: UserMessage = { id: 'u1', createdAt: 0, role: 'user', content: 'Make it look like this', imageRefs: [b] };
    const s = session([user, callMsg('c1', { question: 'Does it match?' }), toolMsg('c1', [a])]);
    const { client, requests } = fakeClient({ models: [llama, qwenVl], replies: ['mockup with a blue header', 'page with a red header'] });
    const { ctx, statuses } = visionCtx(client);
    const updated: string[] = [];
    const state = createImageRoutingState();
    const prepared = await prepareImageRouting(ctx, { session: s, model: llama, state, onMessageUpdated: (m) => updated.push(m.id) });
    expect(prepared.routing.mode).toBe('describe');
    expect(prepared.described).toEqual({ model: 'qwen3-vl:latest', count: 2 });
    expect(statuses).toEqual([['analyzing_image', 'with qwen3-vl:latest']]);
    expect(updated).toEqual(['u1', 't_c1']);
    expect(user.imageDescriptions).toEqual([{ imageId: b.id, model: 'qwen3-vl:latest', text: 'mockup with a blue header' }]);
    expect((s.messages[2] as ToolResultMessage).imageDescriptions).toEqual([{ imageId: a.id, model: 'qwen3-vl:latest', text: 'page with a red header' }]);
    expect(requests[0].messages[0].content).toContain('Make it look like this');
    expect(requests[1].messages[0].content).toContain('Does it match?');

    const again = await prepareImageRouting(ctx, { session: s, model: llama, state });
    expect(again).toMatchObject({ routing: { mode: 'describe' }, described: null });
    expect(requests).toHaveLength(2);
    expect(statuses).toHaveLength(1);
  });

  it('describe: a failed image is recorded and not retried; fatal Ollama errors skip the rest', async () => {
    const [a, b, c] = [await savePng(), await savePng(), await savePng()];
    const s = session([callMsg('c1'), toolMsg('c1', [a, b]), callMsg('c2'), toolMsg('c2', [c])]);
    const { client, requests } = fakeClient({ models: [qwenVl], replies: [new Error('bad image'), 'second ok', 'third ok'] });
    const state = createImageRoutingState();
    const prepared = await prepareImageRouting(visionCtx(client).ctx, { session: s, model: llama, state });
    expect(prepared.described).toEqual({ model: 'qwen3-vl:latest', count: 2 });
    expect(requests).toHaveLength(3);
    expect(state.failures.get(a.id)).toBe('qwen3-vl:latest could not describe it (bad image)');
    expect(prepared.routing.errors?.get(a.id)).toBeDefined();
    expect((s.messages[1] as ToolResultMessage).imageDescriptions?.map((d) => d.imageId)).toEqual([b.id]);
    expect((s.messages[3] as ToolResultMessage).imageDescriptions?.map((d) => d.text)).toEqual(['third ok']);
    // the failed image is not retried within the same run (same state); everything else is cached
    const again = await prepareImageRouting(visionCtx(client).ctx, { session: s, model: llama, state });
    expect(again.described).toBeNull();
    expect(requests).toHaveLength(3);

    const { client: fatalClient, requests: fatalRequests } = fakeClient({
      models: [qwenVl],
      replies: [new OllamaError("Can't reach Ollama", null, 'unreachable')],
    });
    const s2 = session([callMsg('d1'), toolMsg('d1', [a, b]), callMsg('d2'), toolMsg('d2', [c])]);
    const state2 = createImageRoutingState();
    await prepareImageRouting(visionCtx(fatalClient).ctx, { session: s2, model: llama, state: state2 });
    expect(fatalRequests).toHaveLength(1);
    expect([...state2.failures.keys()].sort()).toEqual([a.id, b.id, c.id].sort());
  });

  it('forceDescribe describes even for a model that claims vision; abort rejects', async () => {
    const a = await savePng();
    const s = session([callMsg('c1'), toolMsg('c1', [a])]);
    const { client } = fakeClient({ models: [qwenVl], replies: ['described'] });
    const prepared = await prepareImageRouting(visionCtx(client).ctx, { session: s, model: qwen36, forceDescribe: true, state: createImageRoutingState() });
    expect(prepared.described?.count).toBe(1);

    const controller = new AbortController();
    controller.abort();
    const s3 = session([callMsg('e1'), toolMsg('e1', [await savePng()])]);
    const { client: c3 } = fakeClient({ models: [qwenVl], replies: ['never'] });
    await expect(
      prepareImageRouting(visionCtx(c3, {}, controller.signal).ctx, { session: s3, model: llama, state: createImageRoutingState() }),
    ).rejects.toMatchObject({ name: 'AbortError' });
  });
});
