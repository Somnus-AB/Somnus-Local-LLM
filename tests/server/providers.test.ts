import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import type { AddressInfo } from 'node:net';
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import { parseProviderModel, providerModelName } from '../../src/shared/providers';
import { adjustRequest, toAnthropic, toOpenAi } from '../../src/server/providers/adapters';
import { readSse } from '../../src/server/providers/sse';
import { cloudModels, createRoutedClient } from '../../src/server/providers/router';
import { ProviderStore } from '../../src/server/providers/store';
import type { OllamaClient, OllamaMessage } from '../../src/server/ollama/types';

/** A fake Anthropic + OpenAI service on a random loopback port. */
let server: http.Server;
let base: string;
const seen: { url: string; headers: http.IncomingHttpHeaders; body: any }[] = [];

function sse(res: http.ServerResponse, events: unknown[], named = false) {
  res.writeHead(200, { 'Content-Type': 'text/event-stream' });
  for (const e of events) {
    const data = typeof e === 'string' ? e : JSON.stringify(e);
    const type = named && typeof e === 'object' && e ? (e as { type?: string }).type : undefined;
    res.write(`${type ? `event: ${type}\n` : ''}data: ${data}\n\n`);
  }
  res.end();
}

beforeAll(async () => {
  server = http.createServer((req, res) => {
    let raw = '';
    req.on('data', (d) => (raw += d));
    req.on('end', () => {
      const body = raw ? JSON.parse(raw) : null;
      seen.push({ url: req.url ?? '', headers: req.headers, body });
      if (req.headers['x-api-key'] === 'bad' || req.headers.authorization === 'Bearer bad') {
        res.writeHead(401, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: { type: 'authentication_error', message: 'invalid x-api-key' } }));
        return;
      }
      if (req.url === '/redir/v1/messages') {
        res.writeHead(307, { Location: `${base}/v1/messages` });
        res.end();
        return;
      }
      if (req.url === '/cut/v1/messages') {
        res.writeHead(200, { 'Content-Type': 'text/event-stream' });
        res.write('event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":3}}}\n\n');
        res.end('event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Half an ans"}}\n\n');
        return;
      }
      if (req.url === '/limit/v1/messages' && body.max_tokens > 8192) {
        res.writeHead(400, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ type: 'error', error: { type: 'invalid_request_error', message: `max_tokens: ${body.max_tokens} > 8192, which is the maximum allowed number of output tokens for claude-3-5-haiku-20241022` } }));
        return;
      }
      if (req.url === '/limit/v1/messages') req.url = '/v1/messages';
      if (req.url?.startsWith('/v1/models')) {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ data: [{ id: 'claude-test-1' }, { id: 'claude-test-2' }] }));
        return;
      }
      if (req.url === '/v1/messages') {
        const wantsTool = body.messages.at(-1).content.some((b: any) => b.type === 'text' && /weather/.test(b.text));
        const events: unknown[] = [{ type: 'message_start', message: { usage: { input_tokens: 12 } } }];
        events.push({ type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } });
        events.push({ type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'Hel' } });
        events.push({ type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'lo' } });
        events.push({ type: 'content_block_stop', index: 0 });
        if (wantsTool) {
          events.push({ type: 'content_block_start', index: 1, content_block: { type: 'tool_use', id: 'toolu_1', name: 'get_weather', input: {} } });
          events.push({ type: 'content_block_delta', index: 1, delta: { type: 'input_json_delta', partial_json: '{"city":' } });
          events.push({ type: 'content_block_delta', index: 1, delta: { type: 'input_json_delta', partial_json: '"Oslo"}' } });
          events.push({ type: 'content_block_stop', index: 1 });
        }
        events.push({ type: 'message_delta', delta: { stop_reason: wantsTool ? 'tool_use' : 'end_turn' }, usage: { output_tokens: 7 } });
        events.push({ type: 'message_stop' });
        sse(res, events, true);
        return;
      }
      if (req.url?.startsWith('/openai/chat/completions')) {
        sse(res, [
          { choices: [{ index: 0, delta: { role: 'assistant', content: 'Hi ' } }] },
          { choices: [{ index: 0, delta: { content: 'there' } }] },
          { choices: [{ index: 0, delta: { tool_calls: [{ index: 0, id: 'call_a', function: { name: 'read_file', arguments: '{"pa' } }] } }] },
          { choices: [{ index: 0, delta: { tool_calls: [{ index: 0, function: { arguments: 'th":"x.txt"}' } }] } }] },
          { choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }] },
          { choices: [], usage: { prompt_tokens: 30, completion_tokens: 9 } },
          '[DONE]',
        ]);
        return;
      }
      res.writeHead(404);
      res.end('{"error":{"message":"no such route"}}');
    });
  });
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', r));
  base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});

afterAll(async () => {
  await new Promise((r) => server.close(r));
});

let tmp: string;
beforeEach(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-providers-'));
  seen.length = 0;
});
afterEach(() => {
  fs.rmSync(tmp, { recursive: true, force: true });
});

const fakeLocal: OllamaClient = {
  baseUrl: 'http://127.0.0.1:1',
  version: async () => '0.0.0',
  listModels: async () => [],
  getModel: async () => null,
  async *chatStream() {
    yield { model: 'local', message: { role: 'assistant', content: 'local answer' }, done: false };
    yield { model: 'local', done: true };
  },
  chat: async () => ({ content: 'local answer', thinking: '', toolCalls: [], doneReason: 'stop', promptEvalCount: 0, evalCount: 0, evalDurationNs: 0 }),
};

describe('model names', () => {
  it('round-trips provider model names and leaves Ollama names alone', () => {
    expect(providerModelName('anthropic', 'claude-x')).toBe('@anthropic/claude-x');
    expect(parseProviderModel('@foundry/gpt-5-deploy')).toEqual({ providerId: 'foundry', model: 'gpt-5-deploy' });
    expect(parseProviderModel('gpt-oss:latest')).toBeNull();
    expect(parseProviderModel('library/qwen3:8b')).toBeNull();
  });
});

describe('ProviderStore', () => {
  it('saves keys without ever returning them, and validates input', async () => {
    const store = new ProviderStore(tmp);
    const v = await store.save({ id: 'anthropic', kind: 'anthropic', name: 'Anthropic', baseUrl: 'https://api.anthropic.com', apiKey: 'sk-test-1234abcd', models: ['a', 'a', 'b'] });
    expect(v).toMatchObject({ hasKey: true, keyHint: 'abcd', models: ['a', 'b'] });
    expect(JSON.stringify(store.list())).not.toContain('sk-test');
    expect(await store.key('anthropic')).toBe('sk-test-1234abcd');
    // keeps the key when none is sent, removes it with ''
    await store.save({ name: 'Renamed' }, 'anthropic');
    expect(await store.key('anthropic')).toBe('sk-test-1234abcd');
    await store.save({ apiKey: '' }, 'anthropic');
    expect(store.list()[0].hasKey).toBe(false);
    // reloads from disk
    expect(new ProviderStore(tmp).list()[0].name).toBe('Renamed');

    await expect(store.save({ id: 'Bad Id', kind: 'openai', baseUrl: 'https://x' })).rejects.toThrow(/short name/);
    await expect(store.save({ id: 'plain', kind: 'openai', baseUrl: 'http://example.com/v1' })).rejects.toThrow(/https/);
    await expect(store.save({ id: 'azure', kind: 'openai', baseUrl: 'https://YOUR-RESOURCE.openai.azure.com/openai/v1' })).rejects.toThrow(/YOUR-RESOURCE/);
    await expect(store.save({ id: 'anthropic', kind: 'anthropic', baseUrl: 'https://x' })).rejects.toThrow(/already exists/);
  });
});

describe('message conversion', () => {
  const history: OllamaMessage[] = [
    { role: 'system', content: 'You are helpful.' },
    { role: 'system', content: 'Summary of earlier work.' },
    { role: 'user', content: 'Read x.txt', images: ['iVBORw0KGgo='] },
    { role: 'assistant', content: '', tool_calls: [{ id: 'c1', function: { name: 'read_file', arguments: { path: 'x.txt' } } }, { function: { name: 'list_dir', arguments: '{"path":"."}' } }] },
    { role: 'tool', tool_name: 'read_file', tool_call_id: 'c1', content: 'hello' },
    { role: 'tool', tool_name: 'list_dir', content: 'x.txt' },
    { role: 'assistant', content: 'Done.' },
  ];

  it('builds Anthropic messages: system apart, tool results as user blocks, roles alternating', () => {
    const out = toAnthropic(history);
    expect(out.system).toBe('You are helpful.\n\nSummary of earlier work.');
    expect(out.messages.map((m) => m.role)).toEqual(['user', 'assistant', 'user', 'assistant']);
    expect(out.messages[0].content[0]).toMatchObject({ type: 'image', source: { media_type: 'image/png' } });
    const uses = out.messages[1].content.filter((b) => b.type === 'tool_use');
    expect(uses.map((b) => b.input)).toEqual([{ path: 'x.txt' }, { path: '.' }]);
    const results = out.messages[2].content;
    expect(results.map((b) => b.tool_use_id)).toEqual(['c1', uses[1].id]);
  });

  it('builds OpenAI messages with string arguments and tool_call_ids', () => {
    const out = toOpenAi(history) as any[];
    expect(out[2].content[1].image_url.url.startsWith('data:image/png;base64,')).toBe(true);
    expect(out[3].tool_calls[0]).toEqual({ id: 'c1', type: 'function', function: { name: 'read_file', arguments: '{"path":"x.txt"}' } });
    expect(out[5]).toMatchObject({ role: 'tool', tool_call_id: out[3].tool_calls[1].id });
  });
});

describe('routed client', () => {
  it('streams text and a tool call from the Anthropic API', async () => {
    const store = new ProviderStore(tmp);
    await store.save({ id: 'anth', kind: 'anthropic', name: 'Anthropic', baseUrl: base, apiKey: 'good-key', models: ['claude-test-1'] });
    const client = createRoutedClient(fakeLocal, store);
    const r = await client.chat({
      model: '@anth/claude-test-1',
      messages: [{ role: 'system', content: 'sys' }, { role: 'user', content: 'what is the weather' }],
      tools: [{ type: 'function', function: { name: 'get_weather', description: 'w', parameters: { type: 'object', properties: {} } } }],
      options: { temperature: 1.7 },
    });
    expect(r.content).toBe('Hello');
    expect(r.toolCalls).toEqual([{ id: 'toolu_1', function: { name: 'get_weather', arguments: { city: 'Oslo' } } }]);
    expect(r.promptEvalCount).toBe(12);
    expect(r.evalCount).toBe(7);
    const req = seen.find((s) => s.url === '/v1/messages')!;
    expect(req.headers['x-api-key']).toBe('good-key');
    expect(req.headers['anthropic-version']).toBe('2023-06-01');
    expect(req.body).toMatchObject({ model: 'claude-test-1', system: 'sys', stream: true, temperature: 1 });
    expect(req.body.tools[0]).toMatchObject({ name: 'get_weather', input_schema: { type: 'object' } });
  });

  it('streams from an OpenAI-compatible API with an api-key header and api-version', async () => {
    const store = new ProviderStore(tmp);
    await store.save({ id: 'foundry', kind: 'openai', name: 'Foundry', baseUrl: `${base}/openai`, auth: 'api-key', apiVersion: '2024-10-21', apiKey: 'azure-key', models: ['my-deploy'] });
    const client = createRoutedClient(fakeLocal, store);
    const r = await client.chat({ model: '@foundry/my-deploy', messages: [{ role: 'user', content: 'hi' }] });
    expect(r.content).toBe('Hi there');
    expect(r.toolCalls).toEqual([{ id: 'call_a', function: { name: 'read_file', arguments: { path: 'x.txt' } } }]);
    expect(r.promptEvalCount).toBe(30);
    const req = seen.find((s) => s.url.startsWith('/openai/chat/completions'))!;
    expect(req.url).toBe('/openai/chat/completions?api-version=2024-10-21');
    expect(req.headers['api-key']).toBe('azure-key');
    expect(req.headers.authorization).toBeUndefined();
  });

  it('sends Ollama names to the local client and explains a refused key', async () => {
    const store = new ProviderStore(tmp);
    await store.save({ id: 'anth', kind: 'anthropic', name: 'Anthropic', baseUrl: base, apiKey: 'bad', models: ['claude-test-1'] });
    const client = createRoutedClient(fakeLocal, store);
    expect((await client.chat({ model: 'gpt-oss:latest', messages: [] })).content).toBe('local answer');
    await expect(client.chat({ model: '@anth/claude-test-1', messages: [{ role: 'user', content: 'x' }] })).rejects.toThrow(/refused the API key/);
    await expect(client.chat({ model: '@nope/x', messages: [] })).rejects.toThrow(/not set up/);
    expect((await client.getModel('@anth/claude-test-1'))?.isCloud).toBe(true);
    expect(await client.listModels()).toEqual([]);
  });

  it('lists models only for enabled providers with a key', async () => {
    const store = new ProviderStore(tmp);
    await store.save({ id: 'a', kind: 'anthropic', name: 'A', baseUrl: 'https://api.anthropic.com', apiKey: 'k', models: ['m1'] });
    await store.save({ id: 'b', kind: 'openai', name: 'B', baseUrl: 'https://api.openai.com/v1', models: ['m2'] });
    await store.save({ id: 'c', kind: 'openai', name: 'C', baseUrl: 'https://api.openai.com/v1', apiKey: 'k', models: ['m3'], enabled: false });
    expect(cloudModels(store).map((m) => m.name)).toEqual(['@a/m1']);
  });
});

describe('safety and robustness', () => {
  it('never follows a redirect, so the key cannot travel to another address', async () => {
    const store = new ProviderStore(tmp);
    await store.save({ id: 'anth', kind: 'anthropic', name: 'Anthropic', baseUrl: `${base}/redir`, apiKey: 'secret-key', models: ['m'] });
    const client = createRoutedClient(fakeLocal, store);
    await expect(client.chat({ model: '@anth/m', messages: [{ role: 'user', content: 'hi' }] })).rejects.toThrow(/redirect/);
    expect(seen.filter((r) => r.url === '/v1/messages')).toEqual([]);
  });

  it('reports a dropped connection instead of a finished answer', async () => {
    const store = new ProviderStore(tmp);
    await store.save({ id: 'anth', kind: 'anthropic', name: 'Anthropic', baseUrl: `${base}/cut`, apiKey: 'k', models: ['m'] });
    const client = createRoutedClient(fakeLocal, store);
    await expect(client.chat({ model: '@anth/m', messages: [{ role: 'user', content: 'hi' }] })).rejects.toThrow(/ended before the answer/);
  });

  it('lowers the output limit to what the model allows and tries again', async () => {
    const store = new ProviderStore(tmp);
    await store.save({ id: 'anth', kind: 'anthropic', name: 'Anthropic', baseUrl: `${base}/limit`, apiKey: 'k', models: ['m'] });
    const client = createRoutedClient(fakeLocal, store);
    const r = await client.chat({ model: '@anth/m', messages: [{ role: 'user', content: 'hi' }], options: { num_predict: 100_000 } });
    expect(r.content).toBe('Hello');
    expect(seen.filter((x) => x.url.endsWith('/v1/messages')).map((x) => x.body.max_tokens)).toEqual([100_000, 8192]);
  });

  it('adjusts OpenAI requests for models that refuse max_tokens or temperature', () => {
    const body: Record<string, unknown> = { max_tokens: 50_000, temperature: 0.2 };
    expect(adjustRequest(body, "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead.")).toBe(true);
    expect(body).toEqual({ max_completion_tokens: 50_000, temperature: 0.2 });
    expect(adjustRequest(body, 'max_completion_tokens is too large: 50000. This model supports at most 16384 completion tokens.')).toBe(true);
    expect(body.max_completion_tokens).toBe(16384);
    expect(adjustRequest(body, "Unsupported value: 'temperature' does not support 0.2 with this model.")).toBe(true);
    expect('temperature' in body).toBe(false);
    expect(adjustRequest(body, 'Something else entirely')).toBe(false);
  });

  it('reads events whose line end is split across two chunks', async () => {
    const enc = new TextEncoder();
    const parts = ['data: {"a":1}\r\n\r', '\ndata: {"a":2}\r', '\n\r\n'];
    const body = new ReadableStream<Uint8Array>({
      start(c) {
        for (const p of parts) c.enqueue(enc.encode(p));
        c.close();
      },
    });
    const out: string[] = [];
    for await (const ev of readSse(body)) out.push(ev.data);
    expect(out).toEqual(['{"a":1}', '{"a":2}']);
  });

  it('drops the saved key when the address moves to another host, and checks types', async () => {
    const store = new ProviderStore(tmp);
    await store.save({ id: 'oa', kind: 'openai', name: 'OA', baseUrl: 'https://api.openai.com/v1', apiKey: 'sk-abc1234' });
    expect((await store.save({ baseUrl: 'https://api.openai.com/v2' }, 'oa')).hasKey).toBe(true);
    expect((await store.save({ baseUrl: 'https://other.example.com/v1' }, 'oa')).hasKey).toBe(false);
    expect((await store.save({ baseUrl: 'https://other.example.com/v1', apiKey: 'sk-new9999' }, 'oa')).keyHint).toBe('9999');
    await expect(store.save({ id: 'x', kind: 'openai', baseUrl: 'http://127.evil.example/v1' })).rejects.toThrow(/https/);
    expect((await store.save({ id: 'lm', kind: 'openai', name: 'LM Studio', baseUrl: 'http://127.0.0.1:1234/v1' })).baseUrl).toBe('http://127.0.0.1:1234/v1');
    await expect(store.save({ enabled: 'false' as unknown as boolean }, 'lm')).rejects.toThrow(/true or false/);
    await expect(store.save({ models: 'gpt' as unknown as string[] }, 'lm')).rejects.toThrow(/list/);
  });
});
