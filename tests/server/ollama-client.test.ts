import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { afterEach, describe, expect, it } from 'vitest';
import {
  classifyOllamaError,
  createOllamaClient,
  isAbortError,
  normalizeBaseUrl,
} from '../../src/server/ollama/client';
import { OllamaError, type OllamaChatChunk } from '../../src/server/ollama/types';

type Handler = (req: http.IncomingMessage, res: http.ServerResponse, body: string) => void;

interface TestServer {
  url: string;
  hits: { method: string; path: string; body: string }[];
  closed: Promise<void>[];
  close(): Promise<void>;
}

const servers: TestServer[] = [];

async function startServer(routes: Record<string, Handler>): Promise<TestServer> {
  const hits: TestServer['hits'] = [];
  const closed: Promise<void>[] = [];
  const sockets = new Set<import('node:net').Socket>();
  const server = http.createServer((req, res) => {
    let body = '';
    req.setEncoding('utf8');
    req.on('data', (c) => (body += c));
    req.on('end', () => {
      const path = (req.url ?? '').split('?')[0];
      hits.push({ method: req.method ?? '', path, body });
      closed.push(new Promise((resolve) => res.on('close', () => resolve())));
      const handler = routes[`${req.method} ${path}`];
      if (!handler) {
        res.writeHead(404, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ error: 'no route' }));
        return;
      }
      handler(req, res, body);
    });
  });
  server.on('connection', (s) => {
    sockets.add(s);
    s.on('close', () => sockets.delete(s));
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const port = (server.address() as AddressInfo).port;
  const ts: TestServer = {
    url: `http://127.0.0.1:${port}`,
    hits,
    closed,
    close: () =>
      new Promise<void>((resolve) => {
        for (const s of sockets) s.destroy();
        server.close(() => resolve());
      }),
  };
  servers.push(ts);
  return ts;
}

afterEach(async () => {
  while (servers.length) await servers.pop()!.close();
});

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

function ndjson(res: http.ServerResponse): void {
  res.writeHead(200, { 'content-type': 'application/x-ndjson' });
}

const chunk = (obj: Partial<OllamaChatChunk>) => JSON.stringify({ model: 'm', done: false, ...obj }) + '\n';

async function collect(gen: AsyncGenerator<OllamaChatChunk>): Promise<OllamaChatChunk[]> {
  const out: OllamaChatChunk[] = [];
  for await (const c of gen) out.push(c);
  return out;
}

describe('chatStream', () => {
  it('parses NDJSON with lines and multi-byte characters split across network chunks', async () => {
    const lines = [
      chunk({ message: { role: 'assistant', content: '', thinking: 'Hmm ' } }),
      chunk({ message: { role: 'assistant', content: 'Grüße 👋' } }),
      chunk({
        message: {
          role: 'assistant',
          content: '',
          tool_calls: [{ id: 'call_1', function: { index: 0, name: 'read_file', arguments: { path: 'a.ts' } } }],
        },
      }),
      JSON.stringify({ model: 'm', done: true, done_reason: 'stop', prompt_eval_count: 12, eval_count: 5, eval_duration: 500_000_000 }),
    ];
    const payload = Buffer.from(lines.join(''), 'utf8');
    const srv = await startServer({
      'POST /api/chat': async (_req, res) => {
        ndjson(res);
        // write in awkward 7-byte pieces so JSON lines and UTF-8 sequences are split
        for (let i = 0; i < payload.length; i += 7) {
          res.write(payload.subarray(i, i + 7));
          if (i % 70 === 0) await sleep(1);
        }
        res.end();
      },
    });
    const client = createOllamaClient(srv.url);
    const chunks = await collect(client.chatStream({ model: 'm', messages: [{ role: 'user', content: 'hi' }] }));
    expect(chunks).toHaveLength(4);
    expect(chunks[1].message?.content).toBe('Grüße 👋');
    expect(chunks[3].done).toBe(true);
    expect(JSON.parse(srv.hits[0].body)).toMatchObject({ model: 'm', stream: true });

    const result = await client.chat({ model: 'm', messages: [] });
    expect(result).toEqual({
      content: 'Grüße 👋',
      thinking: 'Hmm ',
      toolCalls: [{ id: 'call_1', function: { index: 0, name: 'read_file', arguments: { path: 'a.ts' } } }],
      doneReason: 'stop',
      promptEvalCount: 12,
      evalCount: 5,
      evalDurationNs: 500_000_000,
    });
  });

  it('throws a classified OllamaError for a mid-stream error chunk', async () => {
    const srv = await startServer({
      'POST /api/chat': (_req, res) => {
        ndjson(res);
        res.write(chunk({ message: { role: 'assistant', content: 'partial' } }));
        res.end(JSON.stringify({ error: 'model requires more system memory (12 GiB) than is available (4 GiB)' }) + '\n');
      },
    });
    const client = createOllamaClient(srv.url);
    const seen: string[] = [];
    let error: unknown;
    try {
      for await (const c of client.chatStream({ model: 'm', messages: [] })) seen.push(c.message?.content ?? '');
    } catch (e) {
      error = e;
    }
    expect(seen).toEqual(['partial']);
    expect(error).toBeInstanceOf(OllamaError);
    expect((error as OllamaError).code).toBe('out_of_memory');
  });

  it('classifies HTTP 404 as model_not_found', async () => {
    const srv = await startServer({
      'POST /api/chat': (_req, res) => {
        res.writeHead(404, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ error: "model 'nope:latest' not found" }));
      },
    });
    const err = await createOllamaClient(srv.url)
      .chat({ model: 'nope:latest', messages: [] })
      .catch((e) => e);
    expect(err).toBeInstanceOf(OllamaError);
    expect(err.status).toBe(404);
    expect(err.code).toBe('model_not_found');
    expect(err.message).toBe("model 'nope:latest' not found");
  });

  it('classifies HTTP 400 think / tools errors', async () => {
    let reply = '"llama3.1:latest" does not support thinking';
    const srv = await startServer({
      'POST /api/chat': (_req, res) => {
        res.writeHead(400, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ error: reply }));
      },
    });
    const client = createOllamaClient(srv.url);
    expect((await client.chat({ model: 'x', messages: [] }).catch((e) => e)).code).toBe('think_unsupported');
    reply = 'registry.ollama.ai/library/gemma3:4b does not support tools';
    expect((await client.chat({ model: 'x', messages: [] }).catch((e) => e)).code).toBe('tools_unsupported');
  });

  it('reports an unreachable server with a friendly message', async () => {
    const srv = await startServer({});
    const url = srv.url;
    await srv.close();
    servers.pop();
    const err = await createOllamaClient(url)
      .chat({ model: 'm', messages: [] })
      .catch((e) => e);
    expect(err).toBeInstanceOf(OllamaError);
    expect(err.code).toBe('unreachable');
    expect(err.message).toBe(`Can't reach Ollama at ${url}. Is it running?`);
    const listErr = await createOllamaClient(url).listModels().catch((e) => e);
    expect(listErr.code).toBe('unreachable');
  });

  it('aborts mid-stream promptly and closes the connection', async () => {
    const srv = await startServer({
      'POST /api/chat': (_req, res) => {
        ndjson(res);
        res.write(chunk({ message: { role: 'assistant', content: 'first' } }));
        // never ends
      },
    });
    const client = createOllamaClient(srv.url);
    const controller = new AbortController();
    const seen: string[] = [];
    const started = Date.now();
    let error: unknown;
    try {
      for await (const c of client.chatStream({ model: 'm', messages: [] }, controller.signal)) {
        seen.push(c.message?.content ?? '');
        setTimeout(() => controller.abort(), 20);
      }
    } catch (e) {
      error = e;
    }
    expect(seen).toEqual(['first']);
    expect(isAbortError(error)).toBe(true);
    expect((error as OllamaError).code).toBe('aborted');
    expect(Date.now() - started).toBeLessThan(3000);
    await Promise.race([srv.closed[0], sleep(2000).then(() => Promise.reject(new Error('server connection not closed')))]);
  });

  it('abandons a stream that goes silent as unreachable (idle timeout) and closes the connection', async () => {
    const srv = await startServer({
      'POST /api/chat': (_req, res) => {
        ndjson(res);
        res.write(chunk({ message: { role: 'assistant', content: 'hi' } }));
        // … and then nothing, ever (a wedged model runner / half-open socket)
      },
    });
    const client = createOllamaClient(srv.url, { streamIdleTimeoutMs: 200 });
    const gen = client.chatStream({ model: 'm', messages: [{ role: 'user', content: 'hi' }] });
    const first = await gen.next();
    expect(first.value?.message?.content).toBe('hi');
    const started = Date.now();
    await expect(gen.next()).rejects.toMatchObject({
      code: 'unreachable',
      message: expect.stringMatching(/did not respond within 200 ms .*no data while streaming/),
    });
    expect(Date.now() - started).toBeLessThan(5000);
    await srv.closed[0]; // the request was torn down, not left hanging
    // the whole-response helper surfaces the same failure
    await expect(client.chat({ model: 'm', messages: [] })).rejects.toMatchObject({ code: 'unreachable' });
  });

  it('rejects immediately when the signal is already aborted', async () => {
    const controller = new AbortController();
    controller.abort();
    const err = await createOllamaClient('http://127.0.0.1:9')
      .chat({ model: 'm', messages: [] }, controller.signal)
      .catch((e) => e);
    expect(err.code).toBe('aborted');
  });

  it('closes the request when the consumer stops early', async () => {
    const srv = await startServer({
      'POST /api/chat': (_req, res) => {
        ndjson(res);
        res.write(chunk({ message: { role: 'assistant', content: 'a' } }));
      },
    });
    const client = createOllamaClient(srv.url);
    for await (const c of client.chatStream({ model: 'm', messages: [] })) {
      expect(c.message?.content).toBe('a');
      break;
    }
    await Promise.race([srv.closed[0], sleep(2000).then(() => Promise.reject(new Error('server connection not closed')))]);
  });

  it('throws when the stream ends without a done chunk', async () => {
    const srv = await startServer({
      'POST /api/chat': (_req, res) => {
        ndjson(res);
        res.end(chunk({ message: { role: 'assistant', content: 'cut' } }));
      },
    });
    const err = await createOllamaClient(srv.url)
      .chat({ model: 'm', messages: [] })
      .catch((e) => e);
    expect(err).toBeInstanceOf(OllamaError);
    expect(err.code).toBe('other');
  });

  it('parses a final line without a trailing newline', async () => {
    const srv = await startServer({
      'POST /api/chat': (_req, res) => {
        ndjson(res);
        res.write(chunk({ message: { role: 'assistant', content: 'ok' } }));
        res.end(JSON.stringify({ model: 'm', done: true, done_reason: 'stop' }));
      },
    });
    const result = await createOllamaClient(srv.url).chat({ model: 'm', messages: [] });
    expect(result.content).toBe('ok');
    expect(result.doneReason).toBe('stop');
  });
});

describe('models & version', () => {
  const tags = {
    models: [
      {
        name: 'qwen3-vl:latest',
        size: 10,
        modified_at: 't1',
        details: { family: 'qwen3vl', parameter_size: '8.8B', quantization_level: 'Q4_K_M', context_length: 262144 },
        capabilities: ['completion', 'tools', 'thinking', 'vision'],
      },
      {
        name: 'gemma4:latest',
        size: 20,
        modified_at: 't2',
        details: { family: 'gemma4', parameter_size: '8.0B', quantization_level: 'Q4_K_M' },
        capabilities: ['completion', 'tools', 'thinking'],
      },
      {
        name: 'aaa-old:latest',
        size: 30,
        modified_at: 't3',
        details: { family: 'llama', parameter_size: '1B', quantization_level: 'Q4_0', context_length: 4096 },
      },
    ],
  };

  function modelServer() {
    return startServer({
      'GET /api/tags': (_req, res) => {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify(tags));
      },
      'POST /api/show': (_req, res, body) => {
        const { model } = JSON.parse(body);
        res.writeHead(model === 'missing:latest' ? 404 : 200, { 'content-type': 'application/json' });
        if (model === 'missing:latest') return void res.end(JSON.stringify({ error: `model '${model}' not found` }));
        const arch = model.startsWith('gemma4') ? 'gemma4' : model.startsWith('aaa') ? 'llama' : 'custom';
        res.end(
          JSON.stringify({
            details: { family: arch, parameter_size: '3B', quantization_level: 'Q8_0' },
            capabilities: model.startsWith('aaa') ? ['completion', 'vision'] : ['completion', 'tools'],
            model_info: { 'general.architecture': arch, [`${arch}.context_length`]: 131072 },
            modified_at: 'tx',
          }),
        );
      },
      'GET /api/version': (_req, res) => {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ version: '0.34.0' }));
      },
    });
  }

  it('lists models sorted, filling gaps from /api/show, with a 30 s cache', async () => {
    const srv = await modelServer();
    const client = createOllamaClient(srv.url);
    const models = await client.listModels();
    expect(models.map((m) => m.name)).toEqual(['aaa-old:latest', 'gemma4:latest', 'qwen3-vl:latest']);
    const gemma = models.find((m) => m.name === 'gemma4:latest')!;
    expect(gemma.contextLength).toBe(131072);
    expect(gemma.capabilities).toEqual({ completion: true, tools: true, thinking: true, vision: false });
    const old = models.find((m) => m.name === 'aaa-old:latest')!;
    expect(old.capabilities.vision).toBe(true); // capabilities missing in tags → from show
    expect(old.contextLength).toBe(4096);

    const tagHits = () => srv.hits.filter((h) => h.path === '/api/tags').length;
    expect(tagHits()).toBe(1);
    await client.listModels();
    expect(tagHits()).toBe(1);
    await client.listModels(true);
    expect(tagHits()).toBe(2);
    // show results are cached per modified_at (every model once: tags never carry the attention geometry)
    expect(srv.hits.filter((h) => h.path === '/api/show').length).toBe(3);
  });

  it('getModel uses the list, then /api/show, and returns null for unknown models', async () => {
    const srv = await modelServer();
    const client = createOllamaClient(srv.url);
    expect((await client.getModel('qwen3-vl'))?.name).toBe('qwen3-vl:latest');
    const custom = await client.getModel('custom:7b');
    expect(custom?.name).toBe('custom:7b');
    expect(custom?.contextLength).toBe(131072);
    expect(await client.getModel('missing:latest')).toBeNull();
    expect(await client.getModel('')).toBeNull();
  });

  it('getModel returns null when Ollama is unreachable', async () => {
    const srv = await startServer({});
    const url = srv.url;
    await srv.close();
    servers.pop();
    expect(await createOllamaClient(url).getModel('qwen3-vl:latest')).toBeNull();
  });

  it('reads the version', async () => {
    const srv = await modelServer();
    expect(await createOllamaClient(srv.url + '/').version()).toBe('0.34.0');
  });
});

describe('helpers', () => {
  it('classifyOllamaError', () => {
    expect(classifyOllamaError(404, "model 'x' not found")).toBe('model_not_found');
    expect(classifyOllamaError(500, 'model "x" not found, try pulling it first')).toBe('model_not_found');
    expect(classifyOllamaError(400, '"x" does not support tools')).toBe('tools_unsupported');
    expect(classifyOllamaError(400, '"x" does not support thinking')).toBe('think_unsupported');
    expect(classifyOllamaError(400, 'invalid think value')).toBe('think_unsupported');
    expect(classifyOllamaError(500, 'CUDA error: out of memory')).toBe('out_of_memory');
    expect(classifyOllamaError(500, 'model requires more system memory than is available')).toBe('out_of_memory');
    expect(classifyOllamaError(500, 'something else')).toBe('other');
    // the model text quoted in a rejected tool call never decides the class
    expect(classifyOllamaError(null, "error parsing tool call: raw='{\"content\": \"out of memory, model not found\"}', err=invalid character")).toBe('other');
  });

  it('normalizeBaseUrl', () => {
    expect(normalizeBaseUrl('http://127.0.0.1:11434/')).toBe('http://127.0.0.1:11434');
    expect(normalizeBaseUrl('localhost:11434')).toBe('http://localhost:11434');
    expect(normalizeBaseUrl('0.0.0.0')).toBe('http://127.0.0.1:11434');
    expect(normalizeBaseUrl('')).toBe('http://127.0.0.1:11434');
    expect(normalizeBaseUrl('https://example.com/ollama/')).toBe('https://example.com/ollama');
  });

  it('isAbortError', () => {
    expect(isAbortError(new OllamaError('x', null, 'aborted'))).toBe(true);
    expect(isAbortError(new DOMException('Aborted', 'AbortError'))).toBe(true);
    expect(isAbortError(new OllamaError('x', null, 'other'))).toBe(false);
    expect(isAbortError(new Error('x'))).toBe(false);
  });
});
