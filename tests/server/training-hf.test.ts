import { describe, expect, it } from 'vitest';
import {
  HfError,
  createHfClient,
  descriptionSnippet,
  detectSchema,
  extractPromptAndReference,
  isValidRepoId,
  mapRow,
  parseModelInfo,
  parseParamsB,
  sizeHint,
  validateMapping,
} from '../../src/server/training/hf';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
}

describe('HF schema detection', () => {
  it('detects the common layouts', () => {
    expect(detectSchema(['messages'], { messages: [{ role: 'user', content: 'hi' }] })).toBe('messages');
    expect(detectSchema(['id', 'conversations'], { conversations: [{ from: 'human', value: 'hi' }] })).toBe('conversations');
    expect(detectSchema(['instruction', 'input', 'output'])).toBe('instruction');
    expect(detectSchema(['prompt', 'response'])).toBe('prompt_response');
    expect(detectSchema(['prompt', 'completion'])).toBe('prompt_response');
    expect(detectSchema(['question', 'answer'])).toBe('question_answer');
    expect(detectSchema(['prompt', 'chosen', 'rejected'])).toBe('preference');
    expect(detectSchema(['text', 'label'])).toBeNull();
  });
});

describe('mapRow', () => {
  it('maps Alpaca rows with the input as context', () => {
    expect(mapRow({ instruction: 'Translate to English', input: 'Hallo Welt', output: 'Hello world' }, 'instruction', 'chat')).toEqual({
      messages: [
        { role: 'user', content: 'Translate to English\n\nHallo Welt' },
        { role: 'assistant', content: 'Hello world' },
      ],
    });
  });

  it('maps ShareGPT conversations and drops trailing user turns', () => {
    const row = {
      conversations: [
        { from: 'system', value: 'Be nice' },
        { from: 'human', value: 'Hi' },
        { from: 'gpt', value: 'Hello!' },
        { from: 'human', value: 'Bye' },
      ],
    };
    expect(mapRow(row, 'conversations', 'chat')).toEqual({
      messages: [
        { role: 'system', content: 'Be nice' },
        { role: 'user', content: 'Hi' },
        { role: 'assistant', content: 'Hello!' },
      ],
    });
  });

  it('maps prompt/response with a system column and question/answer', () => {
    expect(mapRow({ system: 'You are terse.', prompt: 'Sum 1+1', response: '2' }, 'prompt_response', 'chat')).toEqual({
      messages: [
        { role: 'system', content: 'You are terse.' },
        { role: 'user', content: 'Sum 1+1' },
        { role: 'assistant', content: '2' },
      ],
    });
    expect(mapRow({ question: 'Capital of France?', answer: 'Paris' }, 'question_answer', 'chat')).toEqual({
      messages: [
        { role: 'user', content: 'Capital of France?' },
        { role: 'assistant', content: 'Paris' },
      ],
    });
  });

  it('maps chosen/rejected message lists to preference and chat examples', () => {
    const row = {
      chosen: [
        { role: 'user', content: 'Q?' },
        { role: 'assistant', content: 'Good' },
      ],
      rejected: [
        { role: 'user', content: 'Q?' },
        { role: 'assistant', content: 'Bad' },
      ],
    };
    expect(mapRow(row, 'preference', 'preference')).toEqual({ prompt: 'Q?', chosen: 'Good', rejected: 'Bad' });
    expect(mapRow(row, 'preference', 'chat')).toEqual({
      messages: [
        { role: 'user', content: 'Q?' },
        { role: 'assistant', content: 'Good' },
      ],
    });
  });

  it('splits Anthropic HH transcripts', () => {
    const row = { chosen: '\n\nHuman: What is 2+2?\n\nAssistant: 4', rejected: '\n\nHuman: What is 2+2?\n\nAssistant: 5' };
    expect(mapRow(row, 'preference', 'preference')).toEqual({ prompt: 'What is 2+2?', chosen: '4', rejected: '5' });
  });

  it('uses user mappings and rejects rows that do not fit', () => {
    expect(mapRow({ q: 'A?', a: 'B' }, { prompt: 'q', response: 'a' }, 'chat')).toEqual({
      messages: [
        { role: 'user', content: 'A?' },
        { role: 'assistant', content: 'B' },
      ],
    });
    expect(mapRow({ prompt: 'x', response: '' }, 'prompt_response', 'chat')).toBeNull();
    expect(mapRow({ prompt: 'x', response: 'y' }, 'prompt_response', 'preference')).toBeNull();
    expect(mapRow({ chosen: 'same', rejected: 'same', prompt: 'p' }, 'preference', 'preference')).toBeNull();
  });
});

describe('extractPromptAndReference', () => {
  it('returns the first user turn and its reply', () => {
    expect(
      extractPromptAndReference(
        {
          messages: [
            { role: 'system', content: 's' },
            { role: 'user', content: 'Explain joins' },
            { role: 'assistant', content: 'A join combines rows.' },
          ],
        },
        'messages',
      ),
    ).toEqual({ prompt: 'Explain joins', reference: 'A join combines rows.' });
    expect(extractPromptAndReference({ prompt: 'Only a prompt' }, 'prompt_response')).toEqual({ prompt: 'Only a prompt', reference: null });
    expect(extractPromptAndReference({ prompt: 'P', chosen: 'C', rejected: 'R' }, 'preference')).toEqual({ prompt: 'P', reference: 'C' });
  });
});

describe('validateMapping', () => {
  it('explains invalid mappings', () => {
    expect(() => validateMapping({ foo: 'x' }, 'chat', null)).toThrow(/Unknown mapping field/);
    expect(() => validateMapping({ prompt: 'q', response: 'nope' }, 'chat', ['q', 'a'])).toThrow(/does not exist/);
    expect(() => validateMapping({ prompt: 'q' }, 'chat', null)).toThrow(/needs "messages", or "prompt" \+ "response"/);
    expect(() => validateMapping({ prompt: 'p', chosen: 'c' }, 'preference', null)).toThrow(/"chosen" and "rejected"/);
    expect(() => validateMapping({ prompt: 'q', response: 'a' }, 'chat', ['q', 'a'])).not.toThrow();
  });
});

describe('model metadata', () => {
  it('parses parameter counts and size hints', () => {
    expect(parseParamsB('Qwen/Qwen2.5-0.5B-Instruct')).toBe(0.5);
    expect(parseParamsB('HuggingFaceTB/SmolLM2-360M-Instruct')).toBe(0.36);
    expect(parseParamsB('mistralai/Mixtral-8x7B-Instruct-v0.1')).toBe(56);
    expect(parseParamsB('Qwen/Qwen3-1.7B', 2_031_739_904)).toBe(2.03);
    expect(parseParamsB('org/model')).toBeNull();
    expect(sizeHint(0.36)).toBe('360M');
    expect(sizeHint(1.54)).toBe('1.5B');
    expect(sizeHint(null)).toBeNull();
    expect(isValidRepoId('Qwen/Qwen3-1.7B')).toBe(true);
    expect(isValidRepoId('../etc')).toBe(false);
    expect(descriptionSnippet('A  dataset.\n See the full description on the dataset page: https://x')).toBe('A dataset.');
  });

  it('maps the Hub model JSON', () => {
    const info = parseModelInfo(
      {
        id: 'Qwen/Qwen3-1.7B',
        gated: false,
        pipeline_tag: 'text-generation',
        safetensors: { total: 2_031_739_904 },
        config: { architectures: ['Qwen3ForCausalLM'], model_type: 'qwen3' },
        cardData: { license: 'apache-2.0' },
        tags: ['transformers'],
        siblings: [
          { rfilename: 'config.json', size: 726 },
          { rfilename: 'model-00001-of-00002.safetensors', lfs: { size: 3_441_185_608 } },
        ],
      },
      'Qwen/Qwen3-1.7B',
    );
    expect(info).toMatchObject({
      id: 'Qwen/Qwen3-1.7B',
      gated: false,
      paramsB: 2.03,
      modelType: 'qwen3',
      architectures: ['Qwen3ForCausalLM'],
      license: 'apache-2.0',
      pipelineTag: 'text-generation',
    });
    expect(info.siblings).toEqual([
      { name: 'config.json', size: 726 },
      { name: 'model-00001-of-00002.safetensors', size: 3_441_185_608 },
    ]);
    const gated = parseModelInfo({ id: 'meta-llama/Llama-3.2-1B-Instruct', gated: 'manual', tags: ['license:llama3.2'] }, 'x');
    expect(gated.gated).toBe(true);
    expect(gated.license).toBe('llama3.2');
  });
});

describe('createHfClient', () => {
  it('searches datasets with the token and maps hits', async () => {
    const seen: { url: string; auth: string | null }[] = [];
    const fetchFn = (async (input: RequestInfo | URL, init?: RequestInit) => {
      seen.push({ url: String(input), auth: new Headers(init?.headers).get('authorization') });
      return jsonResponse([
        { id: 'org/ds', downloads: 5, likes: 2, description: 'A dataset. See the full description on the dataset page: https://x', gated: false },
        { id: 'org/gated', gated: 'auto' },
      ]);
    }) as typeof fetch;
    const hf = createHfClient({ token: () => 'hf_secret', fetch: fetchFn, retryDelayMs: 1 });
    expect(await hf.searchDatasets('sql')).toEqual([
      { id: 'org/ds', downloads: 5, likes: 2, description: 'A dataset.', gated: false },
      { id: 'org/gated', downloads: 0, likes: 0, description: '', gated: true },
    ]);
    expect(seen[0].url).toContain('https://huggingface.co/api/datasets?');
    expect(seen[0].url).toContain('search=sql');
    expect(seen[0].auth).toBe('Bearer hf_secret');
  });

  it('retries rate limits / server errors and reports 404 as HfError', async () => {
    let calls = 0;
    const fetchFn = (async (input: RequestInfo | URL) => {
      calls++;
      const url = String(input);
      if (url.includes('/api/models?')) {
        return calls === 1 ? jsonResponse({ error: 'busy' }, 503) : jsonResponse([{ id: 'Qwen/Qwen2.5-1.5B-Instruct', downloads: 9, gated: false, safetensors: { total: 1_543_714_304 } }]);
      }
      return jsonResponse({ error: 'Repository not found' }, 404);
    }) as typeof fetch;
    const hf = createHfClient({ token: () => '', fetch: fetchFn, retryDelayMs: 1 });
    expect(await hf.searchModels('qwen')).toEqual([{ id: 'Qwen/Qwen2.5-1.5B-Instruct', downloads: 9, likes: 0, gated: false, paramsB: 1.54, sizeHint: '1.5B' }]);
    expect(calls).toBe(2);
    const err = await hf.modelInfo('org/missing').catch((e) => e);
    expect(err).toBeInstanceOf(HfError);
    expect((err as HfError).status).toBe(404);
    expect((err as HfError).message).toBe('Repository not found');
  });

  it('requests model info with file sizes', async () => {
    const urls: string[] = [];
    const fetchFn = (async (input: RequestInfo | URL) => {
      urls.push(String(input));
      return jsonResponse({ id: 'Qwen/Qwen3-1.7B', gated: false, siblings: [{ rfilename: 'model.safetensors', size: 10 }] });
    }) as typeof fetch;
    const hf = createHfClient({ token: () => '', fetch: fetchFn });
    const info = await hf.modelInfo('Qwen/Qwen3-1.7B');
    expect(urls[0]).toBe('https://huggingface.co/api/models/Qwen/Qwen3-1.7B?blobs=true');
    expect(info.siblings).toEqual([{ name: 'model.safetensors', size: 10 }]);
    await expect(hf.modelInfo('not a repo')).rejects.toThrow(/not a Hugging Face model id/);
  });

  it('describes a dataset for the requested config/split', async () => {
    const urls: string[] = [];
    const fetchFn = (async (input: RequestInfo | URL) => {
      const url = String(input);
      urls.push(url);
      if (url.includes('/splits?')) {
        return jsonResponse({
          splits: [
            { config: 'default', split: 'train' },
            { config: 'default', split: 'test' },
            { config: 'other', split: 'train' },
          ],
        });
      }
      if (url.includes('/info?')) return jsonResponse({ dataset_info: { default: { splits: { train: { num_examples: 10 } } } } });
      if (url.includes('/first-rows?')) {
        return jsonResponse({ features: [{ name: 'question' }, { name: 'answer' }], rows: [{ row: { question: 'q?', answer: 'a' } }] });
      }
      if (url.includes('/rows?')) return jsonResponse({ features: [{ name: 'question' }], rows: [{ row: { question: 'x' } }], num_rows_total: 42 });
      return jsonResponse({}, 404);
    }) as typeof fetch;
    const hf = createHfClient({ token: () => '', fetch: fetchFn });
    const info = await hf.datasetInfo('org/ds', undefined, { config: 'other' });
    expect(info.configs).toEqual(['default', 'other']);
    expect(info.splits).toContainEqual({ config: 'default', split: 'train', numRows: 10 });
    expect(info.columns).toEqual(['question', 'answer']);
    expect(info.detectedSchema).toBe('question_answer');
    expect(urls.find((u) => u.includes('/first-rows?'))).toContain('config=other');
    const page = await hf.rows('org/ds', 'default', 'train', 100, 500);
    expect(page.total).toBe(42);
    expect(urls.at(-1)).toContain('length=100');
    expect(urls.at(-1)).toContain('offset=100');
  });
});
