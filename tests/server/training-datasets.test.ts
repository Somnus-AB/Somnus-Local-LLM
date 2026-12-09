import fs from 'node:fs';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import type { ChatExample, DatasetKind, ServerEvent, Session } from '../../src/shared/protocol';
import { HttpError } from '../../src/server/security';
import {
  DatasetStore,
  INTERRUPTED_BUILD,
  buildFromSource,
  collectFolderFiles,
  describeSource,
  exampleHash,
  htmlToPlainText,
  splitGlobList,
  loadTrainingExamples,
  normalizeExample,
  parseJsonl,
  sessionToExamples,
  validateSource,
  type BuildContext,
  type DatasetBuildDeps,
  type TrainingExample,
} from '../../src/server/training/datasets';
import type { HfClient } from '../../src/server/training/hf';
import { createFakeHf, createFakeOllama, lastUserText, makeTempDir, modelInfo, removeDir, schemaKeys, waitFor } from './training-fakes';

const dirs: string[] = [];
function tmp(): string {
  const d = makeTempDir();
  dirs.push(d);
  return d;
}
afterEach(() => {
  for (const d of dirs.splice(0)) removeDir(d);
});

const chat = (q: string, a = `answer ${q}`): ChatExample => ({
  messages: [
    { role: 'user', content: q },
    { role: 'assistant', content: a },
  ],
});

/** Teacher fake: prompts, Q&A pairs, answers and deliberately worse answers. */
function teacherOllama() {
  let n = 0;
  return createFakeOllama(
    (req) => {
      const keys = schemaKeys(req);
      const user = lastUserText(req);
      if (keys.includes('prompts')) {
        const count = Number(/Write (\d+)/.exec(user)?.[1] ?? 5);
        return JSON.stringify({ prompts: Array.from({ length: count }, () => `Question ${++n}: explain topic t${n} with detail d${n}`) });
      }
      if (keys.includes('pairs')) {
        if (JSON.stringify(req.format).includes('good_answer')) {
          return JSON.stringify({ pairs: [{ question: `Doc question ${++n}?`, good_answer: 'good', bad_answer: 'bad' }] });
        }
        return JSON.stringify({
          pairs: [
            { question: `Doc question ${++n}?`, answer: `Doc answer ${n}` },
            { question: `Doc question ${++n}?`, answer: `Doc answer ${n}` },
          ],
        });
      }
      if (req.messages[0]?.content.includes('deliberately weaker')) return 'a worse answer';
      return `Teacher answer to: ${user}`;
    },
    [modelInfo('teacher:latest', { parameterSize: '32B' })],
  );
}

function buildCtx(kind: DatasetKind, deps: Partial<DatasetBuildDeps> = {}) {
  const added: TrainingExample[] = [];
  const progress: [number | null, string][] = [];
  const controller = new AbortController();
  const ctx: BuildContext = {
    kind,
    signal: controller.signal,
    deps: {
      ollama: deps.ollama ?? (() => teacherOllama()),
      hf: deps.hf ?? createFakeHf(),
      fetch:
        deps.fetch ??
        (async () => {
          throw new Error('no fetch');
        }),
      sessions: deps.sessions ?? { get: () => undefined },
    },
    progress: (f, d) => progress.push([f, d]),
    add: async (examples) => {
      added.push(...examples);
      return examples.length;
    },
  };
  return { ctx, added, progress, controller };
}

describe('example validation', () => {
  it('validates JSONL with line numbers and auto-maps common layouts', () => {
    const text = [
      JSON.stringify(chat('Hi', 'Hello')),
      '',
      '{not json',
      JSON.stringify({ messages: [{ role: 'user', content: 'only a user turn' }] }),
      JSON.stringify({ instruction: 'Add', input: '1+1', output: '2' }),
      JSON.stringify({
        messages: [
          { role: 'robot', content: 'x' },
          { role: 'assistant', content: 'y' },
        ],
      }),
    ].join('\r\n');
    const res = parseJsonl(`﻿${text}`, 'chat');
    expect(res.total).toBe(5);
    expect(res.examples).toEqual([
      chat('Hi', 'Hello'),
      {
        messages: [
          { role: 'user', content: 'Add\n\n1+1' },
          { role: 'assistant', content: '2' },
        ],
      },
    ]);
    expect(res.invalid).toBe(3);
    expect(res.errors.map((e) => e.line)).toEqual([3, 4, 6]);
    expect(res.errors[0].message).toMatch(/invalid JSON/);
    expect(res.errors[1].message).toMatch(/assistant/);
    expect(res.errors[2].message).toMatch(/invalid role/);
  });

  it('validates preference rows and JSON arrays', () => {
    const res = parseJsonl(
      JSON.stringify([
        { prompt: 'P', chosen: 'good', rejected: 'bad' },
        { prompt: 'P', chosen: 'same', rejected: 'same' },
        { chosen: [{ role: 'user', content: 'Q' }, { role: 'assistant', content: 'A' }], rejected: [{ role: 'user', content: 'Q' }, { role: 'assistant', content: 'B' }] },
      ]),
      'preference',
    );
    expect(res.examples).toEqual([
      { prompt: 'P', chosen: 'good', rejected: 'bad' },
      { prompt: 'Q', chosen: 'A', rejected: 'B' },
    ]);
    expect(res.errors).toEqual([{ line: 2, message: '"chosen" and "rejected" are identical' }]);
  });

  it('enforces conversation structure', () => {
    expect(normalizeExample({ messages: [{ role: 'user', content: 'a' }, { role: 'system', content: 's' }, { role: 'assistant', content: 'b' }] }, 'chat')).toEqual({
      ok: false,
      error: 'message 2: a system message is only allowed first',
    });
    expect(normalizeExample({ messages: [{ role: 'assistant', content: 'a' }, { role: 'user', content: 'b' }, { role: 'assistant', content: 'c' }] }, 'chat')).toMatchObject({
      ok: false,
      error: expect.stringMatching(/start with a user message/),
    });
    expect(normalizeExample('text', 'chat')).toEqual({ ok: false, error: 'each example must be a JSON object' });
    expect(normalizeExample({ prompt: 'p', chosen: 'c', rejected: 'r' }, 'chat')).toEqual({ ok: true, example: chat('p', 'c') });
  });
});

describe('sources and text extraction', () => {
  it('validates sources', () => {
    const folder = tmp();
    expect(() => validateSource({ kind: 'folder', path: 'relative', teacherModel: 't' }, 'chat')).toThrow(/absolute/);
    expect(() => validateSource({ kind: 'folder', path: path.join(folder, 'missing'), teacherModel: 't' }, 'chat')).toThrow(/not found/);
    expect(validateSource({ kind: 'folder', path: folder, teacherModel: 't', pairsPerChunk: 99 }, 'chat')).toMatchObject({ pairsPerChunk: 10, include: '' });
    expect(() => validateSource({ kind: 'sessions', sessionIds: ['a'] }, 'preference')).toThrow(/chat datasets/);
    expect(() => validateSource({ kind: 'urls', urls: ['ftp://x'], teacherModel: 't' }, 'chat')).toThrow(/http/);
    expect(() => validateSource({ kind: 'huggingface', repo: 'org/ds', mapping: { prompt: 'p', chosen: 'c' } }, 'preference')).toThrow(HttpError);
    expect(validateSource({ kind: 'synthetic', topic: 'SQL', teacherModel: 't', count: 1e9 }, 'chat')).toMatchObject({ count: 5000 });
    expect(validateSource({ kind: 'huggingface', repo: 'org/ds' }, 'chat')).toEqual({ kind: 'huggingface', repo: 'org/ds', config: null, split: 'train', maxRows: 1000, mapping: null });
    expect(() => validateSource({ kind: 'nope' }, 'chat')).toThrow(/Unknown source kind/);
  });

  it('turns HTML into readable text', () => {
    const { title, text } = htmlToPlainText(
      '<html><head><title>T &amp; U</title><style>x{}</style></head><body><nav>menu</nav><h1>Hello</h1><p>World&nbsp;&#x41;</p><script>evil()</script><ul><li>one</li><li>two</li></ul></body></html>',
    );
    expect(title).toBe('T & U');
    expect(text).toContain('Hello');
    expect(text).toContain('World A');
    expect(text).toContain('- one');
    expect(text).not.toContain('menu');
    expect(text).not.toContain('evil');
  });

  it('splits include globs outside {…} alternations', () => {
    expect(splitGlobList('**/*.{md,txt}, src/**/*.ts;docs/*\n*.py')).toEqual(['**/*.{md,txt}', 'src/**/*.ts', 'docs/*', '*.py']);
    expect(splitGlobList('a\\b\\*.md')).toEqual(['a/b/*.md']);
    expect(splitGlobList(' , ')).toEqual([]);
  });

  it('collects text files, skipping heavy folders, large and binary files', async () => {
    const root = tmp();
    fs.writeFileSync(path.join(root, 'a.md'), '# Title\nSome text');
    fs.writeFileSync(path.join(root, 'b.ts'), 'export const x = 1;');
    fs.mkdirSync(path.join(root, 'node_modules'));
    fs.writeFileSync(path.join(root, 'node_modules', 'x.md'), 'ignored');
    fs.writeFileSync(path.join(root, 'big.txt'), 'x'.repeat(1024 * 1024 + 1));
    fs.writeFileSync(path.join(root, 'bin.dat'), Buffer.from([1, 0, 2, 3]));
    expect((await collectFolderFiles(root, '')).map((f) => f.rel)).toEqual(['a.md', 'b.ts']);
    expect((await collectFolderFiles(root, '**/*')).map((f) => f.rel)).toEqual(['a.md', 'b.ts']);
    expect((await collectFolderFiles(root, '*.md')).map((f) => f.rel)).toEqual(['a.md']);
  });

  it('extracts user/assistant text turns from sessions', () => {
    const m = (role: string, content: string, extra: Record<string, unknown> = {}) => ({ id: `${role}-${content}`, createdAt: 1, role, content, ...extra });
    const session = {
      id: 's1',
      messages: [
        m('user', 'Fix the bug'),
        m('assistant', '', { toolCalls: [{ id: 't', name: 'read_file', arguments: {} }], aborted: false }),
        m('tool', 'file contents'),
        m('assistant', 'Fixed it by adding a null check.', { aborted: false }),
        m('user', 'Now add tests'),
        m('assistant', 'Partial…', { aborted: true }),
        m('user', 'Thanks'),
        m('assistant', 'You are welcome.', { aborted: false }),
      ],
    } as unknown as Session;
    expect(sessionToExamples(session)).toEqual([
      {
        messages: [
          { role: 'user', content: 'Fix the bug' },
          { role: 'assistant', content: 'Fixed it by adding a null check.' },
          { role: 'user', content: 'Thanks' },
          { role: 'assistant', content: 'You are welcome.' },
        ],
      },
    ]);
    expect(sessionToExamples(session, 40)).toHaveLength(2);
  });
});

describe('dataset builders', () => {
  it('builds synthetic chat and preference data with the teacher', async () => {
    const { ctx, added, progress } = buildCtx('chat');
    await buildFromSource(ctx, { kind: 'synthetic', topic: 'SQL', teacherModel: 'teacher:latest', count: 5 });
    expect(added).toHaveLength(5);
    expect((added[0] as ChatExample).messages[1].content).toMatch(/^Teacher answer to: Question/);
    expect(progress.at(-1)?.[0]).toBe(1);

    const pref = buildCtx('preference');
    await buildFromSource(pref.ctx, { kind: 'synthetic', topic: 'SQL', teacherModel: 'teacher:latest', count: 2 });
    expect(pref.added).toHaveLength(2);
    expect(pref.added[0]).toMatchObject({ rejected: 'a worse answer' });
  });

  it('generates Q&A pairs from a folder and from URLs', async () => {
    const root = tmp();
    fs.writeFileSync(path.join(root, 'doc.md'), 'Indexes speed up queries.');
    const folder = buildCtx('chat');
    const ollama = teacherOllama();
    folder.ctx.deps.ollama = () => ollama;
    await buildFromSource(folder.ctx, { kind: 'folder', path: root, include: '', teacherModel: 'teacher:latest', pairsPerChunk: 2 });
    expect(folder.added).toHaveLength(2);
    expect(lastUserText(ollama.calls[0])).toContain('File: doc.md');
    expect(ollama.calls[0].format).toBeTruthy();

    const urls = buildCtx('preference', {
      fetch: (async () => new Response('<html><title>Guide</title><body><p>Joins combine tables.</p></body></html>', { headers: { 'content-type': 'text/html' } })) as typeof fetch,
    });
    await buildFromSource(urls.ctx, { kind: 'urls', urls: ['https://example.com/guide'], teacherModel: 'teacher:latest', pairsPerChunk: 1 });
    expect(urls.added).toEqual([{ prompt: expect.stringMatching(/Doc question/), chosen: 'good', rejected: 'bad' }]);
  });

  it('pages through a Hugging Face dataset with schema detection', async () => {
    const requests: [number, number][] = [];
    const hf: HfClient = createFakeHf({
      splits: async () => [{ config: 'default', split: 'train' }],
      rows: async (_repo, _config, _split, offset, length) => {
        requests.push([offset, length]);
        const rows = Array.from({ length: Math.min(length, 150 - offset) }, (_, i) => ({ instruction: `Task ${offset + i}`, output: offset + i === 3 ? '' : `Done ${offset + i}` }));
        return { rows, columns: ['instruction', 'output'], total: 150 };
      },
    });
    const { ctx, added, progress } = buildCtx('chat', { hf });
    await buildFromSource(ctx, { kind: 'huggingface', repo: 'org/tasks', config: null, split: 'train', maxRows: 120, mapping: null });
    expect(requests).toEqual([
      [0, 100],
      [100, 20],
    ]);
    expect(added).toHaveLength(119);
    expect(progress.at(-1)).toEqual([1, 'Imported 120 / 120 rows (1 skipped)']);

    const unknown = buildCtx('chat', { hf: createFakeHf({ rows: async () => ({ rows: [{ text: 'x', label: 1 }], columns: ['text', 'label'], total: 1 }) }) });
    await expect(buildFromSource(unknown.ctx, { kind: 'huggingface', repo: 'org/x', config: 'default', split: 'train', maxRows: 10, mapping: null })).rejects.toThrow(/Could not detect/);
  });

  it('fails clearly when the teacher is not installed', async () => {
    const { ctx } = buildCtx('chat', { ollama: () => createFakeOllama(() => 'x', []) });
    await expect(buildFromSource(ctx, { kind: 'synthetic', topic: 'SQL', teacherModel: 'missing:latest', count: 1 })).rejects.toThrow(/not installed/);
  });
});

describe('DatasetStore', () => {
  it('creates, appends, pages, deletes and reloads examples', async () => {
    const dir = tmp();
    const events: ServerEvent[] = [];
    const store = new DatasetStore({ dir, emit: (e) => events.push(e), eventThrottleMs: 5 });
    store.load();
    const ds = await store.create({ name: 'Support', description: 'Help desk', kind: 'chat' });
    expect(ds.id).toMatch(/^ds_[a-f0-9]{12}$/);
    await expect(store.create({ name: '', kind: 'chat' })).rejects.toThrow(HttpError);
    await expect(store.create({ name: 'x', kind: 'images' })).rejects.toThrow(/"kind"/);

    const info = await store.addExamples(ds.id, [chat('q a'), chat('q b'), chat('q c')]);
    expect(info.examples).toBe(3);
    expect(info.tokensEstimate).toBeGreaterThan(0);
    expect(info.sources).toEqual([{ kind: 'manual' }]);
    await expect(store.addExamples(ds.id, [{ messages: [] }])).rejects.toThrow(/Example 1/);

    const page = await store.page(ds.id, 1, 1);
    expect(page).toMatchObject({ offset: 1, limit: 1, total: 3 });
    expect(page.examples).toEqual([chat('q b')]);

    expect((await store.deleteExample(ds.id, 1)).examples).toBe(2);
    await expect(store.deleteExample(ds.id, 5)).rejects.toThrow(/not found/);
    expect((await store.readAll(ds.id)).map((e) => (e as ChatExample).messages[0].content)).toEqual(['q a', 'q c']);

    const uploaded = await store.importJsonl(ds.id, `${JSON.stringify(chat('q d'))}\nnot json\n`, 'extra.jsonl');
    expect(uploaded.examples).toBe(3);
    expect(uploaded.buildDetail).toMatch(/skipped 1 invalid line/);
    expect(uploaded.sources.at(-1)).toEqual({ kind: 'upload', filename: 'extra.jsonl' });
    await expect(store.importJsonl(ds.id, 'nope', 'x.jsonl')).rejects.toThrow(/No valid chat examples/);

    const reloaded = new DatasetStore({ dir, emit: () => {} });
    reloaded.load();
    await waitFor(() => fs.readFileSync(path.join(dir, ds.id, 'dataset.json'), 'utf8').includes('"examples": 3'), 5000, 'dataset.json');
    const again = new DatasetStore({ dir, emit: () => {} });
    again.load();
    expect(again.get(ds.id)?.examples).toBe(3);

    const pref = await store.create({ name: 'Prefs', kind: 'preference' });
    await store.addExamples(pref.id, [{ prompt: 'p', chosen: 'c', rejected: 'r' }]);
    const loaded = await loadTrainingExamples(store, [ds.id, pref.id]);
    expect(loaded.chat).toHaveLength(3);
    expect(loaded.preference).toEqual([{ prompt: 'p', chosen: 'c', rejected: 'r' }]);
    await expect(loadTrainingExamples(store, ['ds_000000000000'])).rejects.toThrow(/no longer exists/);

    expect(events.some((e) => e.type === 'dataset_updated' && e.dataset.id === ds.id)).toBe(true);
    expect(await store.delete(ds.id)).toBe(true);
    expect(events.at(-1)).toEqual({ type: 'dataset_deleted', datasetId: ds.id });
    expect(fs.existsSync(path.join(dir, ds.id))).toBe(false);
    expect(await store.delete(ds.id)).toBe(false);
    await store.shutdown();
  });

  it('builds sources in the background and records the outcome', async () => {
    const dir = tmp();
    const store = new DatasetStore({ dir, emit: () => {}, eventThrottleMs: 5 });
    store.load();
    const ds = await store.create({ name: 'SQL', kind: 'chat' });
    let release!: () => void;
    const gate = new Promise<void>((r) => (release = r));
    const slow = teacherOllama();
    const deps: DatasetBuildDeps = {
      ollama: () =>
        createFakeOllama(async (req) => {
          await gate;
          return (await slow.chat(req)).content;
        }, slow.models),
      hf: createFakeHf(),
      fetch,
      sessions: { get: () => undefined },
    };
    const started = await store.addSource(ds.id, { kind: 'synthetic', topic: 'SQL', teacherModel: 'teacher:latest', count: 3 }, deps);
    expect(started.building).toBe(true);
    await expect(store.addSource(ds.id, { kind: 'synthetic', topic: 'SQL', teacherModel: 'teacher:latest', count: 3 }, deps)).rejects.toThrow(/already being built/);
    await expect(store.deleteExample(ds.id, 0)).rejects.toThrow(/Wait until/);
    release();
    await waitFor(() => !store.isBuilding(ds.id), 10_000, 'build');
    const done = store.get(ds.id)!;
    expect(done).toMatchObject({ building: false, examples: 3, error: null, buildProgress: null });
    expect(done.buildDetail).toMatch(/Added 3 examples from synthetic data/);

    await store.addSource(ds.id, { kind: 'synthetic', topic: 'SQL', teacherModel: 'missing:latest', count: 1 }, deps);
    await waitFor(() => !store.isBuilding(ds.id), 10_000, 'failing build');
    expect(store.get(ds.id)!.error).toMatch(/not installed/);

    expect((await store.addSource(ds.id, { kind: 'manual' }, deps)).sources.filter((s) => s.kind === 'manual')).toHaveLength(1);
    await expect(store.addSource(ds.id, { kind: 'upload', filename: 'x.jsonl' }, deps)).rejects.toThrow(/upload/);
    await store.shutdown();
  });

  it('appends collector examples without duplicates and records the source once', async () => {
    const dir = tmp();
    const events: ServerEvent[] = [];
    const store = new DatasetStore({ dir, emit: (e) => events.push(e) });
    store.load();
    const ds = await store.create({ name: 'News', kind: 'chat' });
    await store.addExamples(ds.id, [chat('What happened today?', 'Rain.')]);
    const source = { kind: 'collector' as const, collectorId: 'col_1' };
    const info = await store.appendExamples(
      ds.id,
      [chat('what happened today', 'rain'), chat('New question?', 'New answer.'), chat('New question?', 'New answer.'), { messages: [] } as unknown as ChatExample],
      source,
    );
    expect(info.examples).toBe(2);
    expect(info.sources).toEqual([{ kind: 'manual' }, source]);
    const again = await store.appendExamples(ds.id, [chat('Another one', 'Yes.')], { kind: 'collector', collectorId: 'col_1' });
    expect(again.examples).toBe(3);
    expect(again.sources.filter((s) => s.kind === 'collector')).toHaveLength(1);
    const hashes = await store.exampleHashes(ds.id);
    expect(hashes.size).toBe(3);
    expect(hashes.has(exampleHash(chat('WHAT happened today??', 'Rain')))).toBe(true);
    expect(events.filter((e) => e.type === 'dataset_updated').at(-1)).toMatchObject({ dataset: { id: ds.id, examples: 3 } });
    expect(await store.appendExamples(ds.id, [], { kind: 'collector', collectorId: 'col_2' })).toMatchObject({
      examples: 3,
      sources: expect.arrayContaining([{ kind: 'collector', collectorId: 'col_2' }]),
    });
    await expect(store.appendExamples(ds.id, [], { kind: 'collector' } as never)).rejects.toThrow(/collectorId/);
    await expect(store.appendExamples('ds_000000000000', [], source)).rejects.toThrow(/not found/);
    expect(() => validateSource({ kind: 'collector', collectorId: 'col_1' }, 'chat')).toThrow(/data collectors/);
    expect(describeSource(source)).toBe('data collector col_1');
    await store.shutdown();
  });

  it('marks builds that were running when the app closed', async () => {
    const dir = tmp();
    const id = 'ds_0123456789ab';
    fs.mkdirSync(path.join(dir, id));
    fs.writeFileSync(
      path.join(dir, id, 'dataset.json'),
      JSON.stringify({ id, name: 'X', description: '', kind: 'chat', createdAt: 1, updatedAt: 1, examples: 0, tokensEstimate: 0, sources: [], building: true, buildProgress: 0.4, buildDetail: 'Working', error: null }),
    );
    fs.writeFileSync(path.join(dir, id, 'examples.jsonl'), `${JSON.stringify(chat('a'))}\n${JSON.stringify(chat('b'))}\n`);
    const store = new DatasetStore({ dir, emit: () => {} });
    store.load();
    expect(store.get(id)).toMatchObject({ building: false, error: INTERRUPTED_BUILD, buildProgress: null });
    await waitFor(() => store.get(id)!.examples === 2, 5000, 'recount');
  });
});
