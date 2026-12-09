import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { chunkText } from '../../src/server/library/chunk';
import type { Embedder } from '../../src/server/library/embed';
import { configureLibrary, LibraryService, validateSources } from '../../src/server/library/service';
import { exampleText, type SessionLike } from '../../src/server/library/sources';
import { VectorIndex } from '../../src/server/library/vectors';
import { searchLibraryTool } from '../../src/server/tools/library';
import type { ToolContext } from '../../src/server/tools/types';

/** Bag-of-words vectors: texts sharing words point the same way, so search results are predictable. */
const DIMS = 32;
function wordVector(text: string): number[] {
  const v = new Array<number>(DIMS).fill(0);
  for (const w of text.toLowerCase().match(/[a-z]+/g) ?? []) {
    let h = 0;
    for (const ch of w) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
    v[h % DIMS] += 1;
  }
  return v.some((x) => x !== 0) ? v : [1, ...new Array<number>(DIMS - 1).fill(0)];
}

function fakeEmbedder(): Embedder & { calls: string[][] } {
  const calls: string[][] = [];
  return {
    calls,
    async embed(texts) {
      calls.push(texts);
      return texts.map(wordVector);
    },
  };
}

let tmp: string;
let dataDir: string;
let folder: string;
let sessions: SessionLike[];

beforeEach(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-library-'));
  dataDir = path.join(tmp, 'data');
  folder = path.join(tmp, 'notes');
  fs.mkdirSync(folder, { recursive: true });
  fs.writeFileSync(path.join(folder, 'fruit.md'), 'Bananas are yellow.\nApples can be red or green.\n');
  fs.writeFileSync(path.join(folder, 'cars.txt'), 'The engine needs oil.\nBrakes stop the car.\n');
  sessions = [];
});

afterEach(() => {
  configureLibrary(null);
  fs.rmSync(tmp, { recursive: true, force: true });
});

function service(embedder: Embedder = fakeEmbedder(), installed = true): LibraryService {
  return new LibraryService({
    dataDir,
    ollamaUrl: () => 'http://127.0.0.1:1',
    sources: { datasetsDir: path.join(dataDir, 'training', 'datasets'), sessions: () => sessions },
    embedder,
    isModelInstalled: async () => installed,
  });
}

describe('chunkText', () => {
  it('keeps whole lines, numbers them, and overlaps neighbouring pieces', () => {
    const text = Array.from({ length: 40 }, (_, i) => `line ${i + 1} ${'x'.repeat(40)}`).join('\n');
    const chunks = chunkText(text, { maxChars: 300, overlapChars: 100 });
    expect(chunks.length).toBeGreaterThan(3);
    expect(chunks[0].startLine).toBe(1);
    expect(chunks.at(-1)!.endLine).toBe(40);
    for (let i = 1; i < chunks.length; i++) expect(chunks[i].startLine).toBeLessThanOrEqual(chunks[i - 1].endLine);
    for (const c of chunks) expect(c.text.length).toBeLessThanOrEqual(300);
  });

  it('cuts a single very long line into slices and skips blank text', () => {
    expect(chunkText('a'.repeat(2500), { maxChars: 1000, overlapChars: 100 }).length).toBe(3);
    expect(chunkText('\n\n   \n')).toEqual([]);
  });
});

describe('VectorIndex', () => {
  it('finds the closest piece, removes by key and survives a save and load', async () => {
    const index = new VectorIndex(3);
    index.add(
      [
        { key: 'a', ref: 'a.txt', location: null, text: 'A' },
        { key: 'b', ref: 'b.txt', location: null, text: 'B' },
      ],
      [
        [1, 0, 0],
        [0, 2, 0],
      ],
    );
    expect(index.search([0, 1, 0.1], 1)[0].ref).toBe('b.txt');
    const dir = path.join(tmp, 'idx');
    await index.save(dir);
    const loaded = await VectorIndex.load(dir, 3);
    expect(loaded.size).toBe(2);
    expect(loaded.search([0.9, 0.1, 0], 1)[0]).toMatchObject({ ref: 'a.txt' });
    expect(loaded.remove((k) => k === 'a')).toBe(1);
    expect(loaded.search([1, 0, 0], 5).map((r) => r.ref)).toEqual(['b.txt']);
  });

  it('refuses a damaged index instead of returning wrong matches', async () => {
    const dir = path.join(tmp, 'bad');
    const index = new VectorIndex(2);
    index.add([{ key: 'a', ref: 'a', location: null, text: 'a' }], [[1, 0]]);
    await index.save(dir);
    fs.appendFileSync(path.join(dir, 'chunks.jsonl'), JSON.stringify({ key: 'b', ref: 'b', location: null, text: 'b' }) + '\n');
    await expect(VectorIndex.load(dir, 2)).rejects.toThrow(/damaged/);
  });
});

describe('LibraryService', () => {
  it('indexes a folder, searches it, and re-embeds only what changed', async () => {
    const embedder = fakeEmbedder();
    const lib = service(embedder);
    const c = await lib.create({ name: 'Notes', sources: [{ kind: 'folder', path: folder }] });
    await lib.startUpdate(c.id);
    await lib.idle();
    expect(lib.get(c.id)).toMatchObject({ status: 'ready', items: 2, error: null });
    const hits = await lib.search('yellow bananas');
    expect(hits[0].ref).toBe(path.join(folder, 'fruit.md'));
    expect(hits[0].location).toBe('lines 1–2');

    // Nothing changed: no document is embedded again.
    embedder.calls.length = 0;
    await lib.startUpdate(c.id);
    await lib.idle();
    expect(embedder.calls).toEqual([]);

    // One file changed, one deleted: only the changed one is embedded, the deleted one leaves the index.
    fs.writeFileSync(path.join(folder, 'cars.txt'), 'Tyres need air.\n');
    fs.rmSync(path.join(folder, 'fruit.md'));
    await lib.startUpdate(c.id);
    await lib.idle();
    expect(embedder.calls.flat()).toEqual(['Tyres need air.']);
    expect(lib.get(c.id).items).toBe(1);
    expect((await lib.search('bananas')).every((h) => !h.ref.endsWith('fruit.md'))).toBe(true);
  });

  it('keeps collections across a restart', async () => {
    const lib = service();
    const c = await lib.create({ name: 'Notes', sources: [{ kind: 'folder', path: folder }] });
    await lib.startUpdate(c.id);
    await lib.idle();
    const again = service();
    expect(again.list().map((x) => x.name)).toEqual(['Notes']);
    expect((await again.search('engine oil'))[0].ref).toBe(path.join(folder, 'cars.txt'));
  });

  it('indexes sessions and dataset examples, and says when a dataset was capped', async () => {
    sessions = [{ id: 's1', title: 'Fixing the printer', updatedAt: 1, text: () => 'User: the printer jams\n\nAssistant: clean the roller' }];
    const ds = path.join(dataDir, 'training', 'datasets', 'ds_1');
    fs.mkdirSync(ds, { recursive: true });
    fs.writeFileSync(path.join(ds, 'dataset.json'), JSON.stringify({ name: 'Cooking', examples: 3 }));
    fs.writeFileSync(
      path.join(ds, 'examples.jsonl'),
      [
        { messages: [{ role: 'user', content: 'How long to boil pasta?' }, { role: 'assistant', content: 'About ten minutes.' }] },
        { messages: [{ role: 'user', content: 'Oven for bread?' }, { role: 'assistant', content: 'Hot, 230 degrees.' }] },
        { messages: [{ role: 'user', content: 'Rice water ratio?' }, { role: 'assistant', content: 'Two to one.' }] },
      ]
        .map((e) => JSON.stringify(e))
        .join('\n') + '\n',
    );
    const lib = service();
    const c = await lib.create({ name: 'Mixed', sources: [{ kind: 'sessions' }, { kind: 'dataset', datasetId: 'ds_1', maxExamples: 2 }] });
    await lib.startUpdate(c.id);
    await lib.idle();
    const info = lib.get(c.id);
    expect(info.items).toBe(3);
    expect(info.notes.join(' ')).toMatch(/Cooking.*3 examples.*first 2/);
    expect((await lib.search('printer roller'))[0].ref).toBe('Fixing the printer');
    expect((await lib.search('boil pasta minutes'))[0]).toMatchObject({ ref: 'Cooking #1', location: null });
  });

  it('keeps what was embedded when an update is stopped', async () => {
    let release: () => void = () => {};
    const gate = new Promise<void>((r) => (release = r));
    const slow: Embedder = {
      async embed(texts, _kind, signal) {
        await gate;
        if (signal?.aborted) throw new Error('aborted');
        return texts.map(wordVector);
      },
    };
    for (let i = 0; i < 80; i++) fs.writeFileSync(path.join(folder, `n${i}.txt`), `note ${i} about topic ${i}\n`);
    const lib = service(slow);
    const c = await lib.create({ name: 'Big', sources: [{ kind: 'folder', path: folder }] });
    await lib.startUpdate(c.id);
    lib.stopUpdate(c.id);
    release();
    await lib.idle();
    const info = lib.get(c.id);
    expect(info.status).not.toBe('indexing');
    expect(info.error).toMatch(/Stopped/);
  });

  it('asks for the embedding model before indexing, and refuses a second update at once', async () => {
    const lib = service(fakeEmbedder(), false);
    const c = await lib.create({ name: 'Notes', sources: [{ kind: 'folder', path: folder }] });
    await expect(lib.startUpdate(c.id)).rejects.toThrow(/Install the embedding model/);

    const ok = service();
    const d = await ok.create({ name: 'Notes', sources: [{ kind: 'folder', path: folder }] });
    await ok.startUpdate(d.id);
    await expect(ok.startUpdate(d.id)).rejects.toThrow(/already updating/);
    await ok.idle();
  });

  it('validates sources in plain words', () => {
    expect(() => validateSources([])).toThrow(/at least one source/);
    expect(() => validateSources([{ kind: 'folder', path: 'relative/path' }])).toThrow(/full path/);
    expect(() => validateSources([{ kind: 'dataset', datasetId: '../x' }])).toThrow(/dataset id/);
    expect(validateSources([{ kind: 'sessions' }])).toEqual([{ kind: 'sessions' }]);
  });
});

describe('exampleText', () => {
  it('turns chat and preference examples into readable text', () => {
    expect(exampleText(JSON.stringify({ messages: [{ role: 'user', content: 'Hi' }, { role: 'assistant', content: 'Hello' }] }))).toBe('user: Hi\n\nassistant: Hello');
    expect(exampleText(JSON.stringify({ prompt: 'Q', chosen: 'good', rejected: 'bad' }))).toBe('prompt: Q\n\nchosen: good\n\nrejected: bad');
    expect(exampleText('not json')).toBe('');
  });
});

describe('search_library tool', () => {
  const ctx = { signal: new AbortController().signal } as unknown as ToolContext;

  it('explains an empty Library, then returns hits with their source', async () => {
    const lib = service();
    configureLibrary(lib);
    expect((await searchLibraryTool.execute({ query: 'bananas' }, ctx)).content).toMatch(/Library is empty/);
    const c = await lib.create({ name: 'Notes', sources: [{ kind: 'folder', path: folder }] });
    await lib.startUpdate(c.id);
    await lib.idle();
    const result = await searchLibraryTool.execute({ query: 'yellow bananas', limit: 1 }, ctx);
    expect(result.content).toContain('fruit.md');
    expect(result.content).toContain('Notes');
  });

  it('stays inside the collections connected to the session', async () => {
    const lib = service();
    configureLibrary(lib);
    const cars = path.join(tmp, 'cars');
    fs.mkdirSync(cars);
    fs.renameSync(path.join(folder, 'cars.txt'), path.join(cars, 'cars.txt'));
    const fruit = await lib.create({ name: 'Fruit', sources: [{ kind: 'folder', path: folder }] });
    const car = await lib.create({ name: 'Cars', sources: [{ kind: 'folder', path: cars }] });
    await lib.startUpdate(fruit.id);
    await lib.idle();
    await lib.startUpdate(car.id);
    await lib.idle();
    const scoped = { ...ctx, libraryIds: [car.id, 'deleted-collection'] } as ToolContext;
    const result = await searchLibraryTool.execute({ query: 'yellow bananas', limit: 5 }, scoped);
    expect(result.content).toContain('Cars');
    expect(result.content).not.toContain('Fruit');
    // no connected collections: the whole Library
    expect((await searchLibraryTool.execute({ query: 'yellow bananas', limit: 5 }, ctx)).content).toContain('Fruit');
  });
});

describe('collection details, instructions and source removal', () => {
  it('lists items and pieces, saves instructions, and removes one source from the index', async () => {
    const other = path.join(tmp, 'more');
    fs.mkdirSync(other);
    fs.writeFileSync(path.join(other, 'birds.txt'), 'Crows are black.\n');
    const lib = service();
    const c = await lib.create({ name: 'Notes', sources: [{ kind: 'folder', path: folder }, { kind: 'folder', path: other }] });
    await lib.startUpdate(c.id);
    await lib.idle();

    const d = await lib.details(c.id);
    expect(d.items.map((i) => path.basename(i.ref)).sort()).toEqual(['birds.txt', 'cars.txt', 'fruit.md']);
    expect(d.collection.sizeBytes).toBeGreaterThan(0);
    expect(d.collection.dims).toBe(DIMS);
    const fruit = d.items.find((i) => i.ref.endsWith('fruit.md'))!;
    const pieces = await lib.pieces(c.id, fruit.key);
    expect(pieces[0].text).toContain('Bananas are yellow.');

    expect(lib.guidance([c.id])).toEqual([]);
    await lib.edit(c.id, { instructions: '  Answer only from these notes.  ' });
    expect(lib.guidance([c.id, 'missing'])).toEqual([{ name: 'Notes', instructions: 'Answer only from these notes.' }]);
    await expect(lib.edit(c.id, { name: '  ' })).rejects.toThrow(/name/);

    const after = await lib.removeSource(c.id, 1);
    expect(after.sources).toHaveLength(1);
    expect(after.items).toBe(2);
    expect((await lib.search('crows black')).every((h) => !h.ref.endsWith('birds.txt'))).toBe(true);
    await expect(lib.removeSource(c.id, 5)).rejects.toThrow(/does not exist/);

    // survives a restart
    expect(service().guidance([c.id])).toEqual([{ name: 'Notes', instructions: 'Answer only from these notes.' }]);
  });
});

describe('withLibrary', () => {
  it('adds the default guidance, collection instructions and numbered passages', async () => {
    const { withLibrary, DEFAULT_LIBRARY_GUIDANCE } = await import('../../src/server/library/retrieve');
    const passages = [{ n: 1, collectionName: 'Notes', ref: 'a<b>.md', location: 'lines 1–2', text: 'Hello', score: 0.9 }];
    expect(withLibrary('Q', [], [{ name: 'Notes', instructions: 'x' }])).toBe('Q');
    const out = withLibrary('Q', passages, [{ name: 'Notes', instructions: 'Answer only from these notes.' }]);
    expect(out).toContain(DEFAULT_LIBRARY_GUIDANCE);
    expect(out).toContain('Instructions for these collections:\n- Notes: Answer only from these notes.');
    expect(out).toContain("[1] a'b'.md, lines 1–2\nHello");
    expect(withLibrary('Q', passages)).not.toContain('Instructions for these collections');
  });
});

describe('updates and source removal under pressure', () => {
  it('refuses a second update started while the first is still checking the model', async () => {
    const lib = service();
    const c = await lib.create({ name: 'Notes', sources: [{ kind: 'folder', path: folder }] });
    const first = lib.startUpdate(c.id);
    await expect(lib.startUpdate(c.id)).rejects.toThrow(/already updating/);
    await expect(lib.removeSource(c.id, 0)).rejects.toThrow(/updating/);
    await first;
    await lib.idle();
    expect(lib.get(c.id).items).toBe(2);
  });

  it('keeps pieces another source still covers, and refuses when the list changed', async () => {
    const inner = path.join(folder, 'inner');
    fs.mkdirSync(inner);
    fs.writeFileSync(path.join(inner, 'deep.txt'), 'Owls hunt at night.\n');
    const lib = service();
    const c = await lib.create({ name: 'Nested', sources: [{ kind: 'folder', path: folder }, { kind: 'folder', path: inner }] });
    await lib.startUpdate(c.id);
    await lib.idle();
    expect(lib.get(c.id).items).toBe(3);
    await expect(lib.removeSource(c.id, 0, { kind: 'folder', path: inner })).rejects.toThrow(/changed/);
    const after = await lib.removeSource(c.id, 0, lib.get(c.id).sources[0]);
    expect(after.items).toBe(1);
    expect((await lib.details(c.id)).items.map((i) => path.basename(i.ref))).toEqual(['deep.txt']);
  });
});
