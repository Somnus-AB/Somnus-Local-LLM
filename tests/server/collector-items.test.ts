import fs from 'node:fs';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { DataCollector } from '../../src/shared/collector';
import { convertItem, parseConversion } from '../../src/server/training/collector/convert';
import { itemId, normalizeRawItem, scanItems, MAX_ITEM_TEXT } from '../../src/server/training/collector/items';
import {
  CollectorRuntimeError,
  parseCollectorLine,
  prepareInterpreter,
  requirementsPackages,
  venvPythonPath,
  type PrepareOptions,
} from '../../src/server/training/collector/runtime';
import { datasetNameFrom } from '../../src/server/training/collector/service';
import {
  appendLines,
  capLineFile,
  collectorFiles,
  loadCollectors,
  pushRun,
  readLineSet,
  readLines,
  sanitizeStoredCollector,
  saveCollector,
  initialEngineState,
} from '../../src/server/training/collector/store';
import { createFakeOllama, makeTempDir, removeDir } from './training-fakes';

let tmp: string;

beforeEach(() => {
  tmp = makeTempDir('lc-collector-items-');
});

afterEach(() => {
  removeDir(tmp);
});

const item = (url: string, title: string, text: string, extra: Record<string, unknown> = {}) =>
  JSON.stringify({ id: itemId(url, text), source: 's1', url, title, text, license: 'CC0-1.0', fetchedAt: '2026-01-01T00:00:00Z', ...extra });

describe('collector protocol lines', () => {
  it('parses progress, log and error lines and ignores everything else', () => {
    expect(parseCollectorLine('{"type":"progress","items":12.7,"source":"s1"}')).toEqual({ type: 'progress', items: 12, source: 's1' });
    expect(parseCollectorLine(' {"type":"log","message":"hello"} ')).toEqual({ type: 'log', message: 'hello' });
    expect(parseCollectorLine('{"type":"error","message":"robots.txt disallows /x"}')).toEqual({ type: 'error', message: 'robots.txt disallows /x', source: null });
    expect(parseCollectorLine('{"type":"progress"}')).toBeNull();
    expect(parseCollectorLine('{"type":"result"}')).toBeNull();
    expect(parseCollectorLine('Downloading…')).toBeNull();
    expect(parseCollectorLine('{broken')).toBeNull();
  });

  it('reads requirements package lines', () => {
    expect(requirementsPackages('﻿# deps\nrequests==2.32  # http\n\n-r other.txt\nfeedparser\n')).toEqual(['requests==2.32', 'feedparser']);
  });
});

describe('raw items', () => {
  it('normalizes items, computing a stable id when missing', () => {
    const a = normalizeRawItem({ url: 'https://x/1', title: 'T', text: 'Body', fetchedAt: 0 })!;
    expect(a.id).toBe(itemId('https://x/1', 'Body'));
    expect(a.license).toBe('unknown');
    expect(a.fetchedAt).toBe('1970-01-01T00:00:00.000Z');
    expect(normalizeRawItem({ url: 'https://x/2', text: 'y'.repeat(MAX_ITEM_TEXT + 50) })!.text).toHaveLength(MAX_ITEM_TEXT);
    const example = normalizeRawItem({ url: 'hf', example: { messages: [] } })!;
    expect(example.example).toEqual({ messages: [] });
    expect(normalizeRawItem({ url: 'https://x/3', title: 'no text' })).toBeNull();
    expect(normalizeRawItem('nope')).toBeNull();
  });

  it('scans new items after the processed offset and classifies duplicates and invalid lines', async () => {
    const file = path.join(tmp, 'items.jsonl');
    const lines = [item('https://x/1', 'One', 'first'), item('https://x/2', 'Two', 'second'), item('https://x/3', 'Three', 'third')];
    fs.writeFileSync(file, `${lines.join('\n')}\n`);

    const all = await scanItems(file, 0, new Set(), 100);
    expect(all.newCount).toBe(3);
    expect(all.entries.map((e) => e.kind)).toEqual(['new', 'new', 'new']);
    expect(all.entries[2].end).toBe(fs.statSync(file).size);
    expect(all.more).toBe(false);

    const seen = new Set([itemId('https://x/2', 'second')]);
    const partial = await scanItems(file, 0, seen, 100);
    expect(partial.newCount).toBe(2);
    expect(partial.duplicates).toBe(1);

    const capped = await scanItems(file, 0, new Set(), 1);
    expect(capped.entries).toHaveLength(1);
    expect(capped.more).toBe(true);
    const next = await scanItems(file, capped.entries[0].end, new Set([itemId('https://x/1', 'first')]), 100);
    expect(next.entries.map((e) => e.kind)).toEqual(['new', 'new']);

    const end = all.entries[2].end;
    expect((await scanItems(file, end, new Set(), 100)).entries).toHaveLength(0);

    // appended: a duplicate of an old id, an invalid line, a blank line, a repeated new id and a final line without "\n"
    fs.appendFileSync(file, `${lines[0]}\nnot json\n\n${item('https://x/4', 'Four', 'fourth')}\n${item('https://x/4', 'Four', 'fourth')}\n${item('https://x/5', 'Five', 'fifth')}`);
    const known = new Set(lines.map((l) => JSON.parse(l).id as string));
    const appended = await scanItems(file, end, known, 100);
    expect(appended.entries.map((e) => e.kind)).toEqual(['duplicate', 'invalid', 'invalid', 'new', 'duplicate', 'new']);
    expect(appended.invalid).toBe(1);
    expect(appended.duplicates).toBe(2);
    expect(appended.newCount).toBe(2);
    expect(appended.entries[appended.entries.length - 1].end).toBe(fs.statSync(file).size);
  });

  it('rescans from the start when the file was rewritten, and leaves an incomplete last line', async () => {
    const file = path.join(tmp, 'items.jsonl');
    fs.writeFileSync(file, `${item('https://x/1', 'One', 'first')}\n{"id":"partial`);
    const res = await scanItems(file, 10_000, new Set(), 100);
    expect(res.start).toBe(0);
    expect(res.entries.map((e) => e.kind)).toEqual(['new']);
    expect(res.more).toBe(true);
    expect((await scanItems(path.join(tmp, 'missing.jsonl'), 0, new Set(), 10)).size).toBe(0);
  });
});

describe('teacher conversion', () => {
  it('parses chat and preference replies, skips and rejects invalid ones', () => {
    const chat = parseConversion({ pairs: [{ question: 'Q?', answer: 'A.' }, { question: '', answer: 'x' }] }, 'chat', 2)!;
    expect(chat.examples).toEqual([{ messages: [{ role: 'user', content: 'Q?' }, { role: 'assistant', content: 'A.' }] }]);
    expect(parseConversion({ pairs: [], skip: 'cookie banner' }, 'chat', 2)).toEqual({ examples: [], skipped: 'cookie banner' });
    expect(parseConversion({ pairs: [{ nope: 1 }] }, 'chat', 2)).toBeNull();
    const pref = parseConversion({ pairs: [{ prompt: 'P', chosen: 'good', rejected: 'bad' }, { prompt: 'P', chosen: 'same', rejected: 'same' }] }, 'preference', 3)!;
    expect(pref.examples).toEqual([{ prompt: 'P', chosen: 'good', rejected: 'bad' }]);
    expect(parseConversion({ pairs: [{ question: 'a', answer: 'b' }, { question: 'c', answer: 'd' }, { question: 'e', answer: 'f' }] }, 'chat', 2)!.examples).toHaveLength(2);
  });

  it('uses a ready-made example without calling the teacher, else asks with JSON format', async () => {
    const ollama = createFakeOllama(() => JSON.stringify({ pairs: [{ question: 'What is new?', answer: 'Everything.' }], skip: null }));
    const ctx = { description: 'news', exampleFormat: 'headline → summary', kind: 'chat' as const, pairs: 2 };
    const ready = normalizeRawItem({ url: 'hf', example: { question: 'Q', answer: 'A' } })!;
    expect((await convertItem(ollama, 'teacher', ready, ctx)).examples).toEqual([{ messages: [{ role: 'user', content: 'Q' }, { role: 'assistant', content: 'A' }] }]);
    expect(ollama.calls).toHaveLength(0);
    const raw = normalizeRawItem({ url: 'https://x/1', title: 'Headline', text: 'Article body', license: 'CC-BY-4.0' })!;
    const res = await convertItem(ollama, 'teacher', raw, ctx);
    expect(res.examples).toHaveLength(1);
    expect(ollama.calls).toHaveLength(1);
    const content = ollama.calls[0].messages[1].content;
    expect(content).toContain('Title: Headline');
    expect(content).toContain('License: CC-BY-4.0');
    expect(content).toContain('Article body');
    expect(content).toContain('headline → summary');
    expect(ollama.calls[0].format).toBeTruthy();
  });
});

describe('interpreters', () => {
  const baseOpts = (folder: string, runtime: 'python' | 'node', python: PrepareOptions['python']): PrepareOptions => ({
    folder,
    runtime,
    signal: new AbortController().signal,
    installTimeoutMs: 10_000,
    python,
    node: () => ({ file: process.execPath, args: [], env: {}, description: 'Node' }),
    uv: async () => null,
    onStep: () => {},
    onLog: () => {},
  });

  it('uses Node for node collectors, the folder venv or system Python for Python ones', async () => {
    expect((await prepareInterpreter(baseOpts(tmp, 'node', async () => null))).file).toBe(process.execPath);
    await expect(prepareInterpreter(baseOpts(tmp, 'python', async () => null))).rejects.toBeInstanceOf(CollectorRuntimeError);
    const system = { file: 'py', args: ['-3'], env: {}, description: 'Python 3.12' };
    expect(await prepareInterpreter(baseOpts(tmp, 'python', async () => system))).toBe(system);
    const venvPy = venvPythonPath(path.join(tmp, '.venv'));
    fs.mkdirSync(path.dirname(venvPy), { recursive: true });
    fs.writeFileSync(venvPy, '');
    expect((await prepareInterpreter(baseOpts(tmp, 'python', async () => system))).file).toBe(venvPy);
  });

  it('refuses to build a venv for requirements without Python or uv', async () => {
    fs.writeFileSync(path.join(tmp, 'requirements.txt'), 'feedparser\n');
    await expect(prepareInterpreter(baseOpts(tmp, 'python', async () => null))).rejects.toThrow(/was not found/);
  });
});

describe('collector persistence', () => {
  it('round-trips a stored collector and trims old run logs', async () => {
    const files = collectorFiles(path.join(tmp, 'collectors'));
    const now = Date.now();
    const collector: DataCollector = {
      id: 'col_0123456789ab',
      datasetId: 'ds_0123456789ab',
      description: 'd',
      status: 'idle',
      statusDetail: null,
      plan: { summary: 's', sources: [{ id: 's1', kind: 'rss', target: 'https://x/feed', why: 'w', estimatedItems: null, approved: true }], exampleFormat: 'f', risks: [] },
      urls: [],
      folder: tmp,
      runtime: 'node',
      entrypoint: 'collector.mjs',
      builderModel: 'b',
      teacherModel: 't',
      sessionId: 'sess_1',
      schedule: { everyHours: 6, nextRunAt: now + 1000 },
      maxItemsPerRun: 50,
      pairsPerItem: 3,
      runs: [],
      totalItems: 1,
      totalExamples: 2,
      createdAt: now,
      updatedAt: now,
      error: null,
    };
    for (let i = 0; i < 55; i++) {
      pushRun(collector, { id: `run_${i}`, trigger: 'manual', startedAt: i, endedAt: i, status: 'completed', newItems: 0, newExamples: 0, duplicates: 0, errors: [], logTail: Array.from({ length: 100 }, (_, n) => `line ${n}`).join('\n') });
    }
    expect(collector.runs).toHaveLength(50);
    expect(collector.runs[0].id).toBe('run_5');
    expect(collector.runs[0].logTail.split('\n')).toHaveLength(20);
    expect(collector.runs[49].logTail.split('\n')).toHaveLength(100);

    fs.mkdirSync(files.dir, { recursive: true });
    await saveCollector(files, { ...collector, engine: { ...initialEngineState(), processedBytes: 42, built: true } });
    fs.writeFileSync(path.join(files.dir, 'col_ffffffffffff.json'), '{"broken": true}');
    const loaded = loadCollectors(files);
    expect(loaded).toHaveLength(1);
    expect(loaded[0].engine.processedBytes).toBe(42);
    expect(loaded[0].schedule).toEqual({ everyHours: 6, nextRunAt: now + 1000 });
    expect(sanitizeStoredCollector({ ...loaded[0], status: 'weird', runtime: 'ruby' }, 'col_0123456789ab')!.status).toBe('idle');
    expect(sanitizeStoredCollector(loaded[0], 'col_other')).toBeNull();
  });

  it('line files append, read and cap', async () => {
    const file = path.join(tmp, 'x', 'seen.txt');
    await appendLines(file, ['a', 'b\r\n', '', 'c']);
    expect([...(await readLineSet(file))]).toEqual(['a', 'b', 'c']);
    await appendLines(file, ['d', 'e']);
    await capLineFile(file, 4, 2);
    expect(await readLines(file)).toEqual(['d', 'e']);
  });

  it('derives dataset names', () => {
    expect(datasetNameFrom('swedish news headlines with summaries, updated daily.')).toBe('Swedish news headlines with summaries, updated daily');
    expect(datasetNameFrom('\n  PostgreSQL questions and expert answers from public mailing lists and documentation pages')).toBe('PostgreSQL questions and expert answers from public mailing');
    expect(datasetNameFrom('...')).toBe('Collected data');
  });
});
