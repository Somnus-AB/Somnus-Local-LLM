import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { HttpError } from '../../src/server/security';
import {
  SuggestIndex,
  browseDirectory,
  rankSuggestions,
  scanWorkspace,
  type IndexedEntry,
} from '../../src/server/routes/fs';

let tmp: string;

beforeEach(() => {
  tmp = fs.realpathSync.native(fs.mkdtempSync(path.join(os.tmpdir(), 'lc-fs-')));
});

afterEach(() => {
  fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 });
});

function write(rel: string, content = ''): void {
  const full = path.join(tmp, rel);
  fs.mkdirSync(path.dirname(full), { recursive: true });
  fs.writeFileSync(full, content);
}

function entry(p: string, isDirectory = false): IndexedEntry {
  const lower = p.toLowerCase();
  return {
    path: p,
    lower,
    baseLower: lower.slice(lower.lastIndexOf('/') + 1),
    isDirectory,
    depth: p.split('/').length - 1,
  };
}

describe('rankSuggestions', () => {
  const entries = [
    entry('src', true),
    entry('src/app.ts'),
    entry('src/components', true),
    entry('src/components/AppHeader.tsx'),
    entry('src/utils/app-helpers.ts'),
    entry('docs/application.md'),
    entry('a/p/p/t/s.txt'),
    entry('package.json'),
    entry('My Docs', true),
  ];

  it('prefers exact and basename matches', () => {
    expect(rankSuggestions(entries, 'app.ts')[0].path).toBe('src/app.ts');
    expect(rankSuggestions(entries, '@src/app')[0].path).toBe('src/app.ts');
    expect(rankSuggestions(entries, 'src\\app')[0].path).toBe('src/app.ts');
    expect(rankSuggestions(entries, 'package.json')[0]).toEqual({ path: 'package.json', isDirectory: false });
    expect(rankSuggestions(entries, 'components')[0]).toEqual({ path: 'src/components', isDirectory: true });
  });

  it('falls back to fuzzy subsequence matching', () => {
    const paths = rankSuggestions(entries, 'aphdr').map((s) => s.path);
    expect(paths).toContain('src/components/AppHeader.tsx');
    expect(rankSuggestions(entries, 'zzzz')).toEqual([]);
  });

  it('shows the shallowest entries (folders first) for an empty query and caps results', () => {
    const top = rankSuggestions(entries, '').map((s) => s.path);
    expect(top.slice(0, 3)).toEqual(['My Docs', 'src', 'package.json']);
    const many = Array.from({ length: 500 }, (_, i) => entry(`file${i}.txt`));
    expect(rankSuggestions(many, 'file')).toHaveLength(50);
    expect(rankSuggestions(many, '')).toHaveLength(50);
  });
});

describe('scanWorkspace', () => {
  it('lists files and folders while skipping ignored directories', async () => {
    write('src/a.ts');
    write('src/nested/b.ts');
    write('.env');
    write('node_modules/pkg/index.js');
    write('packages/app/node_modules/dep/index.js');
    write('.git/HEAD');
    write('dist/bundle.js');
    write('__pycache__/x.pyc');
    const idx = await scanWorkspace(tmp);
    const paths = idx.entries.map((e) => e.path).sort();
    expect(paths).toEqual(['.env', 'packages', 'packages/app', 'src', 'src/a.ts', 'src/nested', 'src/nested/b.ts']);
    expect(idx.entries.find((e) => e.path === 'src/nested')?.isDirectory).toBe(true);
    expect(idx.truncated).toBe(false);
  });

  it('stops at the entry cap', async () => {
    for (let i = 0; i < 120; i++) write(`many/f${i}.txt`);
    const idx = await scanWorkspace(tmp, { maxEntries: 50 });
    expect(idx.entries).toHaveLength(50);
    expect(idx.truncated).toBe(true);
  });

  it('caches per workspace for the TTL', async () => {
    write('one.txt');
    const cached = new SuggestIndex(60_000);
    const first = await cached.get(tmp);
    write('two.txt');
    expect(await cached.get(tmp)).toBe(first);
    const fresh = new SuggestIndex(0);
    await fresh.get(tmp);
    await new Promise((r) => setTimeout(r, 5));
    const rescanned = await fresh.get(tmp);
    expect(rescanned.entries.map((e) => e.path).sort()).toEqual(['one.txt', 'two.txt']);
  });
});

describe('browseDirectory', () => {
  it('lists sub-directories only, sorted, with a parent', async () => {
    write('b-dir/x.txt');
    write('A-dir/y.txt');
    write('file.txt');
    const result = await browseDirectory(tmp);
    expect(result.path).toBe(tmp);
    expect(result.parent).toBe(path.dirname(tmp));
    expect(result.entries).toEqual([
      { name: 'A-dir', path: path.join(tmp, 'A-dir'), isDirectory: true },
      { name: 'b-dir', path: path.join(tmp, 'b-dir'), isDirectory: true },
    ]);
    expect(result.home).toBe(os.homedir());
    expect(result.roots.length).toBeGreaterThan(0);
  });

  it('lists roots for "" and home for undefined', async () => {
    const roots = await browseDirectory('');
    expect(roots.path).toBe('');
    expect(roots.parent).toBeNull();
    expect(roots.entries.map((e) => e.path)).toEqual(roots.roots);
    if (process.platform === 'win32') expect(roots.roots.some((r) => /^[A-Z]:\\$/.test(r))).toBe(true);
    const home = await browseDirectory(undefined);
    expect(home.path).toBe(os.homedir());
  });

  it('reports missing folders and files', async () => {
    write('file.txt');
    await expect(browseDirectory(path.join(tmp, 'missing'))).rejects.toMatchObject({ status: 404 });
    await expect(browseDirectory(path.join(tmp, 'file.txt'))).rejects.toBeInstanceOf(HttpError);
  });
});
