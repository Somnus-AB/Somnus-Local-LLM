import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { isInside, resolveInWorkspace, splitAbsoluteGlob, toDisplayPath } from '../../src/server/tools/paths';

const IS_WIN = process.platform === 'win32';

describe('isInside', () => {
  it('handles win32 paths case-insensitively without prefix false positives', () => {
    expect(isInside('C:\\foo', 'C:\\foo\\bar', 'win32')).toBe(true);
    expect(isInside('C:\\foo', 'c:/FOO/bar/baz.txt', 'win32')).toBe(true);
    expect(isInside('C:\\Foo', 'C:\\foo', 'win32')).toBe(true);
    expect(isInside('C:\\foo\\', 'C:\\foo\\x', 'win32')).toBe(true);
    expect(isInside('C:\\', 'C:\\anything\\else', 'win32')).toBe(true);
    expect(isInside('C:\\foo', 'C:\\foobar', 'win32')).toBe(false);
    expect(isInside('C:\\foo', 'C:\\foobar\\x', 'win32')).toBe(false);
    expect(isInside('C:\\foo', 'D:\\foo\\bar', 'win32')).toBe(false);
    expect(isInside('C:\\foo', 'C:\\foo\\..\\bar', 'win32')).toBe(false);
    expect(isInside('C:\\foo', 'C:\\', 'win32')).toBe(false);
  });

  it('is case-sensitive on posix and avoids prefix false positives', () => {
    expect(isInside('/a/b', '/a/b/c', 'linux')).toBe(true);
    expect(isInside('/a/b', '/a/b', 'linux')).toBe(true);
    expect(isInside('/a/b', '/a/bc', 'linux')).toBe(false);
    expect(isInside('/a/b', '/a/B/c', 'linux')).toBe(false);
    expect(isInside('/', '/etc/passwd', 'linux')).toBe(true);
    expect(isInside('/a/b', '/a/b/../c', 'linux')).toBe(false);
  });

  it('returns false for empty inputs', () => {
    expect(isInside('', '/x')).toBe(false);
    expect(isInside('/x', '')).toBe(false);
  });
});

describe('resolveInWorkspace / toDisplayPath', () => {
  let ws: string;
  beforeAll(() => {
    ws = fs.realpathSync.native(fs.mkdtempSync(path.join(os.tmpdir(), 'lc-paths-')));
    fs.mkdirSync(path.join(ws, 'lc_unique_dir_7f3a'), { recursive: true });
  });
  afterAll(() => fs.rmSync(ws, { recursive: true, force: true }));

  it('resolves relative, absolute, quoted, home and empty paths', () => {
    expect(resolveInWorkspace(ws, 'src/a.ts')).toBe(path.join(ws, 'src', 'a.ts'));
    expect(resolveInWorkspace(ws, './src/../b.ts')).toBe(path.join(ws, 'b.ts'));
    const abs = path.join(os.tmpdir(), 'elsewhere.txt');
    expect(resolveInWorkspace(ws, abs)).toBe(abs);
    expect(resolveInWorkspace(ws, '"src/with space.ts"')).toBe(path.join(ws, 'src', 'with space.ts'));
    expect(resolveInWorkspace(ws, '~')).toBe(os.homedir());
    expect(resolveInWorkspace(ws, '~/notes.md')).toBe(path.join(os.homedir(), 'notes.md'));
    expect(resolveInWorkspace(ws, '')).toBe(path.resolve(ws));
    expect(resolveInWorkspace(ws, '.')).toBe(path.resolve(ws));
  });

  it.runIf(IS_WIN)('maps Git-Bash style and root-relative paths on Windows', () => {
    expect(resolveInWorkspace(ws, '/c/Windows')).toBe('C:\\Windows');
    // "/lc_unique_dir_7f3a/x.ts" does not exist on the drive root but its parent exists in the workspace
    expect(resolveInWorkspace(ws, '/lc_unique_dir_7f3a/x.ts')).toBe(path.join(ws, 'lc_unique_dir_7f3a', 'x.ts'));
    expect(resolveInWorkspace(ws, 'src\\win\\style.ts')).toBe(path.join(ws, 'src', 'win', 'style.ts'));
  });

  it('shows workspace-relative forward-slash paths inside, absolute outside', () => {
    expect(toDisplayPath(ws, path.join(ws, 'src', 'a.ts'))).toBe('src/a.ts');
    expect(toDisplayPath(ws, ws)).toBe('.');
    expect(toDisplayPath(ws, 'relative/file.txt')).toBe('relative/file.txt');
    const outside = path.resolve(ws, '..', 'other', 'x.txt');
    expect(toDisplayPath(ws, outside)).toBe(outside);
    // a sibling that merely shares the prefix is outside
    expect(toDisplayPath(ws, ws + 'suffix')).toBe(path.resolve(ws + 'suffix'));
  });

  it.runIf(IS_WIN)('compares workspace paths case-insensitively on Windows', () => {
    expect(toDisplayPath(ws.toUpperCase(), path.join(ws, 'Src', 'A.ts'))).toBe('Src/A.ts');
  });
});

describe('splitAbsoluteGlob', () => {
  it('splits the static base from the glob part', () => {
    expect(splitAbsoluteGlob('C:/proj/src/**/*.ts')).toEqual({ base: 'C:/proj/src', pattern: '**/*.ts' });
    expect(splitAbsoluteGlob('C:/*.txt')).toEqual({ base: 'C:/', pattern: '*.txt' });
    expect(splitAbsoluteGlob('/abs/x/*.js')).toEqual({ base: '/abs/x', pattern: '*.js' });
    expect(splitAbsoluteGlob('/abs/x/file.js')).toEqual({ base: '/abs/x', pattern: 'file.js' });
    expect(splitAbsoluteGlob('src/**/*.ts')).toBeNull();
  });
});
