import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { GlobalSettings, TodoItem, ToolDisplay } from '../../src/shared/protocol';
import type { ToolContext } from '../../src/server/tools/types';
import {
  editFileTool,
  globTool,
  grepTool,
  listDirectoryTool,
  readFileTool,
  writeFileTool,
} from '../../src/server/tools/fs';

const SETTINGS: GlobalSettings = {
  ollamaUrl: 'http://127.0.0.1:11434',
  defaultChatModel: null,
  defaultCodeModel: null,
  defaultEffort: 'medium',
  defaultContextWindow: 32768,
  defaultPermissionMode: 'default',
  keepAlive: '30m',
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

let ws: string;

function makeCtx(overrides: Partial<ToolContext> = {}): ToolContext {
  return {
    sessionId: 'sess-fs',
    workspace: ws,
    signal: new AbortController().signal,
    settings: SETTINGS,
    onOutput() {},
    askUser: async () => '',
    setTodos(_todos: TodoItem[]) {},
    maxOutputChars: 40000,
    ...overrides,
  };
}

function write(rel: string, content: string | Buffer): string {
  const abs = path.join(ws, rel);
  fs.mkdirSync(path.dirname(abs), { recursive: true });
  fs.writeFileSync(abs, content);
  return abs;
}

function read(rel: string): string {
  return fs.readFileSync(path.join(ws, rel), 'utf8');
}

beforeEach(() => {
  ws = fs.realpathSync.native(fs.mkdtempSync(path.join(os.tmpdir(), 'lc-fs-')));
});
afterEach(() => {
  fs.rmSync(ws, { recursive: true, force: true });
});

describe('read_file', () => {
  it('returns numbered lines and pages with offset/limit', async () => {
    write('five.txt', 'l1\nl2\nl3\nl4\nl5\n');
    const full = await readFileTool.execute({ path: 'five.txt' }, makeCtx());
    expect(full.content).toBe('     1\tl1\n     2\tl2\n     3\tl3\n     4\tl4\n     5\tl5');
    expect(full.display).toEqual({ kind: 'read', path: 'five.txt', startLine: 1, endLine: 5, totalLines: 5 });

    const page = await readFileTool.execute({ path: 'five.txt', offset: 2, limit: 2 }, makeCtx());
    expect(page.content).toBe('     2\tl2\n     3\tl3\n\n(showing lines 2-3 of 5 — use offset=4 to read more)');
    const tail = await readFileTool.execute({ path: 'five.txt', offset: 4 }, makeCtx());
    expect(tail.content).toBe('     4\tl4\n     5\tl5\n\n(showing lines 4-5 of 5 — use offset/limit to read a specific part)');
    expect(page.display).toEqual({ kind: 'read', path: 'five.txt', startLine: 2, endLine: 3, totalLines: 5 });

    const past = await readFileTool.execute({ path: 'five.txt', offset: 9 }, makeCtx());
    expect(past.isError).toBe(true);
    expect(past.content).toContain('past the end');
  });

  it('strips CRLF and BOM, truncates very long lines, handles empty files', async () => {
    write('crlf.txt', '﻿first\r\nsecond\r\n');
    const crlf = await readFileTool.execute({ path: 'crlf.txt' }, makeCtx());
    expect(crlf.content).toBe('     1\tfirst\n     2\tsecond');

    write('long.txt', 'x'.repeat(3000) + '\nshort\n');
    const long = await readFileTool.execute({ path: 'long.txt' }, makeCtx());
    expect(long.content).toContain('[line truncated: 3000 characters]');
    expect(long.content).toContain('     2\tshort');

    write('empty.txt', '');
    const empty = await readFileTool.execute({ path: 'empty.txt' }, makeCtx());
    expect(empty.content).toBe('(file is empty)');
    expect(empty.isError).toBeFalsy();
  });

  it('refuses binary files and directories', async () => {
    write('bin.dat', Buffer.from([1, 2, 0, 3, 4]));
    const bin = await readFileTool.execute({ path: 'bin.dat' }, makeCtx());
    expect(bin.isError).toBe(true);
    expect(bin.content).toContain('binary');

    fs.mkdirSync(path.join(ws, 'folder'));
    const dir = await readFileTool.execute({ path: 'folder' }, makeCtx());
    expect(dir.isError).toBe(true);
    expect(dir.content).toContain('list_directory');
  });

  it('suggests similar paths for missing files', async () => {
    write('src/utils.ts', 'export {}\n');
    const sibling = await readFileTool.execute({ path: 'src/util.ts' }, makeCtx());
    expect(sibling.isError).toBe(true);
    expect(sibling.content).toContain('file not found: src/util.ts');
    expect(sibling.content).toContain('Did you mean:');
    expect(sibling.content).toContain('src/utils.ts');

    const elsewhere = await readFileTool.execute({ path: 'lib/utils.ts' }, makeCtx());
    expect(elsewhere.content).toContain('does not exist either');
    expect(elsewhere.content).toContain('src/utils.ts');
  });

  it('stops at the output budget and reports the shown range', async () => {
    write('big.txt', Array.from({ length: 3000 }, (_, i) => `line ${i + 1} ${'y'.repeat(40)}`).join('\n'));
    const r = await readFileTool.execute({ path: 'big.txt' }, makeCtx({ maxOutputChars: 5000 }));
    expect(r.content.length).toBeLessThanOrEqual(5000);
    expect(r.content).toMatch(/\(showing lines 1-(\d+) of 3000 — use offset=(\d+) to read more\)/);
    const [, last, next] = /lines 1-(\d+) of 3000 — use offset=(\d+)/.exec(r.content)!;
    expect(Number(next)).toBe(Number(last) + 1);
  });
});

describe('write_file', () => {
  it('creates files (and parent directories) and counts lines', async () => {
    const r = await writeFileTool.execute({ path: 'deep/nested/new.txt', content: 'a\nb\nc\n' }, makeCtx());
    expect(r.content).toBe('Created deep/nested/new.txt (3 lines)');
    expect(read('deep/nested/new.txt')).toBe('a\nb\nc\n');
    const display = r.display as Extract<ToolDisplay, { kind: 'diff' }>;
    expect(display).toMatchObject({ kind: 'diff', path: 'deep/nested/new.txt', added: 3, removed: 0, created: true });
    expect(display.diff).toContain('+a');
  });

  it('updates files with +/- counts and preserves CRLF and BOM', async () => {
    write('u.txt', 'a\nb\nc\n');
    const r = await writeFileTool.execute({ path: 'u.txt', content: 'a\nB\nc\nd\n' }, makeCtx());
    expect(r.content).toBe('Updated u.txt (+2 −1 lines)');
    expect(r.display).toMatchObject({ kind: 'diff', added: 2, removed: 1, created: false });

    write('win.txt', '﻿one\r\ntwo\r\n');
    await writeFileTool.execute({ path: 'win.txt', content: 'one\ntwo\nthree\n' }, makeCtx());
    const bytes = fs.readFileSync(path.join(ws, 'win.txt'));
    expect([...bytes.subarray(0, 3)]).toEqual([0xef, 0xbb, 0xbf]);
    expect(bytes.subarray(3).toString('utf8')).toBe('one\r\ntwo\r\nthree\r\n');
  });

  it('reports unchanged content and previews without writing', async () => {
    write('same.txt', 'x\n');
    const same = await writeFileTool.execute({ path: 'same.txt', content: 'x\n' }, makeCtx());
    expect(same.content).toContain('No changes');

    const preview = await writeFileTool.preview!({ path: 'same.txt', content: 'y\n' }, makeCtx());
    expect(preview).toMatchObject({ kind: 'diff', added: 1, removed: 1 });
    expect(read('same.txt')).toBe('x\n');
  });

  it('refuses to write to a directory', async () => {
    fs.mkdirSync(path.join(ws, 'adir'));
    const r = await writeFileTool.execute({ path: 'adir', content: 'x' }, makeCtx());
    expect(r.isError).toBe(true);
  });
});

describe('edit_file', () => {
  it('replaces a unique match and shows the edited region', async () => {
    write('app.js', 'const a = 1;\nconst port = 3000;\nconst b = 2;\n');
    const r = await editFileTool.execute(
      { path: 'app.js', old_string: 'const port = 3000;', new_string: 'const port = process.env.PORT || 3000;' },
      makeCtx(),
    );
    expect(r.isError).toBeFalsy();
    expect(read('app.js')).toBe('const a = 1;\nconst port = process.env.PORT || 3000;\nconst b = 2;\n');
    expect(r.content).toContain('Edited app.js: replaced 1 occurrence (+1 −1 lines).');
    expect(r.content).toContain('     2\tconst port = process.env.PORT || 3000;');
    expect(r.display).toMatchObject({ kind: 'diff', path: 'app.js', added: 1, removed: 1, created: false });
  });

  it('inserts replacement text literally (no $& expansion)', async () => {
    write('d.js', 'x = 1\n');
    await editFileTool.execute({ path: 'd.js', old_string: 'x = 1', new_string: 'x = "$&$1"' }, makeCtx());
    expect(read('d.js')).toBe('x = "$&$1"\n');
  });

  it('reports not found with the most similar region', async () => {
    write(
      'calc.js',
      ['// header', '', 'function calculateTotal(items) {', '  let sum = 0;', '  for (const i of items) sum += i.price;', '  return sum;', '}', ''].join(
        '\n',
      ),
    );
    const r = await editFileTool.execute(
      { path: 'calc.js', old_string: 'function calculateTotals(item) {\n  let total = 0;', new_string: 'x' },
      makeCtx(),
    );
    expect(r.isError).toBe(true);
    expect(r.content).toContain('old_string was not found in calc.js');
    expect(r.content).toContain('most similar region is around line 3');
    expect(r.content).toContain('     3\tfunction calculateTotal(items) {');
  });

  it('rejects multiple matches unless replace_all is set', async () => {
    write('m.txt', 'foo\nbar\nfoo\n');
    const multi = await editFileTool.execute({ path: 'm.txt', old_string: 'foo', new_string: 'baz' }, makeCtx());
    expect(multi.isError).toBe(true);
    expect(multi.content).toContain('found 2 matches');
    expect(multi.content).toContain('lines 1, 3');
    expect(read('m.txt')).toBe('foo\nbar\nfoo\n');

    const all = await editFileTool.execute({ path: 'm.txt', old_string: 'foo', new_string: 'baz', replace_all: true }, makeCtx());
    expect(all.content).toContain('replaced 2 occurrences');
    expect(read('m.txt')).toBe('baz\nbar\nbaz\n');
  });

  it('matches LF old_string in a CRLF file and keeps CRLF line endings', async () => {
    write('crlf.txt', 'line one\r\nline two\r\nline three\r\n');
    const r = await editFileTool.execute(
      { path: 'crlf.txt', old_string: 'line one\nline two', new_string: 'line 1\nline 2\nline 2b' },
      makeCtx(),
    );
    expect(r.isError).toBeFalsy();
    expect(read('crlf.txt')).toBe('line 1\r\nline 2\r\nline 2b\r\nline three\r\n');
  });

  it('keeps the BOM of an edited file', async () => {
    write('bom.txt', '﻿hello\n');
    await editFileTool.execute({ path: 'bom.txt', old_string: 'hello', new_string: 'hi' }, makeCtx());
    const bytes = fs.readFileSync(path.join(ws, 'bom.txt'));
    expect([...bytes.subarray(0, 3)]).toEqual([0xef, 0xbb, 0xbf]);
    expect(bytes.subarray(3).toString('utf8')).toBe('hi\n');
  });

  it('falls back to trailing-whitespace-insensitive matching', async () => {
    write('ws.js', 'const a = 1;   \nconst b = 2;\nconst c = 3;\n');
    const r = await editFileTool.execute(
      { path: 'ws.js', old_string: 'const a = 1;\nconst b = 2;', new_string: 'const a = 10;\nconst b = 20;' },
      makeCtx(),
    );
    expect(r.isError).toBeFalsy();
    expect(r.content).toContain('trailing whitespace');
    expect(read('ws.js')).toBe('const a = 10;\nconst b = 20;\nconst c = 3;\n');
  });

  it('falls back to indentation-insensitive matching and re-indents new_string', async () => {
    write('indent.js', 'function a() {\n    if (x) {\n        doThing();\n    }\n}\n');
    const r = await editFileTool.execute(
      {
        path: 'indent.js',
        old_string: 'if (x) {\n    doThing();\n}',
        new_string: 'if (x) {\n    doThing();\n    doOther();\n}',
      },
      makeCtx(),
    );
    expect(r.isError).toBeFalsy();
    expect(r.content).toContain('ignoring indentation');
    expect(read('indent.js')).toBe('function a() {\n    if (x) {\n        doThing();\n        doOther();\n    }\n}\n');
  });

  it('removes read_file line-number prefixes from old_string', async () => {
    write('n.txt', 'alpha\nbeta\n');
    const r = await editFileTool.execute(
      { path: 'n.txt', old_string: '     1\talpha\n     2\tbeta', new_string: '     1\talpha\n     2\tgamma' },
      makeCtx(),
    );
    expect(r.isError).toBeFalsy();
    expect(read('n.txt')).toBe('alpha\ngamma\n');
    expect(r.content).toContain('line-number prefixes');
  });

  it('creates a file with an empty old_string and refuses it for non-empty files', async () => {
    const created = await editFileTool.execute({ path: 'brand/new.md', old_string: '', new_string: '# Title\nbody\n' }, makeCtx());
    expect(created.content).toBe('Created brand/new.md (2 lines)');
    expect(read('brand/new.md')).toBe('# Title\nbody\n');
    expect(created.display).toMatchObject({ kind: 'diff', created: true, added: 2 });

    const refused = await editFileTool.execute({ path: 'brand/new.md', old_string: '', new_string: 'x' }, makeCtx());
    expect(refused.isError).toBe(true);
    expect(refused.content).toContain('already has content');
  });

  it('rejects identical strings and missing files', async () => {
    write('s.txt', 'abc\n');
    const same = await editFileTool.execute({ path: 's.txt', old_string: 'abc', new_string: 'abc' }, makeCtx());
    expect(same.isError).toBe(true);
    expect(same.content).toContain('identical');
    const missing = await editFileTool.execute({ path: 'nope.txt', old_string: 'a', new_string: 'b' }, makeCtx());
    expect(missing.isError).toBe(true);
    expect(missing.content).toContain('file not found');
  });

  it('previews the diff without modifying the file', async () => {
    write('p.txt', 'one\ntwo\n');
    const preview = await editFileTool.preview!({ path: 'p.txt', old_string: 'two', new_string: 'three' }, makeCtx());
    expect(preview).toMatchObject({ kind: 'diff', path: 'p.txt', added: 1, removed: 1 });
    expect((preview as Extract<ToolDisplay, { kind: 'diff' }>).diff).toContain('+three');
    expect(read('p.txt')).toBe('one\ntwo\n');
    expect(await editFileTool.preview!({ path: 'p.txt', old_string: 'zzz', new_string: 'x' }, makeCtx())).toBeNull();
  });
});

describe('list_directory', () => {
  beforeEach(() => {
    write('src/index.ts', 'export {}\n');
    write('src/lib/util.ts', 'export {}\n');
    write('src/lib/deep/x.ts', 'export {}\n');
    write('node_modules/pkg/index.js', '');
    write('.git/HEAD', 'ref: refs/heads/main\n');
    write('README.md', '# readme\n');
    write('b.txt', 'b\n');
  });

  it('lists a tree with dirs first, ignored dirs not expanded, and item counts at the depth limit', async () => {
    const r = await listDirectoryTool.execute({}, makeCtx());
    const lines = r.content.split('\n');
    expect(lines).toContain('src/');
    expect(lines).toContain('  lib/ (2 items)');
    expect(lines).toContain('  index.ts');
    expect(lines).toContain('node_modules/ (ignored)');
    expect(lines).toContain('.git/ (ignored)');
    expect(lines).toContain('README.md');
    expect(r.content).not.toContain('pkg');
    expect(r.content).not.toContain('HEAD');
    expect(lines.indexOf('src/')).toBeLessThan(lines.indexOf('README.md'));
    expect(r.display).toMatchObject({ kind: 'list', path: '.', truncated: false });
  });

  it('respects depth', async () => {
    const shallow = await listDirectoryTool.execute({ depth: 1 }, makeCtx());
    expect(shallow.content.split('\n')).toContain('src/ (2 items)');
    expect(shallow.content).not.toContain('index.ts');
    const deep = await listDirectoryTool.execute({ path: 'src', depth: 5 }, makeCtx());
    expect(deep.content).toContain('    x.ts');
  });

  it('caps the number of entries', async () => {
    for (let i = 0; i < 450; i++) write(`many/file${String(i).padStart(3, '0')}.txt`, '');
    const r = await listDirectoryTool.execute({ path: 'many' }, makeCtx());
    expect(r.content).toContain('listing truncated at 400 entries');
    expect(r.display).toMatchObject({ kind: 'list', count: 400, truncated: true });
  });

  it('reports missing directories and files', async () => {
    const missing = await listDirectoryTool.execute({ path: 'srcc' }, makeCtx());
    expect(missing.isError).toBe(true);
    expect(missing.content).toContain('src/');
    const file = await listDirectoryTool.execute({ path: 'b.txt' }, makeCtx());
    expect(file.isError).toBe(true);
    expect(file.content).toContain('read_file');
  });
});

describe('glob', () => {
  beforeEach(() => {
    write('src/index.ts', '');
    write('src/lib/util.ts', '');
    write('src/lib/deep/x.ts', '');
    write('node_modules/pkg/index.ts', '');
    write('README.md', '');
    const now = Date.now() / 1000;
    fs.utimesSync(path.join(ws, 'src/index.ts'), now - 300, now - 300);
    fs.utimesSync(path.join(ws, 'src/lib/util.ts'), now - 200, now - 200);
    fs.utimesSync(path.join(ws, 'src/lib/deep/x.ts'), now - 100, now - 100);
  });

  it('finds files recursively, newest first, skipping ignored dirs', async () => {
    const r = await globTool.execute({ pattern: '**/*.ts' }, makeCtx());
    expect(r.content.split('\n')).toEqual(['src/lib/deep/x.ts', 'src/lib/util.ts', 'src/index.ts']);
    expect(r.display).toEqual({ kind: 'list', path: '**/*.ts', count: 3, truncated: false });
  });

  it('searches within path and with absolute patterns', async () => {
    const inLib = await globTool.execute({ pattern: '*.ts', path: 'src/lib' }, makeCtx());
    expect(inLib.content).toBe('src/lib/util.ts');
    const absolute = await globTool.execute({ pattern: `${path.join(ws, 'src').replace(/\\/g, '/')}/**/*.ts` }, makeCtx());
    expect(absolute.content.split('\n')).toHaveLength(3);
  });

  it('retries top-level patterns recursively and reports no matches', async () => {
    const retried = await globTool.execute({ pattern: '*.ts' }, makeCtx());
    expect(retried.content).toContain('**/*.ts');
    expect(retried.content).toContain('src/index.ts');
    const top = await globTool.execute({ pattern: '*.md' }, makeCtx());
    expect(top.content).toBe('README.md');
    const none = await globTool.execute({ pattern: '**/*.py' }, makeCtx());
    expect(none.content).toBe('No files match "**/*.py" in ..');
    expect(none.isError).toBeFalsy();
  });

  it('includes an ignored directory when the pattern names it', async () => {
    const r = await globTool.execute({ pattern: 'node_modules/**/*.ts' }, makeCtx());
    expect(r.content).toBe('node_modules/pkg/index.ts');
  });
});

describe('grep', () => {
  beforeEach(() => {
    write('src/a.ts', 'const x = 1;\n// TODO fix this\nconst y = 2;\nconst z = 3;\n');
    write('src/b.ts', 'export function foo(a) {}\n// todo lowercase\n// TODO second\n');
    write('docs/readme.md', 'TODO in docs\n');
    write('node_modules/lib/index.ts', '// TODO ignored\n');
    write('image.bin', Buffer.concat([Buffer.from('TODO'), Buffer.from([0, 1, 2])]));
  });

  it('lists matching files by default', async () => {
    const r = await grepTool.execute({ pattern: 'TODO' }, makeCtx());
    expect(r.content).toBe('Found 3 files matching /TODO/:\ndocs/readme.md\nsrc/a.ts\nsrc/b.ts');
    expect(r.display).toMatchObject({ kind: 'search', pattern: 'TODO', matches: 3, files: 3, truncated: false });
  });

  it('shows content with line numbers and context', async () => {
    const r = await grepTool.execute({ pattern: 'TODO', path: 'src/a.ts', output_mode: 'content', context: 1 }, makeCtx());
    expect(r.content).toBe(
      'Found 1 match in 1 file:\nsrc/a.ts-1- const x = 1;\nsrc/a.ts:2: // TODO fix this\nsrc/a.ts-3- const y = 2;',
    );
    const multi = await grepTool.execute({ pattern: 'TODO', output_mode: 'content', context: 1 }, makeCtx());
    expect(multi.content).toContain('\n--\n');
  });

  it('counts matches, filters by glob and supports case-insensitive search', async () => {
    const count = await grepTool.execute({ pattern: 'todo', case_insensitive: true, output_mode: 'count' }, makeCtx());
    expect(count.content).toContain('src/b.ts: 2');
    expect(count.content).toContain('Found 4 matches in 3 files');
    const onlyMd = await grepTool.execute({ pattern: 'TODO', glob: '*.md' }, makeCtx());
    expect(onlyMd.content).toBe('Found 1 file matching /TODO/:\ndocs/readme.md');
    const inline = await grepTool.execute({ pattern: '(?i)todo lowercase|todo SECOND', output_mode: 'content' }, makeCtx());
    expect(inline.content).toContain('src/b.ts:2:');
    expect(inline.content).toContain('src/b.ts:3:');
  });

  it('falls back to a literal search for invalid regexes', async () => {
    const literal = await grepTool.execute({ pattern: 'foo(a', output_mode: 'content' }, makeCtx());
    expect(literal.isError).toBeFalsy();
    expect(literal.content).toContain('searched as literal text');
    expect(literal.content).toContain('src/b.ts:1: export function foo(a) {}');
    const invalid = await grepTool.execute({ pattern: 'nothing[here' }, makeCtx());
    expect(invalid.isError).toBe(true);
    expect(invalid.content).toContain('invalid regular expression');
  });

  it('limits results with max_results', async () => {
    const r = await grepTool.execute({ pattern: 'const', output_mode: 'content', max_results: 2 }, makeCtx());
    expect(r.content).toContain('src/a.ts:1:');
    expect(r.content).toContain('src/a.ts:3:');
    expect(r.content).not.toContain('src/a.ts:4:');
    expect(r.content).toContain('Results limited to max_results=2');
    expect(r.display).toMatchObject({ truncated: true, matches: 2 });
  });

  it('reports no matches and validates output_mode', async () => {
    const none = await grepTool.execute({ pattern: 'nonexistent_symbol_42' }, makeCtx());
    expect(none.isError).toBeFalsy();
    expect(none.content).toBe('No matches for /nonexistent_symbol_42/ in ..');
    const bad = await grepTool.execute({ pattern: 'x', output_mode: 'lines-and-stuff' }, makeCtx());
    expect(bad.isError).toBe(true);
  });
});

describe('syntax feedback after a write (SPEC-PHASE3.md §20.3)', () => {
  it('tells the model at once when a JavaScript or JSON file it wrote does not parse', async () => {
    const broken = await writeFileTool.execute({ path: 'app.mjs', content: 'export function f() {\n  return 1;\n' }, makeCtx());
    expect(broken.isError).toBeFalsy();
    expect(broken.content).toMatch(/^Created app\.mjs \(\d+ lines\)\n\nSyntax check FAILED/);
    expect(broken.content).toContain('Fix this before you continue');

    const fixed = await editFileTool.execute({ path: 'app.mjs', old_string: '  return 1;\n', new_string: '  return 1;\n}\n' }, makeCtx());
    expect(fixed.content).not.toContain('Syntax check FAILED');

    const json = await writeFileTool.execute({ path: 'config.json', content: '{ "a": 1, }' }, makeCtx());
    expect(json.content).toContain('Syntax check FAILED');
    const okJson = await writeFileTool.execute({ path: 'config.json', content: '{ "a": 1 }' }, makeCtx());
    expect(okJson.content).not.toContain('Syntax check');
    // files without a checker get no note
    const md = await writeFileTool.execute({ path: 'README.md', content: '# Hi {' }, makeCtx());
    expect(md.content).toBe('Created README.md (1 lines)');
  }, 60_000);
});
