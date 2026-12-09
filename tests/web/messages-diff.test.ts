import { describe, expect, it } from 'vitest';
import { createTwoFilesPatch } from 'diff';
import { pairChangedRows, parseUnifiedDiff, type DiffRow } from '../../src/web/components/messages/diffParse';

describe('parseUnifiedDiff', () => {
  it('parses a createTwoFilesPatch diff with line numbers and counts', () => {
    const patch = createTwoFilesPatch('a.ts', 'a.ts', 'one\ntwo\nthree\n', 'one\nTWO\nthree\nfour\n');
    const parsed = parseUnifiedDiff(patch);
    expect(parsed.added).toBe(2);
    expect(parsed.removed).toBe(1);
    expect(parsed.hunks).toHaveLength(1);
    expect(parsed.hunks[0].rows).toEqual<DiffRow[]>([
      { type: 'context', oldLine: 1, newLine: 1, text: 'one' },
      { type: 'del', oldLine: 2, newLine: null, text: 'two' },
      { type: 'add', oldLine: null, newLine: 2, text: 'TWO' },
      { type: 'context', oldLine: 3, newLine: 3, text: 'three' },
      { type: 'add', oldLine: null, newLine: 4, text: 'four' },
    ]);
  });

  it('does not mistake removed lines starting with "--" for headers', () => {
    const patch = createTwoFilesPatch('q.sql', 'q.sql', 'a\n-- comment\n++ plus\nb\n', 'a\nb\n');
    const parsed = parseUnifiedDiff(patch);
    expect(parsed.removed).toBe(2);
    expect(parsed.added).toBe(0);
    const dels = parsed.hunks[0].rows.filter((r) => r.type === 'del').map((r) => r.text);
    expect(dels).toEqual(['-- comment', '++ plus']);
  });

  it('numbers a newly created file from line 1', () => {
    const parsed = parseUnifiedDiff(createTwoFilesPatch('x.js', 'x.js', '', 'hello\nworld\n'));
    expect(parsed.hunks[0].oldStart).toBe(0);
    expect(parsed.hunks[0].rows.map((r) => [r.type, r.newLine])).toEqual([
      ['add', 1],
      ['add', 2],
    ]);
  });

  it('keeps "No newline at end of file" markers as meta rows', () => {
    const parsed = parseUnifiedDiff(createTwoFilesPatch('x', 'x', 'a', 'b'));
    expect(parsed.hunks[0].rows.map((r) => r.type)).toEqual(['del', 'meta', 'add', 'meta']);
    expect(parsed.hunks[0].rows[1].text).toBe('No newline at end of file');
  });

  it('splits multiple hunks', () => {
    const oldLines = Array.from({ length: 30 }, (_, i) => `line ${i + 1}`);
    const newLines = [...oldLines];
    newLines[2] = 'changed 3';
    newLines[24] = 'changed 25';
    const parsed = parseUnifiedDiff(
      createTwoFilesPatch('f', 'f', oldLines.join('\n') + '\n', newLines.join('\n') + '\n'),
    );
    expect(parsed.hunks).toHaveLength(2);
    expect(parsed.hunks[1].oldStart).toBe(21);
    const del = parsed.hunks[1].rows.find((r) => r.type === 'del');
    expect(del).toEqual({ type: 'del', oldLine: 25, newLine: null, text: 'line 25' });
  });

  it('handles CRLF diff text and hunk headers without counts', () => {
    const text = '--- a\r\n+++ b\r\n@@ -3 +3 @@ function foo\r\n-x\r\n+y\r\n';
    const parsed = parseUnifiedDiff(text);
    expect(parsed.hunks[0].section).toBe('function foo');
    expect(parsed.hunks[0].rows).toEqual([
      { type: 'del', oldLine: 3, newLine: null, text: 'x' },
      { type: 'add', oldLine: null, newLine: 3, text: 'y' },
    ]);
  });

  it('returns no hunks for an empty diff', () => {
    expect(parseUnifiedDiff('').hunks).toEqual([]);
    expect(parseUnifiedDiff('Index: a\n===\n--- a\n+++ a\n').hunks).toEqual([]);
  });
});

describe('pairChangedRows', () => {
  const row = (type: DiffRow['type']): DiffRow => ({ type, oldLine: null, newLine: null, text: '' });

  it('pairs equal-sized delete/add runs', () => {
    const pairs = pairChangedRows([row('context'), row('del'), row('del'), row('add'), row('add'), row('context')]);
    expect([...pairs.entries()].sort((a, b) => a[0] - b[0])).toEqual([
      [1, 3],
      [2, 4],
      [3, 1],
      [4, 2],
    ]);
  });

  it('does not pair unequal runs', () => {
    expect(pairChangedRows([row('del'), row('add'), row('add')]).size).toBe(0);
  });
});
