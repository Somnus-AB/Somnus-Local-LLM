import { describe, expect, it } from 'vitest';
import { splitMarkdownBlocks } from '../../src/web/components/messages/markdownBlocks';
import { countLines, firstLine, limitLines, truncate } from '../../src/web/components/messages/textUtils';
import { describeToolActivity, formatElapsed, statusText } from '../../src/web/components/messages/statusText';

describe('splitMarkdownBlocks', () => {
  it('splits paragraphs at blank lines', () => {
    expect(splitMarkdownBlocks('a\n\nb')).toEqual(['a', 'b']);
    expect(splitMarkdownBlocks('p\n\n\n\n# h')).toEqual(['p', '# h']);
  });

  it('never splits inside fenced code', () => {
    expect(splitMarkdownBlocks('```\ncode\n\nmore\n```\n\nafter')).toEqual(['```\ncode\n\nmore\n```', 'after']);
    expect(splitMarkdownBlocks('~~~\n\nx\n~~~')).toEqual(['~~~\n\nx\n~~~']);
    expect(splitMarkdownBlocks('````md\n```\n\n```\n````\n\nz')).toEqual(['````md\n```\n\n```\n````', 'z']);
    expect(splitMarkdownBlocks('```js\nconst a = 1;\n\nconst b')).toEqual(['```js\nconst a = 1;\n\nconst b']);
  });

  it('keeps loose lists and indented continuations together', () => {
    expect(splitMarkdownBlocks('- a\n\n- b')).toEqual(['- a\n\n- b']);
    expect(splitMarkdownBlocks('1. a\n\n   continued\n\n2. b')).toEqual(['1. a\n\n   continued\n\n2. b']);
    expect(splitMarkdownBlocks('- a\n\nText')).toEqual(['- a', 'Text']);
  });

  it('does not split documents with reference definitions', () => {
    const doc = 'see [x]\n\n[x]: https://example.com';
    expect(splitMarkdownBlocks(doc)).toEqual([doc]);
  });

  it('handles empty, leading and trailing blank lines', () => {
    expect(splitMarkdownBlocks('')).toEqual([]);
    expect(splitMarkdownBlocks('\n\na')).toEqual(['a']);
    expect(splitMarkdownBlocks('a\n\n')).toEqual(['a\n\n']);
  });

  it('keeps tables intact', () => {
    expect(splitMarkdownBlocks('p\n\n| a | b |\n|---|---|\n| 1 | 2 |')).toEqual(['p', '| a | b |\n|---|---|\n| 1 | 2 |']);
  });
});

describe('textUtils', () => {
  it('limitLines keeps the tail or head', () => {
    expect(limitLines('1\n2\n3\n4\n5', 2, 'tail')).toEqual({ text: '4\n5', hiddenLines: 3, totalLines: 5 });
    expect(limitLines('1\n2\n3\n4\n5', 2, 'head')).toEqual({ text: '1\n2', hiddenLines: 3, totalLines: 5 });
    expect(limitLines('a\nb\n', 5, 'head')).toEqual({ text: 'a\nb', hiddenLines: 0, totalLines: 2 });
    expect(limitLines('', 5, 'tail')).toEqual({ text: '', hiddenLines: 0, totalLines: 0 });
  });

  it('limitLines caps characters', () => {
    const r = limitLines('x'.repeat(100) + 'END', 10, 'tail', 20);
    expect(r.text).toHaveLength(20);
    expect(r.text.endsWith('END')).toBe(true);
    expect(r.hiddenLines).toBe(0);
  });

  it('countLines / truncate / firstLine', () => {
    expect(countLines('a\nb\n')).toBe(2);
    expect(countLines('')).toBe(0);
    expect(truncate('abcdef', 4)).toBe('abc…');
    expect(truncate('abc', 4)).toBe('abc');
    expect(firstLine('  \nhello')).toBe('hello');
    expect(firstLine('Error: x\nmore')).toBe('Error: x …');
  });
});

describe('statusText', () => {
  it('maps runtime statuses', () => {
    expect(statusText('waiting_model', null, 0)).toBe('Waiting for model…');
    expect(statusText('waiting_model', null, 3000)).toBe('Loading model…');
    expect(statusText('thinking', null, 0)).toBe('Thinking…');
    expect(statusText('generating', null, 0)).toBe('Writing…');
    expect(statusText('waiting_permission', null, 0)).toBe('Waiting for your approval');
    expect(statusText('waiting_answer', null, 0)).toBe('Waiting for your answer');
    expect(statusText('compacting', null, 0)).toBe('Compacting conversation…');
    expect(statusText('running_tool', null, 0)).toBe('Running tool…');
  });

  it('turns tool descriptions into activities', () => {
    expect(statusText('running_tool', 'Run npm test', 0)).toBe('Running npm test…');
    expect(describeToolActivity('Edit src/app.ts')).toBe('Editing src/app.ts');
    expect(describeToolActivity('GET http://localhost:5173')).toBe('Sending GET http://localhost:5173');
    expect(describeToolActivity('npm test')).toBe('Running npm test');
    expect(describeToolActivity('Reading file…')).toBe('Reading file');
  });

  it('formats elapsed time', () => {
    expect(formatElapsed(0)).toBe('0s');
    expect(formatElapsed(42_900)).toBe('42s');
    expect(formatElapsed(125_000)).toBe('2m 05s');
    expect(formatElapsed(3_780_000)).toBe('1h 03m');
  });
});
