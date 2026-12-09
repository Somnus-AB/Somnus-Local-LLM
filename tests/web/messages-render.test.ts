import { describe, expect, it } from 'vitest';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { createTwoFilesPatch } from 'diff';
import { Markdown } from '../../src/web/components/messages/Markdown';
import { DiffView } from '../../src/web/components/messages/DiffView';

const md = (content: string, streaming = false) => renderToStaticMarkup(createElement(Markdown, { content, streaming }));

describe('Markdown', () => {
  it('renders GFM tables inside a scroll wrapper', () => {
    const html = md('| a | b |\n|---|--:|\n| 1 | 2 |');
    expect(html).toContain('<div class="lc-md-table"><table>');
    expect(html).toContain('<th>a</th>');
  });

  it('renders fenced code with a language label, copy button and highlighting', () => {
    const html = md('```ts\nconst x: number = 1;\n```');
    expect(html).toContain('class="lc-code-lang">typescript<');
    expect(html).toContain('aria-label="Copy code"');
    expect(html).toContain('hljs-keyword');
  });

  it('highlights PowerShell and tolerates unknown languages', () => {
    expect(md('```powershell\nGet-ChildItem -Path . | Select-String "x"\n```')).toMatch(/hljs-/);
    const unknown = md('```nosuchlang\nabc\n```');
    expect(unknown).toContain('class="lc-code-lang">nosuchlang<');
    expect(unknown).toContain('abc');
  });

  it('shows raw HTML literally instead of dropping or executing it', () => {
    expect(md('Use the <input> element')).toContain('&lt;input&gt;');
    const block = md('<div onclick="x()">hi</div>');
    expect(block).toContain('lc-md-rawhtml');
    expect(block).toContain('&lt;div onclick=&quot;x()&quot;&gt;');
    expect(md('| a |\n|---|\n| x<br>y |')).toMatch(/x<br\/>\s*y/);
  });

  it('opens external links in a new tab', () => {
    const html = md('[site](https://example.com)');
    expect(html).toContain('href="https://example.com"');
    expect(html).toContain('target="_blank"');
    expect(html).toContain('rel="noopener noreferrer"');
    expect(md('[js](javascript:alert(1))')).not.toContain('javascript:');
  });

  it('streaming (block-split) output matches the whole-document render', () => {
    const doc = [
      '# Title',
      '',
      'Some **bold** text and `code`.',
      '',
      '```js',
      'const a = 1;',
      '',
      'const b = 2;',
      '```',
      '',
      '- one',
      '',
      '- two',
      '',
      '> quote',
      '',
      '| a | b |',
      '|---|---|',
      '| 1 | 2 |',
      '',
      'end',
    ].join('\n');
    const normalize = (s: string) => s.replace(/>\n+</g, '><');
    expect(normalize(md(doc, true))).toBe(normalize(md(doc, false)));
  });
});

describe('DiffView', () => {
  it('renders gutters, header stats and intra-line word highlights', () => {
    const diff = createTwoFilesPatch('a.ts', 'a.ts', 'const a = 1;\nkeep\n', 'const a = 2;\nkeep\nnew line\n');
    const html = renderToStaticMarkup(createElement(DiffView, { diff, path: 'src/a.ts' }));
    expect(html).toContain('lc-diff-path');
    expect(html).toContain('+2');
    expect(html).toContain('−1');
    expect(html).toContain('lc-diff-row is-add');
    expect(html).toContain('lc-diff-row is-del');
    expect(html).toContain('<span class="lc-diff-word">2</span>');
    expect(html).toContain('<span class="lc-diff-word">1</span>');
  });

  it('shows an empty state for diffs without hunks', () => {
    expect(renderToStaticMarkup(createElement(DiffView, { diff: '' }))).toContain('No changes');
  });
});
