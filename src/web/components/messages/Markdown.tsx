import { memo, useMemo, type ComponentPropsWithoutRef, type MouseEvent } from 'react';
import ReactMarkdown, { type Components, type ExtraProps, type Options } from 'react-markdown';
import remarkGfm from 'remark-gfm';
import rehypeHighlight from 'rehype-highlight';
import type { Element, ElementContent } from 'hast';
import type { Parent as MdastParent, Root as MdastRoot, RootContent } from 'mdast';
import { clsx } from 'clsx';
import { CodeBlock } from './CodeBlock';
import { splitMarkdownBlocks } from './markdownBlocks';
import { HIGHLIGHT_ALIASES, HIGHLIGHT_LANGUAGES, PLAIN_TEXT_LANGUAGES } from './highlightLanguages';

// ───────── remark plugin: show raw HTML literally instead of dropping it ─────────

const PHRASING_PARENTS = new Set([
  'paragraph',
  'heading',
  'emphasis',
  'strong',
  'delete',
  'link',
  'linkReference',
  'tableCell',
]);

function htmlToText(parent: MdastParent): void {
  const phrasing = PHRASING_PARENTS.has(parent.type);
  const children = parent.children as RootContent[];
  for (let i = 0; i < children.length; i++) {
    const child = children[i];
    if (child.type === 'html') {
      const value = child.value;
      if (phrasing && /^<br\s*\/?>$/i.test(value.trim())) {
        children[i] = { type: 'break', position: child.position };
      } else if (phrasing) {
        children[i] = { type: 'text', value, position: child.position };
      } else {
        children[i] = {
          type: 'paragraph',
          children: [{ type: 'text', value }],
          position: child.position,
          data: { hProperties: { className: ['lc-md-rawhtml'] } },
        } as unknown as RootContent;
      }
    } else if ('children' in child && Array.isArray((child as MdastParent).children)) {
      htmlToText(child as MdastParent);
    }
  }
}

function remarkHtmlAsText() {
  return (tree: MdastRoot) => {
    htmlToText(tree);
  };
}

// ───────── element overrides ─────────

function hastText(node: Element | ElementContent): string {
  if (node.type === 'text') return node.value;
  if (node.type === 'element') {
    let out = '';
    for (const c of node.children) out += hastText(c);
    return out;
  }
  return '';
}

function languageOf(el: Element): string | null {
  const cls: unknown = el.properties?.className;
  const list = Array.isArray(cls) ? cls.map(String) : typeof cls === 'string' ? cls.split(/\s+/) : [];
  for (const c of list) {
    if (c.startsWith('language-')) return c.slice(9) || null;
    if (c.startsWith('lang-')) return c.slice(5) || null;
  }
  return null;
}

function Pre({ node, children }: ComponentPropsWithoutRef<'pre'> & ExtraProps) {
  const code = node?.children.find((c): c is Element => c.type === 'element' && c.tagName === 'code');
  const language = code ? languageOf(code) : null;
  const text = code ? hastText(code) : node ? hastText(node) : '';
  return (
    <CodeBlock language={language} code={text.replace(/\n$/, '')}>
      {children}
    </CodeBlock>
  );
}

const EXTERNAL_RE = /^(https?:|mailto:)/i;

function Link({ node: _node, href, children, ...rest }: ComponentPropsWithoutRef<'a'> & ExtraProps) {
  const external = !!href && EXTERNAL_RE.test(href);
  const onClick = (e: MouseEvent<HTMLAnchorElement>) => {
    // Relative / fragment links would navigate the app itself (hash routing) — never follow them.
    if (!href || !external) {
      e.preventDefault();
      return;
    }
    const desktop = window.localClaudeDesktop;
    if (desktop) {
      e.preventDefault();
      desktop.openExternal(href).catch(() => {
        window.open(href, '_blank', 'noopener,noreferrer');
      });
    }
  };
  return (
    <a
      {...rest}
      href={href}
      title={href}
      target={external ? '_blank' : undefined}
      rel="noopener noreferrer"
      onClick={onClick}
    >
      {children}
    </a>
  );
}

function Table({ node: _node, ...rest }: ComponentPropsWithoutRef<'table'> & ExtraProps) {
  return (
    <div className="lc-md-table">
      <table {...rest} />
    </div>
  );
}

function Img({ node: _node, alt, ...rest }: ComponentPropsWithoutRef<'img'> & ExtraProps) {
  return <img {...rest} alt={alt ?? ''} loading="lazy" decoding="async" />;
}

const COMPONENTS: Components = { pre: Pre, a: Link, table: Table, img: Img };

const REMARK_PLUGINS: NonNullable<Options['remarkPlugins']> = [remarkGfm, remarkHtmlAsText];

const REHYPE_PLUGINS: NonNullable<Options['rehypePlugins']> = [
  [
    rehypeHighlight,
    {
      languages: HIGHLIGHT_LANGUAGES,
      aliases: HIGHLIGHT_ALIASES,
      detect: false,
      plainText: PLAIN_TEXT_LANGUAGES,
    },
  ],
];

const MarkdownBlock = memo(function MarkdownBlock({ content }: { content: string }) {
  return (
    <ReactMarkdown remarkPlugins={REMARK_PLUGINS} rehypePlugins={REHYPE_PLUGINS} components={COMPONENTS}>
      {content}
    </ReactMarkdown>
  );
});

export interface MarkdownProps {
  content: string;
  /**
   * While true the text is split into top-level blocks that are memoized separately, so each streamed delta only
   * re-parses the last block. Finished messages render as one document (exact CommonMark semantics).
   */
  streaming?: boolean;
  className?: string;
}

export const Markdown = memo(function Markdown({ content, streaming = false, className }: MarkdownProps) {
  const blocks = useMemo(() => (streaming ? splitMarkdownBlocks(content) : null), [content, streaming]);
  return (
    <div className={clsx('lc-md', className)}>
      {blocks ? blocks.map((b, i) => <MarkdownBlock key={i} content={b} />) : <MarkdownBlock content={content} />}
    </div>
  );
});
