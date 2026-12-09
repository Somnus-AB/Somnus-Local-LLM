import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import type { AddressInfo } from 'node:net';
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import type { Embedder } from '../../src/server/library/embed';
import { LibraryService, validateSources } from '../../src/server/library/service';
import { extractLinks, htmlToMarkdown, normalizeWebUrl, openApiText, parseRobots, parseSitemap, scopePrefix } from '../../src/server/library/web';

/** Word-count vectors: no model involved. */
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
const embedded: string[] = [];
const embedder: Embedder = {
  async embed(texts) {
    embedded.push(...texts);
    return texts.map(wordVector);
  },
};

const page = (title: string, body: string) =>
  `<!doctype html><html><head><title>${title}</title><script>var x = 1;</script></head><body>
  <header><nav><a href="/docs/">Docs home</a> <a href="/blog/">Blog</a></nav></header>
  <div class="sidebar"><a href="/docs/a.html">A</a></div>
  <main>${body}</main>
  <footer>© Example Inc. <a href="/legal">Legal</a></footer></body></html>`;

const site: Record<string, { type?: string; body: string; status?: number; location?: string }> = {
  '/robots.txt': { type: 'text/plain', body: 'User-agent: *\nDisallow: /docs/private/\nSitemap: /sitemap.xml\n' },
  '/sitemap.xml': { type: 'application/xml', body: '<urlset><url><loc>BASE/docs/c.html</loc></url><url><loc>BASE/blog/post.html</loc></url></urlset>' },
  '/docs/': {
    body: page(
      'Widget API',
      `<h1>Widget API</h1><p>Authenticate with the <code>X-Widget-Key</code> header.</p>
      <ul><li><a href="a.html">Create a widget</a></li><li><a href="b.html#top">List widgets</a></li><li><a href="private/keys.html">Keys</a></li>
      <li><a href="/blog/news.html">News</a></li><li><a href="https://other.example.org/x">Elsewhere</a></li><li><a href="logo.png">Logo</a></li>
      <li><a href="moved.html">Moved</a></li><li><a href="spa.html">App</a></li></ul>`,
    ),
  },
  '/docs/a.html': {
    body: page(
      'Create a widget',
      `<h2>POST /widgets</h2><p>Creates a widget &amp; returns it.</p>
      <pre><code class="language-bash">curl -X POST https://api.example.com/widgets \\
  -H "X-Widget-Key: $KEY"</code></pre>
      <table><tr><th>Field</th><th>Type</th></tr><tr><td>name</td><td>string</td></tr><tr><td>size</td><td>integer</td></tr></table>`,
    ),
  },
  '/docs/b.html': { body: page('List widgets', '<h2>GET /widgets</h2><p>Returns at most 100 widgets per page.</p>') },
  '/docs/c.html': { body: page('Rate limits', '<h2>Rate limits</h2><p>You may send 60 requests per minute.</p>') },
  '/docs/private/keys.html': { body: page('Secret', '<p>should never be read</p>') },
  '/docs/moved.html': { status: 301, location: 'https://evil.example.net/steal', body: '' },
  '/docs/spa.html': { body: '<!doctype html><html><head><title>App</title></head><body><div id="root"></div><script src="/app.js"></script></body></html>' },
};

let server: http.Server;
let base: string;
let served: string[] = [];

beforeAll(async () => {
  server = http.createServer((req, res) => {
    served.push(req.url ?? '');
    const entry = site[(req.url ?? '').split('?')[0]];
    if (!entry) {
      res.writeHead(404, { 'Content-Type': 'text/html' });
      res.end('<html><body>Not found</body></html>');
      return;
    }
    if (entry.location) {
      res.writeHead(entry.status ?? 302, { Location: entry.location });
      res.end();
      return;
    }
    res.writeHead(entry.status ?? 200, { 'Content-Type': `${entry.type ?? 'text/html'}; charset=utf-8` });
    res.end(entry.body.replaceAll('BASE', base));
  });
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', r));
  base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});
afterAll(async () => {
  await new Promise((r) => server.close(r));
});

let tmp: string;
beforeEach(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-libweb-'));
  embedded.length = 0;
  served = [];
});
afterEach(() => fs.rmSync(tmp, { recursive: true, force: true }));

function service(): LibraryService {
  return new LibraryService({
    dataDir: tmp,
    ollamaUrl: () => 'http://127.0.0.1:1',
    sources: { datasetsDir: path.join(tmp, 'datasets'), sessions: () => [], web: { delayMs: 0 } },
    embedder,
    isModelInstalled: async () => true,
  });
}

describe('reading a page', () => {
  it('keeps the content (headings, code, tables) and drops menus, footers and scripts', () => {
    const { title, text } = htmlToMarkdown(site['/docs/a.html'].body);
    expect(title).toBe('Create a widget');
    expect(text).toContain('## POST /widgets');
    expect(text).toContain('Creates a widget & returns it.');
    expect(text).toContain('```bash\ncurl -X POST https://api.example.com/widgets \\\n  -H "X-Widget-Key: $KEY"\n```');
    expect(text).toContain('| Field | Type |\n| --- | --- |\n| name | string |');
    expect(text).not.toMatch(/Docs home|Example Inc|var x/);
  });

  it('finds links, scopes and robots rules', () => {
    const links = extractLinks(site['/docs/'].body, new URL(`${base}/docs/`)).map((u) => u.href);
    expect(links).toContain(`${base}/docs/b.html`);
    expect(links.some((l) => l.includes('#'))).toBe(false);
    expect(scopePrefix(new URL('https://d.example.com/api/v2/intro'), 'section')).toBe('https://d.example.com/api/v2/');
    expect(scopePrefix(new URL('https://d.example.com/api/v2/'), 'site')).toBe('https://d.example.com/');
    const robots = parseRobots('User-agent: bot\nDisallow: /\n\nUser-agent: *\nDisallow: /a/\nAllow: /a/open/\n');
    expect([robots.allowed('/a/x'), robots.allowed('/a/open/y'), robots.allowed('/b')]).toEqual([false, true, true]);
    expect(parseSitemap('<sitemapindex><sitemap><loc>https://x/s1.xml</loc></sitemap></sitemapindex>').sitemaps).toEqual(['https://x/s1.xml']);
  });

  it('accepts https addresses and plain http only on this PC', () => {
    expect(normalizeWebUrl('docs.example.com/api#intro').href).toBe('https://docs.example.com/api');
    expect(() => normalizeWebUrl('http://docs.example.com/')).toThrow(/https/);
    expect(() => normalizeWebUrl('ftp://x')).toThrow();
    expect(() => normalizeWebUrl('https://user:pw@docs.example.com/')).toThrow(/passwords/);
    expect(normalizeWebUrl('http://localhost:8000/docs').protocol).toBe('http:');
    expect(() => validateSources([{ kind: 'web', url: 'https://x.example.com', maxPages: 5000 }])).toThrow(/page limit/);
  });

  it('turns an OpenAPI file into one readable section per endpoint', () => {
    const text = openApiText({
      openapi: '3.0.0',
      info: { title: 'Pets', version: '1' },
      paths: { '/pets/{id}': { get: { summary: 'Get a pet', parameters: [{ name: 'id', in: 'path', required: true, schema: { type: 'string' } }], responses: { '200': { description: 'The pet' } } } } },
    });
    expect(text).toContain('## GET /pets/{id}');
    expect(text).toContain('- id (path, string, required)');
    expect(text).toContain('- 200: The pet');
  });
});

describe('web pages in a Library collection', () => {
  it('reads the docs under an address, follows the rules, and re-embeds only changed pages', async () => {
    const lib = service();
    const c = await lib.create({ name: 'Widget docs', sources: [{ kind: 'web', url: `${base}/docs/`, scope: 'section', maxPages: 20 }] });
    await lib.startUpdate(c.id);
    await lib.idle();
    const got = lib.get(c.id);
    expect(got.error).toBeNull();
    const refs = (await lib.details(c.id)).items.map((i) => i.ref.replace(base, '')).sort();
    expect(refs).toEqual(['/docs/', '/docs/a.html', '/docs/b.html', '/docs/c.html']);
    // robots.txt, other sections, other sites, images and an off-site redirect are never fetched
    expect(served).not.toContain('/docs/private/keys.html');
    expect(served.some((u) => u.startsWith('/blog'))).toBe(false);
    expect(served).not.toContain('/docs/logo.png');
    expect(got.notes.join(' ')).toMatch(/Read 4 pages/);
    expect(got.notes.join(' ')).toMatch(/JavaScript/);
    const hits = await lib.search('rate limits requests per minute');
    expect(hits[0].ref).toBe(`${base}/docs/c.html`);
    expect(hits[0].text).toContain(`Source: ${base}/docs/c.html`);

    // second update: nothing changed, nothing embedded
    embedded.length = 0;
    await lib.startUpdate(c.id);
    await lib.idle();
    expect(embedded).toEqual([]);

    // a page changes: only that page is embedded again
    const before = site['/docs/b.html'].body;
    site['/docs/b.html'].body = page('List widgets', '<h2>GET /widgets</h2><p>Returns at most 500 widgets per page.</p>');
    try {
      await lib.startUpdate(c.id);
      await lib.idle();
      expect(embedded.join(' ')).toContain('500 widgets');
      expect(embedded.join(' ')).not.toContain('Rate limits');
    } finally {
      site['/docs/b.html'].body = before;
    }
  });

  it('keeps the pages it has when the site cannot be reached', async () => {
    const lib = service();
    const c = await lib.create({ name: 'One page', sources: [{ kind: 'web', url: `${base}/docs/c.html`, scope: 'page' }] });
    await lib.startUpdate(c.id);
    await lib.idle();
    expect(lib.get(c.id).items).toBe(1);
    await lib.edit(c.id, { name: 'One page' });
    // point the source at a port where nothing listens: the old page must stay
    const dead = await lib.create({ name: 'Dead', sources: [{ kind: 'web', url: 'http://127.0.0.1:9/docs/', scope: 'page' }] });
    await lib.startUpdate(dead.id);
    await lib.idle();
    expect(lib.get(dead.id).notes.join(' ')).toMatch(/could not be reached|took too long/);
    expect(lib.get(c.id).items).toBe(1);
  });
});
