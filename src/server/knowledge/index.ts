import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { parseFrontmatter } from '../skills/index';

/**
 * Knowledge store (SPEC-PHASE3 §23.2): markdown cards the Code agent can search (`search_knowledge`) and add to
 * (`remember`), plus an inbox of candidate cards distilled from sessions that the user accepts or rejects.
 * Layout: `<dataDir>/knowledge/cards/<id>.md` (live), `<dataDir>/knowledge/inbox/<id>.md` (proposed).
 * A card: frontmatter (title, tags, scope, source, confidence, verified, uses, created) + a body ≤ 2 KB.
 */

export interface Card {
  id: string;
  title: string;
  tags: string[];
  /** 'global' or an absolute workspace path the card belongs to */
  scope: string;
  /** who wrote it: 'user' | 'agent:<sessionId>' | 'distill:<sessionId>' | 'teacher' | 'import' */
  source: string;
  confidence: number;
  verified: string | null;
  uses: number;
  created: string;
  body: string;
  file: string;
  status: 'live' | 'inbox';
}

export interface CardInput {
  title: string;
  body: string;
  tags?: string[];
  scope?: string;
  source?: string;
  confidence?: number;
  verified?: string | null;
}

export const MAX_CARD_BODY_BYTES = 2 * 1024;
export const MAX_CARD_TITLE_CHARS = 120;
export const MAX_KNOWLEDGE_BLOCK_BYTES = 6 * 1024;
export const MAX_PROMPT_CARDS = 5;
const MAX_CARD_FILE_BYTES = 16 * 1024;

const byteLength = (s: string) => Buffer.byteLength(s, 'utf8');

export function knowledgeDir(dataDir: string): string {
  return path.join(dataDir, 'knowledge');
}
export function cardsDir(dataDir: string): string {
  return path.join(knowledgeDir(dataDir), 'cards');
}
export function inboxDir(dataDir: string): string {
  return path.join(knowledgeDir(dataDir), 'inbox');
}

function clampBody(body: string): string {
  const t = body.replace(/\r\n/g, '\n').trim();
  if (byteLength(t) <= MAX_CARD_BODY_BYTES) return t;
  let cut = t;
  while (byteLength(cut) > MAX_CARD_BODY_BYTES - 16 && cut.length > 0) cut = cut.slice(0, Math.floor(cut.length * 0.9));
  return `${cut.trimEnd()}\n…`;
}

export function normalizeTags(raw: unknown): string[] {
  const list = Array.isArray(raw) ? raw : typeof raw === 'string' ? raw.split(',') : [];
  const out: string[] = [];
  for (const t of list) {
    const s = String(t).trim().toLowerCase().replace(/[^a-z0-9._+#/ -]+/g, '').replace(/\s+/g, '-');
    if (s && !out.includes(s)) out.push(s);
    if (out.length >= 12) break;
  }
  return out;
}

export function newCardId(now = Date.now()): string {
  return `${new Date(now).toISOString().slice(0, 10).replace(/-/g, '')}-${crypto.randomBytes(4).toString('hex')}`;
}

function renderCard(c: Omit<Card, 'file' | 'status'>): string {
  const fm = [
    `title: ${c.title.replace(/\n/g, ' ')}`,
    `tags: [${c.tags.join(', ')}]`,
    `scope: ${c.scope}`,
    `source: ${c.source}`,
    `confidence: ${c.confidence}`,
    `verified: ${c.verified ?? ''}`,
    `uses: ${c.uses}`,
    `created: ${c.created}`,
  ].join('\n');
  return `---\n${fm}\n---\n${c.body}\n`;
}

export function parseCard(text: string, file: string, status: Card['status']): Card | null {
  const { meta, body } = parseFrontmatter(text);
  const title = (meta.title ?? '').trim();
  if (!title) return null;
  const id = path.basename(file, '.md');
  return {
    id,
    title: title.slice(0, MAX_CARD_TITLE_CHARS),
    tags: normalizeTags(meta.tags?.replace(/^\[|\]$/g, '') ?? ''),
    scope: (meta.scope ?? 'global').trim() || 'global',
    source: (meta.source ?? 'import').trim(),
    confidence: Math.max(0, Math.min(1, Number(meta.confidence) || 0.6)),
    verified: meta.verified && /^\d{4}-\d{2}-\d{2}/.test(meta.verified) ? meta.verified.slice(0, 10) : null,
    uses: Math.max(0, Math.floor(Number(meta.uses) || 0)),
    created: meta.created?.slice(0, 10) || new Date().toISOString().slice(0, 10),
    body: clampBody(body),
    file,
    status,
  };
}

function readDir(dir: string, status: Card['status']): Card[] {
  let names: string[];
  try {
    names = fs.readdirSync(dir).filter((n) => n.endsWith('.md'));
  } catch {
    return [];
  }
  const out: Card[] = [];
  for (const n of names) {
    const file = path.join(dir, n);
    try {
      if (fs.statSync(file).size > MAX_CARD_FILE_BYTES) continue;
      const c = parseCard(fs.readFileSync(file, 'utf8'), file, status);
      if (c) out.push(c);
    } catch {
      /* skip unreadable */
    }
  }
  return out.sort((a, b) => a.created.localeCompare(b.created) || a.id.localeCompare(b.id));
}

// ───────── scoring (keyword, BM25-flavoured) ─────────

const STOP = new Set('the a an and or of to in on for with is are be this that it as at by from into how do i my we you your can what when where which not no use using run make get set'.split(' '));

export function tokens(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[`*_#>|]/g, ' ')
    .split(/[^a-z0-9._+#/\\-]+/)
    .map((t) => t.replace(/^[._/\\-]+|[._/\\-]+$/g, ''))
    .filter((t) => t.length >= 2 && !STOP.has(t));
}

/** A light stem: plural/verb endings, so "tests" finds "test" and "running" finds "run". */
export function stem(t: string): string {
  if (t.length <= 3) return t;
  return t.replace(/(ing|ers|ies|ed|es|s)$/, (m) => (m === 'ies' ? 'y' : ''));
}

export interface Scored {
  card: Card;
  score: number;
}

/** Scores cards against a query: title and tag hits weigh most; scope match and verification add a little. */
export function rankCards(cards: readonly Card[], query: string, opts: { workspace?: string | null; limit?: number } = {}): Scored[] {
  const q = [...new Set(tokens(query).map(stem))];
  if (q.length === 0) return [];
  const df = new Map<string, number>();
  const docs = cards.map((c) => {
    const title = new Set(tokens(c.title).map(stem)), tag = new Set(c.tags.flatMap((t) => tokens(t).map(stem))), body = tokens(c.body).map(stem);
    const bodyCount = new Map<string, number>();
    for (const t of body) bodyCount.set(t, (bodyCount.get(t) ?? 0) + 1);
    for (const t of new Set([...title, ...tag, ...bodyCount.keys()])) df.set(t, (df.get(t) ?? 0) + 1);
    return { c, title, tag, bodyCount, len: body.length };
  });
  const N = Math.max(1, cards.length), avgLen = docs.reduce((a, d) => a + d.len, 0) / N || 1;
  const out: Scored[] = [];
  for (const d of docs) {
    let score = 0;
    for (const t of q) {
      const idf = Math.log(1 + (N - (df.get(t) ?? 0) + 0.5) / ((df.get(t) ?? 0) + 0.5));
      const tf = d.bodyCount.get(t) ?? 0;
      const bm = tf ? (tf * 2.2) / (tf + 1.2 * (0.25 + 0.75 * (d.len / avgLen))) : 0;
      score += idf * (bm + (d.title.has(t) ? 2.5 : 0) + (d.tag.has(t) ? 2 : 0));
    }
    if (score <= 0) continue;
    if (opts.workspace && d.c.scope !== 'global' && samePath(d.c.scope, opts.workspace)) score *= 1.25;
    if (opts.workspace && d.c.scope !== 'global' && !samePath(d.c.scope, opts.workspace)) score *= 0.4;
    if (d.c.verified) score *= 1.1;
    score *= 0.8 + 0.4 * d.c.confidence;
    out.push({ card: d.c, score });
  }
  return out.sort((a, b) => b.score - a.score).slice(0, opts.limit ?? 10);
}

function samePath(a: string, b: string): boolean {
  return path.resolve(a).toLowerCase() === path.resolve(b).toLowerCase();
}

// ───────── the store ─────────

export class KnowledgeStore {
  constructor(readonly dataDir: string) {}

  live(): Card[] {
    return readDir(cardsDir(this.dataDir), 'live');
  }
  inbox(): Card[] {
    return readDir(inboxDir(this.dataDir), 'inbox');
  }
  get(id: string): Card | null {
    const safe = id.replace(/[^a-z0-9-]/gi, '');
    if (!safe) return null;
    for (const [dir, status] of [[cardsDir(this.dataDir), 'live'], [inboxDir(this.dataDir), 'inbox']] as const) {
      const file = path.join(dir, `${safe}.md`);
      if (fs.existsSync(file)) {
        try {
          return parseCard(fs.readFileSync(file, 'utf8'), file, status);
        } catch {
          return null;
        }
      }
    }
    return null;
  }

  /** Writes a card (live by default, or to the inbox). Near-duplicate titles in the same scope are updated instead. */
  add(input: CardInput, where: Card['status'] = 'live', now = Date.now()): Card {
    const title = String(input.title ?? '').trim().slice(0, MAX_CARD_TITLE_CHARS);
    const body = clampBody(String(input.body ?? ''));
    if (!title || !body) throw new Error('A card needs a title and a body.');
    const scope = input.scope?.trim() || 'global';
    const existing = (where === 'live' ? this.live() : this.inbox()).find((c) => c.title.toLowerCase() === title.toLowerCase() && samePath(c.scope, scope));
    const card: Omit<Card, 'file' | 'status'> = {
      id: existing?.id ?? newCardId(now),
      title,
      tags: normalizeTags(input.tags ?? []),
      scope,
      source: input.source?.trim() || 'user',
      confidence: Math.max(0, Math.min(1, Number(input.confidence ?? 0.7))),
      verified: input.verified ?? null,
      uses: existing?.uses ?? 0,
      created: existing?.created ?? new Date(now).toISOString().slice(0, 10),
      body,
    };
    const dir = where === 'live' ? cardsDir(this.dataDir) : inboxDir(this.dataDir);
    fs.mkdirSync(dir, { recursive: true });
    const file = path.join(dir, `${card.id}.md`);
    fs.writeFileSync(file, renderCard(card));
    return { ...card, file, status: where };
  }

  /** Moves an inbox card to the live cards (optionally with edits). */
  accept(id: string, edits: Partial<CardInput> = {}): Card | null {
    const c = this.get(id);
    if (!c || c.status !== 'inbox') return null;
    const live = this.add({ title: edits.title ?? c.title, body: edits.body ?? c.body, tags: edits.tags ?? c.tags, scope: edits.scope ?? c.scope, source: c.source, confidence: edits.confidence ?? c.confidence, verified: edits.verified ?? c.verified }, 'live');
    fs.rmSync(c.file, { force: true });
    return live;
  }

  remove(id: string): boolean {
    const c = this.get(id);
    if (!c) return false;
    fs.rmSync(c.file, { force: true });
    return true;
  }

  /** Bumps `uses` on cards handed to the model (so popular cards rank slightly higher over time). */
  touch(ids: readonly string[]): void {
    for (const id of ids) {
      const c = this.get(id);
      if (!c || c.status !== 'live') continue;
      try {
        fs.writeFileSync(c.file, renderCard({ ...c, uses: c.uses + 1 }));
      } catch {
        /* ignore */
      }
    }
  }

  search(query: string, opts: { workspace?: string | null; limit?: number } = {}): Scored[] {
    return rankCards(this.live(), query, opts);
  }

  /**
   * Imports the old lesson files once (`<workspace>/.localclaude/LEARNINGS.md`, `<dataDir>/learnings/GLOBAL.md`):
   * one card per bullet, source 'import'. Returns the number imported. A marker file prevents re-imports.
   */
  importLearnings(files: { file: string; scope: string }[]): number {
    const marker = path.join(knowledgeDir(this.dataDir), '.imported.json');
    let done: string[] = [];
    try {
      done = JSON.parse(fs.readFileSync(marker, 'utf8')) as string[];
    } catch {
      done = [];
    }
    let n = 0;
    for (const { file, scope } of files) {
      if (done.includes(file) || !fs.existsSync(file)) continue;
      let text: string;
      try {
        text = fs.readFileSync(file, 'utf8');
      } catch {
        continue;
      }
      for (const line of text.split(/\r?\n/)) {
        const m = /^\s*[-*]\s+(.+?)\s*$/.exec(line);
        if (!m || m[1].length < 12) continue;
        try {
          this.add({ title: m[1].slice(0, 80), body: m[1], tags: ['lesson'], scope, source: 'import', confidence: 0.5 }, 'live');
          n++;
        } catch {
          /* skip */
        }
      }
      done.push(file);
    }
    fs.mkdirSync(knowledgeDir(this.dataDir), { recursive: true });
    fs.writeFileSync(marker, JSON.stringify(done));
    return n;
  }
}

// ───────── prompt block ─────────

export function knowledgeBlock(cards: readonly Scored[], maxBytes = MAX_KNOWLEDGE_BLOCK_BYTES): string | null {
  if (cards.length === 0) return null;
  const head = '# What you know about this machine and project\nCards saved from earlier work here (search_knowledge finds more; remember adds one). Trust a card over a guess; if a card turns out wrong, say so in your answer.';
  const parts: string[] = [head];
  let used = byteLength(head);
  for (const { card } of cards) {
    const s = `## ${card.title}${card.verified ? ` (verified ${card.verified})` : ''}${card.scope !== 'global' ? ' (this project)' : ''}\n${card.body}`;
    if (used + byteLength(s) + 2 > maxBytes) break;
    parts.push(s);
    used += byteLength(s) + 2;
  }
  return parts.length > 1 ? parts.join('\n\n') : null;
}

let configuredDataDir: string | null = null;
export function configureKnowledge(dataDir: string | null): void {
  configuredDataDir = dataDir;
}
export function knowledgeStore(dataDir: string | null = configuredDataDir): KnowledgeStore | null {
  return dataDir ? new KnowledgeStore(dataDir) : null;
}
