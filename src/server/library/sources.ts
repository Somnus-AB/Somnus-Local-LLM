import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import readline from 'node:readline';
import fg from 'fast-glob';
import type { LibrarySource } from '../../shared/library';
import { DEFAULT_TEXT_GLOB, FOLDER_IGNORE, MAX_FOLDER_FILE_BYTES, looksBinary, splitGlobList } from '../training/datasets';
import { cleanExtracted } from '../documents/clean';
import { extractDocument } from '../documents/extract';
import { resultAsText } from '../documents/render';
import { DEFAULT_WEB_PAGES } from '../../shared/library';
import { startCrawl } from './web';

/**
 * What a Library source contains, item by item: files of a folder, the user's sessions, or a dataset's examples.
 * Items carry a `version` so an update only re-reads and re-embeds what changed. Datasets are streamed line by line:
 * a training set can be hundreds of MB.
 */

export interface SourceItem {
  /** Unique within the collection; all pieces of the item share it */
  key: string;
  /** Shown with search hits: a path, a session title, "dataset name #12" */
  ref: string;
  /** Changes whenever the content changes (mtime + size, updatedAt, …) */
  version: string;
  /** Line numbers mean something (files, sessions), so hits can say "lines 40–72" */
  hasLines: boolean;
  read(): Promise<string>;
}

export interface SourceListing {
  /** For progress; may be an upper bound */
  total: number;
  items: AsyncIterable<SourceItem>;
  /** Things the user should know, in plain words (skipped files, capped datasets); may grow while items are read */
  notes: string[];
  /** Read after the items: true when some items could not be fetched, so their old text stays instead of being removed */
  incomplete?: () => boolean;
}

export interface SessionLike {
  id: string;
  title: string;
  updatedAt: number | string;
  text(): string;
}

export interface SourceContext {
  /** `<dataDir>/training/datasets` */
  datasetsDir: string;
  sessions(): SessionLike[];
  /** Web sources: pause between pages and the fetch to use (tests) */
  web?: { delayMs?: number; fetchImpl?: typeof fetch };
}

/** Documents the Library reads through Clean data (tables become "Column: value" records). */
export const LIBRARY_DOCUMENT_EXT = ['pdf', 'docx', 'xlsx', 'xlsm', 'xlsb', 'xls', 'ods'];
/** Default folder glob: text and code files plus documents. */
export const LIBRARY_DEFAULT_GLOB = DEFAULT_TEXT_GLOB.replace(/\}$/, `,${LIBRARY_DOCUMENT_EXT.join(',')}}`);
/** Documents may be larger than text files: a 20 MB PDF holds far less text than its size. */
export const MAX_LIBRARY_DOCUMENT_BYTES = 50 * 1024 * 1024;
const DOCUMENT_RE = new RegExp(`\\.(${LIBRARY_DOCUMENT_EXT.join('|')})$`, 'i');

/** Reads a document (PDF, Word, Excel) as clean text for the Library. */
export async function documentText(buf: Buffer, fileName: string): Promise<string> {
  const ex = await extractDocument(buf, fileName);
  const cleaned = cleanExtracted(ex, fileName);
  return resultAsText({ fileName, ...cleaned });
}

/** Folders larger than this are cut off (with a note): an index of a whole drive is never what the user meant. */
export const MAX_LIBRARY_FILES = 20_000;
/** Default cap for one dataset; the user can raise it per source. */
export const DEFAULT_MAX_EXAMPLES = 20_000;
/** One dataset example is at most this many characters before chunking. */
const MAX_EXAMPLE_CHARS = 8_000;

export function sourceLabel(source: LibrarySource): string {
  if (source.kind === 'folder') return source.path;
  if (source.kind === 'sessions') return 'Your chats and sessions';
  if (source.kind === 'web') return source.url;
  return `Dataset ${source.datasetId}`;
}

export async function listSource(source: LibrarySource, ctx: SourceContext, signal?: AbortSignal): Promise<SourceListing> {
  if (source.kind === 'folder') return listFolder(source.path, source.include ?? '');
  if (source.kind === 'sessions') return listSessions(ctx);
  if (source.kind === 'web') return listWeb(source, ctx, signal);
  return listDataset(source.datasetId, source.maxExamples ?? DEFAULT_MAX_EXAMPLES, ctx);
}

async function listFolder(root: string, include: string): Promise<SourceListing> {
  const notes: string[] = [];
  let st: fs.Stats;
  try {
    st = await fsp.stat(root);
  } catch {
    throw new Error(`The folder ${root} does not exist or cannot be read.`);
  }
  if (!st.isDirectory()) throw new Error(`${root} is not a folder.`);
  const entries = await fg(splitGlobList(include.trim() || LIBRARY_DEFAULT_GLOB), {
    cwd: root,
    onlyFiles: true,
    dot: false,
    ignore: FOLDER_IGNORE,
    followSymbolicLinks: false,
    suppressErrors: true,
    caseSensitiveMatch: false,
    stats: true,
  });
  entries.sort((a, b) => a.path.localeCompare(b.path));
  let files = entries.filter((e) => e.stats && e.stats.size > 0);
  const limit = (p: string) => (DOCUMENT_RE.test(p) ? MAX_LIBRARY_DOCUMENT_BYTES : MAX_FOLDER_FILE_BYTES);
  const tooBig = files.filter((e) => e.stats!.size > limit(e.path)).length;
  files = files.filter((e) => e.stats!.size <= limit(e.path));
  if (tooBig) notes.push(`${tooBig} file${tooBig === 1 ? '' : 's'} in ${root} were too large and skipped (text files over 1 MB, documents over 50 MB).`);
  if (files.length > MAX_LIBRARY_FILES) {
    notes.push(`${root} has ${files.length} text files; only the first ${MAX_LIBRARY_FILES} were indexed. Pick a smaller folder for the rest.`);
    files = files.slice(0, MAX_LIBRARY_FILES);
  }
  async function* items(): AsyncGenerator<SourceItem> {
    for (const e of files) {
      const full = path.join(root, e.path);
      if (DOCUMENT_RE.test(e.path)) {
        yield {
          key: `file:${full}`,
          ref: full,
          version: `${e.stats!.mtimeMs}:${e.stats!.size}`,
          hasLines: false,
          async read() {
            try {
              return await documentText(await fsp.readFile(full), path.basename(full));
            } catch {
              return '';
            }
          },
        };
        continue;
      }
      yield {
        key: `file:${full}`,
        ref: full,
        version: `${e.stats!.mtimeMs}:${e.stats!.size}`,
        hasLines: true,
        async read() {
          const buf = await fsp.readFile(full);
          return looksBinary(buf) ? '' : buf.toString('utf8').replace(/^﻿/, '');
        },
      };
    }
  }
  return { total: files.length, items: items(), notes };
}

async function listWeb(source: Extract<LibrarySource, { kind: 'web' }>, ctx: SourceContext, signal?: AbortSignal): Promise<SourceListing> {
  const maxPages = source.maxPages ?? DEFAULT_WEB_PAGES;
  const { state, pages } = await startCrawl(
    { url: source.url, scope: source.scope ?? 'section', maxPages, delayMs: ctx.web?.delayMs, fetchImpl: ctx.web?.fetchImpl },
    documentText,
    signal,
  );
  async function* items(): AsyncGenerator<SourceItem> {
    for await (const page of pages) {
      yield { key: `web:${page.url}`, ref: page.url, version: page.version, hasLines: false, read: async () => page.text };
    }
  }
  return { total: source.scope === 'page' ? 1 : maxPages, items: items(), notes: state.notes, incomplete: () => state.incomplete };
}

function listSessions(ctx: SourceContext): SourceListing {
  const sessions = ctx.sessions();
  async function* items(): AsyncGenerator<SourceItem> {
    for (const s of sessions) {
      yield { key: `session:${s.id}`, ref: s.title || 'Untitled session', version: String(s.updatedAt), hasLines: true, read: async () => s.text() };
    }
  }
  return { total: sessions.length, items: items(), notes: [] };
}

async function listDataset(datasetId: string, maxExamples: number, ctx: SourceContext): Promise<SourceListing> {
  if (!/^[\w-]+$/.test(datasetId)) throw new Error(`"${datasetId}" is not a dataset id.`);
  const dir = path.join(ctx.datasetsDir, datasetId);
  const file = path.join(dir, 'examples.jsonl');
  let name = datasetId;
  let examples = 0;
  try {
    const info = JSON.parse(await fsp.readFile(path.join(dir, 'dataset.json'), 'utf8')) as { name?: unknown; examples?: unknown };
    if (typeof info.name === 'string' && info.name.trim()) name = info.name.trim();
    if (typeof info.examples === 'number') examples = info.examples;
  } catch {
    throw new Error(`Dataset ${datasetId} was not found.`);
  }
  let st: fs.Stats;
  try {
    st = await fsp.stat(file);
  } catch {
    return { total: 0, items: (async function* () {})(), notes: [`Dataset "${name}" has no examples yet.`] };
  }
  const cap = Math.max(1, Math.floor(maxExamples));
  const notes = examples > cap ? [`Dataset "${name}" has ${examples} examples; the first ${cap} were indexed.`] : [];
  const version = `${st.mtimeMs}:${st.size}`;
  async function* items(): AsyncGenerator<SourceItem> {
    const lines = readline.createInterface({ input: fs.createReadStream(file, { encoding: 'utf8' }), crlfDelay: Infinity });
    let n = 0;
    try {
      for await (const line of lines) {
        if (!line.trim()) continue;
        if (n >= cap) break;
        n++;
        const text = exampleText(line);
        if (!text) continue;
        yield { key: `dataset:${datasetId}:${n}`, ref: `${name} #${n}`, version, hasLines: false, read: async () => text };
      }
    } finally {
      lines.close();
    }
  }
  return { total: Math.min(examples || cap, cap), items: items(), notes };
}

/** A dataset line as readable text: chat turns as "role: text", preference pairs with both answers. */
export function exampleText(line: string): string {
  let ex: unknown;
  try {
    ex = JSON.parse(line);
  } catch {
    return '';
  }
  const o = ex && typeof ex === 'object' ? (ex as Record<string, unknown>) : {};
  let text: string;
  if (Array.isArray(o.messages)) {
    text = o.messages
      .map((m) => (m && typeof m === 'object' ? m as Record<string, unknown> : {}))
      .filter((m) => typeof m.content === 'string' && m.content.trim())
      .map((m) => `${String(m.role ?? 'text')}: ${String(m.content).trim()}`)
      .join('\n\n');
  } else if (typeof o.prompt === 'string') {
    text = [`prompt: ${o.prompt}`, typeof o.chosen === 'string' ? `chosen: ${o.chosen}` : '', typeof o.rejected === 'string' ? `rejected: ${o.rejected}` : '']
      .filter(Boolean)
      .join('\n\n');
  } else {
    text = JSON.stringify(ex);
  }
  return text.length > MAX_EXAMPLE_CHARS ? text.slice(0, MAX_EXAMPLE_CHARS) : text;
}
