import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import { randomUUID } from 'node:crypto';
import {
  DEFAULT_WEB_PAGES,
  LIBRARY_EMBED_MODEL,
  MAX_WEB_PAGES,
  LIBRARY_EMBED_MODEL_SIZE_MB,
  type LibraryCollection,
  type LibraryDetails,
  type LibraryHit,
  type LibraryItemInfo,
  type LibraryPiece,
  type LibraryModelStatus,
  type LibraryProgress,
  type LibrarySource,
  type WebScope,
} from '../../shared/library';
import { HttpError } from '../security';
import { chunkText } from './chunk';
import { modelInstalled, ollamaEmbedder, pullModel, type Embedder } from './embed';
import { listSource, sourceLabel, type SourceContext, type SourceItem, type SourceListing } from './sources';
import { normalizeWebUrl, scopePrefix } from './web';
import { VectorIndex, type ChunkRow } from './vectors';

/**
 * The Library (local vector database): collections of the user's text under `<dataDir>/library/<id>/`
 * (`collection.json`, `manifest.json` = item key → version, `chunks.jsonl` + `vectors.bin`). Updates run in the
 * background, one at a time, re-embedding only items whose version changed, and can be stopped; everything already
 * embedded is kept. Search embeds the query and scans every collection.
 */

export interface LibraryDeps {
  dataDir: string;
  ollamaUrl(): string;
  sources: SourceContext;
  /** Tests inject a fake; the app uses Ollama */
  embedder?: Embedder;
  /** Tests inject a fake; the app asks Ollama */
  isModelInstalled?: () => Promise<boolean>;
}

interface StoredCollection {
  id: string;
  name: string;
  sources: LibrarySource[];
  model: string;
  dims: number | null;
  createdAt: number;
  indexedAt: number | null;
  items: number;
  chunks: number;
  error: string | null;
  notes: string[];
  instructions?: string;
}

const ID_RE = /^[a-z0-9-]{8,64}$/;
/** Pieces embedded per request across items, so thousands of one-piece dataset examples are not one request each */
const FLUSH_TEXTS = 64;
const MAX_SOURCES = 10;

export class LibraryService {
  private readonly root: string;
  private readonly collections = new Map<string, StoredCollection>();
  private readonly indexes = new Map<string, VectorIndex>();
  private readonly progress = new Map<string, LibraryProgress>();
  private job: { id: string; controller: AbortController; done: Promise<void> } | null = null;
  private pull: { fraction: number; error: string | null; done: boolean } | null = null;
  private readonly embedder: Embedder;

  constructor(private readonly deps: LibraryDeps) {
    this.root = path.join(deps.dataDir, 'library');
    this.embedder = deps.embedder ?? ollamaEmbedder(() => deps.ollamaUrl(), LIBRARY_EMBED_MODEL);
    this.loadAll();
  }

  // ───────── collections ─────────

  list(): LibraryCollection[] {
    return [...this.collections.values()].sort((a, b) => a.createdAt - b.createdAt).map((c) => this.view(c));
  }

  get(id: string): LibraryCollection {
    return this.view(this.stored(id));
  }

  async create(input: { name?: unknown; sources?: unknown }): Promise<LibraryCollection> {
    const name = typeof input.name === 'string' ? input.name.trim().slice(0, 80) : '';
    if (!name) throw new HttpError(400, 'A collection needs a name.');
    const sources = validateSources(input.sources);
    const c: StoredCollection = {
      id: randomUUID(),
      name,
      sources,
      model: LIBRARY_EMBED_MODEL,
      dims: null,
      createdAt: Date.now(),
      indexedAt: null,
      items: 0,
      chunks: 0,
      error: null,
      notes: [],
    };
    this.collections.set(c.id, c);
    await this.saveMeta(c, new Map());
    return this.view(c);
  }

  /** Renames a collection or changes how the model should use it. */
  async edit(id: string, input: { name?: unknown; instructions?: unknown }): Promise<LibraryCollection> {
    const c = this.stored(id);
    if (input.name !== undefined) {
      const name = typeof input.name === 'string' ? input.name.trim().slice(0, 80) : '';
      if (!name) throw new HttpError(400, 'A collection needs a name.');
      c.name = name;
    }
    if (input.instructions !== undefined) {
      if (typeof input.instructions !== 'string') throw new HttpError(400, 'Instructions must be text.');
      c.instructions = input.instructions.trim().slice(0, 2000);
    }
    await this.saveMeta(c, null);
    return this.view(c);
  }

  /** What is in a collection: every indexed item with its number of pieces. */
  async details(id: string, limit = 2000): Promise<LibraryDetails> {
    const c = this.stored(id);
    const items = new Map<string, LibraryItemInfo>();
    if (c.dims && c.chunks > 0) {
      const index = await this.index(c);
      for (const row of index.rows) {
        const it = items.get(row.key) ?? { key: row.key, ref: row.ref, pieces: 0, chars: 0 };
        it.pieces++;
        it.chars += row.text.length;
        items.set(row.key, it);
      }
    }
    const list = [...items.values()].sort((a, b) => a.ref.localeCompare(b.ref));
    return { collection: this.view(c), items: list.slice(0, limit), truncated: list.length > limit };
  }

  /** The text pieces of one item, as the model would get them. */
  async pieces(id: string, key: string, limit = 200): Promise<LibraryPiece[]> {
    const c = this.stored(id);
    if (!c.dims || c.chunks === 0) return [];
    const index = await this.index(c);
    return index.rows
      .filter((r) => r.key === key)
      .slice(0, limit)
      .map((r) => ({ ref: r.ref, location: r.location, text: r.text }));
  }

  /** Removes one source and drops its pieces from the index right away. */
  async removeSource(id: string, sourceIndex: number, expected?: unknown): Promise<LibraryCollection> {
    const c = this.stored(id);
    if (this.job?.id === id) throw new HttpError(409, 'This collection is updating. Wait for it to finish, or stop it.');
    const source = c.sources[sourceIndex];
    if (!source) throw new HttpError(404, 'That source does not exist.');
    // The UI says which source it means: if the list changed meanwhile, refuse instead of removing another one.
    if (expected !== undefined && JSON.stringify(expected) !== JSON.stringify(source)) {
      throw new HttpError(409, 'The list of sources changed. Reload it and try again.');
    }
    // Pieces that another remaining source also covers (a folder inside this one, the same dataset twice) stay.
    const others = c.sources.filter((_, i) => i !== sourceIndex).map(sourceMatcher);
    const own = sourceMatcher(source);
    const matches = (key: string) => own(key) && !others.some((m) => m(key));
    const dir = path.join(this.root, c.id);
    const manifest = await readManifest(dir);
    for (const key of [...manifest.keys()]) if (matches(key)) manifest.delete(key);
    if (c.dims && c.chunks > 0) {
      const index = await this.index(c);
      index.remove(matches);
      await index.save(dir);
      c.chunks = index.size;
      c.items = new Set(index.rows.map((r) => r.key)).size;
    }
    c.sources = c.sources.filter((_, i) => i !== sourceIndex);
    await this.saveMeta(c, manifest);
    return this.view(c);
  }

  /** Instructions of the given collections, for the model ("Policies: answer only from …"). */
  guidance(ids: readonly string[]): { name: string; instructions: string }[] {
    return ids
      .map((id) => this.collections.get(id))
      .filter((c): c is StoredCollection => !!c && !!c.instructions?.trim())
      .map((c) => ({ name: c.name, instructions: c.instructions!.trim() }));
  }

  /** Adds sources to an existing collection (ones it already has are skipped). Run `startUpdate` to index them. */
  async addSources(id: string, raw: unknown): Promise<LibraryCollection> {
    const c = this.stored(id);
    if (this.job?.id === id) throw new HttpError(409, 'This collection is updating. Wait for it to finish, or stop it.');
    const have = new Set(c.sources.map((s) => JSON.stringify(s)));
    const added = validateSources(raw).filter((s) => !have.has(JSON.stringify(s)));
    if (c.sources.length + added.length > MAX_SOURCES) throw new HttpError(400, `A collection can have at most ${MAX_SOURCES} sources.`);
    c.sources = [...c.sources, ...added];
    await this.saveMeta(c, await readManifest(path.join(this.root, c.id)));
    return this.view(c);
  }

  async remove(id: string): Promise<void> {
    this.stored(id);
    if (this.job?.id === id) {
      this.job.controller.abort();
      await this.job.done.catch(() => {});
    }
    this.collections.delete(id);
    this.indexes.delete(id);
    await fsp.rm(path.join(this.root, id), { recursive: true, force: true });
  }

  /** Starts an update in the background; the UI follows it through `list()`/`get()`. */
  async startUpdate(id: string): Promise<LibraryCollection> {
    const c = this.stored(id);
    if (this.job) {
      throw new HttpError(409, this.job.id === id ? 'This collection is already updating.' : 'Another collection is updating. Wait for it to finish, or stop it.');
    }
    // Reserve the job before the first await, so a double click or a second request cannot start a second update
    // (and removing or adding sources is refused) while the embedding model is being checked.
    const controller = new AbortController();
    let settle!: (p: Promise<void>) => void;
    const job = { id, controller, done: new Promise<void>((resolve) => (settle = (p) => resolve(p))) };
    this.job = job;
    let ready: boolean;
    try {
      ready = await this.modelReady();
    } catch {
      ready = false;
      this.job = null;
      settle(Promise.resolve());
      throw new HttpError(503, 'Ollama is not running, so nothing can be embedded. Start Ollama and try again.');
    }
    if (!ready || controller.signal.aborted) {
      this.job = null;
      settle(Promise.resolve());
      if (!ready) throw new HttpError(409, `Install the embedding model (${LIBRARY_EMBED_MODEL}) first.`);
      return this.view(c);
    }
    this.progress.set(id, { phase: 'Starting', done: 0, total: 0 });
    const done = this.runUpdate(c, controller.signal).finally(() => {
      this.progress.delete(id);
      if (this.job === job) this.job = null;
    });
    settle(done);
    return this.view(c);
  }

  stopUpdate(id: string): void {
    this.stored(id);
    if (this.job?.id === id) this.job.controller.abort();
  }

  /** Resolves when the running update (if any) has finished. For tests and shutdown. */
  async idle(): Promise<void> {
    await this.job?.done.catch(() => {});
  }

  // ───────── search ─────────

  async search(query: string, opts: { collectionIds?: string[]; limit?: number } = {}): Promise<LibraryHit[]> {
    const q = query.trim();
    if (!q) return [];
    const limit = Math.max(1, Math.min(50, Math.floor(opts.limit ?? 8)));
    const wanted = opts.collectionIds?.length ? opts.collectionIds.map((id) => this.stored(id)) : [...this.collections.values()];
    const targets = wanted.filter((c) => c.chunks > 0 && c.dims);
    if (targets.length === 0) return [];
    const [vector] = await this.embedder.embed([q], 'query');
    const hits: LibraryHit[] = [];
    for (const c of targets) {
      const index = await this.index(c);
      for (const row of index.search(vector, limit)) {
        hits.push({ collectionId: c.id, collectionName: c.name, ref: row.ref, location: row.location, text: row.text, score: Math.round(row.score * 1000) / 1000 });
      }
    }
    return hits.sort((a, b) => b.score - a.score).slice(0, limit);
  }

  // ───────── embedding model ─────────

  async modelStatus(): Promise<LibraryModelStatus> {
    const base: LibraryModelStatus = {
      model: LIBRARY_EMBED_MODEL,
      sizeMb: LIBRARY_EMBED_MODEL_SIZE_MB,
      ollamaRunning: true,
      installed: false,
      pulling: this.pull && !this.pull.done ? this.pull.fraction : null,
      error: this.pull?.error ?? null,
    };
    try {
      base.installed = await this.modelReady();
    } catch {
      base.ollamaRunning = false;
    }
    return base;
  }

  /** Starts the one-time download through Ollama. Only ever called from the user's click in the Library page. */
  installModel(): void {
    if (this.pull && !this.pull.done) return;
    const state = { fraction: 0, error: null as string | null, done: false };
    this.pull = state;
    pullModel(this.deps.ollamaUrl(), LIBRARY_EMBED_MODEL, (f) => (state.fraction = f))
      .catch((err: unknown) => (state.error = err instanceof Error ? err.message : String(err)))
      .finally(() => (state.done = true));
  }

  // ───────── internals ─────────

  private async modelReady(): Promise<boolean> {
    return this.deps.isModelInstalled ? this.deps.isModelInstalled() : modelInstalled(this.deps.ollamaUrl(), LIBRARY_EMBED_MODEL);
  }

  private async runUpdate(c: StoredCollection, signal: AbortSignal): Promise<void> {
    const dir = path.join(this.root, c.id);
    const fresh = c.model !== LIBRARY_EMBED_MODEL || !c.dims;
    const manifest = fresh ? new Map<string, string>() : await readManifest(dir);
    let index = fresh ? null : await this.index(c);
    const notes: string[] = [];
    const seen = new Set<string>();
    /** Key prefixes of sources that could not be listed: their old items are kept, not removed */
    const keep: string[] = [];
    const progress: LibraryProgress = { phase: 'Looking at the sources', done: 0, total: 0 };
    this.progress.set(c.id, progress);

    const listings: { source: LibrarySource; items: AsyncIterable<SourceItem>; listing: SourceListing }[] = [];
    for (const source of c.sources) {
      try {
        progress.phase = `Looking at ${sourceLabel(source)}`;
        const listing = await listSource(source, this.deps.sources, signal);
        progress.total += listing.total;
        listings.push({ source, items: listing.items, listing });
      } catch (err) {
        notes.push(`${sourceLabel(source)}: ${err instanceof Error ? err.message : String(err)}`);
        keep.push(keyPrefix(source));
      }
    }

    let pending: { key: string; version: string; rows: ChunkRow[] }[] = [];
    let pendingTexts = 0;
    const flush = async () => {
      if (pending.length === 0) return;
      const rows = pending.flatMap((p) => p.rows);
      const vectors = rows.length ? await this.embedder.embed(rows.map((r) => r.text), 'document', signal) : [];
      if (!index) {
        const dims = vectors[0]?.length;
        if (dims) {
          index = new VectorIndex(dims);
          c.dims = dims;
          c.model = LIBRARY_EMBED_MODEL;
        }
      }
      const replaced = new Set(pending.map((p) => p.key));
      index?.remove((k) => replaced.has(k));
      if (index && rows.length) index.add(rows, vectors);
      for (const p of pending) manifest.set(p.key, p.version);
      pending = [];
      pendingTexts = 0;
    };

    let error: string | null = null;
    try {
      for (const { source, items } of listings) {
        progress.phase = `Reading ${sourceLabel(source)}`;
        for await (const item of items) {
          if (signal.aborted) break;
          seen.add(item.key);
          progress.done++;
          if (manifest.get(item.key) === item.version) continue;
          const text = await item.read();
          const rows = chunkText(text).map((ch) => ({
            key: item.key,
            ref: item.ref,
            location: item.hasLines ? (ch.startLine === ch.endLine ? `line ${ch.startLine}` : `lines ${ch.startLine}–${ch.endLine}`) : null,
            text: ch.text,
          }));
          pending.push({ key: item.key, version: item.version, rows });
          pendingTexts += rows.length;
          if (pendingTexts >= FLUSH_TEXTS) {
            progress.phase = `Embedding ${sourceLabel(source)}`;
            await flush();
          }
        }
        if (signal.aborted) break;
      }
      if (!signal.aborted) await flush();
      // Sources that could not read everything (a web page that timed out) keep their old pieces.
      for (const { source, listing } of listings) if (listing.incomplete?.()) keep.push(keyPrefix(source));
      if (signal.aborted) {
        error = 'Stopped. Everything embedded so far is kept; press Update to finish.';
      } else {
        // Items that are gone from their source (deleted files, removed sessions) leave the index.
        const gone = [...manifest.keys()].filter((k) => !seen.has(k) && !keep.some((p) => k.startsWith(p)));
        for (const k of gone) manifest.delete(k);
        const goneSet = new Set(gone);
        index?.remove((k) => goneSet.has(k));
        c.indexedAt = Date.now();
      }
    } catch (err) {
      error = signal.aborted
        ? 'Stopped. Everything embedded so far is kept; press Update to finish.'
        : `The update stopped: ${err instanceof Error ? err.message : String(err)}. Everything embedded before that is kept.`;
    }

    c.items = manifest.size;
    c.chunks = index?.size ?? 0;
    c.error = error;
    // notes from the listings are read now: a web source adds its notes while its pages are read
    c.notes = [...listings.flatMap((l) => l.listing.notes), ...notes];
    if (index) {
      this.indexes.set(c.id, index);
      await index.save(dir);
    }
    await this.saveMeta(c, manifest);
  }

  private async index(c: StoredCollection): Promise<VectorIndex> {
    let index = this.indexes.get(c.id);
    if (!index) {
      index = await VectorIndex.load(path.join(this.root, c.id), c.dims ?? 0);
      this.indexes.set(c.id, index);
    }
    return index;
  }

  private stored(id: string): StoredCollection {
    const c = ID_RE.test(id) ? this.collections.get(id) : undefined;
    if (!c) throw new HttpError(404, 'Collection not found.');
    return c;
  }

  private view(c: StoredCollection): LibraryCollection {
    const progress = this.progress.get(c.id) ?? null;
    const status = progress ? 'indexing' : c.error && c.chunks === 0 ? 'error' : c.indexedAt === null && c.chunks === 0 ? 'empty' : 'ready';
    return {
      id: c.id,
      name: c.name,
      sources: c.sources,
      model: c.model,
      createdAt: c.createdAt,
      indexedAt: c.indexedAt,
      items: c.items,
      chunks: c.chunks,
      status,
      progress: progress ? { ...progress } : null,
      error: c.error,
      notes: c.notes,
      instructions: c.instructions ?? '',
      dims: c.dims,
      sizeBytes: diskSize(path.join(this.root, c.id)),
    };
  }

  private loadAll(): void {
    if (!fs.existsSync(this.root)) return;
    for (const entry of fs.readdirSync(this.root, { withFileTypes: true })) {
      if (!entry.isDirectory() || !ID_RE.test(entry.name)) continue;
      try {
        const c = JSON.parse(fs.readFileSync(path.join(this.root, entry.name, 'collection.json'), 'utf8')) as StoredCollection;
        if (c.id === entry.name) this.collections.set(c.id, { ...c, notes: Array.isArray(c.notes) ? c.notes : [] });
      } catch {
        /* unreadable collection: skipped, its folder is left alone */
      }
    }
  }

  /** Writes collection.json, and manifest.json when given (an edit of name/instructions leaves the manifest alone). */
  private async saveMeta(c: StoredCollection, manifest: Map<string, string> | null): Promise<void> {
    const dir = path.join(this.root, c.id);
    await fsp.mkdir(dir, { recursive: true });
    await fsp.writeFile(path.join(dir, 'collection.json'), JSON.stringify(c, null, 2), 'utf8');
    if (manifest) await fsp.writeFile(path.join(dir, 'manifest.json'), JSON.stringify(Object.fromEntries(manifest)), 'utf8');
  }
}

function diskSize(dir: string): number {
  let total = 0;
  for (const f of ['chunks.jsonl', 'vectors.bin']) {
    try {
      total += fs.statSync(path.join(dir, f)).size;
    } catch {
      /* not written yet */
    }
  }
  return total;
}

async function readManifest(dir: string): Promise<Map<string, string>> {
  try {
    const obj = JSON.parse(await fsp.readFile(path.join(dir, 'manifest.json'), 'utf8')) as Record<string, string>;
    return new Map(Object.entries(obj));
  } catch {
    return new Map();
  }
}

/** Whether an index key (file path, session, dataset example) comes from this source. */
function sourceMatcher(source: LibrarySource): (key: string) => boolean {
  const prefix = keyPrefix(source);
  if (source.kind !== 'folder') return (key) => key.startsWith(prefix);
  // a drive root (C:\) already ends in a separator
  const dir = prefix.endsWith(path.sep) ? prefix : prefix + path.sep;
  return (key) => key === prefix || key.startsWith(dir);
}

function keyPrefix(source: LibrarySource): string {
  if (source.kind === 'folder') return `file:${path.resolve(source.path)}`;
  if (source.kind === 'sessions') return 'session:';
  if (source.kind === 'web') {
    try {
      return `web:${scopePrefix(normalizeWebUrl(source.url), source.scope ?? 'section')}`;
    } catch {
      return `web:${source.url}`;
    }
  }
  return `dataset:${source.datasetId}:`;
}

export function validateSources(raw: unknown): LibrarySource[] {
  if (!Array.isArray(raw) || raw.length === 0) throw new HttpError(400, 'Add at least one source: a folder, your chats, or a dataset.');
  if (raw.length > MAX_SOURCES) throw new HttpError(400, `A collection can have at most ${MAX_SOURCES} sources.`);
  return raw.map((s): LibrarySource => {
    const o = s && typeof s === 'object' ? (s as Record<string, unknown>) : {};
    if (o.kind === 'folder') {
      const p = typeof o.path === 'string' ? o.path.trim() : '';
      if (!p || !path.isAbsolute(p)) throw new HttpError(400, 'A folder source needs a full path, e.g. C:\\Users\\you\\Documents\\notes.');
      const include = typeof o.include === 'string' ? o.include.trim() : '';
      return include ? { kind: 'folder', path: path.resolve(p), include } : { kind: 'folder', path: path.resolve(p) };
    }
    if (o.kind === 'sessions') return { kind: 'sessions' };
    if (o.kind === 'web') {
      let url: URL;
      try {
        url = normalizeWebUrl(typeof o.url === 'string' ? o.url : '');
      } catch (err) {
        throw new HttpError(400, err instanceof Error ? err.message : String(err));
      }
      const scope: WebScope = o.scope === 'page' || o.scope === 'site' ? o.scope : 'section';
      const n = Number(o.maxPages ?? DEFAULT_WEB_PAGES);
      if (!Number.isFinite(n) || n < 1 || n > MAX_WEB_PAGES) throw new HttpError(400, `The page limit must be between 1 and ${MAX_WEB_PAGES}.`);
      return { kind: 'web', url: url.href, scope, maxPages: Math.floor(n) };
    }
    if (o.kind === 'dataset') {
      const id = typeof o.datasetId === 'string' ? o.datasetId.trim() : '';
      if (!/^[\w-]+$/.test(id)) throw new HttpError(400, 'A dataset source needs a dataset id.');
      const max = Number(o.maxExamples);
      return Number.isFinite(max) && max > 0 ? { kind: 'dataset', datasetId: id, maxExamples: Math.floor(max) } : { kind: 'dataset', datasetId: id };
    }
    throw new HttpError(400, 'Unknown source. Use a folder, your chats, or a dataset.');
  });
}

// The `search_library` tool reaches the service through this, like `search_knowledge` reaches the knowledge store.
let current: LibraryService | null = null;
export function configureLibrary(service: LibraryService | null): void {
  current = service;
}
export function libraryService(): LibraryService | null {
  return current;
}
