/**
 * Library (local vector database): collections of the user's own text, embedded with a local Ollama model and
 * searched by meaning. Shared by the server (src/server/library) and the UI (components/library).
 */

/** The embedding model every collection uses. It runs through Ollama on this PC. */
export const LIBRARY_EMBED_MODEL = 'nomic-embed-text';
/** Approximate download size, shown before the user installs it. */
export const LIBRARY_EMBED_MODEL_SIZE_MB = 274;

export type LibrarySource =
  /** Text files in a folder (and its subfolders). `include` is a comma-separated glob list; empty = common text and code files. */
  | { kind: 'folder'; path: string; include?: string }
  /** The user's Somnus chats and code sessions. */
  | { kind: 'sessions' }
  /** The examples of one training dataset. `maxExamples` caps very large datasets. */
  | { kind: 'dataset'; datasetId: string; maxExamples?: number }
  /**
   * Web pages, e.g. an API's documentation: the page at `url` and, by `scope`, the pages linked from it under the same
   * address (`section`) or on the whole site (`site`), up to `maxPages`. Read again on every update.
   */
  | { kind: 'web'; url: string; scope?: WebScope; maxPages?: number };

export type WebScope = 'page' | 'section' | 'site';

export const WEB_SCOPES: readonly { id: WebScope; label: string; hint: string }[] = [
  { id: 'page', label: 'This page only', hint: 'Just the address you paste.' },
  { id: 'section', label: 'Pages under this address', hint: 'Follows links that start with the same address, e.g. all of /docs/api/. Best for documentation.' },
  { id: 'site', label: 'The whole site', hint: 'Follows every link on the same site, up to the page limit.' },
];
export const DEFAULT_WEB_PAGES = 50;
export const MAX_WEB_PAGES = 1000;

/** A source in plain words, for lists and confirmations. */
export function describeLibrarySource(s: LibrarySource): string {
  if (s.kind === 'folder') return s.path;
  if (s.kind === 'sessions') return 'Your chats and sessions';
  if (s.kind === 'web') {
    const scope = s.scope ?? 'section';
    const how = scope === 'page' ? 'this page' : `${scope === 'site' ? 'whole site' : 'pages under it'}, up to ${s.maxPages ?? DEFAULT_WEB_PAGES}`;
    return `${s.url} (${how})`;
  }
  return `Dataset ${s.datasetId}${s.maxExamples ? ` (first ${s.maxExamples})` : ''}`;
}

export type LibraryStatus = 'empty' | 'ready' | 'indexing' | 'error';

export interface LibraryProgress {
  /** What is happening now, in plain words */
  phase: string;
  done: number;
  total: number;
}

export interface LibraryCollection {
  id: string;
  name: string;
  sources: LibrarySource[];
  model: string;
  createdAt: number;
  /** When the last update finished (null = never indexed) */
  indexedAt: number | null;
  /** Indexed items (files, sessions, dataset examples) and text pieces */
  items: number;
  chunks: number;
  status: LibraryStatus;
  progress: LibraryProgress | null;
  /** Why the last update failed or stopped, in plain words */
  error: string | null;
  /** What the last update skipped or capped, in plain words */
  notes: string[];
  /** How the model should use this collection, given with every passage from it ('' = the default guidance) */
  instructions: string;
  /** Numbers per vector (null until indexed) */
  dims: number | null;
  /** Disk space of the index (pieces + vectors) */
  sizeBytes: number;
}

/** One indexed item (file, session, dataset example) of a collection. */
export interface LibraryItemInfo {
  key: string;
  ref: string;
  pieces: number;
  chars: number;
}

export interface LibraryDetails {
  collection: LibraryCollection;
  items: LibraryItemInfo[];
  /** Items shown (the list is capped for very large collections) */
  truncated: boolean;
}

export interface LibraryPiece {
  ref: string;
  location: string | null;
  text: string;
}

/** Ready-made instructions the user can pick for a collection. */
export const LIBRARY_INSTRUCTION_PRESETS: readonly { label: string; text: string }[] = [
  {
    label: 'Answer only from these documents',
    text: 'Answer only from the passages of this collection. If they do not contain the answer, say "I could not find that in the documents" and do not guess.',
  },
  {
    label: 'Use as background knowledge',
    text: 'Use the passages as background knowledge together with what you already know. Prefer the passages when they disagree with general knowledge.',
  },
  {
    label: 'Cite every fact',
    text: 'Back every fact you take from the passages with its number, like [2]. Quote numbers, dates and names exactly as written.',
  },
  {
    label: 'Tables and data',
    text: 'The passages are rows of tables written as "Column: value". Read the column names carefully, compute totals or averages only from the rows you were given, and say how many rows you used.',
  },
];

export interface LibraryHit {
  collectionId: string;
  collectionName: string;
  /** Where the text came from: a file path, a session title, or "dataset name #12" */
  ref: string;
  /** e.g. "lines 40–72", or null */
  location: string | null;
  text: string;
  /** Cosine similarity, 0–1 (higher = closer in meaning) */
  score: number;
}

export interface LibraryModelStatus {
  model: string;
  sizeMb: number;
  ollamaRunning: boolean;
  installed: boolean;
  /** Download in progress (0–1), or null */
  pulling: number | null;
  error: string | null;
}
