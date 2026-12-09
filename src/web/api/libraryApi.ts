import type { LibraryCollection, LibraryDetails, LibraryHit, LibraryModelStatus, LibraryPiece, LibrarySource } from '../../shared/library';
import type { LibraryPassage } from '../../shared/protocol';
import { request } from './rest';

/** Library (local vector database) REST: collections, updates, search and the embedding model. */

const enc = encodeURIComponent;

export const libraryApi = {
  list: () => request<LibraryCollection[]>('GET', '/api/library/collections'),
  create: (name: string, sources: LibrarySource[]) => request<LibraryCollection>('POST', '/api/library/collections', { name, sources }),
  remove: (id: string) => request<{ ok: true }>('DELETE', `/api/library/collections/${enc(id)}`),
  update: (id: string) => request<LibraryCollection>('POST', `/api/library/collections/${enc(id)}/update`, {}),
  stop: (id: string) => request<LibraryCollection>('POST', `/api/library/collections/${enc(id)}/stop`, {}),
  search: (query: string, limit = 10) => request<LibraryHit[]>('POST', '/api/library/search', { query, limit }, { timeoutMs: 60_000 }),
  edit: (id: string, patch: { name?: string; instructions?: string }) => request<LibraryCollection>('PATCH', `/api/library/collections/${enc(id)}`, patch),
  details: (id: string) => request<LibraryDetails>('GET', `/api/library/collections/${enc(id)}/details`),
  pieces: (id: string, key: string) => request<LibraryPiece[]>('GET', `/api/library/collections/${enc(id)}/pieces?key=${enc(key)}`),
  addSources: (id: string, sources: LibrarySource[]) => request<LibraryCollection>('POST', `/api/library/collections/${enc(id)}/sources`, { sources }),
  /** `source` is the source as the UI shows it: the server refuses if the list changed meanwhile. */
  removeSource: (id: string, index: number, source: LibrarySource) =>
    request<LibraryCollection>('DELETE', `/api/library/collections/${enc(id)}/sources/${index}?expect=${encodeURIComponent(JSON.stringify(source))}`),
  preview: (id: string, query: string) =>
    request<{ passages: LibraryPassage[]; note: string | null; prompt: string }>('POST', `/api/library/collections/${enc(id)}/preview`, { query }, { timeoutMs: 60_000 }),
  model: () => request<LibraryModelStatus>('GET', '/api/library/model'),
  installModel: () => request<LibraryModelStatus>('POST', '/api/library/model/install', {}),
};
