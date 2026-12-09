import { CLIENT_HEADER } from '../../shared/protocol';
import type { CleanExportFormat, CleanResult, CleanSummary } from '../../shared/clean';
import type { LibraryCollection } from '../../shared/library';
import { ApiError, request } from './rest';

/** Clean data REST (server: src/server/routes/clean.ts). */

const enc = encodeURIComponent;

async function errorFrom(res: Response): Promise<ApiError> {
  try {
    const data = (await res.json()) as { error?: unknown };
    if (typeof data.error === 'string') return new ApiError(data.error, res.status);
  } catch {
    /* not JSON */
  }
  return new ApiError(res.statusText || `Request failed (HTTP ${res.status})`, res.status);
}

export const cleanApi = {
  /** Sends the file as-is; the server finds and cleans its tables and text. */
  async upload(file: File, signal?: AbortSignal): Promise<CleanResult> {
    let res: Response;
    try {
      res = await fetch(`/api/clean?name=${enc(file.name)}`, {
        method: 'POST',
        headers: { [CLIENT_HEADER]: '1', 'Content-Type': 'application/octet-stream', Accept: 'application/json' },
        body: file,
        signal,
        cache: 'no-store',
      });
    } catch (err) {
      if (signal?.aborted) throw err;
      throw new ApiError("Can't reach the Somnus AI DevTool server. Is it running?", 0);
    }
    if (!res.ok) throw await errorFrom(res);
    return (await res.json()) as CleanResult;
  },
  list: () => request<CleanSummary[]>('GET', '/api/clean'),
  get: (id: string) => request<CleanResult>('GET', `/api/clean/${enc(id)}`),
  remove: (id: string) => request<{ ok: true }>('DELETE', `/api/clean/${enc(id)}`),
  toLibrary: (id: string, opts: { collectionId?: string; name?: string }) =>
    request<{ collection: LibraryCollection; started: boolean; message: string }>('POST', `/api/clean/${enc(id)}/library`, opts),
  /** Downloads an export through the browser's normal download (the request needs the client header, so no plain link). */
  async download(id: string, format: CleanExportFormat, table?: number): Promise<void> {
    const q = `format=${format}${table !== undefined ? `&table=${table}` : ''}`;
    const res = await fetch(`/api/clean/${enc(id)}/export?${q}`, { headers: { [CLIENT_HEADER]: '1' }, cache: 'no-store' });
    if (!res.ok) throw await errorFrom(res);
    const blob = await res.blob();
    const name = fileNameFrom(res.headers.get('Content-Disposition')) ?? `clean.${format}`;
    const url = URL.createObjectURL(blob);
    try {
      const a = document.createElement('a');
      a.href = url;
      a.download = name;
      document.body.appendChild(a);
      a.click();
      a.remove();
    } finally {
      window.setTimeout(() => URL.revokeObjectURL(url), 10_000);
    }
  },
};

export function fileNameFrom(disposition: string | null): string | null {
  if (!disposition) return null;
  const star = /filename\*=UTF-8''([^;]+)/i.exec(disposition);
  if (star) {
    try {
      return decodeURIComponent(star[1]);
    } catch {
      /* fall through */
    }
  }
  return /filename="([^"]+)"/i.exec(disposition)?.[1] ?? null;
}
