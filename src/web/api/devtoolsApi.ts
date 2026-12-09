import type { BrowserInfoResponse, ImageRef, TerminalBufferResponse, TerminalInfo } from '../../shared/protocol';
import { request } from './rest';

/** REST calls for the Terminal / Browser panels (SPEC-PHASE2 §P8, SPEC-PHASE3 §3) and Settings → About (§8). */

const enc = encodeURIComponent;

const EXTENSIONS: Record<string, string> = {
  'image/png': 'png',
  'image/jpeg': 'jpg',
  'image/webp': 'webp',
  'image/gif': 'gif',
};

/** GET /api/about — facts for Settings → About (SPEC-PHASE3 §8 / §7.3). */
export interface AboutInfo {
  /** "Somnus AI DevTool" */
  name: string;
  /** App version (package.json) */
  version: string;
  /** Absolute data folder (default ~/.localclaude) */
  dataDir: string;
  /** process.platform of the server */
  platform: string;
  /** process.arch of the server */
  arch: string;
  /** process.versions.node */
  nodeVersion: string;
  /** process.versions.electron when the server runs inside the desktop app, else null */
  electronVersion: string | null;
}

export const devtoolsApi = {
  /** GET /api/terminals[?sessionId=] */
  listTerminals: (sessionId?: string) =>
    request<TerminalInfo[]>('GET', `/api/terminals${sessionId ? `?sessionId=${enc(sessionId)}` : ''}`),

  /** GET /api/terminals/:id/buffer — last ≤ 256 KB of raw pty data for xterm replay */
  terminalBuffer: (id: string) => request<TerminalBufferResponse>('GET', `/api/terminals/${enc(id)}/buffer`),

  /** GET /api/browser/:sessionId — browser state + console entries */
  browserInfo: (sessionId: string) => request<BrowserInfoResponse>('GET', `/api/browser/${enc(sessionId)}`),

  /** GET /api/about — app name, version, data folder and runtime */
  about: () => request<AboutInfo>('GET', '/api/about', undefined, { timeoutMs: 10_000 }),
  /** GET /api/legal/eula | notices — the licence agreement or the third-party notices as plain text */
  legal: (doc: 'eula' | 'notices') => request<{ text: string }>('GET', `/api/legal/${doc}`, undefined, { timeoutMs: 10_000 }),

  /**
   * Downloads a stored image (`GET /api/images/<file>`, served without the X-LocalClaude header) as a File,
   * e.g. to attach a browser screenshot to the composer.
   */
  async imageFile(image: ImageRef, name?: string): Promise<File> {
    let res: Response;
    try {
      res = await fetch(image.url, { cache: 'force-cache' });
    } catch {
      throw new Error("Can't reach the Somnus AI DevTool server to load the image.");
    }
    if (!res.ok) throw new Error(`Couldn't load the image (HTTP ${res.status}).`);
    const blob = await res.blob();
    const type = image.mimeType || blob.type || 'image/png';
    const ext = EXTENSIONS[type] ?? 'png';
    return new File([blob], name ?? `${image.id}.${ext}`, { type });
  },
};

export type DevtoolsApi = typeof devtoolsApi;

/** File extension for an image mime type ("png" when unknown). */
export function imageExtension(mimeType: string): string {
  return EXTENSIONS[mimeType] ?? 'png';
}
