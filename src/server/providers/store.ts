import fs from 'node:fs';
import path from 'node:path';
import {
  PROVIDER_ID_RE,
  type ProviderAuth,
  type ProviderInput,
  type ProviderKind,
  type ProviderView,
} from '../../shared/providers';
import { HttpError } from '../security';

/**
 * Cloud provider settings in `<dataDir>/providers.json`. Keys are encrypted with the operating system's key store when
 * Somnus runs as the desktop app (Electron safeStorage: DPAPI on Windows, Keychain on macOS); when it runs from plain
 * Node they are stored as-is and the UI says so. Keys never leave the server: the page only sees `hasKey`/`keyHint`.
 */

export interface StoredProvider extends Omit<ProviderView, 'hasKey' | 'keyHint' | 'keyEncrypted'> {
  /** base64 of the encrypted key, or the plain key when `keyEncrypted` is false; '' = none */
  key: string;
  keyEncrypted: boolean;
  keyHint: string | null;
}

interface SafeStorage {
  isEncryptionAvailable(): boolean;
  encryptString(s: string): Buffer;
  decryptString(b: Buffer): string;
}

let safeStorage: SafeStorage | null | undefined;

/** Electron's safeStorage when running inside the desktop app, else null. */
async function loadSafeStorage(): Promise<SafeStorage | null> {
  if (safeStorage !== undefined) return safeStorage;
  safeStorage = null;
  if (process.versions.electron) {
    try {
      const mod = (await import('electron')) as unknown as { safeStorage?: SafeStorage; default?: { safeStorage?: SafeStorage } };
      const s = mod.safeStorage ?? mod.default?.safeStorage ?? null;
      if (s && s.isEncryptionAvailable()) safeStorage = s;
    } catch {
      safeStorage = null;
    }
  }
  return safeStorage;
}

const KINDS: readonly ProviderKind[] = ['anthropic', 'openai'];
const AUTHS: readonly ProviderAuth[] = ['bearer', 'api-key', 'x-api-key'];
const MAX_PROVIDERS = 12;

export class ProviderStore {
  private readonly file: string;
  private items: StoredProvider[] = [];

  constructor(dataDir: string) {
    this.file = path.join(dataDir, 'providers.json');
    this.load();
  }

  list(): ProviderView[] {
    return this.items.map(view);
  }

  get(id: string): StoredProvider | null {
    return this.items.find((p) => p.id === id) ?? null;
  }

  /** The key in clear text, for a request to the provider. */
  async key(id: string): Promise<string> {
    const p = this.get(id);
    if (!p || !p.key) return '';
    if (!p.keyEncrypted) return p.key;
    const s = await loadSafeStorage();
    if (!s) throw new Error(`The key for ${p.name} was saved by the desktop app and can only be read there. Open Somnus from its desktop shortcut, or enter the key again.`);
    return s.decryptString(Buffer.from(p.key, 'base64'));
  }

  async save(input: ProviderInput, existingId?: string): Promise<ProviderView> {
    const prev = existingId ? this.get(existingId) : null;
    if (existingId && !prev) throw new HttpError(404, 'That provider does not exist.');
    checkTypes(input);
    const id = (input.id ?? prev?.id ?? '').trim().toLowerCase();
    if (!PROVIDER_ID_RE.test(id)) throw new HttpError(400, 'The short name must be lower-case letters, digits or dashes (e.g. "anthropic").');
    if (id !== prev?.id && this.get(id)) throw new HttpError(409, `A provider called "${id}" already exists.`);
    if (!prev && this.items.length >= MAX_PROVIDERS) throw new HttpError(400, `At most ${MAX_PROVIDERS} providers.`);
    const kind = input.kind ?? prev?.kind;
    if (!kind || !KINDS.includes(kind)) throw new HttpError(400, 'Pick the API type: Anthropic or OpenAI-compatible.');
    const auth = input.auth ?? prev?.auth ?? (kind === 'anthropic' ? 'x-api-key' : 'bearer');
    if (!AUTHS.includes(auth)) throw new HttpError(400, 'Unknown key header.');
    const baseUrl = (input.baseUrl ?? prev?.baseUrl ?? '').trim().replace(/\/+$/, '');
    let url: URL;
    try {
      url = new URL(baseUrl);
    } catch {
      throw new HttpError(400, 'The base URL is not a valid address.');
    }
    if (url.protocol !== 'https:' && !isLoopback(url.hostname)) {
      throw new HttpError(400, 'Use an https:// address (plain http is only allowed for services on this PC), so the key is never sent unencrypted.');
    }
    if (/YOUR-RESOURCE/i.test(baseUrl)) throw new HttpError(400, 'Replace YOUR-RESOURCE in the base URL with the name of your Azure resource.');
    // A key belongs to the address it was saved for: a new address (another host) needs the key again, so a saved
    // key is never sent somewhere the user did not type it for.
    const movedHost = Boolean(prev && prev.key && originOf(prev.baseUrl) !== url.origin && input.apiKey === undefined);
    const models = [...new Set((input.models ?? prev?.models ?? []).map((m) => String(m).trim()).filter((m) => m && m.length <= 200 && !/\s/.test(m)))].slice(0, 100);
    const contextLength = Math.round(Number(input.contextLength ?? prev?.contextLength ?? 128_000));
    if (!Number.isFinite(contextLength) || contextLength < 2048 || contextLength > 10_000_000) throw new HttpError(400, 'The context window must be between 2,048 and 10,000,000 tokens.');
    const next: StoredProvider = {
      id,
      kind,
      name: (input.name ?? prev?.name ?? id).trim().slice(0, 60) || id,
      baseUrl,
      auth,
      apiVersion: (input.apiVersion ?? prev?.apiVersion ?? '').trim().slice(0, 40),
      models,
      contextLength,
      enabled: input.enabled ?? prev?.enabled ?? true,
      key: movedHost ? '' : (prev?.key ?? ''),
      keyEncrypted: movedHost ? false : (prev?.keyEncrypted ?? false),
      keyHint: movedHost ? null : (prev?.keyHint ?? null),
    };
    if (input.apiKey !== undefined) {
      const k = String(input.apiKey).trim();
      if (k.length > 4000 || /\s/.test(k)) throw new HttpError(400, 'That does not look like an API key.');
      if (!k) {
        next.key = '';
        next.keyEncrypted = false;
        next.keyHint = null;
      } else {
        const s = await loadSafeStorage();
        next.key = s ? s.encryptString(k).toString('base64') : k;
        next.keyEncrypted = Boolean(s);
        next.keyHint = k.slice(-4);
      }
    }
    this.items = prev ? this.items.map((p) => (p.id === prev.id ? next : p)) : [...this.items, next];
    this.persist();
    return view(next);
  }

  remove(id: string): void {
    if (!this.get(id)) throw new HttpError(404, 'That provider does not exist.');
    this.items = this.items.filter((p) => p.id !== id);
    this.persist();
  }

  private load(): void {
    try {
      const raw = JSON.parse(fs.readFileSync(this.file, 'utf8')) as { providers?: StoredProvider[] };
      this.items = Array.isArray(raw.providers) ? raw.providers.filter((p) => p && PROVIDER_ID_RE.test(p.id)) : [];
    } catch {
      this.items = [];
    }
  }

  private persist(): void {
    fs.mkdirSync(path.dirname(this.file), { recursive: true });
    const tmp = `${this.file}.tmp`;
    fs.writeFileSync(tmp, JSON.stringify({ providers: this.items }, null, 2), { encoding: 'utf8', mode: 0o600 });
    fs.renameSync(tmp, this.file);
  }
}

function view(p: StoredProvider): ProviderView {
  const { key, ...rest } = p;
  return { ...rest, hasKey: Boolean(key) };
}

function isLoopback(host: string): boolean {
  return host === 'localhost' || host === '[::1]' || host === '::1' || /^127(\.\d{1,3}){3}$/.test(host);
}

function originOf(url: string): string {
  try {
    return new URL(url).origin;
  } catch {
    return '';
  }
}

/** Wrong JSON types become a plain 400, not a crash ("enabled": "false" must not count as on). */
function checkTypes(input: ProviderInput): void {
  const raw = input as Record<string, unknown>;
  for (const field of ['id', 'kind', 'name', 'baseUrl', 'auth', 'apiVersion', 'apiKey']) {
    if (raw[field] !== undefined && typeof raw[field] !== 'string') throw new HttpError(400, `"${field}" must be text.`);
  }
  if (raw.models !== undefined && !(Array.isArray(raw.models) && raw.models.every((m) => typeof m === 'string'))) {
    throw new HttpError(400, '"models" must be a list of model names.');
  }
  if (raw.enabled !== undefined && typeof raw.enabled !== 'boolean') throw new HttpError(400, '"enabled" must be true or false.');
  if (raw.contextLength !== undefined && typeof raw.contextLength !== 'number') throw new HttpError(400, '"contextLength" must be a number.');
}
