import { randomBytes } from 'node:crypto';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import type { ChatMessage, ImageRef, Session } from '../../shared/protocol';
import { getDataDir, withFsRetry } from '../config';

/**
 * Image storage for Phase 2 vision (SPEC-PHASE2 §P5): `<dataDir>/images/<id>.<ext>` with `id = img_<16 hex>`,
 * served by the server at `/api/images/<id>.<ext>`.
 */

export const SUPPORTED_IMAGE_MIME_TYPES = ['image/png', 'image/jpeg', 'image/webp', 'image/gif'] as const;
export type SupportedImageMimeType = (typeof SUPPORTED_IMAGE_MIME_TYPES)[number];

/** Largest image the server stores (tool screenshots of very tall pages stay well below this). */
export const MAX_IMAGE_BYTES = 25 * 1024 * 1024;

/** Valid image ids: `img_` + 16 lowercase hex characters. */
export const IMAGE_ID_RE = /^img_[a-f0-9]{16}$/;
/** Valid stored file names (what GET /api/images/:file accepts). */
export const IMAGE_FILE_RE = /^img_[a-f0-9]{16}\.(png|jpe?g|webp|gif)$/;

const EXT_BY_MIME: Record<SupportedImageMimeType, string> = {
  'image/png': 'png',
  'image/jpeg': 'jpg',
  'image/webp': 'webp',
  'image/gif': 'gif',
};
const MIME_BY_EXT: Record<string, SupportedImageMimeType> = {
  png: 'image/png',
  jpg: 'image/jpeg',
  jpeg: 'image/jpeg',
  webp: 'image/webp',
  gif: 'image/gif',
};
const ALL_EXTENSIONS = ['png', 'jpg', 'jpeg', 'webp', 'gif'];

export function imagesDir(): string {
  return path.join(getDataDir(), 'images');
}

/** 'image/jpg' → 'image/jpeg', lower-cased, parameters dropped. Returns null for unsupported types. */
export function normalizeImageMimeType(mimeType: string | null | undefined): SupportedImageMimeType | null {
  const m = String(mimeType ?? '')
    .split(';')[0]
    .trim()
    .toLowerCase();
  const normalized = m === 'image/jpg' || m === 'image/pjpeg' ? 'image/jpeg' : m;
  return (SUPPORTED_IMAGE_MIME_TYPES as readonly string[]).includes(normalized) ? (normalized as SupportedImageMimeType) : null;
}

export function extensionForMimeType(mimeType: string): string | null {
  const m = normalizeImageMimeType(mimeType);
  return m ? EXT_BY_MIME[m] : null;
}

export function mimeTypeForExtension(ext: string): SupportedImageMimeType | null {
  return MIME_BY_EXT[ext.replace(/^\./, '').toLowerCase()] ?? null;
}

/** Detects PNG / JPEG / GIF / WebP from the file signature. */
export function sniffImageMimeType(buf: Buffer): SupportedImageMimeType | null {
  if (buf.length >= 8 && buf.readUInt32BE(0) === 0x89504e47 && buf.readUInt32BE(4) === 0x0d0a1a0a) return 'image/png';
  if (buf.length >= 3 && buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) return 'image/jpeg';
  if (buf.length >= 6 && (buf.toString('latin1', 0, 6) === 'GIF87a' || buf.toString('latin1', 0, 6) === 'GIF89a')) return 'image/gif';
  if (buf.length >= 12 && buf.toString('latin1', 0, 4) === 'RIFF' && buf.toString('latin1', 8, 12) === 'WEBP') return 'image/webp';
  return null;
}

function pngDimensions(buf: Buffer): { width: number; height: number } | null {
  // signature (8) + IHDR length (4) + "IHDR" (4) + width (4) + height (4)
  if (buf.length < 24 || buf.toString('latin1', 12, 16) !== 'IHDR') return null;
  return { width: buf.readUInt32BE(16), height: buf.readUInt32BE(20) };
}

const JPEG_SOF_MARKERS = new Set([0xc0, 0xc1, 0xc2, 0xc3, 0xc5, 0xc6, 0xc7, 0xc9, 0xca, 0xcb, 0xcd, 0xce, 0xcf]);

function jpegDimensions(buf: Buffer): { width: number; height: number } | null {
  if (buf.length < 4 || buf[0] !== 0xff || buf[1] !== 0xd8) return null;
  let pos = 2;
  while (pos < buf.length) {
    if (buf[pos] !== 0xff) return null;
    // fill bytes
    while (pos < buf.length && buf[pos] === 0xff) pos++;
    if (pos >= buf.length) return null;
    const marker = buf[pos];
    pos++;
    // markers without a length field
    if (marker === 0xd8 || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) continue;
    if (marker === 0xd9 || marker === 0xda) return null; // end of image / start of scan before any SOF
    if (pos + 2 > buf.length) return null;
    const length = buf.readUInt16BE(pos);
    if (length < 2) return null;
    if (JPEG_SOF_MARKERS.has(marker)) {
      if (pos + 7 > buf.length) return null;
      return { height: buf.readUInt16BE(pos + 3), width: buf.readUInt16BE(pos + 5) };
    }
    pos += length;
  }
  return null;
}

function gifDimensions(buf: Buffer): { width: number; height: number } | null {
  if (buf.length < 10) return null;
  return { width: buf.readUInt16LE(6), height: buf.readUInt16LE(8) };
}

function webpDimensions(buf: Buffer): { width: number; height: number } | null {
  if (buf.length < 30) return null;
  const chunk = buf.toString('latin1', 12, 16);
  if (chunk === 'VP8X') {
    const width = 1 + (buf[24] | (buf[25] << 8) | (buf[26] << 16));
    const height = 1 + (buf[27] | (buf[28] << 8) | (buf[29] << 16));
    return { width, height };
  }
  if (chunk === 'VP8 ') {
    // frame tag (3) + start code 9d 01 2a, then 14-bit width/height
    if (buf[23] !== 0x9d || buf[24] !== 0x01 || buf[25] !== 0x2a) return null;
    return { width: buf.readUInt16LE(26) & 0x3fff, height: buf.readUInt16LE(28) & 0x3fff };
  }
  if (chunk === 'VP8L') {
    if (buf[20] !== 0x2f) return null;
    const b1 = buf[21];
    const b2 = buf[22];
    const b3 = buf[23];
    const b4 = buf[24];
    const width = 1 + (((b2 & 0x3f) << 8) | b1);
    const height = 1 + (((b4 & 0x0f) << 10) | (b3 << 2) | ((b2 & 0xc0) >> 6));
    return { width, height };
  }
  return null;
}

/** Width/height from the PNG IHDR, JPEG SOF, GIF screen descriptor or WebP (VP8/VP8L/VP8X) header. */
export function imageDimensions(buf: Buffer, mimeType: string): { width: number; height: number } | null {
  if (!Buffer.isBuffer(buf) || buf.length === 0) return null;
  const type = sniffImageMimeType(buf) ?? normalizeImageMimeType(mimeType);
  let dims: { width: number; height: number } | null = null;
  try {
    switch (type) {
      case 'image/png':
        dims = pngDimensions(buf);
        break;
      case 'image/jpeg':
        dims = jpegDimensions(buf);
        break;
      case 'image/gif':
        dims = gifDimensions(buf);
        break;
      case 'image/webp':
        dims = webpDimensions(buf);
        break;
      default:
        dims = null;
    }
  } catch {
    dims = null;
  }
  if (!dims || !(dims.width > 0) || !(dims.height > 0)) return null;
  return dims;
}

/** Raw bytes from a Buffer or a base64 string (a `data:…;base64,` prefix and whitespace are tolerated). */
export function toImageBuffer(data: Buffer | string): Buffer {
  if (Buffer.isBuffer(data)) return data;
  if (typeof data !== 'string') throw new Error('Image data must be a Buffer or a base64 string.');
  let s = data.trim();
  const dataUrl = /^data:[^,]*,/.exec(s);
  if (dataUrl) s = s.slice(dataUrl[0].length);
  s = s.replace(/\s+/g, '');
  if (!s) throw new Error('The image is empty.');
  if (!/^[A-Za-z0-9+/_-]+={0,2}$/.test(s)) throw new Error('The image data is not valid base64.');
  return Buffer.from(s, 'base64');
}

function newImageId(): string {
  return `img_${randomBytes(8).toString('hex')}`;
}

export interface SaveImageInput {
  /** Raw bytes or base64 (no data: prefix needed) */
  data: Buffer | string;
  mimeType: string;
  source: ImageRef['source'];
  /** original file path ('file') or page URL ('browser') */
  origin?: string | null;
}

/**
 * Stores an image and returns its ImageRef. The real format is detected from the bytes (a wrong `mimeType` is
 * corrected). Throws a friendly Error for empty, oversized or unsupported data (only PNG, JPEG, WebP and GIF).
 */
export async function saveImage(img: SaveImageInput): Promise<ImageRef> {
  const buf = toImageBuffer(img.data);
  if (buf.length === 0) throw new Error('The image is empty.');
  if (buf.length > MAX_IMAGE_BYTES) {
    throw new Error(`The image is too large (${Math.round(buf.length / 1024 / 1024)} MB; at most ${MAX_IMAGE_BYTES / 1024 / 1024} MB).`);
  }
  const mimeType = sniffImageMimeType(buf) ?? null;
  if (!mimeType) {
    const declared = String(img.mimeType ?? '').trim() || 'unknown type';
    throw new Error(`Unsupported image format (${declared}). Only PNG, JPEG, WebP and GIF images are supported.`);
  }
  const ext = EXT_BY_MIME[mimeType];
  const dims = imageDimensions(buf, mimeType);
  const dir = imagesDir();
  await fsp.mkdir(dir, { recursive: true });

  let id = newImageId();
  for (let i = 0; i < 5 && fs.existsSync(path.join(dir, `${id}.${ext}`)); i++) id = newImageId();
  const file = path.join(dir, `${id}.${ext}`);
  const tmp = `${file}.${process.pid}.${randomBytes(4).toString('hex')}.tmp`;
  try {
    await fsp.writeFile(tmp, buf);
    await withFsRetry(() => fsp.rename(tmp, file));
  } catch (err) {
    await fsp.rm(tmp, { force: true }).catch(() => {});
    throw err;
  }

  const origin = typeof img.origin === 'string' && img.origin.trim() ? img.origin.trim() : null;
  return {
    id,
    url: `/api/images/${id}.${ext}`,
    mimeType,
    width: dims?.width ?? null,
    height: dims?.height ?? null,
    source: img.source,
    origin,
  };
}

/**
 * Absolute path of a stored image file for GET /api/images/:file, or null when the name is invalid (anything but
 * `img_<16 hex>.<png|jpg|jpeg|webp|gif>` — prevents path traversal). Does not check that the file exists.
 */
export function imageFilePath(file: string): string | null {
  if (typeof file !== 'string' || !IMAGE_FILE_RE.test(file)) return null;
  return path.join(imagesDir(), file);
}

/** Content type for a stored file name (by extension). */
export function mimeTypeForImageFile(file: string): SupportedImageMimeType | null {
  const m = /\.([a-z]+)$/i.exec(file);
  return m ? mimeTypeForExtension(m[1]) : null;
}

function idFrom(refOrId: ImageRef | string): { id: string; preferredExt: string | null } {
  if (typeof refOrId === 'string') {
    const s = refOrId.trim();
    const fileMatch = /^(img_[a-f0-9]{16})\.([a-z]+)$/.exec(s);
    if (fileMatch) return { id: fileMatch[1], preferredExt: fileMatch[2] };
    return { id: s, preferredExt: null };
  }
  const urlExt = /\.([a-z]+)$/i.exec(refOrId?.url ?? '')?.[1]?.toLowerCase() ?? null;
  return { id: String(refOrId?.id ?? ''), preferredExt: urlExt ?? extensionForMimeType(refOrId?.mimeType ?? '') };
}

/** Finds the stored file of an image id (any supported extension). */
export function findImageFile(refOrId: ImageRef | string): string | null {
  const { id, preferredExt } = idFrom(refOrId);
  if (!IMAGE_ID_RE.test(id)) return null;
  const dir = imagesDir();
  const exts = preferredExt ? [preferredExt, ...ALL_EXTENSIONS.filter((e) => e !== preferredExt)] : ALL_EXTENSIONS;
  for (const ext of exts) {
    if (!ALL_EXTENSIONS.includes(ext)) continue;
    const file = path.join(dir, `${id}.${ext}`);
    try {
      if (fs.statSync(file).isFile()) return file;
    } catch {
      /* try the next extension */
    }
  }
  return null;
}

/** Base64 of a stored image. Throws when the id is invalid or the file is missing. */
export async function loadImageBase64(refOrId: ImageRef | string): Promise<string> {
  const { id } = idFrom(refOrId);
  if (!IMAGE_ID_RE.test(id)) throw new Error(`Invalid image id "${String(id).slice(0, 60)}".`);
  const file = findImageFile(refOrId);
  if (!file) throw new Error(`The image ${id} no longer exists on disk.`);
  const buf = await fsp.readFile(file);
  return buf.toString('base64');
}

/** Deletes the stored files of these image ids (invalid ids are ignored). Returns the number of files removed. */
export async function deleteImages(ids: Iterable<string>): Promise<number> {
  let removed = 0;
  const dir = imagesDir();
  for (const id of new Set(ids)) {
    if (typeof id !== 'string' || !IMAGE_ID_RE.test(id)) continue;
    for (const ext of ALL_EXTENSIONS) {
      const file = path.join(dir, `${id}.${ext}`);
      try {
        await withFsRetry(() => fsp.unlink(file));
        removed++;
      } catch {
        /* not there */
      }
    }
  }
  return removed;
}

/**
 * Ids of every stored image referenced by a session: user attachments (imageRefs), tool result images and the refs
 * inside `image` / `browser` tool displays. Used to delete a session's images together with the session.
 */
export function collectImageIds(sessionOrMessages: Session | ChatMessage[]): string[] {
  const messages = Array.isArray(sessionOrMessages) ? sessionOrMessages : (sessionOrMessages?.messages ?? []);
  const ids = new Set<string>();
  const add = (ref: ImageRef | null | undefined) => {
    if (ref && typeof ref.id === 'string' && IMAGE_ID_RE.test(ref.id)) ids.add(ref.id);
  };
  for (const m of messages) {
    if (m.role === 'user') {
      for (const ref of m.imageRefs ?? []) add(ref);
    } else if (m.role === 'tool') {
      for (const ref of m.images ?? []) add(ref);
      const d = m.display;
      if (d?.kind === 'image') for (const ref of d.images ?? []) add(ref);
      else if (d?.kind === 'browser') add(d.screenshot);
    }
  }
  return [...ids];
}
