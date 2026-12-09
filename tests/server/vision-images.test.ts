import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type { ChatMessage, ImageRef } from '../../src/shared/protocol';
import { getDataDirOverride, restoreDataDirOverride, setDataDir } from '../../src/server/config';
import {
  collectImageIds,
  deleteImages,
  findImageFile,
  imageDimensions,
  imageFilePath,
  imagesDir,
  loadImageBase64,
  mimeTypeForImageFile,
  normalizeImageMimeType,
  saveImage,
  sniffImageMimeType,
  toImageBuffer,
} from '../../src/server/vision/images';
import { makeGif, makeJpeg, makePng, makeWebpVp8, makeWebpVp8l, makeWebpVp8x } from './vision-fixtures';

let dataDir: string;
let previous: string | null;

beforeAll(() => {
  previous = getDataDirOverride();
  dataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-images-'));
  setDataDir(dataDir);
});

afterAll(() => {
  restoreDataDirOverride(previous);
  fs.rmSync(dataDir, { recursive: true, force: true });
});

describe('imageDimensions', () => {
  it('reads PNG IHDR', () => {
    expect(imageDimensions(makePng(640, 480), 'image/png')).toEqual({ width: 640, height: 480 });
  });

  it('reads JPEG SOF0 and progressive SOF2, skipping other segments and fill bytes', () => {
    expect(imageDimensions(makeJpeg(1920, 1080), 'image/jpeg')).toEqual({ width: 1920, height: 1080 });
    expect(imageDimensions(makeJpeg(300, 200, 0xc2, 3), 'image/jpeg')).toEqual({ width: 300, height: 200 });
  });

  it('reads GIF and all WebP variants', () => {
    expect(imageDimensions(makeGif(32, 16), 'image/gif')).toEqual({ width: 32, height: 16 });
    expect(imageDimensions(makeWebpVp8x(1280, 800), 'image/webp')).toEqual({ width: 1280, height: 800 });
    expect(imageDimensions(makeWebpVp8(400, 300), 'image/webp')).toEqual({ width: 400, height: 300 });
    expect(imageDimensions(makeWebpVp8l(1000, 3000), 'image/webp')).toEqual({ width: 1000, height: 3000 });
  });

  it('detects the real format regardless of the declared type and rejects garbage', () => {
    expect(imageDimensions(makePng(10, 20), 'image/jpeg')).toEqual({ width: 10, height: 20 });
    expect(imageDimensions(Buffer.from('hello world, not an image'), 'image/png')).toBeNull();
    expect(imageDimensions(makePng(10, 20).subarray(0, 18), 'image/png')).toBeNull();
    expect(imageDimensions(Buffer.from([0xff, 0xd8, 0xff, 0xd9]), 'image/jpeg')).toBeNull();
    expect(imageDimensions(Buffer.alloc(0), 'image/png')).toBeNull();
  });
});

describe('format helpers', () => {
  it('sniffs signatures and normalizes mime types', () => {
    expect(sniffImageMimeType(makePng(1, 1))).toBe('image/png');
    expect(sniffImageMimeType(makeJpeg(1, 1))).toBe('image/jpeg');
    expect(sniffImageMimeType(makeGif(1, 1))).toBe('image/gif');
    expect(sniffImageMimeType(makeWebpVp8x(1, 1))).toBe('image/webp');
    expect(sniffImageMimeType(Buffer.from('BM....'))).toBeNull();
    expect(normalizeImageMimeType('IMAGE/JPG')).toBe('image/jpeg');
    expect(normalizeImageMimeType('image/png; charset=binary')).toBe('image/png');
    expect(normalizeImageMimeType('image/bmp')).toBeNull();
  });

  it('decodes base64 with data: prefixes and whitespace', () => {
    const png = makePng(2, 2);
    expect(toImageBuffer(`data:image/png;base64,${png.toString('base64').replace(/(.{10})/g, '$1\n')}`).equals(png)).toBe(true);
    expect(toImageBuffer(png)).toBe(png);
    expect(() => toImageBuffer('***')).toThrow(/not valid base64/);
    expect(() => toImageBuffer('   ')).toThrow(/empty/);
  });

  it('validates stored file names (no path traversal)', () => {
    expect(imageFilePath('img_0123456789abcdef.png')).toBe(path.join(imagesDir(), 'img_0123456789abcdef.png'));
    expect(imageFilePath('img_0123456789abcdef.jpeg')).not.toBeNull();
    expect(imageFilePath('../settings.json')).toBeNull();
    expect(imageFilePath('img_0123456789abcdef.png/../../x')).toBeNull();
    expect(imageFilePath('img_0123456789ABCDEF.png')).toBeNull();
    expect(imageFilePath('img_0123456789abcdef.svg')).toBeNull();
    expect(mimeTypeForImageFile('img_0123456789abcdef.jpg')).toBe('image/jpeg');
    expect(mimeTypeForImageFile('img_0123456789abcdef.webp')).toBe('image/webp');
  });
});

describe('saveImage / loadImageBase64', () => {
  it('saves a PNG buffer under <dataDir>/images and loads it back', async () => {
    const png = makePng(64, 32);
    const ref = await saveImage({ data: png, mimeType: 'image/png', source: 'browser', origin: 'http://localhost:5173/' });
    expect(ref).toEqual({
      id: expect.stringMatching(/^img_[a-f0-9]{16}$/),
      url: `/api/images/${ref.id}.png`,
      mimeType: 'image/png',
      width: 64,
      height: 32,
      source: 'browser',
      origin: 'http://localhost:5173/',
    });
    const file = path.join(dataDir, 'images', `${ref.id}.png`);
    expect(fs.readFileSync(file).equals(png)).toBe(true);
    expect(await loadImageBase64(ref)).toBe(png.toString('base64'));
    expect(await loadImageBase64(ref.id)).toBe(png.toString('base64'));
    expect(await loadImageBase64(`${ref.id}.png`)).toBe(png.toString('base64'));
    expect(fs.readdirSync(path.join(dataDir, 'images')).filter((f) => f.endsWith('.tmp'))).toEqual([]);
  });

  it('saves base64 JPEG data, corrects a wrong mime type and keeps origin null by default', async () => {
    const jpeg = makeJpeg(800, 600);
    const ref = await saveImage({ data: jpeg.toString('base64'), mimeType: 'image/png', source: 'user' });
    expect(ref).toMatchObject({ mimeType: 'image/jpeg', width: 800, height: 600, source: 'user', origin: null });
    expect(ref.url).toBe(`/api/images/${ref.id}.jpg`);
    expect(findImageFile(ref)).toBe(path.join(dataDir, 'images', `${ref.id}.jpg`));
  });

  it('stores GIF and WebP with their extensions', async () => {
    const gif = await saveImage({ data: makeGif(5, 6), mimeType: 'image/gif', source: 'file', origin: 'C:\\x\\a.gif' });
    const webp = await saveImage({ data: makeWebpVp8x(7, 8), mimeType: 'image/webp', source: 'screen' });
    expect(gif.url.endsWith('.gif')).toBe(true);
    expect([gif.width, gif.height]).toEqual([5, 6]);
    expect(webp.url.endsWith('.webp')).toBe(true);
    expect([webp.width, webp.height]).toEqual([7, 8]);
  });

  it('rejects unsupported, empty and invalid data', async () => {
    await expect(saveImage({ data: Buffer.from('BM fake bitmap'), mimeType: 'image/bmp', source: 'user' })).rejects.toThrow(
      /Unsupported image format \(image\/bmp\)/,
    );
    await expect(saveImage({ data: '', mimeType: 'image/png', source: 'user' })).rejects.toThrow(/empty/);
    await expect(saveImage({ data: '%%%', mimeType: 'image/png', source: 'user' })).rejects.toThrow(/base64/);
  });

  it('refuses invalid ids and reports missing files', async () => {
    await expect(loadImageBase64('../../settings')).rejects.toThrow(/Invalid image id/);
    await expect(loadImageBase64('img_ffffffffffffffff')).rejects.toThrow(/no longer exists/);
    expect(findImageFile('img_ffffffffffffffff')).toBeNull();
  });
});

describe('deleteImages / collectImageIds', () => {
  it('collects ids from user refs, tool images and displays, then deletes the files', async () => {
    const a = await saveImage({ data: makePng(1, 1), mimeType: 'image/png', source: 'user' });
    const b = await saveImage({ data: makePng(2, 2), mimeType: 'image/png', source: 'browser' });
    const c = await saveImage({ data: makePng(3, 3), mimeType: 'image/png', source: 'browser' });
    const bogus: ImageRef = { ...a, id: '../../evil' };
    const messages: ChatMessage[] = [
      { id: 'u', createdAt: 1, role: 'user', content: 'x', imageRefs: [a, bogus] },
      {
        id: 't1',
        createdAt: 2,
        role: 'tool',
        toolCallId: 'c1',
        toolName: 'take_screenshot',
        content: '',
        status: 'ok',
        display: { kind: 'image', images: [b], caption: null },
        durationMs: 1,
        images: [b],
      },
      {
        id: 't2',
        createdAt: 3,
        role: 'tool',
        toolCallId: 'c2',
        toolName: 'browser',
        content: '',
        status: 'ok',
        display: { kind: 'browser', action: 'screenshot', url: null, title: null, screenshot: c, consoleErrors: 0, summary: '' },
        durationMs: 1,
      },
      { id: 'n', createdAt: 4, role: 'notice', content: 'x', level: 'info' },
    ];
    const ids = collectImageIds(messages);
    expect(ids.sort()).toEqual([a.id, b.id, c.id].sort());
    expect(await deleteImages([...ids, 'not-an-id', '../x'])).toBe(3);
    for (const ref of [a, b, c]) expect(findImageFile(ref)).toBeNull();
    expect(await deleteImages(ids)).toBe(0);
  });
});
