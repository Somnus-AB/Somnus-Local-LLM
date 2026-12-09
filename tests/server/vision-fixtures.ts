import zlib from 'node:zlib';
import type { ModelInfo } from '../../src/shared/protocol';

/** Shared fixtures for the vision tests (valid image headers, model infos). */

function u16le(n: number): Buffer {
  const b = Buffer.alloc(2);
  b.writeUInt16LE(n);
  return b;
}

function u32le(n: number): Buffer {
  const b = Buffer.alloc(4);
  b.writeUInt32LE(n >>> 0);
  return b;
}

/** A complete, valid RGB PNG (decodable by real image decoders). */
export function makePng(width: number, height: number, rgb: [number, number, number] = [220, 30, 30]): Buffer {
  const chunk = (type: string, data: Buffer) => {
    const len = Buffer.alloc(4);
    len.writeUInt32BE(data.length);
    const typeAndData = Buffer.concat([Buffer.from(type, 'latin1'), data]);
    const crc = Buffer.alloc(4);
    crc.writeUInt32BE(zlib.crc32(typeAndData) >>> 0);
    return Buffer.concat([len, typeAndData, crc]);
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 2; // RGB
  const row = Buffer.alloc(1 + width * 3);
  for (let x = 0; x < width; x++) {
    row[1 + x * 3] = rgb[0];
    row[2 + x * 3] = rgb[1];
    row[3 + x * 3] = rgb[2];
  }
  const raw = Buffer.concat(Array.from({ length: height }, () => row));
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk('IHDR', ihdr),
    chunk('IDAT', zlib.deflateSync(raw)),
    chunk('IEND', Buffer.alloc(0)),
  ]);
}

/** JPEG header: SOI, APP0 (JFIF), a DQT stub, SOFn with the dimensions, EOI. */
export function makeJpeg(width: number, height: number, sof = 0xc0, fillBytes = 0): Buffer {
  return Buffer.from([
    0xff, 0xd8,
    0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00,
    0xff, 0xdb, 0x00, 0x04, 0x00, 0x00,
    ...new Array<number>(fillBytes).fill(0xff),
    0xff, sof, 0x00, 0x11, 0x08, height >> 8, height & 0xff, width >> 8, width & 0xff, 0x03, 0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01,
    0xff, 0xd9,
  ]);
}

export function makeGif(width: number, height: number): Buffer {
  return Buffer.concat([Buffer.from('GIF89a', 'latin1'), u16le(width), u16le(height), Buffer.from([0x00, 0x00, 0x00, 0x3b])]);
}

function riff(chunkType: string, payload: Buffer): Buffer {
  const padded = Buffer.concat([payload, Buffer.alloc(16)]);
  const body = Buffer.concat([Buffer.from('WEBP', 'latin1'), Buffer.from(chunkType, 'latin1'), u32le(padded.length), padded]);
  return Buffer.concat([Buffer.from('RIFF', 'latin1'), u32le(body.length), body]);
}

export function makeWebpVp8x(width: number, height: number): Buffer {
  const w = width - 1;
  const h = height - 1;
  return riff('VP8X', Buffer.from([0x10, 0, 0, 0, w & 0xff, (w >> 8) & 0xff, (w >> 16) & 0xff, h & 0xff, (h >> 8) & 0xff, (h >> 16) & 0xff]));
}

export function makeWebpVp8(width: number, height: number): Buffer {
  return riff('VP8 ', Buffer.concat([Buffer.from([0x30, 0x01, 0x00, 0x9d, 0x01, 0x2a]), u16le(width), u16le(height)]));
}

export function makeWebpVp8l(width: number, height: number): Buffer {
  const bits = ((width - 1) & 0x3fff) | (((height - 1) & 0x3fff) << 14);
  return riff('VP8L', Buffer.concat([Buffer.from([0x2f]), u32le(bits)]));
}

export function modelInfo(name: string, caps: Partial<ModelInfo['capabilities']>, extra: Partial<ModelInfo> = {}): ModelInfo {
  const capabilities = { completion: true, tools: false, thinking: false, vision: false, ...caps };
  return {
    name,
    family: name.split(':')[0],
    parameterSize: '8B',
    quantization: 'Q4_K_M',
    sizeBytes: 5_000_000_000,
    contextLength: 32768,
    capabilities,
    isCloud: /[:-]cloud$/.test(name),
    modifiedAt: '',
    supportedEfforts: capabilities.thinking ? ['off', 'low', 'medium', 'high'] : [],
    ...extra,
  };
}
