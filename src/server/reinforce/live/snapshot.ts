import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';

/**
 * SPEC-PHASE3.md §22.4: the train snapshot keeps the NEWEST observation lines within two caps — a line count and a byte
 * budget — and is written in chunks. Observations with order books and context run to ~20 KB each; 50 000 of them would
 * be ~1 GB, more than a V8 string can hold ("Invalid string length") and more than a builder can read.
 */

/** Hard ceiling of the train snapshot in bytes (UTF-16 code units ≈ characters). */
export const TRAIN_SNAPSHOT_MAX_BYTES = 160 * 1024 * 1024;

/** A tail of lines bounded by count and total size: pushing beyond either cap drops the OLDEST lines. */
export class SnapshotTail {
  private buf: string[] = [];
  private head = 0;
  private bytes = 0;

  constructor(
    readonly maxLines: number,
    readonly maxBytes: number,
  ) {}

  push(line: string): void {
    this.buf.push(line);
    this.bytes += line.length + 1;
    while (this.buf.length - this.head > this.maxLines || (this.bytes > this.maxBytes && this.buf.length - this.head > 1)) {
      this.bytes -= this.buf[this.head].length + 1;
      this.buf[this.head] = '';
      this.head++;
    }
    // compact the dropped prefix now and then so the array does not grow without bound
    if (this.head > 4096 && this.head > this.buf.length / 2) {
      this.buf = this.buf.slice(this.head);
      this.head = 0;
    }
  }

  get length(): number {
    return this.buf.length - this.head;
  }

  lines(): string[] {
    return this.buf.slice(this.head);
  }
}

/** Writes lines (each followed by "\n") to `file` through a temp file in chunks, then renames — never one giant string. */
export async function writeLinesAtomic(file: string, lines: readonly string[], chunkLines = 500): Promise<void> {
  await fsp.mkdir(path.dirname(file), { recursive: true });
  const tmp = `${file}.${process.pid}.${Date.now().toString(36)}.tmp`;
  const out = fs.createWriteStream(tmp, { encoding: 'utf8' });
  try {
    await new Promise<void>((resolve, reject) => {
      out.on('error', reject);
      out.on('open', resolve);
    });
    for (let i = 0; i < lines.length; i += chunkLines) {
      const chunk = `${lines.slice(i, i + chunkLines).join('\n')}\n`;
      if (!out.write(chunk)) await new Promise<void>((resolve) => out.once('drain', resolve));
    }
    await new Promise<void>((resolve, reject) => {
      out.on('error', reject);
      out.end(resolve);
    });
    await fsp.rename(tmp, file);
  } catch (err) {
    await fsp.rm(tmp, { force: true }).catch(() => undefined);
    throw err;
  }
}
