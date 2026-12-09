import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import readline from 'node:readline';

/**
 * One collection's vectors, in memory and on disk. Vectors are normalised when added, so similarity is a plain dot
 * product, and search is a full scan: fast enough for tens of thousands of pieces, and no database to install.
 *
 * On disk: `chunks.jsonl` (one row per piece, same order as the vectors) and `vectors.bin` (Float32, little-endian,
 * `dims` numbers per row). Both are written in pieces: a joined string of a big collection can exceed V8's limit.
 */

export interface ChunkRow {
  /** The item the piece came from (file, session, dataset example); all its pieces share it */
  key: string;
  ref: string;
  location: string | null;
  text: string;
}

export interface ScoredRow extends ChunkRow {
  score: number;
}

const CHUNKS_FILE = 'chunks.jsonl';
const VECTORS_FILE = 'vectors.bin';

export class VectorIndex {
  rows: ChunkRow[] = [];
  private data = new Float32Array(0);
  private count = 0;

  constructor(readonly dims: number) {}

  get size(): number {
    return this.count;
  }

  add(rows: readonly ChunkRow[], vectors: readonly (readonly number[])[]): void {
    if (rows.length !== vectors.length) throw new Error(`${rows.length} rows but ${vectors.length} vectors`);
    this.reserve(this.count + rows.length);
    rows.forEach((row, i) => {
      const v = vectors[i];
      if (v.length !== this.dims) throw new Error(`Vector has ${v.length} numbers, the collection uses ${this.dims}`);
      let norm = 0;
      for (const x of v) norm += x * x;
      norm = Math.sqrt(norm) || 1;
      const offset = this.count * this.dims;
      for (let d = 0; d < this.dims; d++) this.data[offset + d] = v[d] / norm;
      this.rows.push(row);
      this.count++;
    });
  }

  /** Drops every piece whose key matches; returns how many were removed. */
  remove(match: (key: string) => boolean): number {
    let write = 0;
    for (let read = 0; read < this.count; read++) {
      if (match(this.rows[read].key)) continue;
      if (write !== read) {
        this.rows[write] = this.rows[read];
        this.data.copyWithin(write * this.dims, read * this.dims, (read + 1) * this.dims);
      }
      write++;
    }
    const removed = this.count - write;
    this.rows.length = write;
    this.count = write;
    return removed;
  }

  search(query: readonly number[], limit: number, minScore = 0): ScoredRow[] {
    if (query.length !== this.dims || this.count === 0) return [];
    let norm = 0;
    for (const x of query) norm += x * x;
    norm = Math.sqrt(norm) || 1;
    const q = Float32Array.from(query, (x) => x / norm);
    const best: { i: number; score: number }[] = [];
    for (let i = 0; i < this.count; i++) {
      const offset = i * this.dims;
      let dot = 0;
      for (let d = 0; d < this.dims; d++) dot += q[d] * this.data[offset + d];
      if (dot < minScore) continue;
      if (best.length < limit) {
        best.push({ i, score: dot });
        best.sort((a, b) => b.score - a.score);
      } else if (dot > best[best.length - 1].score) {
        best[best.length - 1] = { i, score: dot };
        best.sort((a, b) => b.score - a.score);
      }
    }
    return best.map(({ i, score }) => ({ ...this.rows[i], score }));
  }

  async save(dir: string): Promise<void> {
    await fsp.mkdir(dir, { recursive: true });
    const tmpChunks = path.join(dir, `${CHUNKS_FILE}.tmp`);
    const tmpVectors = path.join(dir, `${VECTORS_FILE}.tmp`);
    const fh = await fsp.open(tmpChunks, 'w');
    try {
      for (let i = 0; i < this.count; i += 1000) {
        await fh.write(this.rows.slice(i, i + 1000).map((r) => JSON.stringify(r) + '\n').join(''), null, 'utf8');
      }
    } finally {
      await fh.close();
    }
    const used = this.data.subarray(0, this.count * this.dims);
    await fsp.writeFile(tmpVectors, Buffer.from(used.buffer, used.byteOffset, used.byteLength));
    await fsp.rename(tmpChunks, path.join(dir, CHUNKS_FILE));
    await fsp.rename(tmpVectors, path.join(dir, VECTORS_FILE));
  }

  /** Reads a saved index; an empty index when nothing was saved yet. Throws when the two files disagree. */
  static async load(dir: string, dims: number): Promise<VectorIndex> {
    const index = new VectorIndex(dims);
    const chunksFile = path.join(dir, CHUNKS_FILE);
    const vectorsFile = path.join(dir, VECTORS_FILE);
    if (!fs.existsSync(chunksFile) || !fs.existsSync(vectorsFile)) return index;
    const rows: ChunkRow[] = [];
    const lines = readline.createInterface({ input: fs.createReadStream(chunksFile, { encoding: 'utf8' }), crlfDelay: Infinity });
    for await (const line of lines) if (line.trim()) rows.push(JSON.parse(line) as ChunkRow);
    const buf = await fsp.readFile(vectorsFile);
    // Copy into a fresh, 4-byte-aligned buffer: a Buffer may start at any offset of a shared pool.
    const floats = new Float32Array(buf.byteLength / 4);
    new Uint8Array(floats.buffer).set(buf);
    if (floats.length !== rows.length * dims) {
      throw new Error(`The saved index is damaged (${rows.length} pieces, ${floats.length / dims} vectors). Update the collection to rebuild it.`);
    }
    index.reserve(rows.length);
    index.data.set(floats);
    index.rows = rows;
    index.count = rows.length;
    return index;
  }

  private reserve(rows: number): void {
    const needed = rows * this.dims;
    if (needed <= this.data.length) return;
    const next = new Float32Array(Math.max(needed, this.data.length * 2, this.dims * 256));
    next.set(this.data.subarray(0, this.count * this.dims));
    this.data = next;
  }
}
