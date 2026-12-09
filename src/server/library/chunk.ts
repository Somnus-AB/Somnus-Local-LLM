/**
 * Splits text into overlapping pieces for embedding. Pieces follow line breaks, so a hit can point at "lines 40–72"
 * and code is never cut mid-line unless a single line is longer than a piece.
 */

export interface TextChunk {
  text: string;
  /** 1-based, inclusive */
  startLine: number;
  endLine: number;
}

export interface ChunkOptions {
  /** Target size of a piece in characters (default 1,200, roughly 300 tokens) */
  maxChars?: number;
  /** Characters repeated from the end of the previous piece (default 200), so a sentence on the border is in both */
  overlapChars?: number;
}

export function chunkText(text: string, opts: ChunkOptions = {}): TextChunk[] {
  const maxChars = Math.max(200, opts.maxChars ?? 1200);
  const overlap = Math.max(0, Math.min(maxChars / 2, opts.overlapChars ?? 200));
  const lines = text.replace(/\r\n?/g, '\n').split('\n');
  const chunks: TextChunk[] = [];
  let start = 0;
  while (start < lines.length) {
    let end = start;
    let size = 0;
    // Take whole lines until the piece is full; always at least one line.
    while (end < lines.length && (end === start || size + lines[end].length + 1 <= maxChars)) {
      size += lines[end].length + 1;
      end++;
    }
    // Trailing blank lines are not part of the piece, so "lines 1–2" points at real text.
    let last = end;
    while (last > start + 1 && !lines[last - 1].trim()) last--;
    const body = lines.slice(start, last).join('\n');
    // A single very long line is cut into maxChars slices.
    if (end - start === 1 && body.length > maxChars) {
      for (let i = 0; i < body.length; i += maxChars - overlap) {
        const slice = body.slice(i, i + maxChars);
        if (slice.trim()) chunks.push({ text: slice, startLine: start + 1, endLine: start + 1 });
        if (i + maxChars >= body.length) break;
      }
    } else if (body.trim()) {
      chunks.push({ text: body, startLine: start + 1, endLine: last });
    }
    if (end >= lines.length) break;
    // Step back over whole lines worth about `overlap` characters, but always move forward.
    let back = end;
    let kept = 0;
    while (back > start + 1 && kept + lines[back - 1].length + 1 <= overlap) {
      kept += lines[back - 1].length + 1;
      back--;
    }
    start = back;
  }
  return chunks;
}
