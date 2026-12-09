/** Small pure text helpers shared by the message components (unit-tested). */

export interface LimitedText {
  text: string;
  /** Lines not included in `text` */
  hiddenLines: number;
  totalLines: number;
}

function stripFinalNewline(text: string): string {
  if (text.endsWith('\r\n')) return text.slice(0, -2);
  if (text.endsWith('\n')) return text.slice(0, -1);
  return text;
}

export function countLines(text: string): number {
  const t = stripFinalNewline(text);
  if (t === '') return 0;
  let n = 1;
  for (let i = t.indexOf('\n'); i !== -1; i = t.indexOf('\n', i + 1)) n++;
  return n;
}

/**
 * Keeps at most `maxLines` lines (and `maxChars` characters) from the head or the tail of `text`.
 * Tail mode scans backwards so huge live outputs stay cheap to render on every chunk.
 */
export function limitLines(text: string, maxLines: number, from: 'head' | 'tail', maxChars = 200_000): LimitedText {
  const t = stripFinalNewline(text);
  const totalLines = countLines(t);
  if (totalLines <= maxLines && t.length <= maxChars) return { text: t, hiddenLines: 0, totalLines };

  let out: string;
  let kept: number;
  if (from === 'head') {
    let idx = -1;
    kept = 0;
    while (kept < maxLines) {
      const next = t.indexOf('\n', idx + 1);
      kept++;
      if (next === -1) {
        idx = t.length;
        break;
      }
      idx = next;
    }
    out = t.slice(0, idx);
    if (out.length > maxChars) out = out.slice(0, maxChars);
  } else {
    let idx = t.length;
    kept = 0;
    while (kept < maxLines) {
      const prev = t.lastIndexOf('\n', idx - 1);
      kept++;
      if (prev === -1) {
        idx = -1;
        break;
      }
      idx = prev;
    }
    out = t.slice(idx + 1);
    if (out.length > maxChars) out = out.slice(out.length - maxChars);
  }
  kept = Math.min(kept, totalLines);
  return { text: out, hiddenLines: totalLines - kept, totalLines };
}

export function truncate(text: string, max: number): string {
  if (text.length <= max) return text;
  return text.slice(0, Math.max(0, max - 1)).trimEnd() + '…';
}

/** First non-empty line, truncated. Adds an ellipsis when more lines follow. */
export function firstLine(text: string, max = 120): string {
  const lines = text.split(/\r?\n/);
  const idx = lines.findIndex((l) => l.trim() !== '');
  if (idx === -1) return '';
  const line = lines[idx].trim();
  const more = lines.slice(idx + 1).some((l) => l.trim() !== '');
  if (more) return truncate(line, max - 2) + (line.length > max - 2 ? '' : ' …');
  return truncate(line, max);
}
