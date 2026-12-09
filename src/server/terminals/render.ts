import type { Terminal } from '@xterm/headless';

/**
 * Pure helpers that turn an @xterm/headless buffer into clean text (SPEC-PHASE2 §P3). Colors, cursor movement and
 * screen redraws are already resolved by xterm; these helpers only join soft-wrapped rows back into logical lines.
 */

export type TerminalBuffer = Terminal['buffer']['active'];
type BufferLine = NonNullable<ReturnType<TerminalBuffer['getLine']>>;

function rowText(line: BufferLine | undefined, trimRight: boolean): string {
  return line ? line.translateToString(trimRight) : '';
}

export function isBlankRow(buf: TerminalBuffer, y: number): boolean {
  return rowText(buf.getLine(y), true).trim() === '';
}

/** Absolute buffer row of the cursor. */
export function cursorRow(buf: TerminalBuffer): number {
  return buf.baseY + buf.cursorY;
}

/** First row of the logical (soft-wrapped) line that contains row `y`. */
export function logicalLineStart(buf: TerminalBuffer, y: number): number {
  if (buf.length === 0) return 0;
  let s = Math.max(0, Math.min(y, buf.length - 1));
  while (s > 0 && buf.getLine(s)?.isWrapped) s--;
  return s;
}

/** Last row with visible text, or -1 when the buffer is blank. */
export function lastContentRow(buf: TerminalBuffer): number {
  for (let y = buf.length - 1; y >= 0; y--) {
    if (!isBlankRow(buf, y)) return y;
  }
  return -1;
}

/** Logical lines covering rows [start, end]; `start` snaps back to the beginning of its logical line. */
export function renderRows(buf: TerminalBuffer, start: number, end: number): string[] {
  const lines: string[] = [];
  if (buf.length === 0) return lines;
  const last = Math.min(end, buf.length - 1);
  if (last < 0) return lines;
  let current = '';
  for (let y = logicalLineStart(buf, start); y <= last; y++) {
    const continues = y < last && !!buf.getLine(y + 1)?.isWrapped;
    current += rowText(buf.getLine(y), !continues);
    if (!continues) {
      // translateToString(true) only drops empty cells; spaces a program wrote (e.g. after "PS C:\> ") stay, so trim them
      lines.push(current.replace(/\s+$/, ''));
      current = '';
    }
  }
  return lines;
}

/** The last `maxLines` logical lines that have content (trailing blank rows are ignored). */
export function renderTail(buf: TerminalBuffer, maxLines: number): string[] {
  const end = lastContentRow(buf);
  if (end < 0 || maxLines <= 0) return [];
  const out: string[] = [];
  let y = end;
  while (y >= 0 && out.length < maxLines) {
    const s = logicalLineStart(buf, y);
    out.push(renderRows(buf, s, y).join(''));
    y = s - 1;
  }
  return out.reverse();
}

/** Text from row `start` (snapped to its logical line) through the cursor row or the last content row. */
export function renderFrom(buf: TerminalBuffer, start: number): string {
  const end = Math.max(cursorRow(buf), lastContentRow(buf));
  return trimTrailingBlankLines(renderRows(buf, start, end)).join('\n');
}

/** The whole active buffer as text (for alternate screens this is just the visible screen). */
export function renderAll(buf: TerminalBuffer): string {
  return renderFrom(buf, 0);
}

export function trimTrailingBlankLines(lines: string[]): string[] {
  let end = lines.length;
  while (end > 0 && lines[end - 1].trim() === '') end--;
  return end === lines.length ? lines : lines.slice(0, end);
}

/** Removes all whitespace, for "did anything besides our own echo appear?" comparisons. */
export function compactWhitespace(text: string): string {
  return text.replace(/\s+/g, '');
}

/** Last `maxLines` lines of an already rendered text. */
export function tailLines(text: string, maxLines: number): string {
  if (!text) return text;
  const lines = text.split('\n');
  return lines.length <= maxLines ? text : lines.slice(-maxLines).join('\n');
}
