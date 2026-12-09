/** Unified diff parsing for DiffView (pure, unit-tested). */

export type DiffRowType = 'context' | 'add' | 'del' | 'meta';

export interface DiffRow {
  type: DiffRowType;
  oldLine: number | null;
  newLine: number | null;
  text: string;
}

export interface DiffHunk {
  oldStart: number;
  oldLines: number;
  newStart: number;
  newLines: number;
  /** Text after the second @@ (often a function name) */
  section: string;
  rows: DiffRow[];
}

export interface ParsedDiff {
  hunks: DiffHunk[];
  added: number;
  removed: number;
}

const HUNK_RE = /^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$/;

/**
 * Parses unified diff text (e.g. `diff.createTwoFilesPatch` output). Header lines (`Index:`, `===`, `---`, `+++`,
 * `diff --git`, `index …`) are skipped only outside hunks; inside a hunk the line counts from the `@@` header decide
 * where the hunk ends, so removed lines that start with `--` are not mistaken for headers.
 */
export function parseUnifiedDiff(diff: string): ParsedDiff {
  const lines = diff.replace(/\r\n/g, '\n').split('\n');
  const hunks: DiffHunk[] = [];
  let added = 0;
  let removed = 0;
  let hunk: DiffHunk | null = null;
  let oldLeft = 0;
  let newLeft = 0;
  let oldNo = 0;
  let newNo = 0;

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const inHunk = hunk !== null && (oldLeft > 0 || newLeft > 0);

    if (!inHunk) {
      const m = HUNK_RE.exec(line);
      if (m) {
        const oldStart = Number(m[1]);
        const oldLines = m[2] === undefined ? 1 : Number(m[2]);
        const newStart = Number(m[3]);
        const newLines = m[4] === undefined ? 1 : Number(m[4]);
        hunk = { oldStart, oldLines, newStart, newLines, section: m[5].trim(), rows: [] };
        hunks.push(hunk);
        oldLeft = oldLines;
        newLeft = newLines;
        // "-0,0" means an empty old side; numbering starts at 1 for the first real line.
        oldNo = oldLines === 0 ? oldStart + 1 : oldStart;
        newNo = newLines === 0 ? newStart + 1 : newStart;
        continue;
      }
      if (line.startsWith('\\') && hunk) {
        hunk.rows.push({ type: 'meta', oldLine: null, newLine: null, text: line.replace(/^\\\s?/, '') });
      }
      // Anything else outside a hunk is a header or trailing noise.
      continue;
    }

    const h = hunk as DiffHunk;
    const sign = line[0];
    const text = line.slice(1);
    if (sign === '+') {
      h.rows.push({ type: 'add', oldLine: null, newLine: newNo++, text });
      newLeft--;
      added++;
    } else if (sign === '-') {
      h.rows.push({ type: 'del', oldLine: oldNo++, newLine: null, text });
      oldLeft--;
      removed++;
    } else if (sign === '\\') {
      h.rows.push({ type: 'meta', oldLine: null, newLine: null, text: line.replace(/^\\\s?/, '') });
    } else if (sign === ' ' || line === '') {
      // Some producers strip the leading space of empty context lines.
      if (line === '' && i === lines.length - 1) break;
      h.rows.push({ type: 'context', oldLine: oldNo++, newLine: newNo++, text: line === '' ? '' : text });
      oldLeft--;
      newLeft--;
    } else {
      // Malformed line: end the hunk and re-examine it as a potential header.
      oldLeft = 0;
      newLeft = 0;
      i--;
    }
  }

  return { hunks, added, removed };
}

export interface WordSegment {
  text: string;
  changed: boolean;
}

/**
 * Pairs runs of deleted lines immediately followed by the same number of added lines, so intra-line word changes
 * can be highlighted. Returns a map rowIndex → partner rowIndex (within one hunk).
 */
export function pairChangedRows(rows: readonly DiffRow[], maxRun = 40): Map<number, number> {
  const pairs = new Map<number, number>();
  let i = 0;
  while (i < rows.length) {
    if (rows[i].type !== 'del') {
      i++;
      continue;
    }
    let delEnd = i;
    while (delEnd < rows.length && rows[delEnd].type === 'del') delEnd++;
    let addEnd = delEnd;
    while (addEnd < rows.length && rows[addEnd].type === 'add') addEnd++;
    const dels = delEnd - i;
    const adds = addEnd - delEnd;
    if (dels > 0 && dels === adds && dels <= maxRun) {
      for (let k = 0; k < dels; k++) {
        pairs.set(i + k, delEnd + k);
        pairs.set(delEnd + k, i + k);
      }
    }
    i = Math.max(addEnd, i + 1);
  }
  return pairs;
}
