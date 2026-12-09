/**
 * Splits streaming markdown into independently renderable top-level blocks so that only the last (still growing)
 * block has to be re-parsed on every delta. The split is conservative: it only cuts at blank lines where CommonMark
 * would end the previous block anyway, never inside fenced code, never before list items or indented continuation
 * lines, and not at all when the text uses reference-style definitions (which need the whole document).
 */

const FENCE_RE = /^ {0,3}(`{3,}|~{3,})(.*)$/;
const LIST_ITEM_RE = /^([-*+]|\d{1,9}[.)])(\s|$)/;
const DEFINITION_RE = /^ {0,3}\[[^\]\n]+\]:/m;

export function splitMarkdownBlocks(content: string): string[] {
  if (!content) return [];
  if (DEFINITION_RE.test(content)) return [content];

  const lines = content.split('\n');
  const blocks: string[] = [];
  let start = 0;
  let fence: { char: string; len: number } | null = null;

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const m = FENCE_RE.exec(line);
    if (fence) {
      if (m && m[1][0] === fence.char && m[1].length >= fence.len && m[2].trim() === '') fence = null;
      continue;
    }
    if (m) {
      // Backtick fences can't have backticks in the info string.
      if (m[1][0] === '`' && m[2].includes('`')) continue;
      fence = { char: m[1][0], len: m[1].length };
      continue;
    }
    if (line.trim() !== '' || i === 0) continue;

    // `line` is blank: find the next non-blank line.
    let j = i + 1;
    while (j < lines.length && lines[j].trim() === '') j++;
    if (j >= lines.length) break;
    const next = lines[j];
    if (/^\s/.test(next)) continue; // indented: list continuation / indented code
    if (LIST_ITEM_RE.test(next)) continue; // list may continue (loose list)

    const block = lines.slice(start, i).join('\n');
    if (block.trim() !== '') blocks.push(block);
    start = j;
    i = j - 1;
  }

  const tail = lines.slice(start).join('\n');
  if (tail.trim() !== '' || blocks.length === 0) blocks.push(tail);
  return blocks;
}
