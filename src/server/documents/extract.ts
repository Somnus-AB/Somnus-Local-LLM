import path from 'node:path';
import * as XLSX from 'xlsx';
import { isZip, readZipText, zipEntries } from './zip';

/**
 * Reads any common document into raw grids (things that look like tables) and running text, without cleaning:
 * text files in any encoding, CSV/TSV/semicolon/pipe files, fixed-width text reports, Excel (xlsx, xlsm, xlsb, xls,
 * ods), PDF (tables found from the position of the text), Word (docx), JSON / JSON lines and HTML.
 * Everything runs in this process with pure-JS libraries (SheetJS, unpdf): nothing is uploaded.
 */

export type RawCell = string | number | boolean | Date | null;

export interface RawGrid {
  /** "Sheet1", "page 3", "table 2" */
  name: string;
  /** Where in the file, in plain words */
  where: string;
  rows: RawCell[][];
}

export interface RawText {
  name: string;
  /** One entry per page for PDFs, one entry otherwise */
  pages: string[];
}

export interface Extracted {
  /** What the file is, in plain words */
  kind: string;
  grids: RawGrid[];
  texts: RawText[];
  notes: string[];
}

const EXCEL_EXT = new Set(['.xlsx', '.xlsm', '.xlsb', '.xls', '.ods', '.xltx', '.xltm', '.fods']);
const MAX_TEXT_CHARS = 20_000_000;

export async function extractDocument(buf: Buffer, fileName: string): Promise<Extracted> {
  const ext = path.extname(fileName).toLowerCase();
  if (ext === '.pdf' || buf.subarray(0, 5).toString('latin1') === '%PDF-') return extractPdf(buf);
  if (EXCEL_EXT.has(ext)) return extractExcel(buf, ext);
  if (ext === '.docx' || (isZip(buf) && hasEntry(buf, 'word/document.xml'))) return extractDocx(buf);
  if (isZip(buf) && hasEntry(buf, 'xl/workbook.xml')) return extractExcel(buf, '.xlsx');
  if (isOle(buf)) {
    // Old binary Office files: .xls opens with SheetJS; .doc is not supported.
    if (ext === '.doc') return { kind: 'Old Word document (.doc)', grids: [], texts: [], notes: ['Old .doc files cannot be read. Save it as .docx in Word and try again.'] };
    return extractExcel(buf, '.xls');
  }
  const { text, encoding } = decodeText(buf);
  if (looksLikeBinaryText(text)) {
    return { kind: `Unknown file (${ext || 'no extension'})`, grids: [], texts: [], notes: ['This does not look like a text, spreadsheet, PDF or Word file, so nothing could be read from it.'] };
  }
  const notes = encoding === 'utf-8' ? [] : [`Read as ${encoding} text.`];
  if (ext === '.json' || ext === '.jsonl' || ext === '.ndjson' || /^\s*[[{]/.test(text.slice(0, 200))) {
    const json = extractJson(text, ext);
    if (json) return { ...json, notes: [...notes, ...json.notes] };
  }
  if (ext === '.html' || ext === '.htm' || /^\s*<(!doctype html|html)/i.test(text.slice(0, 300))) {
    const html = extractHtml(text);
    return { ...html, notes: [...notes, ...html.notes] };
  }
  if (ext === '.xml') return { kind: 'XML file', grids: [], texts: [{ name: 'text', pages: [stripTags(text)] }], notes };
  return { ...extractPlain(text, ext), notes: [...notes] };
}

function hasEntry(buf: Buffer, name: string): boolean {
  try {
    return zipEntries(buf).some((e) => e.name === name);
  } catch {
    return false;
  }
}

function isOle(buf: Buffer): boolean {
  return buf.length > 8 && buf.readUInt32BE(0) === 0xd0cf11e0 && buf.readUInt32BE(4) === 0xa1b11ae1;
}

// ───────────────────────────── text ─────────────────────────────

/** UTF-8 (with or without BOM), UTF-16 (BOM or detected), else Windows-1252 (old "ANSI"/ASCII exports). */
export function decodeText(buf: Buffer): { text: string; encoding: string } {
  if (buf[0] === 0xef && buf[1] === 0xbb && buf[2] === 0xbf) return { text: buf.subarray(3).toString('utf8'), encoding: 'utf-8' };
  if (buf[0] === 0xff && buf[1] === 0xfe) return { text: buf.subarray(2).toString('utf16le'), encoding: 'UTF-16' };
  if (buf[0] === 0xfe && buf[1] === 0xff) return { text: swap16(buf.subarray(2)).toString('utf16le'), encoding: 'UTF-16' };
  const sample = buf.subarray(0, 4000);
  let zeroOdd = 0;
  let zeroEven = 0;
  for (let i = 0; i < sample.length; i++) if (sample[i] === 0) (i % 2 ? zeroOdd++ : zeroEven++);
  if (sample.length > 16 && zeroOdd > sample.length * 0.3 && zeroEven < sample.length * 0.05) return { text: buf.toString('utf16le'), encoding: 'UTF-16' };
  if (sample.length > 16 && zeroEven > sample.length * 0.3 && zeroOdd < sample.length * 0.05) return { text: swap16(buf).toString('utf16le'), encoding: 'UTF-16' };
  try {
    return { text: new TextDecoder('utf-8', { fatal: true }).decode(buf), encoding: 'utf-8' };
  } catch {
    return { text: decodeCp1252(buf), encoding: 'Windows-1252 (ANSI)' };
  }
}

/** Windows-1252 differs from Latin-1 only in 0x80–0x9F (€, curly quotes, dashes, …). Node's TextDecoder maps those as Latin-1. */
const CP1252_HIGH = '€\u0081‚ƒ„…†‡ˆ‰Š‹Œ\u008dŽ\u008f\u0090‘’“”•–—˜™š›œ\u009džŸ';

function decodeCp1252(buf: Buffer): string {
  const s = buf.toString('latin1');
  let out = '';
  let last = 0;
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    if (c >= 0x80 && c <= 0x9f) {
      out += s.slice(last, i) + CP1252_HIGH[c - 0x80];
      last = i + 1;
    }
  }
  return last === 0 ? s : out + s.slice(last);
}

function swap16(buf: Buffer): Buffer {
  const out = Buffer.from(buf.subarray(0, buf.length - (buf.length % 2)));
  out.swap16();
  return out;
}

function looksLikeBinaryText(text: string): boolean {
  const sample = text.slice(0, 8000);
  if (!sample) return false;
  let bad = 0;
  for (let i = 0; i < sample.length; i++) {
    const c = sample.charCodeAt(i);
    if (c === 0 || (c < 32 && c !== 9 && c !== 10 && c !== 13 && c !== 12) || c === 0xfffd) bad++;
  }
  return bad / sample.length > 0.1;
}

const DELIMITERS = [',', ';', '\t', '|'] as const;

/** Splits one CSV record set honouring quotes ("a, b" and "" escapes, line breaks inside quotes). */
export function parseDelimited(text: string, delimiter: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let cell = '';
  let quoted = false;
  let i = 0;
  const n = Math.min(text.length, MAX_TEXT_CHARS);
  while (i < n) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          cell += '"';
          i += 2;
          continue;
        }
        quoted = false;
      } else cell += ch;
      i++;
      continue;
    }
    if (ch === '"' && cell.trim() === '') {
      quoted = true;
      cell = '';
    } else if (ch === delimiter) {
      row.push(cell);
      cell = '';
    } else if (ch === '\n' || ch === '\r') {
      row.push(cell);
      rows.push(row);
      row = [];
      cell = '';
      if (ch === '\r' && text[i + 1] === '\n') i++;
    } else cell += ch;
    i++;
  }
  if (cell !== '' || row.length) {
    row.push(cell);
    rows.push(row);
  }
  return rows;
}

/** Most likely delimiter: the one that splits most sample lines into the same number (≥ 2) of fields. */
export function sniffDelimiter(text: string): string | null {
  const lines = text.split(/\r?\n/).filter((l) => l.trim()).slice(0, 40);
  if (lines.length === 0) return null;
  let best: { d: string; score: number } | null = null;
  for (const d of DELIMITERS) {
    const counts = lines.map((l) => parseDelimited(l, d)[0]?.length ?? 1);
    const freq = new Map<number, number>();
    for (const c of counts) if (c > 1) freq.set(c, (freq.get(c) ?? 0) + 1);
    let modeCount = 0;
    let mode = 0;
    for (const [c, f] of freq) if (f > modeCount || (f === modeCount && c > mode)) [mode, modeCount] = [c, f];
    if (mode < 2) continue;
    // A one-line file can only be judged by itself; otherwise at least two lines must agree.
    if (lines.length > 1 && modeCount < 2) continue;
    const score = (modeCount / lines.length) * 10 + Math.min(mode, 10) * 0.1;
    if (modeCount / lines.length >= 0.6 && (!best || score > best.score)) best = { d, score };
  }
  return best?.d ?? null;
}

/** Splits fixed-width / space-aligned report lines into cells at runs of 2+ spaces (or tabs). */
function splitAligned(line: string): string[] {
  return line.trim().split(/\s{2,}|\t/).filter((c) => c !== '');
}

function extractPlain(text: string, ext: string): Omit<Extracted, 'notes'> {
  const kind = ext === '.csv' ? 'CSV file' : ext === '.tsv' ? 'Tab-separated file' : `Text file (${ext || 'no extension'})`;
  const delimiter = sniffDelimiter(text);
  if (delimiter) {
    const name = delimiter === ',' ? 'comma' : delimiter === ';' ? 'semicolon' : delimiter === '\t' ? 'tab' : 'pipe';
    return { kind: `${kind}, ${name}-separated`, grids: [{ name: 'data', where: 'the whole file', rows: parseDelimited(text, delimiter) }], texts: [] };
  }
  const lines = text.split(/\r?\n/);
  const aligned = findAlignedBlocks(lines);
  if (aligned.grids.length) return { kind: `${kind}, aligned columns`, grids: aligned.grids, texts: aligned.rest.trim() ? [{ name: 'text', pages: [aligned.rest] }] : [] };
  return { kind, grids: [], texts: [{ name: 'text', pages: [text] }] };
}

/** Blocks of ≥ 3 consecutive lines that split into the same number (≥ 2) of space-aligned columns. */
function findAlignedBlocks(lines: string[]): { grids: RawGrid[]; rest: string } {
  const grids: RawGrid[] = [];
  const rest: string[] = [];
  let i = 0;
  while (i < lines.length) {
    const cells = splitAligned(lines[i]);
    if (cells.length >= 2) {
      let j = i;
      const block: string[][] = [];
      while (j < lines.length) {
        const c = splitAligned(lines[j]);
        if (c.length < 2 || Math.abs(c.length - cells.length) > 1) break;
        block.push(c);
        j++;
      }
      if (block.length >= 3) {
        grids.push({ name: `table ${grids.length + 1}`, where: `lines ${i + 1}–${j}`, rows: block });
        i = j;
        continue;
      }
    }
    rest.push(lines[i]);
    i++;
  }
  return { grids, rest: rest.join('\n') };
}

// ───────────────────────────── JSON / HTML ─────────────────────────────

function extractJson(text: string, ext: string): Omit<Extracted, 'notes'> & { notes: string[] } | null {
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    if (ext !== '.jsonl' && ext !== '.ndjson' && !/^\s*\{/.test(text)) return null;
    try {
      value = text
        .split(/\r?\n/)
        .filter((l) => l.trim())
        .map((l) => JSON.parse(l) as unknown);
    } catch {
      return null;
    }
  }
  const arr = Array.isArray(value)
    ? value
    : value && typeof value === 'object'
      ? (Object.values(value as Record<string, unknown>).find((v) => Array.isArray(v) && v.length > 0) as unknown[] | undefined)
      : undefined;
  if (arr && arr.length > 0 && arr.every((r) => r && typeof r === 'object' && !Array.isArray(r))) {
    const keys: string[] = [];
    for (const r of arr) for (const k of Object.keys(r as object)) if (!keys.includes(k)) keys.push(k);
    const rows: RawCell[][] = [keys, ...arr.map((r) => keys.map((k) => jsonCell((r as Record<string, unknown>)[k])))];
    return { kind: 'JSON file (list of records)', grids: [{ name: 'records', where: 'the whole file', rows }], texts: [], notes: [] };
  }
  if (arr && arr.every((r) => Array.isArray(r))) {
    return { kind: 'JSON file (rows)', grids: [{ name: 'rows', where: 'the whole file', rows: (arr as unknown[][]).map((r) => r.map(jsonCell)) }], texts: [], notes: [] };
  }
  return { kind: 'JSON file', grids: [], texts: [{ name: 'text', pages: [JSON.stringify(value, null, 2)] }], notes: ['No list of records was found, so the JSON is kept as text.'] };
}

function jsonCell(v: unknown): RawCell {
  if (v === null || v === undefined) return null;
  if (typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean') return v;
  return JSON.stringify(v);
}

const ENTITIES: Record<string, string> = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ' };

export function decodeEntities(s: string): string {
  return s.replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/gi, (m, e: string) => {
    if (e[0] === '#') {
      const code = e[1] === 'x' || e[1] === 'X' ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10);
      return Number.isFinite(code) && code > 0 && code < 0x110000 ? String.fromCodePoint(code) : m;
    }
    return ENTITIES[e.toLowerCase()] ?? m;
  });
}

function stripTags(html: string): string {
  return decodeEntities(
    html
      .replace(/<(script|style|noscript)[\s\S]*?<\/\1>/gi, '')
      .replace(/<br\s*\/?>/gi, '\n')
      .replace(/<\/(p|div|li|h[1-6]|tr|section|article)>/gi, '\n')
      .replace(/<[^>]+>/g, ''),
  )
    .replace(/[ \t]+/g, ' ')
    .replace(/\n\s*\n\s*\n+/g, '\n\n');
}

function extractHtml(html: string): Omit<Extracted, 'notes'> & { notes: string[] } {
  const grids: RawGrid[] = [];
  const withoutTables = html.replace(/<table[\s\S]*?<\/table>/gi, (table) => {
    const rows: RawCell[][] = [];
    for (const tr of table.match(/<tr[\s\S]*?<\/tr>/gi) ?? []) {
      const cells = tr.match(/<t[dh][^>]*>[\s\S]*?<\/t[dh]>/gi) ?? [];
      rows.push(cells.map((c) => stripTags(c).trim()));
    }
    if (rows.length) grids.push({ name: `table ${grids.length + 1}`, where: `HTML table ${grids.length + 1}`, rows });
    return '\n';
  });
  const text = stripTags(withoutTables).trim();
  return { kind: 'Web page (HTML)', grids, texts: text ? [{ name: 'text', pages: [text] }] : [], notes: [] };
}

// ───────────────────────────── Excel ─────────────────────────────

function extractExcel(buf: Buffer, ext: string): Extracted {
  let wb: XLSX.WorkBook;
  try {
    wb = XLSX.read(buf, { type: 'buffer', cellDates: true, cellNF: false, cellText: false, dense: true });
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    const notes = /password|encrypt/i.test(msg) ? ['The workbook is password-protected. Remove the password in Excel and try again.'] : [`The workbook could not be opened: ${msg}`];
    return { kind: `Excel workbook (${ext})`, grids: [], texts: [], notes };
  }
  const grids: RawGrid[] = [];
  const notes: string[] = [];
  wb.SheetNames.forEach((name, i) => {
    const ws = wb.Sheets[name];
    if (!ws) return;
    const hidden = wb.Workbook?.Sheets?.[i]?.Hidden;
    const rows = XLSX.utils.sheet_to_json<RawCell[]>(ws, { header: 1, raw: true, defval: null, blankrows: true });
    if (rows.length === 0) return;
    grids.push({ name, where: `sheet "${name}"${hidden ? ' (hidden)' : ''}`, rows });
    if (hidden) notes.push(`Sheet "${name}" is hidden in Excel; it was read too.`);
  });
  if (grids.length === 0) notes.push('The workbook has no data.');
  return { kind: `Excel workbook (${ext})`, grids, texts: [], notes };
}

// ───────────────────────────── Word (docx) ─────────────────────────────

function extractDocx(buf: Buffer): Extracted {
  let xml: string | null;
  try {
    xml = readZipText(buf, 'word/document.xml');
  } catch (err) {
    return { kind: 'Word document (.docx)', grids: [], texts: [], notes: [`The document could not be opened: ${err instanceof Error ? err.message : String(err)}`] };
  }
  if (!xml) return { kind: 'Word document (.docx)', grids: [], texts: [], notes: ['The document has no main text.'] };
  const grids: RawGrid[] = [];
  const body = xml.replace(/<w:tbl>[\s\S]*?<\/w:tbl>|<w:tbl [\s\S]*?<\/w:tbl>/g, (tbl) => {
    const rows: RawCell[][] = [];
    for (const tr of tbl.match(/<w:tr[ >][\s\S]*?<\/w:tr>/g) ?? []) {
      rows.push((tr.match(/<w:tc[ >][\s\S]*?<\/w:tc>/g) ?? []).map((tc) => docxParagraphs(tc).join(' ').trim()));
    }
    if (rows.length) grids.push({ name: `table ${grids.length + 1}`, where: `Word table ${grids.length + 1}`, rows });
    return '<w:p><w:r><w:t></w:t></w:r></w:p>';
  });
  const text = docxParagraphs(body).join('\n');
  return { kind: 'Word document (.docx)', grids, texts: text.trim() ? [{ name: 'text', pages: [text] }] : [], notes: [] };
}

function docxParagraphs(xml: string): string[] {
  return (xml.match(/<w:p[ >][\s\S]*?<\/w:p>|<w:p\/>/g) ?? []).map((p) => {
    let out = '';
    for (const m of p.matchAll(/<w:t(?: [^>]*)?>([\s\S]*?)<\/w:t>|<w:tab\/>|<w:(?:br|cr)(?: [^>]*)?\/>/g)) {
      out += m[1] !== undefined ? decodeEntities(m[1]) : m[0].startsWith('<w:tab') ? '\t' : '\n';
    }
    return out;
  });
}

// ───────────────────────────── PDF ─────────────────────────────

interface PdfItem {
  str: string;
  x: number;
  y: number;
  width: number;
  fontSize: number;
}

interface PdfLine {
  y: number;
  /** Cells: runs of items without a wide gap */
  cells: { x: number; text: string }[];
  text: string;
}

async function extractPdf(buf: Buffer): Promise<Extracted> {
  const { extractTextItems, getDocumentProxy } = await import('unpdf');
  let pages: PdfItem[][];
  try {
    const pdf = await getDocumentProxy(new Uint8Array(buf));
    pages = (await extractTextItems(pdf)).items;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    const notes = /password/i.test(msg) ? ['The PDF is password-protected. Remove the password and try again.'] : [`The PDF could not be read: ${msg}`];
    return { kind: 'PDF document', grids: [], texts: [], notes };
  }
  const grids: RawGrid[] = [];
  const pageTexts: string[] = [];
  pages.forEach((items, p) => {
    const lines = pdfLines(items);
    const { tables, rest } = pdfTables(lines);
    for (const t of tables) grids.push({ name: `page ${p + 1}${tables.length > 1 ? ` table ${grids.length + 1}` : ''}`, where: `page ${p + 1}`, rows: t });
    pageTexts.push(rest.map((l) => l.text).join('\n'));
  });
  const notes: string[] = [];
  const chars = pageTexts.join('').replace(/\s/g, '').length + grids.reduce((n, g) => n + g.rows.length, 0);
  if (chars < 20 * Math.max(1, pages.length) && pages.length > 0) {
    notes.push('This PDF has (almost) no text layer. It is probably a scan or a picture; Somnus cannot read scanned text yet.');
  }
  return { kind: `PDF document (${pages.length} page${pages.length === 1 ? '' : 's'})`, grids, texts: [{ name: 'text', pages: pageTexts }], notes };
}

/** Groups text items into lines (same baseline) and each line into cells (split at gaps wider than ~1.5 spaces). */
export function pdfLines(items: PdfItem[]): PdfLine[] {
  const sorted = items.filter((i) => i.str.trim() !== '').sort((a, b) => b.y - a.y || a.x - b.x);
  const lines: { y: number; items: PdfItem[] }[] = [];
  for (const it of sorted) {
    const tol = Math.max(2, it.fontSize * 0.4);
    const line = lines.find((l) => Math.abs(l.y - it.y) <= tol);
    if (line) line.items.push(it);
    else lines.push({ y: it.y, items: [it] });
  }
  lines.sort((a, b) => b.y - a.y);
  return lines.map((l) => {
    const its = l.items.sort((a, b) => a.x - b.x);
    const cells: { x: number; text: string; end: number }[] = [];
    for (const it of its) {
      const last = cells[cells.length - 1];
      const gap = last ? it.x - last.end : Infinity;
      const space = Math.max(1, it.fontSize * 0.25);
      if (last && gap < space * 1.6) {
        last.text += (gap > space * 0.3 && !last.text.endsWith(' ') ? ' ' : '') + it.str;
        last.end = Math.max(last.end, it.x + it.width);
      } else cells.push({ x: it.x, text: it.str, end: it.x + it.width });
    }
    const clean = cells.map((c) => ({ x: c.x, text: c.text.trim() })).filter((c) => c.text);
    return { y: l.y, cells: clean, text: clean.map((c) => c.text).join('  ') };
  });
}

/** Runs of ≥ 3 lines with ≥ 2 cells whose cells line up become tables; other lines stay text. */
export function pdfTables(lines: PdfLine[]): { tables: RawCell[][][]; rest: PdfLine[] } {
  const tables: RawCell[][][] = [];
  const rest: PdfLine[] = [];
  let i = 0;
  while (i < lines.length) {
    if (lines[i].cells.length >= 2) {
      let j = i;
      while (j < lines.length && lines[j].cells.length >= 2) j++;
      if (j - i >= 3) {
        tables.push(alignColumns(lines.slice(i, j)));
        i = j;
        continue;
      }
    }
    rest.push(lines[i]);
    i++;
  }
  return { tables, rest };
}

/** Column anchors = clusters of cell start positions; each cell goes to the nearest anchor. */
function alignColumns(lines: PdfLine[]): RawCell[][] {
  const xs = lines.flatMap((l) => l.cells.map((c) => c.x)).sort((a, b) => a - b);
  const anchors: number[] = [];
  for (const x of xs) {
    const last = anchors[anchors.length - 1];
    if (last === undefined || x - last > 12) anchors.push(x);
  }
  return lines.map((l) => {
    const row: RawCell[] = anchors.map(() => null);
    for (const c of l.cells) {
      let best = 0;
      for (let k = 1; k < anchors.length; k++) if (Math.abs(anchors[k] - c.x) < Math.abs(anchors[best] - c.x)) best = k;
      row[best] = row[best] === null ? c.text : `${String(row[best])} ${c.text}`;
    }
    return row;
  });
}
