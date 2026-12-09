import type { CleanCell, CleanColumn, CleanTable, CleanText, ColumnType } from '../../shared/clean';
import type { Extracted, RawCell, RawGrid, RawText } from './extract';

/**
 * Turns raw grids and text from extract.ts into clean tables and text, and says in plain words what it changed.
 * Deterministic (no AI): the same file always gives the same result, and every change is listed.
 */

const MISSING = new Set(['', 'na', 'n/a', 'n.a.', 'n.a', '#n/a', 'null', 'nil', 'none', '-', '--', '—', '–', '?', 'nan', '(blank)', 'missing']);
const EXCEL_ERRORS = new Set(['#n/a', '#ref!', '#div/0!', '#value!', '#name?', '#num!', '#null!', '#spill!', '#calc!', '#getting_data']);
const TOTAL_RE = /^(grand\s+)?(sub[\s-]?)?totals?\b|^sum\b|^summa\b|^totalt\b|^gesamt|^insgesamt/i;
const BOOL_TRUE = new Set(['true', 'yes', 'y', 'ja', 'sant']);
const BOOL_FALSE = new Set(['false', 'no', 'n', 'nej', 'falskt']);

interface Counters {
  trimmed: number;
  missing: number;
  errors: number;
}

// ───────────────────────────── cells ─────────────────────────────

/** Trims, removes control characters and invisible spaces; missing markers and Excel errors become null. */
export function normalizeCell(v: RawCell, c: Counters): RawCell {
  if (v === null || v === undefined) return null;
  if (typeof v === 'number') return Number.isFinite(v) ? v : null;
  if (typeof v === 'boolean' || v instanceof Date) return v instanceof Date && Number.isNaN(v.getTime()) ? null : v;
  const original = String(v);
  const s = original
    .replace(/[   ​﻿]/g, ' ')
    .replace(/[\u0000-\u0008\u000b-\u001f\u007f]/g, '')
    .replace(/\s+/g, ' ')
    .trim();
  if (s !== original && s !== '') c.trimmed++;
  const lower = s.toLowerCase();
  if (EXCEL_ERRORS.has(lower)) {
    c.errors++;
    return null;
  }
  if (MISSING.has(lower)) {
    if (s !== '') c.missing++;
    return null;
  }
  return s;
}

// ───────────────────────────── numbers ─────────────────────────────

export interface NumberStyle {
  decimal: '.' | ',';
}

const CURRENCY_RE = /^(?:[$€£¥₹₩₽]|kr\.?|sek|usd|eur|gbp|nok|dkk|chf)\s*|\s*(?:[$€£¥₹₩₽]|kr\.?|:-|sek|usd|eur|gbp|nok|dkk|chf)$/gi;

/** Which character is the decimal separator in a column of number-like strings (votes from unambiguous values). */
export function detectNumberStyle(values: string[]): NumberStyle {
  let comma = 0;
  let dot = 0;
  for (const raw of values) {
    const s = raw.replace(CURRENCY_RE, '').replace(/[\s'’]/g, '');
    const lastComma = s.lastIndexOf(',');
    const lastDot = s.lastIndexOf('.');
    if (lastComma >= 0 && lastDot >= 0) (lastComma > lastDot ? comma++ : dot++);
    else if (lastComma >= 0 && !/^-?\(?\d{1,3}(,\d{3})+\)?-?%?$/.test(s)) comma++;
    else if (lastDot >= 0 && !/^-?\(?\d{1,3}(\.\d{3})+\)?-?%?$/.test(s)) dot++;
  }
  return { decimal: comma > dot ? ',' : '.' };
}

/** "1 234,50" / "$1,200.00" / "(500)" / "1234-" / "12%" → number, else null. `percent` tells if a % sign was there. */
export function parseNumber(raw: string, style: NumberStyle): { value: number; percent: boolean } | null {
  let s = raw.trim().replace(CURRENCY_RE, '').replace(/[\s'’]/g, '');
  if (!s) return null;
  let negative = false;
  if (/^\(.*\)$/.test(s)) {
    negative = true;
    s = s.slice(1, -1);
  }
  if (s.endsWith('-') && !s.startsWith('-')) {
    negative = true;
    s = s.slice(0, -1);
  }
  const percent = s.endsWith('%');
  if (percent) s = s.slice(0, -1);
  s = s.replace(CURRENCY_RE, '');
  if (style.decimal === ',') s = s.replace(/\./g, '').replace(',', '.');
  else s = s.replace(/,/g, '');
  if (!/^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i.test(s)) return null;
  const value = Number(s);
  if (!Number.isFinite(value)) return null;
  return { value: negative ? -value : value, percent };
}

// ───────────────────────────── dates ─────────────────────────────

const MONTHS: Record<string, number> = {
  jan: 1, feb: 2, mar: 3, apr: 4, may: 5, maj: 5, jun: 6, jul: 7, aug: 8, sep: 9, sept: 9, oct: 10, okt: 10, nov: 11, dec: 12,
};

export type DayOrder = 'dmy' | 'mdy';

interface DateParts {
  y: number;
  m: number;
  d: number;
  time: string | null;
}

function twoDigitYear(y: number): number {
  return y < 100 ? (y < 50 ? 2000 + y : 1900 + y) : y;
}

function timePart(rest: string | undefined): string | null {
  const m = rest ? /^[ T]?(\d{1,2}):(\d{2})(?::(\d{2}))?/.exec(rest) : null;
  if (!m) return null;
  const t = `${m[1].padStart(2, '0')}:${m[2]}${m[3] ? `:${m[3]}` : ''}`;
  return t === '00:00' || t === '00:00:00' ? null : t;
}

/** Parses one date string. Numeric d/m/y vs m/d/y needs `order` (decided per column). */
export function parseDateParts(raw: string, order: DayOrder): DateParts | null {
  const s = raw.trim();
  let m = /^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(.*)$/.exec(s);
  if (m) return valid({ y: +m[1], m: +m[2], d: +m[3], time: timePart(m[4]) }, m[4]);
  m = /^(\d{1,2})[-/.](\d{1,2})[-/.](\d{4}|\d{2})(?!\d)(.*)$/.exec(s);
  if (m) {
    const [a, b] = [+m[1], +m[2]];
    const [d, mo] = order === 'dmy' ? [a, b] : [b, a];
    return valid({ y: twoDigitYear(+m[3]), m: mo, d, time: timePart(m[4]) }, m[4]);
  }
  m = /^(\d{1,2})\.?[ -]([a-zåäö]{3,9})\.?[ -,]*(\d{4}|\d{2})(?!\d)(.*)$/i.exec(s);
  if (m && MONTHS[m[2].slice(0, 3).toLowerCase()]) return valid({ y: twoDigitYear(+m[3]), m: MONTHS[m[2].slice(0, 3).toLowerCase()], d: +m[1], time: timePart(m[4]) }, m[4]);
  m = /^([a-zåäö]{3,9})\.? (\d{1,2})(?:st|nd|rd|th)?,? (\d{4})(.*)$/i.exec(s);
  if (m && MONTHS[m[1].slice(0, 3).toLowerCase()]) return valid({ y: +m[3], m: MONTHS[m[1].slice(0, 3).toLowerCase()], d: +m[2], time: timePart(m[4]) }, m[4]);
  return null;
}

function valid(p: DateParts, rest = ''): DateParts | null {
  // Text after the date must be a time ("2024-01-05 14:30"), not more words or digits.
  if (rest.trim() && !/^[ T]?\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?\s*(Z|[+-]\d{2}:?\d{2}|[AP]M)?$/i.test(rest.trim().replace(/^T/, ' '))) return null;
  if (p.m < 1 || p.m > 12 || p.d < 1 || p.y < 1000 || p.y > 9999) return null;
  const days = new Date(Date.UTC(p.y, p.m, 0)).getUTCDate();
  return p.d <= days ? p : null;
}

function isoDate(p: DateParts): string {
  const date = `${p.y}-${String(p.m).padStart(2, '0')}-${String(p.d).padStart(2, '0')}`;
  return p.time ? `${date} ${p.time}` : date;
}

function isoFromDate(d: Date): string {
  return isoDate({ y: d.getFullYear(), m: d.getMonth() + 1, d: d.getDate(), time: timePart(`${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}:${String(d.getSeconds()).padStart(2, '0')}`) });
}

/** d/m vs m/d for a column of numeric dates: a first part > 12 proves d/m, a second part > 12 proves m/d. */
export function detectDayOrder(values: string[]): { order: DayOrder; ambiguous: boolean } {
  let dmy = false;
  let mdy = false;
  let slash = false;
  for (const v of values) {
    const m = /^(\d{1,2})([-/.])(\d{1,2})[-/.]\d{2,4}/.exec(v.trim());
    if (!m) continue;
    if (m[2] === '/') slash = true;
    if (+m[1] > 12) dmy = true;
    if (+m[3] > 12) mdy = true;
  }
  if (dmy && !mdy) return { order: 'dmy', ambiguous: false };
  if (mdy && !dmy) return { order: 'mdy', ambiguous: false };
  const numeric = values.some((v) => /^\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}/.test(v.trim()));
  // Without proof: day first (most of the world), and say so when the column has such dates.
  return { order: 'dmy', ambiguous: numeric && !(dmy && mdy) && slash };
}

// ───────────────────────────── tables ─────────────────────────────

function isEmptyRow(row: RawCell[]): boolean {
  return row.every((v) => v === null || v === '');
}

/** Splits a grid into blocks separated by 2+ empty rows (single empty rows stay inside a table). */
function splitBlocks(rows: RawCell[][]): { start: number; rows: RawCell[][] }[] {
  const blocks: { start: number; rows: RawCell[][] }[] = [];
  let current: { start: number; rows: RawCell[][] } | null = null;
  let empties = 0;
  rows.forEach((row, i) => {
    if (isEmptyRow(row)) {
      empties++;
      if (current) current.rows.push(row);
      if (empties >= 2 && current) {
        blocks.push(current);
        current = null;
      }
      return;
    }
    empties = 0;
    if (!current) current = { start: i, rows: [] };
    current.rows.push(row);
  });
  if (current) blocks.push(current);
  return blocks.map((b) => {
    while (b.rows.length && isEmptyRow(b.rows[b.rows.length - 1])) b.rows.pop();
    return b;
  });
}

function filled(row: RawCell[]): number {
  return row.filter((v) => v !== null && v !== '').length;
}

function isLabel(v: RawCell): boolean {
  return typeof v === 'string' && v !== '' && parseNumber(v, { decimal: '.' }) === null && parseDateParts(v, 'dmy') === null;
}

/** Header row = first of the top rows whose filled cells are all labels and that covers ≥ 50% of the width. */
function findHeader(rows: RawCell[][], width: number): number {
  for (let r = 0; r < Math.min(rows.length - 1, 6); r++) {
    const row = rows[r];
    const n = filled(row);
    if (n < Math.max(2, Math.ceil(width * 0.5))) continue;
    if (row.every((v) => v === null || v === '' || isLabel(v))) return r;
    return -1;
  }
  return -1;
}

function uniqueNames(names: string[]): { names: string[]; renamed: number } {
  const seen = new Map<string, number>();
  let renamed = 0;
  const out = names.map((raw, i) => {
    let name = raw.replace(/\s+/g, ' ').trim();
    if (!name) {
      name = `Column ${i + 1}`;
      renamed++;
    }
    const key = name.toLowerCase();
    const count = (seen.get(key) ?? 0) + 1;
    seen.set(key, count);
    if (count > 1) {
      renamed++;
      return `${name} (${count})`;
    }
    return name;
  });
  return { names: out, renamed };
}

function plural(n: number, one: string, many = `${one}s`): string {
  return `${n} ${n === 1 ? one : many}`;
}

/** Cleans one raw grid; a grid can hold several tables (blocks separated by empty rows). */
export function cleanGrid(grid: RawGrid, fileName: string): { tables: CleanTable[]; titles: string[] } {
  const counters: Counters = { trimmed: 0, missing: 0, errors: 0 };
  const rows = grid.rows.map((r) => r.map((v) => normalizeCell(v, counters)));
  const tables: CleanTable[] = [];
  const titles: string[] = [];
  const blocks = splitBlocks(rows);
  for (const block of blocks) {
    const table = cleanBlock(block.rows, block.start, grid, fileName, blocks.length > 1 ? tables.length + 1 : 0, titles);
    if (table) tables.push(table);
  }
  // Cell-level counts apply to the whole grid: report them on its first table.
  if (tables[0]) {
    const first = tables[0];
    if (counters.trimmed) first.fixes.push(`Removed extra spaces or hidden characters in ${plural(counters.trimmed, 'cell')}.`);
    if (counters.missing) first.fixes.push(`Turned ${plural(counters.missing, 'cell')} like "N/A", "-" or "null" into empty cells.`);
    if (counters.errors) first.fixes.push(`Emptied ${plural(counters.errors, 'Excel error value')} (#N/A, #DIV/0!, …).`);
  }
  return { tables, titles };
}

function cleanBlock(blockRows: RawCell[][], start: number, grid: RawGrid, fileName: string, number: number, titles: string[]): CleanTable | null {
  const fixes: string[] = [];
  const warnings: string[] = [];
  let rows = blockRows.map((r) => [...r]);

  // Width and empty columns
  let width = Math.max(0, ...rows.map((r) => r.length));
  rows = rows.map((r) => (r.length < width ? [...r, ...Array<RawCell>(width - r.length).fill(null)] : r));
  const keepCols = Array.from({ length: width }, (_, c) => rows.some((r) => r[c] !== null && r[c] !== ''));
  const emptyCols = keepCols.filter((k) => !k).length;
  if (emptyCols && keepCols.some(Boolean)) {
    rows = rows.map((r) => r.filter((_, c) => keepCols[c]));
    width = rows[0]?.length ?? 0;
    fixes.push(`Removed ${plural(emptyCols, 'empty column')}.`);
  }
  if (width === 0) return null;

  // Title lines above the table: a single filled cell in a wider block.
  let firstRow = 0;
  let titleLines = 0;
  const nextFilled = (from: number) => {
    let i = from;
    while (i < rows.length && isEmptyRow(rows[i])) i++;
    return i;
  };
  while (width >= 2 && firstRow < rows.length && filled(rows[firstRow]) === 1) {
    const next = nextFilled(firstRow + 1);
    if (next >= rows.length || filled(rows[next]) < 2) break;
    titles.push(String(rows[firstRow].find((v) => v !== null && v !== '')));
    titleLines++;
    firstRow = next;
  }
  if (titleLines) fixes.push(`Moved ${plural(titleLines, 'title line')} above the table out of the data.`);
  rows = rows.slice(firstRow);
  const removedEmpty = rows.filter(isEmptyRow).length;
  rows = rows.filter((r) => !isEmptyRow(r));
  if (removedEmpty) fixes.push(`Removed ${plural(removedEmpty, 'empty row')}.`);
  if (rows.length === 0) return null;
  if (width === 1 && rows.length < 3) {
    for (const r of rows) titles.push(String(r[0]));
    return null;
  }

  // Header
  const headerIdx = findHeader(rows, width);
  let headerCells: string[];
  let body: RawCell[][];
  if (headerIdx >= 0) {
    let top = rows[headerIdx].map((v) => (v === null ? '' : String(v)));
    let next = headerIdx + 1;
    // Two header rows (a grouped top row with gaps over a full row of labels): "Q1" + "Sales" → "Q1 Sales".
    const second = rows[next];
    if (second && top.some((t) => t === '') && second.every((v) => v === null || isLabel(v)) && filled(second) >= Math.ceil(width * 0.6) && rows[next + 1]) {
      let carry = '';
      top = top.map((t, c) => {
        carry = t || carry;
        const below = second[c] === null ? '' : String(second[c]);
        return [carry, below].filter(Boolean).join(' ');
      });
      next++;
      fixes.push('Combined two header rows into one row of column names.');
    }
    if (headerIdx > 0) fixes.push(`Skipped ${plural(headerIdx, 'line')} above the header row.`);
    headerCells = top;
    body = rows.slice(next);
  } else {
    headerCells = Array.from({ length: width }, () => '');
    body = rows;
    warnings.push('No row of column names was found, so the columns are called "Column 1", "Column 2", …. Check the first row.');
  }
  const { names, renamed } = uniqueNames(headerCells);
  if (renamed && headerIdx >= 0) fixes.push(`Named ${plural(renamed, 'column')} that had an empty or repeated name.`);

  // Repeated header rows (page breaks in PDFs / exports), total rows, duplicates
  const headerKey = headerCells.map((h) => h.toLowerCase()).join('\u0001');
  const beforeRepeat = body.length;
  if (headerIdx >= 0) body = body.filter((r) => r.map((v) => (v === null ? '' : String(v).toLowerCase())).join('\u0001') !== headerKey);
  if (body.length < beforeRepeat) fixes.push(`Removed ${plural(beforeRepeat - body.length, 'repeated header row')} inside the data.`);

  const totals = body.filter((r) => {
    const label = r.find((v) => typeof v === 'string');
    return typeof label === 'string' && TOTAL_RE.test(label) && r.some((v) => typeof v === 'number' || (typeof v === 'string' && parseNumber(v, { decimal: '.' }) !== null));
  });
  if (totals.length && totals.length < body.length) {
    body = body.filter((r) => !totals.includes(r));
    fixes.push(`Removed ${plural(totals.length, 'total or subtotal row')} (they would be counted twice in sums).`);
  }

  const seen = new Set<string>();
  const beforeDup = body.length;
  body = body.filter((r) => {
    const key = JSON.stringify(r);
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
  if (body.length < beforeDup) fixes.push(`Removed ${plural(beforeDup - body.length, 'duplicate row')}.`);

  // Column types
  const columns: CleanColumn[] = [];
  const out: CleanCell[][] = body.map(() => []);
  let numbersFromText = 0;
  let datesWritten = 0;
  for (let c = 0; c < width; c++) {
    const values = body.map((r) => r[c] ?? null);
    const typed = typeColumn(values);
    numbersFromText += typed.numbersFromText;
    datesWritten += typed.datesWritten;
    let name = names[c];
    if (typed.percent && !/%/.test(name)) name = `${name} (%)`;
    columns.push({ name, type: typed.type, original: headerCells[c], oddValues: typed.odd });
    typed.cells.forEach((v, r) => out[r].push(v));
    if (typed.odd) {
      warnings.push(`Column "${name}": ${plural(typed.odd, 'value')} ${typed.odd === 1 ? 'is' : 'are'} not ${typed.type === 'date' ? 'a date' : 'a number'} like the rest and ${typed.odd === 1 ? 'was' : 'were'} kept as written.`);
    }
    if (typed.ambiguousDates) warnings.push(`Column "${name}": dates like 03/04/2024 could be day/month or month/day. They were read as day/month; check a few.`);
  }
  if (numbersFromText) fixes.push(`Read ${plural(numbersFromText, 'number')} that ${numbersFromText === 1 ? 'was' : 'were'} written as text (e.g. "1 234,50", "$1,200", "(500)").`);
  if (datesWritten) fixes.push(`Wrote ${plural(datesWritten, 'date')} as YYYY-MM-DD.`);

  const label = number ? ` table ${number}` : '';
  const endRow = start + blockRows.length;
  return {
    name: `${fileName} › ${grid.name}${label}`,
    where: `${grid.where}${grid.where.startsWith('sheet') ? `, rows ${start + 1}–${endRow}` : ''}`,
    columns,
    rows: out,
    rowCount: out.length,
    fixes,
    warnings,
  };
}

interface TypedColumn {
  type: ColumnType;
  cells: CleanCell[];
  odd: number;
  percent: boolean;
  numbersFromText: number;
  datesWritten: number;
  ambiguousDates: boolean;
}

/** Decides a column's type from its values (≥ 80% must agree) and converts the cells. */
export function typeColumn(values: RawCell[]): TypedColumn {
  const present = values.filter((v) => v !== null);
  const base: TypedColumn = { type: 'text', cells: values.map(plain), odd: 0, percent: false, numbersFromText: 0, datesWritten: 0, ambiguousDates: false };
  if (present.length === 0) return { ...base, type: 'empty' };
  const strings = present.filter((v): v is string => typeof v === 'string');

  // Dates (real Date cells or date strings)
  const order = detectDayOrder(strings);
  const asDate = (v: RawCell): string | null => (v instanceof Date ? isoFromDate(v) : typeof v === 'string' ? (parseDateParts(v, order.order) ? isoDate(parseDateParts(v, order.order)!) : null) : null);
  const dateHits = present.filter((v) => asDate(v) !== null).length;
  if (dateHits / present.length >= 0.8) {
    let odd = 0;
    let written = 0;
    const cells = values.map((v) => {
      if (v === null) return null;
      const d = asDate(v);
      if (d === null) {
        odd++;
        return plain(v);
      }
      if (typeof v === 'string' && d !== v) written++;
      if (v instanceof Date) written++;
      return d;
    });
    return { ...base, type: 'date', cells, odd, datesWritten: written, ambiguousDates: order.ambiguous };
  }

  // Numbers
  const style = detectNumberStyle(strings);
  let percentCount = 0;
  const asNumber = (v: RawCell): number | null => {
    if (typeof v === 'number') return v;
    if (typeof v !== 'string') return null;
    const p = parseNumber(v, style);
    if (p?.percent) percentCount++;
    return p ? p.value : null;
  };
  const numHits = present.filter((v) => asNumber(v) !== null).length;
  if (numHits / present.length >= 0.8) {
    percentCount = 0;
    let odd = 0;
    let fromText = 0;
    const cells = values.map((v) => {
      if (v === null) return null;
      const n = asNumber(v);
      if (n === null) {
        odd++;
        return plain(v);
      }
      if (typeof v === 'string') fromText++;
      return n;
    });
    const percent = percentCount > 0 && percentCount >= numHits * 0.8;
    return { ...base, type: 'number', cells, odd, percent, numbersFromText: fromText };
  }

  // Yes/no
  const bool = (v: RawCell): boolean | null => {
    if (typeof v === 'boolean') return v;
    if (typeof v !== 'string') return null;
    const l = v.toLowerCase();
    return BOOL_TRUE.has(l) ? true : BOOL_FALSE.has(l) ? false : null;
  };
  if (present.every((v) => bool(v) !== null) && present.some((v) => typeof v === 'string' && v.length > 1)) {
    return { ...base, type: 'boolean', cells: values.map((v) => (v === null ? null : bool(v))) };
  }
  return base;
}

function plain(v: RawCell): CleanCell {
  if (v === null) return null;
  if (v instanceof Date) return isoFromDate(v);
  return v;
}

// ───────────────────────────── text ─────────────────────────────

const MOJIBAKE_RE = /Ã[\u0080-¿]|â€[\u0080-¿™œ”“˜]|Â[ -¿]/g;

/** "CafÃ©" → "Café": text that was UTF-8 but read as Latin-1/Windows-1252 somewhere before. */
export function fixMojibake(text: string): { text: string; fixed: boolean } {
  const before = (text.match(MOJIBAKE_RE) ?? []).length;
  if (before < 2) return { text, fixed: false };
  const cp1252: Record<string, number> = { '€': 0x80, '‚': 0x82, 'ƒ': 0x83, '„': 0x84, '…': 0x85, '†': 0x86, '‡': 0x87, 'ˆ': 0x88, '‰': 0x89, 'Š': 0x8a, '‹': 0x8b, 'Œ': 0x8c, 'Ž': 0x8e, '‘': 0x91, '’': 0x92, '“': 0x93, '”': 0x94, '•': 0x95, '–': 0x96, '—': 0x97, '˜': 0x98, '™': 0x99, 'š': 0x9a, '›': 0x9b, 'œ': 0x9c, 'ž': 0x9e, 'Ÿ': 0x9f };
  const bytes: number[] = [];
  for (const ch of text) {
    const code = ch.codePointAt(0)!;
    if (code < 256) bytes.push(code);
    else if (cp1252[ch] !== undefined) bytes.push(cp1252[ch]);
    else return { text, fixed: false };
  }
  const repaired = Buffer.from(bytes).toString('utf8');
  if (repaired.includes('�')) return { text, fixed: false };
  return (repaired.match(MOJIBAKE_RE) ?? []).length < before ? { text: repaired, fixed: true } : { text, fixed: false };
}

const PAGE_NUMBER_RE = /^(page|sida|seite|p\.)?\s*\d{1,4}(\s*(of|av|von|\/)\s*\d{1,4})?$/i;

/** Cleans running text: repeated page headers/footers, page numbers, hyphenation, broken lines, spacing, mojibake. */
export function cleanText(raw: RawText, fileName: string): CleanText {
  const fixes: string[] = [];
  let pages = raw.pages.map((p) => p.replace(/\r\n?/g, '\n').replace(/[  ]/g, ' ').replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/g, ''));

  if (pages.length >= 3) {
    const key = (l: string) => l.trim().toLowerCase().replace(/\d+/g, '#');
    const counts = new Map<string, number>();
    for (const p of pages) {
      const lines = p.split('\n').filter((l) => l.trim());
      const edge = new Set([...lines.slice(0, 2), ...lines.slice(-2)].map(key));
      for (const k of edge) counts.set(k, (counts.get(k) ?? 0) + 1);
    }
    const repeated = new Set([...counts].filter(([k, n]) => k && n >= pages.length * 0.5).map(([k]) => k));
    if (repeated.size) {
      let removed = 0;
      pages = pages.map((p) => {
        const lines = p.split('\n');
        const nonEmpty = lines.map((l, i) => (l.trim() ? i : -1)).filter((i) => i >= 0);
        const edges = new Set([...nonEmpty.slice(0, 2), ...nonEmpty.slice(-2)]);
        return lines
          .filter((l, i) => {
            const drop = edges.has(i) && repeated.has(key(l));
            if (drop) removed++;
            return !drop;
          })
          .join('\n');
      });
      if (removed) fixes.push(`Removed ${plural(removed, 'repeated page header or footer line')}.`);
    }
  }

  let pageNumbers = 0;
  pages = pages.map((p) =>
    p
      .split('\n')
      .filter((l) => {
        const drop = PAGE_NUMBER_RE.test(l.trim());
        if (drop) pageNumbers++;
        return !drop;
      })
      .join('\n'),
  );
  if (pageNumbers) fixes.push(`Removed ${plural(pageNumbers, 'page number')}.`);

  let text = pages.join('\n\n');
  const hyphen = text.match(/([a-zåäöéü])-\n([a-zåäöéü])/g)?.length ?? 0;
  if (hyphen) {
    text = text.replace(/([a-zåäöéü])-\n([a-zåäöéü])/g, '$1$2');
    fixes.push(`Joined ${plural(hyphen, 'word')} split by a hyphen at the end of a line.`);
  }
  // Re-join lines that were broken in the middle of a sentence (PDF line wrapping).
  let joined = 0;
  text = text.replace(/([^\n.!?:;])\n(?=[a-zåäöéü(])/g, (_m, a: string) => {
    joined++;
    return `${a} `;
  });
  if (joined) fixes.push(`Re-joined ${plural(joined, 'line')} that ${joined === 1 ? 'was' : 'were'} broken in the middle of a sentence.`);

  const spaced = text.replace(/[ \t]{2,}/g, ' ').replace(/ +\n/g, '\n').replace(/\n{3,}/g, '\n\n').trim();
  if (spaced !== text.trim()) fixes.push('Removed extra spaces and blank lines.');
  text = spaced;
  const moji = fixMojibake(text);
  if (moji.fixed) {
    text = moji.text;
    fixes.push('Repaired garbled characters (like "Ã©" → "é") from a wrong text encoding.');
  }
  return { name: `${fileName} › ${raw.name}`, text, fixes };
}

/** Everything in one extracted file → clean tables, clean text and notes. */
export function cleanExtracted(ex: Extracted, fileName: string): { tables: CleanTable[]; texts: CleanText[]; notes: string[] } {
  const tables: CleanTable[] = [];
  const titles: string[] = [];
  for (const g of ex.grids) {
    const r = cleanGrid(g, fileName);
    tables.push(...r.tables);
    titles.push(...r.titles);
  }
  const texts = ex.texts.map((t) => cleanText(t, fileName)).filter((t) => t.text.trim());
  const notes = [...ex.notes];
  if (titles.length) notes.push(`Titles and notes found next to the tables: ${titles.slice(0, 8).map((t) => `"${t.slice(0, 80)}"`).join(', ')}${titles.length > 8 ? ', …' : ''}.`);
  if (tables.length === 0 && texts.length === 0 && notes.length === 0) notes.push('Nothing readable was found in this file.');
  return { tables, texts, notes };
}
