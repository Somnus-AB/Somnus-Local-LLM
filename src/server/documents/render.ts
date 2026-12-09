import type { CleanCell, CleanResult, CleanTable } from '../../shared/clean';

/**
 * Cleaned data as plain text for the Library (RAG) and the .txt export. Tables become one line per row in
 * "Column: value; Column: value" form, so every piece the Library cuts still says what each number means; a heading
 * per table (repeated every ROWS_PER_SECTION rows) keeps the table's name next to its rows.
 */

const ROWS_PER_SECTION = 40;

export function cellText(v: CleanCell): string {
  if (v === null) return '';
  if (typeof v === 'boolean') return v ? 'yes' : 'no';
  return String(v);
}

export function tableAsRecords(table: CleanTable): string {
  const out: string[] = [];
  const names = table.columns.map((c) => c.name);
  for (let i = 0; i < table.rows.length; i++) {
    if (i % ROWS_PER_SECTION === 0) {
      if (i) out.push('');
      out.push(`## ${table.name}${i ? ` (continued, row ${i + 1})` : ''}`);
      if (i === 0) out.push(`Columns: ${names.join(', ')}. ${table.rowCount} rows.`, '');
    }
    const parts: string[] = [];
    table.rows[i].forEach((v, c) => {
      const s = cellText(v);
      if (s) parts.push(`${names[c]}: ${s}`);
    });
    if (parts.length) out.push(`- ${parts.join('; ')}`);
  }
  return out.join('\n');
}

/** The whole result as one text: notes, running text, then every table as records. */
export function resultAsText(result: Pick<CleanResult, 'fileName' | 'tables' | 'texts' | 'notes'>): string {
  const parts: string[] = [`# ${result.fileName}`];
  for (const t of result.texts) parts.push(`## ${t.name}\n\n${t.text}`);
  for (const t of result.tables) parts.push(tableAsRecords(t));
  return parts.join('\n\n').trim() + '\n';
}
