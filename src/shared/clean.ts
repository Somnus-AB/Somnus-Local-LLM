/**
 * Clean data: the user drops any file (text in any encoding, CSV/TSV, Excel xlsx/xlsm/xlsb/xls/ods, PDF, Word docx,
 * JSON, HTML); Somnus finds the tables and text in it, cleans them and offers the result as CSV, Excel, JSON or text,
 * or adds it to a Library collection (RAG). Shared by the server (src/server/documents) and the UI
 * (components/clean).
 */

export type CleanCell = string | number | boolean | null;

export type ColumnType = 'number' | 'date' | 'boolean' | 'text' | 'empty';

export interface CleanColumn {
  name: string;
  type: ColumnType;
  /** The header as it was in the file ('' when there was none) */
  original: string;
  /** Values that could not be read as the column's type and were kept as text */
  oddValues: number;
}

export interface CleanTable {
  /** "Sales.xlsx › Sheet1", "report.pdf › table on page 3" */
  name: string;
  /** Where it was found: sheet, rows, page */
  where: string;
  columns: CleanColumn[];
  /** All rows on disk; the page gets the first CLEAN_PREVIEW_ROWS (see rowCount) */
  rows: CleanCell[][];
  /** Rows in the full table */
  rowCount: number;
  /** What was fixed, in plain words ("Removed 3 empty rows") */
  fixes: string[];
  /** What the user should check, in plain words ("Dates like 03/04/2024 could be day/month or month/day") */
  warnings: string[];
}

export interface CleanText {
  name: string;
  text: string;
  fixes: string[];
}

export interface CleanResult {
  id: string;
  fileName: string;
  /** What kind of file it was, in plain words ("Excel workbook (.xlsb)") */
  fileKind: string;
  sizeBytes: number;
  createdAt: number;
  tables: CleanTable[];
  /** Running text that is not a table (PDF pages, Word paragraphs, plain text) */
  texts: CleanText[];
  /** Overall notes (e.g. "The PDF has no text layer — it is probably a scan") */
  notes: string[];
}

/** The list view: a result without its rows and texts. */
export interface CleanSummary {
  id: string;
  fileName: string;
  fileKind: string;
  sizeBytes: number;
  createdAt: number;
  tables: { name: string; rows: number; columns: number }[];
  textChars: number;
  notes: string[];
}

/** First rows of each table, for the page (the full rows are on disk). */
export const CLEAN_PREVIEW_ROWS = 200;

/** Largest file the page accepts. */
export const CLEAN_MAX_BYTES = 100 * 1024 * 1024;

export type CleanExportFormat = 'csv' | 'xlsx' | 'json' | 'txt';

/** File types the drop zone suggests (any file can still be tried). */
export const CLEAN_ACCEPT =
  '.csv,.tsv,.txt,.dat,.log,.asc,.prn,.xlsx,.xlsm,.xlsb,.xls,.ods,.pdf,.docx,.json,.jsonl,.html,.htm,.xml,.md';
