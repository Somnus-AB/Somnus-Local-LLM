import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import { randomUUID } from 'node:crypto';
import * as XLSX from 'xlsx';
import {
  CLEAN_MAX_BYTES,
  CLEAN_PREVIEW_ROWS,
  type CleanExportFormat,
  type CleanResult,
  type CleanSummary,
  type CleanTable,
} from '../../shared/clean';
import type { LibraryCollection } from '../../shared/library';
import type { LibraryService } from '../library/service';
import { HttpError, errorMessage } from '../security';
import { cleanExtracted } from './clean';
import { extractDocument } from './extract';
import { cellText, resultAsText } from './render';

/**
 * Clean data: results under `<dataDir>/clean/<id>/result.json` (all rows). The page gets summaries and previews; exports
 * and "Add to Library" read the full result. The original file is not kept.
 */

const ID_RE = /^[0-9a-f-]{36}$/;

export interface CleanExport {
  body: Buffer;
  fileName: string;
  contentType: string;
}

export interface ToLibraryResult {
  collection: LibraryCollection;
  /** False when indexing could not start (Ollama not running, embedding model missing, another update running) */
  started: boolean;
  message: string;
}

export class CleanService {
  private readonly root: string;

  constructor(
    dataDir: string,
    private readonly library: () => LibraryService | null,
  ) {
    this.root = path.join(dataDir, 'clean');
  }

  async clean(buf: Buffer, rawName: string): Promise<CleanResult> {
    const fileName = safeFileName(rawName) || 'file';
    if (buf.length === 0) throw new HttpError(400, 'The file is empty.');
    if (buf.length > CLEAN_MAX_BYTES) throw new HttpError(413, `The file is larger than ${CLEAN_MAX_BYTES / 1024 / 1024} MB.`);
    let extracted;
    try {
      extracted = await extractDocument(buf, fileName);
    } catch (err) {
      throw new HttpError(422, `Could not read ${fileName}: ${errorMessage(err)}`);
    }
    const cleaned = cleanExtracted(extracted, fileName);
    const result: CleanResult = {
      id: randomUUID(),
      fileName,
      fileKind: extracted.kind,
      sizeBytes: buf.length,
      createdAt: Date.now(),
      ...cleaned,
    };
    const dir = this.dir(result.id);
    await fsp.mkdir(dir, { recursive: true });
    await fsp.writeFile(path.join(dir, 'result.json'), JSON.stringify(result), 'utf8');
    return preview(result);
  }

  async list(): Promise<CleanSummary[]> {
    let entries: fs.Dirent[];
    try {
      entries = await fsp.readdir(this.root, { withFileTypes: true });
    } catch {
      return [];
    }
    const out: CleanSummary[] = [];
    for (const e of entries) {
      if (!e.isDirectory() || !ID_RE.test(e.name)) continue;
      try {
        out.push(summary(await this.full(e.name)));
      } catch {
        /* unreadable result: left alone */
      }
    }
    return out.sort((a, b) => b.createdAt - a.createdAt);
  }

  async get(id: string): Promise<CleanResult> {
    return preview(await this.full(id));
  }

  async remove(id: string): Promise<void> {
    await this.full(id);
    await fsp.rm(this.dir(id), { recursive: true, force: true });
  }

  async exportFile(id: string, format: CleanExportFormat, tableIndex?: number): Promise<CleanExport> {
    const r = await this.full(id);
    const base = r.fileName.replace(/\.[^.]+$/, '') || 'data';
    if (format === 'txt') {
      return { body: Buffer.from(resultAsText(r), 'utf8'), fileName: `${base} (clean).txt`, contentType: 'text/plain; charset=utf-8' };
    }
    if (format === 'json') {
      const json = {
        file: r.fileName,
        tables: r.tables.map((t) => ({ name: t.name, where: t.where, columns: t.columns, rows: t.rows.map((row) => rowObject(t, row)) })),
        texts: r.texts.map((t) => ({ name: t.name, text: t.text })),
        notes: r.notes,
      };
      return { body: Buffer.from(JSON.stringify(json, null, 2), 'utf8'), fileName: `${base} (clean).json`, contentType: 'application/json' };
    }
    if (r.tables.length === 0) throw new HttpError(400, 'No tables were found in this file. Export it as text instead.');
    if (format === 'csv') {
      const i = tableIndex ?? 0;
      const t = r.tables[i];
      if (!t) throw new HttpError(404, 'That table does not exist.');
      const suffix = r.tables.length > 1 ? ` table ${i + 1}` : '';
      return { body: Buffer.from('﻿' + toCsv(t), 'utf8'), fileName: `${base} (clean)${suffix}.csv`, contentType: 'text/csv; charset=utf-8' };
    }
    if (format === 'xlsx') {
      return { body: toXlsx(r.tables), fileName: `${base} (clean).xlsx`, contentType: 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet' };
    }
    throw new HttpError(400, 'Unknown export format.');
  }

  /**
   * Writes the cleaned data as text into `<id>/library/` and adds that folder to a Library collection (a new one named
   * after the file, or `collectionId`), then starts indexing it.
   */
  async toLibrary(id: string, opts: { collectionId?: string; name?: string } = {}): Promise<ToLibraryResult> {
    const lib = this.library();
    if (!lib) throw new HttpError(503, 'The Library is not available.');
    const r = await this.full(id);
    const folder = path.join(this.dir(id), 'library');
    await fsp.mkdir(folder, { recursive: true });
    const base = (r.fileName.replace(/\.[^.]+$/, '') || 'data').replace(/[^\w .-]+/g, '_').slice(0, 80);
    await fsp.writeFile(path.join(folder, `${base}.md`), resultAsText(r), 'utf8');
    const source = { kind: 'folder', path: folder, include: '**/*.md' };
    let collection = opts.collectionId
      ? await lib.addSources(opts.collectionId, [source])
      : await lib.create({ name: (opts.name ?? '').trim() || r.fileName, sources: [source] });
    try {
      collection = await lib.startUpdate(collection.id);
      return { collection, started: true, message: `Indexing ${r.fileName} into "${collection.name}".` };
    } catch (err) {
      return { collection, started: false, message: `Added to "${collection.name}", but indexing could not start: ${errorMessage(err)}` };
    }
  }

  private dir(id: string): string {
    if (!ID_RE.test(id)) throw new HttpError(404, 'Result not found.');
    return path.join(this.root, id);
  }

  private async full(id: string): Promise<CleanResult> {
    try {
      return JSON.parse(await fsp.readFile(path.join(this.dir(id), 'result.json'), 'utf8')) as CleanResult;
    } catch (err) {
      if (err instanceof HttpError) throw err;
      throw new HttpError(404, 'Result not found.');
    }
  }
}

function preview(r: CleanResult): CleanResult {
  return { ...r, tables: r.tables.map((t) => ({ ...t, rows: t.rows.slice(0, CLEAN_PREVIEW_ROWS) })) };
}

function summary(r: CleanResult): CleanSummary {
  return {
    id: r.id,
    fileName: r.fileName,
    fileKind: r.fileKind,
    sizeBytes: r.sizeBytes,
    createdAt: r.createdAt,
    tables: r.tables.map((t) => ({ name: t.name, rows: t.rowCount, columns: t.columns.length })),
    textChars: r.texts.reduce((n, t) => n + t.text.length, 0),
    notes: r.notes,
  };
}

function rowObject(t: CleanTable, row: CleanTable['rows'][number]): Record<string, unknown> {
  const o: Record<string, unknown> = {};
  t.columns.forEach((c, i) => {
    o[c.name] = row[i] ?? null;
  });
  return o;
}

export function csvField(s: string): string {
  return /[",\r\n]/.test(s) || /^\s|\s$/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

export function toCsv(t: CleanTable): string {
  const lines = [t.columns.map((c) => csvField(c.name)).join(',')];
  for (const row of t.rows) lines.push(row.map((v) => csvField(cellText(v))).join(','));
  return lines.join('\r\n') + '\r\n';
}

const ISO_DATE_RE = /^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2}))?)?$/;

function toXlsx(tables: CleanTable[]): Buffer {
  const wb = XLSX.utils.book_new();
  const used = new Set<string>();
  for (const t of tables) {
    const aoa: unknown[][] = [t.columns.map((c) => c.name)];
    for (const row of t.rows) {
      aoa.push(
        row.map((v, i) => {
          if (t.columns[i]?.type === 'date' && typeof v === 'string') {
            const m = ISO_DATE_RE.exec(v);
            if (m) return new Date(Date.UTC(+m[1], +m[2] - 1, +m[3], +(m[4] ?? 0), +(m[5] ?? 0), +(m[6] ?? 0)));
          }
          return v;
        }),
      );
    }
    const ws = XLSX.utils.aoa_to_sheet(aoa, { cellDates: true, dateNF: 'yyyy-mm-dd', UTC: true });
    ws['!cols'] = t.columns.map((c) => ({ wch: Math.min(40, Math.max(8, c.name.length + 2)) }));
    XLSX.utils.book_append_sheet(wb, ws, sheetName(t.name, used));
  }
  return XLSX.write(wb, { type: 'buffer', bookType: 'xlsx', compression: true }) as Buffer;
}

/** Excel sheet names: at most 31 characters, none of []:*?/\ and unique. */
export function sheetName(raw: string, used: Set<string>): string {
  const last = raw.split('›').pop()!.trim();
  const base = last.replace(/[[\]:*?/\\]/g, ' ').replace(/\s+/g, ' ').trim().slice(0, 28) || 'Table';
  let name = base;
  for (let n = 2; used.has(name.toLowerCase()); n++) name = `${base.slice(0, 26)} ${n}`;
  used.add(name.toLowerCase());
  return name;
}

function safeFileName(raw: string): string {
  return path.basename(String(raw).replace(/\\/g, '/')).replace(/[\x00-\x1f<>:"|?*]/g, '').trim().slice(0, 200);
}
