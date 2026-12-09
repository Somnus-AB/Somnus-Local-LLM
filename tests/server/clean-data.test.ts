import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import zlib from 'node:zlib';
import * as XLSX from 'xlsx';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { cleanExtracted, cleanGrid, detectDayOrder, detectNumberStyle, fixMojibake, parseNumber, typeColumn } from '../../src/server/documents/clean';
import { decodeText, extractDocument, pdfLines, pdfTables, sniffDelimiter } from '../../src/server/documents/extract';
import { resultAsText, tableAsRecords } from '../../src/server/documents/render';
import { CleanService, csvField, sheetName } from '../../src/server/documents/service';
import { readZipText } from '../../src/server/documents/zip';
import type { Embedder } from '../../src/server/library/embed';
import { retrievePassages, withLibrary } from '../../src/server/library/retrieve';
import { LibraryService } from '../../src/server/library/service';
import { validateSessionSettingsPatch } from '../../src/server/sessions/store';

let tmp: string;

beforeEach(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-clean-'));
});

afterEach(() => {
  fs.rmSync(tmp, { recursive: true, force: true });
});

/** Minimal stored (uncompressed) ZIP writer for test files. */
function makeZip(files: Record<string, string>): Buffer {
  const locals: Buffer[] = [];
  const centrals: Buffer[] = [];
  let offset = 0;
  for (const [name, text] of Object.entries(files)) {
    const data = Buffer.from(text, 'utf8');
    const nameBuf = Buffer.from(name, 'utf8');
    const crc = zlib.crc32 ? zlib.crc32(data) : 0;
    const local = Buffer.alloc(30);
    local.writeUInt32LE(0x04034b50, 0);
    local.writeUInt16LE(20, 4);
    local.writeUInt32LE(crc, 14);
    local.writeUInt32LE(data.length, 18);
    local.writeUInt32LE(data.length, 22);
    local.writeUInt16LE(nameBuf.length, 26);
    const central = Buffer.alloc(46);
    central.writeUInt32LE(0x02014b50, 0);
    central.writeUInt16LE(20, 6);
    central.writeUInt32LE(crc, 16);
    central.writeUInt32LE(data.length, 20);
    central.writeUInt32LE(data.length, 24);
    central.writeUInt16LE(nameBuf.length, 28);
    central.writeUInt32LE(offset, 42);
    locals.push(local, nameBuf, data);
    centrals.push(central, nameBuf);
    offset += 30 + nameBuf.length + data.length;
  }
  const cen = Buffer.concat(centrals);
  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(0x06054b50, 0);
  eocd.writeUInt16LE(Object.keys(files).length, 8);
  eocd.writeUInt16LE(Object.keys(files).length, 10);
  eocd.writeUInt32LE(cen.length, 12);
  eocd.writeUInt32LE(offset, 16);
  return Buffer.concat([...locals, cen, eocd]);
}

describe('text decoding and delimiters', () => {
  it('reads UTF-8 with a BOM, UTF-16 and Windows-1252', () => {
    expect(decodeText(Buffer.from('\uFEFFhé', 'utf8'))).toEqual({ text: 'hé', encoding: 'utf-8' });
    const utf16 = Buffer.concat([Buffer.from([0xff, 0xfe]), Buffer.from('a;b\n1;2', 'utf16le')]);
    expect(decodeText(utf16).text).toBe('a;b\n1;2');
    const cp1252 = Buffer.from([0x43, 0x61, 0x66, 0xe9, 0x20, 0x80]); // "Café €"
    expect(decodeText(cp1252).text).toBe('Café €');
  });

  it('finds the delimiter', () => {
    expect(sniffDelimiter('a;b;c\n1;2;3\n4;5;6')).toBe(';');
    expect(sniffDelimiter('a\tb\n1\t2\n3\t4')).toBe('\t');
    expect(sniffDelimiter('just a sentence, with a comma.\nAnd another line.')).toBeNull();
  });
});

describe('numbers, dates and columns', () => {
  it('detects European number style and parses money and negatives', () => {
    const style = detectNumberStyle(['1.234,50', '2.000,00', '12,5']);
    expect(parseNumber('1.234,50', style)?.value).toBe(1234.5);
    expect(parseNumber('(1.000,00)', style)?.value).toBe(-1000);
    const us = detectNumberStyle(['$1,234.50', '2,000.00']);
    expect(parseNumber('$1,234.50', us)?.value).toBe(1234.5);
    expect(parseNumber('12%', us)).toEqual({ value: 12, percent: true });
  });

  it('works out day/month order from the values', () => {
    expect(detectDayOrder(['13/01/2024', '02/03/2024']).order).toBe('dmy');
    expect(detectDayOrder(['01/13/2024', '02/03/2024']).order).toBe('mdy');
    expect(detectDayOrder(['01/02/2024', '02/03/2024']).ambiguous).toBe(true);
  });

  it('types a column when most values agree and counts the rest as odd', () => {
    const t = typeColumn(['1', '2', '3', '4', 'n/a?']);
    expect(t.type).toBe('number');
    expect(t.odd).toBe(1);
    expect(typeColumn(['2024-01-05', '2024-02-10']).cells).toEqual(['2024-01-05', '2024-02-10']);
    expect(typeColumn(['yes', 'no', 'yes']).type).toBe('boolean');
    expect(typeColumn([null, null]).type).toBe('empty');
  });

  it('repairs mojibake', () => {
    expect(fixMojibake('CafÃ© crÃ¨me')).toEqual({ text: 'Café crème', fixed: true });
    expect(fixMojibake('Plain text').fixed).toBe(false);
  });
});

describe('table cleaning', () => {
  it('skips titles and empty rows, finds the header, drops totals and duplicates', () => {
    const { tables, titles } = cleanGrid(
      {
        name: 'Sheet1',
        where: 'sheet Sheet1',
        rows: [
          ['Sales report 2024', null, null],
          [null, null, null],
          ['Date', 'Region', 'Amount'],
          ['05/01/2024', ' North ', '1,200.50'],
          ['06/01/2024', 'South', '800'],
          ['06/01/2024', 'South', '800'],
          ['13/01/2024', 'East', '-'],
          ['Total', null, '2,000.50'],
        ],
      },
      'sales.xlsx',
    );
    expect(titles).toContain('Sales report 2024');
    expect(tables).toHaveLength(1);
    const t = tables[0];
    expect(t.columns.map((c) => c.name)).toEqual(['Date', 'Region', 'Amount']);
    expect(t.columns.map((c) => c.type)).toEqual(['date', 'text', 'number']);
    expect(t.rows).toEqual([
      ['2024-01-05', 'North', 1200.5],
      ['2024-01-06', 'South', 800],
      ['2024-01-13', 'East', null],
    ]);
    expect(t.rowCount).toBe(3);
    expect(t.fixes.join(' ')).toMatch(/total/i);
    expect(t.fixes.join(' ')).toMatch(/duplicate/i);
  });

  it('splits two tables separated by empty rows', () => {
    const { tables } = cleanGrid(
      {
        name: 'S',
        where: 'sheet S',
        rows: [['a', 'b'], ['1', '2'], ['3', '4'], [null, null], [null, null], ['name', 'age'], ['Ann', '30'], ['Bo', '41']],
      },
      'x.csv',
    );
    expect(tables).toHaveLength(2);
    expect(tables[1].columns.map((c) => c.name)).toEqual(['name', 'age']);
  });

  it('gives columns without a header a name', () => {
    const { tables } = cleanGrid({ name: 'S', where: '', rows: [['1', '2'], ['3', '4'], ['5', '6']] }, 'x.csv');
    expect(tables[0].columns.every((c) => c.name.length > 0)).toBe(true);
    expect(new Set(tables[0].columns.map((c) => c.name)).size).toBe(2);
  });
});

describe('extract any file', () => {
  it('reads a semicolon CSV in Windows-1252 with European numbers', async () => {
    const csv = Buffer.from('Produkt;Pris;Datum\r\nKaffe;12,50;2024-03-01\r\nTé;9,90;2024-03-02\r\n', 'latin1');
    const ex = await extractDocument(csv, 'prices.csv');
    const { tables } = cleanExtracted(ex, 'prices.csv');
    expect(tables).toHaveLength(1);
    expect(tables[0].rows).toEqual([
      ['Kaffe', 12.5, '2024-03-01'],
      ['Té', 9.9, '2024-03-02'],
    ]);
  });

  it('reads every sheet of an xlsx workbook, with real dates', async () => {
    const wb = XLSX.utils.book_new();
    XLSX.utils.book_append_sheet(
      wb,
      XLSX.utils.aoa_to_sheet([
        ['Name', 'Joined', 'Score'],
        ['Ann', new Date(2024, 0, 15), 91],
        ['Bo', new Date(2024, 1, 20), 78],
      ], { cellDates: true }),
      'People',
    );
    XLSX.utils.book_append_sheet(wb, XLSX.utils.aoa_to_sheet([['k', 'v'], ['a', 1], ['b', 2]]), 'Other');
    const buf = XLSX.write(wb, { type: 'buffer', bookType: 'xlsx' }) as Buffer;
    const ex = await extractDocument(buf, 'people.xlsx');
    expect(ex.kind).toMatch(/Excel/);
    const { tables } = cleanExtracted(ex, 'people.xlsx');
    expect(tables).toHaveLength(2);
    expect(tables[0].columns.map((c) => c.type)).toEqual(['text', 'date', 'number']);
    expect(tables[0].rows[0]).toEqual(['Ann', '2024-01-15', 91]);
  });

  it('reads xlsb (binary Excel)', async () => {
    const wb = XLSX.utils.book_new();
    XLSX.utils.book_append_sheet(wb, XLSX.utils.aoa_to_sheet([['a', 'b'], [1, 2], [3, 4]]), 'Data');
    const buf = XLSX.write(wb, { type: 'buffer', bookType: 'xlsb' }) as Buffer;
    const { tables } = cleanExtracted(await extractDocument(buf, 'data.xlsb'), 'data.xlsb');
    expect(tables[0].rows).toEqual([
      [1, 2],
      [3, 4],
    ]);
  });

  it('reads Word paragraphs and tables', async () => {
    const xml =
      '<w:document xmlns:w="x"><w:body>' +
      '<w:p><w:r><w:t>Quarterly notes</w:t></w:r></w:p>' +
      '<w:tbl>' +
      '<w:tr><w:tc><w:p><w:r><w:t>City</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Visitors</w:t></w:r></w:p></w:tc></w:tr>' +
      '<w:tr><w:tc><w:p><w:r><w:t>Oslo</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>1 200</w:t></w:r></w:p></w:tc></w:tr>' +
      '<w:tr><w:tc><w:p><w:r><w:t>Bergen</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>800</w:t></w:r></w:p></w:tc></w:tr>' +
      '</w:tbl>' +
      '<w:p><w:r><w:t>The end.</w:t></w:r></w:p>' +
      '</w:body></w:document>';
    const buf = makeZip({ '[Content_Types].xml': '<Types/>', 'word/document.xml': xml });
    expect(readZipText(buf, 'word/document.xml')).toBe(xml);
    const ex = await extractDocument(buf, 'notes.docx');
    const { tables, texts } = cleanExtracted(ex, 'notes.docx');
    expect(tables[0].columns.map((c) => c.name)).toEqual(['City', 'Visitors']);
    expect(texts[0].text).toContain('Quarterly notes');
    expect(texts[0].text).toContain('The end.');
  });

  it('turns JSON records into a table', async () => {
    const buf = Buffer.from(JSON.stringify([{ id: 1, name: 'a' }, { id: 2, name: 'b' }, { id: 3, name: 'c' }]));
    const { tables } = cleanExtracted(await extractDocument(buf, 'rows.json'), 'rows.json');
    expect(tables[0].columns.map((c) => c.name)).toEqual(['id', 'name']);
    expect(tables[0].rowCount).toBe(3);
  });

  it('says so for a binary file it cannot read', async () => {
    const ex = await extractDocument(Buffer.from([0, 1, 2, 3, 0, 0, 255, 254, 0, 7, 0, 9]), 'blob.bin');
    expect(cleanExtracted(ex, 'blob.bin').notes.join(' ')).toMatch(/does not look like/);
  });

  it('finds tables in positioned PDF text', () => {
    const item = (str: string, x: number, y: number) => ({ str, x, y, width: str.length * 5, height: 10, fontSize: 10, hasEOL: false });
    const items = [
      item('Invoice summary', 50, 800),
      item('Item', 50, 760),
      item('Qty', 200, 760),
      item('Price', 300, 760),
      item('Apples', 50, 745),
      item('3', 200, 745),
      item('1.50', 300, 745),
      item('Pears', 50, 730),
      item('5', 200, 730),
      item('2.00', 300, 730),
      item('Plums', 50, 715),
      item('2', 200, 715),
      item('0.80', 300, 715),
    ];
    const { tables, rest } = pdfTables(pdfLines(items));
    expect(tables).toHaveLength(1);
    expect(tables[0][0]).toEqual(['Item', 'Qty', 'Price']);
    expect(tables[0]).toHaveLength(4);
    expect(rest.map((l) => l.cells.map((c) => c.text).join(' '))).toContain('Invoice summary');
  });
});

describe('records for the Library', () => {
  it('writes every row with its column names', () => {
    const text = tableAsRecords({
      name: 'sales.csv › table',
      where: '',
      columns: [
        { name: 'Region', type: 'text', original: 'Region', oddValues: 0 },
        { name: 'Amount', type: 'number', original: 'Amount', oddValues: 0 },
      ],
      rows: [
        ['North', 10],
        ['South', null],
      ],
      rowCount: 2,
      fixes: [],
      warnings: [],
    });
    expect(text).toContain('- Region: North; Amount: 10');
    expect(text).toContain('- Region: South');
    expect(text).not.toContain('Amount: \n');
  });

  it('quotes CSV fields and names sheets safely', () => {
    expect(csvField('a,b')).toBe('"a,b"');
    expect(csvField('say "hi"')).toBe('"say ""hi"""');
    expect(csvField('plain')).toBe('plain');
    const used = new Set<string>();
    expect(sheetName('file.xlsx › Q1/Q2 [draft]', used)).toBe('Q1 Q2 draft');
    expect(sheetName('other › Q1/Q2 [draft]', used)).toBe('Q1 Q2 draft 2');
    expect(sheetName('x › ' + 'a'.repeat(60), used).length).toBeLessThanOrEqual(31);
  });
});

/** Bag-of-words vectors, as in library.test.ts. */
function fakeEmbedder(): Embedder {
  const DIMS = 32;
  return {
    async embed(texts) {
      return texts.map((text) => {
        const v = new Array<number>(DIMS).fill(0);
        for (const w of text.toLowerCase().match(/[a-z]+/g) ?? []) {
          let h = 0;
          for (const ch of w) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
          v[h % DIMS] += 1;
        }
        return v.some((x) => x !== 0) ? v : [1, ...new Array<number>(DIMS - 1).fill(0)];
      });
    },
  };
}

function library(dataDir: string): LibraryService {
  return new LibraryService({
    dataDir,
    ollamaUrl: () => 'http://127.0.0.1:1',
    sources: { datasetsDir: path.join(dataDir, 'training', 'datasets'), sessions: () => [] },
    embedder: fakeEmbedder(),
    isModelInstalled: async () => true,
  });
}

describe('CleanService', () => {
  it('cleans, lists, exports, adds to the Library and deletes', async () => {
    const dataDir = path.join(tmp, 'data');
    const lib = library(dataDir);
    const svc = new CleanService(dataDir, () => lib);
    const csv = 'Fruit,Colour,Price\nBanana,yellow,"1,20"\nApple,red,0.90\nKiwi,green,0.50\n';
    const r = await svc.clean(Buffer.from(csv), 'C:\\fake\\fruit.csv');
    expect(r.fileName).toBe('fruit.csv');
    expect(r.tables[0].rowCount).toBe(3);

    const list = await svc.list();
    expect(list.map((x) => x.id)).toEqual([r.id]);
    expect(list[0].tables[0]).toEqual({ name: r.tables[0].name, rows: 3, columns: 3 });

    const csvOut = await svc.exportFile(r.id, 'csv', 0);
    expect(csvOut.body.toString('utf8').startsWith('\uFEFFFruit,Colour,Price\r\nBanana,yellow,')).toBe(true);
    const xlsxOut = await svc.exportFile(r.id, 'xlsx');
    const back = XLSX.read(xlsxOut.body, { type: 'buffer' });
    expect(XLSX.utils.sheet_to_json(back.Sheets[back.SheetNames[0]], { header: 1 })[1]).toEqual(['Banana', 'yellow', expect.any(Number)]);
    const json = JSON.parse((await svc.exportFile(r.id, 'json')).body.toString('utf8'));
    expect(json.tables[0].rows[1]).toEqual({ Fruit: 'Apple', Colour: 'red', Price: 0.9 });
    expect((await svc.exportFile(r.id, 'txt')).body.toString('utf8')).toContain('Fruit: Kiwi; Colour: green; Price: 0.5');

    const added = await svc.toLibrary(r.id);
    expect(added.started).toBe(true);
    await lib.idle();
    const hits = await lib.search('kiwi green', { collectionIds: [added.collection.id] });
    expect(hits[0].text).toContain('Kiwi');

    await svc.remove(r.id);
    expect(await svc.list()).toEqual([]);
    await expect(svc.get(r.id)).rejects.toThrow(/not found/i);
    await expect(svc.get('../../etc')).rejects.toThrow(/not found/i);
  });

  it('refuses empty files', async () => {
    const svc = new CleanService(path.join(tmp, 'data'), () => null);
    await expect(svc.clean(Buffer.alloc(0), 'x.csv')).rejects.toThrow(/empty/);
  });
});

describe('Library reads documents and answers chats (RAG)', () => {
  it('indexes an xlsx file in a folder as records', async () => {
    const dataDir = path.join(tmp, 'data');
    const folder = path.join(tmp, 'docs');
    fs.mkdirSync(folder);
    const wb = XLSX.utils.book_new();
    XLSX.utils.book_append_sheet(wb, XLSX.utils.aoa_to_sheet([['Planet', 'Moons'], ['Mars', 2], ['Jupiter', 95], ['Earth', 1]]), 'Planets');
    fs.writeFileSync(path.join(folder, 'planets.xlsx'), XLSX.write(wb, { type: 'buffer', bookType: 'xlsx' }) as Buffer);
    const lib = library(dataDir);
    const c = await lib.create({ name: 'Docs', sources: [{ kind: 'folder', path: folder }] });
    await lib.startUpdate(c.id);
    await lib.idle();
    expect(lib.get(c.id).items).toBe(1);
    const hits = await lib.search('jupiter moons', { collectionIds: [c.id] });
    expect(hits[0].text).toContain('Planet: Jupiter; Moons: 95');
  });

  it('finds passages for a message and formats them for the model', async () => {
    const dataDir = path.join(tmp, 'data');
    const folder = path.join(tmp, 'notes');
    fs.mkdirSync(folder);
    fs.writeFileSync(path.join(folder, 'refunds.md'), 'Refunds are paid within fourteen days of the return.\n');
    const lib = library(dataDir);
    const c = await lib.create({ name: 'Policies', sources: [{ kind: 'folder', path: folder }] });
    await lib.startUpdate(c.id);
    await lib.idle();

    const found = await retrievePassages(lib, [c.id], 'refunds are paid within how many days');
    expect(found?.note).toBeNull();
    expect(found?.passages[0]).toMatchObject({ n: 1, collectionName: 'Policies' });
    const text = withLibrary('When are refunds paid?', found!.passages);
    expect(text).toMatch(/^When are refunds paid\?\n\n<library_context>/);
    expect(text).toContain('[1] ');
    expect(text).toContain('fourteen days');

    expect(await retrievePassages(lib, [], 'x')).toBeNull();
    expect((await retrievePassages(lib, ['00000000-0000-0000-0000-000000000000'], 'x'))?.note).toMatch(/no longer exist/);
    expect((await retrievePassages(null, [c.id], 'x'))?.note).toMatch(/not available/);
    expect(withLibrary('hi', undefined)).toBe('hi');
  });

  it('validates libraryIds in session settings', () => {
    expect(validateSessionSettingsPatch({ libraryIds: ['0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0'] })).toEqual({
      libraryIds: ['0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0'],
    });
    expect(() => validateSessionSettingsPatch({ libraryIds: 'x' })).toThrow();
    expect(() => validateSessionSettingsPatch({ libraryIds: ['../bad'] })).toThrow();
  });
});

describe('text output', () => {
  it('puts notes, text and tables in one document', () => {
    const out = resultAsText({ fileName: 'a.pdf', notes: [], texts: [{ name: 'a.pdf › text', text: 'Hello.', fixes: [] }], tables: [] });
    expect(out).toBe('# a.pdf\n\n## a.pdf › text\n\nHello.\n');
  });
});

describe('date edge cases', () => {
  it('keeps four-digit years and accepts a time after the date', async () => {
    const { parseDateParts } = await import('../../src/server/documents/clean');
    expect(parseDateParts('05/01/2024', 'dmy')).toMatchObject({ y: 2024, m: 1, d: 5 });
    expect(parseDateParts('05/01/24', 'dmy')).toMatchObject({ y: 2024 });
    expect(parseDateParts('2024-01-05T14:30:00Z', 'dmy')).toMatchObject({ y: 2024, time: '14:30:00' });
    expect(parseDateParts('2024-01-05 00:00', 'dmy')).toMatchObject({ y: 2024, time: null });
    expect(parseDateParts('05/01/2024 and more', 'dmy')).toBeNull();
    expect(parseDateParts('5 Jan 2024', 'dmy')).toMatchObject({ y: 2024, m: 1, d: 5 });
  });
});
