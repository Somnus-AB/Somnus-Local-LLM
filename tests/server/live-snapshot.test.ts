import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { SnapshotTail, writeLinesAtomic } from '../../src/server/reinforce/live/snapshot';

let tmp: string | null = null;
afterEach(() => {
  if (tmp) fs.rmSync(tmp, { recursive: true, force: true });
  tmp = null;
});

describe('§22.4 train snapshot caps', () => {
  it('keeps the newest lines within the line cap and the byte cap', () => {
    const t = new SnapshotTail(5, 1_000_000);
    for (let i = 1; i <= 12; i++) t.push(`line ${i}`);
    expect(t.lines()).toEqual(['line 8', 'line 9', 'line 10', 'line 11', 'line 12']);
    const b = new SnapshotTail(1_000_000, 50); // 50 chars: each line below is 10 chars + newline
    for (let i = 0; i < 20; i++) b.push(`${String(i).padStart(2, '0')}${'x'.repeat(8)}`);
    expect(b.length).toBe(4);
    expect(b.lines()[0]).toMatch(/^16/);
    expect(b.lines().at(-1)).toMatch(/^19/);
    // one line larger than the budget is still kept (never an empty snapshot while lines exist)
    const one = new SnapshotTail(10, 5);
    one.push('a very long line');
    expect(one.lines()).toEqual(['a very long line']);
  });

  it('compacts the dropped prefix so memory does not grow with the stream', () => {
    const t = new SnapshotTail(100, 1e9);
    for (let i = 0; i < 20_000; i++) t.push(`${i}`);
    expect(t.length).toBe(100);
    expect(t.lines()[0]).toBe('19900');
    expect(t.lines()[99]).toBe('19999');
  });

  it('writes the lines in chunks through a temp file and leaves no temp file behind', async () => {
    tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-snapshot-'));
    const file = path.join(tmp, 'train', 'observations.jsonl');
    const lines = Array.from({ length: 1234 }, (_, i) => JSON.stringify({ seq: i, observation: { x: 'y'.repeat(100) } }));
    await writeLinesAtomic(file, lines, 100);
    const back = fs.readFileSync(file, 'utf8');
    expect(back.endsWith('\n')).toBe(true);
    expect(back.split('\n').filter(Boolean)).toEqual(lines);
    expect(fs.readdirSync(path.dirname(file))).toEqual(['observations.jsonl']);
    await writeLinesAtomic(file, []);
    expect(fs.readFileSync(file, 'utf8')).toBe('\n'.repeat(0) + '');
  });
});
