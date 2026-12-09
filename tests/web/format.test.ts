import { describe, expect, it } from 'vitest';
import type { SessionSummary } from '../../src/shared/protocol';
import {
  basename,
  errorMessage,
  formatBytes,
  formatDuration,
  formatRelativeTime,
  formatTokens,
  groupSessionsByDate,
  samePath,
  shortModelName,
  shortenPath,
  splitPathSegments,
} from '../../src/web/lib/format';

const NOW = new Date(2026, 8, 13, 15, 0, 0).getTime();
const MIN = 60_000;
const HOUR = 60 * MIN;

function summary(id: string, updatedAt: number): SessionSummary {
  return { id, mode: 'code', title: id, createdAt: updatedAt, updatedAt, workspace: null, model: '', messageCount: 0 };
}

describe('formatRelativeTime', () => {
  it('formats recent times', () => {
    expect(formatRelativeTime(NOW - 10_000, NOW)).toBe('just now');
    expect(formatRelativeTime(NOW + 5_000, NOW)).toBe('just now');
    expect(formatRelativeTime(NOW - 90_000, NOW)).toBe('1m ago');
    expect(formatRelativeTime(NOW - 42 * MIN, NOW)).toBe('42m ago');
    expect(formatRelativeTime(NOW - 3 * HOUR, NOW)).toBe('3h ago');
  });

  it('formats days and dates', () => {
    expect(formatRelativeTime(new Date(2026, 8, 12, 9, 0).getTime(), NOW)).toBe('Yesterday');
    expect(formatRelativeTime(new Date(2026, 8, 9, 9, 0).getTime(), NOW)).toBe('4d ago');
    expect(formatRelativeTime(new Date(2026, 2, 4, 9, 0).getTime(), NOW)).toBe('Mar 4');
    expect(formatRelativeTime(new Date(2024, 2, 4, 9, 0).getTime(), NOW)).toBe('Mar 4, 2024');
    expect(formatRelativeTime(Number.NaN, NOW)).toBe('');
  });
});

describe('formatDuration', () => {
  it('matches the spec examples', () => {
    expect(formatDuration(850)).toBe('850ms');
    expect(formatDuration(12_400)).toBe('12s');
    expect(formatDuration(125_000)).toBe('2m 5s');
    expect(formatDuration(3_780_000)).toBe('1h 3m');
  });

  it('handles edge values', () => {
    expect(formatDuration(0)).toBe('0ms');
    expect(formatDuration(-5)).toBe('0ms');
    expect(formatDuration(Number.NaN)).toBe('0ms');
    expect(formatDuration(59_999)).toBe('59s');
  });
});

describe('formatBytes', () => {
  it('uses binary units', () => {
    expect(formatBytes(0)).toBe('0 B');
    expect(formatBytes(512)).toBe('512 B');
    expect(formatBytes(1536)).toBe('1.5 KB');
    expect(formatBytes(5 * 1024 * 1024)).toBe('5 MB');
    expect(formatBytes(4.7 * 1024 ** 3)).toBe('4.7 GB');
    expect(formatBytes(20 * 1024 ** 3)).toBe('20 GB');
  });
});

describe('formatTokens', () => {
  it('formats token counts', () => {
    expect(formatTokens(950)).toBe('950');
    expect(formatTokens(12_300)).toBe('12.3k');
    expect(formatTokens(32_000)).toBe('32k');
    expect(formatTokens(32_768)).toBe('32k');
    expect(formatTokens(262_144)).toBe('256k');
    expect(formatTokens(1_048_576)).toBe('1M');
    expect(formatTokens(1_250_000)).toBe('1.3M');
    expect(formatTokens(0)).toBe('0');
  });
});

describe('paths', () => {
  it('basename handles both separators and roots', () => {
    expect(basename('C:\\Users\\me\\LocalClaude')).toBe('LocalClaude');
    expect(basename('C:\\Users\\me\\LocalClaude\\')).toBe('LocalClaude');
    expect(basename('/home/me/project/')).toBe('project');
    expect(basename('C:\\')).toBe('C:\\');
    expect(basename('/')).toBe('/');
    expect(basename('')).toBe('');
  });

  it('samePath is case- and separator-insensitive for Windows paths', () => {
    expect(samePath('C:\\Users\\Me\\Proj', 'c:/users/me/proj/')).toBe(true);
    expect(samePath('C:\\', 'c:')).toBe(true);
    expect(samePath('/home/Me', '/home/me')).toBe(false);
    expect(samePath('/home/me/', '/home/me')).toBe(true);
    expect(samePath(null, null)).toBe(true);
    expect(samePath('C:\\a', null)).toBe(false);
  });

  it('shortenPath elides middle segments', () => {
    const p = 'C:\\Users\\me\\projects\\clients\\acme\\website\\frontend';
    const short = shortenPath(p, 30);
    expect(short.length).toBeLessThanOrEqual(30);
    expect(short.startsWith('C:\\…\\')).toBe(true);
    expect(short.endsWith('frontend')).toBe(true);
    expect(shortenPath('/home/me/a', 40)).toBe('/home/me/a');
    const posix = shortenPath('/home/me/projects/very/deep/folder/name', 24);
    expect(posix.startsWith('/…/')).toBe(true);
    expect(posix.length).toBeLessThanOrEqual(24);
    const single = shortenPath('C:\\averyveryveryverylongfoldername', 12);
    expect(single.length).toBeLessThanOrEqual(12);
    expect(single.startsWith('…')).toBe(true);
  });

  it('splitPathSegments builds breadcrumbs', () => {
    expect(splitPathSegments('C:\\Users\\me')).toEqual([
      { label: 'C:\\', path: 'C:\\' },
      { label: 'Users', path: 'C:\\Users' },
      { label: 'me', path: 'C:\\Users\\me' },
    ]);
    expect(splitPathSegments('/home/me')).toEqual([
      { label: '/', path: '/' },
      { label: 'home', path: '/home' },
      { label: 'me', path: '/home/me' },
    ]);
    expect(splitPathSegments('\\\\server\\share\\dir')).toEqual([
      { label: '\\\\server\\share', path: '\\\\server\\share\\' },
      { label: 'dir', path: '\\\\server\\share\\dir' },
    ]);
    expect(splitPathSegments('')).toEqual([]);
  });
});

describe('groupSessionsByDate', () => {
  it('groups into Today / Yesterday / Previous 7 days / Older, newest first', () => {
    const items = [
      summary('older', new Date(2026, 7, 1).getTime()),
      summary('today-early', new Date(2026, 8, 13, 1, 0).getTime()),
      summary('yesterday', new Date(2026, 8, 12, 23, 0).getTime()),
      summary('today-late', new Date(2026, 8, 13, 14, 0).getTime()),
      summary('week', new Date(2026, 8, 8, 12, 0).getTime()),
    ];
    const groups = groupSessionsByDate(items, NOW);
    expect(groups.map((g) => g.label)).toEqual(['Today', 'Yesterday', 'Previous 7 days', 'Older']);
    expect(groups[0].items.map((i) => i.id)).toEqual(['today-late', 'today-early']);
    expect(groups[1].items.map((i) => i.id)).toEqual(['yesterday']);
    expect(groups[2].items.map((i) => i.id)).toEqual(['week']);
    expect(groups[3].items.map((i) => i.id)).toEqual(['older']);
  });

  it('omits empty groups', () => {
    expect(groupSessionsByDate([summary('a', NOW - 1000)], NOW).map((g) => g.label)).toEqual(['Today']);
    expect(groupSessionsByDate([], NOW)).toEqual([]);
  });
});

describe('misc', () => {
  it('shortModelName drops :latest only', () => {
    expect(shortModelName('qwen3.6:latest')).toBe('qwen3.6');
    expect(shortModelName('qwen3.5:122b')).toBe('qwen3.5:122b');
  });

  it('errorMessage handles unknown values', () => {
    expect(errorMessage(new Error('boom'))).toBe('boom');
    expect(errorMessage('plain')).toBe('plain');
    expect(errorMessage({ a: 1 })).toBe('{"a":1}');
  });
});
