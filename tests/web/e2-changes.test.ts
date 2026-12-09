import { describe, expect, it } from 'vitest';
import type { ChatMessage, ToolResultMessage } from '../../src/shared/protocol';
import { EMPTY_CHANGES, deriveChanges, normalizeChangePath } from '../../src/web/components/panels/changes';

let seq = 0;
function diffResult(
  path: string,
  added: number,
  removed: number,
  opts: { created?: boolean; status?: ToolResultMessage['status']; createdAt?: number } = {},
): ToolResultMessage {
  seq++;
  return {
    id: `t${seq}`,
    role: 'tool',
    createdAt: opts.createdAt ?? seq * 1000,
    toolCallId: `call_${seq}`,
    toolName: opts.created ? 'write_file' : 'edit_file',
    content: 'ok',
    status: opts.status ?? 'ok',
    durationMs: 5,
    display: { kind: 'diff', path, diff: `--- a\n+++ b\n@@ -1 +1 @@\n-x\n+y`, added, removed, created: !!opts.created },
  };
}

describe('deriveChanges', () => {
  it('returns the shared empty value when nothing changed', () => {
    const messages: ChatMessage[] = [
      { id: 'u1', role: 'user', content: 'hi', createdAt: 1 },
      {
        id: 'r1',
        role: 'tool',
        createdAt: 2,
        toolCallId: 'c',
        toolName: 'read_file',
        content: '1\tx',
        status: 'ok',
        durationMs: 1,
        display: { kind: 'read', path: 'a.ts', startLine: 1, endLine: 1, totalLines: 1 },
      },
    ];
    expect(deriveChanges(messages)).toBe(EMPTY_CHANGES);
  });

  it('groups edits by file in order of first change and aggregates +/−', () => {
    const messages: ChatMessage[] = [
      diffResult('src/app.ts', 10, 0, { created: true }),
      diffResult('README.md', 2, 1),
      diffResult('src/app.ts', 3, 4),
      diffResult('src/app.ts', 1, 1, { status: 'error' }),
      diffResult('src/other.ts', 5, 5, { status: 'denied' }),
    ];
    const r = deriveChanges(messages);
    expect(r.files.map((f) => f.path)).toEqual(['src/app.ts', 'README.md']);
    expect(r.files[0]).toMatchObject({ added: 13, removed: 4, created: true });
    expect(r.files[0].edits.map((e) => e.toolName)).toEqual(['write_file', 'edit_file']);
    expect(r.files[0].lastChangedAt).toBeGreaterThan(r.files[0].firstChangedAt);
    expect(r).toMatchObject({ added: 15, removed: 5, editCount: 3 });
  });

  it('merges path spellings (slashes, ./, case on case-insensitive hosts)', () => {
    const messages: ChatMessage[] = [
      diffResult('src\\App.ts', 1, 0),
      diffResult('./src/app.ts', 1, 0),
    ];
    expect(deriveChanges(messages, { caseInsensitive: true }).files).toHaveLength(1);
    expect(deriveChanges(messages, { caseInsensitive: false }).files).toHaveLength(2);
  });

  it('normalizes paths', () => {
    expect(normalizeChangePath('.\\src\\\\a.ts', false)).toBe('src/a.ts');
    expect(normalizeChangePath('C:\\Proj\\A.ts', true)).toBe('c:/proj/a.ts');
    expect(normalizeChangePath('dir/', false)).toBe('dir');
  });
});
