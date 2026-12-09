import { describe, expect, it } from 'vitest';
import type { Session, UserMessage } from '../../src/shared/protocol';
import { messageChars } from '../../src/server/agent/context';
import { buildOllamaMessages, withFiles } from '../../src/server/agent/messages';
import { MAX_FILE_CHARS, MAX_FILES, normalizeFiles } from '../../src/server/runs';
import { isTextFile, looksBinaryText } from '../../src/web/components/conversation/composerLogic';

function chatSession(message: UserMessage, mode: 'chat' | 'code' = 'chat'): Session {
  return {
    id: 's_test',
    mode,
    title: 'Test',
    workspace: mode === 'code' ? process.cwd() : null,
    createdAt: 0,
    updatedAt: 0,
    messages: [message],
    settings: { model: 'm', permissionMode: 'default', effort: 'medium', contextWindow: 8192 },
  } as unknown as Session;
}

describe('normalizeFiles', () => {
  it('keeps name, text and size, and cuts very long files with a flag', () => {
    const [small, big] = normalizeFiles([
      { name: 'notes.md', text: 'hello', size: 5 },
      { name: 'huge.log', text: 'x'.repeat(MAX_FILE_CHARS + 10), size: 999_999 },
    ]);
    expect(small).toEqual({ name: 'notes.md', text: 'hello', size: 5 });
    expect(big.text.length).toBe(MAX_FILE_CHARS);
    expect(big.truncated).toBe(true);
  });

  it('rejects too many files and malformed entries', () => {
    expect(() => normalizeFiles(Array.from({ length: MAX_FILES + 1 }, () => ({ name: 'a', text: 'a' })))).toThrow(/Too many files/);
    expect(() => normalizeFiles([{ name: 'a' }])).toThrow(/File 1 is invalid/);
    expect(normalizeFiles(undefined)).toEqual([]);
  });
});

describe('attached files reach the model', () => {
  const message: UserMessage = {
    id: 'm1',
    createdAt: 0,
    role: 'user',
    content: 'Summarise this',
    files: [{ name: 'report.txt', text: 'Sales rose 12% in March.', size: 24 }],
  };

  it('adds each file after the text, tagged with its name, in Chat mode', () => {
    const out = buildOllamaMessages({ session: chatSession(message), model: null, protocol: 'native', systemPrompt: 'sys' });
    const user = out.find((m) => m.role === 'user')!;
    expect(user.content).toBe('Summarise this\n\n<attached_file name="report.txt">\nSales rose 12% in March.\n</attached_file>');
  });

  it('says when only the beginning of a file was included', () => {
    expect(withFiles('', [{ name: 'big.csv', text: 'a,b', size: 9_999_999, truncated: true }])).toContain('Only the beginning of big.csv is included');
  });

  it('counts the files in the size estimate used for compaction', () => {
    expect(messageChars(message)).toBeGreaterThan(message.content.length + 24);
  });
});

describe('composer file rules', () => {
  it('accepts text and code files and spots binary content', () => {
    expect(isTextFile({ name: 'notes.MD', type: '' })).toBe(true);
    expect(isTextFile({ name: 'script.py', type: '' })).toBe(true);
    expect(isTextFile({ name: 'data', type: 'text/plain' })).toBe(true);
    expect(isTextFile({ name: 'report.pdf', type: 'application/pdf' })).toBe(false);
    expect(looksBinaryText('PDF\u0000\u0001')).toBe(true);
    expect(looksBinaryText('plain text')).toBe(false);
  });
});
