import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type { ChatMessage, Session } from '../../src/shared/protocol';
import { distillSession, shouldDistill, toolResultCount, transcriptOf, validateProposals } from '../../src/server/knowledge/distill';
import { KnowledgeStore } from '../../src/server/knowledge/index';
import type { OllamaClient } from '../../src/server/ollama/types';

let tmp: string;
let dataDir: string;

beforeAll(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-distill-'));
  dataDir = path.join(tmp, 'data');
  fs.mkdirSync(dataDir, { recursive: true });
});
afterAll(() => fs.rmSync(tmp, { recursive: true, force: true }));

const user = (content: string): ChatMessage => ({ id: `u${Math.random()}`, role: 'user', content, createdAt: 1 } as unknown as ChatMessage);
const assistant = (content: string, calls: { name: string; args: Record<string, unknown> }[] = []): ChatMessage =>
  ({ id: `a${Math.random()}`, role: 'assistant', content, thinking: '', toolCalls: calls.map((c, i) => ({ id: `c${i}`, name: c.name, arguments: c.args })), model: 'm', complete: true, thinkingMs: null, durationMs: 1, usage: null, error: null, aborted: false, createdAt: 1 } as unknown as ChatMessage);
const tool = (name: string, content: string, status: 'ok' | 'error' = 'ok'): ChatMessage => ({ id: `t${Math.random()}`, role: 'tool', toolCallId: 'c0', toolName: name, content, status, display: null, durationMs: 1, createdAt: 1 } as unknown as ChatMessage);

function session(messages: ChatMessage[], extra: Partial<Session> = {}): Session {
  return { id: 's_distill1', mode: 'code', title: 't', createdAt: 1, updatedAt: 1, workspace: 'C:\\proj\\x', settings: { model: 'm', effort: 'medium', permissionMode: 'default', contextWindow: 8192, temperature: null } as unknown as Session['settings'], messages, todos: [], allowRules: [], lastUsage: null, ...extra };
}

describe('distillation', () => {
  it('builds a compact transcript with calls, results (errors kept longer) and answers', () => {
    const t = transcriptOf([user('run the tests'), assistant('', [{ name: 'run_command', args: { command: 'npx vitest run' } }]), tool('run_command', 'x'.repeat(1000), 'error'), assistant('All green now.')]);
    expect(t).toContain('USER: run the tests');
    expect(t).toContain('CALL run_command {"command":"npx vitest run"}');
    expect(t).toMatch(/RESULT\(error\) run_command: x{500}…/);
    expect(t).toContain('ASSISTANT: All green now.');
    expect(transcriptOf([user('a'.repeat(50000))], 3000).length).toBeLessThan(3200);
  });

  it('validates proposals leniently and caps them', () => {
    expect(validateProposals('nope')).toBeNull();
    expect(validateProposals({ cards: [] })).toEqual([]);
    const v = validateProposals({ cards: [{ title: 'T', body: 'B', tags: ['a'], scope: 'global', confidence: 0.9 }, { title: '', body: 'x' }, { title: 'U', body: 'C', scope: 'weird' }] })!;
    expect(v).toHaveLength(2);
    expect(v[0].scope).toBe('global');
    expect(v[1].scope).toBe('project');
    expect(v[1].confidence).toBe(0.6);
    expect(validateProposals(Array.from({ length: 9 }, (_, i) => ({ title: `t${i}`, body: 'b' })))!.length).toBe(5);
  });

  it('shouldDistill needs a code session, enough tool results, no origin, and new messages', () => {
    const few = session([user('x'), tool('a', '1'), tool('a', '2')]);
    expect(toolResultCount(few.messages)).toBe(2);
    expect(shouldDistill(dataDir, few)).toBe(false);
    const enough = session([user('x'), tool('a', '1'), tool('a', '2'), tool('a', '3'), tool('a', '4')]);
    expect(shouldDistill(dataDir, enough)).toBe(true);
    expect(shouldDistill(dataDir, { ...enough, mode: 'chat' })).toBe(false);
    expect(shouldDistill(dataDir, { ...enough, origin: { kind: 'collector', collectorId: 'c', datasetId: 'd' } as Session['origin'] })).toBe(false);
  });

  it('writes proposals to the inbox with the session as source, then does not repeat at the same length', async () => {
    const store = new KnowledgeStore(dataDir);
    const s = session([user('install blender deps'), tool('run_command', 'ok'), tool('run_command', 'ok'), tool('run_command', 'ok'), tool('run_command', 'ok'), assistant('done')]);
    let seenPrompt = '';
    const cards = await distillSession(s, {
      ollama: {} as OllamaClient,
      model: 'm',
      store,
      ask: async (_system, prompt) => {
        seenPrompt = prompt;
        return [{ title: 'Blender path', body: 'C:\\Program Files\\Blender Foundation\\Blender 5.1\\blender.exe', tags: ['blender'], scope: 'global', confidence: 0.8 }, { title: 'Project test cmd', body: 'npx vitest run', tags: [], scope: 'project', confidence: 0.7 }];
      },
    });
    expect(seenPrompt).toContain('Workspace: C:\\proj\\x');
    expect(seenPrompt).toContain('USER: install blender deps');
    expect(cards.map((c) => [c.status, c.scope, c.source])).toEqual([['inbox', 'global', 'distill:s_distill1'], ['inbox', 'C:\\proj\\x', 'distill:s_distill1']]);
    expect(store.live()).toHaveLength(0);
    expect(store.inbox()).toHaveLength(2);
    expect(shouldDistill(dataDir, s)).toBe(false);
    expect(shouldDistill(dataDir, { ...s, messages: [...s.messages, user('more')] })).toBe(true);
    // accepting makes it searchable
    store.accept(cards[0].id);
    expect(store.search('blender')[0].card.title).toBe('Blender path');
  });
});
