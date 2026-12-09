import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { configureKnowledge, KnowledgeStore, knowledgeBlock, MAX_CARD_BODY_BYTES, normalizeTags, rankCards, stem, tokens } from '../../src/server/knowledge/index';
import { rememberTool, searchKnowledgeTool } from '../../src/server/tools/knowledge';
import type { ToolContext } from '../../src/server/tools/types';

let tmp: string;
let dataDir: string;
let store: KnowledgeStore;
const ws = 'C:\\proj\\game';

beforeAll(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-knowledge-'));
  dataDir = path.join(tmp, 'data');
  fs.mkdirSync(dataDir, { recursive: true });
  store = new KnowledgeStore(dataDir);
});

afterAll(() => {
  fs.rmSync(tmp, { recursive: true, force: true });
});

describe('knowledge: tokens and ranking', () => {
  it('tokenizes, drops stop words, stems lightly', () => {
    expect(tokens('How do I run the Unity tests on Windows?')).toEqual(['unity', 'tests', 'windows']);
    expect(stem('tests')).toBe('test');
    expect(stem('running')).toBe('runn');
    expect(stem('libraries')).toBe('library');
    expect(normalizeTags(['Unity ', 'tests', 'unity', 'C#'])).toEqual(['unity', 'tests', 'c#']);
    expect(normalizeTags('a, b,,c')).toEqual(['a', 'b', 'c']);
  });

  it('ranks title and tag hits above body hits and prefers the current project', () => {
    const a = store.add({ title: 'Unity test command', body: 'Unity.exe -batchmode -runTests -testPlatform EditMode', tags: ['unity', 'tests'], scope: 'global', verified: '2026-10-30' });
    const b = store.add({ title: 'Blender background render', body: 'blender -b scene.blend -f 1 renders one frame; mention unity nowhere else', tags: ['blender'], scope: 'global' });
    const c = store.add({ title: 'This project uses pytest', body: 'run .venv\\Scripts\\python.exe -m pytest -q', tags: ['pytest'], scope: ws });
    const d = store.add({ title: 'Other project pytest flags', body: 'pytest -x there', tags: ['pytest'], scope: 'C:\\other' });
    const r = rankCards(store.live(), 'unity tests', { workspace: ws });
    expect(r[0].card.id).toBe(a.id);
    expect(r.map((x) => x.card.id)).toContain(b.id);
    const p = rankCards(store.live(), 'how to run pytest', { workspace: ws });
    expect(p[0].card.id).toBe(c.id);
    expect(p[1].card.id).toBe(d.id);
    expect(rankCards(store.live(), 'the and of', {})).toEqual([]);
  });
});

describe('knowledge: store', () => {
  it('writes cards with frontmatter, updates a same-title card instead of duplicating, clamps the body', () => {
    const one = store.add({ title: 'Docker is on PATH', body: 'docker.exe works', tags: ['docker'], scope: 'global', source: 'agent:s1' });
    expect(fs.readFileSync(one.file, 'utf8')).toMatch(/^---\ntitle: Docker is on PATH\ntags: \[docker\]\nscope: global\nsource: agent:s1/);
    const two = store.add({ title: 'docker is on path', body: 'docker.exe works (updated)', tags: ['docker'], scope: 'global' });
    expect(two.id).toBe(one.id);
    expect(store.get(one.id)?.body).toBe('docker.exe works (updated)');
    const big = store.add({ title: 'big', body: 'z'.repeat(MAX_CARD_BODY_BYTES * 3) });
    expect(Buffer.byteLength(big.body, 'utf8')).toBeLessThanOrEqual(MAX_CARD_BODY_BYTES);
    expect(() => store.add({ title: '', body: 'x' })).toThrow();
  });

  it('keeps inbox cards separate until accepted; remove deletes; touch bumps uses', () => {
    const before = store.live().length;
    const p = store.add({ title: 'Proposed lesson', body: 'maybe true', tags: ['x'] }, 'inbox');
    expect(p.status).toBe('inbox');
    expect(store.inbox().map((c) => c.id)).toContain(p.id);
    expect(store.live().length).toBe(before);
    expect(store.search('proposed lesson')).toEqual([]);
    const live = store.accept(p.id, { title: 'Accepted lesson' })!;
    expect(live.status).toBe('live');
    expect(store.inbox().map((c) => c.id)).not.toContain(p.id);
    expect(store.search('accepted lesson')[0].card.id).toBe(live.id);
    store.touch([live.id]);
    expect(store.get(live.id)?.uses).toBe(1);
    expect(store.remove(live.id)).toBe(true);
    expect(store.get(live.id)).toBeNull();
    expect(store.accept('nope')).toBeNull();
    expect(store.get('../../etc')).toBeNull();
  });

  it('imports old lesson bullets once', () => {
    const f = path.join(tmp, 'GLOBAL.md');
    fs.writeFileSync(f, '# Lessons learned (general)\n\n- Never kill node by image name; use the PID\n- short\n- Use start_process for servers, never run_command\n');
    expect(store.importLearnings([{ file: f, scope: 'global' }])).toBe(2);
    expect(store.importLearnings([{ file: f, scope: 'global' }])).toBe(0);
    expect(store.search('kill node pid')[0].card.source).toBe('import');
  });

  it('renders a capped prompt block', () => {
    const hits = store.search('unity tests', { workspace: ws, limit: 5 });
    const block = knowledgeBlock(hits)!;
    expect(block.startsWith('# What you know')).toBe(true);
    expect(block).toContain('## Unity test command (verified 2026-10-30)');
    expect(knowledgeBlock([])).toBeNull();
  });
});

describe('knowledge tools', () => {
  const ctx = { sessionId: 'sess1', workspace: ws, signal: new AbortController().signal, onOutput() {}, async askUser() { return ''; }, setTodos() {}, maxOutputChars: 100000 } as unknown as ToolContext;

  it('remember saves a project-scoped card and search_knowledge finds it', async () => {
    configureKnowledge(dataDir);
    const r = await rememberTool.execute({ title: 'Unreal build command', body: 'Build.bat MyGameEditor Win64 Development -Project=...', tags: ['unreal'], verified: true }, ctx);
    expect(r.isError).toBeFalsy();
    expect(r.content).toContain('this project');
    const s = await searchKnowledgeTool.execute({ query: 'unreal build' }, ctx);
    expect(s.content).toContain('## Unreal build command');
    expect(s.content).toContain('(this project)');
    expect(s.content).toMatch(/verified \d{4}-\d{2}-\d{2}/);
    const none = await searchKnowledgeTool.execute({ query: 'zzzz qqqq' }, ctx);
    expect(none.content).toContain('Nothing known yet');
    const bad = await rememberTool.execute({ title: '', body: '' }, ctx);
    expect(bad.isError).toBe(true);
    configureKnowledge(null);
    const off = await searchKnowledgeTool.execute({ query: 'x' }, ctx);
    expect(off.content).toContain('not available');
  });
});
