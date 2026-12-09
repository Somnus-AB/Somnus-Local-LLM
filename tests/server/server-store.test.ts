import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { ChatMessage, GlobalSettings } from '../../src/shared/protocol';
import { defaultSettings } from '../../src/server/config';
import { HttpError } from '../../src/server/security';
import { SessionStore, resolveWorkspaceDir, validateSessionSettingsPatch } from '../../src/server/sessions/store';

let tmp: string;

beforeEach(() => {
  tmp = fs.realpathSync.native(fs.mkdtempSync(path.join(os.tmpdir(), 'lc-store-')));
});

afterEach(() => {
  vi.restoreAllMocks();
  fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 });
});

function statusOf(fn: () => unknown): number | null {
  try {
    fn();
    return null;
  } catch (err) {
    return err instanceof HttpError ? err.status : -1;
  }
}

function globalSettings(patch: Partial<GlobalSettings> = {}): GlobalSettings {
  return { ...defaultSettings(), ...patch };
}

function sampleMessages(): ChatMessage[] {
  return [
    { id: 'm_u', role: 'user', content: 'Fix the bug', createdAt: 1, images: [{ name: 'a.png', mimeType: 'image/png', dataBase64: 'iVBORw0KGgo=' }] },
    {
      id: 'm_a',
      role: 'assistant',
      content: 'Looking…',
      thinking: 'hmm',
      toolCalls: [{ id: 'call_1', name: 'read_file', arguments: { path: 'src/app.ts' } }],
      model: 'qwen3.6:latest',
      complete: true,
      thinkingMs: 1200,
      durationMs: 3400,
      usage: { promptTokens: 100, completionTokens: 20, contextWindow: 32768, tokensPerSecond: 42.5 },
      error: null,
      aborted: false,
      createdAt: 2,
    },
    {
      id: 'm_t',
      role: 'tool',
      toolCallId: 'call_1',
      toolName: 'read_file',
      content: '     1\tconsole.log(1)',
      status: 'ok',
      display: { kind: 'read', path: 'src/app.ts', startLine: 1, endLine: 1, totalLines: 1 },
      durationMs: 5,
      createdAt: 3,
    },
    { id: 'm_s', role: 'summary', content: 'Earlier: stuff', replacedCount: 4, createdAt: 4 },
    { id: 'm_n', role: 'notice', content: 'Context compacted', level: 'info', createdAt: 5 },
  ];
}

describe('SessionStore', () => {
  it('creates sessions with defaults from the global settings', async () => {
    const store = new SessionStore(tmp, { debounceMs: 10 });
    store.load();
    const settings = globalSettings({
      defaultChatModel: 'gemma4:latest',
      defaultCodeModel: 'qwen3.6:latest',
      defaultEffort: 'high',
      defaultContextWindow: 65536,
      defaultPermissionMode: 'acceptEdits',
    });
    const chat = store.create({ mode: 'chat', workspace: tmp }, settings);
    expect(chat).toMatchObject({
      mode: 'chat',
      title: 'New chat',
      workspace: null,
      settings: { model: 'gemma4:latest', effort: 'high', contextWindow: 65536, temperature: null, permissionMode: 'acceptEdits' },
      messages: [],
      todos: [],
      allowRules: [],
      lastUsage: null,
    });
    const code = store.create(
      { mode: 'code', workspace: tmp, title: '  My   task ', settings: { effort: 'low', temperature: 0.7 } },
      settings,
    );
    expect(code.title).toBe('My task');
    expect(code.workspace).toBe(path.resolve(tmp));
    expect(code.settings).toEqual({
      model: 'qwen3.6:latest',
      effort: 'low',
      contextWindow: 65536,
      temperature: 0.7,
      permissionMode: 'acceptEdits',
    });
    expect(store.create({ mode: 'code' }, defaultSettings()).settings.model).toBe('');
    expect(chat.id).not.toBe(code.id);
    expect(chat.id).toMatch(/^[A-Za-z0-9_-]+$/);

    expect(statusOf(() => store.create({ mode: 'bogus' as never }, settings))).toBe(400);
    expect(statusOf(() => store.create(null as never, settings))).toBe(400);
    expect(statusOf(() => store.create({ mode: 'code', workspace: path.join(tmp, 'missing') }, settings))).toBe(400);
    expect(statusOf(() => store.create({ mode: 'chat', settings: { contextWindow: 3.5 } }, settings))).toBe(400);
    await store.close();
  });

  it('round-trips sessions through disk', async () => {
    const store = new SessionStore(tmp, { debounceMs: 10 });
    store.load();
    const s = store.create({ mode: 'code', workspace: tmp, settings: { model: 'qwen3.6:latest' } }, defaultSettings());
    s.messages.push(...sampleMessages());
    s.todos.push({ id: 't1', content: 'Read code', status: 'in_progress' });
    s.allowRules.push('edit', 'execute:npm test');
    s.lastUsage = { promptTokens: 100, completionTokens: 20, contextWindow: 32768, tokensPerSecond: null };
    store.save(s);
    await store.close();

    const files = fs.readdirSync(path.join(tmp, 'sessions'));
    expect(files).toEqual([`${s.id}.json`]);

    const again = new SessionStore(tmp);
    expect(again.load()).toEqual({ loaded: 1, corrupt: [], repaired: 0 });
    expect(again.get(s.id)).toEqual(s);
    expect(again.list()).toEqual([
      {
        id: s.id,
        mode: 'code',
        title: 'New session',
        createdAt: s.createdAt,
        updatedAt: s.updatedAt,
        workspace: s.workspace,
        model: 'qwen3.6:latest',
        messageCount: 5,
      },
    ]);
    await again.close();
  });

  it('renames corrupt files and repairs sessions that were saved mid-run', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {});
    const dir = path.join(tmp, 'sessions');
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(path.join(dir, 's_bad.json'), '{"mode": "chat", "messages": [');
    fs.writeFileSync(path.join(dir, 's_wrong.json'), JSON.stringify({ mode: 'nope', messages: [] }));
    fs.writeFileSync(path.join(dir, 's_leftover.json.123.abcd.tmp'), 'partial');
    fs.writeFileSync(path.join(dir, 'notes.txt'), 'not a session');
    fs.writeFileSync(
      path.join(dir, 's_mid.json'),
      JSON.stringify({
        id: 'something-else',
        mode: 'chat',
        title: 'Mid run',
        createdAt: 1,
        updatedAt: 2,
        workspace: null,
        settings: { model: 'm', effort: 'bogus', contextWindow: 8192 },
        messages: [
          { id: 'm_u', role: 'user', content: 'hi', createdAt: 1 },
          {
            id: 'm_a',
            role: 'assistant',
            content: 'partial answer',
            thinking: 'thinking…',
            toolCalls: [],
            model: 'm',
            complete: false,
            thinkingMs: null,
            durationMs: null,
            usage: null,
            error: null,
            aborted: false,
            createdAt: 2,
          },
          { role: 'user', content: 'no id' },
        ],
        todos: [],
        allowRules: ['edit'],
        lastUsage: null,
      }),
    );

    const store = new SessionStore(tmp, { debounceMs: 10 });
    const report = store.load();
    expect(report.loaded).toBe(1);
    expect(report.repaired).toBe(1);
    expect(report.corrupt.map((p) => path.basename(p)).sort()).toEqual(['s_bad.json.corrupt', 's_wrong.json.corrupt']);
    expect(fs.existsSync(path.join(dir, 's_leftover.json.123.abcd.tmp'))).toBe(false);
    expect(fs.existsSync(path.join(dir, 'notes.txt'))).toBe(true);

    const mid = store.get('s_mid')!;
    expect(mid.id).toBe('s_mid');
    expect(mid.settings).toEqual({ model: 'm', effort: 'medium', contextWindow: 8192, temperature: null, permissionMode: 'default' });
    expect(mid.messages).toHaveLength(2);
    expect(mid.messages[1]).toMatchObject({ role: 'assistant', content: 'partial answer', complete: true, aborted: true });
    expect(mid.updatedAt).toBe(2);
    await store.close();

    const onDisk = JSON.parse(fs.readFileSync(path.join(dir, 's_mid.json'), 'utf8'));
    expect(onDisk.id).toBe('s_mid');
    expect(onDisk.messages[1]).toMatchObject({ complete: true, aborted: true });
  });

  it('debounces saves and never resurrects a deleted session', async () => {
    const store = new SessionStore(tmp, { debounceMs: 60 });
    store.load();
    const s = store.create({ mode: 'chat' }, defaultSettings());
    const file = path.join(tmp, 'sessions', `${s.id}.json`);
    expect(fs.existsSync(file)).toBe(false);
    await store.flush(s.id);
    expect(fs.existsSync(file)).toBe(true);

    s.title = 'changed';
    store.save(s);
    expect(await store.delete(s.id)).toBe(true);
    await new Promise((r) => setTimeout(r, 150));
    await store.flushAll();
    expect(fs.existsSync(file)).toBe(false);
    expect(store.get(s.id)).toBeUndefined();
    expect(await store.delete(s.id)).toBe(false);

    store.save(s); // stale object → ignored
    await store.flushAll();
    expect(fs.existsSync(file)).toBe(false);
    await store.close();
  });

  it('coalesces rapid saves into the latest state', async () => {
    const store = new SessionStore(tmp, { debounceMs: 30 });
    store.load();
    const s = store.create({ mode: 'chat' }, defaultSettings());
    for (let i = 0; i < 20; i++) {
      s.title = `title ${i}`;
      store.save(s);
    }
    await new Promise((r) => setTimeout(r, 120));
    await store.flushAll();
    const onDisk = JSON.parse(fs.readFileSync(path.join(tmp, 'sessions', `${s.id}.json`), 'utf8'));
    expect(onDisk.title).toBe('title 19');
    await store.close();
  });

  it('lists sessions by updatedAt, newest first', async () => {
    const store = new SessionStore(tmp, { debounceMs: 10 });
    store.load();
    const a = store.create({ mode: 'chat', title: 'A' }, defaultSettings());
    const b = store.create({ mode: 'code', title: 'B' }, defaultSettings());
    const c = store.create({ mode: 'chat', title: 'C' }, defaultSettings());
    a.updatedAt = 3000;
    b.updatedAt = 1000;
    c.updatedAt = 2000;
    expect(store.list().map((s) => s.title)).toEqual(['A', 'C', 'B']);
    await store.close();
  });

  it('validates updates before applying anything and merges settings in place', async () => {
    const store = new SessionStore(tmp, { debounceMs: 10 });
    store.load();
    const s = store.create({ mode: 'code' }, defaultSettings());
    const settingsRef = s.settings;

    expect(statusOf(() => store.update(s.id, { title: '   ' }))).toBe(400);
    expect(statusOf(() => store.update(s.id, { title: 'ok', settings: { effort: 'max' as never } }))).toBe(400);
    expect(s.title).toBe('New session');
    expect(statusOf(() => store.update(s.id, { workspace: path.join(tmp, 'missing') }))).toBe(400);
    const file = path.join(tmp, 'file.txt');
    fs.writeFileSync(file, 'x');
    expect(statusOf(() => store.update(s.id, { workspace: file }))).toBe(400);
    expect(statusOf(() => store.update('missing', {}))).toBe(404);

    store.update(s.id, {
      title: '  Hello   world ',
      workspace: tmp,
      settings: { permissionMode: 'plan', temperature: 0.2, model: 'gpt-oss:latest' },
    });
    expect(s.title).toBe('Hello world');
    expect(s.workspace).toBe(path.resolve(tmp));
    expect(s.settings).toBe(settingsRef);
    expect(s.settings).toMatchObject({ permissionMode: 'plan', temperature: 0.2, model: 'gpt-oss:latest', effort: 'medium' });

    store.update(s.id, { workspace: null, settings: { temperature: null } });
    expect(s.workspace).toBeNull();
    expect(s.settings.temperature).toBeNull();

    const cleared = store.clear(s.id);
    expect(cleared.messages).toEqual([]);
    await store.close();
  });
});

describe('validation helpers', () => {
  it('validates session settings patches', () => {
    expect(validateSessionSettingsPatch(undefined)).toEqual({});
    expect(validateSessionSettingsPatch({ model: ' x ', contextWindow: 4096, temperature: null })).toEqual({
      model: 'x',
      contextWindow: 4096,
      temperature: null,
    });
    for (const bad of [{ effort: 'turbo' }, { contextWindow: 10 }, { temperature: 3 }, { permissionMode: 'god' }, { model: 5 }, 'x']) {
      expect(() => validateSessionSettingsPatch(bad), JSON.stringify(bad)).toThrow(HttpError);
    }
  });

  it('resolves workspace directories', () => {
    expect(resolveWorkspaceDir(tmp)).toBe(path.resolve(tmp));
    expect(() => resolveWorkspaceDir('')).toThrow(HttpError);
    expect(() => resolveWorkspaceDir(path.join(tmp, 'nope'))).toThrow(/Folder not found/);
  });
});
