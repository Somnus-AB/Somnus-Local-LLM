import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { McpManager } from '../../src/server/mcp/manager';
import { getToolsForSession, registerSessionToolProvider } from '../../src/server/tools/index';
import { checkPermission } from '../../src/server/tools/permissions';
import type { ToolContext } from '../../src/server/tools/types';
import { defaultSettings } from '../../src/server/config';
import type { GlobalSettings, Session } from '../../src/shared/protocol';

const FAKE = fileURLToPath(new URL('./mcp-fake-server.mjs', import.meta.url));
const settings: GlobalSettings = { ...defaultSettings(), enableMcpTools: true };

let ws: string;
let manager: McpManager;

function writeConfig(dir: string, servers: Record<string, unknown>): void {
  fs.writeFileSync(path.join(dir, '.mcp.json'), JSON.stringify({ mcpServers: servers }, null, 2));
}
function fakeServer(env: Record<string, string> = {}): Record<string, unknown> {
  return { command: process.execPath, args: [FAKE], env };
}
function session(workspace: string | null, permissionMode: Session['settings']['permissionMode'] = 'default'): Session {
  return {
    id: 's1',
    mode: 'code',
    title: 't',
    createdAt: 0,
    updatedAt: 0,
    workspace,
    settings: { model: 'm', effort: 'medium', contextWindow: 8192, temperature: null, permissionMode },
    messages: [],
    todos: [],
    allowRules: [],
    lastUsage: null,
  } as Session;
}
function ctx(workspace: string): ToolContext {
  return {
    sessionId: 's1',
    workspace,
    signal: new AbortController().signal,
    settings,
    onOutput: () => undefined,
    askUser: async () => '',
    setTodos: () => undefined,
    maxOutputChars: 20_000,
  };
}

beforeEach(() => {
  ws = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-mcp-mgr-'));
  manager = new McpManager({ initTimeoutMs: 10_000, callTimeoutMs: 10_000, restartBackoffMs: 60_000 });
});
afterEach(async () => {
  await manager.shutdown();
  fs.rmSync(ws, { recursive: true, force: true });
});

describe('McpManager', () => {
  it('starts the servers of .mcp.json and offers their tools as <server>__<tool>', async () => {
    writeConfig(ws, { 'fake-desk': fakeServer({ FAKE_MCP_ENV: 'cfg' }) });
    const state = await manager.ensure(ws);
    expect(state.configFound).toBe(true);
    expect(state.configErrors).toEqual([]);
    expect(state.servers).toHaveLength(1);
    expect(state.servers[0]).toMatchObject({ id: 'fake-desk', status: 'ready', serverName: 'fake-desk', serverVersion: '1.2.3', protocolVersion: '2025-06-18' });
    expect(state.servers[0].pid).toBeGreaterThan(0);
    expect(state.toolCount).toBe(6);

    const tools = manager.provider(session(ws), settings);
    expect(tools.map((t) => t.name)).toEqual([
      'fake_desk__echo',
      'fake_desk__buy',
      'fake_desk__boom',
      'fake_desk__slow',
      'fake_desk__picture',
      'fake_desk__add_tool',
    ]);
    const echo = tools.find((t) => t.name === 'fake_desk__echo')!;
    expect(echo.permission).toBe('read');
    expect(echo.allowedInPlanMode).toBe(true);
    expect(echo.source).toMatchObject({ kind: 'mcp', server: 'fake-desk', tool: 'echo', serverName: 'fake-desk' });
    expect(echo.description).toContain('Echoes the text back.');
    expect(echo.parameters).toEqual({ type: 'object', properties: { text: { type: 'string', description: 'text to echo' } }, required: ['text'] });
    expect(echo.describe({ text: 'hello' })).toBe('fake-desk › echo (text="hello")');

    const buy = tools.find((t) => t.name === 'fake_desk__buy')!;
    expect(buy.permission).toBe('execute');
    expect(buy.allowedInPlanMode).toBe(false);
    expect(buy.permissionTarget!({ side: 'Up', amount_usd: 10 }, { sessionId: 's1', workspace: ws })).toMatchObject({ cls: 'execute', rule: 'mcp:fake-desk:buy' });

    // executing: text results, structured content, env passthrough, tool errors, images
    const r1 = await buy.execute({ side: 'Up', amount_usd: 10 }, ctx(ws));
    expect(r1.isError).toBeFalsy();
    expect(JSON.parse(r1.content)).toMatchObject({ ok: true, side: 'Up', env: 'cfg' });
    expect(r1.display).toMatchObject({ kind: 'text' });
    const r2 = await tools.find((t) => t.name === 'fake_desk__boom')!.execute({}, ctx(ws));
    expect(r2.isError).toBe(true);
    expect(r2.content).toMatch(/^Error: .*rejected/);
    const r3 = await tools.find((t) => t.name === 'fake_desk__picture')!.execute({}, ctx(ws));
    expect(r3.images).toHaveLength(1);
    expect(r3.images![0]).toMatchObject({ mimeType: 'image/png', source: 'file' });
    expect(r3.content).toContain('a picture');
    expect(manager.status(ws).servers[0]).toMatchObject({ calls: 3, failures: 1 });
  });

  it('keeps tool object identity between calls and honours the settings toggle', async () => {
    writeConfig(ws, { 'fake-desk': fakeServer() });
    await manager.ensure(ws);
    const a = manager.provider(session(ws), settings);
    await manager.ensure(ws);
    const b = manager.provider(session(ws), settings);
    expect(b).toHaveLength(a.length);
    b.forEach((t, i) => expect(t).toBe(a[i]));
    expect(manager.provider(session(ws), { ...settings, enableMcpTools: false })).toEqual([]);
    expect(manager.provider(session(null), settings)).toEqual([]);
  });

  it('returns nothing for an unseen workspace and starts it in the background', async () => {
    writeConfig(ws, { 'fake-desk': fakeServer() });
    expect(manager.provider(session(ws), settings)).toEqual([]);
    const state = await manager.ensure(ws); // joins the start kicked off by the provider
    expect(state.toolCount).toBe(6);
    expect(manager.provider(session(ws), settings)).toHaveLength(6);
  });

  it('follows .mcp.json changes: changed entries restart, removed entries stop', async () => {
    writeConfig(ws, { 'fake-desk': fakeServer({ FAKE_MCP_ENV: 'one' }) });
    const first = await manager.ensure(ws);
    const pid1 = first.servers[0].pid;
    // same content → no restart
    await new Promise((r) => setTimeout(r, 20));
    writeConfig(ws, { 'fake-desk': fakeServer({ FAKE_MCP_ENV: 'one' }) });
    expect((await manager.ensure(ws)).servers[0].pid).toBe(pid1);
    // changed env → restart with the new environment
    writeConfig(ws, { 'fake-desk': fakeServer({ FAKE_MCP_ENV: 'two' }) });
    const second = await manager.ensure(ws);
    expect(second.servers[0].status).toBe('ready');
    expect(second.servers[0].pid).not.toBe(pid1);
    const buy = manager.provider(session(ws), settings).find((t) => t.name === 'fake_desk__buy')!;
    expect(JSON.parse((await buy.execute({ side: 'Down', amount_usd: 5 }, ctx(ws))).content)).toMatchObject({ env: 'two' });
    // file removed → everything stops
    fs.rmSync(path.join(ws, '.mcp.json'));
    const gone = await manager.ensure(ws);
    expect(gone.configFound).toBe(false);
    expect(gone.servers).toEqual([]);
    expect(manager.provider(session(ws), settings)).toEqual([]);
  });

  it('marks a server that cannot start as failed and retries only when forced within the backoff', async () => {
    writeConfig(ws, { broken: fakeServer({ FAKE_MCP_FAIL: '1' }), 'fake-desk': fakeServer() });
    const state = await manager.ensure(ws);
    const broken = state.servers.find((s) => s.id === 'broken')!;
    expect(broken.status).toBe('failed');
    expect(broken.error).toMatch(/exited with code 3/);
    expect(broken.log).toContain('refusing to start');
    expect(state.servers.find((s) => s.id === 'fake-desk')!.status).toBe('ready');
    expect(state.toolCount).toBe(6);
    const again = await manager.ensure(ws);
    expect(again.servers.find((s) => s.id === 'broken')!.status).toBe('failed');
    const forced = await manager.ensure(ws, { force: true });
    expect(forced.servers.find((s) => s.id === 'broken')!.status).toBe('failed');
    expect(forced.servers.find((s) => s.id === 'fake-desk')!.status).toBe('ready');
  });

  it('restart() replaces the process and a tool of a stopped server answers with an error', async () => {
    writeConfig(ws, { 'fake-desk': fakeServer() });
    const before = await manager.ensure(ws);
    const echo = manager.provider(session(ws), settings).find((t) => t.name === 'fake_desk__echo')!;
    const after = await manager.restart(ws, 'fake-desk');
    expect(after.servers[0].status).toBe('ready');
    expect(after.servers[0].pid).not.toBe(before.servers[0].pid);
    // the old tool object still works because it resolves the live client
    const r = await echo.execute({ text: 'again' }, ctx(ws));
    expect(r.content).toBe('echo: again');
    await manager.stopWorkspace(ws);
    const r2 = await echo.execute({ text: 'x' }, ctx(ws));
    expect(r2.isError).toBe(true);
    expect(r2.content).toMatch(/not running/);
  });

  it('inspect() describes a workspace from its config without starting servers', () => {
    writeConfig(ws, { 'fake-desk': fakeServer() });
    const state = manager.inspect(ws);
    expect(state.configFound).toBe(true);
    expect(state.servers[0]).toMatchObject({ id: 'fake-desk', status: 'stopped', pid: null });
    expect(state.toolCount).toBe(0);
  });

  it('reports config problems and offers nothing for a workspace without .mcp.json', async () => {
    fs.writeFileSync(path.join(ws, '.mcp.json'), '{ "mcpServers": { "remote": { "url": "https://x" } } }');
    const state = await manager.ensure(ws);
    expect(state.configErrors[0]).toMatch(/not supported/);
    expect(state.servers).toEqual([]);
    const other = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-mcp-empty-'));
    try {
      const empty = await manager.ensure(other);
      expect(empty).toMatchObject({ configFound: false, configErrors: [], servers: [], toolCount: 0 });
    } finally {
      fs.rmSync(other, { recursive: true, force: true });
    }
  });

  it('plugs into getToolsForSession with plan-mode and permission gating', async () => {
    writeConfig(ws, { 'fake-desk': fakeServer() });
    await manager.ensure(ws);
    const unregister = registerSessionToolProvider(manager.provider);
    try {
      const all = getToolsForSession(session(ws), settings).map((t) => t.name);
      expect(all).toContain('read_file');
      expect(all).toContain('fake_desk__buy');
      const plan = getToolsForSession(session(ws, 'plan'), settings).map((t) => t.name);
      expect(plan).toContain('fake_desk__echo');
      expect(plan).not.toContain('fake_desk__buy');
      expect(getToolsForSession(session(ws), { ...settings, enableMcpTools: false }).some((t) => t.name.startsWith('fake_desk__'))).toBe(false);

      const buy = getToolsForSession(session(ws), settings).find((t) => t.name === 'fake_desk__buy')!;
      const verdict = checkPermission({ tool: buy, args: { side: 'Up', amount_usd: 10 }, mode: 'default', workspace: ws, allowRules: [] });
      expect(verdict).toMatchObject({ action: 'ask', alwaysAllowRule: 'mcp:fake-desk:buy' });
      expect(checkPermission({ tool: buy, args: {}, mode: 'default', workspace: ws, allowRules: ['mcp:fake-desk:buy'] })).toEqual({ action: 'allow' });
      expect(checkPermission({ tool: buy, args: {}, mode: 'default', workspace: ws, allowRules: ['execute:*'] })).toMatchObject({ action: 'ask' });
      const echo = getToolsForSession(session(ws), settings).find((t) => t.name === 'fake_desk__echo')!;
      expect(checkPermission({ tool: echo, args: { text: 'x' }, mode: 'default', workspace: ws, allowRules: [] })).toEqual({ action: 'allow' });
    } finally {
      unregister();
    }
    expect(getToolsForSession(session(ws), settings).some((t) => t.name.startsWith('fake_desk__'))).toBe(false);
  });

  it('shutdown() stops every server and the provider goes quiet', async () => {
    writeConfig(ws, { 'fake-desk': fakeServer() });
    const state = await manager.ensure(ws);
    expect(state.servers[0].status).toBe('ready');
    await manager.shutdown();
    expect(manager.provider(session(ws), settings)).toEqual([]);
    expect(manager.inspect(ws).servers[0].status).toBe('stopped');
  });
});
