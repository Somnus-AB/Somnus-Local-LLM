import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterEach, describe, expect, it } from 'vitest';
import { McpClient, McpError, resolveCommand } from '../../src/server/mcp/client';
import type { McpServerSpec } from '../../src/shared/mcp';

const FAKE = fileURLToPath(new URL('./mcp-fake-server.mjs', import.meta.url));
const cwd = path.dirname(FAKE);

function spec(env: Record<string, string> = {}): McpServerSpec {
  return { id: 'fake-desk', command: process.execPath, args: [FAKE], env, cwd: null };
}

const clients: McpClient[] = [];
function client(env: Record<string, string> = {}, opts: Partial<ConstructorParameters<typeof McpClient>[1]> = {}): McpClient {
  const c = new McpClient(spec(env), { cwd, initTimeoutMs: 10_000, requestTimeoutMs: 10_000, ...opts });
  clients.push(c);
  return c;
}

afterEach(async () => {
  await Promise.all(clients.splice(0).map((c) => c.stop()));
});

describe('McpClient', () => {
  it('negotiates the protocol, reads server info and lists tools across pages', async () => {
    const c = client();
    await c.start();
    expect(c.protocolVersion).toBe('2025-06-18');
    expect(c.serverInfo).toEqual({ name: 'fake-desk', version: '1.2.3' });
    expect(c.instructions).toContain('Call echo first');
    expect(c.tools.map((t) => t.name)).toEqual(['echo', 'buy', 'boom', 'slow', 'picture', 'add_tool']);
    const echo = c.tools.find((t) => t.name === 'echo')!;
    expect(echo.readOnly).toBe(true);
    expect(echo.destructive).toBe(false);
    expect(echo.inputSchema).toMatchObject({ type: 'object', required: ['text'] });
    const buy = c.tools.find((t) => t.name === 'buy')!;
    expect(buy.readOnly).toBe(false);
    expect(buy.destructive).toBe(true);
    expect(c.pid).toBeGreaterThan(0);
  });

  it('calls tools and reports tool errors without throwing', async () => {
    const c = client({ FAKE_MCP_ENV: 'from-spec' });
    await c.start();
    const echo = await c.callTool('echo', { text: 'hi' });
    expect(echo.isError).toBe(false);
    expect(echo.content).toEqual([{ type: 'text', text: 'echo: hi' }]);

    const buy = await c.callTool('buy', { side: 'Up', amount_usd: 10 });
    expect(buy.structuredContent).toEqual({ ok: true });
    expect(JSON.parse((buy.content[0] as { text: string }).text)).toMatchObject({ side: 'Up', amount: 10, env: 'from-spec' });

    const boom = await c.callTool('boom', {});
    expect(boom.isError).toBe(true);
    expect((boom.content[0] as { text: string }).text).toContain('rejected');

    await expect(c.callTool('nope', {})).rejects.toBeInstanceOf(McpError);
  });

  it('times out slow calls and honours an abort signal', async () => {
    const c = client();
    await c.start();
    await expect(c.callTool('slow', { ms: 3000 }, { timeoutMs: 200 })).rejects.toThrow(/did not answer tools\/call within/);
    const ac = new AbortController();
    const p = c.callTool('slow', { ms: 3000 }, { signal: ac.signal });
    ac.abort();
    await expect(p).rejects.toThrow(/cancelled/);
    // the connection is still usable afterwards
    const echo = await c.callTool('echo', { text: 'still here' });
    expect((echo.content[0] as { text: string }).text).toBe('echo: still here');
  });

  it('refreshes tools on notifications/tools/list_changed', async () => {
    let changed: string[] | null = null;
    const c = client({}, { onToolsChanged: (tools) => (changed = tools.map((t) => t.name)) });
    await c.start();
    await c.callTool('add_tool', {});
    for (let i = 0; i < 50 && !changed; i++) await new Promise((r) => setTimeout(r, 20));
    expect(changed).toContain('later');
    expect(c.tools.some((t) => t.name === 'later')).toBe(true);
  });

  it('rejects a server that speaks an unknown protocol version and stops it', async () => {
    const c = client({ FAKE_MCP_PROTOCOL: '1999-01-01' });
    await expect(c.start()).rejects.toThrow(/protocol "1999-01-01"/);
    expect(c.exited).toBe(true);
  });

  it('reports a server that exits before initializing, with its stderr', async () => {
    const exits: { code: number | null; error: string | null }[] = [];
    const c = client({ FAKE_MCP_FAIL: '1' }, { onExit: (info) => exits.push(info) });
    await expect(c.start()).rejects.toThrow(/exited with code 3/);
    expect(c.describeExit()).toContain('refusing to start');
    expect(exits[0]?.code).toBe(3);
  });

  it('has no tools when the server declares no tools capability', async () => {
    const c = client({ FAKE_MCP_NO_TOOLS: '1' });
    await c.start();
    expect(c.tools).toEqual([]);
  });

  it('stop() ends the process and fails pending calls', async () => {
    const c = client();
    await c.start();
    const pending = c.callTool('slow', { ms: 5000 });
    await c.stop();
    expect(c.exited).toBe(true);
    await expect(pending).rejects.toBeInstanceOf(McpError);
    await expect(c.callTool('echo', { text: 'x' })).rejects.toThrow();
  });
});

describe('resolveCommand', () => {
  it('leaves commands alone outside Windows and for explicit paths', () => {
    expect(resolveCommand('npx', 'linux')).toEqual({ file: 'npx', shell: false });
    expect(resolveCommand('C:\\tools\\srv.exe', 'win32')).toEqual({ file: 'C:\\tools\\srv.exe', shell: false });
    expect(resolveCommand('./srv', 'win32')).toEqual({ file: './srv', shell: false });
  });

  it('runs .cmd shims through the shell', () => {
    expect(resolveCommand('npx.cmd', 'win32')).toEqual({ file: 'npx.cmd', shell: true });
  });
});
