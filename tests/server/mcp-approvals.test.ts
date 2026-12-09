import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { MCP_APPROVAL_NEEDED, fileMcpApprovals, mcpFingerprint } from '../../src/server/mcp/approvals';
import { McpManager } from '../../src/server/mcp/manager';

const FAKE = fileURLToPath(new URL('./mcp-fake-server.mjs', import.meta.url));

let ws: string;
let dataDir: string;
let manager: McpManager;

function writeConfig(servers: Record<string, unknown>): void {
  fs.writeFileSync(path.join(ws, '.mcp.json'), JSON.stringify({ mcpServers: servers }, null, 2));
}

beforeEach(() => {
  ws = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-mcp-appr-ws-'));
  dataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-mcp-appr-data-'));
  manager = new McpManager({ initTimeoutMs: 10_000, callTimeoutMs: 10_000, approvals: fileMcpApprovals(() => dataDir) });
});
afterEach(async () => {
  await manager.shutdown();
  fs.rmSync(ws, { recursive: true, force: true });
  fs.rmSync(dataDir, { recursive: true, force: true });
});

describe('MCP approvals', () => {
  it('starts nothing from a .mcp.json the user has not allowed, then starts it after approval', async () => {
    writeConfig({ desk: { command: process.execPath, args: [FAKE] } });
    const before = await manager.ensure(ws);
    expect(before.approved).toBe(false);
    expect(before.toolCount).toBe(0);
    expect(before.servers[0]).toMatchObject({ id: 'desk', status: 'stopped', pid: null, error: MCP_APPROVAL_NEEDED });

    const after = await manager.approve(ws);
    expect(after.approved).toBe(true);
    expect(after.servers[0].status).toBe('ready');
    expect(after.toolCount).toBeGreaterThan(0);
    expect(fs.existsSync(path.join(dataDir, 'mcp-approvals.json'))).toBe(true);
  });

  it('asks again when the file changes (another command or arguments)', async () => {
    writeConfig({ desk: { command: process.execPath, args: [FAKE] } });
    await manager.approve(ws);
    writeConfig({ desk: { command: process.execPath, args: [FAKE, '--other'] } });
    // the stamp check compares mtime + size; force the re-read so the test doesn't depend on timer resolution
    const changed = await manager.ensure(ws, { force: true });
    expect(changed.approved).toBe(false);
    expect(changed.toolCount).toBe(0);
    expect(changed.servers[0].status).toBe('stopped');
  });

  it('fingerprints ignore order but not content', () => {
    const a = { id: 'a', command: 'node', args: ['x'], env: { B: '2', A: '1' }, cwd: null };
    const b = { id: 'b', command: 'python', args: [], env: {}, cwd: null };
    expect(mcpFingerprint([a, b])).toBe(mcpFingerprint([b, { ...a, env: { A: '1', B: '2' } }]));
    expect(mcpFingerprint([a])).not.toBe(mcpFingerprint([{ ...a, args: ['y'] }]));
    expect(mcpFingerprint([])).toBe('');
  });
});
