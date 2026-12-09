import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { expandEnv, readMcpConfig } from '../../src/server/mcp/config';
import { mcpToolName, parseMcpToolName, sanitizeMcpName } from '../../src/shared/mcp';

let dir: string;

beforeAll(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-mcp-config-'));
});
afterAll(() => {
  fs.rmSync(dir, { recursive: true, force: true });
});

function write(json: unknown): void {
  fs.writeFileSync(path.join(dir, '.mcp.json'), typeof json === 'string' ? json : JSON.stringify(json));
}

describe('readMcpConfig', () => {
  it('reports a missing file without errors', () => {
    fs.rmSync(path.join(dir, '.mcp.json'), { force: true });
    const cfg = readMcpConfig(dir);
    expect(cfg.found).toBe(false);
    expect(cfg.errors).toEqual([]);
    expect(cfg.servers).toEqual([]);
  });

  it('parses stdio servers, expands ${VAR} and resolves cwd against the workspace', () => {
    write({
      mcpServers: {
        'paper-desk': { command: 'node', args: ['mcp-server.mjs', '--port', '${DESK_PORT:-8787}'], env: { PAPER_API: 'http://127.0.0.1:${DESK_PORT}', RETRIES: 3 }, cwd: 'tools' },
        plain: { command: 'uvx', args: ['some-server'] },
      },
    });
    const cfg = readMcpConfig(dir, { DESK_PORT: '9000' });
    expect(cfg.found).toBe(true);
    expect(cfg.errors).toEqual([]);
    expect(cfg.servers).toHaveLength(2);
    const desk = cfg.servers[0];
    expect(desk.id).toBe('paper-desk');
    expect(desk.args).toEqual(['mcp-server.mjs', '--port', '9000']);
    expect(desk.env).toEqual({ PAPER_API: 'http://127.0.0.1:9000', RETRIES: '3' });
    expect(desk.cwd).toBe(path.resolve(dir, 'tools'));
    expect(cfg.servers[1]).toEqual({ id: 'plain', command: 'uvx', args: ['some-server'], env: {}, cwd: null });
    expect(cfg.signature).toContain('paper-desk');
  });

  it('skips http servers and broken entries with a reason each', () => {
    write({
      mcpServers: {
        remote: { url: 'https://example.com/mcp' },
        'no command': { args: [] },
        nocmd: { args: ['x'] },
        ok: { command: 'node', args: ['a', 5] },
      },
    });
    const cfg = readMcpConfig(dir);
    expect(cfg.servers.map((s) => s.id)).toEqual(['ok']);
    expect(cfg.servers[0].args).toEqual(['a']);
    expect(cfg.errors.join('\n')).toMatch(/remote.*not supported/);
    expect(cfg.errors.join('\n')).toMatch(/"no command".*names/);
    expect(cfg.errors.join('\n')).toMatch(/nocmd.*"command" is required/);
    expect(cfg.errors.join('\n')).toMatch(/ok.*non-string/);
  });

  it('reports invalid JSON and a missing mcpServers object', () => {
    write('{ not json');
    expect(readMcpConfig(dir).errors[0]).toMatch(/not valid JSON/);
    write({ servers: {} });
    expect(readMcpConfig(dir).errors[0]).toMatch(/no "mcpServers"/);
  });
});

describe('names', () => {
  it('expands environment placeholders with defaults', () => {
    expect(expandEnv('${A}-${B:-dflt}-${C}', { A: 'a' })).toBe('a-dflt-');
  });

  it('builds model-safe tool names and parses them back', () => {
    expect(sanitizeMcpName('polymarket-paper-desk')).toBe('polymarket_paper_desk');
    expect(sanitizeMcpName('a__b')).toBe('a_b');
    expect(mcpToolName('polymarket-paper-desk', 'get_market_state')).toBe('polymarket_paper_desk__get_market_state');
    expect(parseMcpToolName('polymarket_paper_desk__get_market_state')).toEqual({ server: 'polymarket_paper_desk', tool: 'get_market_state' });
    expect(parseMcpToolName('read_file')).toBeNull();
    expect(parseMcpToolName('__x')).toBeNull();
  });
});
