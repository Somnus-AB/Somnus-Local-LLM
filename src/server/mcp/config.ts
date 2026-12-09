import fs from 'node:fs';
import path from 'node:path';
import { MCP_CONFIG_FILE, type McpServerSpec } from '../../shared/mcp';

/** Result of reading `<workspace>/.mcp.json`. */
export interface McpConfigRead {
  path: string;
  found: boolean;
  errors: string[];
  servers: McpServerSpec[];
  /** Stable string of the accepted servers — equal signatures mean nothing to restart */
  signature: string;
}

const MAX_SERVERS = 16;
const ID_RE = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/;

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

export function mcpConfigPath(workspace: string): string {
  return path.join(workspace, MCP_CONFIG_FILE);
}

/** `${VAR}` and `${VAR:-default}` from the environment (the Claude Code convention). Unknown variables become ''. */
export function expandEnv(s: string, env: NodeJS.ProcessEnv = process.env): string {
  return s.replace(/\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}/g, (_m, name: string, def: string | undefined) => env[name] ?? def ?? '');
}

/**
 * Reads and validates `<workspace>/.mcp.json`:
 * `{ "mcpServers": { "<id>": { "command": "node", "args": ["server.mjs"], "env": {...}, "cwd"?: "..." } } }`.
 * A missing file is not an error (found: false). Servers with `type`/`url` other than stdio are reported and skipped.
 */
export function readMcpConfig(workspace: string, env: NodeJS.ProcessEnv = process.env): McpConfigRead {
  const file = mcpConfigPath(workspace);
  const out: McpConfigRead = { path: file, found: false, errors: [], servers: [], signature: '' };
  let raw: string;
  try {
    raw = fs.readFileSync(file, 'utf8');
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code !== 'ENOENT') out.errors.push(`${MCP_CONFIG_FILE}: ${errorText(err)}`);
    return out;
  }
  out.found = true;
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw.replace(/^﻿/, ''));
  } catch (err) {
    out.errors.push(`${MCP_CONFIG_FILE} is not valid JSON: ${errorText(err)}`);
    return out;
  }
  const servers = isPlainObject(parsed) ? parsed.mcpServers : undefined;
  if (servers === undefined) {
    out.errors.push(`${MCP_CONFIG_FILE}: no "mcpServers" object`);
    return out;
  }
  if (!isPlainObject(servers)) {
    out.errors.push(`${MCP_CONFIG_FILE}: "mcpServers" must be an object`);
    return out;
  }
  for (const [id, value] of Object.entries(servers)) {
    if (out.servers.length >= MAX_SERVERS) {
      out.errors.push(`only the first ${MAX_SERVERS} servers are used`);
      break;
    }
    if (!ID_RE.test(id)) {
      out.errors.push(`server "${id}": names may only contain letters, digits, "_", "-" and "."`);
      continue;
    }
    if (!isPlainObject(value)) {
      out.errors.push(`server "${id}": must be an object`);
      continue;
    }
    const type = typeof value.type === 'string' ? value.type : typeof value.url === 'string' ? 'http' : 'stdio';
    if (type !== 'stdio') {
      out.errors.push(`server "${id}": type "${type}" is not supported (only stdio servers started with a command)`);
      continue;
    }
    if (typeof value.command !== 'string' || !value.command.trim()) {
      out.errors.push(`server "${id}": "command" is required`);
      continue;
    }
    let args: string[] = [];
    if (value.args !== undefined) {
      if (!Array.isArray(value.args)) {
        out.errors.push(`server "${id}": "args" must be an array of strings`);
      } else {
        args = value.args.filter((a): a is string => typeof a === 'string');
        if (args.length !== value.args.length) out.errors.push(`server "${id}": non-string entries in "args" were ignored`);
      }
    }
    const envOut: Record<string, string> = {};
    if (value.env !== undefined) {
      if (!isPlainObject(value.env)) {
        out.errors.push(`server "${id}": "env" must be an object`);
      } else {
        for (const [k, v] of Object.entries(value.env)) {
          if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(k)) continue;
          if (typeof v === 'string') envOut[k] = expandEnv(v, env);
          else if (typeof v === 'number' || typeof v === 'boolean') envOut[k] = String(v);
        }
      }
    }
    const cwd = typeof value.cwd === 'string' && value.cwd.trim() ? path.resolve(workspace, expandEnv(value.cwd.trim(), env)) : null;
    out.servers.push({
      id,
      command: expandEnv(value.command.trim(), env),
      args: args.map((a) => expandEnv(a, env)),
      env: envOut,
      cwd,
    });
  }
  out.signature = JSON.stringify(out.servers);
  return out;
}
