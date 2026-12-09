/**
 * MCP (Model Context Protocol) servers declared per project in `<workspace>/.mcp.json` — SPEC-PHASE3 §16.
 * Their tools are offered to every Code session of that workspace as `<server>__<tool>`.
 */

export type McpServerStatus = 'starting' | 'ready' | 'failed' | 'stopped';

/** One entry of `.mcp.json` → `mcpServers` (Claude Code / Cursor format; stdio servers only). */
export interface McpServerSpec {
  /** The key in `mcpServers`, e.g. "weather-api" */
  id: string;
  command: string;
  args: string[];
  /** Extra environment variables (`${VAR}` already expanded) */
  env: Record<string, string>;
  /** Working directory; null → the workspace */
  cwd: string | null;
}

export interface McpToolInfo {
  /** Name as the server calls it (the agent sees `<server>__<name>`) */
  name: string;
  title: string | null;
  description: string;
  /** JSON Schema of the arguments (usually `{ type: 'object', properties, required }`) */
  inputSchema: Record<string, unknown>;
  /** `annotations.readOnlyHint === true` → offered as a read tool (allowed in plan mode, no prompt) */
  readOnly: boolean;
  /** `annotations.destructiveHint` (MCP default: true when not read-only) */
  destructive: boolean;
}

export interface McpServerState {
  id: string;
  command: string;
  args: string[];
  status: McpServerStatus;
  pid: number | null;
  /** Why the server is `failed` (start error, protocol mismatch, exit) */
  error: string | null;
  serverName: string | null;
  serverVersion: string | null;
  protocolVersion: string | null;
  /** The server's `instructions` from initialize (how to use its tools) */
  instructions: string | null;
  tools: McpToolInfo[];
  startedAt: number | null;
  /** tools/call counts since the server started */
  calls: number;
  failures: number;
  /** Last stderr lines, for diagnostics */
  log: string;
}

export interface McpWorkspaceState {
  workspace: string;
  /** `<workspace>/.mcp.json` */
  configPath: string;
  configFound: boolean;
  /** Problems found while reading `.mcp.json` (short, one per line) */
  configErrors: string[];
  servers: McpServerState[];
  /** Tools currently offered to the agent for this workspace */
  toolCount: number;
  /** False until the user allowed this `.mcp.json` (its servers don't start before that) */
  approved: boolean;
}

export const MCP_CONFIG_FILE = '.mcp.json';

/** Separator between the server id and the tool name in the agent-visible tool name. */
export const MCP_TOOL_SEPARATOR = '__';

/** Model-safe identifier: letters, digits and single underscores. */
export function sanitizeMcpName(s: string): string {
  const cleaned = String(s)
    .replace(/[^A-Za-z0-9_]/g, '_')
    .replace(/_+/g, '_')
    .replace(/^_+|_+$/g, '');
  return cleaned || 'x';
}

/** "weather-api" + "get_forecast" → "weather_api__get_forecast" */
export function mcpToolName(serverId: string, tool: string): string {
  return `${sanitizeMcpName(serverId)}${MCP_TOOL_SEPARATOR}${sanitizeMcpName(tool)}`;
}

/** Inverse of {@link mcpToolName} on the sanitized names; null for tool names without the separator. */
export function parseMcpToolName(name: string): { server: string; tool: string } | null {
  if (typeof name !== 'string') return null;
  const i = name.indexOf(MCP_TOOL_SEPARATOR);
  if (i <= 0 || i + MCP_TOOL_SEPARATOR.length >= name.length) return null;
  return { server: name.slice(0, i), tool: name.slice(i + MCP_TOOL_SEPARATOR.length) };
}
