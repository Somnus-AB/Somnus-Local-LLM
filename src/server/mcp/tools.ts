import { mcpToolName, type McpToolInfo } from '../../shared/mcp';
import type { JsonSchemaObject, ToolContext, ToolDefinition, ToolImage, ToolResult } from '../tools/types';
import { McpError, type McpCallResult, type McpClient, type McpContent } from './client';

/** Turns the tools of a running MCP server into agent tools named `<server>__<tool>`. */

const MAX_DESCRIPTION_CHARS = 2000;
const MAX_ARGS_LABEL_CHARS = 90;
const MAX_DISPLAY_CHARS = 20_000;

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

/** JSON Schema → the flat object schema the agent loop validates against (properties / required only). */
export function toParameters(schema: Record<string, unknown> | undefined): JsonSchemaObject {
  const properties = schema && isPlainObject(schema.properties) ? schema.properties : {};
  const required = schema && Array.isArray(schema.required) ? schema.required.filter((r): r is string => typeof r === 'string') : [];
  const out: JsonSchemaObject = { type: 'object', properties };
  if (required.length) out.required = required;
  return out;
}

/** "side=Up, amount_usd=10" — for status lines and permission prompts. */
export function describeArgs(args: Record<string, unknown> | undefined): string {
  if (!args || !isPlainObject(args)) return '';
  const parts = Object.entries(args).map(([k, v]) => {
    let s: string;
    if (typeof v === 'string') s = v.length > 40 ? `"${v.slice(0, 37)}…"` : `"${v}"`;
    else if (v === null || typeof v !== 'object') s = String(v);
    else {
      const json = JSON.stringify(v);
      s = json.length > 40 ? `${json.slice(0, 37)}…` : json;
    }
    return `${k}=${s}`;
  });
  const label = parts.join(', ');
  return label.length > MAX_ARGS_LABEL_CHARS ? `${label.slice(0, MAX_ARGS_LABEL_CHARS - 1)}…` : label;
}

function bytesOf(base64: string): number {
  return Math.floor((base64.replace(/=+$/, '').length * 3) / 4);
}

/** Text for the model plus any images from a tools/call result. */
export function renderCallResult(result: McpCallResult): { content: string; images: ToolImage[] } {
  const lines: string[] = [];
  const images: ToolImage[] = [];
  for (const part of result.content) {
    const p = part as McpContent & Record<string, unknown>;
    switch (p.type) {
      case 'text':
        lines.push(typeof p.text === 'string' ? p.text : JSON.stringify(p.text));
        break;
      case 'image':
        if (typeof p.data === 'string' && typeof p.mimeType === 'string') {
          images.push({ data: p.data, mimeType: p.mimeType, source: 'file', origin: null });
          lines.push(`[image ${p.mimeType}, ${bytesOf(p.data)} bytes]`);
        }
        break;
      case 'audio':
        lines.push(`[audio ${typeof p.mimeType === 'string' ? p.mimeType : 'unknown type'}${typeof p.data === 'string' ? `, ${bytesOf(p.data)} bytes` : ''}]`);
        break;
      case 'resource': {
        const r = isPlainObject(p.resource) ? p.resource : {};
        const uri = typeof r.uri === 'string' ? r.uri : '';
        if (typeof r.text === 'string') lines.push(`[resource ${uri}]\n${r.text}`);
        else if (typeof r.blob === 'string') lines.push(`[resource ${uri}: binary ${typeof r.mimeType === 'string' ? r.mimeType : ''} ${bytesOf(r.blob)} bytes]`);
        else lines.push(`[resource ${uri}]`);
        break;
      }
      case 'resource_link':
        lines.push(`[link ${typeof p.uri === 'string' ? p.uri : ''}${typeof p.name === 'string' ? ` — ${p.name}` : ''}${typeof p.description === 'string' ? `: ${p.description}` : ''}]`);
        break;
      default:
        lines.push(JSON.stringify(p));
    }
  }
  if (!lines.length && result.structuredContent !== undefined) lines.push(JSON.stringify(result.structuredContent, null, 2));
  let content = lines.join('\n').trim();
  if (!content) content = result.isError ? 'The tool reported an error without details.' : '(no output)';
  return { content, images };
}

export interface McpToolDefinitionInput {
  serverId: string;
  tool: McpToolInfo;
  /** Resolves the live client (null when the server is down) */
  getClient: () => McpClient | null;
  serverName: string | null;
  instructions: string | null;
  /** Default tools/call timeout (ms) */
  timeoutMs: number;
  /** Bookkeeping hook: a call finished (ok or failed) */
  onCall?: (ok: boolean) => void;
}

export function createMcpToolDefinition(input: McpToolDefinitionInput): ToolDefinition<Record<string, unknown>> {
  const { serverId, tool } = input;
  const name = mcpToolName(serverId, tool.name);
  const human = `${serverId} › ${tool.title || tool.name}`;
  const describe = (args: Record<string, unknown>) => {
    const label = describeArgs(args);
    return label ? `${human} (${label})` : human;
  };
  const description = [
    tool.description || `Tool "${tool.name}" of the MCP server "${serverId}".`,
    `(MCP tool of the server "${serverId}"${tool.readOnly ? ', read-only' : ''}.)`,
  ]
    .join('\n\n')
    .slice(0, MAX_DESCRIPTION_CHARS);

  return {
    name,
    description,
    parameters: toParameters(tool.inputSchema),
    permission: tool.readOnly ? 'read' : 'execute',
    allowedInPlanMode: tool.readOnly,
    describe,
    source: { kind: 'mcp', server: serverId, tool: tool.name, serverName: input.serverName, instructions: input.instructions },
    permissionTarget(args) {
      if (tool.readOnly) return { cls: 'read', description: describe(args) };
      return {
        cls: 'execute',
        rule: `mcp:${serverId}:${tool.name}`,
        label: `Always allow ${human} in this session`,
        description: describe(args),
      };
    },
    async execute(args: Record<string, unknown>, ctx: ToolContext): Promise<ToolResult> {
      const client = input.getClient();
      if (!client || client.exited) {
        return {
          content: `Error: the MCP server "${serverId}" is not running${client ? ` (${client.describeExit()})` : ''}. It is restarted automatically when its .mcp.json entry is valid; check the Tools settings for its log.`,
          isError: true,
        };
      }
      let result: McpCallResult;
      try {
        result = await client.callTool(tool.name, isPlainObject(args) ? args : {}, { timeoutMs: input.timeoutMs, signal: ctx.signal });
      } catch (err) {
        input.onCall?.(false);
        const msg = err instanceof McpError ? err.message : err instanceof Error ? err.message : String(err);
        return { content: `Error: ${human} failed: ${msg}`, isError: true };
      }
      input.onCall?.(!result.isError);
      const { content, images } = renderCallResult(result);
      const out: ToolResult = {
        content: result.isError ? `Error: ${content}` : content,
        isError: result.isError,
        display: { kind: 'text', text: content.length > MAX_DISPLAY_CHARS ? `${content.slice(0, MAX_DISPLAY_CHARS)}\n…` : content },
      };
      if (images.length) out.images = images;
      return out;
    },
  };
}
