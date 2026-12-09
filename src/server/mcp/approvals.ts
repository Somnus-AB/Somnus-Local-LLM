import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import type { McpServerSpec } from '../../shared/mcp';

/**
 * Which `.mcp.json` files the user allowed to run. A project's `.mcp.json` names programs that start as soon as a
 * Code session runs, so a downloaded or cloned project could otherwise run code without asking. Somnus starts a
 * workspace's servers only after the user clicked "Allow" for exactly this server list (Settings → Tools); any change
 * to the file (a new server, another command, other arguments or environment) needs a new approval.
 */
export interface McpApprovals {
  isApproved(workspaceKey: string, fingerprint: string): boolean;
  approve(workspaceKey: string, fingerprint: string): void;
}

/** Stable fingerprint of a server list (order-independent). Empty list → '' (nothing to approve). */
export function mcpFingerprint(specs: readonly McpServerSpec[]): string {
  if (specs.length === 0) return '';
  const normalized = [...specs]
    .map((s) => ({
      id: s.id,
      command: s.command,
      args: s.args,
      cwd: s.cwd,
      env: Object.fromEntries(Object.entries(s.env).sort(([a], [b]) => a.localeCompare(b))),
    }))
    .sort((a, b) => a.id.localeCompare(b.id));
  return crypto.createHash('sha256').update(JSON.stringify(normalized)).digest('hex');
}

/** Approvals kept in `<dataDir>/mcp-approvals.json` ({ workspaceKey: fingerprint }). */
export function fileMcpApprovals(getDataDir: () => string): McpApprovals {
  const file = () => path.join(getDataDir(), 'mcp-approvals.json');
  const read = (): Record<string, string> => {
    try {
      const parsed = JSON.parse(fs.readFileSync(file(), 'utf8')) as unknown;
      return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? (parsed as Record<string, string>) : {};
    } catch {
      return {};
    }
  };
  return {
    isApproved: (key, fingerprint) => fingerprint === '' || read()[key] === fingerprint,
    approve: (key, fingerprint) => {
      const all = read();
      all[key] = fingerprint;
      fs.mkdirSync(path.dirname(file()), { recursive: true });
      fs.writeFileSync(file(), JSON.stringify(all, null, 2) + '\n');
    },
  };
}

/** Shown on each server that waits for approval. */
export const MCP_APPROVAL_NEEDED =
  'Not started: this project wants to run the program above. Check it, then click "Allow and start" if you trust it.';
