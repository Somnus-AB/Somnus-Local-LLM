import type { Router } from 'express';
import type { GlobalSettings } from '../../shared/protocol';
import { registerSessionToolProvider } from '../tools/index';
import { getDataDir } from '../config';
import { fileMcpApprovals } from './approvals';
import { McpManager } from './manager';
import { createMcpRouter } from './router';

/**
 * MCP support (SPEC-PHASE3 §16): one process-wide manager. The agent loop reaches it through `getMcpManager()`
 * (prepareSession hook); the server wires the router and the session tool provider through `createMcpFeature`.
 */

let singleton: McpManager | null = null;

export function getMcpManager(): McpManager {
  if (!singleton) singleton = new McpManager({
      log: (line) => console.log(`[localclaude] mcp: ${line}`),
      approvals: fileMcpApprovals(() => getDataDir()),
    });
  return singleton;
}

/** Tests: replace the process-wide manager (returns the previous one). */
export function setMcpManager(manager: McpManager | null): McpManager | null {
  const previous = singleton;
  singleton = manager;
  return previous;
}

export interface McpFeature {
  router: Router;
  manager: McpManager;
  shutdown(): Promise<void>;
}

export function createMcpFeature(deps: { getSettings(): GlobalSettings }): McpFeature {
  const manager = getMcpManager();
  const unregister = registerSessionToolProvider(manager.provider);
  return {
    router: createMcpRouter(manager, deps.getSettings),
    manager,
    async shutdown() {
      unregister();
      await manager.shutdown();
      if (singleton === manager) singleton = null;
    },
  };
}

export { McpManager } from './manager';
export { McpClient, McpError } from './client';
export { readMcpConfig } from './config';
