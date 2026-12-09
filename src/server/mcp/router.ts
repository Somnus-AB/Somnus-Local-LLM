import fs from 'node:fs';
import path from 'node:path';
import express, { type Router } from 'express';
import type { GlobalSettings } from '../../shared/protocol';
import { HttpError } from '../security';
import type { McpManager } from './manager';

/**
 * REST for the Tools settings (SPEC-PHASE3 §16), mounted under /api:
 *   GET  /mcp?workspace=<abs path>        → McpWorkspaceState (starts the servers unless MCP tools are disabled)
 *   POST /mcp/reload  { workspace }        → re-reads .mcp.json, restarts changed servers
 *   POST /mcp/restart { workspace, serverId }
 *   POST /mcp/approve { workspace }        → the user allows this .mcp.json; starts its servers
 */
export function createMcpRouter(manager: McpManager, getSettings: () => GlobalSettings): Router {
  const router = express.Router();

  const workspaceOf = (raw: unknown): string => {
    if (typeof raw !== 'string' || !raw.trim()) throw new HttpError(400, 'workspace is required.');
    const ws = path.resolve(raw.trim());
    let st: fs.Stats;
    try {
      st = fs.statSync(ws);
    } catch {
      throw new HttpError(400, 'The workspace folder does not exist.');
    }
    if (!st.isDirectory()) throw new HttpError(400, 'The workspace must be a folder.');
    return ws;
  };

  router.get('/mcp', async (req, res) => {
    const ws = workspaceOf(req.query.workspace);
    res.setHeader('Cache-Control', 'no-store');
    if (getSettings().enableMcpTools === false) {
      res.json(manager.inspect(ws));
      return;
    }
    res.json(await manager.ensure(ws));
  });

  router.post('/mcp/reload', async (req, res) => {
    const body = (req.body ?? {}) as Record<string, unknown>;
    const ws = workspaceOf(body.workspace);
    res.json(await manager.ensure(ws, { force: true }));
  });

  router.post('/mcp/approve', async (req, res) => {
    const body = (req.body ?? {}) as Record<string, unknown>;
    const ws = workspaceOf(body.workspace);
    if (getSettings().enableMcpTools === false) throw new HttpError(409, 'MCP tools are turned off in Settings.');
    res.json(await manager.approve(ws));
  });

  router.post('/mcp/restart', async (req, res) => {
    const body = (req.body ?? {}) as Record<string, unknown>;
    const ws = workspaceOf(body.workspace);
    const serverId = typeof body.serverId === 'string' ? body.serverId : '';
    if (!serverId) throw new HttpError(400, 'serverId is required.');
    res.json(await manager.restart(ws, serverId));
  });

  return router;
}
