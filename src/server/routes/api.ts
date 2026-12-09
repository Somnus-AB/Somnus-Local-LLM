import express, { type Router } from 'express';
import type { BrowserInfoResponse, TerminalBufferResponse } from '../../shared/protocol';
import { PRODUCT_NAME } from '../agent/systemPrompt';
import fs from 'node:fs';
import path from 'node:path';
import { appVersion, resourcesDir } from '../appPaths';
import { toPublicSettings } from '../config';
import { OllamaError } from '../ollama/types';
import { HttpError, errorMessage } from '../security';
import { TimeoutError, type Services } from '../services';
import { SESSION_ID_RE } from '../sessions/store';
import { queryString } from './fs';

/** REST API (SPEC.md §5.4, SPEC-PHASE2 §P8). Mounted under /api after the security guard and JSON body parser. */

/** Terminal ids are "t1", "t2", … */
const TERMINAL_ID_RE = /^t\d{1,9}$/;

function isOllamaError(err: unknown): err is OllamaError {
  return err instanceof OllamaError || (err instanceof Error && err.name === 'OllamaError' && 'code' in err);
}

function queryFlag(v: unknown): boolean {
  const s = queryString(v)?.trim().toLowerCase();
  return s === '1' || s === 'true' || s === 'yes';
}

export function createApiRouter(services: Services): Router {
  const router = express.Router();

  const sessionFromParam = (raw: unknown) => {
    if (typeof raw !== 'string' || !SESSION_ID_RE.test(raw)) throw new HttpError(404, 'Session not found.');
    return services.requireSession(raw);
  };

  // ───────── status / models / settings / about ─────────

  router.get('/status', async (_req, res) => {
    res.setHeader('Cache-Control', 'no-store');
    res.json(await services.getOllamaStatus());
  });

  router.get('/models', async (req, res) => {
    const refresh = queryFlag(req.query.refresh);
    try {
      res.json(await services.listModels(refresh));
    } catch (err) {
      if (err instanceof TimeoutError) throw new HttpError(503, err.message);
      if (isOllamaError(err)) throw new HttpError(err.code === 'unreachable' ? 503 : 502, err.message);
      throw new HttpError(503, `Could not load models from Ollama: ${errorMessage(err)}`);
    }
  });

  // The Hugging Face token never leaves the server (clients get huggingfaceTokenSet instead).
  router.get('/settings', (_req, res) => {
    res.json(toPublicSettings(services.getSettings()));
  });

  router.put('/settings', (req, res) => {
    res.json(toPublicSettings(services.updateSettings(req.body)));
  });

  /** Settings → About (SPEC-PHASE3 §8). */
  router.get('/about', (_req, res) => {
    res.json({
      name: PRODUCT_NAME,
      version: appVersion(),
      dataDir: services.dataDir,
      platform: process.platform,
      arch: process.arch,
      nodeVersion: process.versions.node,
      electronVersion: process.versions.electron ?? null,
    });
  });

  /** Settings → About → Licence and legal: the licence agreement and the third-party notices shipped in resources/legal. */
  router.get('/legal/:doc', (req, res) => {
    const file = ({ eula: 'EULA.txt', notices: 'THIRD-PARTY-NOTICES.txt' } as Record<string, string>)[String(req.params.doc)];
    if (!file) throw new HttpError(404, 'Unknown document.');
    const dir = resourcesDir();
    let text: string;
    try {
      if (!dir) throw new Error('missing');
      text = fs.readFileSync(path.join(dir, 'legal', file), 'utf8');
    } catch {
      throw new HttpError(404, `${file} is missing from this installation.`);
    }
    res.setHeader('Cache-Control', 'no-store');
    res.json({ text });
  });

  // ───────── sessions ─────────

  // Child sessions (Reinforce builders, data collector builders) are hidden unless ?includeChildren=1.
  router.get('/sessions', (req, res) => {
    res.json(services.store.list({ includeChildren: queryFlag(req.query.includeChildren) }));
  });

  router.post('/sessions', (req, res) => {
    res.json(services.createSession(req.body));
  });

  // Works for child sessions too (the Reinforce / collector transcript viewers pass ?includeChildren=1).
  router.get('/sessions/:id', (req, res) => {
    res.json(sessionFromParam(req.params.id));
  });

  router.patch('/sessions/:id', (req, res) => {
    const session = sessionFromParam(req.params.id);
    res.json(services.updateSession(session.id, req.body));
  });

  router.delete('/sessions/:id', async (req, res) => {
    const session = sessionFromParam(req.params.id);
    if (!(await services.deleteSession(session.id))) throw new HttpError(404, 'Session not found.');
    res.json({ ok: true });
  });

  router.post('/sessions/:id/clear', (req, res) => {
    const session = sessionFromParam(req.params.id);
    res.json(services.clearSession(session.id));
  });

  router.post('/sessions/:id/compact', async (req, res) => {
    const session = sessionFromParam(req.params.id);
    res.json(await services.compactSession(session.id));
  });

  router.get('/sessions/:id/state', (req, res) => {
    const session = sessionFromParam(req.params.id);
    res.json(services.runs.getState(session.id));
  });

  // ───────── background processes ─────────

  router.get('/processes', (req, res) => {
    const sessionId = queryString(req.query.sessionId)?.trim();
    res.json(services.processes.list(sessionId ? sessionId : undefined));
  });

  router.get('/processes/:id/output', (req, res) => {
    const id = String(req.params.id);
    if (!services.processes.get(id)) throw new HttpError(404, 'Process not found.');
    const tailRaw = Number(queryString(req.query.tail) ?? 200);
    const tailLines = Number.isFinite(tailRaw) && tailRaw > 0 ? Math.min(Math.floor(tailRaw), 10000) : 200;
    res.json({ output: services.processes.readOutput(id, { tailLines, onlyNew: false }) });
  });

  router.post('/processes/:id/stop', async (req, res) => {
    const id = String(req.params.id);
    if (!services.processes.get(id)) throw new HttpError(404, 'Process not found.');
    const info = (await services.processes.stop(id)) ?? services.processes.get(id);
    if (!info) throw new HttpError(404, 'Process not found.');
    res.json(info);
  });

  // ───────── terminals (SPEC-PHASE2 §P8) ─────────

  router.get('/terminals', (req, res) => {
    const sessionId = queryString(req.query.sessionId)?.trim();
    if (sessionId && !SESSION_ID_RE.test(sessionId)) {
      res.json([]);
      return;
    }
    res.setHeader('Cache-Control', 'no-store');
    res.json(services.terminals.list(sessionId ? sessionId : undefined));
  });

  router.get('/terminals/:id/buffer', (req, res) => {
    const id = String(req.params.id);
    if (!TERMINAL_ID_RE.test(id) || !services.terminals.get(id)) throw new HttpError(404, 'Terminal not found.');
    const body: TerminalBufferResponse = { data: services.terminals.getRawBuffer(id) };
    res.setHeader('Cache-Control', 'no-store');
    res.json(body);
  });

  // ───────── agent browser (SPEC-PHASE2 §P8) ─────────

  router.get('/browser/:sessionId', (req, res) => {
    const sessionId = String(req.params.sessionId);
    if (!SESSION_ID_RE.test(sessionId)) throw new HttpError(404, 'Session not found.');
    // Never pass onlyNew here: it would move the agent's console read cursor.
    const body: BrowserInfoResponse = {
      state: services.browser.getState(sessionId),
      console: services.browser.consoleEntries(sessionId, { level: 'all' }),
    };
    res.setHeader('Cache-Control', 'no-store');
    res.json(body);
  });

  return router;
}
