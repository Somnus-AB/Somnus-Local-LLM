import express, { type Router } from 'express';
import { distillSession, shouldDistill } from '../knowledge/distill';
import { KnowledgeStore } from '../knowledge/index';
import { HttpError } from '../security';
import type { Services } from '../services';
import { SESSION_ID_RE } from '../sessions/store';
import { describeDetected, loadDetectedApps } from '../skills/detect';
import { loadSkills } from '../skills/index';
import { queryString } from './fs';

/** REST for skills & knowledge (SPEC-PHASE3 §23.1–23.2, 23.6). Mounted under /api with the other routers. */

export function createKnowledgeRouter(services: Services): Router {
  const router = express.Router();
  const store = () => new KnowledgeStore(services.dataDir);
  const idOf = (raw: unknown): string => {
    const id = typeof raw === 'string' ? raw.replace(/[^a-z0-9-]/gi, '') : '';
    if (!id) throw new HttpError(404, 'Card not found.');
    return id;
  };
  const cardInput = (body: unknown) => {
    const b = body && typeof body === 'object' ? (body as Record<string, unknown>) : {};
    return {
      title: typeof b.title === 'string' ? b.title : '',
      body: typeof b.body === 'string' ? b.body : '',
      tags: Array.isArray(b.tags) ? b.tags.map(String) : typeof b.tags === 'string' ? b.tags.split(',') : [],
      scope: typeof b.scope === 'string' && b.scope.trim() ? b.scope.trim() : 'global',
      confidence: typeof b.confidence === 'number' ? b.confidence : undefined,
      verified: typeof b.verified === 'string' && b.verified ? b.verified.slice(0, 10) : b.verified === true ? new Date().toISOString().slice(0, 10) : null,
    };
  };

  // ── skills ──
  router.get('/skills', (req, res) => {
    const workspace = queryString(req.query.workspace) || null;
    const apps = loadDetectedApps(services.dataDir);
    const skills = loadSkills({ dataDir: services.dataDir, workspace, apps }).map((s) => ({ name: s.name, description: s.description, triggers: s.triggers, apps: s.apps, verified: s.verified, version: s.version, starter: s.starter, scope: s.scope, available: s.available, missingApps: s.missingApps, file: s.file, bytes: Buffer.byteLength(s.body, 'utf8') }));
    res.json({ skills, detected: apps, detectedLines: apps ? describeDetected(apps) : [] });
  });
  router.post('/skills/detect', (_req, res) => {
    const apps = loadDetectedApps(services.dataDir, { force: true });
    res.json({ detected: apps, detectedLines: apps ? describeDetected(apps) : [] });
  });

  // ── knowledge cards ──
  router.get('/knowledge/cards', (req, res) => {
    const q = queryString(req.query.q)?.trim();
    const workspace = queryString(req.query.workspace) || null;
    const s = store();
    if (q) return res.json({ cards: s.search(q, { workspace, limit: 50 }).map((h) => ({ ...h.card, score: Math.round(h.score * 100) / 100 })) });
    res.json({ cards: s.live().reverse() });
  });
  router.get('/knowledge/inbox', (_req, res) => {
    res.json({ cards: store().inbox().reverse() });
  });
  router.post('/knowledge/cards', (req, res) => {
    const input = cardInput(req.body);
    if (!input.title.trim() || !input.body.trim()) throw new HttpError(400, 'A card needs a title and a body.');
    res.json({ card: store().add({ ...input, source: 'user' }, 'live') });
  });
  router.put('/knowledge/cards/:id', (req, res) => {
    const s = store();
    const existing = s.get(idOf(req.params.id));
    if (!existing) throw new HttpError(404, 'Card not found.');
    const input = cardInput({ ...existing, ...(req.body && typeof req.body === 'object' ? req.body : {}) });
    if (existing.status === 'inbox') {
      const live = s.accept(existing.id, input);
      return res.json({ card: live });
    }
    s.remove(existing.id);
    res.json({ card: s.add({ ...input, source: existing.source, verified: input.verified ?? existing.verified }, 'live') });
  });
  router.post('/knowledge/inbox/:id/accept', (req, res) => {
    const edits = req.body && typeof req.body === 'object' ? cardInput({ ...(store().get(idOf(req.params.id)) ?? {}), ...req.body }) : undefined;
    const card = store().accept(idOf(req.params.id), edits);
    if (!card) throw new HttpError(404, 'Inbox card not found.');
    res.json({ card });
  });
  router.delete('/knowledge/cards/:id', (req, res) => {
    if (!store().remove(idOf(req.params.id))) throw new HttpError(404, 'Card not found.');
    res.json({ ok: true });
  });

  // ── "learn from this session" on demand ──
  router.post('/knowledge/distill/:sessionId', async (req, res) => {
    const id = typeof req.params.sessionId === 'string' && SESSION_ID_RE.test(req.params.sessionId) ? req.params.sessionId : null;
    const session = id ? services.store.get(id) : null;
    if (!session) throw new HttpError(404, 'Session not found.');
    const force = req.query.force === '1' || req.query.force === 'true';
    if (!force && !shouldDistill(services.dataDir, session)) return res.json({ cards: [], skipped: 'nothing new to learn from this session yet' });
    const model = session.settings.model || services.getSettings().defaultCodeModel || services.getSettings().defaultChatModel;
    if (!model) throw new HttpError(400, 'No model to learn with — set a default model in Settings.');
    const cards = await distillSession(session, { ollama: services.getOllama(), model, store: store() });
    res.json({ cards });
  });

  return router;
}
