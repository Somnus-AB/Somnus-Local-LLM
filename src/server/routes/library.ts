import express, { type Router } from 'express';
import type { Services } from '../services';
import { trainingPaths } from '../training/types';
import { configureLibrary, LibraryService } from '../library/service';
import type { SessionLike } from '../library/sources';
import { retrievePassages, withLibrary } from '../library/retrieve';
import { HttpError } from '../security';

/**
 * Library (local vector database) REST, mounted under /api with the other routers. Creates the service for this
 * app's data folder and hands it to the `search_library` tool.
 */
export function createLibraryRouter(services: Services): { router: Router; service: LibraryService } {
  const service = new LibraryService({
    dataDir: services.dataDir,
    ollamaUrl: () => services.getSettings().ollamaUrl,
    sources: {
      datasetsDir: trainingPaths(services.dataDir).datasets,
      sessions: () => sessionSources(services),
    },
  });
  configureLibrary(service);

  const router = express.Router();
  const id = (raw: unknown) => (typeof raw === 'string' ? raw : '');

  router.get('/library/collections', (_req, res) => {
    res.setHeader('Cache-Control', 'no-store');
    res.json(service.list());
  });
  router.post('/library/collections', async (req, res) => {
    res.json(await service.create(req.body ?? {}));
  });
  router.get('/library/collections/:id', (req, res) => {
    res.setHeader('Cache-Control', 'no-store');
    res.json(service.get(id(req.params.id)));
  });
  router.delete('/library/collections/:id', async (req, res) => {
    await service.remove(id(req.params.id));
    res.json({ ok: true });
  });
  router.patch('/library/collections/:id', async (req, res) => {
    res.json(await service.edit(id(req.params.id), req.body && typeof req.body === 'object' ? req.body : {}));
  });
  router.get('/library/collections/:id/details', async (req, res) => {
    res.setHeader('Cache-Control', 'no-store');
    res.json(await service.details(id(req.params.id)));
  });
  router.get('/library/collections/:id/pieces', async (req, res) => {
    res.setHeader('Cache-Control', 'no-store');
    res.json(await service.pieces(id(req.params.id), typeof req.query.key === 'string' ? req.query.key : ''));
  });
  router.post('/library/collections/:id/sources', async (req, res) => {
    const b = req.body && typeof req.body === 'object' ? (req.body as Record<string, unknown>) : {};
    res.json(await service.addSources(id(req.params.id), b.sources));
  });
  router.delete('/library/collections/:id/sources/:index', async (req, res) => {
    const index = /^\d{1,2}$/.test(String(req.params.index)) ? Number(req.params.index) : -1;
    let expected: unknown;
    if (typeof req.query.expect === 'string') {
      try {
        expected = JSON.parse(req.query.expect);
      } catch {
        throw new HttpError(400, 'Bad source description.');
      }
    }
    res.json(await service.removeSource(id(req.params.id), index, expected));
  });
  /** "Test a question": the passages a chat would get and the exact text the model would see. */
  router.post('/library/collections/:id/preview', async (req, res) => {
    const b = req.body && typeof req.body === 'object' ? (req.body as Record<string, unknown>) : {};
    const query = typeof b.query === 'string' ? b.query.trim().slice(0, 2000) : '';
    if (!query) throw new HttpError(400, 'Type a question to test.');
    const found = await retrievePassages(service, [id(req.params.id)], query);
    res.json({
      passages: found?.passages ?? [],
      note: found?.note ?? null,
      prompt: found?.passages.length ? withLibrary(query, found.passages, found.guide) : query,
    });
  });
  router.post('/library/collections/:id/update', async (req, res) => {
    res.json(await service.startUpdate(id(req.params.id)));
  });
  router.post('/library/collections/:id/stop', (req, res) => {
    service.stopUpdate(id(req.params.id));
    res.json(service.get(id(req.params.id)));
  });
  router.post('/library/search', async (req, res) => {
    const b = req.body && typeof req.body === 'object' ? (req.body as Record<string, unknown>) : {};
    const query = typeof b.query === 'string' ? b.query : '';
    const collectionIds = Array.isArray(b.collectionIds) ? b.collectionIds.filter((x): x is string => typeof x === 'string') : undefined;
    const limit = typeof b.limit === 'number' ? b.limit : undefined;
    res.json(await service.search(query, { collectionIds, limit }));
  });
  router.get('/library/model', async (_req, res) => {
    res.setHeader('Cache-Control', 'no-store');
    res.json(await service.modelStatus());
  });
  router.post('/library/model/install', async (_req, res) => {
    service.installModel();
    res.json(await service.modelStatus());
  });

  return { router, service };
}

/** The user's top-level chat and code sessions as Library items (tool output and notices left out). */
function sessionSources(services: Services): SessionLike[] {
  return services.store.list().map((summary) => ({
    id: summary.id,
    title: summary.title,
    updatedAt: summary.updatedAt,
    text: () => {
      const session = services.store.get(summary.id);
      if (!session) return '';
      return session.messages
        .filter((m) => (m.role === 'user' || m.role === 'assistant') && typeof m.content === 'string' && m.content.trim())
        .map((m) => `${m.role === 'user' ? 'User' : 'Assistant'}: ${m.content.trim()}`)
        .join('\n\n');
    },
  }));
}
