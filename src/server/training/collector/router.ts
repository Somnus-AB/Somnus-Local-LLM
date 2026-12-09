import express, { type Router } from 'express';
import type { DataCollector } from '../../../shared/collector';

/**
 * REST for data collectors (src/shared/collector.ts). Paths are relative: the training service mounts this router at
 * `/training/collectors` inside its `/api` router, so the public prefix is `/api/training/collectors`. Needs the JSON
 * body parser and the API error handler of the parent app (HttpError → `{ error }`).
 */

export interface CollectorApi {
  list(): DataCollector[];
  require(id: string): DataCollector;
  create(body: unknown): Promise<DataCollector>;
  update(id: string, body: unknown): Promise<DataCollector>;
  approve(id: string, body: unknown): Promise<DataCollector>;
  runNow(id: string): Promise<DataCollector>;
  stop(id: string): Promise<DataCollector>;
  revise(id: string, body: unknown): Promise<DataCollector>;
  delete(id: string): Promise<void>;
}

export function createCollectorRouter(api: CollectorApi): Router {
  const router = express.Router();

  router.get('/', (_req, res) => {
    res.json(api.list());
  });

  router.post('/', async (req, res) => {
    res.json(await api.create(req.body));
  });

  router.get('/:id', (req, res) => {
    res.json(api.require(req.params.id));
  });

  router.patch('/:id', async (req, res) => {
    res.json(await api.update(req.params.id, req.body));
  });

  router.post('/:id/approve', async (req, res) => {
    res.json(await api.approve(req.params.id, req.body));
  });

  router.post('/:id/run', async (req, res) => {
    res.json(await api.runNow(req.params.id));
  });

  router.post('/:id/stop', async (req, res) => {
    res.json(await api.stop(req.params.id));
  });

  router.post('/:id/revise', async (req, res) => {
    res.json(await api.revise(req.params.id, req.body));
  });

  router.delete('/:id', async (req, res) => {
    await api.delete(req.params.id);
    res.json({ ok: true });
  });

  return router;
}
