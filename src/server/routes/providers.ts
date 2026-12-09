import express, { type Router } from 'express';
import { providerModelName, type ProviderInput } from '../../shared/providers';
import { fetchProviderModels } from '../providers/adapters';
import { HttpError, errorMessage } from '../security';
import type { Services } from '../services';

/**
 * Cloud model providers (Settings → Cloud models), under /api. Keys go in, never out: responses carry only
 * `hasKey`/`keyHint`.
 */
export function createProvidersRouter(services: Services): Router {
  const router = express.Router();
  const store = services.providers;
  const body = (raw: unknown): ProviderInput => (raw && typeof raw === 'object' ? (raw as ProviderInput) : {});
  const id = (raw: unknown) => (typeof raw === 'string' ? raw : '');

  router.get('/providers', (_req, res) => {
    res.setHeader('Cache-Control', 'no-store');
    res.json(store.list());
  });
  router.post('/providers', async (req, res) => {
    res.json(await store.save(body(req.body)));
  });
  router.put('/providers/:id', async (req, res) => {
    res.json(await store.save(body(req.body), id(req.params.id)));
  });
  router.delete('/providers/:id', (req, res) => {
    store.remove(id(req.params.id));
    res.json({ ok: true });
  });
  /** Asks the service which models the key can use (does not save them). */
  router.post('/providers/:id/models', async (req, res) => {
    const p = store.get(id(req.params.id));
    if (!p) throw new HttpError(404, 'That provider does not exist.');
    try {
      const models = await fetchProviderModels(p, await store.key(p.id), AbortSignal.timeout(20_000));
      res.json({ models });
    } catch (err) {
      throw new HttpError(502, errorMessage(err));
    }
  });
  /** Sends one tiny message to the first model, to prove the key, URL and model name work. */
  router.post('/providers/:id/test', async (req, res) => {
    const p = store.get(id(req.params.id));
    if (!p) throw new HttpError(404, 'That provider does not exist.');
    const model = p.models[0];
    if (!model) throw new HttpError(400, 'Add at least one model name first (or click "Load models").');
    const started = Date.now();
    try {
      const r = await services.getOllama().chat(
        { model: providerModelName(p.id, model), messages: [{ role: 'user', content: 'Reply with the single word OK.' }], options: { num_predict: 16 } },
        AbortSignal.timeout(60_000),
      );
      res.json({ ok: true, message: `${model} answered "${r.content.trim().slice(0, 40)}" in ${((Date.now() - started) / 1000).toFixed(1)} s.` });
    } catch (err) {
      res.json({ ok: false, message: errorMessage(err) });
    }
  });
  return router;
}
