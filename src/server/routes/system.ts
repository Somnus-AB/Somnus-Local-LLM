import express, { type Router } from 'express';
import { isModelName, registrySize } from '../ollama/pull';
import { HttpError } from '../security';
import { Installs } from '../system/installs';
import { fitForSize, gatherSystemProfile, MODEL_GB } from '../system/profile';
import type { Services } from '../services';

/**
 * "This PC": what this computer can run well, and getting Ollama and models onto it. Every download here starts from
 * the user's click on the page. Mounted under /api with the other routers.
 */
export function createSystemRouter(services: Services): Router {
  const router = express.Router();
  const installs = new Installs({
    ollamaUrl: () => services.getSettings().ollamaUrl,
    onModelsChanged: () => void services.listModels(true).catch(() => {}),
  });

  router.get('/system/profile', async (_req, res) => {
    res.setHeader('Cache-Control', 'no-store');
    res.json(
      await gatherSystemProfile({
        dataDir: services.dataDir,
        ollamaStatus: () => services.getOllamaStatus(),
        listModels: () => services.listModels(false),
      }),
    );
  });

  router.get('/system/installs', (_req, res) => {
    res.setHeader('Cache-Control', 'no-store');
    res.json(installs.status());
  });

  /** Size and fit of any model on ollama.com/library, before downloading it. */
  router.get('/system/models/lookup', async (req, res) => {
    const name = typeof req.query.name === 'string' ? req.query.name.trim().toLowerCase() : '';
    if (!isModelName(name)) throw new HttpError(400, 'Type a model name like qwen3:8b or gemma3.');
    let bytes: number | null;
    try {
      bytes = await registrySize(name);
    } catch (err) {
      throw new HttpError(502, `Could not reach ollama.com to check the model: ${err instanceof Error ? err.message : String(err)}`);
    }
    if (bytes === null) throw new HttpError(404, `ollama.com has no model called "${name}". Check the name and tag on ollama.com/library.`);
    const sizeGb = Math.round((bytes / MODEL_GB) * 10) / 10;
    res.json({ name, sizeGb, fit: await fitForSize(sizeGb) });
  });

  router.post('/system/models/pull', (req, res) => {
    const name = typeof req.body?.name === 'string' ? req.body.name.trim().toLowerCase() : '';
    try {
      installs.startModelPull(name);
    } catch (err) {
      throw new HttpError(400, err instanceof Error ? err.message : String(err));
    }
    res.json(installs.status());
  });

  router.post('/system/ollama/install', (_req, res) => {
    installs.startOllamaInstall();
    res.json(installs.status());
  });

  return router;
}
