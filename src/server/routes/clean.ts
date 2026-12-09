import express, { type Router } from 'express';
import { CLEAN_MAX_BYTES, type CleanExportFormat } from '../../shared/clean';
import { libraryService } from '../library/service';
import { CleanService } from '../documents/service';
import { HttpError } from '../security';
import type { Services } from '../services';

/**
 * Clean data REST, under /api. Upload: `POST /clean?name=<file name>` with the file as the raw body
 * (application/octet-stream). Export: `GET /clean/:id/export?format=csv|xlsx|json|txt&table=<n>`.
 */
export function createCleanRouter(services: Services): Router {
  const service = new CleanService(services.dataDir, libraryService);
  const router = express.Router();
  const id = (raw: unknown) => (typeof raw === 'string' ? raw : '');

  router.post('/clean', express.raw({ type: () => true, limit: CLEAN_MAX_BYTES }), async (req, res) => {
    const name = typeof req.query.name === 'string' ? req.query.name : '';
    if (!Buffer.isBuffer(req.body)) throw new HttpError(400, 'Send the file as the request body.');
    res.json(await service.clean(req.body, name));
  });
  router.get('/clean', async (_req, res) => {
    res.setHeader('Cache-Control', 'no-store');
    res.json(await service.list());
  });
  router.get('/clean/:id', async (req, res) => {
    res.setHeader('Cache-Control', 'no-store');
    res.json(await service.get(id(req.params.id)));
  });
  router.delete('/clean/:id', async (req, res) => {
    await service.remove(id(req.params.id));
    res.json({ ok: true });
  });
  router.get('/clean/:id/export', async (req, res) => {
    const format = String(req.query.format ?? '') as CleanExportFormat;
    if (!['csv', 'xlsx', 'json', 'txt'].includes(format)) throw new HttpError(400, 'Use format=csv, xlsx, json or txt.');
    const table = typeof req.query.table === 'string' && /^\d{1,4}$/.test(req.query.table) ? Number(req.query.table) : undefined;
    const out = await service.exportFile(id(req.params.id), format, table);
    res.setHeader('Content-Type', out.contentType);
    res.setHeader('Content-Disposition', `attachment; filename="${asciiName(out.fileName)}"; filename*=UTF-8''${encodeURIComponent(out.fileName)}`);
    res.setHeader('Cache-Control', 'no-store');
    res.send(out.body);
  });
  router.post('/clean/:id/library', async (req, res) => {
    const b = req.body && typeof req.body === 'object' ? (req.body as Record<string, unknown>) : {};
    res.json(
      await service.toLibrary(id(req.params.id), {
        collectionId: typeof b.collectionId === 'string' && b.collectionId ? b.collectionId : undefined,
        name: typeof b.name === 'string' ? b.name : undefined,
      }),
    );
  });
  return router;
}

function asciiName(s: string): string {
  return s.replace(/[^\x20-\x7e]/g, '_').replace(/["\\]/g, '_');
}
