import fsp from 'node:fs/promises';
import path from 'node:path';
import express, { type Router } from 'express';
import type { Services } from '../services';

/**
 * Saved data overview (the "Saved data" page), under /api: how much space each kind of data uses in the data folder.
 * Deleting goes through each feature's own endpoints (sessions, library, clean, knowledge), which know what else to tidy.
 */

export interface StorageArea {
  key: string;
  label: string;
  description: string;
  bytes: number;
  files: number;
  /** The walk stopped early (very many files); bytes/files are at least this much */
  partial: boolean;
}

const AREAS: Record<string, { label: string; description: string }> = {
  sessions: { label: 'Chats and Code sessions', description: 'Every message, tool call and result.' },
  images: { label: 'Images', description: 'Pictures attached to messages and screenshots from the browser tool.' },
  library: { label: 'Library (RAG) indexes', description: 'Text pieces and vectors of your collections.' },
  clean: { label: 'Cleaned files', description: 'Results from Clean data (the original files are not kept).' },
  knowledge: { label: 'Memory', description: 'Knowledge cards the models learned or you wrote, and the inbox.' },
  learnings: { label: 'Learnings', description: 'Notes Reinforce runs keep between rounds.' },
  skills: { label: 'Skills', description: 'Skill instructions the models can use.' },
  reinforce: { label: 'Reinforce runs', description: 'Projects, scores and history of Reinforce runs.' },
  'reinforce-live': { label: 'Reinforce LIVE data', description: 'Recorded observations of LIVE runs (can grow large).' },
  training: { label: 'Training', description: 'Datasets, training jobs, the Python environment and trained models.' },
  backups: { label: 'Backups', description: 'Copies Somnus made before changing or removing data.' },
};

const MAX_FILES = 200_000;

async function measure(dir: string): Promise<{ bytes: number; files: number; partial: boolean }> {
  let bytes = 0;
  let files = 0;
  const stack = [dir];
  while (stack.length) {
    const d = stack.pop()!;
    let entries;
    try {
      entries = await fsp.readdir(d, { withFileTypes: true });
    } catch {
      continue;
    }
    for (const e of entries) {
      const full = path.join(d, e.name);
      if (e.isDirectory()) stack.push(full);
      else if (e.isFile()) {
        try {
          bytes += (await fsp.stat(full)).size;
        } catch {
          /* gone */
        }
        if (++files >= MAX_FILES) return { bytes, files, partial: true };
      }
    }
  }
  return { bytes, files, partial: false };
}

export function createDataRouter(services: Services): Router {
  const router = express.Router();
  router.get('/data/storage', async (_req, res) => {
    res.setHeader('Cache-Control', 'no-store');
    let entries: string[] = [];
    try {
      entries = (await fsp.readdir(services.dataDir, { withFileTypes: true })).filter((e) => e.isDirectory()).map((e) => e.name);
    } catch {
      entries = [];
    }
    const areas: StorageArea[] = [];
    for (const name of entries) {
      const m = await measure(path.join(services.dataDir, name));
      const known = AREAS[name];
      areas.push({ key: name, label: known?.label ?? name, description: known?.description ?? '', ...m });
    }
    areas.sort((a, b) => b.bytes - a.bytes);
    res.json({ dataDir: services.dataDir, areas });
  });
  return router;
}
