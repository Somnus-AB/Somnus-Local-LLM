import express, { type Request, type Router } from 'express';
import type { CompareResult } from '../../shared/protocol';
import { OllamaError, type OllamaClient } from '../ollama/types';
import { HttpError, errorMessage } from '../security';
import type { BaseModelCatalogService } from './baseModels';
import { scanClaudeProjects } from './claudeImport';
import { examplePrompt, exampleResponse, type DatasetBuildDeps, type DatasetStore } from './datasets';
import type { EnvManager, SetupDevice } from './env';
import { runCompare, type EvalItem } from './evaluate';
import { HfError, isValidRepoId, type HfClient } from './hf';
import type { JobManager } from './jobs';
import { TRAINING_ID_RE, isAbortError, isPlainObject, seededShuffle } from './util';

/**
 * REST for Train (SPEC-PHASE3.md §5.1, §9.2). Every path starts with `/training`, so the router is mounted under
 * `/api` behind the security guard and JSON body parser, like the main API router.
 */

export interface TrainingRouterDeps {
  env: EnvManager;
  datasets: DatasetStore;
  jobs: JobManager;
  hf: HfClient;
  catalog: BaseModelCatalogService;
  buildDeps: DatasetBuildDeps;
  getOllama(): OllamaClient;
  /** refresh a stale environment status in the background on GET /env */
  autoEnvProbe: boolean;
  /** data collectors REST (SPEC-PHASE3 §10.2), mounted at /training/collectors */
  collectors?: Router | null;
}

function queryString(v: unknown): string {
  if (typeof v === 'string') return v;
  if (Array.isArray(v) && typeof v[0] === 'string') return v[0];
  return '';
}

function hfError(err: unknown): HttpError {
  if (err instanceof HttpError) return err;
  if (err instanceof HfError) {
    const status = err.status === 404 ? 404 : err.status === 401 || err.status === 403 ? 403 : err.status === 400 ? 400 : 502;
    return new HttpError(status, err.message);
  }
  return new HttpError(502, `Hugging Face request failed: ${errorMessage(err)}`);
}

function ollamaError(err: unknown): HttpError {
  if (err instanceof HttpError) return err;
  if (err instanceof OllamaError || (err instanceof Error && err.name === 'OllamaError')) {
    const code = (err as OllamaError).code;
    return new HttpError(code === 'unreachable' ? 503 : code === 'model_not_found' ? 404 : 502, (err as Error).message);
  }
  return new HttpError(500, errorMessage(err));
}

/** Aborts when the client disconnects before the response was sent. */
function requestSignal(req: Request, res: express.Response): AbortSignal {
  const controller = new AbortController();
  res.on('close', () => {
    if (!res.writableEnded) controller.abort();
  });
  req.on('aborted', () => controller.abort());
  return controller.signal;
}

export function createTrainingRouter(deps: TrainingRouterDeps): Router {
  const router = express.Router();
  const datasetId = (raw: unknown): string => {
    if (typeof raw !== 'string' || !TRAINING_ID_RE.test(raw) || !raw.startsWith('ds_') || !deps.datasets.has(raw)) {
      throw new HttpError(404, 'Dataset not found.');
    }
    return raw;
  };
  const jobId = (raw: unknown): string => {
    if (typeof raw !== 'string' || !TRAINING_ID_RE.test(raw) || !raw.startsWith('job_') || !deps.jobs.get(raw)) {
      throw new HttpError(404, 'Training job not found.');
    }
    return raw;
  };
  const body = (req: Request): Record<string, unknown> => {
    if (!isPlainObject(req.body)) throw new HttpError(400, 'Request body must be a JSON object.');
    return req.body;
  };

  // ───────── environment ─────────

  router.get('/training/env', (_req, res) => {
    if (deps.autoEnvProbe && deps.env.isStale()) void deps.env.refresh().catch(() => {});
    res.json(deps.env.status());
  });

  router.post('/training/env/refresh', async (_req, res) => {
    res.json(await deps.env.refresh());
  });

  router.post('/training/env/setup', (req, res) => {
    const device = isPlainObject(req.body) ? req.body.device : undefined;
    if (device !== undefined && device !== 'auto' && device !== 'gpu' && device !== 'cpu') {
      throw new HttpError(400, '"device" must be "auto", "gpu" or "cpu".');
    }
    res.json(deps.env.startSetup((device as SetupDevice | undefined) ?? 'auto'));
  });

  // ───────── datasets ─────────

  /** Claude Code projects with transcripts under ~/.claude/projects (the `claude` dataset source). */
  router.get('/training/claude/projects', async (_req, res) => {
    res.json(await scanClaudeProjects(deps.buildDeps.claudeProjectsRoot));
  });

  router.get('/training/datasets', (_req, res) => {
    res.json(deps.datasets.list());
  });

  router.post('/training/datasets', async (req, res) => {
    res.json(await deps.datasets.create(body(req)));
  });

  router.get('/training/datasets/:id', (req, res) => {
    res.json(deps.datasets.require(datasetId(req.params.id)));
  });

  router.delete('/training/datasets/:id', async (req, res) => {
    await deps.datasets.delete(datasetId(req.params.id));
    res.json({ ok: true });
  });

  router.post('/training/datasets/:id/sources', async (req, res) => {
    const id = datasetId(req.params.id);
    res.json(await deps.datasets.addSource(id, body(req).source, deps.buildDeps));
  });

  router.get('/training/datasets/:id/examples', async (req, res) => {
    const id = datasetId(req.params.id);
    const offset = Number(queryString(req.query.offset) || 0);
    const limit = Number(queryString(req.query.limit) || 50);
    res.json(await deps.datasets.page(id, Number.isFinite(offset) ? offset : 0, Number.isFinite(limit) ? limit : 50));
  });

  router.post('/training/datasets/:id/examples', async (req, res) => {
    const id = datasetId(req.params.id);
    res.json(await deps.datasets.addExamples(id, body(req).examples));
  });

  router.delete('/training/datasets/:id/examples/:index', async (req, res) => {
    const id = datasetId(req.params.id);
    const index = Number(req.params.index);
    if (!Number.isInteger(index) || index < 0) throw new HttpError(404, 'Example not found.');
    res.json(await deps.datasets.deleteExample(id, index));
  });

  router.post(
    '/training/datasets/:id/upload',
    express.text({ type: ['text/*', 'application/x-ndjson', 'application/jsonl', 'application/x-jsonlines', 'application/octet-stream'], limit: '200mb' }),
    async (req, res) => {
      const id = datasetId(req.params.id);
      let text: string | null = null;
      let filename = queryString(req.query.filename);
      if (typeof req.body === 'string') text = req.body;
      else if (isPlainObject(req.body) && typeof req.body.text === 'string') {
        text = req.body.text;
        if (!filename && typeof req.body.filename === 'string') filename = req.body.filename;
      }
      if (text === null) throw new HttpError(400, 'Send the JSONL file as a text/plain request body.');
      res.json(await deps.datasets.importJsonl(id, text, filename || 'upload.jsonl'));
    },
  );

  // ───────── Hugging Face ─────────

  router.get('/training/hf/datasets', async (req, res) => {
    try {
      res.json(await deps.hf.searchDatasets(queryString(req.query.q), 20, requestSignal(req, res)));
    } catch (err) {
      if (isAbortError(err)) return;
      throw hfError(err);
    }
  });

  const datasetInfo = async (repo: string, req: Request, res: express.Response) => {
    if (!isValidRepoId(repo)) throw new HttpError(400, `"${repo}" is not a valid Hugging Face dataset id.`);
    try {
      res.json(
        await deps.hf.datasetInfo(repo, requestSignal(req, res), {
          config: queryString(req.query.config) || null,
          split: queryString(req.query.split) || null,
        }),
      );
    } catch (err) {
      if (isAbortError(err)) return;
      throw hfError(err);
    }
  };
  router.get('/training/hf/datasets/:owner/:name/info', (req, res) => datasetInfo(`${req.params.owner}/${req.params.name}`, req, res));
  router.get('/training/hf/datasets/:repo/info', (req, res) => datasetInfo(String(req.params.repo), req, res));

  router.get('/training/hf/models', async (req, res) => {
    try {
      res.json(await deps.hf.searchModels(queryString(req.query.q), 30, requestSignal(req, res)));
    } catch (err) {
      if (isAbortError(err)) return;
      throw hfError(err);
    }
  });

  router.get('/training/base-models', async (req, res) => {
    const refresh = queryString(req.query.refresh);
    res.json(await deps.catalog.catalog({ refresh: refresh === '1' || refresh === 'true' }));
  });

  // ───────── jobs ─────────

  router.get('/training/jobs', (_req, res) => {
    res.json(deps.jobs.list());
  });

  router.post('/training/jobs', async (req, res) => {
    const b = body(req);
    if (!isPlainObject(b.config)) throw new HttpError(400, '"config" is required.');
    res.json(await deps.jobs.create(b.config));
  });

  router.get('/training/jobs/:id', (req, res) => {
    res.json(deps.jobs.require(jobId(req.params.id)));
  });

  router.post('/training/jobs/:id/stop', async (req, res) => {
    res.json(await deps.jobs.stop(jobId(req.params.id)));
  });

  /** Continues a stopped/failed LoRA job from its last checkpoint (only on an explicit request — never automatic). */
  router.post('/training/jobs/:id/resume', async (req, res) => {
    res.json(await deps.jobs.resume(jobId(req.params.id)));
  });

  router.delete('/training/jobs/:id', async (req, res) => {
    await deps.jobs.delete(jobId(req.params.id));
    res.json({ ok: true });
  });

  router.get('/training/jobs/:id/samples', async (req, res) => {
    const id = jobId(req.params.id);
    const raw = queryString(req.query.round);
    const round = raw === '' ? null : Number(raw);
    if (round !== null && (!Number.isInteger(round) || round < 0)) throw new HttpError(400, '"round" must be a round number.');
    res.json(await deps.jobs.samples(id, round));
  });

  // ───────── compare ─────────

  router.post('/training/compare', async (req, res) => {
    const b = body(req);
    const models = Array.isArray(b.models) ? [...new Set(b.models.filter((m): m is string => typeof m === 'string' && !!m.trim()).map((m) => m.trim()))] : [];
    if (models.length === 0) throw new HttpError(400, 'Choose at least one model to compare.');
    if (models.length > 4) throw new HttpError(400, 'Compare at most 4 models at once.');
    const items: EvalItem[] = [];
    if (Array.isArray(b.prompts)) {
      for (const p of b.prompts) if (typeof p === 'string' && p.trim()) items.push({ prompt: p.trim().slice(0, 8000), reference: null, rubric: null });
    }
    if (typeof b.evalDatasetId === 'string' && b.evalDatasetId) {
      const examples = await deps.datasets.readAll(datasetId(b.evalDatasetId));
      for (const ex of seededShuffle(examples, 3).slice(0, 10)) {
        const prompt = examplePrompt(ex);
        if (prompt) items.push({ prompt, reference: exampleResponse(ex), rubric: null });
      }
    }
    if (items.length === 0) throw new HttpError(400, 'Add prompts or choose an evaluation dataset.');
    if (items.length > 20) throw new HttpError(400, 'Compare at most 20 prompts at once.');
    let judgeModel: string | null = null;
    if (typeof b.judgeModel === 'string' && b.judgeModel.trim()) judgeModel = b.judgeModel.trim();
    else if (b.judgeModel === undefined) {
      const teachers = await deps.catalog.suggestTeachers().catch(() => [] as string[]);
      judgeModel = teachers.find((t) => !t.endsWith(':cloud')) ?? null;
    }
    const signal = requestSignal(req, res);
    let results: CompareResult[];
    try {
      results = await runCompare({ ollama: deps.getOllama(), models, items, judgeModel, signal });
    } catch (err) {
      if (signal.aborted || isAbortError(err)) return;
      throw ollamaError(err);
    }
    res.json(results);
  });

  // ───────── data collectors ─────────

  if (deps.collectors) router.use('/training/collectors', deps.collectors);

  return router;
}
