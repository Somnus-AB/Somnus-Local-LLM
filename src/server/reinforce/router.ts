import express, { type Request, type Response, type Router } from 'express';
import { HttpError } from '../security';
import { ConfigRefusedError, type ReinforceService } from './service';
import { RUN_ID_RE } from './store';
import { THREAD_ENTRY_ID_RE } from './thread';

/**
 * Reinforce REST routes (SPEC-PHASE3.md §4.1, §9.1, §10.1). Paths are relative to the `/api` mount point, like
 * routes/api.ts: `app.use('/api', apiGuard, express.json(), createApiRouter(...), createReinforceRouter(...), …)`.
 *
 *   GET    /reinforce                       → ReinforceRunSummary[]
 *   POST   /reinforce                       { config, title?, start? } → ReinforceRun
 *   POST   /reinforce/draft                 DraftRunRequest { text, workspace?, kind? } → ReinforceRun (status 'draft')
 *   POST   /reinforce/suggest               { workspace, goal, model? } → ReinforceSuggestion
 *   POST   /reinforce/new-folder            { name?, goal? } → { path } (§20: a new empty folder <home>/Somnus Projects/<slug>,
 *                                           slug from the name or the goal's first words, "-2", "-3" … when taken)
 *   POST   /reinforce/live/test-feed        { feed, workspace } → LiveFeedTestResult
 *   GET    /reinforce/:id                   → ReinforceRun
 *   PATCH  /reinforce/:id                   { title?, config? } → ReinforceRun
 *                                           409 { error, refused: string[] } when fields may not change in this state
 *   DELETE /reinforce/:id                   → { ok: true }
 *   POST   /reinforce/:id/start|resume|pause|stop|force-stop → ReinforceRun (start on a finished run = START AGAIN)
 *   POST   /reinforce/:id/restore           { iteration } → ReinforceRun
 *   POST   /reinforce/:id/messages          RunMessageRequest { text } → ReinforceRun (coordinator reply follows via reinforce_updated)
 *   POST   /reinforce/:id/messages/:entryId/apply   → ReinforceRun (409 { error, refused } like PATCH)
 *   POST   /reinforce/:id/messages/:entryId/dismiss → ReinforceRun
 *   POST   /reinforce/:id/operator/stop     → ReinforceRun (aborts the running operator turn, never the run)
 *   POST   /reinforce/:id/environment/start|stop|restart|rebuild  { processId? } → ReinforceRun (rebuild = buildCommand + restart only where code changed, §14.2)
 *   GET    /reinforce/:id/environment/logs?processId&tail → { output }
 *   GET    /reinforce/:id/run-plan          → ProjectRunPlan (§20: detects how to run the project, stores run.runPlan)
 *   POST   /reinforce/:id/run-project       { mode?: 'auto'|'background'|'once', command? } → ProjectRunResult (§20: auto =
 *                                           background for a server (managed environment process "App"), once for a
 *                                           program that exits (120 s, output tail); static → the file URL; 409 while a
 *                                           GOAL run builds / evaluates or without a project folder)
 *   POST   /reinforce/:id/live/learn-now    → ReinforceRun
 *   POST   /reinforce/:id/live/promote      { version } → ReinforceRun
 *   POST   /reinforce/:id/live/rollback     { version } → ReinforceRun
 *   POST   /reinforce/:id/live/approve-reward → ReinforceRun
 *   POST   /reinforce/:id/live/reset-budget → { ok, detail } (env_client.reset() wipes the paper account to live.budgetCash
 *                                           or the environment default; the engine's when the run is active)
 *   PATCH  /reinforce/:id/live/rules        { rewardRules } → ReinforceRun
 *   POST   /reinforce/:id/live/base/:proposalId { decision: 'approve' | 'reject' } → ReinforceRun (§19: approve applies the
 *                                           proposed base change and logs it; 404 unknown, 409 already decided, 400 a
 *                                           suggestion in words or a bad decision)
 *   GET    /reinforce/:id/live/steps?offset&limit → LiveStepsPage
 *   GET    /reinforce/:id/live/reward-source → { files: LiveRewardSourceFile[] }
 */

export const STEPS_PAGE_DEFAULT = 100;
export const STEPS_PAGE_MAX = 1000;
export const ENVIRONMENT_LOG_TAIL_DEFAULT = 200;
export const ENVIRONMENT_LOG_TAIL_MAX = 5000;

function runId(req: Request): string {
  const raw = req.params.id;
  if (typeof raw !== 'string' || !RUN_ID_RE.test(raw)) throw new HttpError(404, 'Run not found.');
  return raw;
}

function entryId(req: Request): string {
  const raw = req.params.entryId;
  if (typeof raw !== 'string' || !THREAD_ENTRY_ID_RE.test(raw)) throw new HttpError(404, 'Message not found.');
  return raw;
}

/** §19 base proposal ids ("bp_…"). */
const PROPOSAL_ID_RE = /^[A-Za-z0-9_-]{1,64}$/;

function proposalId(req: Request): string {
  const raw = req.params.proposalId;
  if (typeof raw !== 'string' || !PROPOSAL_ID_RE.test(raw)) throw new HttpError(404, 'Proposal not found.');
  return raw;
}

function queryInt(value: unknown, field: string, min: number, max: number, fallback: number): number {
  const raw = Array.isArray(value) ? value[0] : value;
  if (raw === undefined || raw === '') return fallback;
  if (typeof raw !== 'string' || !/^\d+$/.test(raw.trim())) throw new HttpError(400, `${field} must be a whole number.`);
  const n = Number(raw.trim());
  if (!Number.isSafeInteger(n) || n < min || n > max) throw new HttpError(400, `${field} must be between ${min} and ${max}.`);
  return n;
}

/** Sends the result; config changes refused in the run's state become 409 `{ error, refused }`. */
async function sendWithRefusals(res: Response, work: () => Promise<unknown>): Promise<void> {
  try {
    res.json(await work());
  } catch (err) {
    if (err instanceof ConfigRefusedError) {
      res.status(409).json({ error: err.message, refused: err.refused });
      return;
    }
    throw err;
  }
}

export function createReinforceRouter(service: ReinforceService): Router {
  const router = express.Router();

  router.get('/reinforce', (_req, res) => {
    res.json(service.list());
  });

  router.post('/reinforce', async (req, res) => {
    res.json(await service.create(req.body));
  });

  router.post('/reinforce/draft', async (req, res) => {
    res.json(await service.draft(req.body));
  });

  router.post('/reinforce/suggest', async (req, res) => {
    res.json(await service.suggest(req.body));
  });

  router.post('/reinforce/new-folder', async (req, res) => {
    res.json(await service.newFolder(req.body));
  });

  router.post('/reinforce/live/test-feed', async (req, res) => {
    res.json(await service.testFeed(req.body));
  });

  router.get('/reinforce/:id', (req, res) => {
    res.json(service.get(runId(req)));
  });

  router.patch('/reinforce/:id', (req, res) => sendWithRefusals(res, () => service.update(runId(req), req.body)));

  router.delete('/reinforce/:id', async (req, res) => {
    await service.remove(runId(req));
    res.json({ ok: true });
  });

  router.post('/reinforce/:id/start', async (req, res) => {
    res.json(await service.start(runId(req)));
  });

  router.post('/reinforce/:id/resume', async (req, res) => {
    res.json(await service.resume(runId(req)));
  });

  router.post('/reinforce/:id/pause', async (req, res) => {
    res.json(await service.pause(runId(req)));
  });

  router.post('/reinforce/:id/stop', async (req, res) => {
    res.json(await service.stop(runId(req)));
  });

  router.post('/reinforce/:id/force-stop', async (req, res) => {
    res.json(await service.forceStop(runId(req)));
  });

  router.post('/reinforce/:id/restore', async (req, res) => {
    res.json(await service.restore(runId(req), req.body));
  });

  router.post('/reinforce/:id/messages', async (req, res) => {
    res.json(await service.postMessage(runId(req), req.body));
  });

  router.post('/reinforce/:id/operator/stop', (req, res) => {
    res.json(service.stopOperator(runId(req)));
  });

  router.get('/reinforce/:id/environment/logs', (req, res) => {
    const id = runId(req);
    const raw = Array.isArray(req.query.processId) ? req.query.processId[0] : req.query.processId;
    const tail = queryInt(req.query.tail, 'tail', 1, ENVIRONMENT_LOG_TAIL_MAX, ENVIRONMENT_LOG_TAIL_DEFAULT);
    res.json(service.environmentLogs(id, raw, tail));
  });

  router.get('/reinforce/:id/run-plan', async (req, res) => {
    res.json(await service.runPlan(runId(req)));
  });

  router.post('/reinforce/:id/run-project', async (req, res) => {
    res.json(await service.runProject(runId(req), req.body));
  });

  router.post('/reinforce/:id/environment/:action', async (req, res) => {
    const action = typeof req.params.action === 'string' ? req.params.action : '';
    res.json(await service.environmentAction(runId(req), action, req.body));
  });

  router.post('/reinforce/:id/messages/:entryId/apply', (req, res) =>
    sendWithRefusals(res, () => service.applyProposal(runId(req), entryId(req))),
  );

  router.post('/reinforce/:id/messages/:entryId/dismiss', (req, res) => {
    res.json(service.dismissProposal(runId(req), entryId(req)));
  });

  router.post('/reinforce/:id/live/learn-now', async (req, res) => {
    res.json(await service.learnNow(runId(req)));
  });

  router.post('/reinforce/:id/live/promote', async (req, res) => {
    res.json(await service.promote(runId(req), req.body));
  });

  router.post('/reinforce/:id/live/rollback', async (req, res) => {
    res.json(await service.rollback(runId(req), req.body));
  });

  router.post('/reinforce/:id/live/approve-reward', async (req, res) => {
    res.json(await service.approveReward(runId(req)));
  });

  router.post('/reinforce/:id/live/reset-budget', async (req, res) => {
    res.json(await service.resetBudget(runId(req)));
  });

  router.patch('/reinforce/:id/live/rules', async (req, res) => {
    res.json(await service.updateRules(runId(req), req.body));
  });

  router.post('/reinforce/:id/live/base/:proposalId', async (req, res) => {
    res.json(await service.decideBaseProposal(runId(req), proposalId(req), req.body));
  });

  router.get('/reinforce/:id/live/steps', async (req, res) => {
    const id = runId(req);
    const offset = queryInt(req.query.offset, 'offset', 0, Number.MAX_SAFE_INTEGER, 0);
    const limit = queryInt(req.query.limit, 'limit', 1, STEPS_PAGE_MAX, STEPS_PAGE_DEFAULT);
    res.json(await service.steps(id, offset, limit));
  });

  router.get('/reinforce/:id/live/reward-source', async (req, res) => {
    res.json(await service.rewardSource(runId(req)));
  });

  return router;
}
