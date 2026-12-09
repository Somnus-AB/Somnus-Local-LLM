import type { Router } from 'express';
import { createLiveController } from './live';
import { createReinforceRouter } from './router';
import { ReinforceService, type ReinforceServiceDeps } from './service';

/**
 * Reinforce entry point (SPEC-PHASE3.md §4, §9.1, §10.1).
 *
 * Wiring (src/server/app.ts):
 *   const reinforce = createReinforceService({
 *     dataDir: services.dataDir,
 *     sessions: services.store,
 *     runs: services.runs,
 *     getOllama: () => services.getOllama(),
 *     getSettings: () => services.getSettings(),
 *     broadcast: (event) => services.hub.broadcast(event),
 *     deleteSession: (id) => services.deleteSession(id),
 *   });
 *   app.use('/api', apiGuard, express.json(...), createApiRouter(services), reinforce.router, …);
 *   // on close, BEFORE services.close(): await reinforce.shutdown();
 *
 * The router's paths start with `/reinforce` (mounted under `/api`). Loading happens here: runs that were running
 * when the server stopped come back paused (LIVE runs via the live controller's `recover`). Every run carries a chat
 * thread (thread.ts) and is steered through the coordinator (coordinator.ts).
 */

export interface ReinforceServiceHandle {
  router: Router;
  /** Pauses active runs, stops the live controller, settles coordinator replies and flushes the store. Call before services.close(). */
  shutdown(): Promise<void>;
  service: ReinforceService;
}

export function createReinforceService(deps: ReinforceServiceDeps): ReinforceServiceHandle {
  const service = new ReinforceService(deps, createLiveController);
  service.load();
  const router = createReinforceRouter(service);
  return { router, shutdown: () => service.shutdown(), service };
}

export { ConfigRefusedError, ReinforceService, deriveRunTitle, normalizeRunTitle } from './service';
export type { ReinforceServiceDeps } from './service';
export {
  ReinforceEngine,
  RunBroadcaster,
  RunFailure,
  evalSessionId,
  runBranchName,
  type ReinforceEngineDeps,
  type ReinforceProcessControl,
  type ReinforceRunManager,
  type ReinforceSessionStore,
} from './engine';
export { ReinforceStore, initialLiveState, toRunSummary } from './store';
export { createReinforceRouter } from './router';
export {
  COORDINATOR_SCHEMA,
  STRUCTURAL_FIELDS,
  callCoordinator,
  coordinatorModelOf,
  detectRunKind,
  draftRun,
  evaluateConfigPatch,
  fieldAllowed,
  parseRewardStatements,
  type CoordinatorDecision,
  type DraftResult,
  type PatchEvaluation,
  type PatchMode,
} from './coordinator';
export {
  CONVERSATION_KEEP_MS,
  THREAD_MAX_ENTRIES,
  appendEvent,
  appendThreadEntry,
  changedConfigFields,
  consumeInstructions,
  describeConfigChanges,
  restoreInstructions,
  syncThread,
  trimThread,
  type ThreadSyncState,
} from './thread';
