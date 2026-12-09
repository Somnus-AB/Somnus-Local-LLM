import { createCollectorRouter } from './router';
import { CollectorManager } from './service';
import type { CollectorDeps, CollectorService } from './types';

/**
 * Data collectors (SPEC-PHASE3.md §10.2) — "describe the data you want".
 *
 * Wiring (S-train-finish, inside createTrainingService):
 *   const collectors = createCollectorService({
 *     getOllama, getSettings, broadcast, dataDir: () => deps.dataDir,
 *     runs: services.runs,                              // RunManager: runAndWait / abort / forceStop
 *     createChildSession: (o) => …,                     // hidden code session, origin { kind: 'collector', collectorId, datasetId },
 *                                                       // workspace o.workspace, settings.model o.model
 *     datasets: { get, create, appendExamples, exampleHashes },   // DatasetStore
 *     hfSearchDatasets: (q, limit) => hf.searchDatasets(q, limit),
 *   });
 *   trainingRouter.use('/training/collectors', collectors.router);   // → /api/training/collectors
 *   collectors.recover();                                  // after creation (re-arms schedules)
 *   await collectors.shutdown();                           // with the training service
 */

export type { CollectorDeps, CollectorDatasets, CollectorOptions, CollectorService, CommandSpec } from './types';
export type { CollectorApi } from './router';
export { createCollectorRouter } from './router';
export { CollectorManager, datasetNameFrom } from './service';
export { USER_AGENT, parseCollectorLine } from './runtime';
export { itemId } from './items';

export interface CollectorServiceHandle extends CollectorService {
  manager: CollectorManager;
}

export function createCollectorService(deps: CollectorDeps): CollectorServiceHandle {
  const manager = new CollectorManager(deps);
  return {
    router: createCollectorRouter(manager),
    manager,
    list: () => manager.list(),
    shutdown: () => manager.shutdown(),
    recover: () => manager.recover(),
  };
}
