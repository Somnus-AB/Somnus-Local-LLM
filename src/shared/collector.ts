/**
 * Data collectors (SPEC-PHASE3.md §10.2): "describe the data you want" → a plan of sources → an agent-built collector
 * program that fetches the data politely → new raw items converted into training examples → re-run on a schedule to
 * find new data. Shared by server and web UI.
 */

export type CollectorSourceKind = 'huggingface' | 'website' | 'api' | 'rss' | 'synthetic' | 'local_folder';

export interface CollectorPlanSource {
  id: string;
  kind: CollectorSourceKind;
  /** HF repo id, URL, API endpoint, feed URL, topic (synthetic) or folder path */
  target: string;
  why: string;
  estimatedItems: number | null;
  approved: boolean;
}

export interface CollectorPlan {
  summary: string;
  sources: CollectorPlanSource[];
  /** how raw items become training examples, e.g. "question + accepted answer → chat pair" */
  exampleFormat: string;
  /** terms-of-service, rate-limit, licensing and quality notes */
  risks: string[];
}

export type CollectorStatus =
  | 'planning'
  | 'awaiting_approval'
  | 'building'
  | 'running'
  | 'converting'
  | 'idle'
  | 'failed'
  | 'stopped';

export interface CollectorRun {
  id: string;
  trigger: 'build' | 'manual' | 'schedule';
  startedAt: number;
  endedAt: number | null;
  status: 'running' | 'converting' | 'completed' | 'failed' | 'stopped';
  newItems: number;
  newExamples: number;
  duplicates: number;
  errors: string[];
  /** last ~100 lines */
  logTail: string;
}

export interface DataCollector {
  id: string;
  datasetId: string;
  /** what the user asked for */
  description: string;
  status: CollectorStatus;
  statusDetail: string | null;
  plan: CollectorPlan | null;
  /** optional starting URLs given by the user */
  urls: string[];
  /** <dataDir>/training/datasets/<datasetId>/collector */
  folder: string;
  runtime: 'python' | 'node';
  /** e.g. "collector.py" (null until built) */
  entrypoint: string | null;
  builderModel: string;
  teacherModel: string;
  /** hidden code session that built / revises the collector */
  sessionId: string | null;
  schedule: { everyHours: number | null; nextRunAt: number | null };
  maxItemsPerRun: number;
  /** chat pairs generated per raw item (default 2) */
  pairsPerItem: number;
  /** newest last, ≤ 50 */
  runs: CollectorRun[];
  totalItems: number;
  totalExamples: number;
  createdAt: number;
  updatedAt: number;
  error: string | null;
}

// ───────── REST (prefix /api/training/collectors) ─────────
//   GET    /                 → DataCollector[]
//   POST   /                 CreateCollectorRequest → DataCollector (status 'planning'; plan arrives via collector_updated)
//   GET    /:id              → DataCollector
//   PATCH  /:id              UpdateCollectorRequest → DataCollector
//   POST   /:id/approve      ApproveCollectorRequest → DataCollector (→ 'building')
//   POST   /:id/run          → DataCollector
//   POST   /:id/stop         → DataCollector
//   POST   /:id/revise       ReviseCollectorRequest → DataCollector (the builder updates the program, then a test run)
//   DELETE /:id              → { ok: true } (keeps the dataset and its examples)

export interface CreateCollectorRequest {
  description: string;
  /** existing dataset, or a new one is created */
  datasetId?: string | null;
  datasetName?: string | null;
  datasetKind?: 'chat' | 'preference';
  urls?: string[];
  runtime?: 'python' | 'node';
  builderModel?: string | null;
  teacherModel?: string | null;
  everyHours?: number | null;
  maxItemsPerRun?: number;
}

export interface UpdateCollectorRequest {
  description?: string;
  everyHours?: number | null;
  maxItemsPerRun?: number;
  pairsPerItem?: number;
  builderModel?: string;
  teacherModel?: string;
  urls?: string[];
}

export interface ApproveCollectorRequest {
  approvedSourceIds: string[];
}

export interface ReviseCollectorRequest {
  instruction: string;
}
