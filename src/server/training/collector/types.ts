import type { Router } from 'express';
import type { DataCollector } from '../../../shared/collector';
import type {
  ChatExample,
  CreateDatasetRequest,
  DatasetInfo,
  DatasetSource,
  GlobalSettings,
  HfDatasetHit,
  PermissionMode,
  PreferenceExample,
  ServerEvent,
  Session,
} from '../../../shared/protocol';
import type { RunInput, RunOutcome } from '../../agent/types';
import type { OllamaClient } from '../../ollama/types';

/** Types of the data collector backend (SPEC-PHASE3.md §10.2). */

/** How to start an interpreter: `file ...args <script> ...scriptArgs` with extra environment variables. */
export interface CommandSpec {
  file: string;
  args: string[];
  env: Record<string, string>;
  /** e.g. "Python 3.12.4", "Node 24.1.0", "Python (.venv)" */
  description: string;
}

/** Dataset access the collector needs (implemented by the training service from DatasetStore). */
export interface CollectorDatasets {
  get(id: string): DatasetInfo | undefined;
  create(req: CreateDatasetRequest): Promise<DatasetInfo>;
  /** Appends valid, non-duplicate examples (same exampleHash as datasets.ts) and records `source` once. */
  appendExamples(id: string, examples: (ChatExample | PreferenceExample)[], source: DatasetSource): Promise<DatasetInfo>;
  /** datasets.ts exampleHash() of every example already in the dataset. */
  exampleHashes(id: string): Promise<Set<string>>;
}

/** Optional tuning knobs and test seams. Defaults are the production values. */
export interface CollectorOptions {
  /** milliseconds in one schedule "hour" (default 3 600 000) */
  hourMs?: number;
  /** delay before a run missed while the app was closed (default 60 s) */
  startupDelayMs?: number;
  /** collection run timeout (default 30 min) */
  runTimeoutMs?: number;
  /** engine test run timeout (`--max-items 5 --dry-run`, default 5 min) */
  testRunTimeoutMs?: number;
  /** venv creation + requirements install timeout (default 15 min) */
  installTimeoutMs?: number;
  /** collector_updated throttle per collector (default 500 ms → ≤ 2/s) */
  eventThrottleMs?: number;
  /** builder agent steps for a build (default 60) */
  buildTurns?: number;
  /** builder agent steps for a revision or repair (default 40) */
  reviseTurns?: number;
  /** collectors building / running at the same time (default 2) */
  maxConcurrent?: number;
  /** how long stop() waits for a child run to abort before force-stopping it (default 5 s) */
  stopGraceMs?: number;
  /** raw items converted per run are capped by maxItemsPerRun; synthetic prompts per synthetic source per run (default 25) */
  syntheticPerRun?: number;
  /** system Python ≥ 3.10 (default: py -3 / python / python3 probe) */
  python?(): Promise<CommandSpec | null>;
  /** Node interpreter (default: this process's Node; Electron runs as Node) */
  node?(): CommandSpec;
  /** uv (default: `uv` on PATH, else `<python> -m uv`) */
  uv?(python: CommandSpec | null): Promise<CommandSpec | null>;
}

export interface CollectorDeps {
  getOllama(): OllamaClient;
  getSettings(): GlobalSettings;
  broadcast(event: ServerEvent): void;
  /** the app data directory; collectors persist at <dataDir>/training/collectors/<id>.json */
  dataDir(): string;
  runs: {
    runAndWait(sessionId: string, input: RunInput, opts?: { maxAgentTurns?: number; permissionMode?: PermissionMode }): Promise<RunOutcome>;
    abort(sessionId: string): boolean;
    forceStop(sessionId: string): boolean;
  };
  /** Hidden Code session (origin `{ kind: 'collector', collectorId, datasetId }`, workspace = the collector folder). */
  createChildSession(opts: { title: string; workspace: string; collectorId: string; datasetId: string; model: string }): Session;
  datasets: CollectorDatasets;
  hfSearchDatasets(query: string, limit: number): Promise<HfDatasetHit[]>;
  options?: CollectorOptions;
}

export interface CollectorService {
  router: Router;
  list(): DataCollector[];
  shutdown(): Promise<void>;
  /** Marks work interrupted by a crash, re-arms schedules (missed runs run once shortly after start). Idempotent. */
  recover(): void;
}

/** Engine bookkeeping persisted next to the collector (never sent to clients). */
export interface CollectorEngineState {
  /** bytes of raw/items.jsonl already converted (items after it are new or duplicates) */
  processedBytes: number;
  /** the user approved a plan (building may start) */
  approved: boolean;
  /** the collector finished building at least once (program written, or synthetic-only plan) */
  built: boolean;
  /** model of the child session (a different builder model gets a new session) */
  sessionModel: string | null;
  /** revise instructions, oldest first (≤ 20), repeated in later build prompts */
  revisions: string[];
}

/** `<id>.json` on disk. */
export type StoredCollector = DataCollector & { engine: CollectorEngineState };
