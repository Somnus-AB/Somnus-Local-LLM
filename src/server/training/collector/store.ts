import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import { randomBytes } from 'node:crypto';
import type {
  CollectorPlan,
  CollectorPlanSource,
  CollectorRun,
  CollectorSourceKind,
  CollectorStatus,
  DataCollector,
} from '../../../shared/collector';
import { withFsRetry } from '../../config';
import { isPlainObject, readJsonSync, writeJson } from '../util';
import type { CollectorEngineState, StoredCollector } from './types';

/** Persistence of collectors: `<dataDir>/training/collectors/<id>.json` (+ `<id>.seen.txt`, `<id>.synthetic.txt`). */

export const COLLECTOR_ID_RE = /^col_[a-f0-9]{12}$/;
export const MAX_RUNS = 50;
export const LOG_TAIL_LINES = 100;
/** runs older than the newest few keep a shorter log tail (keeps collector_updated small) */
export const OLD_RUN_LOG_LINES = 20;
export const RECENT_RUNS_WITH_FULL_LOG = 5;

export const SOURCE_KINDS: readonly CollectorSourceKind[] = ['huggingface', 'website', 'api', 'rss', 'synthetic', 'local_folder'];
const STATUSES: readonly CollectorStatus[] = ['planning', 'awaiting_approval', 'building', 'running', 'converting', 'idle', 'failed', 'stopped'];
const RUN_STATUSES: readonly CollectorRun['status'][] = ['running', 'converting', 'completed', 'failed', 'stopped'];
const TRIGGERS: readonly CollectorRun['trigger'][] = ['build', 'manual', 'schedule'];

export function newCollectorId(): string {
  return `col_${randomBytes(6).toString('hex')}`;
}

export function newRunId(): string {
  return `run_${randomBytes(4).toString('hex')}`;
}

export interface CollectorFiles {
  dir: string;
  json(id: string): string;
  seen(id: string): string;
  synthetic(id: string): string;
}

export function collectorFiles(dir: string): CollectorFiles {
  return {
    dir,
    json: (id) => path.join(dir, `${id}.json`),
    seen: (id) => path.join(dir, `${id}.seen.txt`),
    synthetic: (id) => path.join(dir, `${id}.synthetic.txt`),
  };
}

export function initialEngineState(): CollectorEngineState {
  return { processedBytes: 0, approved: false, built: false, sessionModel: null, revisions: [] };
}

const str = (v: unknown, fallback = ''): string => (typeof v === 'string' ? v : fallback);
const strOrNull = (v: unknown): string | null => (typeof v === 'string' ? v : null);
const num = (v: unknown, fallback: number): number => (typeof v === 'number' && Number.isFinite(v) ? v : fallback);
const numOrNull = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);

function sanitizeSource(raw: unknown, index: number): CollectorPlanSource | null {
  if (!isPlainObject(raw)) return null;
  const kind = SOURCE_KINDS.includes(raw.kind as CollectorSourceKind) ? (raw.kind as CollectorSourceKind) : null;
  const target = str(raw.target).trim();
  if (!kind || !target) return null;
  return {
    id: str(raw.id).trim() || `s${index + 1}`,
    kind,
    target,
    why: str(raw.why),
    estimatedItems: numOrNull(raw.estimatedItems),
    approved: raw.approved === true,
  };
}

export function sanitizePlan(raw: unknown): CollectorPlan | null {
  if (!isPlainObject(raw) || !Array.isArray(raw.sources)) return null;
  const sources = raw.sources.map(sanitizeSource).filter((s): s is CollectorPlanSource => s !== null);
  return {
    summary: str(raw.summary),
    sources,
    exampleFormat: str(raw.exampleFormat),
    risks: Array.isArray(raw.risks) ? raw.risks.filter((r): r is string => typeof r === 'string') : [],
  };
}

function sanitizeRun(raw: unknown): CollectorRun | null {
  if (!isPlainObject(raw) || typeof raw.id !== 'string') return null;
  return {
    id: raw.id,
    trigger: TRIGGERS.includes(raw.trigger as CollectorRun['trigger']) ? (raw.trigger as CollectorRun['trigger']) : 'manual',
    startedAt: num(raw.startedAt, 0),
    endedAt: numOrNull(raw.endedAt),
    status: RUN_STATUSES.includes(raw.status as CollectorRun['status']) ? (raw.status as CollectorRun['status']) : 'failed',
    newItems: Math.max(0, num(raw.newItems, 0)),
    newExamples: Math.max(0, num(raw.newExamples, 0)),
    duplicates: Math.max(0, num(raw.duplicates, 0)),
    errors: Array.isArray(raw.errors) ? raw.errors.filter((e): e is string => typeof e === 'string') : [],
    logTail: str(raw.logTail),
  };
}

function sanitizeEngine(raw: unknown): CollectorEngineState {
  const e = isPlainObject(raw) ? raw : {};
  return {
    processedBytes: Math.max(0, Math.floor(num(e.processedBytes, 0))),
    approved: e.approved === true,
    built: e.built === true,
    sessionModel: strOrNull(e.sessionModel),
    revisions: Array.isArray(e.revisions) ? e.revisions.filter((r): r is string => typeof r === 'string').slice(-20) : [],
  };
}

/** Validates a stored collector file; null when unusable. */
export function sanitizeStoredCollector(raw: unknown, id: string): StoredCollector | null {
  if (!isPlainObject(raw) || raw.id !== id || typeof raw.datasetId !== 'string' || !raw.datasetId) return null;
  const now = Date.now();
  const schedule = isPlainObject(raw.schedule) ? raw.schedule : {};
  const runtime = raw.runtime === 'node' ? 'node' : 'python';
  const everyHours = numOrNull(schedule.everyHours);
  return {
    id,
    datasetId: raw.datasetId,
    description: str(raw.description),
    status: STATUSES.includes(raw.status as CollectorStatus) ? (raw.status as CollectorStatus) : 'idle',
    statusDetail: strOrNull(raw.statusDetail),
    plan: raw.plan === null || raw.plan === undefined ? null : sanitizePlan(raw.plan),
    urls: Array.isArray(raw.urls) ? raw.urls.filter((u): u is string => typeof u === 'string') : [],
    folder: str(raw.folder),
    runtime,
    entrypoint: strOrNull(raw.entrypoint),
    builderModel: str(raw.builderModel),
    teacherModel: str(raw.teacherModel),
    sessionId: strOrNull(raw.sessionId),
    schedule: { everyHours: everyHours !== null && everyHours > 0 ? everyHours : null, nextRunAt: numOrNull(schedule.nextRunAt) },
    maxItemsPerRun: Math.max(1, Math.round(num(raw.maxItemsPerRun, 200))),
    pairsPerItem: Math.max(1, Math.round(num(raw.pairsPerItem, 2))),
    runs: Array.isArray(raw.runs) ? raw.runs.map(sanitizeRun).filter((r): r is CollectorRun => r !== null).slice(-MAX_RUNS) : [],
    totalItems: Math.max(0, num(raw.totalItems, 0)),
    totalExamples: Math.max(0, num(raw.totalExamples, 0)),
    createdAt: num(raw.createdAt, now),
    updatedAt: num(raw.updatedAt, now),
    error: strOrNull(raw.error),
    engine: sanitizeEngine(raw.engine),
  };
}

/** The client-facing part of a stored collector (deep copy, engine state removed). */
export function publicCollector(stored: StoredCollector): DataCollector {
  const { engine: _engine, ...collector } = stored;
  return structuredClone(collector);
}

/** Loads every `<id>.json` in the directory. */
export function loadCollectors(files: CollectorFiles): StoredCollector[] {
  fs.mkdirSync(files.dir, { recursive: true });
  const out: StoredCollector[] = [];
  for (const name of fs.readdirSync(files.dir)) {
    const m = /^(col_[a-f0-9]{12})\.json$/.exec(name);
    if (!m) continue;
    const stored = sanitizeStoredCollector(readJsonSync(path.join(files.dir, name)), m[1]);
    if (stored) out.push(stored);
    else console.error(`[localclaude] ignoring unreadable collector file ${name}`);
  }
  return out;
}

export function saveCollector(files: CollectorFiles, stored: StoredCollector): Promise<void> {
  return writeJson(files.json(stored.id), stored);
}

export async function deleteCollectorFiles(files: CollectorFiles, id: string): Promise<void> {
  for (const file of [files.json(id), files.seen(id), files.synthetic(id)]) {
    await withFsRetry(() => fsp.rm(file, { force: true })).catch(() => {});
  }
}

/** Appends a run (≤ 50 kept) and shortens the log tails of older runs. */
export function pushRun(collector: DataCollector, run: CollectorRun): void {
  collector.runs.push(run);
  if (collector.runs.length > MAX_RUNS) collector.runs.splice(0, collector.runs.length - MAX_RUNS);
  const cutoff = collector.runs.length - RECENT_RUNS_WITH_FULL_LOG;
  for (let i = 0; i < cutoff; i++) {
    const lines = collector.runs[i].logTail.split('\n');
    if (lines.length > OLD_RUN_LOG_LINES) collector.runs[i].logTail = lines.slice(-OLD_RUN_LOG_LINES).join('\n');
  }
}

// ───────────────────────────── line files (seen ids, synthetic prompts) ─────────────────────────────

export async function readLineSet(file: string): Promise<Set<string>> {
  try {
    const text = await fsp.readFile(file, 'utf8');
    return new Set(text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean));
  } catch {
    return new Set();
  }
}

export async function readLines(file: string): Promise<string[]> {
  try {
    const text = await fsp.readFile(file, 'utf8');
    return text.split(/\r?\n/).filter((l) => l.trim());
  } catch {
    return [];
  }
}

export async function appendLines(file: string, lines: string[]): Promise<void> {
  const clean = lines.map((l) => l.replace(/[\r\n]+/g, ' ').trim()).filter(Boolean);
  if (clean.length === 0) return;
  await fsp.mkdir(path.dirname(file), { recursive: true });
  await withFsRetry(() => fsp.appendFile(file, `${clean.join('\n')}\n`, 'utf8'));
}

/** Keeps the last `keep` lines of a line file once it grows beyond `max`. */
export async function capLineFile(file: string, max: number, keep: number): Promise<void> {
  const lines = await readLines(file);
  if (lines.length <= max) return;
  await writeFileLines(file, lines.slice(-keep));
}

async function writeFileLines(file: string, lines: string[]): Promise<void> {
  const tmp = `${file}.${process.pid}.${Date.now()}.tmp`;
  await fsp.writeFile(tmp, lines.length ? `${lines.join('\n')}\n` : '', 'utf8');
  await withFsRetry(() => fsp.rename(tmp, file));
}
