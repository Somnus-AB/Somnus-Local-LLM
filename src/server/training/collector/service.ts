import fs from 'node:fs';
import fsp from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import type { CollectorRun, DataCollector } from '../../../shared/collector';
import type { DatasetInfo, DatasetKind, ModelInfo, Session } from '../../../shared/protocol';
import type { RunOutcome } from '../../agent/types';
import { OllamaError, type OllamaClient } from '../../ollama/types';
import { HttpError, errorMessage } from '../../security';
import { rankTeachers } from '../baseModels';
import { exampleHash, type TrainingExample } from '../datasets';
import { trainingPaths } from '../types';
import { LineTail, createThrottle, isAbortError, isPlainObject, mapLimit, removePath, truncateText } from '../util';
import { convertItem, generateSynthetic, type ConvertContext, type ItemConversion } from './convert';
import { scanItems, type ScanEntry } from './items';
import { isHttpUrl, planCollector } from './plan';
import {
  approvedSources,
  buildCollectorPrompt,
  buildRepairPrompt,
  buildRevisePrompt,
  entrypointFor,
  programSources,
  type PromptEnv,
} from './prompts';
import {
  CollectorRuntimeError,
  findSystemPython,
  findUv,
  prepareInterpreter,
  renderCommandLine,
  runCollector,
  systemNode,
  type CollectorEvent,
} from './runtime';
import {
  COLLECTOR_ID_RE,
  LOG_TAIL_LINES,
  appendLines,
  capLineFile,
  collectorFiles,
  deleteCollectorFiles,
  initialEngineState,
  loadCollectors,
  newCollectorId,
  newRunId,
  publicCollector,
  pushRun,
  readLineSet,
  readLines,
  saveCollector,
  type CollectorFiles,
} from './store';
import type { CollectorDeps, CollectorOptions, CommandSpec, StoredCollector } from './types';

/**
 * The collector engine (SPEC-PHASE3.md §10.2): planning → awaiting_approval → building (hidden child code session,
 * engine test run with one repair round) → running (the program) → converting (teacher) → idle, with schedules,
 * stop (process tree / child run / teacher calls), revise and restart recovery.
 */

const DEFAULTS: Required<Omit<CollectorOptions, 'python' | 'node' | 'uv'>> = {
  hourMs: 3_600_000,
  startupDelayMs: 60_000,
  runTimeoutMs: 30 * 60_000,
  testRunTimeoutMs: 5 * 60_000,
  installTimeoutMs: 15 * 60_000,
  eventThrottleMs: 500,
  buildTurns: 60,
  reviseTurns: 40,
  maxConcurrent: 2,
  stopGraceMs: 5000,
  syntheticPerRun: 25,
};

const MAX_TIMER_MS = 2_147_483_647;
const CONVERT_BATCH = 8;
const MAX_RUN_ERRORS = 20;
const MAX_REVISIONS = 20;
const INTERRUPTED = 'Interrupted — Somnus AI DevTool was closed.';

/** A failure with a message meant for the user. */
class CollectorFailure extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'CollectorFailure';
  }
}

class StopRequested extends Error {
  constructor() {
    super('Stopped.');
    this.name = 'StopRequested';
  }
}

interface Active {
  kind: 'planning' | 'building' | 'revising' | 'running';
  controller: AbortController;
  childSessionId: string | null;
  stopRequested: boolean;
  done: Promise<void>;
  run: CollectorRun | null;
  tail: LineTail | null;
}

interface Entry {
  data: StoredCollector;
  active: Active | null;
  timer: NodeJS.Timeout | null;
  throttle: ReturnType<typeof createThrottle>;
  saving: Promise<void>;
  deleted: boolean;
}

// ───────────────────────────── request validation ─────────────────────────────

function badRequest(message: string): HttpError {
  return new HttpError(400, message);
}

function bodyOf(raw: unknown): Record<string, unknown> {
  if (!isPlainObject(raw)) throw badRequest('Request body must be a JSON object.');
  return raw;
}

function reqText(v: unknown, field: string, max: number, min = 1): string {
  if (typeof v !== 'string' || v.trim().length < min) throw badRequest(min > 1 ? `"${field}" must be at least ${min} characters.` : `"${field}" is required.`);
  if (v.length > max) throw badRequest(`"${field}" is too long (max ${max} characters).`);
  return v.trim();
}

function parseUrls(v: unknown): string[] {
  if (v === undefined || v === null) return [];
  if (!Array.isArray(v)) throw badRequest('"urls" must be a list of http(s) URLs.');
  const urls = [...new Set(v.filter((u): u is string => typeof u === 'string').map((u) => u.trim()).filter(Boolean))];
  const bad = urls.find((u) => !isHttpUrl(u));
  if (bad) throw badRequest(`Not an http(s) URL: ${bad}`);
  if (urls.length > 20) throw badRequest('At most 20 starting URLs.');
  return urls;
}

function parseEveryHours(v: unknown): number | null {
  if (v === undefined || v === null || v === 0 || v === 'off' || v === '') return null;
  const n = typeof v === 'number' ? v : typeof v === 'string' ? Number(v) : Number.NaN;
  if (!Number.isFinite(n) || n < 1 || n > 720) throw badRequest('"everyHours" must be between 1 and 720, or null to turn the schedule off.');
  return n;
}

function parseIntRange(v: unknown, field: string, min: number, max: number): number {
  const n = typeof v === 'number' ? v : typeof v === 'string' && v.trim() ? Number(v) : Number.NaN;
  if (!Number.isFinite(n) || Math.round(n) < min || Math.round(n) > max) throw badRequest(`"${field}" must be a number from ${min} to ${max}.`);
  return Math.round(n);
}

function parseOptionalModel(v: unknown, field: string): string | null {
  if (v === undefined || v === null || v === '') return null;
  if (typeof v !== 'string' || !v.trim() || v.length > 200) throw badRequest(`"${field}" must be an Ollama model name.`);
  return v.trim();
}

/** Dataset name from the description: first line, ≤ 60 characters. */
export function datasetNameFrom(description: string): string {
  const line = description.split(/\r?\n/).find((l) => l.trim()) ?? description;
  let name = line.replace(/\s+/g, ' ').trim();
  if (name.length > 60) {
    const cut = name.slice(0, 60);
    const space = cut.lastIndexOf(' ');
    name = space > 30 ? cut.slice(0, space) : cut;
  }
  name = name.replace(/[\s,.;:!?-]+$/, '');
  return name ? name[0].toUpperCase() + name.slice(1) : 'Collected data';
}

function waitWithTimeout(promise: Promise<unknown>, ms: number): Promise<boolean> {
  return new Promise((resolve) => {
    const timer = setTimeout(() => resolve(false), ms);
    timer.unref?.();
    promise.then(
      () => {
        clearTimeout(timer);
        resolve(true);
      },
      () => {
        clearTimeout(timer);
        resolve(true);
      },
    );
  });
}

function lastLines(text: string, n: number): string {
  return text
    .split('\n')
    .filter((l) => l.trim())
    .slice(-n)
    .join('\n');
}

function plural(n: number, word: string): string {
  return `${n} ${word}${n === 1 ? '' : 's'}`;
}

// ───────────────────────────── manager ─────────────────────────────

export class CollectorManager {
  private readonly entries = new Map<string, Entry>();
  private readonly opts: typeof DEFAULTS;
  private readonly files: CollectorFiles;
  private slotsInUse = 0;
  private waiters: (() => void)[] = [];
  private closed = false;
  private closing: Promise<void> | null = null;
  private recovered = false;

  constructor(private readonly deps: CollectorDeps) {
    const { python: _p, node: _n, uv: _u, ...rest } = deps.options ?? {};
    const tuned = Object.fromEntries(Object.entries(rest).filter(([, v]) => v !== undefined));
    this.opts = { ...DEFAULTS, ...tuned };
    this.files = collectorFiles(path.join(trainingPaths(deps.dataDir()).root, 'collectors'));
    for (const stored of loadCollectors(this.files)) this.entries.set(stored.id, this.makeEntry(stored));
  }

  private makeEntry(data: StoredCollector): Entry {
    const entry: Entry = {
      data,
      active: null,
      timer: null,
      throttle: createThrottle(this.opts.eventThrottleMs, () => {
        this.emitNow(entry);
        void this.persist(entry);
      }),
      saving: Promise.resolve(),
      deleted: false,
    };
    return entry;
  }

  // ───────── reads ─────────

  list(): DataCollector[] {
    return [...this.entries.values()].map((e) => publicCollector(e.data)).sort((a, b) => b.createdAt - a.createdAt);
  }

  get(id: string): DataCollector | undefined {
    const entry = this.entries.get(id);
    return entry ? publicCollector(entry.data) : undefined;
  }

  require(id: string): DataCollector {
    return publicCollector(this.entry(id).data);
  }

  /** Collector of a dataset, if any. */
  forDataset(datasetId: string): DataCollector | undefined {
    for (const e of this.entries.values()) if (e.data.datasetId === datasetId) return publicCollector(e.data);
    return undefined;
  }

  private entry(id: unknown): Entry {
    const entry = typeof id === 'string' && COLLECTOR_ID_RE.test(id) ? this.entries.get(id) : undefined;
    if (!entry) throw new HttpError(404, 'Collector not found.');
    return entry;
  }

  // ───────── events & persistence ─────────

  private emitNow(entry: Entry): void {
    if (entry.deleted) return;
    try {
      this.deps.broadcast({ type: 'collector_updated', collector: publicCollector(entry.data) });
    } catch (err) {
      console.error('[localclaude] collector broadcast failed:', errorMessage(err));
    }
  }

  /** Marks the collector changed: collector_updated (≤ 2/s) + persistence. */
  private changed(entry: Entry): void {
    if (entry.deleted) return;
    entry.data.updatedAt = Date.now();
    entry.throttle.schedule();
  }

  private persist(entry: Entry): Promise<void> {
    if (entry.deleted) return entry.saving;
    const snapshot = structuredClone(entry.data);
    entry.saving = entry.saving
      .catch(() => {})
      .then(() => (entry.deleted ? undefined : saveCollector(this.files, snapshot)))
      .catch((err) => console.error(`[localclaude] could not save collector ${snapshot.id}:`, errorMessage(err)));
    return entry.saving;
  }

  private setDetail(entry: Entry, detail: string | null): void {
    entry.data.statusDetail = detail;
    this.changed(entry);
  }

  private assertOpen(): void {
    if (this.closed) throw new HttpError(503, 'Somnus AI DevTool is shutting down.');
  }

  private assertIdle(entry: Entry): void {
    if (entry.active) {
      throw new HttpError(409, `The collector is busy (${entry.data.status}). Wait until it finishes or stop it first.`);
    }
  }

  // ───────── create / update / delete ─────────

  async create(raw: unknown): Promise<DataCollector> {
    this.assertOpen();
    const b = bodyOf(raw);
    const description = reqText(b.description, 'description', 4000, 3);
    const urls = parseUrls(b.urls);
    if (b.runtime !== undefined && b.runtime !== null && b.runtime !== 'python' && b.runtime !== 'node') {
      throw badRequest('"runtime" must be "python" or "node".');
    }
    const runtime = b.runtime === 'node' ? 'node' : 'python';
    const everyHours = parseEveryHours(b.everyHours);
    const maxItemsPerRun = b.maxItemsPerRun === undefined || b.maxItemsPerRun === null ? 200 : parseIntRange(b.maxItemsPerRun, 'maxItemsPerRun', 1, 10_000);
    if (b.datasetKind !== undefined && b.datasetKind !== null && b.datasetKind !== 'chat' && b.datasetKind !== 'preference') {
      throw badRequest('"datasetKind" must be "chat" or "preference".');
    }
    const datasetKind: DatasetKind = b.datasetKind === 'preference' ? 'preference' : 'chat';
    let teacherModel = parseOptionalModel(b.teacherModel, 'teacherModel');
    let builderModel = parseOptionalModel(b.builderModel, 'builderModel');
    const datasetName = b.datasetName === undefined || b.datasetName === null || b.datasetName === '' ? null : reqText(b.datasetName, 'datasetName', 120);

    let dataset: DatasetInfo | undefined;
    if (b.datasetId !== undefined && b.datasetId !== null && b.datasetId !== '') {
      if (typeof b.datasetId !== 'string') throw badRequest('"datasetId" must be a dataset id.');
      dataset = this.deps.datasets.get(b.datasetId);
      if (!dataset) throw new HttpError(404, 'Dataset not found.');
      if (this.forDataset(dataset.id)) throw new HttpError(409, 'This dataset already has a data collector. Tell it what to change instead.');
    }
    teacherModel ??= await this.defaultTeacher();
    builderModel ??= this.deps.getSettings().defaultCodeModel || teacherModel;
    dataset ??= await this.deps.datasets.create({ name: datasetName ?? datasetNameFrom(description), description, kind: datasetKind });

    const now = Date.now();
    const id = newCollectorId();
    const data: StoredCollector = {
      id,
      datasetId: dataset.id,
      description,
      status: 'planning',
      statusDetail: 'Starting',
      plan: null,
      urls,
      folder: path.join(trainingPaths(this.deps.dataDir()).datasets, dataset.id, 'collector'),
      runtime,
      entrypoint: null,
      builderModel,
      teacherModel,
      sessionId: null,
      schedule: { everyHours, nextRunAt: null },
      maxItemsPerRun,
      pairsPerItem: 2,
      runs: [],
      totalItems: 0,
      totalExamples: 0,
      createdAt: now,
      updatedAt: now,
      error: null,
      engine: initialEngineState(),
    };
    const entry = this.makeEntry(data);
    this.entries.set(id, entry);
    await fsp.mkdir(data.folder, { recursive: true });
    await this.persist(entry);
    this.startPlanning(entry);
    return publicCollector(entry.data);
  }

  private async defaultTeacher(): Promise<string> {
    const settings = this.deps.getSettings();
    if (settings.defaultChatModel) return settings.defaultChatModel;
    if (settings.defaultCodeModel) return settings.defaultCodeModel;
    let models: ModelInfo[];
    try {
      models = await this.deps.getOllama().listModels();
    } catch (err) {
      throw new HttpError(503, `Ollama is not reachable (${errorMessage(err)}). Start Ollama or choose a teacher model.`);
    }
    const ranked = rankTeachers(models, { ramGb: os.totalmem() / 1024 ** 3, vramGb: null });
    const pick = ranked[0] ?? models.find((m) => m.capabilities.completion && !/embed/i.test(m.name))?.name;
    if (!pick) throw badRequest('No Ollama models are installed. Install a model or choose a teacher model.');
    return pick;
  }

  async update(id: string, raw: unknown): Promise<DataCollector> {
    const entry = this.entry(id);
    const b = bodyOf(raw);
    const c = entry.data;
    const patch: Partial<Pick<DataCollector, 'description' | 'maxItemsPerRun' | 'pairsPerItem' | 'builderModel' | 'teacherModel' | 'urls'>> = {};
    if (b.description !== undefined) patch.description = reqText(b.description, 'description', 4000, 3);
    if (b.maxItemsPerRun !== undefined) patch.maxItemsPerRun = parseIntRange(b.maxItemsPerRun, 'maxItemsPerRun', 1, 10_000);
    if (b.pairsPerItem !== undefined) patch.pairsPerItem = parseIntRange(b.pairsPerItem, 'pairsPerItem', 1, 10);
    if (b.builderModel !== undefined) {
      const m = parseOptionalModel(b.builderModel, 'builderModel');
      if (!m) throw badRequest('"builderModel" must be an Ollama model name.');
      patch.builderModel = m;
    }
    if (b.teacherModel !== undefined) {
      const m = parseOptionalModel(b.teacherModel, 'teacherModel');
      if (!m) throw badRequest('"teacherModel" must be an Ollama model name.');
      patch.teacherModel = m;
    }
    if (b.urls !== undefined) patch.urls = parseUrls(b.urls);
    const scheduleChanged = b.everyHours !== undefined;
    const everyHours = scheduleChanged ? parseEveryHours(b.everyHours) : c.schedule.everyHours;

    Object.assign(c, patch);
    if (scheduleChanged) {
      c.schedule.everyHours = everyHours;
      if (everyHours === null) c.schedule.nextRunAt = null;
      else if (!entry.active && c.engine.built) {
        c.schedule.nextRunAt = Date.now() + everyHours * this.opts.hourMs;
        if (c.status === 'stopped') {
          c.status = 'idle';
          c.statusDetail = null;
        }
      }
    }
    this.changed(entry);
    await this.persist(entry);
    this.arm(entry);
    return publicCollector(c);
  }

  async delete(id: string): Promise<void> {
    const entry = this.entry(id);
    if (entry.active) await this.stopActive(entry, entry.active, 'user');
    entry.deleted = true;
    this.clearTimer(entry);
    entry.throttle.cancel();
    this.entries.delete(entry.data.id);
    await entry.saving.catch(() => {});
    await deleteCollectorFiles(this.files, entry.data.id);
    await removePath(entry.data.folder).catch((err) =>
      console.error(`[localclaude] could not remove collector folder ${entry.data.folder}:`, errorMessage(err)),
    );
    try {
      this.deps.broadcast({ type: 'collector_deleted', collectorId: entry.data.id });
    } catch {
      /* ignore */
    }
  }

  // ───────── actions ─────────

  async approve(id: string, raw: unknown): Promise<DataCollector> {
    this.assertOpen();
    const entry = this.entry(id);
    this.assertIdle(entry);
    const c = entry.data;
    if (!c.plan) throw new HttpError(409, 'There is no plan to approve yet.');
    const b = bodyOf(raw);
    if (!Array.isArray(b.approvedSourceIds)) throw badRequest('"approvedSourceIds" must list the source ids to collect from.');
    const ids = [...new Set(b.approvedSourceIds.filter((s): s is string => typeof s === 'string'))];
    if (ids.length === 0) throw badRequest('Approve at least one source.');
    const unknown = ids.filter((sid) => !c.plan!.sources.some((s) => s.id === sid));
    if (unknown.length) throw badRequest(`Unknown source id${unknown.length === 1 ? '' : 's'}: ${unknown.join(', ')}.`);
    for (const s of c.plan.sources) s.approved = ids.includes(s.id);
    c.engine.approved = true;
    this.startBuilding(entry);
    return publicCollector(c);
  }

  async runNow(id: string): Promise<DataCollector> {
    this.assertOpen();
    const entry = this.entry(id);
    this.assertIdle(entry);
    const c = entry.data;
    if (c.engine.built) this.startRun(entry, 'manual');
    else if (c.plan && c.engine.approved) this.startBuilding(entry);
    else if (!c.plan) this.startPlanning(entry);
    else throw new HttpError(409, 'Review and approve the plan first.');
    return publicCollector(c);
  }

  async stop(id: string): Promise<DataCollector> {
    const entry = this.entry(id);
    const c = entry.data;
    const a = entry.active;
    if (a) {
      await this.stopActive(entry, a, 'user');
    } else if (c.schedule.nextRunAt !== null) {
      this.clearTimer(entry);
      c.schedule.nextRunAt = null;
      c.status = 'stopped';
      c.statusDetail = 'Schedule paused — press RUN NOW to collect again.';
      this.changed(entry);
      await this.persist(entry);
    }
    return publicCollector(entry.data);
  }

  async revise(id: string, raw: unknown): Promise<DataCollector> {
    this.assertOpen();
    const entry = this.entry(id);
    this.assertIdle(entry);
    const instruction = reqText(bodyOf(raw).instruction, 'instruction', 4000);
    const c = entry.data;
    c.engine.revisions.push(instruction);
    if (c.engine.revisions.length > MAX_REVISIONS) c.engine.revisions.splice(0, c.engine.revisions.length - MAX_REVISIONS);
    if (c.engine.built && c.entrypoint) this.startRevision(entry, instruction);
    else this.startPlanning(entry);
    return publicCollector(c);
  }

  private async stopActive(entry: Entry, a: Active, reason: 'user' | 'shutdown'): Promise<void> {
    if (reason === 'user') {
      a.stopRequested = true;
      this.setDetail(entry, 'Stopping…');
    }
    if (!a.controller.signal.aborted) a.controller.abort();
    if (a.childSessionId) this.deps.runs.abort(a.childSessionId);
    if (await waitWithTimeout(a.done, this.opts.stopGraceMs)) return;
    if (a.childSessionId) this.deps.runs.forceStop(a.childSessionId);
    await waitWithTimeout(a.done, this.opts.stopGraceMs);
  }

  // ───────── operation plumbing ─────────

  private launch(entry: Entry, kind: Active['kind'], fn: (a: Active) => Promise<void>): void {
    this.clearTimer(entry);
    const a: Active = {
      kind,
      controller: new AbortController(),
      childSessionId: null,
      stopRequested: false,
      done: Promise.resolve(),
      run: null,
      tail: null,
    };
    entry.active = a;
    a.done = (async () => {
      try {
        await fn(a);
      } catch (err) {
        this.handleOperationError(entry, a, err);
      } finally {
        if (entry.active === a) entry.active = null;
        if (!entry.deleted) {
          this.changed(entry);
          await this.persist(entry);
          this.arm(entry);
        }
      }
    })();
  }

  private handleOperationError(entry: Entry, a: Active, err: unknown): void {
    const c = entry.data;
    const run = a.run;
    if (a.stopRequested) {
      if (run && run.endedAt === null) this.finishRun(a, run, 'stopped', null);
      c.status = 'stopped';
      c.statusDetail = 'Stopped.';
      c.schedule.nextRunAt = null;
      return;
    }
    if (this.closed) {
      if (run && run.endedAt === null) this.finishRun(a, run, 'failed', INTERRUPTED);
      if (a.kind === 'running' && c.engine.built) {
        c.status = 'idle';
        c.statusDetail = INTERRUPTED;
      } else {
        c.status = 'failed';
        c.statusDetail = null;
        c.error = `${INTERRUPTED} Press RUN NOW to continue.`;
      }
      return;
    }
    let message: string;
    if (err instanceof CollectorFailure || err instanceof CollectorRuntimeError) message = err.message;
    else if (err instanceof OllamaError) message = `Ollama: ${err.message}`;
    else if (err instanceof StopRequested || isAbortError(err)) message = 'The step was cancelled.';
    else {
      message = errorMessage(err);
      console.error(`[localclaude] collector ${c.id} ${a.kind} failed:`, err);
    }
    if (run && run.endedAt === null) this.finishRun(a, run, 'failed', message);
    c.status = 'failed';
    c.statusDetail = null;
    c.error = message;
    if (c.engine.built && c.schedule.everyHours !== null) c.schedule.nextRunAt = Date.now() + c.schedule.everyHours * this.opts.hourMs;
  }

  private finishRun(a: Active, run: CollectorRun, status: CollectorRun['status'], error: string | null): void {
    run.status = status;
    run.endedAt = Date.now();
    if (error && !run.errors.includes(error) && run.errors.length < MAX_RUN_ERRORS) run.errors.push(error);
    if (a.tail) run.logTail = a.tail.toString();
  }

  private throwIfStopping(a: Active): void {
    if (a.stopRequested || a.controller.signal.aborted) throw new StopRequested();
  }

  private async acquireSlot(entry: Entry, a: Active): Promise<() => void> {
    while (this.slotsInUse >= this.opts.maxConcurrent) {
      this.setDetail(entry, 'Waiting for another collector to finish');
      await new Promise<void>((resolve) => {
        this.waiters.push(resolve);
        a.controller.signal.addEventListener('abort', () => resolve(), { once: true });
      });
      this.throwIfStopping(a);
    }
    this.throwIfStopping(a);
    this.slotsInUse++;
    let released = false;
    return () => {
      if (released) return;
      released = true;
      this.slotsInUse--;
      for (const wake of this.waiters.splice(0)) wake();
    };
  }

  private requireDataset(c: StoredCollector): DatasetInfo {
    const dataset = this.deps.datasets.get(c.datasetId);
    if (!dataset) throw new CollectorFailure('The dataset of this collector was deleted.');
    return dataset;
  }

  private async requireModel(ollama: OllamaClient, name: string, role: 'teacher' | 'builder'): Promise<void> {
    let info: ModelInfo | null;
    try {
      info = await ollama.getModel(name);
    } catch (err) {
      if (isAbortError(err)) throw err;
      throw new CollectorFailure(`Ollama is not reachable: ${errorMessage(err)}`);
    }
    if (!info) throw new CollectorFailure(`The ${role} model "${name}" is not installed in Ollama. Choose another model in the collector settings.`);
  }

  private python(): Promise<CommandSpec | null> {
    return this.deps.options?.python ? this.deps.options.python() : findSystemPython();
  }

  private node(): CommandSpec {
    return this.deps.options?.node ? this.deps.options.node() : systemNode();
  }

  private uv(python: CommandSpec | null): Promise<CommandSpec | null> {
    return this.deps.options?.uv ? this.deps.options.uv(python) : findUv(python);
  }

  private async promptEnv(runtime: 'python' | 'node'): Promise<PromptEnv> {
    const shell = this.deps.getSettings().shell;
    if (runtime === 'node') return { shell, platform: process.platform, interpreter: this.node(), uv: null };
    const interpreter = await this.python();
    return { shell, platform: process.platform, interpreter, uv: await this.uv(interpreter) };
  }

  // ───────── planning ─────────

  private startPlanning(entry: Entry): void {
    const c = entry.data;
    c.status = 'planning';
    c.statusDetail = 'Starting';
    c.error = null;
    this.changed(entry);
    this.launch(entry, 'planning', async (a) => {
      const dataset = this.requireDataset(c);
      const ollama = this.deps.getOllama();
      this.setDetail(entry, `Checking the teacher model ${c.teacherModel}`);
      await this.requireModel(ollama, c.teacherModel, 'teacher');
      const plan = await planCollector({
        ollama,
        model: c.teacherModel,
        description: c.description,
        datasetKind: dataset.kind,
        urls: c.urls,
        feedback: c.engine.revisions,
        previousPlan: c.plan,
        search: (query, limit) => this.deps.hfSearchDatasets(query, limit),
        signal: a.controller.signal,
        onStep: (detail) => this.setDetail(entry, detail),
      });
      this.throwIfStopping(a);
      c.plan = plan;
      c.engine.approved = false;
      c.status = 'awaiting_approval';
      c.error = null;
      c.statusDetail = `${plural(plan.sources.length, 'source')} proposed — review and approve.`;
    });
  }

  // ───────── building ─────────

  private startBuilding(entry: Entry): void {
    const c = entry.data;
    c.status = 'building';
    c.statusDetail = 'Waiting to start';
    c.error = null;
    this.changed(entry);
    this.launch(entry, 'building', async (a) => {
      const release = await this.acquireSlot(entry, a);
      try {
        const dataset = this.requireDataset(c);
        const plan = c.plan;
        if (!plan) throw new CollectorFailure('There is no approved plan to build.');
        await fsp.mkdir(path.join(c.folder, 'raw'), { recursive: true });
        if (programSources(plan).length > 0) {
          const env = await this.promptEnv(c.runtime);
          if (c.runtime === 'python' && !env.interpreter && !env.uv) {
            throw new CollectorFailure('Python 3.10 or newer was not found. Install Python (https://www.python.org/downloads/) or create the collector with the Node runtime.');
          }
          this.setDetail(entry, `Writing the collector with ${c.builderModel}`);
          const prompt = buildCollectorPrompt({ collector: c, plan, datasetName: dataset.name, datasetKind: dataset.kind, revisions: c.engine.revisions, env });
          const outcome = await this.runBuilder(entry, a, prompt, this.opts.buildTurns);
          this.checkBuilderOutcome(a, outcome);
          this.locateEntrypoint(c, outcome);
          await this.testAndRepair(entry, a, env);
        } else {
          c.entrypoint = null;
        }
        c.engine.built = true;
        await this.collect(entry, a, 'build');
      } finally {
        release();
      }
    });
  }

  private startRevision(entry: Entry, instruction: string): void {
    const c = entry.data;
    c.status = 'building';
    c.statusDetail = 'Waiting to start';
    c.error = null;
    this.changed(entry);
    this.launch(entry, 'revising', async (a) => {
      const release = await this.acquireSlot(entry, a);
      try {
        const dataset = this.requireDataset(c);
        const plan = c.plan;
        if (!plan) throw new CollectorFailure('The collector has no plan to revise.');
        await fsp.mkdir(path.join(c.folder, 'raw'), { recursive: true });
        const env = await this.promptEnv(c.runtime);
        this.setDetail(entry, `Revising: ${truncateText(instruction, 80)}`);
        const prompt = buildRevisePrompt({ collector: c, plan, datasetName: dataset.name, datasetKind: dataset.kind, revisions: c.engine.revisions, env, instruction });
        const outcome = await this.runBuilder(entry, a, prompt, this.opts.reviseTurns);
        this.checkBuilderOutcome(a, outcome);
        this.locateEntrypoint(c, outcome);
        await this.testAndRepair(entry, a, env);
        c.status = 'idle';
        c.error = null;
        c.statusDetail = `Updated: ${truncateText(instruction, 120)}`;
        if (c.schedule.everyHours !== null && c.schedule.nextRunAt === null) c.schedule.nextRunAt = Date.now() + c.schedule.everyHours * this.opts.hourMs;
      } finally {
        release();
      }
    });
  }

  /** Runs the builder in the child session (a new session when none exists, it was deleted or the model changed). */
  private async runBuilder(entry: Entry, a: Active, text: string, turns: number): Promise<RunOutcome> {
    const c = entry.data;
    for (let attempt = 0; attempt < 2; attempt++) {
      this.throwIfStopping(a);
      if (!c.sessionId || c.engine.sessionModel !== c.builderModel || attempt > 0) {
        let session: Session;
        try {
          session = this.deps.createChildSession({
            title: `Collector · ${this.deps.datasets.get(c.datasetId)?.name ?? c.datasetId}`,
            workspace: c.folder,
            collectorId: c.id,
            datasetId: c.datasetId,
            model: c.builderModel,
          });
        } catch (err) {
          throw new CollectorFailure(`Could not create the builder session: ${errorMessage(err)}`);
        }
        c.sessionId = session.id;
        c.engine.sessionModel = c.builderModel;
        this.changed(entry);
        await this.persist(entry);
        this.throwIfStopping(a);
      }
      const sessionId = c.sessionId!;
      a.childSessionId = sessionId;
      try {
        return await this.deps.runs.runAndWait(sessionId, { text }, { maxAgentTurns: turns, permissionMode: 'bypass' });
      } catch (err) {
        const message = errorMessage(err);
        if (attempt === 0 && /session not found/i.test(message)) continue;
        return { reason: 'error', error: message };
      } finally {
        a.childSessionId = null;
      }
    }
    return { reason: 'error', error: 'The builder session could not be started.' };
  }

  private checkBuilderOutcome(a: Active, outcome: RunOutcome): void {
    this.throwIfStopping(a);
    if (outcome.reason === 'aborted') throw new CollectorFailure('The builder was stopped before it finished.');
    if (outcome.reason === 'error') throw new CollectorFailure(`The builder stopped with an error: ${outcome.error ?? 'unknown error'}`);
  }

  private locateEntrypoint(c: StoredCollector, outcome: RunOutcome): void {
    const preferred = entrypointFor(c.runtime);
    const otherRuntime = c.runtime === 'python' ? 'node' : 'python';
    const other = entrypointFor(otherRuntime);
    if (fs.existsSync(path.join(c.folder, preferred))) c.entrypoint = preferred;
    else if (fs.existsSync(path.join(c.folder, other))) {
      c.runtime = otherRuntime;
      c.entrypoint = other;
    } else {
      throw new CollectorFailure(
        `The builder finished without writing ${preferred}${outcome.reason === 'max_turns' ? ' (it used all of its steps)' : ''}. Press RUN NOW to try again or choose a stronger builder model.`,
      );
    }
  }

  /** Engine test run (`--max-items 5 --dry-run`); on failure the builder gets one repair round. */
  private async testAndRepair(entry: Entry, a: Active, env: PromptEnv): Promise<void> {
    const c = entry.data;
    let result = await this.testRun(entry, a);
    if (result.ok) return;
    this.setDetail(entry, 'The test run failed — the builder is fixing it');
    const outcome = await this.runBuilder(
      entry,
      a,
      buildRepairPrompt({ runtime: c.runtime, command: result.command, problem: result.problem, output: result.output, env }),
      this.opts.reviseTurns,
    );
    this.checkBuilderOutcome(a, outcome);
    this.locateEntrypoint(c, outcome);
    result = await this.testRun(entry, a);
    if (!result.ok) {
      const output = lastLines(result.output, 8);
      throw new CollectorFailure(`The collector's test run failed: ${result.problem}${output ? `\n${output}` : ''}`);
    }
  }

  private async testRun(entry: Entry, a: Active): Promise<{ ok: boolean; problem: string; output: string; command: string }> {
    const c = entry.data;
    const entrypoint = c.entrypoint ?? entrypointFor(c.runtime);
    const args = ['--max-items', '5', '--dry-run'];
    const tail = new LineTail(80);
    const shell = this.deps.getSettings().shell;
    let command: CommandSpec;
    try {
      command = await this.prepareCommand(entry, a, (line) => tail.push(`${line}\n`));
    } catch (err) {
      this.throwIfStopping(a);
      if (err instanceof CollectorRuntimeError) {
        return { ok: false, problem: err.message, output: tail.toString(), command: `${entrypoint} ${args.join(' ')}` };
      }
      throw err;
    }
    const commandLine = renderCommandLine(command, [entrypoint, ...args], shell);
    this.setDetail(entry, 'Testing the collector (--max-items 5 --dry-run)');
    let events = 0;
    const res = await runCollector({
      command,
      folder: c.folder,
      entrypoint,
      args,
      signal: a.controller.signal,
      timeoutMs: this.opts.testRunTimeoutMs,
      onEvent: (event) => {
        events++;
        tail.push(`${formatEvent(event)}\n`);
      },
      onLine: (line) => tail.push(`${line}\n`),
    });
    this.throwIfStopping(a);
    const output = tail.toString();
    if (res.spawnError) return { ok: false, problem: `it could not be started (${res.spawnError})`, output, command: commandLine };
    if (res.timedOut) {
      return { ok: false, problem: `it did not finish within ${Math.round(this.opts.testRunTimeoutMs / 60_000)} minutes`, output, command: commandLine };
    }
    if (res.exitCode !== 0) return { ok: false, problem: `it exited with code ${res.exitCode}`, output, command: commandLine };
    if (events === 0) return { ok: false, problem: 'it printed no JSON progress lines on stdout', output, command: commandLine };
    return { ok: true, problem: '', output, command: commandLine };
  }

  private prepareCommand(entry: Entry, a: Active, log: (line: string) => void): Promise<CommandSpec> {
    const c = entry.data;
    return prepareInterpreter({
      folder: c.folder,
      runtime: c.runtime,
      signal: a.controller.signal,
      installTimeoutMs: this.opts.installTimeoutMs,
      python: () => this.python(),
      node: () => this.node(),
      uv: (python) => this.uv(python),
      onStep: (detail) => this.setDetail(entry, detail),
      onLog: log,
    });
  }

  // ───────── running ─────────

  private startRun(entry: Entry, trigger: CollectorRun['trigger']): void {
    const c = entry.data;
    c.status = 'running';
    c.statusDetail = 'Waiting to start';
    c.error = null;
    this.changed(entry);
    this.launch(entry, 'running', async (a) => {
      const release = await this.acquireSlot(entry, a);
      try {
        await this.collect(entry, a, trigger);
      } finally {
        release();
      }
    });
  }

  /** One collection run: program → new items → examples (+ synthetic sources) → idle with the next run scheduled. */
  private async collect(entry: Entry, a: Active, trigger: CollectorRun['trigger']): Promise<void> {
    const c = entry.data;
    const dataset = this.requireDataset(c);
    const startedAt = Date.now();
    const run: CollectorRun = {
      id: newRunId(),
      trigger,
      startedAt,
      endedAt: null,
      status: 'running',
      newItems: 0,
      newExamples: 0,
      duplicates: 0,
      errors: [],
      logTail: '',
    };
    const tail = new LineTail(LOG_TAIL_LINES);
    a.run = run;
    a.tail = tail;
    pushRun(c, run);
    c.status = 'running';
    c.error = null;
    c.statusDetail = 'Starting the collector';
    if (c.schedule.everyHours !== null) c.schedule.nextRunAt = startedAt + c.schedule.everyHours * this.opts.hourMs;
    this.changed(entry);
    await this.persist(entry);

    const log = (line: string) => {
      tail.push(`${line}\n`);
      run.logTail = tail.toString();
      this.changed(entry);
    };
    const addError = (message: string) => {
      const text = truncateText(message, 500);
      if (run.errors.length < MAX_RUN_ERRORS && !run.errors.includes(text)) run.errors.push(text);
    };

    let exitProblem: string | null = null;
    if (c.entrypoint) {
      const command = await this.prepareCommand(entry, a, log);
      this.throwIfStopping(a);
      const args = ['--max-items', String(c.maxItemsPerRun)];
      log(`$ ${c.entrypoint} ${args.join(' ')}  (${command.description})`);
      this.setDetail(entry, 'Collecting');
      const res = await runCollector({
        command,
        folder: c.folder,
        entrypoint: c.entrypoint,
        args,
        signal: a.controller.signal,
        timeoutMs: this.opts.runTimeoutMs,
        onEvent: (event) => {
          if (event.type === 'progress') {
            this.setDetail(entry, `Collecting — ${plural(event.items, 'new item')}${event.source ? ` (${event.source})` : ''}`);
          } else if (event.type === 'log') {
            log(event.message);
          } else {
            const message = event.source ? `${event.source}: ${event.message}` : event.message;
            addError(message);
            log(`ERROR ${message}`);
          }
        },
        onLine: log,
      });
      this.throwIfStopping(a);
      if (res.spawnError) throw new CollectorFailure(`The collector could not be started: ${res.spawnError}`);
      if (res.timedOut) exitProblem = `The collector ran longer than ${Math.round(this.opts.runTimeoutMs / 60_000)} minutes and was stopped.`;
      else if (res.exitCode !== 0) exitProblem = `The collector exited with code ${res.exitCode}.`;
      if (exitProblem) {
        addError(exitProblem);
        log(exitProblem);
      }
    }

    run.status = 'converting';
    c.status = 'converting';
    this.setDetail(entry, 'Looking for new items');
    await this.convertNewItems(entry, a, run, dataset.kind, log, addError);
    await this.synthesize(entry, a, run, dataset.kind, log, addError);

    run.status = exitProblem ? 'failed' : 'completed';
    run.endedAt = Date.now();
    run.logTail = tail.toString();
    a.run = null;
    a.tail = null;
    c.status = exitProblem ? 'failed' : 'idle';
    c.error = exitProblem;
    c.statusDetail = `${plural(run.newItems, 'new item')} → ${plural(run.newExamples, 'new example')}${run.duplicates ? ` · ${plural(run.duplicates, 'duplicate')}` : ''}`;
    c.schedule.nextRunAt = c.schedule.everyHours !== null ? run.endedAt + c.schedule.everyHours * this.opts.hourMs : null;
  }

  private async convertNewItems(
    entry: Entry,
    a: Active,
    run: CollectorRun,
    kind: DatasetKind,
    log: (line: string) => void,
    addError: (message: string) => void,
  ): Promise<void> {
    const c = entry.data;
    const itemsFile = path.join(c.folder, 'raw', 'items.jsonl');
    const seen = await readLineSet(this.files.seen(c.id));
    const scan = await scanItems(itemsFile, c.engine.processedBytes, seen, c.maxItemsPerRun);
    if (scan.size === 0) {
      log('No raw items yet (raw/items.jsonl is empty or missing).');
      return;
    }
    if (c.engine.processedBytes > scan.size) log('raw/items.jsonl was rewritten — scanning it from the start (known items are skipped).');
    if (scan.invalid > 0) addError(`${plural(scan.invalid, 'line')} in raw/items.jsonl ${scan.invalid === 1 ? 'was' : 'were'} not a valid item and ${scan.invalid === 1 ? 'was' : 'were'} skipped.`);
    if (scan.entries.length === 0) return;

    const ollama = this.deps.getOllama();
    if (scan.newCount > 0) await this.requireModel(ollama, c.teacherModel, 'teacher');
    const hashes = scan.newCount > 0 ? await this.deps.datasets.exampleHashes(c.datasetId) : new Set<string>();
    const ctx: ConvertContext = {
      description: c.description,
      exampleFormat: c.plan?.exampleFormat ?? '',
      kind,
      pairs: c.pairsPerItem,
      signal: a.controller.signal,
    };
    let processed = 0;
    let skipped = 0;
    let failures = 0;
    let lastFailure = '';
    this.setDetail(entry, `Converting ${plural(scan.newCount, 'new item')} with ${c.teacherModel}`);

    const commit = async (batch: ScanEntry[]) => {
      const fresh = batch.filter((e): e is Extract<ScanEntry, { kind: 'new' }> => e.kind === 'new');
      const results = await mapLimit(
        fresh,
        2,
        async (e): Promise<ItemConversion | null> => {
          try {
            return await convertItem(ollama, c.teacherModel, e.item, ctx);
          } catch (err) {
            if (isAbortError(err) || a.controller.signal.aborted) throw err;
            if (err instanceof OllamaError && err.code !== 'other') throw new CollectorFailure(`The teacher model failed: ${err.message}`);
            failures++;
            lastFailure = errorMessage(err);
            return null;
          }
        },
        a.controller.signal,
      );
      this.throwIfStopping(a);
      const examples: TrainingExample[] = [];
      for (const r of results) {
        if (!r) continue;
        if (r.skipped) skipped++;
        for (const ex of r.examples) {
          const hash = exampleHash(ex);
          if (hashes.has(hash)) continue;
          hashes.add(hash);
          examples.push(ex);
        }
      }
      if (examples.length > 0) {
        try {
          await this.deps.datasets.appendExamples(c.datasetId, examples, { kind: 'collector', collectorId: c.id });
        } catch (err) {
          throw new CollectorFailure(`Could not add examples to the dataset: ${errorMessage(err)}`);
        }
      }
      const ids = batch.flatMap((e) => (e.kind === 'new' ? [e.item.id] : e.kind === 'duplicate' ? [e.id] : []));
      await appendLines(this.files.seen(c.id), ids);
      const duplicates = batch.filter((e) => e.kind === 'duplicate').length;
      c.engine.processedBytes = batch[batch.length - 1].end;
      run.newItems += fresh.length;
      run.duplicates += duplicates;
      run.newExamples += examples.length;
      c.totalItems += fresh.length;
      c.totalExamples += examples.length;
      processed += fresh.length;
      this.setDetail(entry, `Converting — ${processed} / ${scan.newCount} new items · ${plural(run.newExamples, 'example')}`);
      await this.persist(entry);
    };

    let batch: ScanEntry[] = [];
    let batchNew = 0;
    for (const e of scan.entries) {
      batch.push(e);
      if (e.kind === 'new') batchNew++;
      if (batchNew >= CONVERT_BATCH) {
        await commit(batch);
        batch = [];
        batchNew = 0;
      }
    }
    if (batch.length > 0) await commit(batch);

    log(
      `Converted ${plural(processed, 'new item')} into ${plural(run.newExamples, 'example')}${skipped ? ` (${skipped} skipped by the teacher)` : ''}${scan.duplicates ? ` · ${plural(scan.duplicates, 'duplicate item')}` : ''}.`,
    );
    if (failures > 0) addError(`${plural(failures, 'item')} could not be converted: ${lastFailure}`);
    if (scan.more) log(`More new items are waiting in raw/items.jsonl; they are converted in the next run (at most ${c.maxItemsPerRun} per run).`);
  }

  private async synthesize(
    entry: Entry,
    a: Active,
    run: CollectorRun,
    kind: DatasetKind,
    log: (line: string) => void,
    addError: (message: string) => void,
  ): Promise<void> {
    const c = entry.data;
    const sources = c.plan ? approvedSources(c.plan).filter((s) => s.kind === 'synthetic') : [];
    if (sources.length === 0) return;
    const ollama = this.deps.getOllama();
    await this.requireModel(ollama, c.teacherModel, 'teacher');
    const history = await readLines(this.files.synthetic(c.id));
    const hashes = await this.deps.datasets.exampleHashes(c.datasetId);
    const count = Math.max(1, Math.min(this.opts.syntheticPerRun, c.maxItemsPerRun));
    for (const source of sources) {
      this.throwIfStopping(a);
      this.setDetail(entry, `Generating synthetic examples about "${truncateText(source.target, 60)}"`);
      let result: Awaited<ReturnType<typeof generateSynthetic>>;
      try {
        result = await generateSynthetic(ollama, c.teacherModel, source.target, count, kind, history, a.controller.signal);
      } catch (err) {
        if (isAbortError(err) || a.controller.signal.aborted) throw err;
        if (err instanceof OllamaError && err.code !== 'other') throw new CollectorFailure(`The teacher model failed: ${err.message}`);
        addError(`${source.id}: ${errorMessage(err)}`);
        continue;
      }
      this.throwIfStopping(a);
      const fresh = result.examples.filter((ex) => {
        const hash = exampleHash(ex);
        if (hashes.has(hash)) return false;
        hashes.add(hash);
        return true;
      });
      if (fresh.length > 0) {
        try {
          await this.deps.datasets.appendExamples(c.datasetId, fresh, { kind: 'collector', collectorId: c.id });
        } catch (err) {
          throw new CollectorFailure(`Could not add examples to the dataset: ${errorMessage(err)}`);
        }
      }
      await appendLines(this.files.synthetic(c.id), result.prompts);
      history.push(...result.prompts);
      run.newItems += result.prompts.length;
      run.newExamples += fresh.length;
      c.totalItems += result.prompts.length;
      c.totalExamples += fresh.length;
      log(`${source.id}: generated ${plural(result.prompts.length, 'prompt')} → ${plural(fresh.length, 'new example')}.`);
      if (result.failures > 0) addError(`${source.id}: the teacher failed to answer ${plural(result.failures, 'prompt')}.`);
      this.changed(entry);
      await this.persist(entry);
    }
    await capLineFile(this.files.synthetic(c.id), 4000, 3000).catch(() => {});
  }

  // ───────── schedule ─────────

  private clearTimer(entry: Entry): void {
    if (entry.timer) clearTimeout(entry.timer);
    entry.timer = null;
  }

  private arm(entry: Entry): void {
    this.clearTimer(entry);
    const c = entry.data;
    if (this.closed || entry.deleted || entry.active) return;
    if (!c.engine.built || c.schedule.everyHours === null || c.schedule.nextRunAt === null || c.status === 'stopped') return;
    const delay = Math.max(0, c.schedule.nextRunAt - Date.now());
    entry.timer = setTimeout(
      () => {
        entry.timer = null;
        if (this.closed || entry.deleted || entry.active) return;
        if (c.schedule.nextRunAt !== null && c.schedule.nextRunAt - Date.now() > 1000) {
          this.arm(entry);
          return;
        }
        this.startRun(entry, 'schedule');
      },
      Math.min(delay, MAX_TIMER_MS),
    );
    entry.timer.unref?.();
  }

  /** Repairs state left by a crash and re-arms schedules; a run missed while the app was closed runs once soon. */
  recover(): void {
    if (this.recovered || this.closed) return;
    this.recovered = true;
    const now = Date.now();
    for (const entry of this.entries.values()) {
      if (entry.active) continue;
      const c = entry.data;
      let dirty = false;
      for (const run of c.runs) {
        if (run.endedAt === null || run.status === 'running' || run.status === 'converting') {
          run.status = 'failed';
          run.endedAt ??= now;
          if (!run.errors.includes(INTERRUPTED)) run.errors.push(INTERRUPTED);
          dirty = true;
        }
      }
      if (c.status === 'running' || c.status === 'converting') {
        dirty = true;
        if (c.engine.built) {
          c.status = 'idle';
          c.statusDetail = INTERRUPTED;
        } else {
          c.status = 'failed';
          c.statusDetail = null;
          c.error = `${INTERRUPTED} Press RUN NOW to continue.`;
        }
      } else if (c.status === 'planning' || c.status === 'building') {
        dirty = true;
        c.status = 'failed';
        c.statusDetail = null;
        c.error = `${INTERRUPTED} Press RUN NOW to continue.`;
      }
      if (c.engine.built && c.schedule.everyHours !== null && c.status !== 'stopped') {
        if (c.schedule.nextRunAt === null) {
          c.schedule.nextRunAt = now + c.schedule.everyHours * this.opts.hourMs;
          dirty = true;
        } else if (c.schedule.nextRunAt <= now) {
          c.schedule.nextRunAt = now + this.opts.startupDelayMs;
          dirty = true;
        }
      }
      if (dirty) {
        this.changed(entry);
        void this.persist(entry);
      }
      this.arm(entry);
    }
  }

  /** Stops every activity (runs become "interrupted"), clears timers and flushes state. */
  shutdown(): Promise<void> {
    if (!this.closing) {
      this.closing = (async () => {
        this.closed = true;
        const entries = [...this.entries.values()];
        for (const entry of entries) this.clearTimer(entry);
        await Promise.allSettled(entries.filter((e) => e.active).map((e) => this.stopActive(e, e.active!, 'shutdown')));
        for (const entry of entries) entry.throttle.flush();
        await Promise.allSettled(entries.map((e) => this.persist(e)));
      })();
    }
    return this.closing;
  }
}

function formatEvent(event: CollectorEvent): string {
  switch (event.type) {
    case 'progress':
      return `progress: ${plural(event.items, 'item')}${event.source ? ` (${event.source})` : ''}`;
    case 'log':
      return event.message;
    case 'error':
      return `ERROR ${event.source ? `${event.source}: ` : ''}${event.message}`;
  }
}
