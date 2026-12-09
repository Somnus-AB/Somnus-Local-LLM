import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import express from 'express';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { DataCollector } from '../../src/shared/collector';
import { errorHandler } from '../../src/server/security';
import { createCollectorService, type CollectorServiceHandle } from '../../src/server/training/collector';
import { findSystemPython, USER_AGENT } from '../../src/server/training/collector/runtime';
import {
  BROKEN_NODE_COLLECTOR,
  NODE_COLLECTOR,
  PYTHON_COLLECTOR,
  createFakeDatasets,
  createHarness,
  createTeacher,
  isProcessAlive,
  makeTempDir,
  removeDir,
  waitFor,
  waitForCollector,
  writeSourceData,
  writesProgram,
  type Harness,
} from './collector-fakes';
import { schemaKeys } from './training-fakes';

const systemPython = await findSystemPython();

let tmp: string;
let services: CollectorServiceHandle[];
let server: http.Server | null;

beforeEach(() => {
  tmp = makeTempDir('lc-collector-');
  services = [];
  server = null;
});

afterEach(async () => {
  if (server) await new Promise<void>((resolve) => server!.close(() => resolve()));
  for (const s of services) await s.shutdown();
  removeDir(tmp);
});

function start(h: Harness): CollectorServiceHandle {
  const svc = createCollectorService(h.deps);
  services.push(svc);
  svc.recover();
  return svc;
}

const ROWS = [
  { url: 'https://example.com/a', title: 'Alpha', text: 'Alpha wins the election.' },
  { url: 'https://example.com/b', title: 'Beta', text: 'Beta opens a new bridge.' },
  // same headline and text at another URL: a new item, but its examples are duplicates of Beta's
  { url: 'https://example.com/b-copy', title: 'Beta', text: 'Beta opens a new bridge.' },
];

async function createAndPlan(svc: CollectorServiceHandle, extra: Record<string, unknown> = {}): Promise<DataCollector> {
  const created = await svc.manager.create({
    description: 'Swedish news headlines with summaries',
    urls: ['https://example.com/news'],
    teacherModel: 'teacher',
    builderModel: 'builder',
    runtime: 'node',
    maxItemsPerRun: 50,
    ...extra,
  });
  return waitForCollector(() => svc.manager.get(created.id), (c) => c.status === 'awaiting_approval' || c.status === 'failed', 'the plan');
}

async function buildCollector(h: Harness, svc: CollectorServiceHandle, extra: Record<string, unknown> = {}, rows = ROWS): Promise<DataCollector> {
  const planned = await createAndPlan(svc, extra);
  expect(planned.status).toBe('awaiting_approval');
  writeSourceData(planned.folder, rows);
  await svc.manager.approve(planned.id, { approvedSourceIds: ['s1', 's3'] });
  return waitForCollector(() => svc.manager.get(planned.id), (c) => (c.status === 'idle' || c.status === 'failed') && c.runs.length >= 1, 'the first run', 25_000);
}

describe('data collector pipeline', () => {
  it('plans, builds with the polite prompt, runs, converts and dedupes across runs', async () => {
    const h = createHarness({ dataDir: tmp, handler: writesProgram('collector.mjs', NODE_COLLECTOR) });
    const svc = start(h);
    const planned = await createAndPlan(svc);
    expect(h.searches).toEqual(['swedish news', 'headlines']);
    expect(planned.plan!.sources.map((s) => s.target)).toEqual(['https://example.com/feed.xml', 'https://example.org/private-forum', 'https://example.com/news']);
    const dataset = h.datasets.get(planned.datasetId)!;
    expect(dataset.name).toBe('Swedish news headlines with summaries');
    expect(planned.folder).toBe(path.join(tmp, 'training', 'datasets', dataset.id, 'collector'));
    expect(svc.list().map((c) => c.id)).toEqual([planned.id]);

    writeSourceData(planned.folder, ROWS);
    const approving = await svc.manager.approve(planned.id, { approvedSourceIds: ['s1', 's3'] });
    expect(approving.status).toBe('building');
    const built = await waitForCollector(() => svc.manager.get(planned.id), (c) => c.status === 'idle' || c.status === 'failed', 'the build', 25_000);
    expect(built.error).toBeNull();
    expect(built.status).toBe('idle');

    // builder call: hidden session, bypass, approved sources only
    expect(h.runs.calls).toHaveLength(1);
    const call = h.runs.calls[0];
    expect(call.opts?.permissionMode).toBe('bypass');
    expect(call.text).toContain('https://example.com/feed.xml');
    expect(call.text).toContain('https://example.com/news');
    expect(call.text).not.toContain('private-forum');
    expect(call.text).toContain(USER_AGENT);
    expect(call.text).toContain('robots.txt');
    const session = h.sessions.get(call.sessionId)!;
    expect(session.origin).toEqual({ kind: 'collector', collectorId: planned.id, datasetId: planned.datasetId });
    expect(session.workspace).toBe(planned.folder);
    expect(session.settings.model).toBe('builder');
    expect(built.sessionId).toBe(call.sessionId);
    expect(built.plan!.sources.map((s) => s.approved)).toEqual([true, false, true]);

    // engine test run (dry run) + first collection run
    expect(fs.existsSync(path.join(planned.folder, 'pid-dry.txt'))).toBe(true);
    expect(built.entrypoint).toBe('collector.mjs');
    expect(built.runs).toHaveLength(1);
    expect(built.runs[0]).toMatchObject({ trigger: 'build', status: 'completed', newItems: 3, newExamples: 4, duplicates: 0 });
    expect(built.runs[0].logTail).toContain('starting');
    expect(built.totalItems).toBe(3);
    expect(built.totalExamples).toBe(4);
    expect(h.datasets.rows.get(planned.datasetId)).toHaveLength(4);
    expect(h.datasets.get(planned.datasetId)!.sources).toEqual([{ kind: 'collector', collectorId: planned.id }]);
    // broadcasts are throttled (short phases may be coalesced), but the trailing update always carries the final state
    await waitFor(() => {
      const updates = h.updates(planned.id);
      const last = updates[updates.length - 1];
      return !!last && last.status === 'idle' && last.runs.length === 1 && last.runs[0].status === 'completed';
    }, 5000, 'the final collector_updated');
    const stored = JSON.parse(fs.readFileSync(path.join(tmp, 'training', 'collectors', `${planned.id}.json`), 'utf8'));
    expect(stored.engine.built).toBe(true);
    expect(stored.engine.processedBytes).toBe(fs.statSync(path.join(planned.folder, 'raw', 'items.jsonl')).size);

    // new data at the source → only the new items are converted
    writeSourceData(planned.folder, [
      ...ROWS,
      { url: 'https://example.com/c', title: 'Gamma', text: 'Gamma rain expected.' },
      { url: 'https://example.com/d', title: 'Delta', text: 'Delta trains delayed.' },
    ]);
    await svc.manager.runNow(planned.id);
    const second = await waitForCollector(() => svc.manager.get(planned.id), (c) => c.status === 'idle' && c.runs.length === 2, 'the second run');
    expect(second.runs[1]).toMatchObject({ trigger: 'manual', status: 'completed', newItems: 2, newExamples: 4, duplicates: 0 });
    expect(second.totalItems).toBe(5);
    expect(h.datasets.rows.get(planned.datasetId)).toHaveLength(8);

    // a collector that forgets its state writes everything again → all duplicates, nothing converted
    fs.writeFileSync(path.join(planned.folder, 'ignore-state.flag'), '');
    const teacherCalls = h.ollama.calls.length;
    await svc.manager.runNow(planned.id);
    const third = await waitForCollector(() => svc.manager.get(planned.id), (c) => c.status === 'idle' && c.runs.length === 3, 'the third run');
    expect(third.runs[2]).toMatchObject({ newItems: 0, newExamples: 0, duplicates: 5 });
    expect(h.ollama.calls.length).toBe(teacherCalls);
    expect(third.totalExamples).toBe(8);
  });

  it('asks the builder to repair a failing test run in the same session', async () => {
    const h = createHarness({
      dataDir: tmp,
      handler: writesProgram('collector.mjs', (index) => (index === 0 ? BROKEN_NODE_COLLECTOR : NODE_COLLECTOR)),
    });
    const svc = start(h);
    const built = await buildCollector(h, svc);
    expect(built.status).toBe('idle');
    expect(h.runs.calls).toHaveLength(2);
    expect(h.runs.calls[1].sessionId).toBe(h.runs.calls[0].sessionId);
    expect(h.runs.calls[1].text).toContain('it exited with code 2');
    expect(h.runs.calls[1].text).toContain('SyntaxError: something is wrong');
    expect(built.runs[0].newItems).toBe(3);
  });

  it('fails clearly when the repaired collector still fails, and RUN NOW rebuilds', async () => {
    const h = createHarness({ dataDir: tmp, handler: writesProgram('collector.mjs', BROKEN_NODE_COLLECTOR) });
    const svc = start(h);
    const planned = await createAndPlan(svc);
    writeSourceData(planned.folder, ROWS);
    await svc.manager.approve(planned.id, { approvedSourceIds: ['s1'] });
    const failed = await waitForCollector(() => svc.manager.get(planned.id), (c) => c.status === 'failed', 'the failed build', 25_000);
    expect(h.runs.calls).toHaveLength(2);
    expect(failed.error).toContain("The collector's test run failed: it exited with code 2");
    expect(failed.error).toContain('SyntaxError: something is wrong');
    expect(failed.runs).toHaveLength(0);

    h.runs.handler = writesProgram('collector.mjs', NODE_COLLECTOR);
    const rebuilding = await svc.manager.runNow(planned.id);
    expect(rebuilding.status).toBe('building');
    const rebuilt = await waitForCollector(() => svc.manager.get(planned.id), (c) => c.status === 'idle' && c.runs.length === 1, 'the rebuild', 25_000);
    expect(h.runs.calls).toHaveLength(3);
    expect(rebuilt.runs[0]).toMatchObject({ trigger: 'build', newItems: 3 });
  });

  it('marks a run failed when the collector crashes, keeping the schedule', async () => {
    const h = createHarness({ dataDir: tmp, handler: writesProgram('collector.mjs', NODE_COLLECTOR) });
    const svc = start(h);
    const built = await buildCollector(h, svc, { everyHours: 24 });
    fs.writeFileSync(path.join(built.folder, 'fail.flag'), '');
    await svc.manager.runNow(built.id);
    const crashed = await waitForCollector(() => svc.manager.get(built.id), (c) => c.status === 'failed' && c.runs.length === 2, 'the crash');
    expect(crashed.runs[1].status).toBe('failed');
    expect(crashed.runs[1].errors).toContain('The collector exited with code 3.');
    expect(crashed.runs[1].logTail).toContain('boom: the collector crashed');
    expect(crashed.error).toBe('The collector exited with code 3.');
    expect(crashed.schedule.nextRunAt).toBeGreaterThan(Date.now() + 23 * 3_600_000);
  });

  it('stop kills the running collector process tree', async () => {
    const h = createHarness({ dataDir: tmp, handler: writesProgram('collector.mjs', NODE_COLLECTOR) });
    const svc = start(h);
    const built = await buildCollector(h, svc, { everyHours: 6 });
    const pidFile = path.join(built.folder, 'pid.txt');
    fs.rmSync(pidFile, { force: true });
    fs.writeFileSync(path.join(built.folder, 'slow.flag'), '');
    writeSourceData(built.folder, [...ROWS, { url: 'https://example.com/z', title: 'Zeta', text: 'Zeta news.' }]);
    const sizeBefore = fs.statSync(path.join(built.folder, 'raw', 'items.jsonl')).size;
    await svc.manager.runNow(built.id);
    await waitFor(() => fs.existsSync(pidFile) && svc.manager.get(built.id)!.statusDetail?.startsWith('Collecting') === true, 15_000, 'the slow collector');
    const pid = Number(fs.readFileSync(pidFile, 'utf8'));
    expect(isProcessAlive(pid)).toBe(true);
    const stopped = await svc.manager.stop(built.id);
    expect(stopped.status).toBe('stopped');
    expect(stopped.runs[1].status).toBe('stopped');
    expect(stopped.schedule.nextRunAt).toBeNull();
    await waitFor(() => !isProcessAlive(pid), 5000, 'the collector process to exit');
    expect(fs.statSync(path.join(built.folder, 'raw', 'items.jsonl')).size).toBe(sizeBefore);
    expect(h.datasets.rows.get(built.datasetId)).toHaveLength(4);

    // RUN NOW resumes (and re-arms the schedule after the run)
    fs.rmSync(path.join(built.folder, 'slow.flag'));
    await svc.manager.runNow(built.id);
    const resumed = await waitForCollector(() => svc.manager.get(built.id), (c) => c.status === 'idle' && c.runs.length === 3, 'the resumed run');
    expect(resumed.runs[2].newItems).toBe(1);
    expect(resumed.schedule.nextRunAt).not.toBeNull();
  });

  it('stop during building aborts the child run', async () => {
    const h = createHarness({ dataDir: tmp, handler: (_call, ctx) => ctx.waitForAbort() });
    const svc = start(h);
    const planned = await createAndPlan(svc);
    await svc.manager.approve(planned.id, { approvedSourceIds: ['s1'] });
    await waitFor(() => h.runs.calls.length === 1, 10_000, 'the builder to start');
    const stopped = await svc.manager.stop(planned.id);
    expect(stopped.status).toBe('stopped');
    expect(h.runs.aborted).toEqual([h.runs.calls[0].sessionId]);
    expect(stopped.runs).toHaveLength(0);
    expect(stopped.entrypoint).toBeNull();
  });

  it('revise sends the instruction to the same session and test-runs again; before approval it re-plans', async () => {
    const h = createHarness({ dataDir: tmp, handler: writesProgram('collector.mjs', NODE_COLLECTOR) });
    const svc = start(h);
    const built = await buildCollector(h, svc);
    fs.rmSync(path.join(built.folder, 'pid-dry.txt'));
    await expect(svc.manager.revise(built.id, { instruction: '' })).rejects.toMatchObject({ status: 400 });
    const revising = await svc.manager.revise(built.id, { instruction: 'Also collect the sports feed' });
    expect(revising.status).toBe('building');
    await expect(svc.manager.runNow(built.id)).rejects.toMatchObject({ status: 409 });
    const revised = await waitForCollector(() => svc.manager.get(built.id), (c) => c.status === 'idle' || c.status === 'failed', 'the revision');
    expect(revised.status).toBe('idle');
    expect(revised.statusDetail).toBe('Updated: Also collect the sports feed');
    expect(h.runs.calls).toHaveLength(2);
    expect(h.runs.calls[1].sessionId).toBe(h.runs.calls[0].sessionId);
    expect(h.runs.calls[1].text).toContain('"Also collect the sports feed"');
    expect(fs.existsSync(path.join(built.folder, 'pid-dry.txt'))).toBe(true);
    expect(revised.runs).toHaveLength(1);

    // a different builder model gets a fresh session
    await svc.manager.update(built.id, { builderModel: 'teacher' });
    await svc.manager.revise(built.id, { instruction: 'Skip opinion pieces' });
    await waitForCollector(() => svc.manager.get(built.id), (c) => c.status === 'idle' && h.runs.calls.length === 3, 'the second revision');
    expect(h.runs.calls[2].sessionId).not.toBe(h.runs.calls[0].sessionId);
    expect(h.sessions.get(h.runs.calls[2].sessionId)!.settings.model).toBe('teacher');

    // not built yet → the feedback goes into a new plan
    const other = await createAndPlan(svc, { description: 'PostgreSQL questions and expert answers' });
    await svc.manager.revise(other.id, { instruction: 'Only use RSS feeds' });
    const replanned = await waitForCollector(() => svc.manager.get(other.id), (c) => c.status === 'awaiting_approval' && h.ollama.calls.filter((r) => schemaKeys(r).includes('sources') && r.messages[1].content.includes('Only use RSS feeds')).length === 1, 'the new plan');
    expect(replanned.plan).not.toBeNull();
  });

  it('runs synthetic-only plans without a builder', async () => {
    const h = createHarness({
      dataDir: tmp,
      handler: () => {
        throw new Error('the builder must not run');
      },
      ollama: createTeacher({ plan: { summary: 's', sources: [{ kind: 'synthetic', target: 'news literacy', why: 'no public data' }], exampleFormat: 'f', risks: [] } }),
      options: { syntheticPerRun: 3 },
    });
    const svc = start(h);
    const planned = await svc.manager.create({ description: 'Questions about news literacy', teacherModel: 'teacher', builderModel: 'builder' });
    const ready = await waitForCollector(() => svc.manager.get(planned.id), (c) => c.status === 'awaiting_approval', 'the plan');
    await svc.manager.approve(ready.id, { approvedSourceIds: ['s1'] });
    const done = await waitForCollector(() => svc.manager.get(planned.id), (c) => c.status === 'idle' && c.runs.length === 1, 'the synthetic run');
    expect(h.runs.calls).toHaveLength(0);
    expect(done.entrypoint).toBeNull();
    expect(done.runs[0]).toMatchObject({ trigger: 'build', status: 'completed', newItems: 3, newExamples: 3 });
    expect(h.datasets.rows.get(done.datasetId)).toHaveLength(3);
    await svc.manager.runNow(done.id);
    const again = await waitForCollector(() => svc.manager.get(planned.id), (c) => c.status === 'idle' && c.runs.length === 2, 'the second synthetic run');
    expect(again.runs[1]).toMatchObject({ newItems: 0, newExamples: 0 });
  });

  it('fails planning with a clear error for a missing teacher or unusable plans', async () => {
    const h = createHarness({ dataDir: tmp, handler: writesProgram('collector.mjs', NODE_COLLECTOR), ollama: createTeacher({ planReply: 'I cannot do JSON' }) });
    const svc = start(h);
    const missing = await createAndPlan(svc, { teacherModel: 'not-installed' });
    expect(missing.status).toBe('failed');
    expect(missing.error).toContain('"not-installed" is not installed');
    const bad = await createAndPlan(svc, { description: 'Another request for data', datasetName: 'Other' });
    expect(bad.status).toBe('failed');
    expect(bad.error).toContain('did not return usable JSON');
    await expect(svc.manager.approve(bad.id, { approvedSourceIds: ['s1'] })).rejects.toMatchObject({ status: 409 });
  });
});

describe('data collector schedule & recovery', () => {
  it('runs on its schedule, and a restart runs a missed run once shortly after start', async () => {
    const datasets = createFakeDatasets();
    const h = createHarness({ dataDir: tmp, datasets, handler: writesProgram('collector.mjs', NODE_COLLECTOR), options: { hourMs: 1500 } });
    const svc = start(h);
    const built = await buildCollector(h, svc, { everyHours: 1 });
    expect(built.status).toBe('idle');
    expect(built.schedule.nextRunAt).toBeGreaterThan(Date.now());
    const scheduled = await waitForCollector(() => svc.manager.get(built.id), (c) => c.runs.length === 2 && c.status === 'idle', 'the scheduled run', 15_000);
    expect(scheduled.runs[1].trigger).toBe('schedule');
    expect(scheduled.runs[1].newItems).toBe(0);
    await svc.shutdown();

    // simulate a crash in the middle of a run with the next run already due
    const file = path.join(tmp, 'training', 'collectors', `${built.id}.json`);
    const stored = JSON.parse(fs.readFileSync(file, 'utf8'));
    stored.status = 'running';
    stored.schedule.nextRunAt = Date.now() - 60_000;
    stored.runs.push({ id: 'run_crashed', trigger: 'manual', startedAt: Date.now() - 1000, endedAt: null, status: 'running', newItems: 0, newExamples: 0, duplicates: 0, errors: [], logTail: '' });
    fs.writeFileSync(file, JSON.stringify(stored));

    const h2 = createHarness({ dataDir: tmp, datasets, handler: writesProgram('collector.mjs', NODE_COLLECTOR), options: { hourMs: 3_600_000, startupDelayMs: 100 } });
    const svc2 = createCollectorService(h2.deps);
    services.push(svc2);
    expect(svc2.manager.get(built.id)!.status).toBe('running');
    svc2.recover();
    svc2.recover();
    const recovered = svc2.manager.get(built.id)!;
    expect(recovered.status).toBe('idle');
    expect(recovered.runs[2]).toMatchObject({ id: 'run_crashed', status: 'failed' });
    expect(recovered.runs[2].errors[0]).toContain('Interrupted');
    expect(recovered.schedule.nextRunAt).toBeLessThanOrEqual(Date.now() + 100);
    const caughtUp = await waitForCollector(() => svc2.manager.get(built.id), (c) => c.runs.length === 4 && c.status === 'idle', 'the missed run', 15_000);
    expect(caughtUp.runs[3].trigger).toBe('schedule');
    expect(caughtUp.schedule.nextRunAt).toBeGreaterThan(Date.now() + 3_000_000);
    await new Promise((r) => setTimeout(r, 400));
    expect(svc2.manager.get(built.id)!.runs).toHaveLength(4);
  });

  it('shutdown interrupts a run; schedule changes re-arm; stopping an idle schedule pauses it', async () => {
    const h = createHarness({ dataDir: tmp, handler: writesProgram('collector.mjs', NODE_COLLECTOR), options: { hourMs: 60_000 } });
    const svc = start(h);
    const built = await buildCollector(h, svc);
    expect(built.schedule).toEqual({ everyHours: null, nextRunAt: null });
    const scheduled = await svc.manager.update(built.id, { everyHours: 2 });
    expect(scheduled.schedule.everyHours).toBe(2);
    expect(scheduled.schedule.nextRunAt).toBeGreaterThan(Date.now() + 100_000);
    const paused = await svc.manager.stop(built.id);
    expect(paused.status).toBe('stopped');
    expect(paused.schedule.nextRunAt).toBeNull();
    const resumed = await svc.manager.update(built.id, { everyHours: 1 });
    expect(resumed.status).toBe('idle');
    expect(resumed.schedule.nextRunAt).not.toBeNull();
    expect((await svc.manager.update(built.id, { everyHours: null })).schedule).toEqual({ everyHours: null, nextRunAt: null });

    fs.writeFileSync(path.join(built.folder, 'slow.flag'), '');
    writeSourceData(built.folder, [...ROWS, { url: 'https://example.com/q', title: 'Q', text: 'Quiet day.' }]);
    const pidFile = path.join(built.folder, 'pid.txt');
    fs.rmSync(pidFile, { force: true });
    await svc.manager.runNow(built.id);
    await waitFor(() => fs.existsSync(pidFile), 15_000, 'the slow collector');
    const pid = Number(fs.readFileSync(pidFile, 'utf8'));
    await svc.shutdown();
    await waitFor(() => !isProcessAlive(pid), 5000, 'the collector process to exit');
    const stored = JSON.parse(fs.readFileSync(path.join(tmp, 'training', 'collectors', `${built.id}.json`), 'utf8'));
    expect(stored.status).toBe('idle');
    expect(stored.runs[1].status).toBe('failed');
    expect(stored.runs[1].errors[0]).toContain('Interrupted');
    await expect(svc.manager.runNow(built.id)).rejects.toMatchObject({ status: 503 });
  });
});

describe.skipIf(!systemPython)('data collector with a real Python program', () => {
  it('builds and runs collector.py with the system Python', async () => {
    const h = createHarness({
      dataDir: tmp,
      handler: writesProgram('collector.py', PYTHON_COLLECTOR),
      options: { python: async () => systemPython },
    });
    const svc = start(h);
    const built = await buildCollector(h, svc, { runtime: 'python' });
    expect(built.error).toBeNull();
    expect(built.entrypoint).toBe('collector.py');
    expect(built.runs[0]).toMatchObject({ status: 'completed', newItems: 3, newExamples: 4 });
    await svc.manager.runNow(built.id);
    const again = await waitForCollector(() => svc.manager.get(built.id), (c) => c.status === 'idle' && c.runs.length === 2, 'the second run');
    expect(again.runs[1]).toMatchObject({ newItems: 0, duplicates: 0 });
  }, 60_000);
});

describe('data collector REST API', () => {
  async function listen(svc: CollectorServiceHandle): Promise<string> {
    const app = express();
    app.use(express.json());
    app.use('/api/training/collectors', svc.router);
    app.use(errorHandler);
    server = http.createServer(app);
    await new Promise<void>((resolve) => server!.listen(0, '127.0.0.1', () => resolve()));
    const address = server.address() as { port: number };
    return `http://127.0.0.1:${address.port}/api/training/collectors`;
  }

  async function call(method: string, url: string, body?: unknown): Promise<{ status: number; json: any }> {
    const res = await fetch(url, { method, headers: body === undefined ? {} : { 'content-type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) });
    return { status: res.status, json: await res.json() };
  }

  it('serves the collector routes with validation', async () => {
    const h = createHarness({ dataDir: tmp, handler: writesProgram('collector.mjs', NODE_COLLECTOR) });
    const svc = start(h);
    const base = await listen(svc);

    expect((await call('POST', base, {})).status).toBe(400);
    expect((await call('POST', base, { description: 'x', urls: ['ftp://nope'] })).status).toBe(400);
    expect((await call('POST', base, { description: 'Swedish news', everyHours: 1000 })).status).toBe(400);
    expect((await call('POST', base, { description: 'Swedish news', datasetId: 'ds_ffffffffffff' })).status).toBe(404);

    const created = await call('POST', base, { description: 'Swedish news headlines', teacherModel: 'teacher', builderModel: 'builder', runtime: 'node', everyHours: 6, datasetKind: 'preference' });
    expect(created.status).toBe(200);
    const id = created.json.id as string;
    expect(created.json.status).toBe('planning');
    expect(created.json.schedule).toEqual({ everyHours: 6, nextRunAt: null });
    expect(created.json.engine).toBeUndefined();
    expect(h.datasets.get(created.json.datasetId)!.kind).toBe('preference');

    expect((await call('GET', `${base}/col_000000000000`)).status).toBe(404);
    expect((await call('GET', `${base}/nonsense`)).status).toBe(404);
    const duplicate = await call('POST', base, { description: 'More news', datasetId: created.json.datasetId, teacherModel: 'teacher' });
    expect(duplicate.status).toBe(409);

    await waitForCollector(() => svc.manager.get(id), (c) => c.status === 'awaiting_approval', 'the plan');
    const list = await call('GET', base);
    expect(list.json.map((c: DataCollector) => c.id)).toEqual([id]);
    expect((await call('GET', `${base}/${id}`)).json.plan.sources.length).toBe(2);

    expect((await call('POST', `${base}/${id}/approve`, { approvedSourceIds: [] })).status).toBe(400);
    expect((await call('POST', `${base}/${id}/approve`, { approvedSourceIds: ['s9'] })).json.error).toContain('s9');
    expect((await call('POST', `${base}/${id}/run`)).status).toBe(409);

    const patched = await call('PATCH', `${base}/${id}`, { everyHours: null, pairsPerItem: 3, maxItemsPerRun: 10, urls: ['https://example.com/x'] });
    expect(patched.status).toBe(200);
    expect(patched.json).toMatchObject({ pairsPerItem: 3, maxItemsPerRun: 10, urls: ['https://example.com/x'], schedule: { everyHours: null, nextRunAt: null } });
    expect((await call('PATCH', `${base}/${id}`, { pairsPerItem: 50 })).status).toBe(400);
    expect((await call('PATCH', `${base}/${id}`, { teacherModel: '' })).status).toBe(400);

    const stop = await call('POST', `${base}/${id}/stop`);
    expect(stop.json.status).toBe('awaiting_approval');

    fs.writeFileSync(path.join(created.json.folder, 'marker.txt'), 'x');
    const deleted = await call('DELETE', `${base}/${id}`);
    expect(deleted.json).toEqual({ ok: true });
    expect(h.events.some((e) => e.type === 'collector_deleted' && e.collectorId === id)).toBe(true);
    expect((await call('GET', `${base}/${id}`)).status).toBe(404);
    expect(fs.existsSync(path.join(tmp, 'training', 'collectors', `${id}.json`))).toBe(false);
    expect(fs.existsSync(created.json.folder)).toBe(false);
    expect(h.datasets.get(created.json.datasetId)).toBeDefined();
  });

  it('throttles collector_updated to about 2 per second per collector by default', async () => {
    const h = createHarness({ dataDir: tmp, handler: writesProgram('collector.mjs', NODE_COLLECTOR), options: { eventThrottleMs: undefined } });
    const svc = start(h);
    const started = Date.now();
    const planned = await createAndPlan(svc);
    await new Promise((r) => setTimeout(r, 600));
    const elapsed = Date.now() - started;
    const updates = h.updates(planned.id);
    expect(updates.length).toBeGreaterThan(0);
    expect(updates.length).toBeLessThanOrEqual(Math.ceil(elapsed / 500) + 1);
    expect(updates[updates.length - 1].status).toBe('awaiting_approval');
  });
});
