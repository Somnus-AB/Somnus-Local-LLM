import { describe, expect, it } from 'vitest';
import type { CollectorPlanSource, CollectorRun, DataCollector } from '../../src/shared/collector';
import type { DatasetSource } from '../../src/shared/training';
import {
  canSubmitCollectorDraft,
  collectorActions,
  collectorChipText,
  collectorOfDataset,
  collectorRequestFromDraft,
  collectorStatusDetail,
  collectorStatusLabel,
  collectorTone,
  currentRun,
  emptyCollectorDraft,
  exampleSourceKey,
  exampleSourceOptions,
  formatEstimate,
  formatUntil,
  initialApproval,
  isCollectorActive,
  isDataCollector,
  lastFinishedRun,
  parseUrlList,
  planEstimate,
  runDurationMs,
  runTone,
  runsNewestFirst,
  scheduleChoices,
  scheduleLabel,
  sourceKindLabel,
  suggestDatasetName,
  toggleId,
  validateCollectorDraft,
} from '../../src/web/components/train/collector/collectorLogic';

const HOUR = 3_600_000;
const NOW = 1_800_000_000_000;

function run(id: string, startedAt: number, extra: Partial<CollectorRun> = {}): CollectorRun {
  return {
    id,
    trigger: 'manual',
    startedAt,
    endedAt: startedAt + 60_000,
    status: 'completed',
    newItems: 10,
    newExamples: 20,
    duplicates: 2,
    errors: [],
    logTail: '',
    ...extra,
  };
}

function collector(extra: Partial<DataCollector> = {}): DataCollector {
  return {
    id: 'c1',
    datasetId: 'd1',
    description: 'Swedish news headlines with summaries',
    status: 'idle',
    statusDetail: null,
    plan: null,
    urls: [],
    folder: 'C:\\data\\training\\datasets\\d1\\collector',
    runtime: 'python',
    entrypoint: 'collector.py',
    builderModel: 'qwen3.6:latest',
    teacherModel: 'qwen3.6:latest',
    sessionId: 's1',
    schedule: { everyHours: 24, nextRunAt: NOW + 4 * HOUR },
    maxItemsPerRun: 200,
    pairsPerItem: 2,
    runs: [],
    totalItems: 620,
    totalExamples: 1240,
    createdAt: 1,
    updatedAt: 2,
    error: null,
    ...extra,
  };
}

function source(id: string, extra: Partial<CollectorPlanSource> = {}): CollectorPlanSource {
  return { id, kind: 'website', target: `https://example.com/${id}`, why: 'relevant', estimatedItems: 100, approved: false, ...extra };
}

describe('collector logic — validation & status', () => {
  it('recognizes collector payloads', () => {
    expect(isDataCollector(collector())).toBe(true);
    expect(isDataCollector({ ...collector(), status: 'exploding' })).toBe(false);
    expect(isDataCollector({ ...collector(), runs: null })).toBe(false);
    expect(isDataCollector(null)).toBe(false);
    expect(isDataCollector({ id: 'x' })).toBe(false);
  });

  it('labels, tones and details', () => {
    expect(isCollectorActive('converting')).toBe(true);
    expect(isCollectorActive('awaiting_approval')).toBe(false);
    expect(collectorStatusLabel(collector())).toBe('Collecting');
    expect(collectorStatusLabel(collector({ schedule: { everyHours: null, nextRunAt: null } }))).toBe('Ready');
    expect(collectorStatusLabel(collector({ status: 'running' }))).toBe('Collecting now');
    expect(collectorTone(collector())).toBe('ok');
    expect(collectorTone(collector({ totalExamples: 0 }))).toBe('muted');
    expect(collectorTone(collector({ status: 'awaiting_approval' }))).toBe('warning');
    expect(collectorTone(collector({ status: 'building' }))).toBe('running');
    expect(collectorTone(collector({ status: 'failed' }))).toBe('error');
    expect(collectorStatusDetail(collector({ status: 'running', statusDetail: '  42 items  ' }))).toBe('42 items');
    expect(collectorStatusDetail(collector({ status: 'failed', error: 'robots.txt disallows /' }))).toBe('robots.txt disallows /');
    expect(collectorStatusDetail(collector({ status: 'idle', entrypoint: null }))).toBe('Not built yet.');
  });

  it('formats time until the next run', () => {
    expect(formatUntil(NOW + 10_000, NOW)).toBe('now');
    expect(formatUntil(NOW - HOUR, NOW)).toBe('now');
    expect(formatUntil(NOW + 5 * 60_000, NOW)).toBe('5m');
    expect(formatUntil(NOW + 4 * HOUR, NOW)).toBe('4h');
    expect(formatUntil(NOW + 4.5 * HOUR, NOW, true)).toBe('4h 30m');
    expect(formatUntil(NOW + 30 * HOUR, NOW)).toBe('30h');
    expect(formatUntil(NOW + 72 * HOUR, NOW)).toBe('3d');
    expect(formatUntil(Number.NaN, NOW)).toBe('—');
  });

  it('builds the datasets list chip text', () => {
    expect(collectorChipText(collector(), NOW)).toBe('Collecting · 1,240 examples · Next in 4h');
    expect(collectorChipText(collector({ schedule: { everyHours: 6, nextRunAt: NOW - 1000 } }), NOW)).toBe(
      'Collecting · 1,240 examples · Next run due',
    );
    expect(collectorChipText(collector({ status: 'planning', totalExamples: 0 }), NOW)).toBe('Planning');
    expect(collectorChipText(collector({ status: 'running', totalExamples: 1 }), NOW)).toBe('Collecting now · 1 example');
    expect(collectorChipText(collector({ schedule: { everyHours: null, nextRunAt: null } }), NOW)).toBe('Ready · 1,240 examples');
  });

  it('decides which actions are available', () => {
    const idle = collectorActions(collector());
    expect(idle).toMatchObject({ canRun: true, canStop: false, canRevise: true, canApprove: false, runHint: null, reviseHint: null });
    const reviewing = collectorActions(
      collector({ status: 'awaiting_approval', entrypoint: null, sessionId: null, plan: { summary: '', sources: [source('a')], exampleFormat: '', risks: [] } }),
    );
    expect(reviewing).toMatchObject({ canRun: false, canApprove: true, runHint: 'Approve the plan first.' });
    expect(collectorActions(collector({ status: 'running' }))).toMatchObject({ canRun: false, canStop: true, runHint: 'The collector is busy.' });
    expect(collectorActions(collector({ status: 'failed', entrypoint: null }))).toMatchObject({
      canRun: false,
      canRevise: false,
      runHint: 'The collector program has not been built yet.',
    });
    expect(collectorActions(collector({ status: 'stopped', sessionId: null })).canRevise).toBe(false);
  });
});

describe('collector logic — schedule & composer', () => {
  it('schedule choices and labels', () => {
    expect(scheduleChoices(6).map((c) => c.label)).toEqual(['Off', '1h', '6h', '24h']);
    expect(scheduleChoices(12).map((c) => c.value)).toEqual([null, 1, 6, 12, 24]);
    expect(scheduleLabel(null)).toBe('Off');
    expect(scheduleLabel(1)).toBe('Every hour');
    expect(scheduleLabel(24)).toBe('Every day');
    expect(scheduleLabel(48)).toBe('Every 2 days');
    expect(scheduleLabel(6)).toBe('Every 6 hours');
  });

  it('parses starting URLs', () => {
    expect(parseUrlList('https://a.se/x\nhttps://a.se/x, http://b.com  ftp://c.org nope')).toEqual({
      urls: ['https://a.se/x', 'http://b.com'],
      invalid: ['ftp://c.org', 'nope'],
    });
    expect(parseUrlList('   ')).toEqual({ urls: [], invalid: [] });
  });

  it('validates the draft', () => {
    const d = emptyCollectorDraft();
    expect(d).toMatchObject({ datasetKind: 'chat', everyHours: 24, builderModel: '', teacherModel: '' });
    expect(canSubmitCollectorDraft(d)).toBe(false);
    expect(validateCollectorDraft({ ...d, description: 'news' })[0]).toMatch(/few more words/);
    expect(canSubmitCollectorDraft({ ...d, description: 'PostgreSQL questions and expert answers' })).toBe(true);
    const badUrls = { ...d, description: 'PostgreSQL questions and expert answers', urlsText: 'www.example.com' };
    expect(validateCollectorDraft(badUrls)).toEqual(['Not a web address: www.example.com']);
    expect(canSubmitCollectorDraft(badUrls)).toBe(false);
    const many = Array.from({ length: 21 }, (_, i) => `https://e.com/${i}`).join('\n');
    expect(validateCollectorDraft({ ...d, description: 'enough words here', urlsText: many })).toEqual(['Give at most 20 starting URLs.']);
    expect(validateCollectorDraft({ ...d, description: 'enough words here', everyHours: 0 })).toEqual([
      'The schedule must be between 1 hour and 30 days.',
    ]);
  });

  it('suggests dataset names from the description', () => {
    expect(suggestDatasetName('Swedish news headlines with summaries, updated daily')).toBe('Swedish news headlines with summaries');
    expect(suggestDatasetName('I want PostgreSQL questions and expert answers.')).toBe('PostgreSQL questions and expert answers');
    expect(suggestDatasetName('collect python bug reports - with fixes')).toBe('Python bug reports');
    expect(suggestDatasetName('   ')).toBe('Collected data');
    const long = suggestDatasetName('a'.repeat(10) + ' ' + 'word '.repeat(30));
    expect(long.length).toBeLessThanOrEqual(60);
  });

  it('builds the create request', () => {
    const d = { ...emptyCollectorDraft('preference'), description: '  Swedish news headlines with summaries, updated daily ', urlsText: 'https://svt.se', everyHours: 6, teacherModel: 'qwen3.6:latest' };
    expect(collectorRequestFromDraft(d)).toEqual({
      description: 'Swedish news headlines with summaries, updated daily',
      datasetKind: 'preference',
      urls: ['https://svt.se'],
      everyHours: 6,
      builderModel: null,
      teacherModel: 'qwen3.6:latest',
      datasetName: 'Swedish news headlines with summaries',
    });
    const attached = collectorRequestFromDraft(d, 'd9');
    expect(attached.datasetId).toBe('d9');
    expect(attached.datasetName).toBeUndefined();
  });
});

describe('collector logic — plan, runs, sources', () => {
  it('plan approval helpers', () => {
    const sources = [source('a', { approved: true }), source('b', { estimatedItems: null }), source('c', { estimatedItems: 50 })];
    expect(initialApproval(null)).toEqual([]);
    expect(initialApproval({ summary: '', sources, exampleFormat: '', risks: [] })).toEqual(['a']);
    expect(initialApproval({ summary: '', sources: sources.map((s) => ({ ...s, approved: false })), exampleFormat: '', risks: [] })).toEqual([
      'a',
      'b',
      'c',
    ]);
    expect(toggleId(['a'], 'b')).toEqual(['a', 'b']);
    expect(toggleId(['a', 'b'], 'a')).toEqual(['b']);
    expect(planEstimate(sources, ['a', 'b', 'c'])).toEqual({ items: 150, unknown: 1 });
    expect(planEstimate(sources, [])).toEqual({ items: 0, unknown: 0 });
    expect(formatEstimate(1234)).toBe('≈ 1,234 items');
    expect(formatEstimate(null)).toBe('unknown');
    expect(sourceKindLabel('huggingface')).toBe('Hugging Face');
    expect(sourceKindLabel('mystery')).toBe('mystery');
  });

  it('run helpers', () => {
    const runs = [run('r1', 100), run('r2', 300, { endedAt: null, status: 'converting' }), run('r3', 200, { status: 'failed' })];
    expect(runsNewestFirst(runs).map((r) => r.id)).toEqual(['r2', 'r3', 'r1']);
    expect(currentRun({ runs })?.id).toBe('r2');
    expect(currentRun({ runs: [run('r1', 1)] })).toBeNull();
    expect(lastFinishedRun({ runs })?.id).toBe('r3');
    expect(runTone('converting')).toBe('running');
    expect(runTone('completed')).toBe('ok');
    expect(runTone('failed')).toBe('error');
    expect(runTone('stopped')).toBe('muted');
    expect(runDurationMs({ startedAt: 1000, endedAt: null }, 4000)).toBe(3000);
    expect(runDurationMs({ startedAt: 1000, endedAt: 1500 }, 4000)).toBe(500);
  });

  it('finds the newest collector of a dataset', () => {
    const a = collector({ id: 'a', createdAt: 1 });
    const b = collector({ id: 'b', createdAt: 5 });
    const other = collector({ id: 'o', datasetId: 'd2', createdAt: 9 });
    expect(collectorOfDataset([a, other, b], 'd1')?.id).toBe('b');
    expect(collectorOfDataset([other], 'd1')).toBeNull();
  });

  it('example source filters', () => {
    const upload: DatasetSource = { kind: 'upload', filename: 'x.jsonl' };
    const manual: DatasetSource = { kind: 'manual' };
    const c1: DatasetSource = { kind: 'collector', collectorId: 'c1' };
    const c2: DatasetSource = { kind: 'collector', collectorId: 'c2' };
    expect(exampleSourceKey(c1)).toBe('collector:c1');
    expect(exampleSourceKey(upload)).toBe('upload');
    expect(exampleSourceOptions({ sources: [] })).toEqual([]);
    expect(exampleSourceOptions({ sources: [upload, upload] })).toEqual([]);
    expect(exampleSourceOptions({ sources: [c1] })).toEqual([{ key: 'collector:c1', label: 'Collector' }]);
    expect(exampleSourceOptions({ sources: [upload, manual, c1, c1] })).toEqual([
      { key: 'upload', label: 'Upload' },
      { key: 'manual', label: 'Manual' },
      { key: 'collector:c1', label: 'Collector' },
    ]);
    expect(exampleSourceOptions({ sources: [c1, c2] })).toEqual([
      { key: 'collector:c1', label: 'Collector 1' },
      { key: 'collector:c2', label: 'Collector 2' },
    ]);
  });
});
