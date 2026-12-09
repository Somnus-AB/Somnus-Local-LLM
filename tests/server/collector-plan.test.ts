import { describe, expect, it } from 'vitest';
import type { CollectorPlan, DataCollector } from '../../src/shared/collector';
import {
  buildPlanMessages,
  heuristicKeywords,
  normalizeHfTarget,
  normalizeSourceKind,
  planCollector,
  searchHfDatasets,
  validatePlan,
} from '../../src/server/training/collector/plan';
import {
  buildCollectorPrompt,
  buildRepairPrompt,
  buildRevisePrompt,
  politeSection,
  testCommands,
  type PromptEnv,
} from '../../src/server/training/collector/prompts';
import { USER_AGENT } from '../../src/server/training/collector/runtime';
import { createTeacher, DEFAULT_PLAN } from './collector-fakes';
import { schemaKeys } from './training-fakes';

const hits = [
  { id: 'news/swedish-headlines', downloads: 1200, likes: 10, description: 'Swedish headlines', gated: false },
  { id: 'corp/gated-news', downloads: 900, likes: 3, description: 'Gated', gated: true },
];

const ctx = { hits, hfUnverified: false, urls: [] as string[], description: 'Swedish news headlines with summaries' };

describe('collector plan validation', () => {
  it('normalizes kinds and targets, drops invalid sources and notes why', () => {
    const plan = validatePlan(
      {
        summary: 'Plan',
        sources: [
          { kind: 'feed', target: 'https://example.com/rss.xml', why: 'feed', estimatedItems: 20.4 },
          { kind: 'hf', target: 'https://huggingface.co/datasets/news/swedish-headlines', why: 'hf' },
          { kind: 'huggingface', target: 'made-up/dataset', why: 'invented' },
          { kind: 'huggingface', target: 'corp/gated-news', why: 'gated' },
          { kind: 'website', target: 'not a url', why: 'bad' },
          { kind: 'website', target: 'https://example.com/rss.xml', why: 'wrong kind but same url is allowed once per kind' },
          { kind: 'rss', target: 'https://example.com/rss.xml/', why: 'duplicate' },
          { kind: 'local_folder', target: 'relative/folder', why: 'relative' },
          { kind: 'synthetic', target: 'news summaries in Swedish', why: 'fill gaps', estimatedItems: -3 },
          { kind: 'telepathy', target: 'x', why: 'unknown kind' },
        ],
        exampleFormat: 'headline → summary',
        risks: ['Rate limits'],
      },
      ctx,
    );
    expect(plan).not.toBeNull();
    const p = plan as CollectorPlan;
    expect(p.sources.map((s) => [s.id, s.kind, s.target, s.approved])).toEqual([
      ['s1', 'rss', 'https://example.com/rss.xml', true],
      ['s2', 'huggingface', 'news/swedish-headlines', true],
      ['s3', 'huggingface', 'corp/gated-news', false],
      ['s4', 'website', 'https://example.com/rss.xml', true],
      ['s5', 'synthetic', 'news summaries in Swedish', true],
    ]);
    expect(p.sources[0].estimatedItems).toBe(20);
    expect(p.sources[4].estimatedItems).toBeNull();
    expect(p.risks[0]).toBe('Rate limits');
    expect(p.risks.some((r) => r.includes('made-up/dataset') && r.includes('not found'))).toBe(true);
    expect(p.risks.some((r) => r.includes('corp/gated-news') && r.includes('gated'))).toBe(true);
  });

  it('adds starting URLs, caps at 8 sources and keeps unverifiable HF ids when the search failed', () => {
    const many = Array.from({ length: 10 }, (_, i) => ({ kind: 'website', target: `https://site${i}.example/`, why: 'w' }));
    const full = validatePlan({ summary: '', sources: many, exampleFormat: '', risks: [] }, { ...ctx, urls: ['https://mine.example/start'] })!;
    expect(full.sources).toHaveLength(8);
    expect(full.risks.some((r) => r.includes('https://mine.example/start'))).toBe(true);
    expect(full.summary).toContain('8 sources');
    expect(full.exampleFormat).not.toBe('');

    const withUrl = validatePlan(
      { summary: 's', sources: [{ kind: 'huggingface', target: 'someone/unknown', why: 'x' }], exampleFormat: 'f', risks: [] },
      { hits: [], hfUnverified: true, urls: ['https://mine.example/start'], description: 'd' },
    )!;
    expect(withUrl.sources.map((s) => s.target)).toEqual(['someone/unknown', 'https://mine.example/start']);
    expect(withUrl.sources[1].why).toContain('Starting URL');
    expect(withUrl.risks.some((r) => r.includes('could not be verified'))).toBe(true);

    const named = validatePlan(
      { summary: 's', sources: [{ kind: 'huggingface', target: 'user/named-dataset', why: 'x' }], exampleFormat: 'f', risks: [] },
      { hits: [], hfUnverified: false, urls: [], description: 'use user/named-dataset please' },
    )!;
    expect(named.sources[0].target).toBe('user/named-dataset');
  });

  it('returns null without usable sources', () => {
    expect(validatePlan({ summary: 'x', sources: [], exampleFormat: '', risks: [] }, ctx)).toBeNull();
    expect(validatePlan({ summary: 'x', sources: [{ kind: 'website', target: 'ftp://x' }] }, ctx)).toBeNull();
    expect(validatePlan('nope', ctx)).toBeNull();
  });

  it('parses helpers', () => {
    expect(normalizeSourceKind('Hugging Face')).toBe('huggingface');
    expect(normalizeSourceKind('local-folder')).toBe('local_folder');
    expect(normalizeSourceKind('??')).toBeNull();
    expect(normalizeHfTarget('https://huggingface.co/datasets/owner/name/viewer?x=1')).toBe('owner/name');
    expect(heuristicKeywords('Swedish news headlines with summaries, updated daily')).toEqual(['swedish news', 'swedish', 'news']);
    expect(heuristicKeywords('PostgreSQL questions and expert answers')[0]).toBe('postgresql questions');
  });
});

describe('collector planning with the teacher', () => {
  it('extracts keywords, searches Hugging Face and validates the plan (retrying invalid replies)', async () => {
    let planCalls = 0;
    const ollama = createTeacher();
    const inner = ollama.chat.bind(ollama);
    ollama.chat = async (req, signal) => {
      if (schemaKeys(req).includes('sources')) {
        planCalls++;
        if (planCalls === 1) {
          ollama.calls.push(req);
          // no "sources" list → invalid (an empty list would still be valid: the user's URL is always added)
          return { content: JSON.stringify({ summary: 'x', exampleFormat: '', risks: [] }), thinking: '', toolCalls: [], doneReason: 'stop', promptEvalCount: 1, evalCount: 1, evalDurationNs: 1 };
        }
      }
      return inner(req, signal);
    };
    const searches: string[] = [];
    const steps: string[] = [];
    const plan = await planCollector({
      ollama,
      model: 'teacher',
      description: 'Swedish news headlines with summaries, updated daily',
      datasetKind: 'chat',
      urls: ['https://example.com/news'],
      feedback: ['Prefer RSS feeds'],
      previousPlan: null,
      search: async (q) => {
        searches.push(q);
        return hits;
      },
      onStep: (s) => steps.push(s),
    });
    expect(searches).toEqual(['swedish news', 'headlines']);
    expect(planCalls).toBe(2);
    expect(plan.sources.map((s) => s.target)).toEqual(['https://example.com/feed.xml', 'https://example.org/private-forum', 'https://example.com/news']);
    expect(steps.some((s) => s.includes('Hugging Face'))).toBe(true);
    const planRequest = ollama.calls.find((r) => schemaKeys(r).includes('sources'))!;
    const prompt = planRequest.messages.map((m) => m.content).join('\n');
    expect(prompt).toContain('news/swedish-headlines');
    expect(prompt).toContain('GATED');
    expect(prompt).toContain('https://example.com/news');
    expect(prompt).toContain('Prefer RSS feeds');
    expect(planRequest.format).toBeTruthy();
  });

  it('falls back to heuristic keywords and survives a failing search', async () => {
    const ollama = createTeacher();
    const inner = ollama.chat.bind(ollama);
    ollama.chat = async (req, signal) => {
      if (schemaKeys(req).includes('keywords')) {
        return { content: 'no json here', thinking: '', toolCalls: [], doneReason: 'stop', promptEvalCount: 1, evalCount: 1, evalDurationNs: 1 };
      }
      return inner(req, signal);
    };
    const searched: string[] = [];
    const plan = await planCollector({
      ollama,
      model: 'teacher',
      description: 'PostgreSQL questions and expert answers',
      datasetKind: 'preference',
      urls: [],
      feedback: [],
      previousPlan: null,
      search: async (q) => {
        searched.push(q);
        throw new Error('offline');
      },
    });
    expect(searched[0]).toBe('postgresql questions');
    expect(plan.sources.length).toBeGreaterThan(0);
    const request = ollama.calls.find((r) => schemaKeys(r).includes('sources'))!;
    expect(request.messages[1].content).toContain('search failed');
    expect(request.messages[1].content).toContain('preference pairs');
  });

  it('reports search errors only when every query failed', async () => {
    let n = 0;
    const res = await searchHfDatasets(async () => {
      n++;
      if (n === 1) throw new Error('rate limited');
      return hits;
    }, ['a', 'b']);
    expect(res.error).toBeNull();
    expect(res.hits.map((h) => h.id)).toEqual(['news/swedish-headlines', 'corp/gated-news']);
  });

  it('includes the previous plan when re-planning', () => {
    const messages = buildPlanMessages({
      description: 'd',
      datasetKind: 'chat',
      urls: [],
      hits: [],
      hfError: null,
      feedback: ['skip forums'],
      previousPlan: { summary: 's', sources: [{ id: 's1', kind: 'website', target: 'https://forum.example', why: '', estimatedItems: null, approved: false }], exampleFormat: '', risks: [] },
    });
    expect(messages[1].content).toContain('PREVIOUS PLAN');
    expect(messages[1].content).toContain('https://forum.example (not approved)');
    expect(messages[1].content).toContain('skip forums');
  });
});

function collectorFixture(runtime: 'python' | 'node'): { collector: DataCollector; plan: CollectorPlan } {
  const plan: CollectorPlan = {
    summary: 's',
    sources: [
      { id: 's1', kind: 'rss', target: 'https://example.com/feed.xml', why: 'feed', estimatedItems: 30, approved: true },
      { id: 's2', kind: 'website', target: 'https://example.org/private-forum', why: 'forum', estimatedItems: null, approved: false },
      { id: 's3', kind: 'huggingface', target: 'news/swedish-headlines', why: 'hf', estimatedItems: null, approved: true },
      { id: 's4', kind: 'synthetic', target: 'news summaries', why: 'gaps', estimatedItems: null, approved: true },
    ],
    exampleFormat: 'headline → summary',
    risks: ['Feed terms allow personal use only'],
  };
  const now = Date.now();
  return {
    plan,
    collector: {
      id: 'col_000000000001',
      datasetId: 'ds_000000000001',
      description: 'Swedish news headlines with summaries',
      status: 'building',
      statusDetail: null,
      plan,
      urls: [],
      folder: 'C:\\data\\training\\datasets\\ds_000000000001\\collector',
      runtime,
      entrypoint: null,
      builderModel: 'builder',
      teacherModel: 'teacher',
      sessionId: null,
      schedule: { everyHours: null, nextRunAt: null },
      maxItemsPerRun: 200,
      pairsPerItem: 2,
      runs: [],
      totalItems: 0,
      totalExamples: 0,
      createdAt: now,
      updatedAt: now,
      error: null,
    },
  };
}

const pythonEnv: PromptEnv = {
  shell: 'powershell',
  platform: 'win32',
  interpreter: { file: 'py', args: ['-3'], env: {}, description: 'Python 3.12.4' },
  uv: { file: 'uv', args: [], env: {}, description: 'uv 0.9' },
};

describe('collector builder prompts', () => {
  it('asks for a polite, legal, incremental collector that fetches only approved sources', () => {
    const { collector, plan } = collectorFixture('python');
    const prompt = buildCollectorPrompt({ collector, plan, datasetName: 'Swedish news', datasetKind: 'chat', revisions: ['skip paywalled articles'], env: pythonEnv });
    for (const needle of [
      'robots.txt',
      USER_AGENT,
      'at least 1 second between requests to the same host',
      'no logins',
      'CAPTCHAs',
      'No personal data',
      'license',
      'raw/items.jsonl',
      'state.json',
      '--max-items N',
      '--dry-run',
      '{"type":"progress","items":<new items so far>,"source":"s1"}',
      '{"type":"error","source":"s1","message":"…"}',
      'collector.py',
      'requirements.txt',
      'datasets-server.huggingface.co/rows',
      'https://example.com/feed.xml',
      'news/swedish-headlines',
      'Synthetic sources (s4) are generated by Somnus itself',
      'skip paywalled articles',
      'Feed terms allow personal use only',
      'uv venv .venv',
      "py -3 collector.py --max-items 5 --dry-run",
      '.venv\\Scripts\\python.exe collector.py --max-items 5',
      collector.folder,
    ]) {
      expect(prompt, needle).toContain(needle);
    }
    expect(prompt).not.toContain('private-forum');
    expect(politeSection()).toContain('Retry-After');
  });

  it('writes Node commands with shell quoting and no HF section without HF sources', () => {
    const { collector, plan } = collectorFixture('node');
    plan.sources = plan.sources.filter((s) => s.kind === 'rss');
    const env: PromptEnv = { shell: 'powershell', platform: 'win32', interpreter: { file: 'C:\\Program Files\\nodejs\\node.exe', args: [], env: {}, description: 'Node' }, uv: null };
    const prompt = buildCollectorPrompt({ collector, plan, datasetName: 'n', datasetKind: 'preference', revisions: [], env });
    expect(prompt).toContain('collector.mjs');
    expect(prompt).toContain('no npm packages');
    expect(prompt).toContain('"prompt": "…", "chosen": "…", "rejected": "…"');
    expect(prompt).not.toContain('datasets-server');
    expect(testCommands('node', env).dryRun).toBe("& 'C:\\Program Files\\nodejs\\node.exe' collector.mjs --max-items 5 --dry-run");
    const bash = testCommands('node', { ...env, shell: 'bash', interpreter: { file: '/usr/bin/node', args: [], env: { ELECTRON_RUN_AS_NODE: '1' }, description: 'Node' } });
    expect(bash.realRun).toBe('ELECTRON_RUN_AS_NODE=1 /usr/bin/node collector.mjs --max-items 5');
  });

  it('revision and repair prompts keep the rules', () => {
    const { collector, plan } = collectorFixture('python');
    const revise = buildRevisePrompt({ collector, plan, datasetName: 'n', datasetKind: 'chat', revisions: [], env: pythonEnv, instruction: 'Also collect the sports feed' });
    expect(revise).toContain('"Also collect the sports feed"');
    expect(revise).toContain('robots.txt');
    expect(revise).toContain('ids of existing items must stay the same');
    expect(revise).not.toContain('private-forum');
    const repair = buildRepairPrompt({ runtime: 'python', command: 'py -3 collector.py --max-items 5 --dry-run', problem: 'it exited with code 1', output: 'Traceback: NameError', env: pythonEnv });
    expect(repair).toContain('it exited with code 1');
    expect(repair).toContain('Traceback: NameError');
    expect(repair).toContain(USER_AGENT);
  });

  it('DEFAULT_PLAN fixture is a valid plan', () => {
    expect(validatePlan(DEFAULT_PLAN, { hits: [], hfUnverified: false, urls: [], description: '' })).not.toBeNull();
  });
});
