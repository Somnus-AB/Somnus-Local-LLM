import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { ReinforceRun } from '../../src/shared/protocol';
import type { OllamaChatRequest, OllamaClient } from '../../src/server/ollama/types';
import { defaultSettings } from '../../src/server/config';
import { HttpError } from '../../src/server/security';
import {
  LESSONS_PROMPT_HEADING,
  buildLessonsPromptSection,
  globalLearningsFile,
  isDuplicateLesson,
  mergeLessons,
  parseLearningsMarkdown,
  projectLearningsFile,
  recordLessons,
} from '../../src/server/reinforce/learnings';
import { ModelJsonError, asScore, callModelJson, extractJson } from '../../src/server/reinforce/llm';
import {
  INTERRUPTED_BY_RESTART,
  ReinforceStore,
  initialEngineState,
  initialLiveState,
  normalizeLiveState,
  toRunSummary,
} from '../../src/server/reinforce/store';
import {
  normalizeFeedSource,
  normalizeReinforceConfig,
  normalizeRewardRules,
  sanitizeStoredConfig,
  startProblem,
} from '../../src/server/reinforce/validate';

let tmp: string;

beforeEach(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-rf-mem-'));
});

afterEach(() => {
  fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 });
});

function fakeOllama(replies: (req: OllamaChatRequest) => string | Error): OllamaClient & { calls: OllamaChatRequest[] } {
  const calls: OllamaChatRequest[] = [];
  return {
    calls,
    baseUrl: 'http://fake',
    version: async () => '0.0.0',
    listModels: async () => [],
    getModel: async () => null,
    chatStream: async function* () {},
    chat: async (req: OllamaChatRequest) => {
      calls.push(structuredClone(req));
      const r = replies(req);
      if (r instanceof Error) throw r;
      return { content: r, thinking: '', toolCalls: [], doneReason: 'stop', promptEvalCount: 1, evalCount: 1, evalDurationNs: 1 };
    },
  } as unknown as OllamaClient & { calls: OllamaChatRequest[] };
}

describe('learnings memory', () => {
  it('dedupes by normalized text and Jaccard similarity, refreshes duplicates and caps the list', () => {
    expect(isDuplicateLesson('Run npm run build before testing.', 'run NPM run build, before testing!')).toBe(true);
    expect(isDuplicateLesson('Run the build before testing in the browser', 'Run the build before testing in the browser now')).toBe(true);
    expect(isDuplicateLesson('Use port 5173 for Vite', 'Restart the server after editing .env')).toBe(false);

    const merged = mergeLessons(['- First lesson here', 'Second lesson here'], ['first lesson here', 'Third lesson here', 'x'], 10);
    expect(merged.lessons).toEqual(['Second lesson here', 'First lesson here', 'Third lesson here']);
    expect(merged.added).toEqual(['Third lesson here']);

    const capped = mergeLessons(['Lesson number one', 'Lesson number two'], ['Completely different third'], 2);
    expect(capped.lessons).toEqual(['Lesson number two', 'Completely different third']);
  });

  it('records project and general lessons and builds the prompt section', async () => {
    const ws = path.join(tmp, 'ws');
    const dataDir = path.join(tmp, 'data');
    fs.mkdirSync(ws);
    const added = await recordLessons({
      workspace: ws,
      dataDir,
      lessons: [
        { text: 'Run `npm run build` before opening the app in the browser.', general: true },
        { text: 'The todo list component lives in src/Todo.tsx.', general: false },
      ],
    });
    expect(added.project).toHaveLength(2);
    expect(added.global).toEqual(['Run `npm run build` before opening the app in the browser.']);
    expect(parseLearningsMarkdown(fs.readFileSync(projectLearningsFile(ws), 'utf8'))).toHaveLength(2);
    expect(parseLearningsMarkdown(fs.readFileSync(globalLearningsFile(dataDir), 'utf8'))).toHaveLength(1);

    const again = await recordLessons({ workspace: ws, dataDir, lessons: [{ text: 'run npm run build before opening the app in the browser', general: true }] });
    expect(again).toEqual({ project: [], global: [] });

    const section = buildLessonsPromptSection(ws, dataDir)!;
    expect(section.startsWith(LESSONS_PROMPT_HEADING)).toBe(true);
    expect(section).toContain('## This project');
    expect(section).not.toContain('## General'); // the general lesson is already listed for the project
    expect(Buffer.byteLength(buildLessonsPromptSection(ws, dataDir, 300) ?? '', 'utf8')).toBeLessThanOrEqual(300);
    expect(buildLessonsPromptSection(path.join(tmp, 'empty'), path.join(tmp, 'nodata'))).toBeNull();
  });
});

describe('structured model calls', () => {
  it('extracts JSON from fences, prose, trailing commas and truncated output', () => {
    expect(extractJson('```json\n{"a": 1}\n```')).toEqual({ a: 1 });
    expect(extractJson('Sure! Here it is: {"plan": "x", "focus": "y",} Hope it helps')).toEqual({ plan: 'x', focus: 'y' });
    expect(extractJson('<think>hmm {"no": 1}</think>{"ok": true}')).toEqual({ ok: true });
    expect(extractJson('{"learnings": ["one", "tw')).toEqual({ learnings: ['one', 'tw'] });
    expect(() => extractJson('no json at all')).toThrow();
    expect(asScore('85/100')).toBe(85);
    expect(asScore(140)).toBe(100);
    expect(asScore('n/a')).toBeNull();
  });

  it('retries once with the validation problem and uses the schema as format', async () => {
    let n = 0;
    const ollama = fakeOllama(() => (++n === 1 ? '{"score": "bad"}' : '{"score": 72}'));
    const value = await callModelJson({
      ollama,
      model: 'judge:latest',
      system: 'sys',
      user: 'usr',
      schema: { type: 'object' },
      validate: (v) => {
        const s = asScore((v as { score: unknown }).score);
        if (s === null) throw new Error('"score" must be a number');
        return s;
      },
    });
    expect(value).toBe(72);
    expect(ollama.calls).toHaveLength(2);
    expect(ollama.calls[0].format).toEqual({ type: 'object' });
    expect(ollama.calls[1].messages.at(-1)?.content).toContain('"score" must be a number');

    const broken = fakeOllama(() => 'nope');
    await expect(
      callModelJson({ ollama: broken, model: 'm', system: '', user: '', schema: {}, validate: (v) => v }),
    ).rejects.toBeInstanceOf(ModelJsonError);
    await expect(callModelJson({ ollama: broken, model: ' ', system: '', user: '', schema: {}, validate: (v) => v })).rejects.toThrow(/No model/);
  });
});

describe('config validation', () => {
  it('validates goal configs with defaults and refuses unsafe folders', () => {
    const settings = { ...defaultSettings(), defaultCodeModel: 'coder:latest' };
    const ws = path.join(tmp, 'proj');
    fs.mkdirSync(ws);
    const cfg = normalizeReinforceConfig({ goal: '  Build a todo app ', workspace: ws, checks: [{ kind: 'judge' }, { kind: 'command', command: 'npm test' }] }, settings);
    expect(cfg).toMatchObject({ kind: 'goal', goal: 'Build a todo app', builderModel: 'coder:latest', maxIterations: 8, targetScore: 90, patience: 3, yolo: true, keepBest: true });
    expect(cfg.checks.map((c) => [c.id, c.kind, c.label])).toEqual([
      ['c1', 'judge', 'Meets the goal'],
      ['c2', 'command', 'npm test'],
    ]);
    expect(startProblem(cfg)).toBeNull();
    expect(startProblem({ ...cfg, checks: [] })).toMatch(/at least one check/);
    expect(() => normalizeReinforceConfig({ goal: 'x', workspace: path.parse(tmp).root }, settings)).toThrow(HttpError);
    expect(() => normalizeReinforceConfig({ goal: 'x', workspace: os.homedir() }, settings)).toThrow(/user folder/);
    expect(() => normalizeReinforceConfig({ goal: 'x', workspace: ws, checks: [{ kind: 'http' }] }, settings)).toThrow(/url is required/);
    expect(() => normalizeReinforceConfig({ kind: 'live', live: { objective: 'x', feed: { kind: 'poll_command', command: 'x' } } }, settings, cfg)).toThrow(
      /cannot be changed/,
    );
  });

  it('validates LIVE configs, feeds and reward rules', () => {
    const settings = { ...defaultSettings(), defaultCodeModel: 'coder:latest' };
    const ws = path.join(tmp, 'live');
    fs.mkdirSync(ws);
    const cfg = normalizeReinforceConfig(
      {
        kind: 'live',
        goal: '',
        workspace: ws,
        live: {
          objective: 'Predict the next move of the sine wave',
          feed: { kind: 'stream_command', command: 'python feed.py' },
          rewardRules: [
            { sign: '+', description: 'direction was right' },
            { id: 'wrong', sign: '-', description: 'direction was wrong', weight: 2 },
          ],
        },
      },
      settings,
    );
    expect(cfg.goal).toBe('Predict the next move of the sine wave');
    expect(cfg.live).toMatchObject({ actionMode: 'shadow', rewardDelaySteps: 1, evaluationWindow: 500, promoteMarginPct: 5, shadowChallenger: true, runtime: 'python' });
    expect(cfg.live!.rewardRules.map((r) => r.id)).toEqual(['r1', 'wrong']);
    expect(startProblem(cfg)).toBeNull();
    // §14.1: no rules is not a blocker any more — the run derives them itself
    expect(startProblem({ ...cfg, live: { ...cfg.live!, rewardRules: [] } })).toBeNull();
    expect(cfg.live!.rewardRules.map((r) => r.source)).toEqual(['user', 'user']);

    const patched = normalizeReinforceConfig({ live: { intervalSeconds: 2 } }, settings, cfg);
    expect(patched.live!.intervalSeconds).toBe(2);
    expect(patched.live!.rewardRules).toHaveLength(2);

    expect(normalizeFeedSource({ kind: 'http', url: 'https://api.example.com/x', headers: { Authorization: 'Bearer t' }, jsonPath: 'data.price' })).toEqual({
      kind: 'http',
      url: 'https://api.example.com/x',
      method: 'GET',
      headers: { Authorization: 'Bearer t' },
      body: null,
      jsonPath: 'data.price',
    });
    expect(() => normalizeFeedSource({ kind: 'http', url: 'ftp://x' })).toThrow(/http/);
    expect(() => normalizeFeedSource({ kind: 'http', url: 'http://x', headers: { 'bad name': 'v' } })).toThrow(/header name/);
    expect(() => normalizeFeedSource({ kind: 'replay', path: 'data.csv', format: 'xml' })).toThrow(/format/);
    expect(() => normalizeRewardRules([{ sign: '*', description: 'x' }])).toThrow(/sign/);

    const stored = sanitizeStoredConfig({ ...cfg, live: { ...cfg.live, feed: { kind: 'bogus' }, intervalSeconds: -3 } })!;
    expect(stored.kind).toBe('live');
    expect(stored.live!.feed.kind).toBe('agent_built');
    expect(stored.live!.intervalSeconds).toBe(5);
  });
});

describe('run store', () => {
  function goalRun(id: string, ws: string): ReinforceRun {
    return {
      id,
      title: 'Todo',
      createdAt: 1,
      updatedAt: 1,
      config: sanitizeStoredConfig({ goal: 'Build it', workspace: ws, checks: [{ id: 'j', kind: 'judge', label: 'Goal' }] })!,
      status: 'running',
      phase: 'building',
      phaseDetail: 'Building',
      branch: 'reinforce/aaaaaaaa',
      iterations: [
        { index: 0, startedAt: 1, endedAt: 2, phase: 'done', plan: '', sessionId: null, builderReport: '', score: { total: 10, results: [], judgeSummary: '', issues: [] }, delta: null, kept: true, commit: 'abc', learnings: [], screenshots: [], error: null },
        { index: 1, startedAt: 3, endedAt: null, phase: 'building', plan: 'do it', sessionId: 's_child', builderReport: '', score: null, delta: null, kept: null, commit: null, learnings: [], screenshots: [], error: null },
      ],
      bestIteration: 0,
      bestScore: 10,
      learnings: [],
      stopReason: null,
    };
  }

  it('loads runs, recovers running → paused (live runs via the hook) and falls back to the backup', async () => {
    const dir = path.join(tmp, 'data', 'reinforce');
    fs.mkdirSync(dir, { recursive: true });
    const goal = goalRun('aaaaaaaaaaaaaaaa', tmp);
    fs.writeFileSync(path.join(dir, `${goal.id}.json`), JSON.stringify({ version: 1, run: goal, engine: { ...initialEngineState(), headCommit: 'abc' } }));

    const live: ReinforceRun = {
      ...goalRun('bbbbbbbbbbbbbbbb', tmp),
      iterations: [],
      config: { ...goal.config, kind: 'live', live: sanitizeStoredConfigLive(tmp) },
      live: { ...initialLiveState(), championVersion: 1, versions: [liveVersion(1)], learning: true },
    };
    fs.writeFileSync(path.join(dir, `${live.id}.json`), JSON.stringify({ version: 1, run: live, engine: initialEngineState() }));

    const corruptId = 'cccccccccccccccc';
    fs.writeFileSync(path.join(dir, `${corruptId}.json`), '{ not json');
    fs.writeFileSync(path.join(dir, `${corruptId}.json.bak`), JSON.stringify({ ...goalRun(corruptId, tmp), status: 'completed' }));

    const store = new ReinforceStore(path.join(tmp, 'data'), { debounceMs: 5 });
    const recovered: string[] = [];
    const report = store.load(1000, {
      recoverLive: (run) => {
        recovered.push(run.id);
        return { ...run, status: 'paused', phase: 'paused', phaseDetail: 'Feed paused', live: { ...run.live!, learning: false } };
      },
    });
    expect(report.loaded).toBe(3);
    expect(report.recovered).toBe(2);
    expect(report.corrupt).toHaveLength(1);
    expect(recovered).toEqual([live.id]);

    const g = store.get(goal.id)!.run;
    expect(g.status).toBe('paused');
    expect(g.phase).toBe('paused');
    expect(g.iterations[1]).toMatchObject({ phase: 'done', kept: false, error: INTERRUPTED_BY_RESTART });
    expect(store.get(goal.id)!.engine.headCommit).toBe('abc');

    const l = store.get(live.id)!.run;
    expect(l).toMatchObject({ status: 'paused', phaseDetail: 'Feed paused' });
    expect(toRunSummary(l)).toMatchObject({ kind: 'live', championVersion: 1, iterations: 1 });
    expect(toRunSummary(g)).toMatchObject({ kind: 'goal', iterations: 1, bestScore: 10 });
    expect(store.get(corruptId)!.run.status).toBe('completed');

    await store.close();
    const reloaded = new ReinforceStore(path.join(tmp, 'data'));
    reloaded.load();
    expect(reloaded.get(goal.id)!.run.status).toBe('paused');
    await reloaded.close();
  });

  it('normalizes stored LIVE state leniently', () => {
    const state = normalizeLiveState({
      championVersion: 9,
      versions: [liveVersion(1), { version: 'x' }],
      recentSteps: [{ seq: 1, at: 2, observation: { p: 1 }, action: 'up', reward: 1, breakdown: [{ ruleId: 'r1', value: 1 }, { bad: true }], policyVersion: 1, shadow: null }],
      rewardSeries: [{ at: 1, seq: 1, reward: 1, rolling: 1, version: 1 }, { at: 'x' }],
      metrics: { steps: 3, feedStatus: 'weird' },
    });
    expect(state.championVersion).toBeNull();
    expect(state.versions).toHaveLength(1);
    expect(state.recentSteps[0].breakdown).toEqual([{ ruleId: 'r1', value: 1 }]);
    expect(state.rewardSeries).toHaveLength(1);
    expect(state.metrics).toMatchObject({ steps: 3, feedStatus: 'idle', rollingReward: null });
  });
});

function sanitizeStoredConfigLive(ws: string) {
  return sanitizeStoredConfig({
    kind: 'live',
    goal: 'Learn',
    workspace: ws,
    live: { objective: 'Learn', feed: { kind: 'poll_command', command: 'echo 1' }, rewardRules: [{ sign: '+', description: 'good' }] },
  })!.live!;
}

function liveVersion(version: number): ReturnType<typeof normalizeLiveState>['versions'][number] {
  return {
    version,
    createdAt: 1,
    status: 'champion',
    path: `.localclaude/live/policies/v${version}`,
    sessionId: null,
    commit: null,
    approach: 'heuristic',
    summary: '',
    replayReward: null,
    baselineReplayReward: null,
    shadowReward: null,
    shadowSteps: 0,
    liveReward: 0.5,
    liveSteps: 10,
    learnings: [],
    error: null,
  };
}
