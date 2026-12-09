import fs from 'node:fs';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import type { RLConfig, TrainingSample } from '../../src/shared/protocol';
import type { OllamaChatRequest } from '../../src/server/ollama/types';
import { defaultHyper } from '../../src/server/training/lora';
import {
  acceptRound,
  buildRoundSets,
  meanReward,
  rftThreshold,
  roundLearningRate,
  runRlJob,
  selectDpoPair,
  selectRft,
  slugModelName,
  splitEval,
  stopReason,
  takePrompts,
  type ScoredPrompt,
} from '../../src/server/training/rl';
import {
  argValue,
  createFakeOllama,
  createFakeOps,
  createFakePython,
  lastUserText,
  makeJobContext,
  makeTempDir,
  modelInfo,
  removeDir,
  schemaKeys,
  trainingPythonHandler,
} from './training-fakes';

const dirs: string[] = [];
function tmp(): string {
  const d = makeTempDir('lc-rl-');
  dirs.push(d);
  return d;
}
afterEach(() => {
  for (const d of dirs.splice(0)) removeDir(d);
});

describe('selection and decision logic', () => {
  const item = (samples: [string, number][], extra: Partial<ScoredPrompt> = {}): ScoredPrompt => ({
    prompt: 'p',
    reference: null,
    teacherAnswer: null,
    samples: samples.map(([text, reward]) => ({ text, reward })),
    ...extra,
  });

  it('selects RFT targets and DPO pairs', () => {
    expect(rftThreshold(0)).toBe(70);
    expect(rftThreshold(1)).toBe(80);
    expect(rftThreshold(5)).toBe(90);
    expect(selectRft(item([['great', 80], ['poor', 20]]))).toEqual({ text: 'great', source: 'student' });
    expect(selectRft(item([['meh', 50]], { teacherAnswer: 'teacher', reference: 'data' }))).toEqual({ text: 'teacher', source: 'teacher' });
    expect(selectRft(item([['meh', 50]], { reference: 'data' }))).toEqual({ text: 'data', source: 'teacher' });
    expect(selectRft(item([['good', 75]]), 80)).toBeNull();
    expect(selectRft(item([]))).toBeNull();

    expect(selectDpoPair(item([['best', 90], ['mid', 70], ['worst', 60]]))).toEqual({ prompt: 'p', chosen: 'best', rejected: 'worst' });
    expect(selectDpoPair(item([['a', 80], ['b', 60]]))).toBeNull();
    expect(selectDpoPair(item([['only', 90]]))).toBeNull();
    expect(selectDpoPair(item([['same', 90], ['same', 10]]))).toBeNull();
  });

  it('builds round training sets per algorithm', () => {
    const items: ScoredPrompt[] = [
      { prompt: 'a', reference: null, teacherAnswer: null, samples: [{ text: 'great', reward: 90 }, { text: 'poor', reward: 30 }] },
      { prompt: 'b', reference: 'ref b', teacherAnswer: null, samples: [{ text: 'meh', reward: 50 }, { text: 'meh too', reward: 45 }] },
      { prompt: 'c', reference: null, teacherAnswer: null, samples: [] },
    ];
    const both = buildRoundSets(items, { algorithm: 'rft+dpo', round: 2, threshold: 70 });
    expect(both.rft).toEqual([
      { messages: [{ role: 'user', content: 'a' }, { role: 'assistant', content: 'great' }] },
      { messages: [{ role: 'user', content: 'b' }, { role: 'assistant', content: 'ref b' }] },
    ]);
    expect(both.dpo).toEqual([{ prompt: 'a', chosen: 'great', rejected: 'poor' }]);
    expect(both).toMatchObject({ fromStudent: 1, fromTeacher: 1 });
    expect(both.samples.map((s) => [s.prompt, s.chosen, s.round])).toEqual([
      ['a', 'great', 2],
      ['b', 'ref b', 2],
      ['c', null, 2],
    ]);
    expect(buildRoundSets(items, { algorithm: 'rft', round: 1, threshold: 70 }).dpo).toEqual([]);
    const dpoOnly = buildRoundSets(items, { algorithm: 'dpo', round: 1, threshold: 70 });
    expect(dpoOnly.rft).toEqual([]);
    expect(dpoOnly.samples.map((s) => s.chosen)).toEqual(['great', null, null]);
    expect(meanReward(items)).toBe(53.8);
  });

  it('accepts only real improvements and knows when to stop', () => {
    expect(acceptRound(81.1, 80)).toBe(true);
    expect(acceptRound(81, 80)).toBe(false);
    expect(roundLearningRate(1e-4, 1)).toBe(1e-4);
    expect(roundLearningRate(1e-4, 3)).toBeCloseTo(2.5e-5);
    const s = { completedRounds: 1, rounds: 4, bestScore: 70, targetScore: 90, rejectedStreak: 0 };
    expect(stopReason(s)).toBeNull();
    expect(stopReason({ ...s, bestScore: 91 })).toMatch(/Reached the target score/);
    expect(stopReason({ ...s, rejectedStreak: 2 })).toMatch(/Two rounds in a row/);
    expect(stopReason({ ...s, completedRounds: 4 })).toBe('Finished all 4 rounds.');
  });

  it('derives model names, splits the eval set and hands out prompts', () => {
    expect(slugModelName('Become the best at SQL queries!')).toBe('sql-queries-expert');
    expect(slugModelName('Python expert')).toBe('python-expert');
    expect(slugModelName('Bli bäst på svenska')).toBe('bli-bast-pa-svenska-expert');
    expect(slugModelName('!!!')).toBe('expert');

    const pool = Array.from({ length: 100 }, (_, i) => i);
    const split = splitEval(pool, 40);
    expect(split.evalPrompts).toHaveLength(30);
    expect(split.train).toHaveLength(70);
    expect(new Set([...split.evalPrompts, ...split.train]).size).toBe(100);
    expect(splitEval(pool, 40)).toEqual(split);

    const used = new Set<number>();
    expect(takePrompts(5, used, 3)).toEqual({ indices: [0, 1, 2], reused: false });
    expect(takePrompts(5, used, 3)).toEqual({ indices: [3, 4, 0], reused: true });
  });
});

describe('runRlJob', () => {
  /** Teacher / judge / student fake: per-prompt the first student sample is "good" (reward 85), the second "bad" (40). */
  function rlOllama(evalScores: Record<string, number>) {
    let promptCounter = 0;
    const perPrompt = new Map<string, number>();
    return createFakeOllama(
      (req: OllamaChatRequest) => {
        const keys = schemaKeys(req);
        const user = lastUserText(req);
        if (keys.includes('skills')) return JSON.stringify({ skills: ['joins', 'indexes'], keywords: ['sql'] });
        if (keys.includes('prompts')) {
          const count = Number(/Write (\d+)/.exec(user)?.[1] ?? 5);
          return JSON.stringify({
            prompts: Array.from({ length: count }, () => {
              const i = ++promptCounter;
              return `Question ${i}: explain topic t${i} with detail d${i}`;
            }),
          });
        }
        if (keys.includes('rubric')) return JSON.stringify({ rubric: '- correct\n- concise' });
        if (keys.includes('score')) {
          if (user.includes('Candidate answer')) return JSON.stringify({ reason: 'r', score: user.includes('says good') ? 85 : 40 });
          const model = Object.keys(evalScores).find((m) => user.includes(`${m} says`));
          return JSON.stringify({ reason: 'r', score: model ? evalScores[model] : 1 });
        }
        if (req.messages[0]?.role === 'system' && req.messages[0].content.startsWith('You are a world-class expert')) return 'teacher reference answer';
        if (user.startsWith('In one short sentence')) return 'I can help with SQL.';
        const key = `${req.model}|${user}`;
        const seen = perPrompt.get(key) ?? 0;
        perPrompt.set(key, seen + 1);
        return `${req.model} says ${seen % 2 === 0 ? 'good' : 'bad'} #${seen}`;
      },
      [modelInfo('teacher:latest', { parameterSize: '32B' })],
    );
  }

  function rlContext(root: string, evalScores: Record<string, number>, rl: Partial<RLConfig>) {
    const base = path.join(root, 'base-model');
    fs.mkdirSync(base, { recursive: true });
    fs.writeFileSync(path.join(base, 'config.json'), JSON.stringify({ model_type: 'llama' }));
    const fakeOps = createFakeOps();
    const python = createFakePython(trainingPythonHandler());
    const ctx = makeJobContext({
      root,
      ollama: rlOllama(evalScores),
      ops: fakeOps.ops,
      python,
      config: {
        name: 'demo',
        method: 'rl',
        baseModel: base,
        device: 'cpu',
        hyper: defaultHyper('rl'),
        rl: {
          objective: 'SQL',
          teacherModel: 'teacher:latest',
          judgeModel: 'teacher:latest',
          sources: { huggingface: false, synthetic: true, urls: [], folder: null },
          rounds: 1,
          promptsPerRound: 5,
          samplesPerPrompt: 2,
          evalSize: 5,
          targetScore: 95,
          algorithm: 'rft+dpo',
          ...rl,
        },
      },
    });
    return { ctx, fakeOps, python, base };
  }

  it('runs a small accepted round end to end (collect → eval → baseline → train → export → publish)', async () => {
    const root = tmp();
    const { ctx, fakeOps, python, base } = rlContext(root, { 'demo-base': 5, 'demo-r1': 9, 'teacher:latest': 10 }, {});
    await runRlJob(ctx);

    // a 10-prompt pool (5 × 1 round + 5 eval) is enough for this configuration
    expect((JSON.parse(fs.readFileSync(path.join(ctx.dir, 'rl', 'pool.json'), 'utf8')) as { prompts: unknown[] }).prompts).toHaveLength(10);
    expect(python.calls.map((c) => c.module)).toEqual(['merge_export', 'sft', 'merge_export', 'dpo', 'merge_export']);
    expect(argValue(python.calls[0].args, '--base')).toBe(base);
    expect(python.calls[0].args).not.toContain('--adapter');
    expect(argValue(python.calls[1].args, '--learning-rate')).toBe(String(defaultHyper('rl').learningRate));
    expect(fakeOps.state.created.map((c) => c.name)).toEqual(['demo-base', 'demo-r1']);
    expect(fakeOps.state.copies).toEqual([['demo-r1', 'demo:latest']]);
    expect(fakeOps.state.removed).toEqual([]);

    expect(ctx.job.evals.map((e) => [e.label, e.model, e.score])).toEqual([
      ['baseline', 'demo-base', 50],
      ['teacher', 'teacher:latest', 100],
      ['round 1', 'demo-r1', 90],
      ['final', 'demo', 90],
    ]);
    expect(ctx.job.rounds).toHaveLength(1);
    expect(ctx.job.rounds[0]).toMatchObject({
      index: 1,
      prompts: 5,
      samples: 10,
      keptExamples: 5,
      preferencePairs: 5,
      meanReward: 62.5,
      evalScore: 90,
      accepted: true,
      model: 'demo-r1',
    });
    expect(ctx.job.rounds[0].notes).toMatch(/5 student \/ 0 teacher answers kept \(threshold 70\).*accepted \(\+40\)/);
    const samples = JSON.parse(fs.readFileSync(path.join(ctx.dir, 'samples', 'round-1.json'), 'utf8')) as TrainingSample[];
    expect(samples).toHaveLength(5);
    expect(samples[0]).toMatchObject({ chosen: 'demo-base says good #0', round: 1 });
    expect(fs.existsSync(path.join(ctx.dir, 'merged-base'))).toBe(false);
    expect(fs.existsSync(path.join(ctx.dir, 'round-1', 'merged-sft'))).toBe(false);
    expect(ctx.job.outputModel).toBe('demo');
    expect(ctx.phases.at(-1)).toMatchObject({ phase: 'done', detail: expect.stringMatching(/^demo: 90 \(baseline 50, teacher 100\) — Finished all 1 round\./) });
  });

  it('rejects rounds that do not improve and stops after two rejections', async () => {
    const root = tmp();
    const { ctx, fakeOps } = rlContext(root, { 'demo-base': 7, 'demo-r1': 6, 'demo-r2': 7.05, 'teacher:latest': 10 }, { rounds: 3 });
    await runRlJob(ctx);
    expect(ctx.job.rounds.map((r) => [r.index, r.evalScore, r.accepted])).toEqual([
      [1, 60, false],
      [2, 70.5, false],
    ]);
    expect(ctx.job.rounds[1].notes).toMatch(/threshold 80/);
    expect(fakeOps.state.copies).toEqual([['demo-base', 'demo:latest']]);
    expect(fakeOps.state.removed).toEqual(['demo-r1', 'demo-r2']);
    expect(ctx.job.evals.at(-1)).toMatchObject({ label: 'final', model: 'demo', score: 70 });
    expect(ctx.logs).toContain('Two rounds in a row did not improve the model.');
    expect(fs.existsSync(path.join(ctx.dir, 'round-1', 'merged'))).toBe(false);
  });

  it('checks the teacher and stops on abort', async () => {
    const missing = rlContext(tmp(), {}, { teacherModel: 'missing:latest', judgeModel: 'missing:latest' });
    await expect(runRlJob(missing.ctx)).rejects.toThrow(/"missing:latest" is not installed/);

    const aborted = rlContext(tmp(), {}, {});
    aborted.ctx.controller.abort();
    await expect(runRlJob(aborted.ctx)).rejects.toMatchObject({ name: 'AbortError' });
  });
});
