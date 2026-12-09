import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import type { ReinforceCheck, ReinforceConfig } from '../../src/shared/protocol';
import type { OllamaChatRequest, OllamaClient } from '../../src/server/ollama/types';
import { defaultSettings } from '../../src/server/config';
import {
  commandChecksPass,
  computeTotal,
  evaluateWorkspace,
  parseReadyPattern,
  tailText,
  type EvaluationEnv,
} from '../../src/server/reinforce/checks';
import { Git } from '../../src/server/reinforce/git';
import { heuristicSuggestion, inspectWorkspace, parseSuggestion, suggestChecks } from '../../src/server/reinforce/suggest';
import { sanitizeStoredConfig } from '../../src/server/reinforce/validate';

let tmp: string;
let server: http.Server;
let baseUrl: string;

beforeAll(async () => {
  server = http.createServer((req, res) => {
    if (req.url === '/ok') {
      res.writeHead(200, { 'content-type': 'text/plain' });
      res.end('fine');
      return;
    }
    res.writeHead(500, { 'content-type': 'text/plain' });
    res.end('boom: something broke');
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const address = server.address() as { port: number };
  baseUrl = `http://127.0.0.1:${address.port}`;
});

afterAll(async () => {
  await new Promise<void>((resolve) => server.close(() => resolve()));
});

beforeEach(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-rf-checks-'));
});

afterEach(() => {
  fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 });
});

function judgeOllama(scores: Record<string, number>): OllamaClient & { calls: OllamaChatRequest[] } {
  const calls: OllamaChatRequest[] = [];
  return {
    calls,
    baseUrl: 'http://fake',
    version: async () => '0.0.0',
    listModels: async () => [],
    getModel: async () => null,
    chatStream: async function* () {},
    chat: async (req: OllamaChatRequest) => {
      calls.push(req);
      return {
        content: JSON.stringify({ scores, summary: 'Looks decent.', issues: ['The header is missing'] }),
        thinking: '',
        toolCalls: [],
        doneReason: 'stop',
        promptEvalCount: 1,
        evalCount: 1,
        evalDurationNs: 1,
      };
    },
  } as unknown as OllamaClient & { calls: OllamaChatRequest[] };
}

const noProcesses = {
  start: () => {
    throw new Error('not used');
  },
  get: () => undefined,
  waitFor: async () => 'exited' as const,
  waitForQuiet: async () => 'exited' as const,
  readOutput: () => '',
  stop: async () => undefined,
};

function env(config: ReinforceConfig, ollama: OllamaClient, extra: Partial<EvaluationEnv> = {}): EvaluationEnv {
  const settings = defaultSettings();
  const signal = new AbortController().signal;
  return {
    config,
    settings,
    ollama,
    judgeModel: 'judge:latest',
    git: new Git(),
    baseCommit: null,
    processes: noProcesses,
    browser: null,
    vision: null,
    sessionId: 'rf_test',
    signal,
    visionContext: () => ({ ollama, settings, signal }),
    ...extra,
  };
}

function config(ws: string, checks: Partial<ReinforceCheck>[]): ReinforceConfig {
  return sanitizeStoredConfig({ goal: 'Build a status page', workspace: ws, checks })!;
}

describe('scoring helpers', () => {
  it('computes the weighted total and command-check pass state', () => {
    const checks: ReinforceCheck[] = [
      { id: 'a', kind: 'command', label: 'a', weight: 2 },
      { id: 'b', kind: 'judge', label: 'b', weight: 1 },
    ];
    const results = [
      { checkId: 'a', label: 'a', passed: true, score: 100, detail: '' },
      { checkId: 'b', label: 'b', passed: false, score: 40, detail: '' },
    ];
    expect(computeTotal(results, checks)).toBe(80);
    expect(computeTotal(results, checks.map((c) => ({ ...c, weight: 0 })))).toBe(70);
    expect(computeTotal([], checks)).toBe(0);
    expect(commandChecksPass({ total: 80, results, judgeSummary: '', issues: [] }, checks)).toBe(true);
    expect(commandChecksPass({ total: 80, results: [{ ...results[0], passed: false }], judgeSummary: '', issues: [] }, checks)).toBe(false);
    expect(commandChecksPass(null, [checks[1]])).toBe(true);
    expect(parseReadyPattern('/ready in \\d+/i')).toEqual(/ready in \d+/i);
    expect(parseReadyPattern('Local:')).toBe('Local:');
    expect(tailText('x'.repeat(5000), 100).length).toBeLessThanOrEqual(110);
  });
});

describe('evaluateWorkspace', () => {
  it('scores an empty folder as 0 without running anything', async () => {
    const ollama = judgeOllama({ j: 100 });
    const result = await evaluateWorkspace(env(config(tmp, [{ id: 'j', kind: 'judge', label: 'Goal' }]), ollama));
    expect(result.score.total).toBe(0);
    expect(result.score.results[0]).toMatchObject({ passed: null, score: 0 });
    expect(ollama.calls).toHaveLength(0);
  });

  it('runs command, http and judge checks and combines them', async () => {
    fs.writeFileSync(path.join(tmp, 'index.html'), '<h1>Status</h1>');
    const ollama = judgeOllama({ j: 60 });
    const cfg = config(tmp, [
      { id: 'ok', kind: 'command', label: 'Passes', command: 'exit 0', weight: 1 },
      { id: 'fail', kind: 'command', label: 'Fails', command: 'Write-Output "tests failed"; exit 3', weight: 1 },
      { id: 'guarded', kind: 'command', label: 'Guarded', command: 'Stop-Process -Name node', weight: 1 },
      { id: 'up', kind: 'http', label: 'Up', url: `${baseUrl}/ok`, weight: 1 },
      { id: 'down', kind: 'http', label: 'Down', url: `${baseUrl}/broken`, weight: 1 },
      { id: 'j', kind: 'judge', label: 'Goal', rubric: 'Meets the goal', weight: 5 },
    ]);
    const progress: string[] = [];
    const result = await evaluateWorkspace(
      env(cfg, ollama, {
        guardCommand: async (c) => (/stop-process/i.test(c) ? 'Blocked: would kill LocalClaude' : null),
        onProgress: (d) => progress.push(d),
      }),
    );
    const byId = Object.fromEntries(result.score.results.map((r) => [r.checkId, r]));
    expect(byId.ok).toMatchObject({ passed: true, score: 100 });
    expect(byId.fail).toMatchObject({ passed: false, score: 0 });
    expect(byId.fail.detail).toContain('Exit code 3');
    expect(byId.fail.detail).toContain('tests failed');
    expect(byId.guarded.detail).toContain('Not run: Blocked');
    expect(byId.up).toMatchObject({ passed: true, score: 100 });
    expect(byId.down.passed).toBe(false);
    expect(byId.down.detail).toContain('HTTP 500');
    expect(byId.j).toMatchObject({ passed: false, score: 60 });
    // (100 + 0 + 0 + 100 + 0 + 5*60) / 10
    expect(result.score.total).toBe(50);
    expect(result.score.issues.some((i) => i.includes('Fails'))).toBe(true);
    expect(result.score.issues).toContain('The header is missing');
    expect(ollama.calls).toHaveLength(1);
    expect(ollama.calls[0].messages[1].content).toContain('HTTP 500');
    expect(progress).toContain('Reviewing the result');
  }, 60_000);

  it('stops at once when the signal is aborted', async () => {
    fs.writeFileSync(path.join(tmp, 'a.txt'), 'x');
    const controller = new AbortController();
    controller.abort();
    const ollama = judgeOllama({ j: 1 });
    const e = { ...env(config(tmp, [{ id: 'j', kind: 'judge', label: 'Goal' }]), ollama), signal: controller.signal };
    await expect(evaluateWorkspace(e)).rejects.toMatchObject({ name: 'AbortError' });
  });
});

describe('suggest', () => {
  it('detects scripts, the dev server and adds a judge check', async () => {
    fs.writeFileSync(
      path.join(tmp, 'package.json'),
      JSON.stringify({ scripts: { dev: 'vite', build: 'vite build', test: 'vitest run' }, devDependencies: { vite: '^6' } }),
    );
    fs.writeFileSync(path.join(tmp, 'pnpm-lock.yaml'), '');
    const s = heuristicSuggestion(await inspectWorkspace(tmp), 'A kanban board');
    expect(s.appStartCommand).toBe('pnpm run dev');
    expect(s.appUrl).toBe('http://localhost:5173');
    expect(s.appReadyPattern).toBe('Local:');
    expect(s.checks.map((c) => [c.kind, c.command ?? c.url ?? ''])).toEqual([
      ['command', 'pnpm test'],
      ['command', 'pnpm run build'],
      ['http', '{appUrl}/'],
      ['browser', '{appUrl}/'],
      ['judge', ''],
    ]);
    expect(s.checks.at(-1)!.rubric).toContain('A kanban board');
  });

  it('suggests a file:// browser check for a static page and falls back to the heuristic without a model', async () => {
    fs.writeFileSync(path.join(tmp, 'index.html'), '<button>Add</button>');
    const s = await suggestChecks({ workspace: tmp, goal: 'Todo page', ollama: null, model: null, settings: { keepAlive: '5m' } });
    const browser = s.checks.find((c) => c.kind === 'browser')!;
    expect(browser.url).toBe(pathToFileURL(path.join(tmp, 'index.html')).href);
    expect(s.appStartCommand).toBeNull();

    const failing = judgeOllama({});
    (failing as { chat: unknown }).chat = async () => {
      throw Object.assign(new Error('model "x" not found'), { name: 'OllamaError', code: 'model_not_found' });
    };
    const fallback = await suggestChecks({ workspace: tmp, goal: 'Todo page', ollama: failing, model: 'x', settings: { keepAlive: '5m' } });
    expect(fallback.checks).toEqual(s.checks);
  });

  it('validates a model suggestion: drops invalid checks, keeps a judge check, needs an app URL for {appUrl}', async () => {
    const heuristic = heuristicSuggestion(await inspectWorkspace(tmp), 'Goal');
    const parsed = parseSuggestion(
      {
        checks: [
          { kind: 'command', label: 'Tests', command: 'npm test', url: '', rubric: '', expectStatus: 0, weight: 2 },
          { kind: 'command', label: 'Broken' },
          { kind: 'http', label: 'Home', url: '{appUrl}/' },
          { kind: 'nonsense', label: 'x' },
        ],
        appStartCommand: 'npm run dev',
        appUrl: 'not a url',
        appReadyPattern: '/[unclosed/',
        successCriteria: '',
      },
      heuristic,
    );
    expect(parsed.checks.map((c) => c.kind)).toEqual(['command', 'judge']);
    expect(parsed.appUrl).toBeNull();
    expect(parsed.appReadyPattern).toBeNull();
    expect(parsed.successCriteria).toBe(heuristic.successCriteria);
    expect(() => parseSuggestion({ checks: [] }, heuristic)).toThrow(/at least one/);
  });
});
