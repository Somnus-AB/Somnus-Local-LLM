import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { EnvironmentProcessSpec, ReinforceRun, RewardRule } from '../../src/shared/reinforce';
import type { OllamaChatRequest, OllamaClient } from '../../src/server/ollama/types';
import { defaultSettings } from '../../src/server/config';
import {
  ENVIRONMENT_FILE_REL,
  applyEnvironmentFile,
  isExcludedCodePath,
  mergeEnvironmentFile,
  parseEnvironmentFile,
} from '../../src/server/reinforce/environment';
import {
  DERIVATION_LIMITS,
  auditRewardAlignment,
  collectDerivationContext,
  defaultDerivedRules,
  definitionTokens,
  deriveRewardRules,
  heuristicRewardAudit,
  rewardExcerpt,
  rewardSentences,
  scanApiSurface,
  unusedDefinitions,
  validateDerivedRules,
} from '../../src/server/reinforce/live/ruleDerivation';
import { sanitizeStoredLiveState } from '../../src/server/reinforce/live/config';
import { normalizeLiveState } from '../../src/server/reinforce/store';
import { normalizeEnvironment, normalizeReinforceConfig, normalizeRewardRules, startProblem } from '../../src/server/reinforce/validate';

/**
 * SPEC-PHASE3.md §14.1 self-derived reward rules (derivation with a fake judge, validation, defaults, sources), the
 * reward-alignment audit heuristics, the definition-vs-reward-code check, and §14.2 helpers (environment.json merge
 * + validation, code-change exclusions, buildCommand guard).
 */

let tmp: string;

beforeEach(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-rules-'));
});

afterEach(() => {
  fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
});

/** Ollama fake: `replies` are consumed in order; a function reply sees the request. */
function fakeOllama(replies: (unknown | Error | ((req: OllamaChatRequest) => unknown))[]): OllamaClient & { requests: OllamaChatRequest[] } {
  const requests: OllamaChatRequest[] = [];
  const client = {
    requests,
    baseUrl: 'http://fake',
    version: async () => '0.0.0',
    listModels: async () => [],
    getModel: async () => null,
    chatStream: async function* () {},
    chat: async (req: OllamaChatRequest) => {
      requests.push(req);
      let value = replies.shift();
      if (value === undefined) throw new Error('no scripted reply left');
      if (typeof value === 'function') value = (value as (r: OllamaChatRequest) => unknown)(req);
      if (value instanceof Error) throw value;
      const content = typeof value === 'string' ? value : JSON.stringify(value);
      return { content, thinking: '', toolCalls: [], doneReason: 'stop', promptEvalCount: 1, evalCount: 1, evalDurationNs: 1 };
    },
  };
  return client as unknown as OllamaClient & { requests: OllamaChatRequest[] };
}

function writeDesk(dir: string): void {
  fs.writeFileSync(
    path.join(dir, 'README.md'),
    [
      '# Paper desk',
      '',
      'A paper-trading desk for 5-minute up/down markets.',
      '',
      '## Scoring',
      '',
      'Every settled trade changes `account.equity`; the PnL of a trade is `trade.pnl`. A rejected order costs nothing but counts as an error.',
      '',
      '## API',
      '',
      '- `GET /api/state` returns the account and open positions',
      '- `POST /api/buy` places an order (rejected when the stake is too large)',
      '',
      'Start the desk: `npm start` (http://127.0.0.1:8787)',
      '',
    ].join('\n'),
  );
  fs.mkdirSync(path.join(dir, 'docs'));
  fs.writeFileSync(path.join(dir, 'docs', 'rewards.md'), '# Rewards\n\nWinning trades raise the balance; losing trades lower it. Drawdown is tracked per round.\n');
  fs.writeFileSync(
    path.join(dir, 'server.mjs'),
    [
      "import http from 'node:http';",
      "app.get('/api/state', (req, res) => res.json({ account: state.account, positions: state.positions }));",
      "app.post('/api/sell', (req, res) => res.json({ ok: true }));",
      'const equity = state.account.equity + position.pnl;',
      '',
    ].join('\n'),
  );
  fs.mkdirSync(path.join(dir, 'node_modules', 'x'), { recursive: true });
  fs.writeFileSync(path.join(dir, 'node_modules', 'x', 'index.js'), "app.get('/api/never', () => {});\n");
}

const derivationReply = {
  rules: [
    { sign: '+', description: 'the trade made money', weight: 2, definition: 'account.equity delta between the decision step and the first later step with a settled trade' },
    { sign: '-', description: 'the trade lost money', weight: 2, definition: 'negative account.equity delta after settlement' },
    { sign: '-', description: 'an order was rejected', weight: 1, definition: 'a POST /api/buy that answered with an error' },
  ],
  explanation: "I'll measure progress like this: equity deltas from account.equity after each settlement, rejected orders from POST /api/buy.",
  sources: ['README.md', 'GET /api/state', 'account.equity'],
};

describe('rule derivation (§14.1)', () => {
  it('collects reward-related docs and the API surface of a project folder, skipping node_modules', async () => {
    writeDesk(tmp);
    const ctx = await collectDerivationContext(tmp);
    expect(ctx.docs.map((d) => d.file)).toEqual(['README.md', 'docs/rewards.md']);
    expect(ctx.docs[0].excerpt).toContain('account.equity');
    expect(ctx.docs[0].excerpt).not.toContain('# Paper desk'); // only the reward-related paragraphs
    expect(ctx.endpoints).toEqual(expect.arrayContaining(['GET /api/state', 'POST /api/buy', 'POST /api/sell']));
    expect(ctx.endpoints).not.toContain('GET /api/never');
    expect(ctx.fields).toEqual(expect.arrayContaining(['account.equity', 'trade.pnl', 'position.pnl']));
    expect(ctx.sources).toEqual(expect.arrayContaining(['README.md', 'docs/rewards.md', 'server.mjs']));
    expect(await collectDerivationContext('')).toEqual({ docs: [], endpoints: [], fields: [], sources: [] });
  });

  it('extracts reward excerpts, API surface, reward sentences and definition tokens', () => {
    const text = 'Intro paragraph.\n\nThe reward is the PnL.\n\nUnrelated stuff.\n\nErrors cost points.';
    expect(rewardExcerpt(text)).toBe('The reward is the PnL.\n\nErrors cost points.');
    expect(rewardExcerpt('Nothing relevant here.\n\nStill nothing.')).toBe('Nothing relevant here.\n\nStill nothing.');
    expect(rewardExcerpt('x'.repeat(50_000), 100).length).toBeLessThanOrEqual(100);
    const api = scanApiSurface('POST /api/buy and router.get("/api/state") plus @app.route("/api/trades"); fields account.equity, process.env.X, console.log, trade.pnl.');
    expect(api.endpoints).toEqual(expect.arrayContaining(['POST /api/buy', 'GET /api/state', 'GET /api/trades']));
    expect([...api.fields.keys()]).toEqual(['account.equity', 'trade.pnl']);
    expect(rewardSentences('Learn to trade well. Plus one for a winning trade! Minus two when it loses. The interval is 5 s.')).toBe(
      'Plus one for a winning trade! Minus two when it loses.',
    );
    expect(definitionTokens('account.equity delta after POST /api/buy, see `settled_side`; file.js is ignored')).toEqual(['account.equity', '/api/buy', 'settled_side']);
    expect(definitionTokens(null)).toEqual([]);
  });

  it('validates derived rules: defaults for a missing sign, weight clamps, unique descriptions, at most six', () => {
    const rules = validateDerivedRules(
      [
        { sign: '+', description: 'made money', weight: 50, definition: 'equity delta' },
        { sign: 'plus', description: 'Made money', weight: 1, definition: 'dup' },
        { sign: '+', description: 'no definition', weight: 0.1 },
        { description: 'lost money on the trade', weight: 'x' },
        { sign: '+', description: '' },
        'nonsense',
      ],
      'trade the desk profitably',
    );
    expect(rules.map((r) => [r.sign, r.description, r.weight])).toEqual([
      ['+', 'made money', 10],
      ['+', 'no definition', 0.5],
      ['-', 'lost money on the trade', 1],
    ]);
    expect(rules.every((r) => r.source === 'derived' && r.definition)).toBe(true);
    expect(rules[1].definition).toBe('no definition');
    expect(new Set(rules.map((r) => r.id)).size).toBe(3);
    expect(rules.every((r) => /^[A-Za-z0-9_-]{1,40}$/.test(r.id))).toBe(true);

    // no "−" at all → the objective-mirroring default fills the gap; no rules → both defaults
    const plusOnly = validateDerivedRules([{ sign: '+', description: 'won', definition: 'x' }], 'win the game');
    expect(plusOnly.map((r) => r.sign)).toEqual(['+', '-']);
    expect(plusOnly[1].description).toMatch(/objective's metric gets worse/);
    expect(plusOnly[1].definition).toContain('win the game');
    expect(validateDerivedRules([], 'x').map((r) => r.id)).toEqual(['objective_improves', 'objective_worsens']);
    const many = validateDerivedRules(
      Array.from({ length: 9 }, (_, i) => ({ sign: '+', description: `rule ${i}`, definition: 'd' })),
      'x',
    );
    expect(many).toHaveLength(DERIVATION_LIMITS.maxRules);
    expect(many.at(-1)!.sign).toBe('-'); // the default replaced the last "+" rule
    expect(defaultDerivedRules('x', '+')).toHaveLength(1);
  });

  it('derives rules with the judge model from objective, docs, API surface and samples; sources are listed', async () => {
    writeDesk(tmp);
    const ollama = fakeOllama([derivationReply]);
    const result = await deriveRewardRules({
      objective: 'trade the 5-minute market profitably',
      userText: 'Trade the 5-minute market profitably. Every 5 seconds. I want it to make money and avoid rejected orders.',
      workspace: tmp,
      feedSamples: [{ account: { equity: 100 } }, { account: { equity: 101 } }, { account: { equity: 99 } }, { account: { equity: 98 } }],
      ollama,
      model: 'judge:latest',
    });
    expect(result.problem).toBeNull();
    expect(result.model).toBe('judge:latest');
    expect(result.rules.map((r) => [r.sign, r.description])).toEqual([
      ['+', 'the trade made money'],
      ['-', 'the trade lost money'],
      ['-', 'an order was rejected'],
    ]);
    expect(result.rules[0]).toMatchObject({ weight: 2, source: 'derived', definition: expect.stringContaining('account.equity') });
    expect(result.explanation).toMatch(/^I'll measure progress like this/);
    expect(result.sources).toEqual(['README.md', 'GET /api/state', 'account.equity']);
    const req = ollama.requests[0];
    expect(req.format).toMatchObject({ properties: { rules: expect.anything(), explanation: expect.anything(), sources: expect.anything() } });
    const user = req.messages[1].content;
    expect(user).toContain('# Objective\ntrade the 5-minute market profitably');
    expect(user).toContain('# What the user said about rewards');
    expect(user).toContain('make money and avoid rejected orders');
    expect(user).toContain('# README.md (reward-related parts)');
    expect(user).toContain('Endpoints: ');
    expect(user).toContain('POST /api/buy');
    expect(user).toContain('account.equity');
    expect((user.match(/^- \{"account"/gm) ?? []).length).toBe(3); // at most 3 samples
    expect(req.messages[0].content).toContain('"definition": HOW it is measured');
  });

  it('falls back to the objective-mirroring defaults without a model, with a bad reply, and repairs a missing sign', async () => {
    const none = await deriveRewardRules({ objective: 'predict the next tick', userText: '', workspace: '', ollama: null, model: '' });
    expect(none.model).toBeNull();
    expect(none.problem).toMatch(/no judge model/);
    expect(none.rules.map((r) => r.sign)).toEqual(['+', '-']);
    expect(none.rules.every((r) => r.source === 'derived' && r.definition?.includes('predict the next tick'))).toBe(true);
    expect(none.explanation).toMatch(/^I'll measure progress like this/);
    expect(none.sources).toEqual([]);

    // invalid JSON twice (callModelJson's corrective retry included) → defaults with the problem noted
    const broken = fakeOllama(['not json at all {{{', 'still {"rules": "no"']);
    const bad = await deriveRewardRules({ objective: 'win', userText: '', workspace: '', ollama: broken, model: 'judge:latest' });
    expect(broken.requests).toHaveLength(2);
    expect(bad.model).toBeNull();
    expect(bad.problem).toMatch(/did not answer usable JSON/);
    expect(bad.rules.map((r) => r.id)).toEqual(['objective_improves', 'objective_worsens']);

    // only "+" rules → the "−" default is added; prose around the JSON is tolerated
    const plusOnly = fakeOllama([
      `Here you go:\n\`\`\`json\n${JSON.stringify({ rules: [{ sign: '+', description: 'guessed right', weight: 1, definition: 'direction matched value delta' }], explanation: "I'll measure progress like this: direction vs delta.", sources: [] })}\n\`\`\``,
    ]);
    const repaired = await deriveRewardRules({ objective: 'guess the direction', userText: '', workspace: '', ollama: plusOnly, model: 'judge:latest' });
    expect(repaired.problem).toBeNull();
    expect(repaired.rules.map((r) => r.sign)).toEqual(['+', '-']);
    expect(repaired.rules[1].id).toBe('objective_worsens');
    expect(repaired.sources).toEqual([]);

    // a revision keeps the current rules when the model fails
    const revision = await deriveRewardRules({
      objective: 'win',
      userText: '',
      workspace: '',
      ollama: fakeOllama([new Error('connection refused')]),
      model: 'judge:latest',
      currentRules: [{ id: 'a', sign: '+', description: 'won', weight: 1, definition: 'x', source: 'derived' }],
      auditNote: 'constant reward',
    });
    expect(revision.rules.map((r) => r.id)).toEqual(['a']);
    expect(revision.explanation).toMatch(/revision was not possible/);

    const aborted = new AbortController();
    aborted.abort();
    await expect(deriveRewardRules({ objective: 'win', userText: '', workspace: '', ollama: fakeOllama([derivationReply]), model: 'm', signal: aborted.signal })).rejects.toThrow();
  });

  it('flags rules whose definition names fields the reward code never reads', () => {
    const rules: RewardRule[] = [
      { id: 'eq', sign: '+', description: 'made money', weight: 1, definition: 'account.equity delta after settlement' },
      { id: 'rej', sign: '-', description: 'rejected', weight: 1, definition: 'an order rejected by POST /api/buy' },
      { id: 'plain', sign: '-', description: 'lost', weight: 1, definition: 'the trade lost money' },
    ];
    const source = 'def reward(history, t):\n    eq = history[-1]["observation"]["account"]["equity"]\n    return {"breakdown": {"eq": eq, "rej": 0, "plain": 0}}\n';
    expect(unusedDefinitions(rules, source)).toEqual([{ ruleId: 'rej', tokens: ['/api/buy'] }]);
    expect(unusedDefinitions(rules, `${source}# uses /api/buy responses\n`)).toEqual([]);
  });
});

describe('reward alignment audit (§14.1)', () => {
  const entry = (version: number, label: string, replayReward: number | null, objectiveMetric: number | null, ruleStats?: Record<string, { meanAbs: number; distinct: number }>) => ({
    version,
    label,
    replayReward,
    objectiveMetric,
    ruleStats: ruleStats ?? null,
  });

  it('is degenerate for opposite signs, constant frozen rewards and a dominating constant rule; aligned when they agree', () => {
    expect(heuristicRewardAudit([entry(1, 'champion', 0.1, 0.5), entry(2, 'candidate', 0.6, -0.4)])).toMatchObject({ verdict: 'degenerate', note: expect.stringMatching(/opposite way/) });
    expect(heuristicRewardAudit([entry(1, 'champion', 0.1, 0.2), entry(2, 'candidate', 0.6, 0.9)])).toMatchObject({ verdict: 'aligned' });
    const frozen = { a: { meanAbs: 1, distinct: 1 }, b: { meanAbs: 0.5, distinct: 1 } };
    expect(heuristicRewardAudit([entry(1, 'champion', 0.5, null, frozen), entry(2, 'candidate', 0.5, null, frozen)])).toMatchObject({ verdict: 'degenerate', note: expect.stringMatching(/cannot tell the versions apart/) });
    expect(heuristicRewardAudit([entry(1, 'champion', 0.5, null), entry(2, 'candidate', 0.5, null)])).toMatchObject({ verdict: 'unknown' });
    const dominated = { fee: { meanAbs: 10, distinct: 1 }, pnl: { meanAbs: 0.2, distinct: 30 } };
    expect(heuristicRewardAudit([entry(2, 'candidate', -9.8, 1, dominated)])).toMatchObject({ verdict: 'degenerate', note: expect.stringMatching(/dominated by rule "fee"/) });
    expect(heuristicRewardAudit([entry(2, 'candidate', 0.4, -2)])).toMatchObject({ verdict: 'degenerate', note: expect.stringMatching(/positive reward/) });
    expect(heuristicRewardAudit([entry(2, 'candidate', 0.4, 2)])).toMatchObject({ verdict: 'aligned' });
    expect(heuristicRewardAudit([entry(2, 'candidate', 0.4, null)])).toMatchObject({ verdict: 'unknown', note: expect.stringMatching(/objective_metric/) });
    expect(heuristicRewardAudit([])).toMatchObject({ verdict: 'unknown' });
  });

  it('asks the judge model only when the deterministic check is undecided, and survives a bad answer', async () => {
    const decided = fakeOllama([]);
    const aligned = await auditRewardAlignment({ objective: 'x', rules: [], entries: [entry(1, 'champion', 0.1, 0.2), entry(2, 'candidate', 0.6, 0.9)], ollama: decided, model: 'judge' });
    expect(aligned).toMatchObject({ verdict: 'aligned', judged: false });
    expect(decided.requests).toHaveLength(0);

    const judge = fakeOllama([{ verdict: 'degenerate', note: 'The reward never moves.' }]);
    const judged = await auditRewardAlignment({ objective: 'x', rules: [{ id: 'a', sign: '+', description: 'won', weight: 1 }], entries: [entry(1, 'champion', 0.5, null), entry(2, 'candidate', 0.5, null)], ollama: judge, model: 'judge' });
    expect(judged).toEqual({ verdict: 'degenerate', note: 'The reward never moves.', judged: true });
    expect(judge.requests[0].messages[1].content).toContain('# Deterministic check\nunknown');

    const bad = fakeOllama(['garbage']);
    const fallback = await auditRewardAlignment({ objective: 'x', rules: [], entries: [entry(2, 'candidate', 0.4, null)], ollama: bad, model: 'judge' });
    expect(fallback).toMatchObject({ verdict: 'unknown', judged: false });
    expect(bad.requests).toHaveLength(1); // no corrective retry for the audit
  });
});

describe('rule provenance and stored state (§14.1)', () => {
  const settings = { ...defaultSettings(), defaultCodeModel: 'coder:latest' };

  it('normalizes rules with definition and source; edits of derived rules become the user\'s; empty lists are valid', () => {
    const previous: RewardRule[] = [
      { id: 'a', sign: '+', description: 'won', weight: 1, definition: 'equity up', source: 'derived' },
      { id: 'b', sign: '-', description: 'lost', weight: 1, definition: 'equity down', source: 'derived' },
      { id: 'c', sign: '-', description: 'slow', weight: 1, definition: null, source: 'user' },
    ];
    const next = normalizeRewardRules(
      [
        { id: 'a', sign: '+', description: 'won', weight: 3, definition: 'equity up', source: 'derived' }, // weight only → still derived
        { id: 'b', sign: '-', description: 'lost a lot', weight: 1, definition: 'equity down', source: 'derived' }, // edited → user
        { id: 'c', sign: '-', description: 'slow', weight: 1, source: 'derived' }, // input can't claim derived
        { sign: '+', description: 'new one', definition: '  measured somehow  ' },
      ],
      'rules',
      previous,
    );
    expect(next.map((r) => [r.id, r.source, r.definition])).toEqual([
      ['a', 'derived', 'equity up'],
      ['b', 'user', 'equity down'],
      ['c', 'user', null],
      ['r4', 'user', 'measured somehow'],
    ]);
    expect(normalizeRewardRules([])).toEqual([]);
    expect(normalizeRewardRules([{ sign: '+', description: 'x' }])[0].source).toBe('user');

    fs.mkdirSync(path.join(tmp, 'ws'));
    const cfg = normalizeReinforceConfig(
      { kind: 'live', workspace: path.join(tmp, 'ws'), live: { objective: 'learn', feed: { kind: 'poll_command', command: 'x' }, rewardRules: [] } },
      settings,
    );
    expect(cfg.live!.rewardRules).toEqual([]);
    expect(startProblem(cfg)).toBeNull();
    // a PATCH that leaves the rules alone keeps the stored provenance
    const withDerived = { ...cfg, live: { ...cfg.live!, rewardRules: previous } };
    const patched = normalizeReinforceConfig({ live: { intervalSeconds: 9 } }, settings, withDerived);
    expect(patched.live!.rewardRules.map((r) => r.source)).toEqual(['derived', 'derived', 'user']);
  });

  it('keeps derivedRules and rewardAudit in stored live state (engine and store normalizers)', () => {
    const raw = {
      derivedRules: { at: 5, explanation: 'because', sources: ['README.md', 7], model: 'judge' },
      rewardAudit: { at: 6, verdict: 'degenerate', note: 'constant', rebaselined: true },
    };
    for (const state of [sanitizeStoredLiveState(raw), normalizeLiveState(raw)]) {
      expect(state.derivedRules).toEqual({ at: 5, explanation: 'because', sources: ['README.md'], model: 'judge' });
      expect(state.rewardAudit).toEqual({ at: 6, verdict: 'degenerate', note: 'constant', rebaselined: true });
    }
    const junk = sanitizeStoredLiveState({ derivedRules: { sources: [] }, rewardAudit: { verdict: 'meh' } });
    expect(junk.derivedRules).toBeUndefined();
    expect(junk.rewardAudit).toBeUndefined();
  });
});

describe('rebuild awareness helpers (§14.2)', () => {
  const spec = (over: Partial<EnvironmentProcessSpec> = {}): EnvironmentProcessSpec => ({
    id: 'desk',
    name: 'Desk',
    command: 'npm start',
    cwd: null,
    readyUrl: null,
    readyPattern: null,
    readyTimeoutSeconds: 60,
    restartOnExit: true,
    keepRunningWhenPaused: true,
    buildCommand: null,
    hotReload: false,
    ...over,
  });

  it('validates buildCommand through the command guard and keeps hotReload', () => {
    const ok = normalizeEnvironment([{ name: 'desk', command: 'npm start', buildCommand: ' npm run build ', hotReload: true }], tmp);
    expect(ok[0]).toMatchObject({ buildCommand: 'npm run build', hotReload: true });
    expect(normalizeEnvironment([{ name: 'desk', command: 'npm start' }], tmp)[0]).toMatchObject({ buildCommand: null, hotReload: false });
    expect(() => normalizeEnvironment([{ name: 'desk', command: 'npm start', buildCommand: 'taskkill /IM node.exe /F' }], tmp)).toThrow(/buildCommand was refused/);
    expect(() => normalizeEnvironment([{ name: 'desk', command: 'npm start', buildCommand: 'a\nb' }], tmp)).toThrow(/single line/);
  });

  it('excludes .localclaude, .git, node_modules, data / log folders, logs, params.json and extra folders', () => {
    for (const rel of ['.localclaude/live/reward.py', '.git/HEAD', 'node_modules/x/index.js', 'data/ticks.csv', 'logs/app.txt', 'server.log', 'state/events.jsonl', 'rl/v1/params.json', 'src/__pycache__/a.pyc']) {
      expect(isExcludedCodePath(rel)).toBe(true);
    }
    for (const rel of ['server.mjs', 'src/app.py', 'package.json', 'config/params.yaml']) expect(isExcludedCodePath(rel)).toBe(false);
    expect(isExcludedCodePath('rl/models/v2/policy.py', ['rl/models'])).toBe(true);
    expect(isExcludedCodePath('rl/other.py', ['rl/models'])).toBe(false);
  });

  it('parses and applies .localclaude/environment.json with define-level validation', async () => {
    const parsed = parseEnvironmentFile('{"desk": {"buildCommand": "npm run build", "hotReload": false}, "bad": 3, "w": {"hotReload": "yes"}}');
    expect(parsed.entries).toEqual({ desk: { buildCommand: 'npm run build', hotReload: false }, w: {} });
    expect(parsed.problems).toEqual([expect.stringContaining('"bad" must be an object'), expect.stringContaining('"w".hotReload must be true or false')]);
    expect(parseEnvironmentFile('{nope').problems[0]).toMatch(/not valid JSON/);
    expect(parseEnvironmentFile('{"processes": {"desk": {"hotReload": true}}}').entries).toEqual({ desk: { hotReload: true } });

    const applied = applyEnvironmentFile([spec()], { desk: { buildCommand: 'npm run build', hotReload: false }, ghost: { hotReload: true } }, tmp);
    expect(applied.specs![0]).toMatchObject({ buildCommand: 'npm run build', hotReload: false });
    expect(applied.changes).toEqual(['Desk: build command → `npm run build`']);
    expect(applied.problems).toEqual([expect.stringContaining('names a process "ghost" that is not defined')]);
    expect(applyEnvironmentFile([spec({ buildCommand: 'npm run build' })], { desk: { buildCommand: 'npm run build' } }, tmp)).toMatchObject({ specs: null, changes: [] });
    const refused = applyEnvironmentFile([spec()], { desk: { buildCommand: 'Stop-Process -Name node' } }, tmp);
    expect(refused.specs).toBeNull();
    expect(refused.problems[0]).toMatch(/buildCommand was refused/);

    const run = { config: { workspace: tmp, environment: [spec()] } } as unknown as ReinforceRun;
    expect(await mergeEnvironmentFile(run)).toEqual({ changes: [], problems: [] });
    fs.mkdirSync(path.join(tmp, '.localclaude'));
    fs.writeFileSync(path.join(tmp, ENVIRONMENT_FILE_REL), JSON.stringify({ desk: { buildCommand: 'npm run build', hotReload: true } }));
    const merged = await mergeEnvironmentFile(run);
    expect(merged.changes).toEqual(['Desk: build command → `npm run build`', 'Desk: hot reload → on (never restarted for code changes)']);
    expect(run.config.environment![0]).toMatchObject({ buildCommand: 'npm run build', hotReload: true });
    expect(await mergeEnvironmentFile(run)).toEqual({ changes: [], problems: [] }); // idempotent
  });
});
