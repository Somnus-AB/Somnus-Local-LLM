import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type { LiveConfig, ReinforceRun } from '../../src/shared/reinforce';
import { liveStartProblem, normalizeLiveConfig, sanitizeStoredLiveConfig } from '../../src/server/reinforce/live/config';
import { PolicyRunner, killAllHarnessProcesses, livePolicyEnv, runReplay } from '../../src/server/reinforce/live/harness';
import {
  DEFAULT_POLICY_DIR,
  highestPolicyFolder,
  liveLayout,
  liveRelPaths,
  normalizePolicyDir,
  sourceTagFor,
} from '../../src/server/reinforce/live/paths';
import { buildDeliverableNudge, buildImprovePrompt, buildSetupPrompt, type HarnessCommands } from '../../src/server/reinforce/live/prompts';
import { TOY_RULES, rewardSource, sineObservations, writeFile } from './live-fixtures';

/** LiveConfig.policyDir / sourceTagTemplate (SPEC-PHASE3.md §11.3): paths, validation, prompts and the harness env. */

let root: string;
beforeAll(() => {
  root = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-live-policydir-'));
});
afterAll(async () => {
  await killAllHarnessProcesses();
  fs.rmSync(root, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
});

function liveConfig(overrides: Partial<LiveConfig> = {}): LiveConfig {
  return {
    objective: 'trade the up/down market',
    feed: { kind: 'http', url: 'http://127.0.0.1:8787/api/state', method: 'GET', headers: {}, body: null, jsonPath: null },
    intervalSeconds: 5,
    rewardRules: TOY_RULES.map((r) => ({ ...r })),
    rewardMode: 'code',
    rewardDelaySteps: 1,
    actionMode: 'shadow',
    policyKind: 'code',
    policyModel: null,
    runtime: 'python',
    learnEveryObservations: 200,
    learnEveryMinutes: null,
    evaluationWindow: 500,
    promoteMarginPct: 5,
    shadowChallenger: false,
    shadowObservations: 50,
    maxPolicyVersions: null,
    decisionTimeoutSeconds: 5,
    ...overrides,
  };
}

function runWith(cfg: LiveConfig): ReinforceRun {
  return {
    id: 'r1',
    title: 'Desk',
    config: {
      kind: 'live',
      goal: cfg.objective,
      workspace: root,
      live: cfg,
      environment: [
        {
          id: 'desk',
          name: 'Desk',
          command: 'npm start',
          cwd: null,
          readyUrl: 'http://127.0.0.1:8787/api',
          readyPattern: null,
          readyTimeoutSeconds: 60,
          restartOnExit: true,
          keepRunningWhenPaused: true,
        },
      ],
    },
    live: { versions: [] },
  } as unknown as ReinforceRun;
}

const commands: HarnessCommands = {
  interpreter: 'Python 3.12',
  rewardTest: 'py reward_test.py',
  dryrun: 'py dryrun.py --policy rl/models/v1',
  replay: (v) => `py replay.py --policy rl/models/v${v}`,
};

describe('policy folder and source tag', () => {
  it('normalizes and validates policyDir', () => {
    expect(normalizePolicyDir(null)).toBe(DEFAULT_POLICY_DIR);
    expect(normalizePolicyDir('  ')).toBe(DEFAULT_POLICY_DIR);
    expect(normalizePolicyDir('./rl\\models/')).toBe('rl/models');
    expect(() => normalizePolicyDir('../outside')).toThrow(/inside the project/);
    expect(() => normalizePolicyDir('rl/../../x')).toThrow(/inside the project/);
    expect(() => normalizePolicyDir('C:\\models')).toThrow(/relative/);
    expect(() => normalizePolicyDir('/abs/models')).toThrow(/relative/);
    expect(() => normalizePolicyDir('.git/models')).toThrow(/\.git/);
    expect(sourceTagFor(null, 3)).toBe('rl-v3');
    expect(sourceTagFor('desk-{version}-{version}', 12)).toBe('desk-12-12');
  });

  it('builds every policy path from policyDir', () => {
    const rel = liveRelPaths('python', 'rl/models');
    expect(rel.policies).toBe('rl/models');
    expect(rel.policyDir(3)).toBe('rl/models/v3');
    expect(rel.policyEntry(3)).toBe('rl/models/v3/policy.py');
    expect(rel.notes(3)).toBe('rl/models/v3/NOTES.md');
    expect(rel.reward).toBe('.localclaude/live/reward.py');
    const layout = liveLayout(root, 'node', 'rl/models');
    expect(layout.policyEntry(2)).toBe(path.join(root, 'rl', 'models', 'v2', 'policy.mjs'));
    expect(layout.stateDir(2)).toBe(path.join(root, '.localclaude', 'live', 'state', 'v2'));
    expect(liveRelPaths('node').policyEntry(1)).toBe('.localclaude/live/policies/v1/policy.mjs');
    fs.mkdirSync(path.join(root, 'rl', 'models', 'v4'), { recursive: true });
    expect(highestPolicyFolder(root, 'rl/models')).toBe(4);
    expect(highestPolicyFolder(root)).toBe(0);
  });

  it('keeps policyDir / sourceTagTemplate in the config and refuses a folder outside the workspace', () => {
    const cfg = normalizeLiveConfig({ ...liveConfig(), policyDir: 'rl/models/', sourceTagTemplate: 'rl-v{version}' });
    expect(cfg.policyDir).toBe('rl/models');
    expect(cfg.sourceTagTemplate).toBe('rl-v{version}');
    expect(normalizeLiveConfig({ ...liveConfig(), policyDir: '.localclaude/live/policies' }).policyDir).toBeNull();
    expect(() => normalizeLiveConfig({ ...liveConfig(), policyDir: '../elsewhere' })).toThrow(/policyDir/);
    expect(() => normalizeLiveConfig({ ...liveConfig(), sourceTagTemplate: 'rl v{version}; rm' })).toThrow(/sourceTagTemplate/);
    expect(sanitizeStoredLiveConfig({ ...liveConfig(), policyDir: '../elsewhere' })?.policyDir).toBeNull();
    const config = { kind: 'live', builderModel: 'b', live: { ...liveConfig(), policyDir: '../x' } } as unknown as ReinforceRun['config'];
    expect(liveStartProblem(config)).toMatch(/inside the project/);
  });

  it('live prompts: the policy executes actions via the API with the source tag, the environment is engine-managed, rules are read', () => {
    const cfg = liveConfig({ actionMode: 'live', policyDir: 'rl/models' });
    const run = runWith(cfg);
    const setup = buildSetupPrompt({ run, cfg, runtime: 'python', version: 1, commands, samples: [], feedProblem: null, existing: { reward: false, tests: false, feed: false, policies: [] } });
    expect(setup).toContain('ACTION MODE IS LIVE');
    expect(setup).toContain('`POST http://127.0.0.1:8787/api/buy`');
    expect(setup).toContain('"source": os.environ["LOCALCLAUDE_SOURCE_TAG"]');
    expect(setup).toContain('# Managed environment (already running — engine-managed)');
    expect(setup).toContain('- Desk: `npm start` — answers at http://127.0.0.1:8787/api');
    expect(setup).toMatch(/Do NOT start, stop or restart them yourself/);
    expect(setup).toMatch(/README\*, docs\/\*, AGENTS\.md, CLAUDE\.md/);
    expect(setup).toContain('`rl/models/v1/policy.py`');
    expect(setup).toContain('Run the dry run until it passes: `py dryrun.py --policy rl/models/v1`');
    // §21.9: how a trading policy sells a held position early (raw API: the sell endpoint with the tag)
    expect(setup).toContain("- SELLING EARLY (when the policy decides a held position should not wait for settlement): make the real request to the environment's sell endpoint (e.g. `POST http://127.0.0.1:8787/api/sell`)");
    expect(setup).toContain('`{"action": "SELL", "side": <the held side>, "traded": True, "response": result, "reasoning": ..., "signals": {...}, "checks": [...]}`');
    expect(setup).toContain('Never more than one SELL per position');
    expect(setup).toContain('a position held to settlement needs no action at all');
    // with an env_client: its sell function, or a `sell` wrapper the builder adds when it has none
    const iface = { clientPath: '.localclaude/live/env_client.py', smokePath: '.localclaude/live/env_smoke.py', notesPath: '.localclaude/live/ENVIRONMENT.md', notes: '', envUrl: 'http://127.0.0.1:8787', smokeOk: true };
    const withSell = buildSetupPrompt({ run, cfg, runtime: 'python', version: 1, commands, samples: [], feedProblem: null, existing: { reward: false, tests: false, feed: false, policies: [] }, environmentInterface: { ...iface, signatures: ['def state()', 'def buy(side, amount, source=None)', 'def sell(side=None, position_id=None, shares=None, source=None)'] } });
    expect(withSell).toContain('call `env_client.sell(...)` (signature: `def sell(side=None, position_id=None, shares=None, source=None)`) with `env_client.SOURCE_TAG()` as the source');
    const noSell = buildSetupPrompt({ run, cfg, runtime: 'python', version: 1, commands, samples: [], feedProblem: null, existing: { reward: false, tests: false, feed: false, policies: [] }, environmentInterface: { ...iface, signatures: ['def state()', 'def buy(side, amount, source=None)'] } });
    expect(noSell).toContain("`.localclaude/live/env_client.py` has no sell function yet: add a `sell` wrapper to it for the environment's sell endpoint (e.g. `POST http://127.0.0.1:8787/api/sell`) that sends `SOURCE_TAG()` as the source like its buy wrapper");
    // a live run that is not about trading gets no sell instructions
    const chat = liveConfig({ actionMode: 'live', objective: 'answer support tickets politely', rewardRules: [{ id: 'kind', sign: '+', weight: 1, description: 'a kind answer' }] });
    expect(buildSetupPrompt({ run: runWith(chat), cfg: chat, runtime: 'python', version: 1, commands, samples: [], feedProblem: null, existing: { reward: false, tests: false, feed: false, policies: [] } })).not.toContain('SELLING EARLY');

    const improve = buildImprovePrompt({
      run,
      cfg,
      runtime: 'node',
      version: 3,
      champion: null,
      championNotes: '',
      window: { from: 1, to: 100, holdoutStart: 81, holdoutCount: 20, trainCount: 80 } as never,
      best: [],
      worst: [],
      lessons: [],
      commands,
      regenerateRules: [],
      rollingReward: 0,
    });
    expect(improve).toContain('`rl/models/v3/policy.mjs`');
    expect(improve).toContain('"source": process.env.LOCALCLAUDE_SOURCE_TAG');
    expect(improve).toContain('`{ action: "SELL", side: <the held side>, traded: true, response: result, reasoning, signals, checks }`');

    const shadow = buildSetupPrompt({ run: runWith(liveConfig()), cfg: liveConfig(), runtime: 'python', version: 1, commands, samples: [], feedProblem: null, existing: { reward: false, tests: false, feed: false, policies: [] } });
    expect(shadow).not.toContain('ACTION MODE IS LIVE');
    expect(shadow).toContain('This run acts in SHADOW mode: only return the action');
    expect(shadow).toContain('`.localclaude/live/policies/v1/policy.py`');
  });

  it('builds the follow-up message for a missing deliverable', () => {
    expect(buildDeliverableNudge([{ path: 'rl/models/v3/policy.py', implement: '`class Policy`' }], ['py replay.py --policy rl/models/v3'])).toBe(
      'You have not created `rl/models/v3/policy.py` yet. Stop exploring and create it now with write_file (it must implement `class Policy`), then run `py replay.py --policy rl/models/v3`.',
    );
    expect(buildDeliverableNudge([{ path: 'a', implement: 'A' }, { path: 'b', implement: 'B' }], ['x', 'y'])).toBe(
      'You have not created `a`, `b` yet. Stop exploring and create them now with write_file (`a` must implement A; `b` must implement B), then run `x` and `y`.',
    );
  });

  it('harness: a policy in policyDir sees its own LOCALCLAUDE_SOURCE_TAG in the runner and in replays', async () => {
    const ws = path.join(root, 'harness');
    const layout = liveLayout(ws, 'node', 'rl/models');
    writeFile(
      layout.policyEntry(3),
      [
        'export function createPolicy() {',
        '  return {',
        "    act() { return { direction: 'up', source: process.env.LOCALCLAUDE_SOURCE_TAG, mode: process.env.LOCALCLAUDE_ACTION_MODE }; },",
        '  };',
        '}',
        '',
      ].join('\n'),
    );
    writeFile(layout.reward, rewardSource('node'));
    writeFile(layout.rules, `${JSON.stringify({ rewardRules: TOY_RULES }, null, 2)}\n`);
    const rows = sineObservations(30, 5).map((observation, i) => JSON.stringify({ seq: i + 1, at: i, observation }));
    writeFile(layout.observations, `${rows.join('\n')}\n`);
    const env = livePolicyEnv({ ollamaUrl: 'http://127.0.0.1:11434', policyModel: null, runId: 'r1', liveDir: layout.root, version: 3, sourceTagTemplate: 'rl-v{version}' });
    expect(env.LOCALCLAUDE_SOURCE_TAG).toBe('rl-v3');

    const runner = new PolicyRunner({
      runtime: 'node',
      workspace: ws,
      version: 3,
      policyDir: layout.policyDir(3),
      stateDir: layout.stateDir(3),
      actionMode: 'live',
      decisionTimeoutMs: 10_000,
      env,
    });
    try {
      await runner.start();
      expect(await runner.act(1, { t: 1, value: 0 })).toMatchObject({ action: { direction: 'up', source: 'rl-v3', mode: 'live' } });
    } finally {
      await runner.stop({ save: false });
    }

    const stepsOut = path.join(ws, 'steps.jsonl');
    const replay = await runReplay({
      runtime: 'node',
      workspace: ws,
      policyDir: layout.policyDir(3),
      rewardFile: layout.reward,
      dataFile: layout.observations,
      from: 1,
      to: 30,
      delay: 1,
      rulesFile: layout.rules,
      missing: 'zero',
      stepsOut,
      timeoutMs: 60_000,
      env,
    });
    expect(replay.steps).toBeGreaterThan(0);
    const first = JSON.parse(fs.readFileSync(stepsOut, 'utf8').split('\n')[0]) as { action: { source: string; mode: string } };
    expect(first.action).toMatchObject({ source: 'rl-v3', mode: 'shadow' });
  }, 60_000);
});
