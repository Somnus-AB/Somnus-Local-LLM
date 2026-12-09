import { describe, expect, it } from 'vitest';
import type { LiveConfig, LivePolicyVersion, ReinforceRun } from '../../src/shared/reinforce';
import {
  NO_GAMING_LINE,
  buildEnvironmentInterfacePrompt,
  buildFeedRepairPrompt,
  buildImprovePrompt,
  buildRepairPrompt,
  buildRewardRepairPrompt,
  buildSetupPrompt,
  buildSmokeFailedNudge,
  classifyClientFunctions,
  effectiveRewardDelay,
  environmentInterfaceSection,
  environmentInterfaceSummary,
  explorationHint,
  parseClientSignatures,
  policyInterfaceSummary,
  previousAttemptBlock,
  signalsBlockExample,
  type EnvironmentInterfaceInfo,
  type HarnessCommands,
} from '../../src/server/reinforce/live/prompts';
import { TOY_RULES, envClientSource } from './live-fixtures';

/**
 * Prompt text for decision visibility (SPEC-PHASE3.md §12.1 / §12.2) and the prompt side of autopilot (§13.1.2
 * previous attempt, §13.1.5 exploration hint, §13.1.6 REWARD_DELAY_STEPS).
 */

function liveConfig(overrides: Partial<LiveConfig> = {}): LiveConfig {
  return {
    objective: 'trade the 5-minute up/down market',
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

function runWith(cfg: LiveConfig, extra: Partial<ReinforceRun> = {}): ReinforceRun {
  return {
    id: 'r1',
    title: 'Desk',
    config: {
      kind: 'live',
      goal: cfg.objective,
      workspace: 'C:/tmp/desk',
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
    ...extra,
  } as unknown as ReinforceRun;
}

function version(v: number, status: LivePolicyVersion['status'], extra: Partial<LivePolicyVersion> = {}): LivePolicyVersion {
  return {
    version: v,
    createdAt: 1,
    status,
    path: `.localclaude/live/policies/v${v}`,
    sessionId: null,
    commit: null,
    approach: 'momentum',
    summary: '',
    replayReward: 0.1,
    baselineReplayReward: null,
    shadowReward: null,
    shadowSteps: 0,
    liveReward: null,
    liveSteps: 0,
    learnings: [],
    error: null,
    ...extra,
  };
}

const commands: HarnessCommands = {
  interpreter: 'Python 3.12',
  rewardTest: 'py reward_test.py',
  dryrun: 'py dryrun.py --policy .localclaude/live/policies/v1',
  replay: (v) => `py replay.py --policy .localclaude/live/policies/v${v}`,
};

const setupBase = { commands, samples: [], feedProblem: null, existing: { reward: false, tests: false, feed: false, policies: [] } };

function improveInput(run: ReinforceRun, runtime: 'python' | 'node', extra: Record<string, unknown> = {}) {
  return {
    run,
    cfg: run.config.live!,
    runtime,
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
    ...extra,
  };
}

describe('decision visibility in the builder prompts (§12.1 / §12.2)', () => {
  it('setup prompt requires reasoning + signals + traded on every act() return, with the example, for both runtimes', () => {
    const py = buildSetupPrompt({ run: runWith(liveConfig()), cfg: liveConfig(), runtime: 'python', version: 1, ...setupBase });
    expect(py).toContain('DECISION VISIBILITY');
    expect(py).toContain('each act() return must carry `reasoning`');
    expect(py).toContain('for a hold say WHY NOT');
    expect(py).toContain('# EVERY act() return — trades AND holds — explains itself (6 lines to copy):');
    expect(py).toContain('"reasoning": "Down edge 1.1% is below the 3% threshold — holding"');
    expect(py).toContain('"signals": {"edge_pct": 1.1, "threshold_pct": 3, "momentum": "down", "book_imbalance": 0.18}');
    expect(py).toContain('"traded": False,');
    expect(py).toContain('`"traded": true` whenever the decision is a trade');
    expect(py).toContain('SIGNAL_WEIGHTS = {"edge_pct": 0.6, "momentum": 0.3, "book_imbalance": 0.1}');
    expect(py).toMatch(/ONE canonical place for "what matters": keep module-level dicts `SIGNAL_WEIGHTS = \{\.\.\.\}` and\/or `THRESHOLDS = \{\.\.\.\}` at the top of policy\.py/);
    expect(py).toContain('use the SAME names as keys of `signals`');

    const node = buildSetupPrompt({ run: runWith(liveConfig({ runtime: 'node' })), cfg: liveConfig({ runtime: 'node' }), runtime: 'node', version: 1, ...setupBase });
    expect(node).toContain("reasoning: 'Down edge 1.1% is below the 3% threshold — holding'");
    expect(node).toContain('traded: false,');
    expect(node).toContain('export const SIGNAL_WEIGHTS = { edge_pct: 0.6, momentum: 0.3, book_imbalance: 0.1 };');
    expect(node).toMatch(/top-level objects `export const SIGNAL_WEIGHTS = \{\.\.\.\}`/);
  });

  it('live action mode: traded means the order was sent and accepted; the API example carries the explanation', () => {
    const cfg = liveConfig({ actionMode: 'live' });
    const py = buildSetupPrompt({ run: runWith(cfg), cfg, runtime: 'python', version: 1, ...setupBase });
    expect(py).toContain('`"traded"`: in LIVE mode (`LOCALCLAUDE_ACTION_MODE` is `live`) `true` only when the order request was sent and accepted');
    // §18.2: outside live mode the decision itself counts — tests never send orders
    expect(py).toContain('return `"traded": true` for every decision to trade, so the tests see what the policy would do');
    expect(py).toContain('"traded": "error" not in result,');
    expect(py).toContain('"signals": {"edge_pct": edge_pct, "threshold_pct": THRESHOLDS["edge_pct"], "momentum": momentum}');
    expect(py).toContain('"source": os.environ["LOCALCLAUDE_SOURCE_TAG"]');
    const nodeCfg = liveConfig({ actionMode: 'live', runtime: 'node' });
    const node = buildImprovePrompt(improveInput(runWith(nodeCfg), 'node'));
    expect(node).toContain('traded: !result.error,');
    expect(node).toContain('"source": process.env.LOCALCLAUDE_SOURCE_TAG');
  });

  it('asks for the ```signals block in NOTES.md and in the final message (setup and improvement)', () => {
    const setup = buildSetupPrompt({ run: runWith(liveConfig()), cfg: liveConfig(), runtime: 'python', version: 1, ...setupBase });
    expect(setup).toContain('# Signal summary (what the policy believes matters)');
    expect(setup).toContain('`.localclaude/live/policies/v1/NOTES.md` must END with a fenced ```signals block');
    expect(setup).toContain(signalsBlockExample());
    expect(setup).toContain('Your FINAL message must contain the same ```signals block');
    expect(setup).toMatch(/Finish with a short report: the files you wrote, the test \/ dry-run results, what you deliberately did not do \(with the reason\), and the ```signals block/);
    expect(setup).toContain('its result reports `explained`');

    const improve = buildImprovePrompt(improveInput(runWith(liveConfig()), 'python'));
    expect(improve).toContain('`.localclaude/live/policies/v3/NOTES.md` must END with a fenced ```signals block');
    expect(improve).toContain('at the end the ```signals block listing the signals v3 trades on in order of importance');
    expect(improve).toContain('The replay result reports `trades`');
    expect(improve).toMatch(/Finish with a short report: approach, train replay reward of your version vs the champion, what you deliberately did not do \(with the reason\), and the ```signals block/);
    expect(policyInterfaceSummary('python', liveConfig())).toContain('carries `reasoning`, `signals` and `traded`');
  });

  it('shows the champion signal summary and the explained best / worst steps in the improvement prompt', () => {
    const champion = version(2, 'champion', {
      signalSummary: [
        { name: 'edge_pct', role: 'entry filter', weight: 0.6 },
        { name: 'momentum', role: 'confirmation', weight: null },
      ],
    });
    const run = runWith(liveConfig(), { live: { versions: [champion] } as never });
    const prompt = buildImprovePrompt(
      improveInput(run, 'python', {
        champion,
        best: [{ seq: 5, observation: { v: 1 }, action: { direction: 'up' }, reward: 1, breakdown: [], policyVersion: 2, reasoning: 'Edge 4% clears 3%', signals: { edge_pct: 4 } }],
        worst: [{ seq: 6, observation: { v: 2 }, action: { direction: 'down' }, reward: -1, breakdown: [], policyVersion: 2 }],
      }),
    );
    expect(prompt).toContain('# Champion v2 currently trades on (most important first)\n- edge_pct — entry filter (0.6)\n- momentum — confirmation');
    expect(prompt).toContain('  reasoning: Edge 4% clears 3%\n  signals: {"edge_pct":4}');
    expect(prompt).not.toContain('#6 (v2) reward -1\n  observation: {"v":2}\n  action: {"direction":"down"}\n  reasoning');
    const without = buildImprovePrompt(improveInput(runWith(liveConfig()), 'python', { champion: version(2, 'champion') }));
    expect(without).not.toContain('currently trades on');
  });
});

describe('REWARD_DELAY_STEPS (§13.1.6)', () => {
  it('explains delayed outcomes with the declaration, the paper-desk style example and counterfactual holds', () => {
    const py = buildSetupPrompt({ run: runWith(liveConfig()), cfg: liveConfig(), runtime: 'python', version: 1, ...setupBase });
    expect(py).toContain('DELAYED OUTCOMES');
    expect(py).toContain('`REWARD_DELAY_STEPS = N` (a module-level constant)');
    expect(py).toContain('# reward.py — delayed reward: a buy at step t settles ~40 observations later');
    expect(py).toContain('REWARD_DELAY_STEPS = 40   # the harness calls reward(history, t) once observation t+40 has arrived');
    expect(py).toContain('a hold is scored counterfactually');
    expect(py).toContain('a 5-minute settlement at one observation every 5 s → N ≈ 60');
    expect(py).toContain('the run adopts it automatically (currently in force: 1 step(s))');
    expect(py).toContain('Reward delay: the outcome of an action at step t is known when observation t+1 arrives — if the real outcome (settlement, fill) arrives later than that, declare REWARD_DELAY_STEPS');
    expect(py).toContain('REWARD_DELAY_STEPS = 1   # observations between a decision and the one that shows its outcome');
    expect(py).toMatch(/If an action's outcome is only known later, declare `REWARD_DELAY_STEPS` in it/);
    const node = buildSetupPrompt({ run: runWith(liveConfig({ runtime: 'node' })), cfg: liveConfig({ runtime: 'node' }), runtime: 'node', version: 1, ...setupBase });
    expect(node).toContain('`export const REWARD_DELAY_STEPS = N`');
    expect(node).toContain('export const REWARD_DELAY_STEPS = 40; // the harness calls reward(history, t) once observation t+40 has arrived');
  });

  it('uses the delay the reward module declared when rewardDelayAuto is on, the configured one when it is off', () => {
    const cfg = liveConfig({ rewardDelaySteps: 2 });
    const declared = runWith(cfg, { autopilotState: { retries: {}, nextRetryAt: null, nextRetryReason: null, lastSelfHealAt: null, lastSelfHealText: null, resumedOnBootAt: null, fallbackBuilderModel: null, declaredRewardDelay: 40 } });
    expect(effectiveRewardDelay(declared, cfg)).toBe(40);
    expect(effectiveRewardDelay(runWith(cfg), cfg)).toBe(2);
    expect(effectiveRewardDelay(null, cfg)).toBe(2);
    expect(effectiveRewardDelay(declared, { ...cfg, rewardDelayAuto: false })).toBe(2);
    expect(effectiveRewardDelay({ ...declared, autopilotState: { ...declared.autopilotState!, declaredRewardDelay: 0 } }, cfg)).toBe(1);

    const setup = buildSetupPrompt({ run: declared, cfg, runtime: 'python', version: 1, ...setupBase });
    expect(setup).toContain('the history ends exactly 40 step(s) after it (the reward delay in force)');
    expect(setup).toContain('observation t+40 arrives');
    const improve = buildImprovePrompt(improveInput(declared, 'python'));
    expect(improve).toContain('Reward delay 40 step(s) (declared by the reward module)');

    const manual = { ...cfg, rewardDelayAuto: false };
    const fixed = buildSetupPrompt({ run: runWith(manual, { autopilotState: declared.autopilotState }), cfg: manual, runtime: 'python', version: 1, ...setupBase });
    expect(fixed).toContain('The user fixed the reward delay at 2 step(s) (automatic delay is off)');
    expect(fixed).toContain('the history ends exactly 2 step(s) after it');
    expect(fixed).not.toContain('declare REWARD_DELAY_STEPS in the reward module and the run adopts it');
  });
});

describe('autopilot prompt helpers (§13.1.2 / §13.1.5)', () => {
  it('explorationHint grows with the number of rejected versions and is empty for none', () => {
    expect(explorationHint(0)).toBe('');
    expect(explorationHint(-1)).toBe('');
    expect(explorationHint(Number.NaN)).toBe('');
    const one = explorationHint(1);
    expect(one).toMatch(/^The last version did not beat the champion — try a materially different approach: /);
    expect(one).toContain('Prefer a real change over another threshold tweak.');
    const three = explorationHint(3);
    expect(three).toMatch(/^The last 3 versions did not beat the champion — try a materially different approach: /);
    expect(three).toContain('change WHAT it trades on');
    expect(three).toContain('change WHEN it trades');
    expect(three).toContain('change the METHOD');
    expect(three).toContain('Small parameter tweaks of the champion have not worked');
    expect(explorationHint(5)).toContain('Do NOT submit another small parameter tweak of the champion');
  });

  it('previousAttemptBlock starts with the heading, carries reason and output tail, and is empty without both', () => {
    expect(previousAttemptBlock('', '')).toBe('');
    expect(previousAttemptBlock('  ', '\n')).toBe('');
    const block = previousAttemptBlock('The builder did not create policy.py after 2 reminders.', 'Traceback\n  File "x"\nKeyError: value\n```weird```');
    expect(block.startsWith('# Previous attempt failed\nThe builder did not create policy.py after 2 reminders.')).toBe(true);
    expect(block).toContain('Output tail of the failing step:\n```\nTraceback\n  File "x"\nKeyError: value\n\'\'\'weird\'\'\'\n```');
    expect(block).toContain('Fix the cause of this failure FIRST');
    expect(previousAttemptBlock('Ollama: model not found', '')).not.toContain('Output tail');
  });

  it('builder prompts start with the previous attempt and carry the exploration hint', () => {
    const run = runWith(liveConfig());
    const setup = buildSetupPrompt({ run, cfg: run.config.live!, runtime: 'python', version: 1, ...setupBase, previousAttempt: { reason: 'Replay failed: KeyError', outputTail: 'KeyError: value', attempt: 3 } });
    expect(setup.startsWith('# Previous attempt failed (this is attempt 3)\nReplay failed: KeyError')).toBe(true);
    expect(setup).toContain('\n\nYou are setting up a LIVE reinforcement run');
    const plain = buildSetupPrompt({ run, cfg: run.config.live!, runtime: 'python', version: 1, ...setupBase });
    expect(plain.startsWith('You are setting up a LIVE reinforcement run')).toBe(true);

    const improve = buildImprovePrompt(improveInput(run, 'python', { consecutiveRejections: 2, previousAttempt: { reason: 'The builder crashed', outputTail: '' } }));
    expect(improve.startsWith('# Previous attempt failed\nThe builder crashed')).toBe(true);
    expect(improve).toContain('# Exploration\nThe last 2 versions did not beat the champion — try a materially different approach');
    expect(improve).toMatch(/\d+\. The last 2 versions did not beat the champion[^\n]*\(section "Exploration"\)\./);
    const calm = buildImprovePrompt(improveInput(run, 'python'));
    expect(calm).not.toContain('# Exploration');
    expect(calm).not.toContain('Previous attempt');
    expect(calm.startsWith('You are improving the policy of a LIVE reinforcement run')).toBe(true);
  });

  it('buildFeedRepairPrompt asks to fix only the feed adapter in the same observation shape', () => {
    const cfg = liveConfig({ feed: { kind: 'agent_built', description: 'the desk SSE stream' }, runtime: 'python' });
    const prompt = buildFeedRepairPrompt({ cfg, runtime: 'python', run: runWith(cfg), error: 'no observation for 5 minutes', outputTail: 'ECONNREFUSED 127.0.0.1:8787', testCommand: 'py .localclaude/live/feed.py' });
    expect(prompt).toContain('# The feed adapter stopped working\nno observation for 5 minutes');
    expect(prompt).toContain('ECONNREFUSED 127.0.0.1:8787');
    expect(prompt).toContain('Fix `.localclaude/live/feed.py`');
    expect(prompt).toContain('in the SAME observation shape as before');
    expect(prompt).toContain('(`py .localclaude/live/feed.py`)');
    expect(prompt).toContain('# Managed environment (already running — engine-managed)');
    expect(prompt).toContain('Do not start, stop or restart anything else.');
  });
});

// ───────────────────────────── environment interface & honesty rules (§15) ─────────────────────────────

const IFACE: EnvironmentInterfaceInfo = {
  clientPath: '.localclaude/live/env_client.py',
  smokePath: '.localclaude/live/env_smoke.py',
  notesPath: '.localclaude/live/ENVIRONMENT.md',
  notes: '# Desk\n\nNOTES-MARKER: `tick.btc_chg_pct` is the BTC change since the round start in percent.\n\n## Actions\n- buy(side, amount_usd, source): min 5 shares, fills after 2 s.\n',
  signatures: ['def state()', 'def positions()', 'def trades(limit=50)', 'def buy(side, amount, source=None)', 'def sell(side=None, position_id=None, shares=None, source=None)', 'def SOURCE_TAG()'],
  envUrl: 'http://127.0.0.1:8787',
  smokeOk: true,
  smokeDetail: '5 of 5 checks passed',
};

describe('environment interface in the builder prompts (§15.1)', () => {
  it('parses client signatures for both runtimes and classifies reads vs actions', () => {
    expect(parseClientSignatures(envClientSource('python', { extraRead: 'trades' }), 'python')).toEqual([
      'def SOURCE_TAG()',
      'def state()',
      'def positions()',
      'def buy(side, amount, source=None)',
      'def trades()',
    ]);
    expect(parseClientSignatures(envClientSource('node', { extraRead: 'trades' }), 'node')).toEqual(['SOURCE_TAG()', 'state()', 'positions()', 'buy(side, amount, source)', 'trades()']);
    expect(parseClientSignatures("export const cancel = async (orderId) => post('/api/cancel', { orderId });\nexport async function ticks(limit = 300) {}\nfunction helper() {}\nexport function _private() {}", 'node')).toEqual([
      'cancel(orderId)',
      'ticks(limit = 300)',
    ]);
    expect(classifyClientFunctions(IFACE.signatures)).toEqual({ reads: ['state', 'positions', 'trades'], actions: ['buy', 'sell'] });
    expect(classifyClientFunctions(['def report(side, amount, source)'])).toEqual({ reads: [], actions: ['report'] });
    expect(classifyClientFunctions(['orders(limit = 20)', 'cancel(orderId)', 'reset()', 'get_trades(limit, include_trace)', 'settings()', 'openPosition(side, shares)'])).toEqual({
      reads: ['orders', 'get_trades', 'settings'],
      actions: ['cancel', 'reset', 'openPosition'],
    });
    expect(environmentInterfaceSummary(IFACE.signatures, true)).toBe('Environment interface ready: 3 reads (state, positions, trades), 2 actions (buy, sell), smoke OK');
    expect(environmentInterfaceSummary(['def state()'], false, 'positions: KeyError')).toBe('Environment interface built: 1 read (state), 0 actions, smoke FAILED — positions: KeyError');
  });

  it('the interface prompt asks for client, smoke and notes with concrete examples and the honesty rules', () => {
    const cfg = liveConfig();
    const prompt = buildEnvironmentInterfacePrompt({
      run: runWith(cfg),
      cfg,
      runtime: 'python',
      smokeCommand: 'py .localclaude/live/env_smoke.py',
      envUrl: 'http://127.0.0.1:8787',
      samples: [{ tick: { btc_chg_pct: 0.1 }, account: { cash: 1000 } }],
      existing: { client: false, smoke: false, notes: false },
    });
    expect(prompt.startsWith('You are preparing a LIVE reinforcement run')).toBe(true);
    expect(prompt).toContain("The environment's HTTP API is at http://127.0.0.1:8787 (the run sets LOCALCLAUDE_ENV_URL to it for every script it starts)");
    expect(prompt).toContain('BASE_URL = os.environ.get("LOCALCLAUDE_ENV_URL", "http://127.0.0.1:8787")');
    expect(prompt).toContain('def SOURCE_TAG():');
    expect(prompt).toContain('def buy(side, amount, source=None):');
    expect(prompt).toContain('# .localclaude/live/env_smoke.py — READ-ONLY checks; never places an order or changes state');
    expect(prompt).toContain('print(json.dumps({"type": "result", "ok": ok, "checks": checks}))');
    expect(prompt).toContain('`.mcp.json` and any `mcp-server.*` file — the MCP tool definitions');
    expect(prompt).toContain('If tools named `<server>__<tool>` are available to you in this session');
    expect(prompt).toContain('The runtime policy still uses HTTP through env_client because policies run as separate processes');
    expect(prompt).toContain('call the read-only ones (state / positions / trades) to learn the real field names and action semantics before writing env_client — never the ones that place orders');
    expect(prompt).toContain('Write `.localclaude/live/ENVIRONMENT.md` (at most 2 KB, plain Markdown)');
    expect(prompt).toContain('Run the smoke: `py .localclaude/live/env_smoke.py` until it prints `"ok": true`');
    expect(prompt).toContain('# Sample observations (as delivered by the feed)\n- {"tick":{"btc_chg_pct":0.1},"account":{"cash":1000}}');
    expect(prompt).toContain('## Honesty rules (the run checks the numbers)');
    expect(prompt).toContain('`.localclaude/live/reward_test.py` and `.localclaude/live/env_smoke.py` are YOUR files');
    expect(prompt).toContain('# Managed environment (already running — engine-managed)');
    expect(prompt).not.toContain('# Existing files');

    const retry = buildEnvironmentInterfacePrompt({
      run: runWith(liveConfig({ runtime: 'node' })),
      cfg: liveConfig({ runtime: 'node' }),
      runtime: 'node',
      smokeCommand: null,
      envUrl: null,
      samples: [],
      existing: { client: true, smoke: true, notes: false },
      smokeProblem: '2 of 3 checks passed — positions: HTTP 404',
      previousAttempt: { reason: 'The environment smoke check failed: 2 of 3 checks passed', outputTail: '', attempt: 2 },
    });
    expect(retry.startsWith('# Previous attempt failed (this is attempt 2)')).toBe(true);
    expect(retry).toContain('The run sets no LOCALCLAUDE_ENV_URL — find the API base URL in the docs');
    expect(retry).toContain("export const BASE_URL = (process.env.LOCALCLAUDE_ENV_URL || 'http://127.0.0.1:PORT')");
    expect(retry).toContain('# The last smoke run failed\n2 of 3 checks passed — positions: HTTP 404');
    expect(retry).toContain('- `.localclaude/live/env_client.mjs` exists — read it and fix / extend it instead of starting over.\n- `.localclaude/live/env_smoke.mjs` exists — fix it.');
    expect(retry).toMatch(/Run the smoke until it prints/);
    expect(buildSmokeFailedNudge('3 of 4 checks passed — feed fields: missing tick.x', '.localclaude/live/env_smoke.py', '.localclaude/live/env_client.py', 'py env_smoke.py')).toBe(
      'The environment smoke check failed: 3 of 4 checks passed — feed fields: missing tick.x. Fix the cause in `.localclaude/live/env_client.py` (or the check in `.localclaude/live/env_smoke.py` when it reads the wrong path) — do not weaken or remove the check — then run it again (`py env_smoke.py`) until it prints "ok": true, and report what was wrong.',
    );
  });

  it('later prompts carry ENVIRONMENT.md and the signatures instead of asking to read the full docs', () => {
    const section = environmentInterfaceSection(IFACE, 'python');
    expect(section).toContain('# Environment interface (built in setup — use it, do not rewrite it)');
    expect(section).toContain('reads `state()`, `positions()`, `trades()`; actions `buy()`, `sell()`');
    expect(section).toContain('LOCALCLAUDE_ENV_URL (currently http://127.0.0.1:8787)');
    expect(section).toContain('Smoke check `.localclaude/live/env_smoke.py`: OK');
    expect(section).toContain('def buy(side, amount, source=None)');
    expect(section).toContain('sys.path.insert(0, os.environ["LOCALCLAUDE_LIVE_DIR"])');
    expect(section).toContain('NOTES-MARKER: `tick.btc_chg_pct`');
    expect(section).toContain('You may ADD read functions to `.localclaude/live/env_client.py`');
    expect(environmentInterfaceSection(null, 'python')).toBe('');
    expect(environmentInterfaceSection({ ...IFACE, smokeOk: false, smokeDetail: 'positions: 404' }, 'node')).toContain('Smoke check `.localclaude/live/env_smoke.py`: FAILED (positions: 404)');
    expect(environmentInterfaceSection({ ...IFACE, smokeOk: null }, 'node')).toContain(': not run yet.');
    expect(environmentInterfaceSection(IFACE, 'node')).toContain("const env_client = await import(pathToFileURL(path.join(process.env.LOCALCLAUDE_LIVE_DIR, 'env_client.mjs')).href);");

    const cfg = liveConfig();
    const setup = buildSetupPrompt({ run: runWith(cfg), cfg, runtime: 'python', version: 1, ...setupBase, environmentInterface: IFACE });
    expect(setup).toContain('NOTES-MARKER');
    expect(setup).toContain('def buy(side, amount, source=None)');
    expect(setup).not.toContain("Before writing code, read this project's own rules and docs — README*");
    expect(setup).toContain('the full README / docs stay readable with read_file when the notes are not enough, but do not re-read them by default');
    expect(buildSetupPrompt({ run: runWith(cfg), cfg, runtime: 'python', version: 1, ...setupBase, samples: [{ value: 1 }] })).toContain(
      'They were saved to `.localclaude/live/sample_observations.jsonl` (the run keeps its own copy — do not edit them).',
    );
    expect(setup).toContain('It also reports "scored N of M": a long reward delay scores fewer steps — that is expected, do not shorten the delay for it.');
    expect(setup).toContain('what you deliberately did not do (with the reason)');
    // in shadow mode the policy still routes any live-mode side effect through env_client
    expect(setup).toContain('through `.localclaude/live/env_client.py` (its action functions, with `env_client.SOURCE_TAG()` as the source)');
    const plain = buildSetupPrompt({ run: runWith(cfg), cfg, runtime: 'python', version: 1, ...setupBase });
    expect(plain).toContain("Before writing code, read this project's own rules and docs — README*");
    expect(plain).not.toContain('# Environment interface');

    const improve = buildImprovePrompt(improveInput(runWith(cfg), 'python', { environmentInterface: IFACE }));
    expect(improve).toContain('# Environment interface (built in setup — use it, do not rewrite it)');
    expect(improve).toContain('NOTES-MARKER');
    expect(improve).toContain('what you deliberately did not do (with the reason)');
    const repair = buildRewardRepairPrompt({ run: runWith(cfg), cfg, runtime: 'python', commands, error: 'KeyError', failures: 20, samples: [], environmentInterface: IFACE });
    expect(repair).toContain('NOTES-MARKER');
    expect(repair).toContain('what you deliberately did not change');
  });

  it('the live-mode order example calls env_client.buy(...) and the agent-built feed example env_client.state()', () => {
    const cfg = liveConfig({ actionMode: 'live', feed: { kind: 'agent_built', description: 'the desk SSE stream' } });
    const py = buildSetupPrompt({ run: runWith(cfg), cfg, runtime: 'python', version: 1, ...setupBase, environmentInterface: IFACE });
    expect(py).toContain('`act` itself MUST execute every trade through `.localclaude/live/env_client.py`');
    expect(py).toContain('result = env_client.buy(side, amount, env_client.SOURCE_TAG())   # match the signature above; the tag is REQUIRED');
    expect(py).toContain('# the tested interface — signature: def buy(side, amount, source=None)');
    expect(py).toContain('"traded": bool(result.get("ok")) and "error" not in result,');
    expect(py).not.toContain('urllib.request.Request(url');
    expect(py).toContain('It reads through `env_client.state()` — never through the raw API:');
    expect(py).toContain('obs = env_client.state()          # the read function built in setup');
    expect(py).toContain('the policy itself executes its actions through env_client');

    const nodeCfg = liveConfig({ actionMode: 'live', runtime: 'node' });
    const nodeIface = { ...IFACE, clientPath: '.localclaude/live/env_client.mjs', smokePath: '.localclaude/live/env_smoke.mjs', signatures: ['state()', 'buy(side, amount, source)'] };
    const node = buildImprovePrompt(improveInput(runWith(nodeCfg), 'node', { environmentInterface: nodeIface }));
    expect(node).toContain('result = await env_client.buy(side, amount, env_client.SOURCE_TAG()); // match the signature above; the tag is REQUIRED');
    expect(node).toContain('traded: !!result.ok && !result.error,');
    expect(node).not.toContain('const res = await fetch(url, { method: "POST"');
    // without an interface the raw HTTP example stays
    const raw = buildSetupPrompt({ run: runWith(cfg), cfg, runtime: 'python', version: 1, ...setupBase });
    expect(raw).toContain('urllib.request.Request(url');
    expect(raw).not.toContain('env_client.buy(');
  });

  it('every builder prompt and the repair rounds carry the no-gaming rules and the figures notice (§15.2)', () => {
    const cfg = liveConfig();
    const setup = buildSetupPrompt({ run: runWith(cfg), cfg, runtime: 'python', version: 1, ...setupBase });
    expect(setup).toContain('## Honesty rules (the run checks the numbers)');
    expect(setup).toContain('NEVER lower a threshold, edit `.localclaude/live/sample_observations.jsonl` (the run keeps its own copy and restores it) or change a test just to make a check pass');
    expect(setup).toContain('never silently revert a design to make an old test pass');
    expect(setup).toContain('The run appends the measured figures (reward tests passed / failed, dry run scored N of M, distinct reward totals, hold-reward distribution, trades) under your report');
    expect(buildImprovePrompt(improveInput(runWith(cfg), 'python'))).toContain('## Honesty rules (the run checks the numbers)');
    const quality = buildRepairPrompt(['The policy never trades even with amplified signals'], commands, { quality: true });
    expect(quality).toContain(NO_GAMING_LINE);
    expect(quality).toContain('what you changed and what you deliberately did not change (with the reason)');
    expect(buildRepairPrompt(['Reward test test_x failed'], commands)).toContain(NO_GAMING_LINE);
    expect(NO_GAMING_LINE).toMatch(/^Never lower a threshold, edit the sample observations or change a test just to satisfy a check — fix the cause, or explain in your report why the check is wrong/);
    const feedRepair = buildFeedRepairPrompt({ cfg: liveConfig({ feed: { kind: 'agent_built', description: 'x' } }), runtime: 'python', run: runWith(cfg), error: 'dead', environmentInterface: IFACE });
    expect(feedRepair).toContain('Read through `env_client.state()` (`.localclaude/live/env_client.py`, same folder)');
    expect(feedRepair).toContain(NO_GAMING_LINE);
  });
});
